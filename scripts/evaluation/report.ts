import { createHash } from 'node:crypto';
import {
	cp,
	lstat,
	mkdir,
	readFile,
	readdir,
	realpath,
	rename,
	rm,
	writeFile
} from 'node:fs/promises';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import inventory from '../../specification/public-api/model-specifications/index.json';
import { parseCli, csvRows, type EvaluationOptions } from './cli';
import {
	caseHash,
	datasetHash,
	sha256Canonical,
	validateCaseManifest,
	validateDataset,
	validateInput,
	validateRunManifest,
	validateCaseResult,
	type EvaluationCaseManifest,
	type MaterialisedDataset,
	type MaterialisedInput
} from './manifest';
import { diagnosticThresholds, pairedSummary, type Pair } from './compare';
import {
	renderCoverageMatrixSvg,
	renderPairedQualityDiffSvg,
	renderTimingScalingSvg,
	type CoveragePlotRow,
	type CoverageStatus,
	type TimingPlotRow
} from './svg-charts';

type JsonObject = Record<string, unknown>;
interface Source {
	root: string;
	manifest: JsonObject;
	runId: string;
	identity: string;
	manifestHash: string;
	files: { path: string; sha256: string; bytes: number }[];
	records: JsonObject[];
	cases: Map<string, JsonObject>;
}
const hashBytes = (bytes: Uint8Array | string) => createHash('sha256').update(bytes).digest('hex');
const object = (v: unknown, where: string): JsonObject => {
	if (!v || typeof v !== 'object' || Array.isArray(v))
		throw new Error(`${where}: expected object`);
	return v as JsonObject;
};
const str = (v: unknown, where: string): string => {
	if (typeof v !== 'string' || !v) throw new Error(`${where}: expected nonempty string`);
	return v;
};
const validRelative = (path: string) =>
	!isAbsolute(path) &&
	!path.includes('\\') &&
	path.split('/').every((x) => x !== '' && x !== '.' && x !== '..');
function safePath(root: string, path: string): string {
	if (!validRelative(path)) throw new Error(`Unsafe evidence path: ${path}`);
	const full = resolve(root, path);
	if (!full.startsWith(root + sep)) throw new Error(`Unsafe evidence path: ${path}`);
	return full;
}
async function fileInventory(
	root: string,
	dir = ''
): Promise<{ path: string; sha256: string; bytes: number }[]> {
	const result: { path: string; sha256: string; bytes: number }[] = [];
	for (const name of (await readdir(join(root, dir))).sort()) {
		const path = dir ? `${dir}/${name}` : name;
		if (!validRelative(path)) throw new Error(`Unsafe source path: ${path}`);
		const full = safePath(root, path),
			stat = await lstat(full);
		if (stat.isSymbolicLink()) throw new Error(`Symbolic link is not allowed: ${path}`);
		if (stat.isDirectory()) result.push(...(await fileInventory(root, path)));
		else if (stat.isFile()) {
			const data = await readFile(full);
			result.push({ path, sha256: hashBytes(data), bytes: data.length });
		} else throw new Error(`Unsupported source entry: ${path}`);
	}
	return result;
}
async function readJson(root: string, path: string): Promise<JsonObject> {
	const file = safePath(root, path);
	let data: unknown;
	try {
		data = JSON.parse(await readFile(file, 'utf8'));
	} catch (e) {
		throw new Error(
			`Missing or invalid JSON ${path}: ${e instanceof Error ? e.message : String(e)}`
		);
	}
	const v = object(data, path);
	if (v.schema_version !== 1) throw new Error(`Unknown schema in ${path}`);
	return v;
}
async function loadSource(path: string): Promise<Source> {
	const root = await realpath(path),
		files = await fileInventory(root),
		manifest = await readJson(root, 'manifest.json'),
		runId = str(manifest.run_id, 'manifest.run_id'),
		family = str(manifest.family, 'manifest.family');
	validateRunManifest(manifest);
	if (!['numerical', 'quality', 'robustness', 'browser'].includes(family))
		throw new Error(`Unknown source family: ${family}`);
	const design = await readJson(root, 'design.json');
	if (sha256Canonical(design) !== manifest.design_sha256)
		throw new Error(`${runId}: design hash mismatch`);
	if (!Array.isArray(manifest.datasets) || !Array.isArray(manifest.cases))
		throw new Error(`${runId}: missing dataset or case references`);
	const datasetIds = new Map<string, string>(),
		datasetsByHash = new Map<string, MaterialisedDataset>();
	for (const raw of manifest.datasets) {
		const ref = object(raw, 'dataset reference'),
			id = str(ref.id, 'dataset id'),
			sha = str(ref.sha256, 'dataset hash'),
			p = str(ref.path, 'dataset path');
		if (!/^[a-f0-9]{64}$/.test(sha) || p !== `datasets/${sha}.json`)
			throw new Error('Invalid dataset reference');
		const d = (await readJson(root, p)) as unknown as MaterialisedDataset;
		validateDataset(d);
		if (datasetHash(d) !== sha || d.dataset_id !== id)
			throw new Error(`Dataset hash or identity mismatch: ${id}`);
		const old = datasetIds.get(id);
		if (old && old !== sha) throw new Error(`Conflicting dataset ID: ${id}`);
		datasetIds.set(id, sha);
		datasetsByHash.set(sha, d);
	}
	const cases = new Map<string, JsonObject>(),
		caseIds = new Map<string, string>();
	for (const raw of manifest.cases) {
		const ref = object(raw, 'case reference'),
			sha = str(ref.case_sha256, 'case hash'),
			p = str(ref.path, 'case path'),
			id = str(ref.id, 'case id');
		if (!/^[a-f0-9]{64}$/.test(sha) || p !== `cases/${sha}.json` || cases.has(sha))
			throw new Error('Invalid or duplicate case reference');
		const c = await readJson(root, p);
		const actual =
			'case_sha256' in c
				? caseHash(c as unknown as EvaluationCaseManifest)
				: sha256Canonical(c);
		if (actual !== sha) throw new Error(`Case hash mismatch: ${p}`);
		cases.set(sha, c);
		caseIds.set(sha, id);
	}
	const lines = (await readFile(safePath(root, 'cases.jsonl'), 'utf8'))
			.split('\n')
			.filter(Boolean),
		records = lines.map((line, i) => {
			let v: unknown;
			try {
				v = JSON.parse(line);
			} catch {
				throw new Error(`Invalid cases.jsonl line ${i + 1}`);
			}
			const r = object(v, `case line ${i + 1}`);
			validateCaseResult(r);
			if (
				r.schema_version !== 1 ||
				r.run_id !== runId ||
				r.family !== family ||
				!['pass', 'warn', 'fail', 'unsupported', 'not-comparable', 'error'].includes(
					String(r.status)
				)
			)
				throw new Error(`Invalid record ${i + 1}`);
			return r;
		});
	if (records.length !== cases.size) throw new Error(`${runId}: missing or extra case records`);
	const seen = new Set<string>();
	for (const r of records) {
		const sha = str(r.case_sha256, 'record case hash'),
			c = cases.get(sha);
		if (
			!c ||
			seen.has(sha) ||
			r.design_sha256 !== manifest.design_sha256 ||
			r.id !== caseIds.get(sha) ||
			r.model_id !== c.model_id
		)
			throw new Error(`Missing, duplicate, or mismatched case record: ${sha}`);
		if (
			family === 'quality' &&
			(r.split_seed !== c.split_seed ||
				r.fold_index !== c.fold_index ||
				r.repeat_index !== c.repeat_index ||
				r.comparability !== c.comparability)
		)
			throw new Error(`Case result design identity mismatch: ${sha}`);
		seen.add(sha);
		const datasetSha = str(r.dataset_sha256, 'record dataset hash'),
			inputSha = str(r.input_sha256, 'record input hash'),
			dataset = datasetsByHash.get(datasetSha);
		if (!dataset || c.dataset_sha256 !== datasetSha || c.input_sha256 !== inputSha)
			throw new Error(`Case evidence identity mismatch: ${sha}`);
		if (r.dataset_id !== dataset.dataset_id)
			throw new Error(`Case dataset identity mismatch: ${sha}`);
		const input = await readJson(root, `inputs/${inputSha}.json`);
		if (sha256Canonical(input) !== inputSha)
			throw new Error(`Input hash mismatch: ${inputSha}`);
		if (family === 'quality' && r.status !== 'not-comparable') {
			validateCaseManifest(c as unknown as EvaluationCaseManifest, dataset);
			validateInput(input as unknown as MaterialisedInput, inputSha);
			if (
				(input as unknown as MaterialisedInput).train_rows !==
					(c.train_indices as unknown[]).length ||
				(input as unknown as MaterialisedInput).test_rows !==
					(c.test_indices as unknown[]).length
			)
				throw new Error(`Case input shape mismatch: ${sha}`);
		}
		const finite = (v: unknown): v is number[] =>
			Array.isArray(v) && v.every((x) => typeof x === 'number' && Number.isFinite(x));
		if (family === 'numerical') {
			if (
				input.mode !== 'numerical-fixture' ||
				input.training_dataset_sha256 !== datasetSha ||
				!Array.isArray(input.query_shape) ||
				input.query_shape.length !== 2 ||
				input.query_shape[1] !== dataset.n_features ||
				!finite(input.query) ||
				Number(input.query_shape[0]) * dataset.n_features !== input.query.length
			)
				throw new Error(`Invalid numerical input: ${sha}`);
		} else if (family === 'robustness') {
			if (
				input.hash_mode !== 'baseline-and-stimulus' ||
				input.dataset_sha256 !== datasetSha ||
				!Array.isArray(input.query) ||
				input.query.some((row) => !finite(row) || row.length !== dataset.n_features) ||
				JSON.stringify(input.stimulus) !== JSON.stringify(c.stimulus)
			)
				throw new Error(`Invalid robustness input: ${sha}`);
		} else if (family === 'browser') {
			if (
				input.model_id !== r.model_id ||
				input.n !== dataset.n_samples ||
				input.p !== dataset.n_features ||
				!finite(input.train_x) ||
				JSON.stringify(input.train_x) !== JSON.stringify(dataset.x) ||
				JSON.stringify(input.train_y) !== JSON.stringify(dataset.y) ||
				JSON.stringify(input.class_labels) !== JSON.stringify(dataset.class_labels) ||
				!finite(input.test_x) ||
				input.test_x.length % dataset.n_features !== 0 ||
				input.test_x.length === 0
			)
				throw new Error(`Invalid browser input: ${sha}`);
		}
		if (r.predictions_ref !== null && r.predictions_ref !== undefined) {
			const p = str(r.predictions_ref, 'prediction reference');
			if (p !== `predictions/${sha}.json`) throw new Error(`Invalid prediction path: ${p}`);
			const pred = await readJson(root, p);
			if (pred.case_sha256 !== sha && pred.fixture_sha256 !== sha)
				throw new Error(`Prediction case mismatch: ${p}`);
			if (family === 'numerical') {
				const queryRows = Number((input.query_shape as unknown[])[0]);
				for (const name of ['worker', 'reference']) {
					const value = pred[name];
					if (!value || typeof value !== 'object' || Array.isArray(value)) continue;
					const output = value as JsonObject;
					if (output.predictions !== undefined && output.predictions !== null) {
						const width = r.model_id === 'pca' && name === 'reference' ? 2 : 1;
						if (
							!Array.isArray(output.predictions) ||
							output.predictions.length !== queryRows * width ||
							output.predictions.some(
								(v) =>
									typeof v !== 'string' &&
									typeof v !== 'boolean' &&
									(typeof v !== 'number' || !Number.isFinite(v))
							)
						)
							throw new Error(
								`Invalid numerical prediction dimensions: ${p} ${name}`
							);
						if (
							output.shape !== undefined &&
							(!Array.isArray(output.shape) ||
								!(
									(output.shape.length === 1 &&
										output.shape[0] === queryRows &&
										width === 1) ||
									(output.shape.length === 2 &&
										output.shape[0] === queryRows &&
										output.shape[1] === width)
								))
						)
							throw new Error(`Invalid numerical prediction shape: ${p} ${name}`);
					}
				}
			}
			if (family === 'quality') {
				const i = input as unknown as MaterialisedInput;
				const shapes = object(c.output_shapes, `${p} expected output shapes`),
					expected = shapes.predictions;
				const scalar = r.model_id !== 'pca';
				const validShape = (shape: unknown): shape is number[] =>
					Array.isArray(shape) &&
					(scalar
						? (shape.length === 1 && shape[0] === i.test_rows) ||
							(shape.length === 2 && shape[0] === i.test_rows && shape[1] === 1)
						: shape.length === 2 && shape[0] === i.test_rows && shape[1] === 2);
				if (!validShape(expected))
					throw new Error(`Invalid preregistered prediction shape: ${p}`);
				if (
					JSON.stringify(pred.targets) !== JSON.stringify(i.test_y) ||
					JSON.stringify(pred.class_labels) !== JSON.stringify(i.class_labels) ||
					JSON.stringify(pred.source_row_indices) !== JSON.stringify(c.test_indices)
				)
					throw new Error(`Prediction provenance mismatch: ${p}`);
				for (const name of ['web_ml', 'sklearn']) {
					if (
						(pred[name] === undefined || pred[name] === null) &&
						!['pass', 'warn'].includes(String(r.status))
					)
						continue;
					const output = object(pred[name], `${p} ${name}`),
						shape = output.prediction_shape,
						values = output.predictions;
					if (
						!validShape(shape) ||
						!Array.isArray(values) ||
						shape[0] !== i.test_rows ||
						shape.some((n) => !Number.isSafeInteger(n) || Number(n) < 1) ||
						shape.reduce((a, b) => Number(a) * Number(b), 1) !== values.length ||
						values.some((n) => typeof n !== 'number' || !Number.isFinite(n))
					)
						throw new Error(`Invalid prediction shape or values: ${p} ${name}`);
				}
			}
		} else if (['pass', 'warn'].includes(String(r.status)) && family !== 'browser')
			throw new Error(`Missing raw predictions for ${sha}`);
		if (family === 'browser') {
			const browser = files.some((f) => f.path === `browser-raw/${sha}.json`),
				native = files.some((f) => f.path === `native-raw/${sha}.json`);
			if (['pass', 'warn'].includes(String(r.status)) && (!browser || !native))
				throw new Error(`Missing raw timing evidence for ${sha}`);
			if (
				r.status === 'unsupported' &&
				typeof r.reason === 'string' &&
				r.reason.startsWith('native-only') &&
				!native
			)
				throw new Error(`Missing native timing evidence for ${sha}`);
			if (browser && !files.some((f) => f.path === `memory/${sha}.json`))
				throw new Error(`Missing memory probe evidence for ${sha}`);
			if (
				!Number.isSafeInteger(c.warmups) ||
				Number(c.warmups) < 0 ||
				!Number.isSafeInteger(c.repeats) ||
				Number(c.repeats) < 1
			)
				throw new Error(`Invalid timing schedule for ${sha}`);
			for (const [present, dir, browserRuntime] of [
				[browser, 'browser-raw', true],
				[native, 'native-raw', false]
			] as const) {
				if (!present) continue;
				const path = `${dir}/${sha}.json`,
					raw = await readJson(root, path);
				if (!Array.isArray(raw.rows)) throw new Error(`Missing raw timing rows: ${path}`);
				const counts: Record<string, number> = {
					cold: 1,
					warmup: Number(c.warmups),
					warm: Number(c.repeats),
					...(browserRuntime ? { 'memory-probe': 1 } : {})
				};
				const seenRows = new Set<string>();
				for (const value of raw.rows) {
					const row = object(value, path),
						phase = str(row.phase, 'timing phase'),
						repeat = row.repeat_index;
					if (
						!Object.hasOwn(counts, phase) ||
						!Number.isSafeInteger(repeat) ||
						Number(repeat) < 0 ||
						Number(repeat) >= counts[phase]!
					)
						throw new Error(`Invalid timing identity: ${path}`);
					const key = `${phase}/${repeat}`;
					if (seenRows.has(key))
						throw new Error(`Duplicate timing identity: ${path} ${key}`);
					seenRows.add(key);
				}
				const complete =
					['pass', 'warn'].includes(String(r.status)) ||
					(!browserRuntime &&
						r.status === 'unsupported' &&
						typeof r.reason === 'string' &&
						r.reason.startsWith('native-only'));
				if (complete && seenRows.size !== Object.values(counts).reduce((a, b) => a + b, 0))
					throw new Error(`Incomplete timing schedule: ${path}`);
			}
		}
	}
	if (!Array.isArray(design.cases))
		throw new Error(`${runId}: design omits the expected case schedule`);
	const expected = design.cases.map((raw) => {
		const d = object(raw, 'design case');
		if (family === 'quality') {
			const fold = object(d.fold, 'design fold');
			return JSON.stringify([
				d.model_id,
				d.dataset_sha256,
				fold.repeat_index,
				fold.fold_index
			]);
		}
		if (family === 'numerical') return JSON.stringify([d.model_id, d.case_id]);
		if (family === 'robustness') return JSON.stringify(d.id);
		const fixture = cases.get(String(d.case_sha256));
		if (
			!fixture ||
			['model_id', 'n', 'p', 'warmups', 'repeats'].some((k) => fixture[k] !== d[k])
		)
			throw new Error('Timing case does not match preregistered design');
		return JSON.stringify(d.case_sha256);
	});
	const observed = records.map((r) =>
		family === 'quality'
			? JSON.stringify([r.model_id, r.dataset_sha256, r.repeat_index, r.fold_index])
			: family === 'numerical'
				? JSON.stringify([r.model_id, r.id])
				: family === 'robustness'
					? JSON.stringify(r.id)
					: JSON.stringify(r.case_sha256)
	);
	if (
		expected.length !== observed.length ||
		new Set(expected).size !== expected.length ||
		new Set(observed).size !== observed.length ||
		expected.some((key) => !observed.includes(key))
	)
		throw new Error(`${runId}: incomplete or conflicting preregistered case schedule`);
	for (const f of files.filter((f) => f.path.endsWith('.json'))) await readJson(root, f.path);
	const manifestHash = hashBytes(await readFile(join(root, 'manifest.json'))),
		identity = hashBytes(runId);
	return { root, manifest, runId, identity, manifestHash, files, records, cases };
}
function md(value: unknown): string {
	return String(value ?? '')
		.replaceAll('&', '&amp;')
		.replaceAll('<', '&lt;')
		.replaceAll('>', '&gt;')
		.replaceAll('\\', '\\\\')
		.replaceAll('[', '\\[')
		.replaceAll(']', '\\]')
		.replaceAll('(', '\\(')
		.replaceAll(')', '\\)')
		.replaceAll('`', '\\`')
		.replaceAll('|', '\\|')
		.replaceAll('\r', ' ')
		.replaceAll('\n', ' ');
}
const statuses = ['pass', 'warn', 'fail', 'unsupported', 'not-comparable', 'error'] as const;
const priority: Record<CoverageStatus, number> = {
	'not-run': 0,
	pass: 1,
	'not-comparable': 2,
	unsupported: 3,
	warn: 4,
	fail: 5,
	error: 6
};
const layer = (family: unknown): 'A' | 'B' | 'C' | 'D' =>
	family === 'numerical' ? 'A' : family === 'quality' ? 'B' : family === 'robustness' ? 'C' : 'D';
function numericRecord(v: unknown): Record<string, number | null> {
	const r = object(v, 'metrics');
	const out: Record<string, number | null> = {};
	for (const [k, x] of Object.entries(r)) {
		if (x !== null && (typeof x !== 'number' || !Number.isFinite(x)))
			throw new Error(`Non-finite metric: ${k}`);
		out[k] = x as number | null;
	}
	return out;
}
function configurationHash(c: JsonObject, trainCount: number): string {
	const web = { ...object(c.web_ml_options, 'web-ml options') },
		sklearn =
			c.sklearn_options === null
				? null
				: { ...object(c.sklearn_options, 'scikit-learn options') };
	delete web.randomState;
	if (sklearn) delete sklearn.random_state;
	if (c.model_id === 'logistic-regression' && typeof web.C === 'number' && trainCount > 0)
		web.C = web.C / trainCount;
	if (sklearn && sklearn.batch_size === trainCount) sklearn.batch_size = 'full-batch';
	return sha256Canonical({ web, sklearn });
}
function median(values: number[], p: number): number {
	const s = [...values].sort((a, b) => a - b),
		i = (s.length - 1) * p,
		l = Math.floor(i),
		h = Math.ceil(i);
	return s[l]! + (s[h]! - s[l]!) * (i - l);
}

export async function verifyBundle(root: string): Promise<void> {
	const manifest = await readJson(root, 'bundle-sha256.json');
	if (manifest.algorithm !== 'SHA-256' || !Array.isArray(manifest.files))
		throw new Error('Invalid bundle manifest');
	const expected = manifest.files.map((raw) => {
		const f = object(raw, 'bundle file');
		const path = str(f.path, 'bundle path'),
			sha = str(f.sha256, 'bundle hash');
		if (
			!validRelative(path) ||
			path === 'bundle-sha256.json' ||
			!/^[a-f0-9]{64}$/.test(sha) ||
			!Number.isSafeInteger(f.bytes) ||
			Number(f.bytes) < 0
		)
			throw new Error('Invalid bundle entry');
		return { path, sha256: sha, bytes: Number(f.bytes) };
	});
	if (
		new Set(expected.map((f) => f.path)).size !== expected.length ||
		expected.some((f, i) => i > 0 && expected[i - 1]!.path >= f.path)
	)
		throw new Error('Duplicate or unsorted bundle paths');
	const actual = (await fileInventory(root))
		.filter((f) => f.path !== 'bundle-sha256.json')
		.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
	if (JSON.stringify(actual) !== JSON.stringify(expected))
		throw new Error('Bundle has changed, missing or extra files');
}
async function canonicalOutput(path: string): Promise<string> {
	let current = resolve(path),
		suffix = '';
	for (;;) {
		try {
			return join(await realpath(current), suffix);
		} catch {
			const parent = dirname(current);
			if (parent === current) throw new Error('Cannot resolve output path');
			suffix = join(current.slice(parent.length + 1), suffix);
			current = parent;
		}
	}
}
function overlap(a: string, b: string): boolean {
	return a === b || a.startsWith(b + sep) || b.startsWith(a + sep);
}
export async function generateEvaluationReport(
	config: EvaluationOptions
): Promise<{ output: string; caseCount: number }> {
	if (!config.inputs.length) throw new Error('At least one input directory is required');
	const sources: Source[] = [];
	for (const path of config.inputs) sources.push(await loadSource(path));
	const unique = new Map<string, Source>();
	for (const source of sources) {
		const old = unique.get(source.runId);
		if (old && JSON.stringify(old.files) !== JSON.stringify(source.files))
			throw new Error(`Conflicting duplicate run ID: ${source.runId}`);
		unique.set(source.runId, source);
	}
	const ordered = [...unique.values()].sort((a, b) => a.runId.localeCompare(b.runId)),
		output = await canonicalOutput(config.output);
	for (const s of ordered)
		if (overlap(output, s.root)) throw new Error('Output must not overlap an input directory');
	try {
		await lstat(output);
		throw new Error('Output must be a fresh path');
	} catch (e) {
		if (!(e instanceof Error) || !('code' in e) || e.code !== 'ENOENT') throw e;
	}
	const allRecords = ordered.flatMap((source) =>
		source.records.map((record) => ({
			source,
			record,
			fixture: source.cases.get(String(record.case_sha256))!
		}))
	);
	if (config.models.some((id) => !allRecords.some(({ record }) => record.model_id === id)))
		throw new Error('Requested model is absent from input evidence');
	if (config.datasets.some((id) => !allRecords.some(({ record }) => record.dataset_id === id)))
		throw new Error('Requested dataset is absent from input evidence');
	const selected = allRecords.filter(
		({ record }) =>
			(!config.models.length || config.models.includes(String(record.model_id))) &&
			(!config.datasets.length || config.datasets.includes(String(record.dataset_id)))
	);
	const csv: Record<string, unknown>[] = [],
		plotGroups = new Map<
			string,
			{
				model: string;
				metric: string;
				dataset: string;
				run: string;
				configuration: string;
				values: number[];
			}
		>(),
		pairGroups = new Map<
			string,
			{
				model: string;
				run: string;
				dataset: string;
				sha: string;
				design: string;
				metric: string;
				configuration: string;
				mapping: string;
				preprocessing: string;
				rows: Pair[];
			}
		>();
	const coverage: CoveragePlotRow[] = inventory.models.map((m) => ({
		model: m.id,
		layers: { A: 'not-run', B: 'not-run', C: 'not-run', D: 'not-run' }
	}));
	for (const { source, record: r, fixture: c } of selected) {
		const status = String(r.status) as CoverageStatus,
			model = String(r.model_id),
			cov = coverage.find((x) => x.model === model);
		if (cov) {
			const l = layer(r.family);
			if (priority[status] > priority[cov.layers[l]]) cov.layers[l] = status;
		}
		if (r.family === 'quality') {
			if (!r.sklearn_metrics)
				csv.push({ ...r, implementation: 'web-ml', metric: 'status', value: null });
			for (const [implementation, key] of [
				['web-ml', 'web_ml_metrics'],
				['scikit-learn', 'sklearn_metrics'],
				['baseline', 'baseline_metrics'],
				['paired-diff', 'paired_differences']
			] as const) {
				if (r[key] === null || r[key] === undefined) continue;
				for (const [metric, value] of Object.entries(numericRecord(r[key])))
					csv.push({ ...r, implementation, metric, value });
			}
			const metricNames = Array.isArray(c.metrics) ? c.metrics.map(String) : [];
			for (const metric of metricNames) {
				const web = r.web_ml_metrics
						? (numericRecord(r.web_ml_metrics)[metric] ?? null)
						: null,
					sk = r.sklearn_metrics
						? (numericRecord(r.sklearn_metrics)[metric] ?? null)
						: null,
					train = Array.isArray(c.train_indices) ? c.train_indices.length : 0,
					test = Array.isArray(c.test_indices) ? c.test_indices.length : 0;
				const mapping = object(c.mapping, 'mapping'),
					pre = object(c.preprocessing, 'preprocessing'),
					configuration = configurationHash(c, train),
					key = JSON.stringify([
						source.runId,
						r.design_sha256,
						r.model_id,
						r.dataset_sha256,
						mapping.id,
						configuration,
						metric,
						pre.name
					]);
				let group = pairGroups.get(key);
				if (!group) {
					group = {
						model,
						run: source.runId,
						dataset: String(r.dataset_id),
						sha: String(r.dataset_sha256),
						design: String(r.design_sha256),
						metric,
						configuration,
						mapping: String(mapping.id),
						preprocessing: String(pre.name),
						rows: []
					};
					pairGroups.set(key, group);
				}
				group.rows.push({
					id: String(r.id),
					web,
					sklearn: sk,
					n_train: train,
					n_test: test,
					status: String(r.status)
				});
				if (web !== null && sk !== null && ['pass', 'warn'].includes(String(r.status))) {
					const pkey = JSON.stringify([
						source.runId,
						model,
						r.dataset_sha256,
						configuration,
						metric
					]);
					const plot = plotGroups.get(pkey) ?? {
						model,
						metric,
						dataset: String(r.dataset_id),
						run: source.runId,
						configuration,
						values: []
					};
					plot.values.push(web - sk);
					plotGroups.set(pkey, plot);
				}
			}
		} else if (r.family !== 'browser')
			csv.push({ ...r, implementation: 'web-ml', metric: 'status', value: null });
	}
	const summaries = [...pairGroups.values()]
		.sort((a, b) =>
			JSON.stringify([a.run, a.model, a.dataset, a.metric]).localeCompare(
				JSON.stringify([b.run, b.model, b.dataset, b.metric])
			)
		)
		.map((g) => {
			const s = pairedSummary(g.rows, diagnosticThresholds[g.metric] ?? 0, {
				design_sha256: g.design,
				model_id: g.model,
				dataset_sha256: g.sha,
				mapping_id: g.mapping,
				metric: g.metric,
				preprocessing: g.preprocessing
			});
			return {
				run: g.run,
				configuration: g.configuration,
				dataset: g.dataset,
				...(g.metric in diagnosticThresholds
					? s
					: {
							...s,
							status:
								s.status === 'incomplete'
									? ('incomplete' as const)
									: ('not-defined' as const),
							corrected: null,
							bayesian: null
						})
			};
		});
	const timingGroups = new Map<
		string,
		{
			model: string;
			run: string;
			runtime: 'browser-chromium-web-ml' | 'native-python-sklearn';
			n: number;
			p: number;
			values: number[];
		}
	>();
	for (const { source, record: r } of selected.filter((x) => x.record.family === 'browser')) {
		const sha = String(r.case_sha256);
		for (const [dir, runtime, metric] of [
			['browser-raw', 'browser-chromium-web-ml', 'train_end_to_end_ms'],
			['native-raw', 'native-python-sklearn', 'fit_native_ms']
		] as const) {
			const path = `${dir}/${sha}.json`;
			if (!source.files.some((f) => f.path === path)) continue;
			const raw = await readJson(source.root, path);
			if (!Array.isArray(raw.rows)) throw new Error(`Missing raw timing rows: ${path}`);
			for (const value of raw.rows) {
				const row = object(value, path);
				if (row.phase !== 'warm') continue;
				const v = row[metric];
				if (typeof v !== 'number' || !Number.isFinite(v) || v < 0)
					throw new Error(`Invalid timing value: ${path}`);
				const fixture = source.cases.get(sha)!,
					n = Number(fixture.n),
					p = Number(fixture.p);
				if (!Number.isSafeInteger(n) || n < 1 || !Number.isSafeInteger(p) || p < 1)
					throw new Error('Invalid timing dataset dimensions');
				const key = JSON.stringify([source.runId, r.model_id, runtime, n, p]),
					g = timingGroups.get(key) ?? {
						model: String(r.model_id),
						run: source.runId,
						runtime,
						n,
						p,
						values: []
					};
				g.values.push(v);
				timingGroups.set(key, g);
				csv.push({
					...r,
					implementation:
						runtime === 'browser-chromium-web-ml' ? 'web-ml' : 'scikit-learn',
					metric,
					value: v,
					fold_index: row.repeat_index
				});
			}
		}
	}
	const timingPlots = [...timingGroups.values()].map((g) => ({
		...g,
		median: median(g.values, 0.5),
		q1: median(g.values, 0.25),
		q3: median(g.values, 0.75),
		count: g.values.length
	}));
	const temp = `${output}.partial-${crypto.randomUUID()}`;
	await mkdir(dirname(output), { recursive: true });
	await mkdir(temp, { recursive: false });
	try {
		for (const source of ordered)
			await cp(source.root, join(temp, 'sources', source.identity), {
				recursive: true,
				errorOnExist: true,
				force: false
			});
		await writeFile(join(temp, 'summary.csv'), csvRows(csv));
		await mkdir(join(temp, 'charts'));
		await writeFile(
			join(temp, 'charts', 'quality-differences.svg'),
			renderPairedQualityDiffSvg(
				[...plotGroups.values()].map((p) => ({
					model: `${p.model} / ${p.dataset} / ${p.metric} / ${p.configuration.slice(0, 8)} / ${p.run}`,
					values: p.values
				}))
			)
		);
		await writeFile(
			join(temp, 'charts', 'coverage-matrix.svg'),
			renderCoverageMatrixSvg(coverage)
		);
		if (!timingPlots.length)
			await writeFile(join(temp, 'charts', 'timing-scaling.svg'), renderTimingScalingSvg([]));
		for (const group of [
			...new Set(timingPlots.map((p) => JSON.stringify([p.run, p.model, p.p])))
		].sort()) {
			const [run, model, featureCount] = JSON.parse(group) as [string, string, number];
			const rows: TimingPlotRow[] = timingPlots.filter(
				(p) => p.run === run && p.model === model && p.p === featureCount
			);
			await writeFile(
				join(temp, 'charts', `timing-${hashBytes(group)}.svg`),
				renderTimingScalingSvg(rows, `${model} (p=${featureCount}), ${run}`)
			);
		}
		const counts = statuses
			.map(
				(status) =>
					`${status}: ${selected.filter(({ record }) => record.status === status).length}`
			)
			.join(' · ');
		const lines = [
			'# Evaluation evidence report',
			'',
			'## Provenance',
			'',
			'| Run | Family | Manifest SHA-256 | Source evidence | Environment |',
			'| --- | --- | --- | --- | --- |',
			...ordered.map(
				(s) =>
					`| ${md(s.runId)} | ${md(s.manifest.family)} | ${s.manifestHash} | [manifest](sources/${s.identity}/manifest.json) | ${md(JSON.stringify(s.manifest.environment))} |`
			),
			'',
			'## Coverage',
			'',
			'| Model | A numerical | B quality | C robustness | D browser |',
			'| --- | --- | --- | --- | --- |',
			...coverage.map(
				(c) =>
					`| ${md(c.model)} | ${c.layers.A} | ${c.layers.B} | ${c.layers.C} | ${c.layers.D} |`
			),
			'',
			'## Case status counts',
			'',
			counts,
			''
		];
		for (const status of statuses) {
			lines.push(
				`### ${status}`,
				'',
				'| Run | Model | Dataset | Case | Reason and diagnostics |',
				'| --- | --- | --- | --- | --- |'
			);
			const matching = selected.filter(({ record }) => record.status === status);
			if (!matching.length) lines.push('| — | — | — | — | None |');
			else
				for (const { source, record: r } of matching) {
					const details = Array.isArray(r.diagnostics)
						? r.diagnostics
								.map((d) =>
									typeof d === 'string' ? d : object(d, 'diagnostic').message
								)
								.join('; ')
						: '';
					lines.push(
						`| ${md(source.runId)} | ${md(r.model_id)} | ${md(r.dataset_id)} | ${md(r.id)} | ${md([r.reason, details].filter(Boolean).join('; '))} |`
					);
				}
			lines.push('');
		}
		lines.push(
			'## Paired quality and baselines',
			'',
			'Differences are web-ml minus scikit-learn. The ROPE and warning thresholds are provisional diagnostics, not universal equivalence claims.',
			'',
			'| Run | Model | Dataset | Configuration | Metric | Status | Pairs | Mean | SD | Median | IQR | ROPE | Corrected test | Bayesian summary |',
			'| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |',
			...summaries.map(
				(s) =>
					`| ${md(s.run)} | ${md(s.group.model_id)} | ${md(s.dataset)} | ${s.configuration.slice(0, 12)} | ${md(s.group.metric)} | ${s.status} | ${s.observed_pairs}/${s.expected_pairs} | ${s.mean ?? ''} | ${s.sd ?? ''} | ${s.median ?? ''} | ${s.q1 ?? ''}–${s.q3 ?? ''} | ${s.rope} | ${md(JSON.stringify(s.corrected))} | ${md(JSON.stringify(s.bayesian))} |`
			),
			'',
			'| Model | Dataset | Fold | Baseline metrics |',
			'| --- | --- | --- | --- |',
			...selected
				.filter(({ record }) => record.family === 'quality' && record.baseline_metrics)
				.map(
					({ record: r }) =>
						`| ${md(r.model_id)} | ${md(r.dataset_id)} | ${md(r.repeat_index)}/${md(r.fold_index)} | ${md(JSON.stringify(r.baseline_metrics))} |`
				),
			'',
			'## Robustness',
			'',
			'Robustness results, including known discrepancies, remain visible in the status tables above.',
			'',
			'## Browser and native timings',
			'',
			'Browser end-to-end wall time and native estimator-fit time have different boundaries; they do not establish algorithmic speed ratios. p95 is unstable for n < 20 repeats.',
			'',
			'| Run | Model | Runtime | Dataset size | Features | Repeats | Median ms | IQR ms |',
			'| --- | --- | --- | --- | --- | --- | --- | --- |',
			...timingPlots.map(
				(t) =>
					`| ${md(t.run)} | ${md(t.model)} | ${t.runtime} | ${t.n} | ${t.p} | ${t.count} | ${t.median} | ${t.q1}–${t.q3} |`
			),
			'',
			'## Descriptive subgroup statistics',
			'',
			'These statistics are descriptive and do not constitute a fairness assessment.',
			'',
			'| Model | Dataset | Attribute | Group | Implementation | Count | PPR | TPR | FPR |',
			'| --- | --- | --- | --- | --- | --- | --- | --- | --- |'
		);
		for (const { record: r } of selected)
			if (Array.isArray(r.subgroup_metrics))
				for (const raw of r.subgroup_metrics) {
					const s = object(raw, 'subgroup');
					lines.push(
						`| ${md(r.model_id)} | ${md(r.dataset_id)} | ${md(s.attribute)} | ${md(s.value)} | ${md(s.implementation)} | ${md(s.count)} | ${md(s.ppr)} | ${md(s.tpr)} | ${md(s.fpr)} |`
					);
				}
		lines.push(
			'',
			'## Threats to validity and documented exclusions',
			'',
			'Datasets, mappings, finite sample sizes, implementation differences and recorded exclusions limit generalisation. Correlated resampling summaries are only computed for complete finite paired groups. Browser and native timing boundaries differ; hardware, cache, power and thermal state can vary. The raw source evidence and diagnostics are preserved for reanalysis.',
			''
		);
		await writeFile(join(temp, 'report.md'), lines.join('\n'));
		const files = (await fileInventory(temp)).sort((a, b) =>
			a.path < b.path ? -1 : a.path > b.path ? 1 : 0
		);
		await writeFile(
			join(temp, 'bundle-sha256.json'),
			JSON.stringify({ schema_version: 1, algorithm: 'SHA-256', files }, null, 2) + '\n'
		);
		await verifyBundle(temp);
		await rename(temp, output);
		return { output, caseCount: selected.length };
	} catch (e) {
		await rm(temp, { recursive: true, force: true });
		throw e;
	}
}
if (import.meta.main) {
	try {
		const config = parseCli('report', Bun.argv.slice(2));
		if (config.help) {
			await Bun.stdout.write(
				'Usage: bun run evaluation:report -- --input DIR [--input DIR] --output DIR [--model ID] [--dataset ID] [--format json|csv|md]\n'
			);
			process.exit(0);
		}
		const result = await generateEvaluationReport(config);
		await Bun.stdout.write(
			config.format === 'json'
				? JSON.stringify({ schema_version: 1, ...result }) + '\n'
				: config.format === 'csv'
					? await Bun.file(`${result.output}/summary.csv`).text()
					: await Bun.file(`${result.output}/report.md`).text()
		);
		process.exit(0);
	} catch (e) {
		await Bun.stderr.write(`${e instanceof Error ? e.message : String(e)}\n`);
		process.exit(e && typeof e === 'object' && 'exitCode' in e ? Number(e.exitCode) : 1);
	}
}
