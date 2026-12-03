import { createHash } from 'node:crypto';
import { cpus, arch, platform } from 'node:os';
import packageJson from '../../package.json';
import inventory from '../../specification/public-api/model-specifications/index.json';
import { ORCHESTRATOR_PROTOCOL_VERSION } from '../../src/training/orchestrator-protocol';

export const SCHEMA_VERSION = 1 as const;
export type Label = string | number | boolean;
export type TaskType = 'classification' | 'regression' | 'clustering' | 'dimensionality-reduction';
export type Comparability = 'matched' | 'matched-with-documented-exclusions' | 'not-comparable';
export type Status = 'pass' | 'fail' | 'warn' | 'unsupported' | 'not-comparable' | 'error';

export interface MaterialisedDataset {
	readonly schema_version: 1;
	readonly dataset_id: string;
	readonly task_type: TaskType;
	readonly sha256: string;
	readonly n_samples: number;
	readonly n_features: number;
	readonly target_count: number;
	readonly feature_names: string[];
	readonly target_name: string;
	readonly class_labels: Label[] | null;
	readonly x: number[];
	readonly y: Label[] | null;
	readonly subgroup_attribute: { name: string; values: string[] } | null;
	readonly provenance: {
		source: string;
		license: string;
		generator_seed: number | null;
		notes: string;
		limitations: string;
	};
}
export interface EvaluationCaseManifest {
	readonly schema_version: 1;
	readonly id: string;
	readonly model_id: string;
	readonly family: string;
	readonly dataset_id: string;
	readonly dataset_sha256: string;
	readonly design_sha256: string;
	readonly case_sha256: string;
	readonly input_sha256: string;
	readonly split_seed: number;
	readonly fold_index: number;
	readonly repeat_index: number;
	readonly train_indices: number[];
	readonly test_indices: number[];
	readonly class_labels: Label[] | null;
	readonly preprocessing: {
		name: 'none' | 'standard-scaling';
		fit_scope: 'none' | 'train-only';
		mean: number[] | null;
		scale: number[] | null;
		ddof: 0;
	};
	readonly web_ml_options: Record<string, unknown>;
	readonly sklearn_estimator: string | null;
	readonly sklearn_options: Record<string, unknown> | null;
	readonly comparability: Comparability;
	readonly exclusion_reason: string | null;
	readonly expected_contract: {
		outcome: 'resolve' | 'reject' | 'unsupported';
		error_code: string | null;
		specification_refs: string[];
	};
	readonly stimulus:
		| {
				target: 'training-features' | 'prediction-features' | 'targets' | 'request-option';
				operation:
					'set-nan' | 'set-infinity' | 'remove-rows' | 'replace-width' | 'set-value';
				offset: number | null;
				value: unknown;
		  }[]
		| null;
	readonly metrics: string[];
	readonly output_shapes: Record<string, number[]>;
	readonly mapping: {
		id: string;
		version: string;
		specification_refs: string[];
		exclusions: string[];
	};
	readonly diagnostics_policy_id: string;
	readonly subgroup_attribute: string | null;
	readonly notes: string;
}
export interface Diagnostic {
	code: string;
	severity: 'info' | 'warn' | 'fail' | 'error';
	message: string;
	expected: string | null;
	observed: string | null;
	specification_ref: string | null;
	known_discrepancy: boolean;
}
export interface MaterialisedInput {
	schema_version: 1;
	n_features: number;
	target_count: number;
	train_rows: number;
	test_rows: number;
	train_x: number[];
	test_x: number[];
	train_y: number[] | null;
	test_y: number[] | null;
	class_labels: Label[] | null;
	hash_mode: 'transformed-input' | 'baseline-and-stimulus';
	stimulus: EvaluationCaseManifest['stimulus'];
}
export function validateInput(input: MaterialisedInput, expectedHash: string): void {
	if (
		input.schema_version !== 1 ||
		!Number.isSafeInteger(input.n_features) ||
		input.n_features < 1 ||
		!Number.isSafeInteger(input.target_count) ||
		input.target_count < 0 ||
		!Number.isSafeInteger(input.train_rows) ||
		input.train_rows < 1 ||
		!Number.isSafeInteger(input.test_rows) ||
		input.test_rows < 1
	)
		throw new Error('Invalid input dimensions');
	for (const [array, length] of [
		[input.train_x, input.train_rows * input.n_features],
		[input.test_x, input.test_rows * input.n_features],
		[input.train_y, input.train_rows * input.target_count],
		[input.test_y, input.test_rows * input.target_count]
	] as const)
		if (
			(array === null ? 0 : array.length) !== length ||
			array?.some((x) => !Number.isFinite(x))
		)
			throw new Error('Invalid input shape or values');
	if ((input.hash_mode === 'baseline-and-stimulus') !== (input.stimulus !== null))
		throw new Error('Invalid input hash mode');
	if (sha256Canonical(input) !== expectedHash) throw new Error('Input SHA-256 mismatch');
}
export interface SubgroupMetricRow {
	attribute: string;
	value: string;
	implementation: 'web-ml' | 'scikit-learn';
	count: number;
	positive_label: Label;
	threshold: number;
	tp: number;
	fp: number;
	tn: number;
	fn: number;
	ppr: number | null;
	tpr: number | null;
	fpr: number | null;
	ppr_denominator: number;
	tpr_denominator: number;
	fpr_denominator: number;
	reason: string | null;
	caveat: string;
}
export interface CaseResultRecord {
	schema_version: 1;
	run_id: string;
	id: string;
	case_sha256: string;
	design_sha256: string;
	input_sha256: string;
	model_id: string;
	family: string;
	dataset_id: string;
	dataset_sha256: string;
	split_seed: number | null;
	fold_index: number | null;
	repeat_index: number | null;
	comparability: Comparability;
	status: Status;
	reason: string | null;
	diagnostics: Diagnostic[];
	web_ml_metrics: Record<string, number | null>;
	sklearn_metrics: Record<string, number | null> | null;
	baseline_metrics: Record<string, number | null> | null;
	paired_differences: Record<string, number | null> | null;
	error_measures: Record<string, number | null> | null;
	classification: {
		class_labels: Label[];
		per_class: {
			label: Label;
			support: number;
			precision: number;
			recall: number;
			f1: number;
		}[];
		confusion: { shape: number[]; values: number[] };
		positive_label: Label | null;
	} | null;
	residuals: {
		count: number;
		mean: number;
		sd: number;
		min: number;
		max: number;
		median: number;
	} | null;
	subgroup_metrics: SubgroupMetricRow[] | null;
	predictions_ref: string | null;
}
export interface RunManifest {
	schema_version: 1;
	run_id: string;
	family: string;
	started_utc: string;
	command: string[];
	resolved_config: Record<string, unknown>;
	source: { git_sha: string; dirty: boolean | 'unknown'; package_version: string };
	inventory: { schema_version: number; sha256: string };
	environment: Record<string, string | number>;
	threads: {
		requested_native: number | 'unknown';
		effective_native: number | 'unknown';
		web_ml_policy: string;
		hardware_concurrency: number | 'unknown';
	};
	profile: string;
	seeds: number[];
	budgets: { run_ms: number; case_ms: number; teardown_ms: number };
	datasets: { id: string; sha256: string; path: string }[];
	cases: { id: string; case_sha256: string; path: string }[];
	design_sha256: string;
	protocol_version: number;
	metric_policy_version: string;
	source_runs: { run_id: string; manifest_sha256: string; path: string }[];
}

/** Fields unavailable to non-fold evidence families are explicitly represented. */
export function nonQualityResultFields(): Pick<
	CaseResultRecord,
	| 'split_seed'
	| 'fold_index'
	| 'repeat_index'
	| 'comparability'
	| 'web_ml_metrics'
	| 'sklearn_metrics'
	| 'baseline_metrics'
	| 'paired_differences'
	| 'error_measures'
	| 'classification'
	| 'residuals'
	| 'subgroup_metrics'
	| 'predictions_ref'
> {
	return {
		split_seed: null,
		fold_index: null,
		repeat_index: null,
		comparability: 'matched' as const,
		web_ml_metrics: {},
		sklearn_metrics: null,
		baseline_metrics: null,
		paired_differences: null,
		error_measures: null,
		classification: null,
		residuals: null,
		subgroup_metrics: null,
		predictions_ref: null
	};
}

const record = (v: unknown): v is Record<string, unknown> =>
	typeof v === 'object' && v !== null && !Array.isArray(v);
const string = (v: unknown): v is string => typeof v === 'string' && v.length > 0;
const nullableString = (v: unknown) => v === null || typeof v === 'string';
const hash = (v: unknown) => typeof v === 'string' && /^[a-f0-9]{64}$/.test(v);
const count = (v: unknown) => typeof v === 'number' && Number.isSafeInteger(v) && v >= 0;
const numberOrUnknown = (v: unknown) => v === 'unknown' || count(v);
export function validateRunManifest(v: unknown): asserts v is RunManifest {
	if (!record(v)) throw new Error('Invalid run manifest');
	const s = v.source,
		i = v.inventory,
		e = v.environment,
		t = v.threads,
		b = v.budgets;
	if (
		v.schema_version !== 1 ||
		!string(v.run_id) ||
		!string(v.family) ||
		!string(v.started_utc) ||
		!Array.isArray(v.command) ||
		!v.command.every((x) => typeof x === 'string') ||
		!record(v.resolved_config) ||
		!record(s) ||
		!string(s.git_sha) ||
		!(typeof s.dirty === 'boolean' || s.dirty === 'unknown') ||
		!string(s.package_version) ||
		!record(i) ||
		!count(i.schema_version) ||
		!hash(i.sha256) ||
		!record(e) ||
		![
			'bun',
			'zig',
			'emscripten',
			'python',
			'numpy',
			'scipy',
			'sklearn',
			'os',
			'arch',
			'cpu',
			'logical_concurrency',
			'chromium',
			'playwright_core',
			'browser_executable',
			'browser_flags',
			'browser_build_revision',
			'power_mode',
			'thermal_state'
		].every(
			(k) => typeof e[k] === 'string' || (typeof e[k] === 'number' && Number.isFinite(e[k]))
		) ||
		!record(t) ||
		!numberOrUnknown(t.requested_native) ||
		!numberOrUnknown(t.effective_native) ||
		!string(t.web_ml_policy) ||
		!numberOrUnknown(t.hardware_concurrency) ||
		!string(v.profile) ||
		!Array.isArray(v.seeds) ||
		!v.seeds.every(count) ||
		!record(b) ||
		!count(b.run_ms) ||
		!count(b.case_ms) ||
		!count(b.teardown_ms) ||
		!Array.isArray(v.datasets) ||
		!Array.isArray(v.cases) ||
		!hash(v.design_sha256) ||
		!count(v.protocol_version) ||
		!string(v.metric_policy_version) ||
		!Array.isArray(v.source_runs) ||
		!v.source_runs.every(
			(x) => record(x) && string(x.run_id) && hash(x.manifest_sha256) && string(x.path)
		)
	)
		throw new Error('Invalid run manifest fields');
}
export function validateCaseResult(v: unknown): asserts v is CaseResultRecord {
	if (!record(v)) throw new Error('Invalid case result');
	const metrics = (x: unknown) =>
		record(x) &&
		Object.values(x).every((n) => n === null || (typeof n === 'number' && Number.isFinite(n)));
	const nullableMetrics = (x: unknown) => x === null || metrics(x);
	const finite = (x: unknown) => typeof x === 'number' && Number.isFinite(x);
	const classification = (x: unknown) =>
		x === null ||
		(record(x) &&
			Array.isArray(x.class_labels) &&
			x.class_labels.every(isLabel) &&
			Array.isArray(x.per_class) &&
			x.per_class.every(
				(p) =>
					record(p) &&
					isLabel(p.label) &&
					count(p.support) &&
					finite(p.precision) &&
					finite(p.recall) &&
					finite(p.f1)
			) &&
			record(x.confusion) &&
			Array.isArray(x.confusion.shape) &&
			x.confusion.shape.every(count) &&
			Array.isArray(x.confusion.values) &&
			x.confusion.values.every(count) &&
			(x.positive_label === null || isLabel(x.positive_label)));
	const residuals = (x: unknown) =>
		x === null ||
		(record(x) &&
			count(x.count) &&
			['mean', 'sd', 'min', 'max', 'median'].every((k) => finite(x[k])));
	const subgroup = (x: unknown) =>
		x === null ||
		(Array.isArray(x) &&
			x.every(
				(r) =>
					record(r) &&
					string(r.attribute) &&
					typeof r.value === 'string' &&
					['web-ml', 'scikit-learn'].includes(String(r.implementation)) &&
					count(r.count) &&
					isLabel(r.positive_label) &&
					finite(r.threshold) &&
					[
						'tp',
						'fp',
						'tn',
						'fn',
						'ppr_denominator',
						'tpr_denominator',
						'fpr_denominator'
					].every((k) => count(r[k])) &&
					['ppr', 'tpr', 'fpr'].every((k) => r[k] === null || finite(r[k])) &&
					nullableString(r.reason) &&
					typeof r.caveat === 'string'
			));
	if (
		v.schema_version !== 1 ||
		!['run_id', 'id', 'model_id', 'family', 'dataset_id'].every((k) => string(v[k])) ||
		!['case_sha256', 'design_sha256', 'input_sha256', 'dataset_sha256'].every((k) =>
			hash(v[k])
		) ||
		!['split_seed', 'fold_index', 'repeat_index'].every((k) => v[k] === null || count(v[k])) ||
		!['matched', 'matched-with-documented-exclusions', 'not-comparable'].includes(
			String(v.comparability)
		) ||
		!['pass', 'fail', 'warn', 'unsupported', 'not-comparable', 'error'].includes(
			String(v.status)
		) ||
		!nullableString(v.reason) ||
		!Array.isArray(v.diagnostics) ||
		!v.diagnostics.every(
			(d) =>
				record(d) &&
				string(d.code) &&
				['info', 'warn', 'fail', 'error'].includes(String(d.severity)) &&
				typeof d.message === 'string' &&
				nullableString(d.expected) &&
				nullableString(d.observed) &&
				nullableString(d.specification_ref) &&
				typeof d.known_discrepancy === 'boolean'
		) ||
		!metrics(v.web_ml_metrics) ||
		!['sklearn_metrics', 'baseline_metrics', 'paired_differences', 'error_measures'].every(
			(k) => nullableMetrics(v[k])
		) ||
		!classification(v.classification) ||
		!residuals(v.residuals) ||
		!subgroup(v.subgroup_metrics) ||
		!nullableString(v.predictions_ref)
	)
		throw new Error('Invalid case result fields');
}
export interface TimingRow {
	schema_version: 1;
	run_id: string;
	case_sha256: string;
	input_sha256: string;
	runtime: 'browser-chromium-web-ml' | 'native-python-sklearn';
	model_id: string;
	dataset_id: string;
	n_samples: number;
	n_features: number;
	phase: 'cold' | 'warmup' | 'warm' | 'memory-probe';
	repeat_index: number;
	esm_load_ms: number | 'not-measured';
	client_construct_ms: number | 'not-measured';
	cold_start_ms: number | 'not-measured';
	pure_compute_fit_ms: number | 'not-measured';
	ready_before_fit_ms: number | 'not-measured';
	fit_worker_ms: number | 'not-measured';
	orchestrator_duration_ms: number | 'not-measured';
	train_end_to_end_ms: number | 'not-measured';
	fit_native_ms: number | 'not-measured';
	predict_ms: number | 'not-measured';
	max_frame_gap_ms: number | 'not-measured';
	p95_frame_gap_ms: number | 'not-measured';
	long_frame_count: number | 'not-measured';
	sampled_memory_max_bytes: number | 'not-measured';
	memory_sample_count: number | 'not-measured';
	requested_native_threads: number | 'not-measured';
	effective_native_threads: number | 'not-measured';
	web_ml_worker_policy: string;
	status: Status;
	reason: string | null;
}

export function canonicalJson(value: unknown): string {
	if (value === null || typeof value === 'string' || typeof value === 'boolean')
		return JSON.stringify(value);
	if (typeof value === 'number' && Number.isFinite(value)) return JSON.stringify(value);
	if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
	if (typeof value === 'object' && value !== null) {
		const record = value as Record<string, unknown>;
		return `{${Object.keys(record)
			.sort()
			.map((key) => `${JSON.stringify(key)}:${canonicalJson(record[key])}`)
			.join(',')}}`;
	}
	throw new Error('Canonical JSON requires finite JSON values');
}
export function sha256Canonical(value: unknown): string {
	return createHash('sha256').update(canonicalJson(value)).digest('hex');
}
export function datasetHash(dataset: MaterialisedDataset): string {
	const { sha256: _hash, ...body } = dataset;
	return sha256Canonical(body);
}
export function caseHash(manifest: EvaluationCaseManifest): string {
	const { case_sha256: _hash, ...body } = manifest;
	return sha256Canonical(body);
}
const isLabel = (v: unknown): v is Label =>
	typeof v === 'string' ||
	typeof v === 'boolean' ||
	(typeof v === 'number' && Number.isFinite(v));
export function validateDataset(d: MaterialisedDataset): void {
	if (
		d.schema_version !== 1 ||
		!['classification', 'regression', 'clustering', 'dimensionality-reduction'].includes(
			d.task_type
		) ||
		!d.dataset_id ||
		!Number.isSafeInteger(d.n_samples) ||
		d.n_samples < 1 ||
		!Number.isSafeInteger(d.n_features) ||
		d.n_features < 1 ||
		!Number.isSafeInteger(d.target_count) ||
		d.target_count < 0
	)
		throw new Error('Invalid dataset metadata or schema');
	if (
		!d.provenance ||
		!d.provenance.source ||
		!d.provenance.license ||
		typeof d.provenance.notes !== 'string' ||
		typeof d.provenance.limitations !== 'string' ||
		(d.provenance.generator_seed !== null &&
			(!Number.isSafeInteger(d.provenance.generator_seed) ||
				d.provenance.generator_seed < 0 ||
				d.provenance.generator_seed > 0xffffffff))
	)
		throw new Error('Invalid dataset provenance');
	if (
		d.feature_names.length !== d.n_features ||
		d.feature_names.some((x) => !x) ||
		!d.target_name ||
		d.x.length !== d.n_samples * d.n_features ||
		d.x.some((x) => !Number.isFinite(x))
	)
		throw new Error('Invalid dataset feature shape or values');
	if (
		d.y !== null &&
		(d.y.length !== d.n_samples * d.target_count || d.y.some((x) => !isLabel(x)))
	)
		throw new Error('Invalid dataset target shape or values');
	if (
		d.class_labels &&
		(new Set(d.class_labels.map((x) => `${typeof x}:${String(x)}`)).size !==
			d.class_labels.length ||
			d.class_labels.some((x) => !isLabel(x)))
	)
		throw new Error('Invalid class labels');
	if (
		d.task_type === 'classification' &&
		(!d.y ||
			!d.class_labels ||
			d.target_count !== 1 ||
			d.y.some((y) => !d.class_labels!.some((c) => c === y)))
	)
		throw new Error('Invalid classification targets');
	if (d.task_type === 'regression' && (!d.y || d.y.some((x) => typeof x !== 'number')))
		throw new Error('Invalid regression targets');
	if (
		(d.task_type === 'clustering' || d.task_type === 'dimensionality-reduction') &&
		(d.y !== null || d.target_count !== 0)
	)
		throw new Error('Invalid unsupervised targets');
	if (
		d.subgroup_attribute &&
		(!d.subgroup_attribute.name ||
			d.subgroup_attribute.values.length !== d.n_samples ||
			d.subgroup_attribute.values.some((v) => typeof v !== 'string'))
	)
		throw new Error('Invalid subgroup');
	if (datasetHash(d) !== d.sha256) throw new Error('Dataset SHA-256 mismatch');
}
export function validateCaseManifest(c: EvaluationCaseManifest, d: MaterialisedDataset): void {
	validateDataset(d);
	if (
		c.schema_version !== 1 ||
		!c.id ||
		!c.model_id ||
		!c.family ||
		c.dataset_id !== d.dataset_id ||
		c.dataset_sha256 !== d.sha256 ||
		!/^[a-f0-9]{64}$/.test(c.design_sha256) ||
		!/^[a-f0-9]{64}$/.test(c.input_sha256) ||
		caseHash(c) !== c.case_sha256
	)
		throw new Error('Case schema or SHA-256 mismatch');
	if (
		!['matched', 'matched-with-documented-exclusions', 'not-comparable'].includes(
			c.comparability
		) ||
		!['resolve', 'reject', 'unsupported'].includes(c.expected_contract.outcome) ||
		!['none', 'standard-scaling'].includes(c.preprocessing.name) ||
		c.preprocessing.ddof !== 0 ||
		!Array.isArray(c.metrics) ||
		!c.mapping.id ||
		!c.mapping.version ||
		!c.diagnostics_policy_id ||
		!Number.isSafeInteger(c.split_seed) ||
		c.split_seed < 0 ||
		c.split_seed > 0xffffffff ||
		!Number.isSafeInteger(c.fold_index) ||
		c.fold_index < 0 ||
		!Number.isSafeInteger(c.repeat_index) ||
		c.repeat_index < 0
	)
		throw new Error('Invalid case contract');
	if (c.comparability === 'not-comparable' && !c.exclusion_reason)
		throw new Error('Missing comparability exclusion reason');
	if (
		c.preprocessing.name === 'none' &&
		(c.preprocessing.fit_scope !== 'none' ||
			c.preprocessing.mean !== null ||
			c.preprocessing.scale !== null)
	)
		throw new Error('Invalid untransformed preprocessing');
	const all = [...c.train_indices, ...c.test_indices];
	if (
		!c.train_indices.length ||
		!c.test_indices.length ||
		all.length !== d.n_samples ||
		new Set(all).size !== all.length ||
		all.some((i) => !Number.isSafeInteger(i) || i < 0 || i >= d.n_samples)
	)
		throw new Error('Invalid, overlapping, duplicate or incomplete partition indices');
	if (
		d.task_type === 'classification' &&
		c.model_id !== 'k-means' &&
		c.model_id !== 'pca' &&
		(!c.class_labels ||
			canonicalJson(c.class_labels) !== canonicalJson(d.class_labels) ||
			c.class_labels.some((label) => !c.train_indices.some((i) => d.y![i] === label)))
	)
		throw new Error('Missing classifier training class');
	if (
		c.preprocessing.name === 'standard-scaling' &&
		(c.preprocessing.fit_scope !== 'train-only' ||
			c.preprocessing.mean?.length !== d.n_features ||
			c.preprocessing.scale?.length !== d.n_features ||
			c.preprocessing.mean.some((x) => !Number.isFinite(x)) ||
			c.preprocessing.scale.some((x) => !Number.isFinite(x) || x <= 0))
	)
		throw new Error('Invalid preprocessing shape');
	if (
		Object.values(c.output_shapes).some((shape) =>
			shape.some((n) => !Number.isSafeInteger(n) || n < 0)
		)
	)
		throw new Error('Invalid output shape');
	if (c.output_shapes.predictions && c.output_shapes.predictions[0] !== c.test_indices.length)
		throw new Error('Prediction row count mismatch');
}
function commandOutput(command: string[]): string {
	try {
		const result = Bun.spawnSync(command, { stdout: 'pipe', stderr: 'ignore' });
		return result.exitCode === 0 ? new TextDecoder().decode(result.stdout).trim() : 'unknown';
	} catch {
		return 'unknown';
	}
}
export function collectRunManifest(
	config: Omit<
		RunManifest,
		'schema_version' | 'environment' | 'source' | 'inventory' | 'protocol_version'
	>
): RunManifest {
	const gitSha = commandOutput(['git', 'rev-parse', 'HEAD']);
	const dirty = commandOutput(['git', 'status', '--porcelain']);
	return {
		...config,
		schema_version: 1,
		protocol_version: ORCHESTRATOR_PROTOCOL_VERSION,
		source: {
			git_sha: gitSha,
			dirty: dirty === 'unknown' ? 'unknown' : dirty.length > 0,
			package_version: packageJson.version
		},
		inventory: { schema_version: inventory.schemaVersion, sha256: sha256Canonical(inventory) },
		environment: {
			bun: Bun.version,
			zig: commandOutput(['zig', 'version']),
			emscripten: commandOutput(['emcc', '--version']).split('\n')[0]!,
			python: 'unknown',
			numpy: 'unknown',
			scipy: 'unknown',
			sklearn: 'unknown',
			os: platform(),
			arch: arch(),
			cpu: cpus()[0]?.model ?? 'unknown',
			logical_concurrency: cpus().length || 'unknown',
			chromium: 'unknown',
			playwright_core: 'unknown',
			browser_executable: 'unknown',
			browser_flags: 'unknown',
			browser_build_revision: 'unknown',
			power_mode: 'unknown',
			thermal_state: 'unknown'
		}
	};
}
/** Persist canonical evidence under a content-addressed, caller-controlled relative path. */
export async function persistEvidence(
	root: string,
	kind: 'datasets' | 'cases' | 'inputs',
	value: unknown,
	hash: string
): Promise<string> {
	if (!/^[a-f0-9]{64}$/.test(hash)) throw new Error('Invalid evidence hash');
	const actual =
		kind === 'datasets'
			? datasetHash(value as MaterialisedDataset)
			: kind === 'cases'
				? caseHash(value as EvaluationCaseManifest)
				: sha256Canonical(value);
	if (actual !== hash) throw new Error(`Evidence SHA-256 mismatch: ${kind}/${hash}`);
	const path = `${kind}/${hash}.json`;
	const bytes = canonicalJson(value) + '\n';
	const file = Bun.file(`${root}/${path}`);
	if (await file.exists()) {
		if ((await file.text()) !== bytes) throw new Error(`Conflicting evidence: ${path}`);
	} else await Bun.write(file, bytes);
	return path;
}
export async function readEvidence(root: string, relativePath: string): Promise<unknown> {
	if (!/^(datasets|cases|inputs)\/[a-f0-9]{64}\.json$/.test(relativePath))
		throw new Error(`Invalid evidence path: ${relativePath}`);
	const file = Bun.file(`${root}/${relativePath}`);
	if (!(await file.exists())) throw new Error(`Missing evidence: ${relativePath}`);
	const value: unknown = await file.json();
	const [kind, filename] = relativePath.split('/');
	const expected = filename!.slice(0, -5);
	const actual =
		kind === 'datasets'
			? datasetHash(value as MaterialisedDataset)
			: kind === 'cases'
				? caseHash(value as EvaluationCaseManifest)
				: sha256Canonical(value);
	if (actual !== expected) throw new Error(`Evidence SHA-256 mismatch: ${relativePath}`);
	return value;
}
export async function persistDesign(root: string, design: unknown): Promise<string> {
	const hash = sha256Canonical(design);
	const file = Bun.file(`${root}/design.json`),
		bytes = canonicalJson(design) + '\n';
	if (await file.exists()) {
		if ((await file.text()) !== bytes) throw new Error('Conflicting design.json');
	} else await Bun.write(file, bytes);
	return hash;
}
export async function validateEvidenceReferences(
	root: string,
	c: EvaluationCaseManifest
): Promise<void> {
	const designFile = Bun.file(`${root}/design.json`);
	if (
		!(await designFile.exists()) ||
		sha256Canonical(await designFile.json()) !== c.design_sha256
	)
		throw new Error('Missing or mismatched design.json');
	const d = (await readEvidence(
		root,
		`datasets/${c.dataset_sha256}.json`
	)) as MaterialisedDataset;
	validateCaseManifest(c, d);
	const savedCase = await readEvidence(root, `cases/${c.case_sha256}.json`);
	if (canonicalJson(savedCase) !== canonicalJson(c)) throw new Error('Case reference mismatch');
	const input = (await readEvidence(root, `inputs/${c.input_sha256}.json`)) as MaterialisedInput;
	validateInput(input, c.input_sha256);
	if (
		input.train_rows !== c.train_indices.length ||
		input.test_rows !== c.test_indices.length ||
		input.n_features !== d.n_features ||
		input.target_count !==
			(c.model_id === 'k-means' || c.model_id === 'pca' ? 0 : d.target_count) ||
		canonicalJson(input.class_labels) !== canonicalJson(c.class_labels)
	)
		throw new Error('Evidence input does not match case dimensions or class axis');
}
