import { describe, expect, test } from 'bun:test';
import { cp, mkdir, mkdtemp, readFile, rm, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseCli } from './cli';
import { buildSynthetic, makeFolds } from './datasets';
import {
	caseHash,
	datasetHash,
	sha256Canonical,
	collectRunManifest,
	nonQualityResultFields,
	type EvaluationCaseManifest,
	type MaterialisedInput
} from './manifest';
import { generateEvaluationReport, verifyBundle } from './report';
import {
	renderCoverageMatrixSvg,
	renderPairedQualityDiffSvg,
	renderTimingScalingSvg
} from './svg-charts';

function fixtureManifest(run_id: string, family: string, design_sha256: string) {
	return collectRunManifest({
		run_id,
		family,
		design_sha256,
		started_utc: '2026-01-01T00:00:00Z',
		command: [],
		resolved_config: {},
		threads: {
			requested_native: 'unknown',
			effective_native: 'unknown',
			web_ml_policy: 'fixture',
			hardware_concurrency: 'unknown'
		},
		profile: 'fixture',
		seeds: [],
		budgets: { run_ms: 0, case_ms: 0, teardown_ms: 0 },
		datasets: [],
		cases: [],
		metric_policy_version: 'fixture',
		source_runs: []
	});
}

async function source(root: string): Promise<string> {
	const path = join(root, 'source');
	await mkdir(path, { recursive: true });
	const original = buildSynthetic('synthetic-linear-v1', 17),
		base = { ...original, dataset_id: '../<script>&"\n|label', sha256: '' },
		dataset = { ...base, sha256: datasetHash(base) };
	const statuses = ['pass', 'warn', 'fail', 'unsupported', 'not-comparable', 'error'];
	const design = {
			schema_version: 1,
			name: 'fixed design',
			cases: statuses.map((status) => ({ id: `../<script>&"\n|${status}` }))
		},
		design_sha256 = sha256Canonical(design),
		run_id = '../<script>&"\n|run';
	await Bun.write(`${path}/design.json`, JSON.stringify(design));
	await Bun.write(`${path}/datasets/${dataset.sha256}.json`, JSON.stringify(dataset));
	const cases = [] as { id: string; case_sha256: string; path: string }[],
		records: Record<string, unknown>[] = [];
	for (const status of statuses) {
		const input = {
				schema_version: 1,
				hash_mode: 'baseline-and-stimulus',
				dataset_sha256: dataset.sha256,
				query: [dataset.x.slice(0, dataset.n_features)],
				stimulus: null
			},
			input_sha256 = sha256Canonical(input),
			c = {
				schema_version: 1,
				id: `../<script>&"\n|${status}`,
				model_id: 'linear-regression',
				dataset_sha256: dataset.sha256,
				input_sha256,
				stimulus: null
			},
			case_sha256 = sha256Canonical(c);
		await Bun.write(`${path}/inputs/${input_sha256}.json`, JSON.stringify(input));
		await Bun.write(`${path}/cases/${case_sha256}.json`, JSON.stringify(c));
		const prediction = `predictions/${case_sha256}.json`;
		await Bun.write(
			`${path}/${prediction}`,
			JSON.stringify({ schema_version: 1, case_sha256, observation: { outcome: 'resolve' } })
		);
		cases.push({ id: c.id, case_sha256, path: `cases/${case_sha256}.json` });
		records.push({
			...nonQualityResultFields(),
			schema_version: 1,
			run_id,
			id: c.id,
			model_id: c.model_id,
			dataset_id: dataset.dataset_id,
			dataset_sha256: dataset.sha256,
			case_sha256,
			input_sha256,
			design_sha256,
			family: 'robustness',
			status,
			reason: '<script>&"\n|reason',
			diagnostics: [],
			predictions_ref: prediction
		});
	}
	await Bun.write(
		`${path}/manifest.json`,
		JSON.stringify({
			...fixtureManifest(run_id, 'robustness', design_sha256),
			datasets: [
				{
					id: dataset.dataset_id,
					sha256: dataset.sha256,
					path: `datasets/${dataset.sha256}.json`
				}
			],
			cases
		})
	);
	await Bun.write(`${path}/cases.jsonl`, records.map((r) => JSON.stringify(r)).join('\n') + '\n');
	return path;
}
async function qualitySource(root: string): Promise<string> {
	const path = join(root, 'quality'),
		d = buildSynthetic('synthetic-linear-v1', 17),
		folds = makeFolds(d.n_samples, 3, [17]),
		run_id = 'quality-fixture';
	const design = {
			schema_version: 1,
			cases: folds.map((fold) => ({
				model_id: 'linear-regression',
				dataset_sha256: d.sha256,
				fold
			}))
		},
		design_sha256 = sha256Canonical(design),
		refs: Record<string, unknown>[] = [],
		records: Record<string, unknown>[] = [];
	await Bun.write(`${path}/design.json`, JSON.stringify(design));
	await Bun.write(`${path}/datasets/${d.sha256}.json`, JSON.stringify(d));
	for (const [index, fold] of folds.entries()) {
		const take = (rows: number[]) =>
			rows.flatMap((i) => d.x.slice(i * d.n_features, (i + 1) * d.n_features));
		const input: MaterialisedInput = {
				schema_version: 1,
				n_features: d.n_features,
				target_count: 1,
				train_rows: fold.train_indices.length,
				test_rows: fold.test_indices.length,
				train_x: take(fold.train_indices),
				test_x: take(fold.test_indices),
				train_y: fold.train_indices.map((i) => Number(d.y![i])),
				test_y: fold.test_indices.map((i) => Number(d.y![i])),
				class_labels: null,
				hash_mode: 'transformed-input',
				stimulus: null
			},
			input_sha256 = sha256Canonical(input);
		const c: EvaluationCaseManifest = {
			schema_version: 1,
			id: `fold-${index}`,
			model_id: 'linear-regression',
			family: 'quality',
			dataset_id: d.dataset_id,
			dataset_sha256: d.sha256,
			design_sha256,
			case_sha256: '',
			input_sha256,
			...fold,
			class_labels: null,
			preprocessing: { name: 'none', fit_scope: 'none', mean: null, scale: null, ddof: 0 },
			web_ml_options: {},
			sklearn_estimator: 'LinearRegression',
			sklearn_options: {},
			comparability: 'matched',
			exclusion_reason: null,
			expected_contract: { outcome: 'resolve', error_code: null, specification_refs: [] },
			stimulus: null,
			metrics: ['r2'],
			output_shapes: { predictions: [fold.test_indices.length] },
			mapping: { id: 'linear', version: '1', specification_refs: [], exclusions: [] },
			diagnostics_policy_id: 'diagnostic-v1',
			subgroup_attribute: null,
			notes: ''
		};
		const saved = { ...c, case_sha256: caseHash(c) },
			sha = saved.case_sha256;
		await Bun.write(`${path}/inputs/${input_sha256}.json`, JSON.stringify(input));
		await Bun.write(`${path}/cases/${sha}.json`, JSON.stringify(saved));
		const prediction = `predictions/${sha}.json`,
			mean = input.test_y!.reduce((a, b) => a + b, 0) / input.test_rows;
		const predicted = (loss: number) =>
			input.test_y!.map((v) => v + (v - mean) * Math.sqrt(loss));
		if (index < 2)
			await Bun.write(
				`${path}/${prediction}`,
				JSON.stringify({
					schema_version: 1,
					case_sha256: sha,
					source_row_indices: fold.test_indices,
					targets: input.test_y,
					class_labels: null,
					web_ml: { predictions: predicted(0.1), prediction_shape: [input.test_rows] },
					sklearn: { predictions: predicted(0.2), prediction_shape: [input.test_rows] }
				})
			);
		refs.push({ id: c.id, case_sha256: sha, path: `cases/${sha}.json` });
		records.push({
			...nonQualityResultFields(),
			schema_version: 1,
			run_id,
			id: c.id,
			model_id: c.model_id,
			dataset_id: d.dataset_id,
			dataset_sha256: d.sha256,
			case_sha256: sha,
			input_sha256,
			design_sha256,
			split_seed: fold.split_seed,
			repeat_index: fold.repeat_index,
			fold_index: fold.fold_index,
			family: 'quality',
			status: index === 2 ? 'error' : 'pass',
			reason: index === 2 ? 'reference failed' : null,
			diagnostics: [],
			web_ml_metrics: index === 2 ? {} : { r2: 0.9 },
			sklearn_metrics: index === 2 ? null : { r2: 0.8 },
			baseline_metrics: index === 2 ? null : { r2: 0 },
			paired_differences: index === 2 ? null : { r2: 0.1 },
			predictions_ref: index === 2 ? null : prediction
		});
	}
	await Bun.write(
		`${path}/manifest.json`,
		JSON.stringify({
			...fixtureManifest(run_id, 'quality', design_sha256),
			datasets: [{ id: d.dataset_id, sha256: d.sha256, path: `datasets/${d.sha256}.json` }],
			cases: refs
		})
	);
	await Bun.write(`${path}/cases.jsonl`, records.map((r) => JSON.stringify(r)).join('\n') + '\n');
	return path;
}
describe('evaluation report', () => {
	test.skipIf(!process.env.WEB_ML_EVALUATION_PCA_INPUT)(
		'requires the preregistered two-component PCA shape',
		async () => {
			const root = await mkdtemp(join(tmpdir(), 'evaluation-pca-shape-'));
			try {
				const input = join(root, 'source');
				await cp(process.env.WEB_ML_EVALUATION_PCA_INPUT!, input, { recursive: true });
				expect(
					(
						await generateEvaluationReport(
							parseCli('report', ['--input', input, '--output', join(root, 'valid')])
						)
					).caseCount
				).toBe(3);
				const row = JSON.parse(
					(await Bun.file(join(input, 'cases.jsonl')).text()).trim().split('\n')[0]!
				);
				const path = join(input, row.predictions_ref),
					pred = await Bun.file(path).json(),
					n = pred.web_ml.prediction_shape[0];
				pred.web_ml.prediction_shape = [n];
				pred.web_ml.predictions = pred.web_ml.predictions.filter(
					(_: number, i: number) => i % 2 === 0
				);
				await Bun.write(path, JSON.stringify(pred));
				await expect(
					generateEvaluationReport(
						parseCli('report', ['--input', input, '--output', join(root, 'bad')])
					)
				).rejects.toThrow('Invalid prediction shape');
			} finally {
				await rm(root, { recursive: true, force: true });
			}
		},
		30000
	);
	test.skipIf(!process.env.WEB_ML_EVALUATION_BROWSER_INPUT)(
		'accepts real complete browser schedules and rejects duplicate browser repeats',
		async () => {
			const root = await mkdtemp(join(tmpdir(), 'evaluation-browser-schedule-'));
			try {
				const input = join(root, 'source');
				await cp(process.env.WEB_ML_EVALUATION_BROWSER_INPUT!, input, { recursive: true });
				expect(
					(
						await generateEvaluationReport(
							parseCli('report', ['--input', input, '--output', join(root, 'valid')])
						)
					).caseCount
				).toBe(3);
				const row = JSON.parse(
					(await Bun.file(join(input, 'cases.jsonl')).text()).trim().split('\n')[0]!
				);
				const path = join(input, 'browser-raw', `${row.case_sha256}.json`),
					raw = await Bun.file(path).json();
				const warm = raw.rows.find(
					(r: { phase: string; repeat_index: number }) =>
						r.phase === 'warm' && r.repeat_index === 0
				);
				raw.rows.push(warm);
				await Bun.write(path, JSON.stringify(raw));
				await expect(
					generateEvaluationReport(
						parseCli('report', ['--input', input, '--output', join(root, 'bad')])
					)
				).rejects.toThrow('Duplicate timing identity');
				expect(await Bun.file(join(root, 'bad', 'report.md')).exists()).toBe(false);
			} finally {
				await rm(root, { recursive: true, force: true });
			}
		},
		30000
	);
	test.skipIf(!process.env.WEB_ML_EVALUATION_TEST_INPUTS)(
		'rejects altered prediction widths and duplicate timing repeats while retaining failed partial runs',
		async () => {
			const paths = JSON.parse(process.env.WEB_ML_EVALUATION_TEST_INPUTS!) as string[];
			const root = await mkdtemp(join(tmpdir(), 'evaluation-nested-schema-'));
			try {
				const quality = join(root, 'quality');
				await cp(paths[1]!, quality, { recursive: true });
				const qRecords = (await Bun.file(join(quality, 'cases.jsonl')).text())
					.trim()
					.split('\n')
					.map((line) => JSON.parse(line));
				const predictionPath = join(
						quality,
						qRecords.find((r: { fold_index: number }) => r.fold_index === 0)
							.predictions_ref
					),
					pred = await Bun.file(predictionPath).json();
				const n = pred.web_ml.prediction_shape[0];
				expect(n).toBe(67);
				pred.web_ml.prediction_shape = [n, 1];
				await Bun.write(predictionPath, JSON.stringify(pred));
				expect(
					(
						await generateEvaluationReport(
							parseCli('report', [
								'--input',
								quality,
								'--output',
								join(root, 'scalar-matrix')
							])
						)
					).caseCount
				).toBe(3);
				pred.web_ml.prediction_shape = [n, 2];
				pred.web_ml.predictions = pred.web_ml.predictions.flatMap((v: number) => [v, v]);
				await Bun.write(predictionPath, JSON.stringify(pred));
				const qOut = join(root, 'invalid-quality');
				await expect(
					generateEvaluationReport(
						parseCli('report', ['--input', quality, '--output', qOut])
					)
				).rejects.toThrow('Invalid prediction shape');
				expect(await Bun.file(join(qOut, 'report.md')).exists()).toBe(false);
				pred.web_ml.prediction_shape = [n];
				pred.web_ml.predictions = pred.web_ml.predictions.filter(
					(_: number, i: number) => i % 2 === 0
				);
				delete pred.sklearn;
				await Bun.write(predictionPath, JSON.stringify(pred));
				const qRecord = qRecords.find((r: { fold_index: number }) => r.fold_index === 0);
				qRecord.status = 'error';
				qRecord.reason = 'reference-error';
				await Bun.write(
					join(quality, 'cases.jsonl'),
					qRecords.map((r) => JSON.stringify(r)).join('\n') + '\n'
				);
				expect(
					(
						await generateEvaluationReport(
							parseCli('report', [
								'--input',
								quality,
								'--output',
								join(root, 'partial-quality')
							])
						)
					).caseCount
				).toBe(3);
				const numerical = join(root, 'numerical');
				await cp(paths[0]!, numerical, { recursive: true });
				const nRecord = JSON.parse(
					(await Bun.file(join(numerical, 'cases.jsonl')).text()).trim().split('\n')[0]!
				);
				const nPath = join(numerical, nRecord.predictions_ref),
					nPred = await Bun.file(nPath).json();
				nPred.worker.predictions.push(nPred.worker.predictions[0]);
				await Bun.write(nPath, JSON.stringify(nPred));
				await expect(
					generateEvaluationReport(
						parseCli('report', [
							'--input',
							numerical,
							'--output',
							join(root, 'invalid-numerical')
						])
					)
				).rejects.toThrow('Invalid numerical prediction dimensions');

				const browser = join(root, 'browser');
				await cp(paths[3]!, browser, { recursive: true });
				const casesPath = join(browser, 'cases.jsonl'),
					lines = (await Bun.file(casesPath).text()).trim().split('\n'),
					record = JSON.parse(lines[0]!);
				const rawPath = join(browser, 'native-raw', `${record.case_sha256}.json`),
					raw = await Bun.file(rawPath).json();
				const warm = raw.rows.find(
					(row: { phase: string; repeat_index: number }) =>
						row.phase === 'warm' && row.repeat_index === 0
				);
				raw.rows.push({ ...warm });
				await Bun.write(rawPath, JSON.stringify(raw));
				const bad = join(root, 'duplicate');
				await expect(
					generateEvaluationReport(
						parseCli('report', ['--input', browser, '--output', bad])
					)
				).rejects.toThrow('Duplicate timing identity');
				expect(await Bun.file(join(bad, 'report.md')).exists()).toBe(false);
				raw.rows.pop();
				raw.rows.pop();
				await Bun.write(rawPath, JSON.stringify(raw));
				await expect(
					generateEvaluationReport(
						parseCli('report', [
							'--input',
							browser,
							'--output',
							join(root, 'incomplete')
						])
					)
				).rejects.toThrow('Incomplete timing schedule');
				record.status = 'error';
				record.reason = 'case-timeout';
				lines[0] = JSON.stringify(record);
				await Bun.write(casesPath, lines.join('\n') + '\n');
				const partial = join(root, 'partial');
				expect(
					(
						await generateEvaluationReport(
							parseCli('report', ['--input', browser, '--output', partial])
						)
					).caseCount
				).toBe(3);
				const report = await Bun.file(join(partial, 'report.md')).text();
				expect(report).toContain('case-timeout');
				expect(report).toContain('| 4 |');
				raw.rows.push({ ...warm });
				await Bun.write(rawPath, JSON.stringify(raw));
				await expect(
					generateEvaluationReport(
						parseCli('report', [
							'--input',
							browser,
							'--output',
							join(root, 'partial-duplicate')
						])
					)
				).rejects.toThrow('Duplicate timing identity');
				await unlink(rawPath);
				expect(
					(
						await generateEvaluationReport(
							parseCli('report', [
								'--input',
								browser,
								'--output',
								join(root, 'missing-after-timeout')
							])
						)
					).caseCount
				).toBe(3);
			} finally {
				await rm(root, { recursive: true, force: true });
			}
		},
		30000
	);
	test.skipIf(!process.env.WEB_ML_EVALUATION_TEST_INPUTS)(
		'rejects corrupt fields in copied real A–D producer bundles',
		async () => {
			const paths = JSON.parse(process.env.WEB_ML_EVALUATION_TEST_INPUTS!) as string[];
			expect(paths).toHaveLength(4);
			const root = await mkdtemp(join(tmpdir(), 'evaluation-real-schema-'));
			try {
				for (const [i, path] of paths.entries()) {
					const input = join(root, `source-${i}`);
					await cp(path, input, { recursive: true });
					const manifestPath = join(input, 'manifest.json'),
						casesPath = join(input, 'cases.jsonl');
					const manifest = JSON.parse(await readFile(manifestPath, 'utf8')) as Record<
						string,
						unknown
					>;
					const lines = (await readFile(casesPath, 'utf8')).trim().split('\n'),
						first = JSON.parse(lines[0]!) as Record<string, unknown>;
					const output = join(root, `report-${i}`);
					await generateEvaluationReport(
						parseCli('report', ['--input', input, '--output', output])
					);
					if (i === 3) {
						const charts = Array.from(
							new Bun.Glob('timing-*.svg').scanSync({ cwd: join(output, 'charts') })
						);
						expect(charts.length).toBeGreaterThan(0);
						const svg = await Bun.file(join(output, 'charts', charts[0]!)).text();
						expect(svg).toContain('Browser Chromium web-ml: end-to-end training (ms)');
						expect(svg).toContain('Native Python scikit-learn: estimator fit (ms)');
						expect(svg).toContain(
							'Different runtime boundaries; not a direct fit-time comparison.'
						);
					}
					await rm(output, { recursive: true, force: true });
					for (const key of [
						'schema_version',
						'run_id',
						'family',
						'started_utc',
						'command',
						'resolved_config',
						'source',
						'inventory',
						'environment',
						'threads',
						'profile',
						'seeds',
						'budgets',
						'datasets',
						'cases',
						'design_sha256',
						'protocol_version',
						'metric_policy_version',
						'source_runs'
					]) {
						for (const malformed of [false, true]) {
							const altered = { ...manifest };
							if (malformed) altered[key] = true;
							else delete altered[key];
							await writeFile(manifestPath, JSON.stringify(altered));
							await expect(
								generateEvaluationReport(
									parseCli('report', ['--input', input, '--output', output])
								)
							).rejects.toThrow();
						}
					}
					await writeFile(manifestPath, JSON.stringify(manifest));
					for (const key of [
						'schema_version',
						'run_id',
						'id',
						'case_sha256',
						'design_sha256',
						'input_sha256',
						'model_id',
						'family',
						'dataset_id',
						'dataset_sha256',
						'split_seed',
						'fold_index',
						'repeat_index',
						'comparability',
						'status',
						'reason',
						'diagnostics',
						'web_ml_metrics',
						'sklearn_metrics',
						'baseline_metrics',
						'paired_differences',
						'error_measures',
						'classification',
						'residuals',
						'subgroup_metrics',
						'predictions_ref'
					]) {
						for (const malformed of [false, true]) {
							const altered = { ...first };
							if (malformed) altered[key] = true;
							else delete altered[key];
							await writeFile(
								casesPath,
								[JSON.stringify(altered), ...lines.slice(1)].join('\n') + '\n'
							);
							await expect(
								generateEvaluationReport(
									parseCli('report', ['--input', input, '--output', output])
								)
							).rejects.toThrow();
						}
					}
					expect(await Bun.file(join(output, 'report.md')).exists()).toBe(false);
				}
			} finally {
				await rm(root, { recursive: true, force: true });
			}
		},
		120000
	);
	test('rejects missing or malformed required manifest and result fields before publishing', async () => {
		const root = await mkdtemp(join(tmpdir(), 'evaluation-schema-'));
		try {
			const input = await source(root),
				manifestPath = join(input, 'manifest.json'),
				casesPath = join(input, 'cases.jsonl');
			const manifest = JSON.parse(await readFile(manifestPath, 'utf8')) as Record<
				string,
				unknown
			>;
			const lines = (await readFile(casesPath, 'utf8')).trim().split('\n');
			const first = JSON.parse(lines[0]!) as Record<string, unknown>;
			for (const key of [
				'schema_version',
				'run_id',
				'family',
				'started_utc',
				'command',
				'resolved_config',
				'source',
				'inventory',
				'environment',
				'threads',
				'profile',
				'seeds',
				'budgets',
				'datasets',
				'cases',
				'design_sha256',
				'protocol_version',
				'metric_policy_version',
				'source_runs'
			]) {
				const altered = { ...manifest };
				delete altered[key];
				await writeFile(manifestPath, JSON.stringify(altered));
				await expect(
					generateEvaluationReport(
						parseCli('report', ['--input', input, '--output', join(root, 'bad')])
					)
				).rejects.toThrow();
				altered[key] = true;
				await writeFile(manifestPath, JSON.stringify(altered));
				await expect(
					generateEvaluationReport(
						parseCli('report', ['--input', input, '--output', join(root, 'bad')])
					)
				).rejects.toThrow();
			}
			await writeFile(manifestPath, JSON.stringify(manifest));
			for (const key of [
				'schema_version',
				'run_id',
				'id',
				'case_sha256',
				'design_sha256',
				'input_sha256',
				'model_id',
				'family',
				'dataset_id',
				'dataset_sha256',
				'split_seed',
				'fold_index',
				'repeat_index',
				'comparability',
				'status',
				'reason',
				'diagnostics',
				'web_ml_metrics',
				'sklearn_metrics',
				'baseline_metrics',
				'paired_differences',
				'error_measures',
				'classification',
				'residuals',
				'subgroup_metrics',
				'predictions_ref'
			]) {
				const altered = { ...first };
				delete altered[key];
				await writeFile(
					casesPath,
					[JSON.stringify(altered), ...lines.slice(1)].join('\n') + '\n'
				);
				await expect(
					generateEvaluationReport(
						parseCli('report', ['--input', input, '--output', join(root, 'bad')])
					)
				).rejects.toThrow();
				altered[key] = true;
				await writeFile(
					casesPath,
					[JSON.stringify(altered), ...lines.slice(1)].join('\n') + '\n'
				);
				await expect(
					generateEvaluationReport(
						parseCli('report', ['--input', input, '--output', join(root, 'bad')])
					)
				).rejects.toThrow();
			}
			await writeFile(
				casesPath,
				[
					JSON.stringify({ ...first, diagnostics: ['not structured'] }),
					...lines.slice(1)
				].join('\n') + '\n'
			);
			await expect(
				generateEvaluationReport(
					parseCli('report', ['--input', input, '--output', join(root, 'bad')])
				)
			).rejects.toThrow();
			expect(await Bun.file(join(root, 'bad', 'report.md')).exists()).toBe(false);
		} finally {
			await rm(root, { recursive: true, force: true });
		}
	});
	test('regenerates deterministic evidence and keeps every status visible', async () => {
		const root = await mkdtemp(join(tmpdir(), 'evaluation-report-'));
		try {
			const input = await source(root),
				a = join(root, 'out-a'),
				b = join(root, 'out-b');
			const config = parseCli('report', ['--input', input, '--output', a]);
			expect((await generateEvaluationReport(config)).caseCount).toBe(6);
			await generateEvaluationReport({ ...config, output: b });
			for (const file of [
				'summary.csv',
				'report.md',
				'charts/quality-differences.svg',
				'charts/coverage-matrix.svg',
				'bundle-sha256.json'
			])
				expect(await readFile(join(a, file), 'utf8')).toBe(
					await readFile(join(b, file), 'utf8')
				);
			const report = await readFile(join(a, 'report.md'), 'utf8');
			for (const status of ['pass', 'warn', 'fail', 'unsupported', 'not-comparable', 'error'])
				expect(report).toContain(`${status}: 1`);
			expect(report).toContain('&lt;script&gt;');
			expect(report).not.toContain('<script>');
			expect(report).toContain('\\|');
			expect(report).toContain('Threats to validity and documented exclusions');
			await verifyBundle(a);
			const original = await readFile(join(a, 'report.md'));
			await writeFile(join(a, 'report.md'), 'changed');
			await expect(verifyBundle(a)).rejects.toThrow('changed, missing or extra');
			await writeFile(join(a, 'report.md'), original);
			await writeFile(join(a, 'extra.txt'), 'extra');
			await expect(verifyBundle(a)).rejects.toThrow('changed, missing or extra');
			await unlink(join(a, 'extra.txt'));
			await unlink(join(a, 'summary.csv'));
			await expect(verifyBundle(a)).rejects.toThrow('changed, missing or extra');
		} finally {
			await rm(root, { recursive: true, force: true });
		}
	});
	test('rejects missing, modified and dangerous source references and overlapping output', async () => {
		const root = await mkdtemp(join(tmpdir(), 'evaluation-invalid-'));
		try {
			const input = await source(root);
			await expect(
				generateEvaluationReport(
					parseCli('report', ['--input', input, '--output', join(input, 'nested')])
				)
			).rejects.toThrow('overlap');
			const manifestPath = join(input, 'manifest.json'),
				manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
			manifest.cases[0].path = '../escape.json';
			await writeFile(manifestPath, JSON.stringify(manifest));
			await expect(
				generateEvaluationReport(
					parseCli('report', ['--input', input, '--output', join(root, 'bad')])
				)
			).rejects.toThrow('Invalid or duplicate case reference');
			manifest.cases[0].path = `cases/${manifest.cases[0].case_sha256}.json`;
			await writeFile(manifestPath, JSON.stringify(manifest));
			await unlink(join(input, manifest.cases[0].path));
			await expect(
				generateEvaluationReport(
					parseCli('report', ['--input', input, '--output', join(root, 'missing')])
				)
			).rejects.toThrow('Missing or invalid JSON');
			expect(await Bun.file(join(root, 'missing', 'report.md')).exists()).toBe(false);
		} finally {
			await rm(root, { recursive: true, force: true });
		}
	});
	test('recomputes incomplete paired inference from raw folds, ignoring prior summaries', async () => {
		const root = await mkdtemp(join(tmpdir(), 'report-paired-'));
		try {
			const input = await qualitySource(root);
			await Bun.write(
				`${input}/paired-summaries.json`,
				JSON.stringify({ schema_version: 1, summaries: [{ forged: 'do not use' }] })
			);
			const output = join(root, 'report');
			await generateEvaluationReport(
				parseCli('report', ['--input', input, '--output', output])
			);
			const report = await Bun.file(`${output}/report.md`).text();
			expect(report).toContain('incomplete | 2/3');
			expect(report).not.toContain('forged');
			expect(report).toContain('reference failed');
			expect(report).toContain('Baseline metrics');
		} finally {
			await rm(root, { recursive: true, force: true });
		}
	});
	test('rejects conflicting duplicate run IDs and unknown schema', async () => {
		const root = await mkdtemp(join(tmpdir(), 'report-duplicate-'));
		try {
			const first = await source(root),
				second = join(root, 'other');
			await cp(first, second, { recursive: true });
			const manifestPath = join(second, 'manifest.json'),
				manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
			manifest.environment.os = 'different';
			await writeFile(manifestPath, JSON.stringify(manifest));
			await expect(
				generateEvaluationReport(
					parseCli('report', [
						'--input',
						first,
						'--input',
						second,
						'--output',
						join(root, 'conflict')
					])
				)
			).rejects.toThrow('Conflicting duplicate run ID');
			manifest.schema_version = 2;
			await writeFile(manifestPath, JSON.stringify(manifest));
			await expect(
				generateEvaluationReport(
					parseCli('report', ['--input', second, '--output', join(root, 'schema')])
				)
			).rejects.toThrow('Unknown schema');
		} finally {
			await rm(root, { recursive: true, force: true });
		}
	});
	test('escapes hostile labels in valid standalone SVGs with axes and legends', () => {
		const label = '<script>&"\n|../';
		const q = renderPairedQualityDiffSvg([{ model: label, values: [-1, 0, 1] }]),
			t = renderTimingScalingSvg(
				[{ runtime: 'browser-chromium-web-ml', n: 100, median: 2, q1: 1, q3: 3, count: 5 }],
				label
			),
			c = renderCoverageMatrixSvg([
				{ model: label, layers: { A: 'pass', B: 'warn', C: 'fail', D: 'not-run' } }
			]);
		for (const svg of [q, t, c]) {
			expect(svg.startsWith('<svg xmlns="http://www.w3.org/2000/svg"')).toBe(true);
			expect(svg.endsWith('</svg>\n')).toBe(true);
			expect(svg).not.toContain('<script>');
			expect(svg).toContain('&lt;script&gt;');
			expect(svg).toContain('</g>');
		}
		expect(q).toContain('metric units');
		expect(t).toContain('Wall-clock duration (ms)');
		expect(t).toContain('Browser Chromium web-ml: end-to-end training (ms)');
		expect(t).toContain('Native Python scikit-learn: estimator fit (ms)');
		expect(t).toContain('Different runtime boundaries; not a direct fit-time comparison.');
		expect(t).toBe(
			renderTimingScalingSvg(
				[{ runtime: 'browser-chromium-web-ml', n: 100, median: 2, q1: 1, q3: 3, count: 5 }],
				label
			)
		);
		expect(c).toContain('Legend:');
	});
});
