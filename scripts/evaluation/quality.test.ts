import { describe, expect, test } from 'bun:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { ORCHESTRATOR_PROTOCOL_VERSION } from '../../src/training/orchestrator-protocol';
import { parseCli } from './cli';
import { qualityOutput, runQualityEvaluation } from './quality';
import { buildSynthetic, canonicalDataset, makeFolds } from './datasets';
import { seededQualityOptions } from './catalogue';
import { generateEvaluationReport } from './report';
import {
	caseHash,
	datasetHash,
	sha256Canonical,
	validateCaseManifest,
	type EvaluationCaseManifest
} from './manifest';

describe('paired quality evaluation', () => {
	test('archives overridden native tree seeds in quality designs', async () => {
		const root = await mkdtemp(join(tmpdir(), 'quality-tree-seed-'));
		try {
			for (const [id, dataset] of [
				['decision-tree-classifier', 'synthetic-subgroup-v1'],
				['decision-tree-regressor', 'synthetic-linear-v1']
			]) {
				const output = join(root, id!);
				const config = parseCli('quality', [
					'--model',
					id!,
					'--dataset',
					dataset!,
					'--seed',
					'431',
					'--max-runtime-ms',
					'1',
					'--output',
					output
				]);
				let tick = 0;
				await runQualityEvaluation(config, { clock: () => tick++ * 2 });
				const design = await Bun.file(`${output}/design.json`).json();
				for (const item of design.cases) {
					expect(item.options.sklearn.random_state).toBe(431);
					expect(item.options.web.randomState).toBeUndefined();
				}
			}
		} finally {
			await rm(root, { recursive: true, force: true });
		}
	});
	test.skipIf(!process.env.WEB_ML_SKLEARN_PYTHON)(
		'pinned native trees repeat tied-feature predictions with the resolved seed',
		async () => {
			for (const model of ['decision-tree-classifier', 'decision-tree-regressor']) {
				const request = {
					schema_version: 1,
					model_id: model,
					n_features: 2,
					train_rows: 4,
					test_rows: 2,
					train_x: [0, 0, 1, 1, 2, 2, 3, 3],
					test_x: [0, 3, 3, 0],
					train_y: [0, 0, 1, 1],
					class_labels: model.endsWith('classifier') ? [0, 1] : null,
					sklearn_options: seededQualityOptions(model, 4, 431).sklearn,
					threads: 1
				};
				const predictions: string[] = [];
				for (let i = 0; i < 5; i++) {
					const child = Bun.spawn(
						[
							process.env.WEB_ML_SKLEARN_PYTHON!,
							'scripts/sklearn-reference/quality_reference.py'
						],
						{ stdin: 'pipe', stdout: 'pipe', stderr: 'pipe' }
					);
					child.stdin.write(JSON.stringify(request));
					child.stdin.end();
					const output = await new Response(child.stdout).text();
					expect(await child.exited).toBe(0);
					predictions.push(JSON.stringify(JSON.parse(output).predictions));
				}
				expect(new Set(predictions).size).toBe(1);
			}
		},
		30000
	);
	test('uses real workers, train-only folds, mock reference and persists raw evidence', async () => {
		const output = await mkdtemp(join(tmpdir(), 'quality-run-'));
		try {
			const config = parseCli('quality', [
				'--model',
				'decision-tree-classifier',
				'--dataset',
				'synthetic-subgroup-v1',
				'--output',
				output
			]);
			const seen: number[] = [];
			const result = await runQualityEvaluation(config, {
				reference: async (work) => {
					seen.push(work.input.test_rows);
					expect(work.input.train_rows + work.input.test_rows).toBe(
						work.dataset.n_samples
					);
					return {
						schema_version: 1,
						model_id: work.manifest.model_id,
						predictions: [...work.input.test_y!],
						prediction_shape: [work.input.test_rows],
						probabilities: null,
						probability_shape: null,
						class_codes: [0, 1],
						decision_scores: null,
						reconstruction: null,
						explained_variance_ratio: null,
						heldout_inertia: null,
						cluster_counts: null,
						environment: { sklearn: '1.9.1' }
					};
				}
			});
			expect(result.exitCode).toBe(0);
			expect(result.records).toHaveLength(3);
			expect(seen).toHaveLength(3);
			expect(result.records.every((r) => r.status === 'pass' || r.status === 'warn')).toBe(
				true
			);
			expect(result.records[0]!.subgroup_metrics?.length).toBeGreaterThan(0);
			for (const file of [
				'manifest.json',
				'design.json',
				'cases.jsonl',
				'summary.csv',
				'paired-summaries.json',
				'report.md'
			])
				expect(await Bun.file(`${output}/${file}`).exists()).toBe(true);
			const manifest = await Bun.file(`${output}/manifest.json`).json();
			expect(manifest.schema_version).toBe(1);
			expect(manifest.protocol_version).toBe(ORCHESTRATOR_PROTOCOL_VERSION);
			expect(manifest.cases).toHaveLength(3);
			expect(await Bun.file(`${output}/report.md`).text()).toContain('fairness assessment');
			expect(await Bun.file(`${output}/${result.records[0]!.predictions_ref}`).exists()).toBe(
				true
			);
		} finally {
			await rm(output, { recursive: true, force: true });
		}
	}, 120000);
	test('records malformed reference and budget exhaustion without skipping cases', async () => {
		const output = await mkdtemp(join(tmpdir(), 'quality-error-'));
		try {
			const config = parseCli('quality', [
				'--model',
				'decision-tree-classifier',
				'--dataset',
				'synthetic-subgroup-v1',
				'--output',
				output
			]);
			const result = await runQualityEvaluation(config, {
				reference: async (work) => ({
					schema_version: 2 as 1,
					model_id: work.manifest.model_id,
					predictions: [],
					prediction_shape: [],
					probabilities: null,
					probability_shape: null,
					class_codes: null,
					decision_scores: null,
					reconstruction: null,
					explained_variance_ratio: null,
					heldout_inertia: null,
					cluster_counts: null
				})
			});
			expect(result.exitCode).toBe(1);
			expect(result.records.every((r) => r.status === 'error')).toBe(true);
			expect(result.records[0]!.reason).toContain('schema');
			const other = `${output}/budget`,
				short = { ...config, output: other, maxRuntimeMs: 1 };
			let tick = 0;
			const budget = await runQualityEvaluation(short, { clock: () => tick++ * 2 });
			expect(budget.records.every((r) => r.reason === 'budget-exceeded')).toBe(true);
			expect(budget.exitCode).toBe(1);
			const budgetCsv = await Bun.file(`${other}/summary.csv`).text();
			expect(budgetCsv.trim().split('\n')).toHaveLength(4);
			expect(budgetCsv.match(/budget-exceeded/g)).toHaveLength(3);
			const cliOutput = `${output}/cli-budget`;
			const child = Bun.spawn(
				[
					'bun',
					'run',
					'evaluation:quality',
					'--',
					'--model',
					'decision-tree-classifier',
					'--dataset',
					'synthetic-subgroup-v1',
					'--max-runtime-ms',
					'1',
					'--format',
					'csv',
					'--output',
					cliOutput
				],
				{ stdout: 'pipe', stderr: 'pipe' }
			);
			const stdout = await new Response(child.stdout).text();
			expect(await child.exited).toBe(1);
			expect(stdout).toBe(await Bun.file(`${cliOutput}/summary.csv`).text());
			expect(stdout.match(/budget-exceeded/g)).toHaveLength(3);
		} finally {
			await rm(output, { recursive: true, force: true });
		}
	}, 120000);
	test('retains mixed metric, error and not-comparable cases in CSV', async () => {
		const output = await mkdtemp(join(tmpdir(), 'quality-mixed-'));
		try {
			const config = parseCli('quality', [
				'--model',
				'decision-tree-classifier',
				'--dataset',
				'synthetic-subgroup-v1',
				'--dataset',
				'synthetic-linear-v1',
				'--format',
				'csv',
				'--output',
				output
			]);
			let call = 0;
			const result = await runQualityEvaluation(config, {
				reference: async (work) => {
					if (call++ === 1) throw new Error('reference-error fixture');
					return {
						schema_version: 1,
						model_id: work.manifest.model_id,
						predictions: [...work.input.test_y!],
						prediction_shape: [work.input.test_rows],
						probabilities: null,
						probability_shape: null,
						class_codes: [0, 1],
						decision_scores: null,
						reconstruction: null,
						explained_variance_ratio: null,
						heldout_inertia: null,
						cluster_counts: null,
						environment: { sklearn: '1.9.1' }
					};
				}
			});
			const csv = await Bun.file(`${output}/summary.csv`).text();
			expect(await qualityOutput(config, result)).toBe(csv);
			for (const r of result.records) {
				const row = csv
					.split('\n')
					.filter(
						(line) => line.includes(r.dataset_id) && line.includes(`,${r.fold_index},`)
					);
				expect(row.length).toBeGreaterThan(0);
				expect(row.some((line) => line.includes(`,${r.status},`))).toBe(true);
				if (r.reason) expect(row.some((line) => line.includes(r.reason!))).toBe(true);
			}
			expect(result.records.some((r) => r.status === 'pass' || r.status === 'warn')).toBe(
				true
			);
			expect(result.records.some((r) => r.status === 'error')).toBe(true);
			expect(result.records.some((r) => r.status === 'not-comparable')).toBe(true);
		} finally {
			await rm(output, { recursive: true, force: true });
		}
	}, 120000);
	test('allows unlabeled PCA splits on archived classification datasets while enforcing disjoint rows', () => {
		const d = canonicalDataset('iris'),
			fold = makeFolds(d.n_samples, 3, [17])[0]!;
		const c: EvaluationCaseManifest = {
			schema_version: 1,
			id: 'pca-iris',
			model_id: 'pca',
			family: 'quality',
			dataset_id: d.dataset_id,
			dataset_sha256: d.sha256,
			design_sha256: sha256Canonical({ design: 1 }),
			case_sha256: '',
			input_sha256: sha256Canonical({ input: 1 }),
			...fold,
			class_labels: null,
			preprocessing: { name: 'none', fit_scope: 'none', mean: null, scale: null, ddof: 0 },
			web_ml_options: {},
			sklearn_estimator: 'PCA',
			sklearn_options: {},
			comparability: 'matched',
			exclusion_reason: null,
			expected_contract: { outcome: 'resolve', error_code: null, specification_refs: [] },
			stimulus: null,
			metrics: [],
			output_shapes: { predictions: [fold.test_indices.length, 2] },
			mapping: { id: 'pca', version: '1', specification_refs: [], exclusions: [] },
			diagnostics_policy_id: 'diagnostic-v1',
			subgroup_attribute: null,
			notes: ''
		};
		const valid = { ...c, case_sha256: caseHash(c) };
		expect(() => validateCaseManifest(valid, d)).not.toThrow();
		const bad = { ...valid, test_indices: [...valid.test_indices, valid.train_indices[0]!] };
		expect(() => validateCaseManifest({ ...bad, case_sha256: caseHash(bad) }, d)).toThrow();
	});
	test('retains unsupported pair rows and non-finite reference failures', async () => {
		const output = await mkdtemp(join(tmpdir(), 'quality-unsupported-'));
		try {
			const unsupported = parseCli('quality', [
				'--model',
				'linear-regression',
				'--dataset',
				'synthetic-counts-v1',
				'--output',
				`${output}/unsupported`
			]);
			const result = await runQualityEvaluation(unsupported);
			expect(result.exitCode).toBe(0);
			expect(result.records).toHaveLength(3);
			expect(result.records.every((r) => r.status === 'not-comparable' && r.reason)).toBe(
				true
			);
			const bad = parseCli('quality', [
				'--model',
				'linear-regression',
				'--dataset',
				'synthetic-linear-v1',
				'--output',
				`${output}/nonfinite`
			]);
			const resultBad = await runQualityEvaluation(bad, {
				reference: async (work) => ({
					schema_version: 1,
					model_id: work.manifest.model_id,
					predictions: Array(work.input.test_rows).fill(NaN),
					prediction_shape: [work.input.test_rows],
					probabilities: null,
					probability_shape: null,
					class_codes: null,
					decision_scores: null,
					reconstruction: null,
					explained_variance_ratio: null,
					heldout_inertia: null,
					cluster_counts: null,
					environment: { sklearn: '1.9.1' }
				})
			});
			expect(resultBad.exitCode).toBe(1);
			expect(
				resultBad.records.every((r) => r.status === 'error' && r.reason?.includes('values'))
			).toBe(true);
		} finally {
			await rm(output, { recursive: true, force: true });
		}
	}, 120000);
	test('accepts an external manifest filter and rejects unresolved IDs', async () => {
		const output = await mkdtemp(join(tmpdir(), 'quality-external-'));
		try {
			const source = buildSynthetic('synthetic-linear-v1', 17),
				modified = { ...source, dataset_id: 'external-fixture', sha256: '' },
				dataset = { ...modified, sha256: datasetHash(modified) },
				path = `${output}/external.json`;
			await Bun.write(path, JSON.stringify(dataset));
			const config = parseCli('quality', [
				'--model',
				'linear-regression',
				'--dataset',
				'external-fixture',
				'--dataset-manifest',
				path,
				'--output',
				`${output}/run`,
				'--max-runtime-ms',
				'1'
			]);
			let tick = 0;
			const result = await runQualityEvaluation(config, { clock: () => tick++ * 2 });
			expect(result.records).toHaveLength(3);
			expect(
				result.records.every(
					(r) => r.dataset_id === 'external-fixture' && r.reason === 'budget-exceeded'
				)
			).toBe(true);
			await expect(
				runQualityEvaluation({
					...config,
					datasets: ['missing'],
					output: `${output}/missing`
				})
			).rejects.toThrow('Unknown dataset');
		} finally {
			await rm(output, { recursive: true, force: true });
		}
	});
	test('archives complete multi-target rows and marks every fold not-comparable without fitting', async () => {
		const root = await mkdtemp(join(tmpdir(), 'quality-multi-target-'));
		try {
			const source = buildSynthetic('synthetic-linear-v1', 17);
			const base = {
				...source,
				dataset_id: 'external-multi',
				n_samples: 6,
				target_count: 2,
				x: source.x.slice(0, 6 * source.n_features),
				y: [1, 11, 2, 12, 3, 13, 4, 14, 5, 15, 6, 16],
				sha256: ''
			};
			const dataset = { ...base, sha256: datasetHash(base) },
				path = join(root, 'dataset.json');
			await Bun.write(path, JSON.stringify(dataset));
			const output = join(root, 'quality'),
				config = parseCli('quality', [
					'--model',
					'linear-regression',
					'--dataset',
					dataset.dataset_id,
					'--dataset-manifest',
					path,
					'--output',
					output,
					'--format',
					'csv'
				]);
			let fits = 0;
			const result = await runQualityEvaluation(config, {
				web: async () => {
					fits++;
					throw new Error('unexpected fit');
				},
				reference: async () => {
					fits++;
					throw new Error('unexpected fit');
				}
			});
			expect(fits).toBe(0);
			expect(result.exitCode).toBe(0);
			expect(result.records).toHaveLength(3);
			for (const row of result.records) {
				expect(row.status).toBe('not-comparable');
				expect(row.reason).toContain('single-target');
				const c = await Bun.file(`${output}/cases/${row.case_sha256}.json`).json(),
					input = await Bun.file(`${output}/inputs/${row.input_sha256}.json`).json();
				const expected = (indices: number[]) =>
					indices.flatMap((i) => dataset.y.slice(i * 2, i * 2 + 2));
				expect(input.target_count).toBe(2);
				expect(input.train_y).toEqual(expected(c.train_indices));
				expect(input.test_y).toEqual(expected(c.test_indices));
			}
			const csv = await Bun.file(`${output}/summary.csv`).text();
			expect(csv.match(/not-comparable/g)).toHaveLength(6);
			const report = await generateEvaluationReport(
				parseCli('report', ['--input', output, '--output', join(root, 'report')])
			);
			expect(report.caseCount).toBe(3);
		} finally {
			await rm(root, { recursive: true, force: true });
		}
	});
	test('tears down timed-out workers and allows a later run', async () => {
		const output = await mkdtemp(join(tmpdir(), 'quality-timeout-'));
		try {
			const base = parseCli('quality', [
				'--model',
				'decision-tree-classifier',
				'--dataset',
				'synthetic-subgroup-v1',
				'--output',
				`${output}/timeout`
			]);
			const timed = await runQualityEvaluation({ ...base, caseTimeoutMs: 1 });
			expect(timed.exitCode).toBe(1);
			expect(timed.records.every((r) => r.reason === 'case-timeout')).toBe(true);
			const recovered = await runQualityEvaluation(
				{ ...base, output: `${output}/recovery` },
				{
					reference: async (work) => ({
						schema_version: 1,
						model_id: work.manifest.model_id,
						predictions: [...work.input.test_y!],
						prediction_shape: [work.input.test_rows],
						probabilities: null,
						probability_shape: null,
						class_codes: [0, 1],
						decision_scores: null,
						reconstruction: null,
						explained_variance_ratio: null,
						heldout_inertia: null,
						cluster_counts: null,
						environment: { sklearn: '1.9.1' }
					})
				}
			);
			expect(recovered.exitCode).toBe(0);
		} finally {
			await rm(output, { recursive: true, force: true });
		}
	}, 120000);
});
