import { describe, expect, test } from 'bun:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { buildSynthetic, makeFolds } from './datasets';
import {
	caseHash,
	datasetHash,
	persistEvidence,
	readEvidence,
	sha256Canonical,
	validateCaseManifest,
	validateInput,
	persistDesign,
	validateEvidenceReferences,
	type EvaluationCaseManifest,
	type MaterialisedInput
} from './manifest';
import {
	assertCompleteCatalogueCoverage,
	catalogue,
	comparabilityForOptions,
	logisticC,
	ridgeAlpha
} from './catalogue';
import { parseCli } from './cli';

function fixture(): {
	dataset: ReturnType<typeof buildSynthetic>;
	manifest: EvaluationCaseManifest;
} {
	const dataset = buildSynthetic('synthetic-binary-overlap-v1', 17);
	const split = makeFolds(dataset.n_samples, 3, [17], dataset.y!)[0]!;
	const base: EvaluationCaseManifest = {
		schema_version: 1,
		id: 'test',
		model_id: 'logistic-regression',
		family: 'quality',
		dataset_id: dataset.dataset_id,
		dataset_sha256: dataset.sha256,
		design_sha256: sha256Canonical({ design: 1 }),
		case_sha256: '',
		input_sha256: sha256Canonical({ x: dataset.x }),
		...split,
		class_labels: [0, 1],
		preprocessing: { name: 'none', fit_scope: 'none', mean: null, scale: null, ddof: 0 },
		web_ml_options: {},
		sklearn_estimator: 'LogisticRegression',
		sklearn_options: {},
		comparability: 'matched',
		exclusion_reason: null,
		expected_contract: { outcome: 'resolve', error_code: null, specification_refs: [] },
		stimulus: null,
		metrics: ['accuracy'],
		output_shapes: { predictions: [split.test_indices.length] },
		mapping: { id: 'logistic', version: '1', specification_refs: [], exclusions: [] },
		diagnostics_policy_id: 'diagnostic-v1',
		subgroup_attribute: null,
		notes: ''
	};
	return { dataset, manifest: { ...base, case_sha256: caseHash(base) } };
}
function rehash(c: EvaluationCaseManifest): EvaluationCaseManifest {
	return { ...c, case_sha256: caseHash(c) };
}
describe('evaluation schema and CLI', () => {
	test('matches the inventory and records option mappings', () => {
		expect(() => assertCompleteCatalogueCoverage()).not.toThrow();
		expect(() => assertCompleteCatalogueCoverage(catalogue.slice(1))).toThrow();
		expect(() =>
			assertCompleteCatalogueCoverage([...catalogue, { ...catalogue[0]!, id: 'invented' }])
		).toThrow();
		expect(ridgeAlpha(0.2, 10)).toBe(1);
		expect(logisticC(2, 10)).toBe(20);
		expect(
			comparabilityForOptions('decision-tree-regressor', { criterion: 'friedman_mse' })
				.comparability
		).toBe('not-comparable');
	});
	test('validates hashes, shapes, disjoint folds, and training classes', () => {
		const { dataset: d, manifest: c } = fixture();
		expect(() => validateCaseManifest(c, d)).not.toThrow();
		for (const changed of [
			rehash({ ...c, test_indices: [...c.test_indices, c.train_indices[0]!] }),
			rehash({ ...c, train_indices: [999, ...c.train_indices.slice(1)] }),
			rehash({ ...c, test_indices: c.test_indices.slice(1) }),
			rehash({ ...c, output_shapes: { predictions: [-1] } }),
			{ ...c, case_sha256: 'bad' }
		])
			expect(() => validateCaseManifest(changed, d)).toThrow();
		const bad = { ...d, x: [NaN, ...d.x.slice(1)] };
		expect(() => validateCaseManifest(c, bad)).toThrow();
		const y = d.y!.map(() => 0);
		const changed = { ...d, y, sha256: '' };
		const ds = { ...changed, sha256: datasetHash(changed) };
		expect(() =>
			validateCaseManifest(rehash({ ...c, dataset_sha256: ds.sha256 }), ds)
		).toThrow();
	});
	test('persists content-addressed bytes and refuses missing or unsafe paths', async () => {
		const dir = await mkdtemp(join(tmpdir(), 'eval-test-'));
		try {
			const { dataset } = fixture();
			const path = await persistEvidence(dir, 'datasets', dataset, dataset.sha256);
			const first = await Bun.file(join(dir, path)).text();
			await persistEvidence(dir, 'datasets', dataset, dataset.sha256);
			expect(await Bun.file(join(dir, path)).text()).toBe(first);
			expect(await readEvidence(dir, path)).toEqual(dataset);
			await expect(readEvidence(dir, '../bad')).rejects.toThrow();
			await expect(readEvidence(dir, `cases/${'0'.repeat(64)}.json`)).rejects.toThrow();
		} finally {
			await rm(dir, { recursive: true, force: true });
		}
	});
	test('hashes transformed inputs including shapes and class axis', () => {
		const input: MaterialisedInput = {
			schema_version: 1,
			n_features: 2,
			target_count: 1,
			train_rows: 2,
			test_rows: 1,
			train_x: [1, 2, 3, 4],
			test_x: [5, 6],
			train_y: [0, 1],
			test_y: [1],
			class_labels: [0, 1],
			hash_mode: 'transformed-input',
			stimulus: null
		};
		const hash = sha256Canonical(input);
		expect(() => validateInput(input, hash)).not.toThrow();
		expect(() => validateInput({ ...input, class_labels: [1, 0] }, hash)).toThrow();
		const wrongShape = { ...input, test_x: [5] };
		expect(() => validateInput(wrongShape, sha256Canonical(wrongShape))).toThrow();
		expect(() => validateInput({ ...input, test_y: [NaN] }, hash)).toThrow();
	});
	test('requires archived raw references and matching design', async () => {
		const dir = await mkdtemp(join(tmpdir(), 'eval-evidence-'));
		try {
			const { dataset, manifest } = fixture();
			await persistDesign(dir, { design: 1 });
			await persistEvidence(dir, 'datasets', dataset, dataset.sha256);
			await persistEvidence(dir, 'cases', manifest, manifest.case_sha256);
			await expect(validateEvidenceReferences(dir, manifest)).rejects.toThrow(
				'Missing evidence'
			);
		} finally {
			await rm(dir, { recursive: true, force: true });
		}
	});
	test('validates CLI defaults, overrides and unknown inputs', () => {
		expect(parseCli('quality', ['--profile', 'dissertation', '--seed', '42']).seeds).toEqual([
			42
		]);
		expect(parseCli('quality', []).maxRuntimeMs).toBe(300000);
		for (const args of [
			['--model', 'no'],
			['--dataset', 'no'],
			['--profile', 'no'],
			['--wat'],
			['--threads', '0']
		])
			expect(() => parseCli('quality', args)).toThrow();
		expect(() => parseCli('report', ['--seed', '1'])).toThrow();
	});
});
