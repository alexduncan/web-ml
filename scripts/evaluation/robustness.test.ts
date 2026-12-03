import { describe, expect, test } from 'bun:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { catalogue } from './catalogue';
import { buildRobustnessSchedule, runRobustnessEvaluation } from './robustness';
import { validateDataset } from './manifest';

describe('robustness evaluation', () => {
	test('prescribes capabilities, stress, invalid and unsupported cases for the catalogue', () => {
		const cases = buildRobustnessSchedule({ profile: 'fast', models: [] });
		const identities = new Map<string, string>();
		for (const c of cases) {
			validateDataset(c.dataset);
			const previous = identities.get(c.dataset.dataset_id);
			expect(previous === undefined || previous === c.dataset.sha256).toBe(true);
			identities.set(c.dataset.dataset_id, c.dataset.sha256);
		}
		for (const entry of catalogue) {
			const own = cases.filter((c) => c.model_id === entry.id);
			expect(own.some((c) => c.id.endsWith('tiny-1-feature'))).toBe(true);
			expect(own.some((c) => c.id.endsWith('medium-25-features'))).toBe(true);
			expect(own.some((c) => c.operation === 'train-nan')).toBe(true);
			expect(own.some((c) => c.operation === 'predict-infinity')).toBe(true);
		}
		expect(cases.some((c) => c.model_id === 'k-means' && c.expected === 'unsupported')).toBe(
			true
		);
		expect(
			cases.some(
				(c) =>
					c.model_id === 'pca-pipeline' && c.id.endsWith('multinomial-pipeline-rejected')
			)
		).toBe(true);
		const seeded = buildRobustnessSchedule({
			profile: 'fast',
			models: ['k-means'],
			seeds: [42]
		});
		expect(
			seeded.every(
				(c) => c.seed === 42 && c.id.endsWith('/seed-42') && c.options.randomState === 42
			)
		).toBe(true);
		expect(
			buildRobustnessSchedule({ profile: 'dissertation', models: ['pca'] }).filter((c) =>
				c.id.includes('tiny-1-feature')
			)
		).toHaveLength(3);
	});
	test('rejects dataset filters that do not apply to the fixed stress matrix', async () => {
		await expect(
			runRobustnessEvaluation({ profile: 'fast', datasets: ['iris'] })
		).rejects.toMatchObject({ exitCode: 2 });
	});
	test('runs all models in disposable workers and records actual discrepancies and recovery', async () => {
		const dir = await mkdtemp(join(tmpdir(), 'robustness-all-'));
		try {
			const result = await runRobustnessEvaluation({
				profile: 'fast',
				outputDir: dir,
				maxRuntimeMs: 600000
			});
			for (const entry of catalogue)
				expect(
					result.records.some((r) => r.model_id === entry.id && r.observed !== 'not-run')
				).toBe(true);
			expect(
				result.records.some(
					(r) => r.id === 'k-means/json-unsupported' && r.status === 'unsupported'
				)
			).toBe(true);
			const gaussian = result.records.find(
				(r) => r.id === 'gaussian-nb/large-offset-variance'
			);
			expect(gaussian).toMatchObject({ status: 'pass', observed: 'resolve' });
			expect(gaussian?.diagnostics.some((diagnostic) => diagnostic.known_discrepancy)).toBe(
				false
			);
			const variances = (await Bun.file(`${dir}/${gaussian!.predictions_ref}`).json())
				.observation.details.variances;
			expect(variances).toHaveLength(2);
			expect(Math.abs(variances[0] - 4)).toBeLessThanOrEqual(1e-8);
			expect(Math.abs(variances[1] - 1)).toBeLessThanOrEqual(1e-8);
			for (const id of ['bernoulli-nb', 'multinomial-nb']) {
				const zero = result.records.find((r) => r.id === `${id}/zero-smoothing-json`);
				expect(zero).toMatchObject({ status: 'pass', observed: 'resolve' });
				expect(zero?.diagnostics.some((diagnostic) => diagnostic.known_discrepancy)).toBe(
					false
				);
			}
			const cancelled = result.records.find(
				(r) => r.id === 'linear-regression/active-cancellation-recovery'
			);
			expect(cancelled?.status).toBe('pass');
			const observation = await Bun.file(`${dir}/${cancelled!.predictions_ref}`).json();
			expect(observation.observation.details.recovered).toBe(true);
			expect(
				result.records.some((r) => r.id.endsWith('/predict-nan') && r.status === 'fail')
			).toBe(true);
			expect(result.exitCode).toBe(1);
			for (const file of [
				'manifest.json',
				'design.json',
				'cases.jsonl',
				'summary.csv',
				'report.md'
			])
				expect(await Bun.file(`${dir}/${file}`).exists()).toBe(true);
		} finally {
			await rm(dir, { recursive: true, force: true });
		}
	}, 600000);
});
