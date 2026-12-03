import { afterAll, describe, expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import * as sourceEntry from '../index';
import {
	compareBundledPredictions,
	findNumpyTsDuplication,
	type BundleEntry
} from './verify-bundled-numpy-ts';

const MESSAGE = 'Wrap plain arrays and scalars with np.array(';
const BROWSER_MARKER = '// node_modules/numpy-ts/dist/numpy-ts.browser.js';

describe('findNumpyTsDuplication on synthetic artifacts', () => {
	test('one message occurrence in dist/index.js and in a worker artifact passes', () => {
		expect(
			findNumpyTsDuplication([
				{ path: 'dist/index.js', contents: `a ${MESSAGE} b` },
				{ path: 'dist/linear-worker.js', contents: `a ${MESSAGE} b` },
				{ path: 'dist/other.js', contents: 'no numpy here' }
			])
		).toEqual([]);
	});
	test('two occurrences fail and name the artifact', () => {
		const problems = findNumpyTsDuplication([
			{ path: 'dist/index.js', contents: MESSAGE },
			{ path: 'dist/training-orchestrator.js', contents: `${MESSAGE} ${MESSAGE}` }
		]);
		expect(problems).toHaveLength(1);
		expect(problems[0]).toContain('dist/training-orchestrator.js');
		expect(problems[0]).toContain('2');
	});
	test('the browser-copy marker fails', () => {
		const problems = findNumpyTsDuplication([
			{ path: 'dist/index.js', contents: `${MESSAGE} ${BROWSER_MARKER}` }
		]);
		expect(problems).toHaveLength(1);
		expect(problems[0]).toContain('dist/index.js');
		expect(problems[0]).toContain('browser copy');
	});
	test('zero occurrences in dist/index.js asks for a verifier update', () => {
		const problems = findNumpyTsDuplication([{ path: 'dist/index.js', contents: 'empty' }]);
		expect(problems).toHaveLength(1);
		expect(problems[0]).toContain('not found');
		expect(problems[0]).toContain('needs updating');
	});
});

const cacheDirectory = resolve(import.meta.dir, '../node_modules/.cache');
mkdirSync(cacheDirectory, { recursive: true });
const workDirectory = mkdtempSync(join(cacheDirectory, 'verify-bundled-numpy-ts-'));
afterAll(() => rmSync(workDirectory, { recursive: true, force: true }));

async function bundle(name: string, source: string): Promise<string> {
	const directory = join(workDirectory, name);
	mkdirSync(directory, { recursive: true });
	const entry = join(directory, 'entry.ts');
	writeFileSync(entry, source);
	const result = await Bun.build({
		entrypoints: [entry],
		target: 'browser',
		minify: { syntax: true }
	});
	expect(result.success).toBe(true);
	const output = result.outputs[0];
	if (!output) throw new Error('Bun.build produced no output.');
	return output.text();
}

describe('findNumpyTsDuplication on temporary Bun.build outputs', () => {
	test('mixing the root and core specifiers is flagged by the count and the marker', async () => {
		const text = await bundle(
			'mixed',
			`import { array } from 'numpy-ts';
import { zeros, less_equal } from 'numpy-ts/core';
console.log(less_equal(zeros([1]), 0), array([1]));`
		);
		const problems = findNumpyTsDuplication([{ path: 'dist/index.js', contents: text }]);
		expect(problems.some((problem) => problem.includes('numpy-ts copies'))).toBe(true);
		expect(problems.some((problem) => problem.includes('browser copy'))).toBe(true);
	});
	test('core-only imports pass', async () => {
		const text = await bundle(
			'core-only',
			`import { array, zeros, less_equal } from 'numpy-ts/core';
console.log(less_equal(zeros([1]), 0), array([1]));`
		);
		expect(findNumpyTsDuplication([{ path: 'dist/index.js', contents: text }])).toEqual([]);
	});
});

describe('compareBundledPredictions', () => {
	const real: BundleEntry = sourceEntry;
	test('source compared with itself passes', () => {
		expect(compareBundledPredictions(sourceEntry, sourceEntry)).toEqual([]);
	});
	test('a restored predict that throws is reported with estimator, method and message', () => {
		const bundled: BundleEntry = {
			...real,
			DecisionTreeClassifier: {
				fromJSON: (state) => {
					const model = sourceEntry.DecisionTreeClassifier.fromJSON(state);
					return {
						predict: () => {
							throw new TypeError('Expected an NDArray, got S3');
						},
						predictProba: (X) => model.predictProba(X)
					};
				}
			}
		};
		const problems = compareBundledPredictions(sourceEntry, bundled);
		expect(problems).toHaveLength(1);
		expect(problems[0]).toContain('DecisionTreeClassifier.predict');
		expect(problems[0]).toContain('Expected an NDArray, got S3');
	});
	test('a restored predict shifted by one is reported as divergence', () => {
		const bundled: BundleEntry = {
			...real,
			MLPRegressor: {
				fromJSON: (state) => {
					const model = sourceEntry.MLPRegressor.fromJSON(state);
					return {
						predict: (X) =>
							Array.from(model.predict(X).data, (value) => Number(value) + 1)
					};
				}
			}
		};
		const problems = compareBundledPredictions(sourceEntry, bundled);
		expect(problems).toHaveLength(1);
		expect(problems[0]).toContain('MLPRegressor.predict diverges');
	});
	test('a throwing evaluateRegression is reported', () => {
		const bundled: BundleEntry = {
			...real,
			evaluateRegression: () => {
				throw new TypeError('Expected an NDArray, got A');
			}
		};
		const problems = compareBundledPredictions(sourceEntry, bundled);
		expect(problems).toHaveLength(1);
		expect(problems[0]).toContain('evaluateRegression threw');
	});
});
