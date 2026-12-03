import 'fake-indexeddb/auto';
import { expect, test } from 'bun:test';
import {
	computeDiagnosticsKernel,
	diagnosticPartitionRows,
	diagnosticVifs,
	resolveDatasetDiagnosticsRequest
} from './dataset-diagnostics-kernel';
import { fitTabularPreprocessor } from './tabular-preprocessing';
import { TrainingError } from './errors';
import type { DatasetDiagnosticsRequest } from './dataset-diagnostics-types';
import { ArrayDatasetProvider } from './DatasetProvider';
import { crossValidate } from './cross-validate';
import { holdoutValidate } from './holdout-validate';
import { createFoldAssignments, deriveSeed, nestedCrossValidate } from './cross-validation';
import { CROSS_VALIDATION_ALGORITHMS, NESTED_CV_ALGORITHMS } from './supervised-algorithms';
import { checkStratifiedPartition } from './partition-feasibility';

function request(sampleCount: number, featureCount: number): DatasetDiagnosticsRequest {
	return { data: { sampleCount, featureCount, targetCount: 0, async load() {} } };
}
const checkpoint = async () => {};

test('VIF and nested partition calculations yield and stop at cancellation', async () => {
	const width = 40;
	const identity = new Float64Array(width * width);
	for (let i = 0; i < width; i++) identity[i * width + i] = 1;
	expect(await diagnosticVifs(identity, width, checkpoint)).toEqual(
		new Float64Array(width).fill(1)
	);
	let vifChecks = 0;
	await expect(
		diagnosticVifs(identity, width, async () => {
			if (++vifChecks === 2) throw new Error('cancel VIF');
		})
	).rejects.toThrow('cancel VIF');
	expect(vifChecks).toBe(2);

	const balance = {
		labels: [0, 1],
		counts: [200, 200],
		minorityClassIndex: 0,
		majorityClassIndex: 0,
		imbalanceRatio: 1
	};
	const partition = { kind: 'nested', outerFolds: 100, innerFolds: 50 } as const;
	expect(await diagnosticPartitionRows(400, partition, true, balance, checkpoint)).toEqual({
		rows: 388,
		issue: null
	});
	let partitionChecks = 0;
	await expect(
		diagnosticPartitionRows(400, partition, true, balance, async () => {
			if (++partitionChecks === 2) throw new Error('cancel partition');
		})
	).rejects.toThrow('cancel partition');
	expect(partitionChecks).toBe(2);
});

test('numeric summaries, linear quartiles, correlation and singular VIF', async () => {
	const r = request(4, 3);
	const input = new Float64Array([1, 2, 0, 2, 1, 3, 3, 4, 2, 4, 3, 5]);
	const out = await computeDiagnosticsKernel(
		input,
		undefined,
		resolveDatasetDiagnosticsRequest(r),
		undefined,
		checkpoint
	);
	const first = out.columns[0];
	if (first?.kind !== 'numeric') throw new Error('numeric column expected');
	expect(first.mean).toBe(2.5);
	expect(first.q1).toBe(1.75);
	expect(first.median).toBe(2.5);
	expect(first.q3).toBe(3.25);
	expect(first.standardDeviation).toBeCloseTo(Math.sqrt(1.25), 12);
	expect(out.correlation?.matrix.shape).toEqual([3, 3]);
	expect(out.varianceInflation?.values).toEqual(new Float64Array([Infinity, Infinity, Infinity]));
	expect(out.findings.filter((f) => f.code === 'perfect-collinearity')).toHaveLength(3);
});

test('raw missingness and listwise constants preserve the complete row set', async () => {
	const r = request(4, 3);
	const input = new Float64Array([1, 2, 9, 2, NaN, 4, 3, 4, 9, 4, 5, 9]);
	const out = await computeDiagnosticsKernel(
		input,
		undefined,
		resolveDatasetDiagnosticsRequest(r),
		undefined,
		checkpoint
	);
	expect(out.correlation?.rowsUsed).toBe(3);
	expect(out.correlation?.columns).toEqual([0, 1]);
	expect(out.excludedFromCorrelation).toContainEqual({ index: 2, reason: 'constant' });
	expect(out.findings.find((f) => f.code === 'constant-column')?.value).toBe(9);
	expect(out.findings[0]?.code).toBe('missing-without-imputation');
});

test('tabular numeric, categorical and datetime summaries use fitted state', async () => {
	const preprocessing = {
		columns: [
			{ name: 'number', kind: 'numeric' },
			{ name: 'category', kind: 'categorical', categories: ['a', 'b'] },
			{ name: 'date', kind: 'datetime' }
		],
		numeric: { missingIndicator: true, scaling: 'standard' },
		datetime: { features: ['year'], missingIndicator: true }
	} as const;
	const input = new Float64Array([1, 0, 0, 2, 1, 86400000, NaN, 0, NaN, 4, NaN, 172800000]);
	const fitted = fitTabularPreprocessor(input, 4, preprocessing);
	const r = { ...request(4, 3), preprocessing };
	const out = await computeDiagnosticsKernel(
		input,
		undefined,
		resolveDatasetDiagnosticsRequest(r),
		fitted,
		checkpoint
	);
	expect(out.dimensionality.encodedColumnCount).toBe(fitted.featureNamesOut.length);
	expect(out.dimensionality.outputColumns).toEqual(fitted.outputColumns);
	expect(out.columns[1]).toMatchObject({ kind: 'categorical', levelCount: 2, rareLevelCount: 2 });
	expect(out.columns[2]).toMatchObject({
		kind: 'datetime',
		min: 0,
		max: 172800000,
		missingCount: 1,
		encodedWidth: 2
	});
	expect(out.correlation).toBeNull();
});

test('metadata validation is pre-read and checkpoint failures stop work', async () => {
	const r = request(4097, 2);
	expect(() => resolveDatasetDiagnosticsRequest({ ...r, thresholds: { vif: 1 } })).toThrow(
		TrainingError
	);
	expect(() =>
		resolveDatasetDiagnosticsRequest({ ...r, model: { algorithm: 'invalid' } as never })
	).toThrow(TrainingError);
	let calls = 0;
	await expect(
		computeDiagnosticsKernel(
			new Float64Array(4097 * 2),
			undefined,
			resolveDatasetDiagnosticsRequest(r),
			undefined,
			async () => {
				if (++calls === 3) throw new Error('stop');
			}
		)
	).rejects.toThrow('stop');
	expect(calls).toBe(3);
});

test('seeded numeric summaries and correlations agree with independent definitions', async () => {
	const n = 200;
	const width = 5;
	let seed = 0x12345678;
	const values = new Float64Array(n * width);
	for (let row = 0; row < n; row++) {
		for (let col = 0; col < width; col++) {
			seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
			values[row * width + col] =
				(row * 7 + col * 13) % 67 === 0 ? NaN : (seed / 0x100000000) * 20 - 10;
		}
	}
	const result = await computeDiagnosticsKernel(
		values,
		undefined,
		resolveDatasetDiagnosticsRequest(request(n, width)),
		undefined,
		checkpoint
	);
	const complete = Array.from({ length: n }, (_, row) => row).filter((row) =>
		Array.from({ length: width }, (_, col) => values[row * width + col]!).every(Number.isFinite)
	);
	const columns = Array.from({ length: width }, (_, col) =>
		Array.from({ length: n }, (_, row) => values[row * width + col]!).filter(Number.isFinite)
	);
	const mean = (xs: readonly number[]) => xs.reduce((sum, x) => sum + x, 0) / xs.length;
	const near = (actual: number, expected: number) =>
		expect(Math.abs(actual - expected)).toBeLessThanOrEqual(
			1e-9 * Math.max(1, Math.abs(expected))
		);
	for (let col = 0; col < width; col++) {
		const summary = result.columns[col];
		if (summary?.kind !== 'numeric') throw new Error('numeric summary expected');
		const observed = columns[col]!;
		const average = mean(observed);
		const sorted = [...observed].sort((a, b) => a - b);
		const quantile = (q: number) => {
			const x = (sorted.length - 1) * q;
			const lo = Math.floor(x);
			return sorted[lo]! + (sorted[Math.ceil(x)]! - sorted[lo]!) * (x - lo);
		};
		near(summary.mean!, average);
		near(summary.standardDeviation!, Math.sqrt(mean(observed.map((x) => (x - average) ** 2))));
		near(summary.q1!, quantile(0.25));
		near(summary.median!, quantile(0.5));
		near(summary.q3!, quantile(0.75));
		near(summary.iqr!, quantile(0.75) - quantile(0.25));
	}
	expect(result.correlation?.rowsUsed).toBe(complete.length);
	for (let i = 0; i < width; i++) {
		for (let j = 0; j < width; j++) {
			const x = complete.map((row) => values[row * width + i]!);
			const y = complete.map((row) => values[row * width + j]!);
			const mx = mean(x),
				my = mean(y);
			const numerator = x.reduce(
				(sum, value, index) => sum + (value - mx) * (y[index]! - my),
				0
			);
			const denominator = Math.sqrt(
				x.reduce((sum, value) => sum + (value - mx) ** 2, 0) *
					y.reduce((sum, value) => sum + (value - my) ** 2, 0)
			);
			near(result.correlation!.matrix.data[i * width + j]!, numerator / denominator);
		}
	}
	// Independently regress each column on an intercept and the other columns.
	for (let target = 0; target < width; target++) {
		const predictors = Array.from({ length: width }, (_, i) => i).filter((i) => i !== target);
		const dimension = predictors.length + 1;
		const normal = Array.from({ length: dimension }, () => new Float64Array(dimension + 1));
		for (const row of complete) {
			const x = [1, ...predictors.map((col) => values[row * width + col]!)];
			const y = values[row * width + target]!;
			for (let i = 0; i < dimension; i++) {
				for (let j = 0; j < dimension; j++) normal[i]![j]! += x[i]! * x[j]!;
				normal[i]![dimension]! += x[i]! * y;
			}
		}
		for (let col = 0; col < dimension; col++) {
			let pivot = col;
			for (let row = col + 1; row < dimension; row++)
				if (Math.abs(normal[row]![col]!) > Math.abs(normal[pivot]![col]!)) pivot = row;
			[normal[col], normal[pivot]] = [normal[pivot]!, normal[col]!];
			const divisor = normal[col]![col]!;
			for (let j = col; j <= dimension; j++) normal[col]![j]! /= divisor;
			for (let row = 0; row < dimension; row++) {
				if (row === col) continue;
				const factor = normal[row]![col]!;
				for (let j = col; j <= dimension; j++)
					normal[row]![j]! -= factor * normal[col]![j]!;
			}
		}
		const y = complete.map((row) => values[row * width + target]!);
		const yMean = mean(y);
		const residual = complete.reduce((sum, row, index) => {
			const estimate =
				normal[0]![dimension]! +
				predictors.reduce(
					(s, col, i) => s + normal[i + 1]![dimension]! * values[row * width + col]!,
					0
				);
			return sum + (y[index]! - estimate) ** 2;
		}, 0);
		const total = y.reduce((sum, value) => sum + (value - yMean) ** 2, 0);
		near(result.varianceInflation!.values[target]!, total / residual);
	}
});

test('datetime missing findings respect threshold equality and exclude datetime analyses', async () => {
	const preprocessing = {
		columns: [{ name: 'date', kind: 'datetime' }],
		datetime: { features: ['year'], missingIndicator: true }
	} as const;
	const input = new Float64Array([
		0,
		86400000,
		NaN,
		172800000,
		259200000,
		NaN,
		345600000,
		432000000
	]);
	const fitted = fitTabularPreprocessor(input, 8, preprocessing);
	for (const [threshold, code] of [
		[0.25, 'high-missing-rate'],
		[0.5, 'missing-values']
	] as const) {
		const out = await computeDiagnosticsKernel(
			input,
			undefined,
			resolveDatasetDiagnosticsRequest({
				...request(8, 1),
				preprocessing,
				thresholds: { highMissingRate: threshold }
			}),
			fitted,
			checkpoint
		);
		expect(out.columns[0]).toMatchObject({
			kind: 'datetime',
			missingCount: 2,
			missingRate: 0.25,
			observedCount: 6,
			min: 0,
			max: 432000000,
			encodedWidth: 2
		});
		expect(out.findings.filter((f) => f.code.includes('missing')).map((f) => f.code)).toEqual([
			code
		]);
		expect(out.excludedFromCorrelation).toEqual([]);
		expect(out.scale).toBeNull();
		expect(out.correlation).toBeNull();
		expect(out.varianceInflation).toBeNull();
	}
});

test('reported numeric thresholds govern equality and the immediately stricter boundary', async () => {
	const n = 10,
		width = 3;
	const input = new Float64Array([
		1, 10, 4, 2, 30, 2, 3, 20, 5, 4, 50, 1, 5, 40, 8, 6, 70, 3, 7, 60, 9, 8, 90, 6, 9, 80, 10,
		10, 100, 7
	]);
	const base = request(n, width);
	const run = (thresholds: DatasetDiagnosticsRequest['thresholds']) =>
		computeDiagnosticsKernel(
			input,
			undefined,
			resolveDatasetDiagnosticsRequest({ ...base, thresholds }),
			undefined,
			checkpoint
		);
	const initial = await run({});
	const ratio = initial.scale!.ratio;
	const pair = initial.correlation!.matrix.data[1]!;
	const vif = initial.varianceInflation!.values[0]!;
	const at = await run({
		scaleRatio: ratio,
		correlation: Math.abs(pair),
		vif,
		dimensionalityRatio: 0.3
	});
	expect(at.findings.some((f) => f.code === 'scale-disparity' && f.value === ratio)).toBe(true);
	expect(
		at.findings.some(
			(f) => f.code === 'high-correlation' && f.columns[0] === 0 && f.columns[1] === 1
		)
	).toBe(true);
	expect(at.findings.some((f) => f.code === 'high-vif' && f.columns[0] === 0)).toBe(true);
	expect(at.findings.some((f) => f.code === 'features-approach-rows' && f.value === 0.3)).toBe(
		true
	);
	const stricter = await run({
		scaleRatio: ratio * (1 + Number.EPSILON),
		correlation: Math.abs(pair) * (1 + Number.EPSILON),
		vif: vif * (1 + Number.EPSILON),
		dimensionalityRatio: 0.30000000000000004
	});
	expect(stricter.findings.some((f) => f.code === 'scale-disparity')).toBe(false);
	expect(
		stricter.findings.some(
			(f) => f.code === 'high-correlation' && f.columns[0] === 0 && f.columns[1] === 1
		)
	).toBe(false);
	expect(stricter.findings.some((f) => f.code === 'high-vif' && f.columns[0] === 0)).toBe(false);
	expect(stricter.findings.some((f) => f.code === 'features-approach-rows')).toBe(false);
});

test('classification counts, imbalance and partition boundaries follow resolved labels', async () => {
	const input = new Float64Array([0, 1, 2, 3, 4, 5]);
	const data = { ...request(6, 1).data, targetCount: 1 };
	const run = (targets: Float64Array, options: Partial<DatasetDiagnosticsRequest>) =>
		computeDiagnosticsKernel(
			input,
			targets,
			resolveDatasetDiagnosticsRequest({
				data,
				model: { algorithm: 'decision-tree-classifier' },
				...options
			}),
			undefined,
			checkpoint
		);
	const balance = await run(new Float64Array([0, 0, 0, 0, 0, 1]), {
		thresholds: { imbalanceRatio: 5, minEventsPerVariable: 1 }
	});
	expect(balance.classBalance).toMatchObject({
		labels: [0, 1],
		counts: [5, 1],
		imbalanceRatio: 5,
		minorityClassIndex: 1
	});
	expect(balance.findings.some((f) => f.code === 'class-imbalance' && f.value === 5)).toBe(true);
	expect(balance.findings.some((f) => f.code === 'low-events-per-variable')).toBe(false);
	const empty = await run(new Float64Array(6), {
		classLabels: ['a', 'b'],
		partition: { kind: 'nested', outerFolds: 2, innerFolds: 2 }
	});
	expect(empty.classBalance).toMatchObject({ counts: [6, 0], imbalanceRatio: Infinity });
	expect(empty.findings.filter((f) => f.code === 'empty-class')).toHaveLength(1);
	expect(empty.findings.some((f) => f.code === 'class-imbalance')).toBe(false);
	expect(empty.dimensionality.partitionIssue?.code).toBe('class-smaller-than-folds');
	const single = await run(new Float64Array(6), { partition: { kind: 'k-fold', folds: 2 } });
	expect(single.classBalance?.labels).toEqual([0]);
	expect(single.dimensionality.minTrainingRows).toBeNull();
	expect(single.dimensionality.partitionIssue).toBeNull();
	expect(single.findings.some((f) => f.code === 'single-observed-class')).toBe(true);
});

test('exclusions and limits preserve listwise semantics and deterministic ordering', async () => {
	const run = (
		n: number,
		width: number,
		input: Float64Array,
		options: Partial<DatasetDiagnosticsRequest> = {}
	) =>
		computeDiagnosticsKernel(
			input,
			undefined,
			resolveDatasetDiagnosticsRequest({ ...request(n, width), ...options }),
			undefined,
			checkpoint
		);
	const absent = await run(3, 3, new Float64Array([1, NaN, 7, 2, NaN, 7, 3, NaN, 7]));
	expect(absent.excludedFromCorrelation).toEqual([
		{ index: 1, reason: 'no-observed-values' },
		{ index: 2, reason: 'constant' }
	]);
	expect(absent.columns[1]).toMatchObject({
		mean: null,
		q1: null,
		median: null,
		q3: null,
		iqr: null
	});
	expect(absent.findings.find((f) => f.code === 'constant-column')).toMatchObject({
		columns: [2],
		value: 7
	});
	const oneRow = await run(3, 2, new Float64Array([1, 2, 2, NaN, NaN, 3]));
	expect(oneRow.correlation).toBeNull();
	expect(oneRow.varianceInflation).toBeNull();
	expect(oneRow.excludedFromCorrelation).toEqual([]);
	const input = new Float64Array([1, 5, 3, 2, 3, 7, 3, 8, 4, 4, 2, 9, 5, 9, 2]);
	const skipped = await run(5, 3, input, { limits: { maxCorrelationColumns: 2 } });
	expect(skipped.correlation).toBeNull();
	expect(skipped.findings.find((f) => f.code === 'correlation-skipped')).toMatchObject({
		value: 3,
		threshold: 2
	});
	const vifSkipped = await run(5, 3, input, { limits: { maxVifColumns: 2 } });
	expect(vifSkipped.correlation).not.toBeNull();
	expect(vifSkipped.varianceInflation).toBeNull();
	expect(vifSkipped.findings.find((f) => f.code === 'vif-skipped')).toMatchObject({
		value: 3,
		threshold: 2
	});
	const insufficient = await run(3, 3, input.slice(0, 9));
	expect(insufficient.findings.find((f) => f.code === 'vif-insufficient-rows')).toMatchObject({
		value: 3,
		threshold: 3
	});
	expect(await run(5, 3, input)).toEqual(await run(5, 3, input));
});

test('invalid metadata is rejected before a provider is read', () => {
	let reads = 0;
	const data = {
		sampleCount: 4,
		featureCount: 2,
		targetCount: 1,
		async load() {
			reads++;
		}
	};
	const bad: DatasetDiagnosticsRequest[] = [
		{ data, partition: { kind: 'k-fold', folds: 2 } },
		{ data, model: { algorithm: 'k-means' }, partition: { kind: 'k-fold', folds: 2 } },
		{
			data,
			model: { algorithm: 'pca' },
			partition: { kind: 'nested', outerFolds: 2, innerFolds: 2 }
		},
		{
			data,
			model: { algorithm: 'linear-regression' },
			partition: { kind: 'holdout', testRatio: 0.2 }
		},
		{
			data,
			model: { algorithm: 'pca-pipeline' },
			partition: { kind: 'nested', outerFolds: 2, innerFolds: 2 }
		},
		{ data, model: { algorithm: 'linear-regression' }, classLabels: ['a', 'b'] },
		{
			data,
			model: {
				algorithm: 'pca-pipeline',
				estimator: { algorithm: 'multinomial-nb' }
			} as never
		},
		{
			data,
			model: {
				algorithm: 'linear-regression',
				options: { solver: { toString: () => 'ols' } }
			} as never
		},
		{ data, thresholds: { correlation: 0 } },
		{ data, limits: { maxVifColumns: 1 } }
	];
	for (const entry of bad) {
		try {
			resolveDatasetDiagnosticsRequest(entry);
			throw new Error('expected invalid-request');
		} catch (error) {
			expect(error).toBeInstanceOf(TrainingError);
			expect((error as TrainingError).code).toBe('invalid-request');
		}
	}
	expect(reads).toBe(0);
});

test('fixed CV and holdout partition sizes match the public fit paths', async () => {
	for (const [count, firstClassCount] of [
		[13, 8],
		[17, 10]
	] as const) {
		const features = Float64Array.from({ length: count }, (_, i) => i);
		const classes = Float64Array.from({ length: count }, (_, i) =>
			Number(i >= firstClassCount)
		);
		const regression = Float64Array.from(features, (x) => 2 * x + 1);
		for (const classifier of [true, false]) {
			const targets = classifier ? classes : regression;
			const data = new ArrayDatasetProvider(count, 1, 1, features, targets);
			const model = classifier
				? { algorithm: 'decision-tree-classifier' as const }
				: { algorithm: 'decision-tree-regressor' as const };
			const predicted = await computeDiagnosticsKernel(
				features,
				classifier ? targets : undefined,
				resolveDatasetDiagnosticsRequest({
					data,
					model,
					partition: { kind: 'k-fold', folds: 3 }
				}),
				undefined,
				checkpoint
			);
			const observed: number[] = [];
			const onModel = (
				_model: unknown,
				context: { kind: string; trainingIndices: Uint32Array }
			) => {
				if (context.kind === 'fold') observed.push(context.trainingIndices.length);
			};
			if (classifier)
				await crossValidate(
					{
						algorithm: 'decision-tree-classifier',
						data,
						folds: 3,
						scoring: 'accuracy',
						randomState: 2
					},
					{ onModel }
				).result;
			else
				await crossValidate(
					{
						algorithm: 'decision-tree-regressor',
						data,
						folds: 3,
						scoring: 'r2',
						randomState: 2
					},
					{ onModel }
				).result;
			expect(predicted.dimensionality.minTrainingRows).toBe(Math.min(...observed));
			expect(predicted.dimensionality.partitionStratified).toBe(classifier);
		}
		const data = new ArrayDatasetProvider(count, 1, 1, features, classes);
		const predicted = await computeDiagnosticsKernel(
			features,
			classes,
			resolveDatasetDiagnosticsRequest({
				data,
				model: { algorithm: 'decision-tree-classifier' },
				partition: { kind: 'holdout', testRatio: 0.25 }
			}),
			undefined,
			checkpoint
		);
		const actual = await holdoutValidate({
			algorithm: 'decision-tree-classifier',
			data,
			testRatio: 0.25,
			randomState: 2
		}).result;
		expect(predicted.dimensionality.minTrainingRows).toBe(actual.trainIndices.length);
		expect(predicted.dimensionality.partitionStratified).toBe(true);
	}
}, 30000);

test('raw quartiles, fitted rare levels and scale decisions preserve their documented bases', async () => {
	for (const [values, expected] of [
		[[7], [7, 7, 7]],
		[
			[1, 3, 5],
			[2, 3, 4]
		],
		[
			[1, 2, 3, 4],
			[1.75, 2.5, 3.25]
		]
	] as const) {
		const out = await computeDiagnosticsKernel(
			Float64Array.from(values),
			undefined,
			resolveDatasetDiagnosticsRequest(request(values.length, 1)),
			undefined,
			checkpoint
		);
		const summary = out.columns[0];
		if (summary?.kind !== 'numeric') throw new Error('numeric summary expected');
		expect([summary.q1, summary.median, summary.q3]).toEqual(expected);
	}
	const preprocessing = {
		columns: [
			{ name: 'a', kind: 'numeric' },
			{ name: 'b', kind: 'numeric' },
			{ name: 'group', kind: 'categorical', categories: ['x', 'y', 'z'] }
		],
		columnOptions: {
			a: { kind: 'numeric', scaling: 'standard' },
			b: { kind: 'numeric', scaling: 'standard' },
			group: {
				kind: 'categorical',
				imputation: { strategy: 'constant', fillValue: 'x' },
				encoding: { kind: 'one-hot', minFrequency: 2 }
			}
		}
	} as const;
	const features = new Float64Array([
		1,
		10,
		0,
		2,
		20,
		NaN,
		3,
		30,
		1,
		4,
		40,
		1,
		5,
		50,
		2,
		6,
		60,
		2
	]);
	const fitted = fitTabularPreprocessor(features, 6, preprocessing);
	const resolved = resolveDatasetDiagnosticsRequest({
		...request(6, 3),
		preprocessing,
		thresholds: { rareLevelMinFrequency: 2 }
	});
	const out = await computeDiagnosticsKernel(features, undefined, resolved, fitted, checkpoint);
	expect(out.scale?.ratio).toBeCloseTo(1, 12);
	expect(out.findings.some((f) => f.code === 'scale-disparity')).toBe(false);
	expect(out.columns[2]).toMatchObject({
		kind: 'categorical',
		rareLevelCount: 1,
		infrequentLevelCount: 0
	});
	const level = out.findings.find((f) => f.code === 'rare-levels');
	expect(level).toMatchObject({ value: 1, threshold: 2 });
});

test('linear quartiles preserve subnormal and opposite-sign extreme values', async () => {
	const tiny = Number.MIN_VALUE;
	const smallestNormal = 2 ** -1022;
	for (const [values, expected] of [
		[
			[tiny, tiny],
			[tiny, tiny, tiny]
		],
		[
			[-tiny, -tiny],
			[-tiny, -tiny, -tiny]
		],
		[
			[tiny, 2 * tiny],
			[tiny, 2 * tiny, 2 * tiny]
		],
		[
			[-3 * tiny, tiny],
			[-2 * tiny, -tiny, 0]
		],
		[
			[0, tiny],
			[0, 0, tiny]
		],
		[
			[smallestNormal - tiny, smallestNormal],
			[smallestNormal - tiny, smallestNormal, smallestNormal]
		],
		[
			[smallestNormal, smallestNormal + tiny],
			[smallestNormal, smallestNormal, smallestNormal + tiny]
		]
	] as const) {
		const out = await computeDiagnosticsKernel(
			Float64Array.from(values),
			undefined,
			resolveDatasetDiagnosticsRequest(request(values.length, 1)),
			undefined,
			checkpoint
		);
		const summary = out.columns[0];
		if (summary?.kind !== 'numeric') throw new Error('numeric summary expected');
		expect([summary.q1, summary.median, summary.q3]).toEqual(expected);
	}
	const extremes = await computeDiagnosticsKernel(
		new Float64Array([-Number.MAX_VALUE, Number.MAX_VALUE]),
		undefined,
		resolveDatasetDiagnosticsRequest(request(2, 1)),
		undefined,
		checkpoint
	);
	const summary = extremes.columns[0];
	if (summary?.kind !== 'numeric') throw new Error('numeric summary expected');
	expect(summary.q1! / Number.MAX_VALUE).toBeCloseTo(-0.5, 15);
	expect(summary.median).toBe(0);
	expect(summary.q3! / Number.MAX_VALUE).toBeCloseTo(0.5, 15);
});

test('nested fit partitions and inner minima match diagnostics for classifier, regressor and PCA pipelines', async () => {
	for (const [count, firstClassCount] of [
		[13, 8],
		[17, 10]
	] as const) {
		for (const seed of [2, 17]) {
			const features = new Float64Array(count * 2);
			for (let i = 0; i < count; i++) {
				features[i * 2] = i;
				features[i * 2 + 1] = i * i + 1;
			}
			for (const mode of [
				'classifier',
				'regressor',
				'pca-classifier',
				'pca-regressor'
			] as const) {
				const classifier = mode.endsWith('classifier');
				const pipeline = mode.startsWith('pca');
				const targets = Float64Array.from({ length: count }, (_, i) =>
					classifier ? Number(i >= firstClassCount) : i * 2 + 1
				);
				const model = pipeline
					? {
							algorithm: 'pca-pipeline' as const,
							estimator: {
								algorithm: classifier
									? ('decision-tree-classifier' as const)
									: ('decision-tree-regressor' as const)
							}
						}
					: {
							algorithm: classifier
								? ('decision-tree-classifier' as const)
								: ('decision-tree-regressor' as const)
						};
				const data = new ArrayDatasetProvider(count, 2, 1, features, targets);
				const predicted = await computeDiagnosticsKernel(
					features,
					classifier ? targets : undefined,
					resolveDatasetDiagnosticsRequest({
						data,
						model,
						partition: { kind: 'nested', outerFolds: 3, innerFolds: 2 }
					}),
					undefined,
					checkpoint
				);
				const outer = createFoldAssignments(
					count,
					3,
					seed,
					classifier ? Array.from(targets) : undefined
				);
				const outerIndices = Array.from({ length: 3 }, (_, fold) =>
					Uint32Array.from(
						Array.from({ length: count }, (_, i) => i).filter((i) => outer[i] !== fold)
					)
				);
				let expected = count;
				for (let fold = 0; fold < 3; fold++) {
					const indices = outerIndices[fold]!;
					const inner = createFoldAssignments(
						indices.length,
						2,
						deriveSeed(seed, fold + 1),
						classifier ? Array.from(indices, (i) => targets[i]!) : undefined
					);
					for (let f = 0; f < 2; f++)
						expected = Math.min(expected, inner.filter((x) => x !== f).length);
				}
				const observed: Uint32Array[] = [];
				const onModel = (
					_model: unknown,
					context: { kind: string; fold?: number; trainingIndices: Uint32Array }
				) => {
					if (context.kind === 'fold') observed.push(context.trainingIndices);
				};
				const common = {
					features,
					targets,
					sampleCount: count,
					featureCount: 2,
					targetCount: 1,
					outerFolds: 3,
					innerFolds: 2,
					strategy: { kind: 'random-search' as const, nTrials: 1 },
					randomState: seed
				};
				if (mode === 'classifier')
					await nestedCrossValidate(
						{
							...common,
							algorithm: 'decision-tree-classifier',
							searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
							scoring: 'accuracy'
						},
						{ onModel }
					).result;
				else if (mode === 'regressor')
					await nestedCrossValidate(
						{
							...common,
							algorithm: 'decision-tree-regressor',
							searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
							scoring: 'r2'
						},
						{ onModel }
					).result;
				else if (mode === 'pca-classifier')
					await nestedCrossValidate(
						{
							...common,
							algorithm: 'pca-pipeline',
							pipelineEstimator: { algorithm: 'decision-tree-classifier' },
							searchSpace: {
								'pca.nComponents': { kind: 'categorical', values: [1] },
								'estimator.maxDepth': { kind: 'categorical', values: [1] }
							},
							scoring: 'accuracy'
						},
						{ onModel }
					).result;
				else
					await nestedCrossValidate(
						{
							...common,
							algorithm: 'pca-pipeline',
							pipelineEstimator: { algorithm: 'decision-tree-regressor' },
							searchSpace: {
								'pca.nComponents': { kind: 'categorical', values: [1] },
								'estimator.maxDepth': { kind: 'categorical', values: [1] }
							},
							scoring: 'r2'
						},
						{ onModel }
					).result;
				expect(observed).toEqual(outerIndices);
				expect(predicted.dimensionality.minTrainingRows).toBe(expected);
				expect(predicted.dimensionality.partitionStratified).toBe(classifier);
			}
		}
	}
}, 60000);

test('fractional and count rarity, one-hot width and imbalance use their exact thresholds', async () => {
	const preprocessing = {
		columns: [{ name: 'group', kind: 'categorical', categories: ['a', 'b', 'c'] }]
	} as const;
	const values = new Float64Array([0, 0, 1, 1, 2, 2, 2, 2, 2, 2]);
	const fitted = fitTabularPreprocessor(values, 10, preprocessing);
	const data = { ...request(10, 1).data, targetCount: 1 };
	const targets = new Float64Array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1]);
	const run = (thresholds: DatasetDiagnosticsRequest['thresholds']) =>
		computeDiagnosticsKernel(
			values,
			targets,
			resolveDatasetDiagnosticsRequest({
				data,
				preprocessing,
				model: { algorithm: 'decision-tree-classifier' },
				thresholds
			}),
			fitted,
			checkpoint
		);
	const at = await run({
		rareLevelMinFrequency: 0.2,
		oneHotWidth: 3,
		imbalanceRatio: 4,
		minEventsPerVariable: 1
	});
	expect(at.findings.some((f) => f.code === 'rare-levels')).toBe(false);
	expect(at.findings.find((f) => f.code === 'large-one-hot-expansion')).toMatchObject({
		value: 3,
		threshold: 3
	});
	expect(at.findings.find((f) => f.code === 'class-imbalance')).toMatchObject({
		value: 4,
		threshold: 4
	});
	expect(at.findings.find((f) => f.code === 'low-events-per-variable')).toMatchObject({
		value: 2 / 3,
		threshold: 1
	});
	const above = await run({
		rareLevelMinFrequency: 0.21,
		oneHotWidth: 4,
		imbalanceRatio: 4.000000000000001,
		minEventsPerVariable: 2 / 3
	});
	expect(above.findings.find((f) => f.code === 'rare-levels')).toMatchObject({
		value: 2,
		threshold: 2.1
	});
	expect(above.findings.some((f) => f.code === 'large-one-hot-expansion')).toBe(false);
	expect(above.findings.some((f) => f.code === 'class-imbalance')).toBe(false);
	expect(above.findings.some((f) => f.code === 'low-events-per-variable')).toBe(false);
	const count = await run({ rareLevelMinFrequency: 3 });
	expect(count.findings.find((f) => f.code === 'rare-levels')).toMatchObject({
		value: 2,
		threshold: 3
	});
});

test('large kernel loops checkpoint at every 2048-row boundary and abort without extra work', async () => {
	const n = 4097;
	const values = Float64Array.from({ length: n * 2 }, (_, i) =>
		i % 2 === 0 ? i / 2 : (i / 2) ** 2
	);
	let calls = 0;
	await computeDiagnosticsKernel(
		values,
		undefined,
		resolveDatasetDiagnosticsRequest(request(n, 2)),
		undefined,
		async () => {
			calls++;
		}
	);
	expect(calls).toBeGreaterThanOrEqual(3 * 5);
	let aborted = 0;
	const error = new Error('cancelled checkpoint');
	const failure = await computeDiagnosticsKernel(
		values,
		undefined,
		resolveDatasetDiagnosticsRequest(request(n, 2)),
		undefined,
		async () => {
			if (++aborted === 3) throw error;
		}
	).then(
		() => undefined,
		(e: unknown) => e
	);
	expect(failure).toBe(error);
	expect(aborted).toBe(3);
});

test('scale ties use source order and model sensitivity controls warning severity', async () => {
	const input = new Float64Array([1, 10, 10, 2, 20, 20, 3, 30, 30, 4, 40, 40]);
	const base = request(4, 3);
	for (const [model, severity] of [
		[undefined, 'info'],
		[{ algorithm: 'k-neighbors-regressor' }, 'warning'],
		[{ algorithm: 'decision-tree-regressor' }, undefined],
		[{ algorithm: 'multinomial-nb' }, undefined]
	] as const) {
		const data =
			model?.algorithm === 'multinomial-nb' ? { ...base.data, targetCount: 1 } : base.data;
		const r = { data, ...(model ? { model } : {}) };
		const out = await computeDiagnosticsKernel(
			input,
			model?.algorithm === 'multinomial-nb' ? new Float64Array([0, 0, 1, 1]) : undefined,
			resolveDatasetDiagnosticsRequest(r),
			undefined,
			checkpoint
		);
		expect(out.scale).toMatchObject({ largestColumn: 1, smallestColumn: 0, ratio: 10 });
		expect(out.findings.find((f) => f.code === 'scale-disparity')?.severity).toBe(severity);
	}
});

test('unsupported model-partition combinations reject and unstratified oversized folds report an issue', async () => {
	const data = { ...request(4, 1).data, targetCount: 1 };
	for (const algorithm of ['pca', 'k-means'] as const) {
		expect(() =>
			resolveDatasetDiagnosticsRequest({
				data,
				model: { algorithm },
				partition: { kind: 'nested', outerFolds: 2, innerFolds: 2 }
			})
		).toThrow(TrainingError);
	}
	const out = await computeDiagnosticsKernel(
		new Float64Array([1, 2, 3, 4]),
		undefined,
		resolveDatasetDiagnosticsRequest({
			data,
			model: { algorithm: 'decision-tree-regressor' },
			partition: { kind: 'k-fold', folds: 5 }
		}),
		undefined,
		checkpoint
	);
	expect(out.dimensionality).toMatchObject({
		minTrainingRows: null,
		partitionStratified: false,
		partitionIssue: { code: 'too-many-folds', parameter: 'folds' }
	});
});

test('single-class diagnostics reproduce entry-point rejection and holdout split semantics', async () => {
	const features = Float64Array.from({ length: 12 }, (_, i) => i);
	const targets = new Float64Array(12);
	const data = new ArrayDatasetProvider(12, 1, 1, features, targets);
	for (const partition of [
		{ kind: 'k-fold', folds: 3 },
		{ kind: 'nested', outerFolds: 3, innerFolds: 2 }
	] as const) {
		const out = await computeDiagnosticsKernel(
			features,
			targets,
			resolveDatasetDiagnosticsRequest({
				data,
				model: { algorithm: 'decision-tree-classifier' },
				partition
			}),
			undefined,
			checkpoint
		);
		expect(out.classBalance?.labels).toEqual([0]);
		expect(out.dimensionality).toMatchObject({ minTrainingRows: null, partitionIssue: null });
		expect(out.findings.find((f) => f.code === 'single-observed-class')).toMatchObject({
			value: 1,
			threshold: 2
		});
	}
	const cvError = await crossValidate({
		algorithm: 'decision-tree-classifier',
		data,
		folds: 3,
		scoring: 'accuracy'
	}).result.then(
		() => undefined,
		(e: unknown) => e
	);
	expect((cvError as Error).message).toBe('Invalid classLabels or target indices.');
	const nestedError = await nestedCrossValidate({
		algorithm: 'decision-tree-classifier',
		features,
		targets,
		sampleCount: 12,
		featureCount: 1,
		targetCount: 1,
		outerFolds: 3,
		innerFolds: 2,
		searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
		scoring: 'accuracy',
		strategy: { kind: 'random-search', nTrials: 1 }
	}).result.then(
		() => undefined,
		(e: unknown) => e
	);
	expect((nestedError as Error).message).toBe('Classification requires at least two classes.');
	const holdout = await holdoutValidate({
		algorithm: 'decision-tree-classifier',
		data,
		testRatio: 0.25,
		randomState: 7
	}).result;
	const out = await computeDiagnosticsKernel(
		features,
		targets,
		resolveDatasetDiagnosticsRequest({
			data,
			model: { algorithm: 'decision-tree-classifier' },
			partition: { kind: 'holdout', testRatio: 0.25 }
		}),
		undefined,
		checkpoint
	);
	expect(out.dimensionality.minTrainingRows).toBe(holdout.trainIndices.length);
}, 30000);

test('nested accepted algorithm set matches entry points and rejects unsupported paths before hooks', async () => {
	expect(NESTED_CV_ALGORITHMS).toHaveLength(15);
	expect(new Set(NESTED_CV_ALGORITHMS)).toEqual(
		new Set([...CROSS_VALIDATION_ALGORITHMS, 'pca-pipeline'])
	);
	for (const algorithm of ['k-means', 'pca'] as const) {
		let hooks = 0;
		const features = Float64Array.from({ length: 12 }, (_, i) => i);
		const run = nestedCrossValidate(
			{
				algorithm: algorithm as never,
				features,
				targets: features,
				sampleCount: 12,
				featureCount: 1,
				targetCount: 1,
				outerFolds: 2,
				innerFolds: 2,
				searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
				scoring: 'r2',
				strategy: { kind: 'random-search', nTrials: 1 }
			},
			{
				onModel: () => {
					hooks++;
				}
			}
		);
		const error = await run.result.then(
			() => undefined,
			(e: unknown) => e
		);
		expect(error).toBeInstanceOf(TrainingError);
		expect(hooks).toBe(0);
	}
}, 30000);

test('all-missing and constant datetime sources remain outside numeric analyses', async () => {
	const columns = [{ name: 'date', kind: 'datetime' }] as const;
	const values = new Float64Array([NaN, NaN, NaN, NaN]);
	const preprocessing = {
		columns,
		datetime: {
			imputation: { strategy: 'constant', fillValue: 0 },
			timeZone: 'America/New_York',
			features: ['year']
		}
	} as const;
	const fitted = fitTabularPreprocessor(values, 4, preprocessing);
	const out = await computeDiagnosticsKernel(
		values,
		undefined,
		resolveDatasetDiagnosticsRequest({ ...request(4, 1), preprocessing }),
		fitted,
		checkpoint
	);
	expect(out.columns[0]).toMatchObject({
		kind: 'datetime',
		min: null,
		max: null,
		observedCount: 0,
		timeZone: 'America/New_York'
	});
	expect(out.findings.map((f) => f.code)).not.toContain('constant-column');
	expect(out.excludedFromCorrelation).toEqual([]);
	expect(() => fitTabularPreprocessor(values, 4, { columns })).toThrow(TrainingError);
	const constant = new Float64Array([0, 0, 0, 0]);
	const constantFit = fitTabularPreprocessor(constant, 4, { columns });
	const result = await computeDiagnosticsKernel(
		constant,
		undefined,
		resolveDatasetDiagnosticsRequest({ ...request(4, 1), preprocessing: { columns } }),
		constantFit,
		checkpoint
	);
	expect(result.findings.some((f) => f.code === 'constant-column')).toBe(false);
	expect(result.scale).toBeNull();
});

test('extreme finite input never produces non-finite summaries or correlations', async () => {
	const input = new Float64Array([-1e200, -1e200, -5e199, -5e199, 5e199, 5e199, 1e200, 1e200]);
	const result = await computeDiagnosticsKernel(
		input,
		undefined,
		resolveDatasetDiagnosticsRequest(request(4, 2)),
		undefined,
		checkpoint
	);
	const first = result.columns[0];
	if (first?.kind !== 'numeric') throw new Error('numeric summary expected');
	expect(Number.isFinite(first.mean)).toBe(true);
	expect(Number.isFinite(first.standardDeviation)).toBe(true);
	expect(result.correlation?.matrix.data[1]).toBeCloseTo(1, 12);
	const overflow = new Float64Array([-1e308, -1e308, 1e308, 1e308]);
	const error = await computeDiagnosticsKernel(
		overflow,
		undefined,
		resolveDatasetDiagnosticsRequest(request(4, 1)),
		undefined,
		checkpoint
	).then(
		() => undefined,
		(e: unknown) => e
	);
	expect(error).toBeInstanceOf(TrainingError);
	expect((error as TrainingError).code).toBe('numerical-failure');
});

test('numeric moments and correlations retain small differences around large offsets', async () => {
	const base = 1e16;
	for (const sign of [1, -1]) {
		const input = new Float64Array([
			sign * base,
			sign * base,
			sign * (base + 2),
			sign * (base + 4),
			sign * (base + 4),
			sign * (base + 2)
		]);
		const result = await computeDiagnosticsKernel(
			input,
			undefined,
			resolveDatasetDiagnosticsRequest(request(3, 2)),
			undefined,
			checkpoint
		);
		for (const column of result.columns) {
			if (column.kind !== 'numeric') throw new Error('numeric summary expected');
			expect(column.mean).toBe(sign * (base + 2));
			expect(column.standardDeviation!).toBeCloseTo(Math.sqrt(8 / 3), 12);
		}
		expect(result.correlation?.matrix.data[1]).toBeCloseTo(0.5, 12);
		expect(result.varianceInflation?.values[0]).toBeCloseTo(4 / 3, 12);
		expect(result.varianceInflation?.values[1]).toBeCloseTo(4 / 3, 12);
		expect(result.findings.some((finding) => finding.code === 'perfect-collinearity')).toBe(
			false
		);
	}
	const pair = await computeDiagnosticsKernel(
		new Float64Array([base, base + 2]),
		undefined,
		resolveDatasetDiagnosticsRequest(request(2, 1)),
		undefined,
		checkpoint
	);
	const column = pair.columns[0];
	if (column?.kind !== 'numeric') throw new Error('numeric summary expected');
	expect(column.standardDeviation).toBe(1);
});

test('centred correlations stay finite across extreme ranges and tiny magnitudes', async () => {
	for (const magnitude of [1e-310, 1e200, 1e308]) {
		const input = new Float64Array([
			-magnitude,
			-magnitude / 2,
			0,
			0,
			magnitude,
			magnitude / 2
		]);
		const result = await computeDiagnosticsKernel(
			input,
			undefined,
			resolveDatasetDiagnosticsRequest(request(3, 2)),
			undefined,
			checkpoint
		);
		expect(result.correlation?.matrix.data[1]).toBeCloseTo(1, 12);
		for (const column of result.columns) {
			if (column.kind !== 'numeric') throw new Error('numeric summary expected');
			expect(column.mean).toBe(0);
			expect(Number.isFinite(column.standardDeviation)).toBe(true);
			expect(column.standardDeviation!).toBeGreaterThan(0);
		}
	}
	// The population SD is smaller than the least representable double and
	// rounds to zero, but these columns are still nonconstant.
	const subnormal = await computeDiagnosticsKernel(
		new Float64Array([0, 0, 0, 0, Number.MIN_VALUE, Number.MIN_VALUE]),
		undefined,
		resolveDatasetDiagnosticsRequest(request(3, 2)),
		undefined,
		checkpoint
	);
	expect(subnormal.excludedFromCorrelation).toEqual([]);
	expect(subnormal.correlation?.matrix.data[1]).toBeCloseTo(1, 12);
	expect(subnormal.findings.some((finding) => finding.code === 'constant-column')).toBe(false);
});

test('opposite extreme values retain a small finite mean across input orders', async () => {
	for (const residual of [1e292, 1e-300]) {
		for (const values of [
			[1e308, -1e308, residual],
			[1e308, residual, -1e308],
			[residual, 1e308, -1e308]
		]) {
			const result = await computeDiagnosticsKernel(
				new Float64Array(values),
				undefined,
				resolveDatasetDiagnosticsRequest(request(3, 1)),
				undefined,
				checkpoint
			);
			const column = result.columns[0];
			if (column?.kind !== 'numeric') throw new Error('numeric summary expected');
			expect(column.mean! / (residual / 3)).toBeCloseTo(1, 14);
		}
	}
	const tiny = await computeDiagnosticsKernel(
		new Float64Array([1e308, -1e308, Number.MIN_VALUE, Number.MIN_VALUE, Number.MIN_VALUE]),
		undefined,
		resolveDatasetDiagnosticsRequest(request(5, 1)),
		undefined,
		checkpoint
	);
	const column = tiny.columns[0];
	if (column?.kind !== 'numeric') throw new Error('numeric summary expected');
	expect(column.mean).toBe(Number.MIN_VALUE);
});

test('subnormal means avoid rounding each addend before summation', async () => {
	const unit = Number.MIN_VALUE;
	for (const [values, expected] of [
		[[3 * unit, -5 * unit], -unit],
		[[-5 * unit, -4 * unit], -4 * unit],
		[[-4 * unit, -5 * unit], -4 * unit]
	] as const) {
		const result = await computeDiagnosticsKernel(
			new Float64Array(values),
			undefined,
			resolveDatasetDiagnosticsRequest(request(values.length, 1)),
			undefined,
			checkpoint
		);
		const column = result.columns[0];
		if (column?.kind !== 'numeric') throw new Error('numeric summary expected');
		expect(column.mean).toBe(expected);
	}
});

test('negative correlations compare magnitude and single declared classes preserve partition behaviour', async () => {
	const input = new Float64Array([1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6]);
	const data = { ...request(6, 2).data, targetCount: 1 };
	const targets = new Float64Array(6);
	const opts = {
		data,
		model: { algorithm: 'decision-tree-classifier' },
		classLabels: ['a', 'b']
	} as const;
	const baseline = await computeDiagnosticsKernel(
		input,
		targets,
		resolveDatasetDiagnosticsRequest(opts),
		undefined,
		checkpoint
	);
	const signed = baseline.correlation!.matrix.data[1]!;
	expect(signed).toBeCloseTo(-1, 12);
	const out = await computeDiagnosticsKernel(
		input,
		targets,
		resolveDatasetDiagnosticsRequest({
			...opts,
			thresholds: { correlation: Math.abs(signed) },
			partition: { kind: 'k-fold', folds: 3 }
		}),
		undefined,
		checkpoint
	);
	expect(out.findings.find((f) => f.code === 'high-correlation')).toMatchObject({
		columns: [0, 1],
		value: signed,
		threshold: Math.abs(signed)
	});
	expect(out.dimensionality.minTrainingRows).toBe(4);
	expect(out.findings.find((f) => f.code === 'empty-class')).toMatchObject({ classIndex: 1 });
	expect(out.findings.find((f) => f.code === 'single-observed-class')).toMatchObject({
		value: 1,
		threshold: 2
	});
	const nested = await computeDiagnosticsKernel(
		input,
		targets,
		resolveDatasetDiagnosticsRequest({
			...opts,
			partition: { kind: 'nested', outerFolds: 3, innerFolds: 2 }
		}),
		undefined,
		checkpoint
	);
	expect(nested.dimensionality.partitionIssue?.code).toBe('class-smaller-than-folds');
	const equality = await computeDiagnosticsKernel(
		new Float64Array([1, 0, 0, 1]),
		undefined,
		resolveDatasetDiagnosticsRequest(request(2, 2)),
		undefined,
		checkpoint
	);
	expect(equality.findings.find((f) => f.code === 'features-exceed-rows')).toMatchObject({
		value: 2,
		threshold: 2
	});
});

test('worked example reports expected statistics and findings', async () => {
	const features = new Float64Array([1, 100, 2, 300, 3, 200, 4, 500, 5, 400, 6, 600]);
	const targets = new Float64Array([0, 0, 0, 0, 0, 1]);
	const data = { ...request(6, 2).data, targetCount: 1 };
	const out = await computeDiagnosticsKernel(
		features,
		targets,
		resolveDatasetDiagnosticsRequest({
			data,
			model: { algorithm: 'k-neighbors-classifier' },
			classLabels: ['a', 'b']
		}),
		undefined,
		checkpoint
	);
	expect(out.scale!.ratio).toBeCloseTo(100, 10);
	expect(out.correlation!.matrix.data[1]!).toBeCloseTo(31 / 35, 10);
	expect(out.varianceInflation!.values[0]!).toBeCloseTo(1225 / 264, 10);
	expect(out.classBalance?.counts).toEqual([5, 1]);
	expect(out.dimensionality.eventsPerVariable).toBe(0.5);
	expect(out.findings.map((f) => f.code)).toEqual([
		'scale-disparity',
		'high-correlation',
		'low-events-per-variable',
		'class-imbalance'
	]);
});

test('declared labels use the same fixed-CV partition sizes and infeasibility issue', async () => {
	for (const count of [13, 17]) {
		const features = Float64Array.from({ length: count }, (_, i) => i);
		const targets = Float64Array.from({ length: count }, (_, i) =>
			Number(i >= Math.ceil(count * 0.6))
		);
		const data = new ArrayDatasetProvider(count, 1, 1, features, targets);
		const partition = { kind: 'k-fold', folds: 3 } as const;
		const out = await computeDiagnosticsKernel(
			features,
			targets,
			resolveDatasetDiagnosticsRequest({
				data,
				model: { algorithm: 'decision-tree-classifier' },
				classLabels: ['a', 'b'],
				partition
			}),
			undefined,
			checkpoint
		);
		const sizes: number[] = [];
		await crossValidate(
			{
				data,
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b'],
				folds: 3,
				scoring: 'accuracy'
			},
			{
				onModel: (_model, context) => {
					if (context.kind === 'fold') sizes.push(context.trainingIndices.length);
				}
			}
		).result;
		expect(out.dimensionality.minTrainingRows).toBe(Math.min(...sizes));
	}
	const targets = new Float64Array([0, 0, 0, 0, 1]);
	const data = { ...request(5, 1).data, targetCount: 1 };
	const partition = { kind: 'k-fold', folds: 3 } as const;
	const result = await computeDiagnosticsKernel(
		new Float64Array([1, 2, 3, 4, 5]),
		targets,
		resolveDatasetDiagnosticsRequest({
			data,
			model: { algorithm: 'decision-tree-classifier' },
			partition
		}),
		undefined,
		checkpoint
	);
	const expected = checkStratifiedPartition([4, 1], partition);
	if (expected.feasible) throw new Error('expected infeasible partition');
	expect(result.dimensionality).toMatchObject({
		minTrainingRows: null,
		partitionIssue: expected.issue
	});
}, 30000);

test('ordinal scale uses imputed ordered codes and the fitted scaler', async () => {
	const preprocessing = {
		columns: [
			{ name: 'n', kind: 'numeric' },
			{ name: 'rank', kind: 'categorical', categories: ['a', 'b', 'c'] }
		],
		columnOptions: {
			rank: {
				kind: 'categorical',
				encoding: { kind: 'ordinal', order: ['a', 'b', 'c'] },
				imputation: { strategy: 'constant', fillValue: 'a' },
				scaling: 'min-max'
			}
		}
	} as const;
	const values = new Float64Array([1, 0, 2, 1, 3, 2, 4, NaN]);
	const fitted = fitTabularPreprocessor(values, 4, preprocessing);
	const out = await computeDiagnosticsKernel(
		values,
		undefined,
		resolveDatasetDiagnosticsRequest({ ...request(4, 2), preprocessing }),
		fitted,
		checkpoint
	);
	const expected = Math.sqrt(1.25) / (Math.sqrt(0.6875) / 2);
	expect(out.scale!.ratio).toBeCloseTo(expected, 12);
	expect(out.scale).toMatchObject({ largestColumn: 0, smallestColumn: 1 });
});
