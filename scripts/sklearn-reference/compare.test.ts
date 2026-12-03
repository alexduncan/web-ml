import { describe, expect, test } from 'bun:test';
import { array } from 'numpy-ts/core';
import { checkClassifierCoverage, classifierCases } from './classifier-cases';
import {
	compareBinaryMargins,
	compareNumericArrays,
	parseReferenceOutput,
	compareClassifier,
	compareClassifierParameters,
	readBinaryMarginTensor,
	compareRegressor,
	compareKMeans,
	comparePca,
	compareTreeInspection,
	pcaProjector,
	checkFullCatalogueCoverage
} from './compare';
import { extendedCases } from './extended-cases';
import {
	assertNonDegenerateMultinomialReference,
	benchmarkCases,
	buildReport,
	parseArguments
} from '../benchmark-sklearn';

describe('expanded differential contracts', () => {
	test('validates and compares tree inspection with shape and tolerance checks', () => {
		const expected = [
			{
				model_id: 'decision-tree-regressor',
				case_id: 'tree',
				reference_kind: 'regressor' as const
			}
		];
		const valid = {
			model_id: 'decision-tree-regressor',
			case_id: 'tree',
			reference_kind: 'regressor',
			predictions: [1],
			n_leaves: 2,
			pruning_path: { ccp_alphas: [0, 0.5], impurities: [0, 1] }
		};
		const parse = (candidate: unknown) =>
			parseReferenceOutput(
				JSON.stringify({ sklearn_version: '1.9.1', cases: [candidate] }),
				expected
			);
		expect(parse(valid).cases[0]).toMatchObject({
			n_leaves: 2,
			pruning_path: valid.pruning_path
		});
		for (const bad of [
			{ n_leaves: 0 },
			{ n_leaves: 1.5 },
			{ pruning_path: { ccp_alphas: [0], impurities: [0, 1] } },
			{ pruning_path: { ccp_alphas: [1], impurities: [0] } },
			{ pruning_path: { ccp_alphas: [0, null], impurities: [0, 1] } }
		])
			expect(() => parse({ ...valid, ...bad })).toThrow();
		const observed = { nLeaves: 2, ccpAlphas: [0, 0.5 + 1e-10], impurities: [0, 1] };
		const options = { atol: 1e-9, rtol: 1e-9, comparePath: true };
		expect(compareTreeInspection(valid, observed, options).passed).toBe(true);
		expect(compareTreeInspection(valid, { ...observed, nLeaves: 3 }, options).passed).toBe(
			false
		);
		expect(compareTreeInspection(valid, { ...observed, ccpAlphas: [0] }, options).passed).toBe(
			false
		);
		expect(
			compareTreeInspection(valid, { ...observed, ccpAlphas: [0, 0.6] }, options).passed
		).toBe(false);
		expect(
			compareTreeInspection(valid, { ...observed, impurities: [0, 2] }, options).passed
		).toBe(false);
	});
	test('registers each new tree case and preserves legacy classifier count', () => {
		const trees = classifierCases.filter((item) => item.expandedOnly);
		expect(trees).toHaveLength(14);
		expect(
			classifierCases.filter((item) => !item.expandedOnly).length + benchmarkCases.length
		).toBe(18);
		expect(trees.every((item) => item.yTrain.every((label) => typeof label === 'string'))).toBe(
			true
		);
		expect(
			extendedCases.filter(
				(item) =>
					item.model_id === 'decision-tree-regressor' && item.case_id.startsWith('tree-')
			)
		).toHaveLength(5);
		for (const item of [
			...trees.map((item) => item.referenceOptions),
			...extendedCases
				.filter((item) => item.tree_inspection)
				.map((item) => item.reference_options)
		])
			if (Number(item.ccp_alpha) > 0) expect(Number.isFinite(item.ccp_alpha)).toBe(true);
	});
	test('PCA projector is invariant to component sign flips', () => {
		const positive = pcaProjector([1, 0, 0, 0, 1, 0], 2, 3);
		const flipped = pcaProjector([-1, 0, 0, 0, -1, 0], 2, 3);
		expect(Array.from(positive)).toEqual(Array.from(flipped));
		expect(() => pcaProjector([1], 2, 3)).toThrow();
	});
	test('covers all 16 models and rejects missing coverage', () => {
		const ids = [
			'linear-regression',
			...classifierCases.map((c) => c.worker.algorithm),
			...extendedCases.map((c) => c.model_id)
		];
		expect(() => checkFullCatalogueCoverage(ids)).not.toThrow();
		expect(() => checkFullCatalogueCoverage(ids.filter((x) => x !== 'pca'))).toThrow();
	});
	test('compares regression shape, clustering bijections and PCA values', () => {
		expect(compareRegressor([1], [1], 2, 1e-9, 1e-9).passed).toBe(false);
		expect(compareRegressor([NaN], [1], 1, 1e-9, 1e-9).passed).toBe(false);
		const a = { labels: [0, 0, 1, 1], predictions: [0, 1], inertia: 2 },
			b = { labels: [1, 1, 0, 0], predictions: [1, 0], inertia: 2 };
		expect(compareKMeans(a, b, 1e-9, 1e-9).passed).toBe(true);
		expect(compareKMeans(a, { ...b, labels: [1, 0, 0, 0] }, 1e-9, 1e-9).passed).toBe(false);
		expect(compareKMeans(a, { ...b, inertia: 3 }, 1e-9, 1e-9).passed).toBe(false);
		const p = {
			explained_variance: [2, 1],
			explained_variance_ratio: [2 / 3, 1 / 3],
			singular_values: [2, 1],
			reconstruction: [1, 2],
			projector: [1, 0, 0, 1]
		};
		expect(Object.values(comparePca(p, { ...p }, 1e-9, 1e-9)).every((x) => x.passed)).toBe(
			true
		);
		expect(
			comparePca(p, { ...p, explained_variance: [3, 1] }, 1e-9, 1e-9).explained_variance!
				.passed
		).toBe(false);
	});
	test('requires discriminants in expanded references and distinguishes Ridge', () => {
		const output = JSON.stringify({
			sklearn_version: '1.9.1',
			cases: [
				{
					model_id: 'linear-regression',
					case_id: 'ridge',
					reference_kind: 'ridge',
					predictions: [1],
					coefficients: [1],
					intercept: 0,
					residuals: [0]
				}
			]
		});
		expect(
			parseReferenceOutput(output, [
				{ model_id: 'linear-regression', case_id: 'ridge', reference_kind: 'ridge' }
			]).cases[0]
		).toHaveProperty('reference_kind', 'ridge');
		expect(() =>
			parseReferenceOutput(output, [
				{ model_id: 'linear-regression', case_id: 'ridge', reference_kind: 'ols' }
			])
		).toThrow();
	});
	test('keeps legacy report projection and model filters stable', () => {
		expect(benchmarkCases.map((c) => c.caseId)).toEqual([
			'full-rank-intercept',
			'full-rank-no-intercept',
			'rank-deficient'
		]);
		expect(parseArguments(['--legacy', '--model', 'linear-regression'])).toEqual({
			legacy: true,
			modelId: 'linear-regression',
			output: undefined
		});
		expect(() => parseArguments(['--legacy', '--output', 'out'])).toThrow();
		expect(() => parseArguments(['--model', 'unknown'])).toThrow();
		const cases = [{ passed: true }];
		expect(JSON.stringify(buildReport(undefined, true, '1.9.1', cases), null, 2)).toBe(
			'{\n  "modelId": "all",\n  "scikitLearnVersion": "1.9.1",\n  "caseCount": 1,\n  "passed": true,\n  "cases": [\n    {\n      "passed": true\n    }\n  ]\n}'
		);
		expect(JSON.stringify(buildReport('linear-regression', true, '1.9.1', cases))).toContain(
			'"fitIntercept":"case-specific"'
		);
	});
});

describe('scikit-learn differential comparison helpers', () => {
	test('uses absolute and relative tolerances together', () => {
		const result = compareNumericArrays([0.25, 100.0000005], [0.25, 100], 1e-9, 1e-8);

		expect(result.passed).toBe(true);
		expect(result.maxAbsoluteError).toBeCloseTo(5e-7, 12);
		expect(result.maxThresholdRatio).toBeLessThan(1);
	});

	test('fails values beyond tolerance and shape mismatches', () => {
		const numericMismatch = compareNumericArrays([1.01], [1], 1e-4, 1e-4);
		const shapeMismatch = compareNumericArrays([1], [1, 2], 1e-4, 1e-4);

		expect(numericMismatch.passed).toBe(false);
		expect(numericMismatch.maxThresholdRatio).toBeGreaterThan(1);
		expect(shapeMismatch.passed).toBe(false);
		expect(shapeMismatch.maxAbsoluteError).toBe(Number.POSITIVE_INFINITY);
	});

	test('rejects non-finite values and invalid reference payloads', () => {
		expect(compareNumericArrays([Number.NaN], [0], 1e-9, 1e-9).passed).toBe(false);
		expect(() => parseReferenceOutput('{not json', [])).toThrow('invalid JSON');
		expect(() =>
			parseReferenceOutput(
				'{"error":{"code":"version-mismatch","message":"Expected 1.9.1, found 1.8.0."}}',
				[]
			)
		).toThrow('version-mismatch');
	});

	test('validates successful output version and numeric fields', () => {
		const response = parseReferenceOutput(
			JSON.stringify({
				model_id: 'linear-regression',
				sklearn_version: '1.9.1',
				cases: [
					{
						model_id: 'linear-regression',
						case_id: 'full-rank',
						coefficients: [2, -3],
						intercept: 5,
						predictions: [7],
						residuals: [0]
					}
				]
			}),
			[{ model_id: 'linear-regression', case_id: 'full-rank' }]
		);

		expect(response.sklearn_version).toBe('1.9.1');
		expect(response.cases[0]).toMatchObject({ coefficients: [2, -3] });
		expect(() =>
			parseReferenceOutput(
				JSON.stringify({
					model_id: 'linear-regression',
					sklearn_version: '1.9.0',
					cases: []
				}),
				[]
			)
		).toThrow('version mismatch');
	});
});

describe('classifier reference coverage and comparisons', () => {
	const ids = classifierCases.map((testCase) => testCase.worker.algorithm);
	test('checks the registered classifier IDs against the public catalogue', () => {
		expect(() => checkClassifierCoverage(ids)).not.toThrow();
		expect(() => checkClassifierCoverage(ids.slice(1))).toThrow('missing');
		expect(() => checkClassifierCoverage([...ids, 'invented'])).toThrow('invented');
	});

	const identity = { model_id: 'bernoulli-nb', case_id: 'thresholded-events' };
	const labels = ['red', 'blue'];
	const reference = {
		classes: labels,
		predictions: labels,
		probabilities: [
			[0.9, 0.1],
			[0.25, 0.75]
		]
	};
	const reversed = {
		classes: ['blue', 'red'],
		predictions: labels,
		probabilities: [
			[0.1, 0.9],
			[0.75, 0.25]
		]
	};
	const compare = (actual: typeof reference) =>
		compareClassifier(actual, reference, labels, 2, 1e-9);
	test('aligns probabilities by original label and compares each cell', () => {
		expect(compare(reversed).probabilities?.passed).toBe(true);
		expect(
			compare({ ...reversed, probabilities: reference.probabilities }).probabilities?.passed
		).toBe(false);
	});
	test('detects wrong decisions even when probabilities agree', () => {
		expect(compare({ ...reference, predictions: ['blue', 'blue'] }).labels).toMatchObject({
			passed: false,
			mismatches: [{ row: 0, actual: 'blue', expected: 'red' }]
		});
	});
	test('rejects wrong axes, counts, missing or ragged matrices, and non-finite probabilities', () => {
		expect(() => compare({ ...reference, classes: ['red', 'red'] })).toThrow('Class axis');
		expect(() => compare({ ...reference, predictions: ['blue'] })).toThrow('prediction count');
		expect(() => compare({ ...reference, probabilities: [[0.9], [0.25, 0.75, 0]] })).toThrow(
			'probability matrix'
		);
		expect(() =>
			compareClassifier(
				{ ...reference, probabilities: undefined },
				reference,
				labels,
				2,
				1e-9
			)
		).toThrow('probability matrix');
		expect(
			compare({
				...reference,
				probabilities: [
					[NaN, 0.1],
					[0.25, 0.75]
				]
			}).probabilities?.passed
		).toBe(false);
		expect(() =>
			compareClassifier(
				reference,
				{ ...reference, predictions: ['red', 'red'] },
				labels,
				2,
				null
			)
		).toThrow('fewer than two classes');
	});
	test('rejects missing, duplicate and misidentified reference cases', () => {
		const output = { ...identity, ...reference };
		const parse = (cases: unknown[]) =>
			parseReferenceOutput(JSON.stringify({ sklearn_version: '1.9.1', cases }), [identity]);
		expect(parse([output]).cases).toHaveLength(1);
		expect(() => parse([])).toThrow('Missing reference');
		expect(() => parse([output, output])).toThrow('duplicate');
		expect(() => parse([{ ...output, model_id: 'multinomial-nb' }])).toThrow('Unexpected');
		expect(() => parse([{ ...output, probabilities: [null] }])).toThrow('finite numeric array');
		expect(() => parse([{ ...output, margins: [[1], [-1]] }])).toThrow('finite numeric array');
		expect(() => parse([{ ...output, margins: [1, null] }])).toThrow('finite numeric array');
	});

	test('the duplicate KNN query selects three coincident rows and reverses its majority at k=5', () => {
		const fixtures = classifierCases.filter((item) =>
			item.caseId.startsWith('duplicate-votes-')
		);
		expect(fixtures).toHaveLength(2);
		for (const weights of ['uniform', 'distance']) {
			const fixture = fixtures.find((item) => item.caseId === `duplicate-votes-${weights}`)!;
			expect(fixture.worker.options).toMatchObject({ nNeighbors: 5, weights });
			expect(fixture.referenceOptions).toMatchObject({ n_neighbors: 5, weights });
			const query = fixture.xPredict[0]![0]!;
			const neighbors = fixture.xTrain
				.map(([x], row) => ({
					distance: Math.abs(x! - query),
					label: fixture.yTrain[row]
				}))
				.sort((left, right) => left.distance - right.distance);
			expect(neighbors[4]!.distance).toBeLessThan(neighbors[5]!.distance);
			expect(
				neighbors
					.slice(0, 5)
					.map(({ label }) => label)
					.sort()
			).toEqual(['A', 'A', 'B', 'B', 'B']);
			expect(
				neighbors
					.filter(({ distance }) => distance === 0)
					.map(({ label }) => label)
					.sort()
			).toEqual(['A', 'A', 'B']);
		}
	});

	test('three raw OvR columns expose a permutation or row normalisation despite matching labels', () => {
		const classes = ['blue', 'green', 'red'];
		const probabilities = [
			[0.8, 0.3, 0.1],
			[0.2, 0.7, 0.3],
			[0.3, 0.1, 0.9]
		];
		const ref = { classes, predictions: classes, probabilities };
		const worker = {
			classes: ['green', 'red', 'blue'],
			predictions: classes,
			probabilities: probabilities.map(([blue, green, red]) => [green!, red!, blue!])
		};
		const check = (rows: number[][]) =>
			compareClassifier({ ...worker, probabilities: rows }, ref, classes, 3, 1e-5)
				.probabilities?.passed;
		expect(check(worker.probabilities)).toBe(true);
		expect(check(probabilities)).toBe(false);
		expect(
			check(
				worker.probabilities.map((row) => {
					const sum = row.reduce((a, b) => a + b, 0);
					return row.map((p) => p / sum);
				})
			)
		).toBe(false);
	});

	test('aligns signed binary margins by label, preserving their magnitude', () => {
		const ref = {
			classes: ['inner', 'outer'],
			predictions: ['inner', 'outer'],
			margins: [-0.1, 1.4]
		};
		const worker = { ...ref, margins: [0.1, -1.4] };
		const check = (output: typeof ref, positive = 'outer') =>
			compareBinaryMargins(output, ref, 2, positive, 1e-5);
		expect(check(worker).passed).toBe(true);
		expect(check(worker, 'inner').passed).toBe(true);
		expect(check({ ...ref, classes: ['outer', 'inner'] }).passed).toBe(true);
		expect(check(ref).passed).toBe(false);
		expect(check({ ...worker, margins: [1, -1] }).passed).toBe(false);
		expect(check({ ...worker, margins: [NaN, -1.4] }).passed).toBe(false);
		expect(() => check(worker, 'unknown')).toThrow('positive label');
		expect(() => check({ ...worker, classes: ['outer', 'outer'] })).toThrow(
			'two distinct labels'
		);
		expect(() => check({ ...worker, margins: [0.1] })).toThrow('each of 2');
		expect(() =>
			compareBinaryMargins({ ...worker, margins: undefined }, ref, 2, 'outer', 1e-5)
		).toThrow('each of 2');
		expect(() =>
			compareBinaryMargins(worker, { ...ref, margins: undefined }, 2, 'outer', 1e-5)
		).toThrow('each of 2');
		expect(() => compareBinaryMargins(worker, ref, 2, 'outer', 0)).toThrow(
			'positive finite margin tolerance'
		);
	});

	test('requires a worker binary margin tensor of shape [holdouts, 1]', () => {
		expect(readBinaryMarginTensor(array([[0.1], [-1.4]]), 2)).toEqual([0.1, -1.4]);
		for (const tensor of [
			array([0.1, -1.4]),
			array([[0.1, -1.4]]),
			array([[0.1], [-1.4], [1]])
		])
			expect(() => readBinaryMarginTensor(tensor, 2)).toThrow('shape [2, 1]');
	});

	describe('multinomial differential comparisons', () => {
		const labels = ['a', 'b', 'c'];
		const softmaxRows = [
			[0.7, 0.2, 0.1],
			[0.1, 0.8, 0.1],
			[0.2, 0.2, 0.6]
		];
		const output = (rows: number[][]) => ({
			classes: labels,
			predictions: ['a', 'b', 'c'],
			probabilities: rows
		});
		test('a softmax-row output with swapped columns fails', () => {
			const swapped = softmaxRows.map(([x, y, z]) => [y!, x!, z!]);
			const result = compareClassifier(
				{ ...output(swapped), predictions: ['a', 'b', 'c'] },
				output(softmaxRows),
				labels,
				3,
				1e-5
			);
			expect(result.probabilities?.passed).toBe(false);
		});
		test('unnormalised one-vs-rest rows fail against softmax reference rows', () => {
			const raw = softmaxRows.map((row) => row.map((value) => value * 1.4));
			const result = compareClassifier(output(raw), output(softmaxRows), labels, 3, 1e-5);
			expect(result.probabilities?.passed).toBe(false);
		});

		const reference = {
			classes: labels,
			coefficients: [
				[1.2, 0.3],
				[0.2, 0.9],
				[0.4, -0.6]
			],
			intercepts: [0.5, 0.2, -0.1]
		};
		const centredColumns = (rows: number[][]) =>
			rows.map((row, k) =>
				row.map(
					(_, j) => rows[k]![j]! - rows.reduce((sum, r) => sum + r[j]!, 0) / rows.length
				)
			);
		const centredIntercepts = (values: number[]) =>
			values.map((value) => value - values.reduce((sum, v) => sum + v, 0) / values.length);

		test('parameter rows in another class order pass after reordering', () => {
			const centred = {
				coefficients: centredColumns(reference.coefficients),
				intercepts: centredIntercepts(reference.intercepts)
			};
			const order = [2, 0, 1];
			const result = compareClassifierParameters(
				{
					classes: order.map((index) => labels[index]!),
					coefficients: order.map((index) => centred.coefficients[index]!),
					intercepts: order.map((index) => centred.intercepts[index]!)
				},
				reference,
				{ tolerance: 1e-9, centreCoefficients: true }
			);
			expect(result.passed).toBe(true);
		});
		test('an uncentred reference passes only when centreCoefficients is true', () => {
			const worker = {
				classes: labels,
				coefficients: reference.coefficients,
				intercepts: centredIntercepts(reference.intercepts)
			};
			expect(
				compareClassifierParameters(worker, reference, {
					tolerance: 1e-9,
					centreCoefficients: false
				}).passed
			).toBe(true);
			expect(
				compareClassifierParameters(worker, reference, {
					tolerance: 1e-9,
					centreCoefficients: true
				}).passed
			).toBe(false);
		});
		test('a zero-pattern mismatch above the threshold fails', () => {
			const sparse = {
				...reference,
				coefficients: [
					[1, 0],
					[0, 0.9],
					[0, 0]
				]
			};
			const matching = compareClassifierParameters(
				{
					...sparse,
					intercepts: centredIntercepts(sparse.intercepts ?? reference.intercepts)
				},
				sparse,
				{ tolerance: 1e-3, centreCoefficients: false, zeroPatternThreshold: 1e-3 }
			);
			expect(matching.zeroPattern).toEqual({ passed: true, mismatches: [] });
			const zeroed = compareClassifierParameters(
				{
					classes: labels,
					coefficients: [
						[0, 0],
						[0, 0.9],
						[0, 0]
					],
					intercepts: centredIntercepts(reference.intercepts)
				},
				{
					...sparse,
					coefficients: [
						[0.05, 0],
						[0, 0.9],
						[0, 0]
					]
				},
				{ tolerance: 0.1, centreCoefficients: false, zeroPatternThreshold: 1e-3 }
			);
			expect(zeroed.zeroPattern?.passed).toBe(false);
			expect(zeroed.zeroPattern?.mismatches).toEqual([
				{ class: 'a', column: 0, actual: 0, reference: 0.05 }
			]);
			expect(zeroed.passed).toBe(false);
		});

		describe('degeneracy guards', () => {
			const healthy = {
				probabilities: [[0.7, 0.2, 0.1]],
				coefficients: [
					[0.9, 0],
					[0, 0.8],
					[0, 0]
				],
				intercepts: [0.1, 0, -0.1]
			};
			const parameters = {
				tolerance: 1e-3,
				centreCoefficients: false,
				zeroPatternThreshold: 1e-3
			};
			test('passes the planned two non-zero, four zero shape', () => {
				expect(() =>
					assertNonDegenerateMultinomialReference('case', healthy, parameters)
				).not.toThrow();
			});
			test('rejects an all-zero coefficient matrix', () => {
				expect(() =>
					assertNonDegenerateMultinomialReference(
						'case',
						{
							...healthy,
							coefficients: [
								[0, 0],
								[0, 0],
								[0, 0]
							]
						},
						{ tolerance: 1e-3, centreCoefficients: false }
					)
				).toThrow(
					'Multinomial differential case case is degenerate: no reference coefficient'
				);
			});
			test('rejects a zero-pattern reference without both zero and non-zero coefficients', () => {
				for (const coefficients of [
					[
						[0.9, 0.8],
						[0.7, 0.6],
						[0.5, 0.4]
					],
					[
						[0, 0],
						[0, 0],
						[0, 0]
					]
				])
					expect(() =>
						assertNonDegenerateMultinomialReference(
							'case',
							{ ...healthy, coefficients },
							{ ...parameters, tolerance: 1e-9 }
						)
					).toThrow('degenerate');
			});
			test('rejects a near-tied probability row', () => {
				expect(() =>
					assertNonDegenerateMultinomialReference(
						'case',
						{ ...healthy, probabilities: [[0.4003, 0.4, 0.1997]] },
						parameters
					)
				).toThrow('near-tied');
			});
		});
	});
});
