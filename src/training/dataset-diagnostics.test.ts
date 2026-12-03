import 'fake-indexeddb/auto';
import { expect, test } from 'bun:test';
import { diagnoseDataset } from './dataset-diagnostics';
import { ArrayDatasetProvider, BatchDatasetProvider } from './DatasetProvider';
import { TrainingError } from './errors';
import { createTrainingClient } from './training-client';
import { getComputeWorkerCountForTests } from '../../test/training-harness';

test('diagnostics streams dense data and computes summaries without a model', async () => {
	const data = new ArrayDatasetProvider(4, 2, 0, new Float64Array([1, 2, 2, 4, 3, 6, 4, 8]));
	const out = await diagnoseDataset({ data });
	expect(out.columns[0]).toMatchObject({ kind: 'numeric', mean: 2.5, missingCount: 0 });
	expect(out.correlation!.matrix.data[1]).toBeCloseTo(1, 12);
	expect(out.varianceInflation!.values).toEqual(new Float64Array([Infinity, Infinity]));
});

test('worker diagnostics retain correlation and VIF for large-offset columns', async () => {
	const base = 1e16;
	const data = new ArrayDatasetProvider(
		3,
		2,
		0,
		new Float64Array([base, base, base + 2, base + 4, base + 4, base + 2])
	);
	const result = await diagnoseDataset({ data });
	const first = result.columns[0];
	if (first?.kind !== 'numeric') throw new Error('numeric summary expected');
	expect(first.mean).toBe(base + 2);
	expect(first.standardDeviation!).toBeCloseTo(Math.sqrt(8 / 3), 12);
	expect(result.correlation?.matrix.data[1]).toBeCloseTo(0.5, 12);
	expect(result.varianceInflation?.values[0]).toBeCloseTo(4 / 3, 12);
	expect(result.findings.some((finding) => finding.code === 'perfect-collinearity')).toBe(false);
});

test('worker diagnostics preserve subnormal quartiles', async () => {
	const tiny = Number.MIN_VALUE;
	const data = new ArrayDatasetProvider(2, 1, 0, new Float64Array([tiny, tiny]));
	const result = await diagnoseDataset({ data });
	const summary = result.columns[0];
	if (summary?.kind !== 'numeric') throw new Error('numeric summary expected');
	expect([summary.q1, summary.median, summary.q3]).toEqual([tiny, tiny, tiny]);
});

test('diagnostics rejects invalid metadata before loading and ignores unused targets', async () => {
	let reads = 0;
	const data = {
		sampleCount: 2,
		featureCount: 1,
		targetCount: 1,
		async load(features: Float64Array, targets?: Float64Array) {
			reads++;
			features.set([1, 2]);
			targets?.set([NaN, -4]);
		}
	};
	const invalid = await diagnoseDataset({ data, thresholds: { vif: 1 } }).then(
		() => undefined,
		(e: unknown) => e
	);
	expect(invalid).toBeInstanceOf(TrainingError);
	expect(reads).toBe(0);
	const out = await diagnoseDataset({ data, model: { algorithm: 'pca' } });
	expect(out.classBalance).toBeNull();
	expect(reads).toBe(1);
});

test('sparse class labels reject before loading while valid labels remain usable', async () => {
	let reads = 0;
	const data = {
		sampleCount: 2,
		featureCount: 1,
		targetCount: 1,
		async load(features: Float64Array, targets?: Float64Array) {
			reads++;
			features.set([1, 2]);
			targets!.set([0, 0]);
		}
	};
	const sparse = new Array<string>(1);
	const error = await diagnoseDataset({ data, classLabels: sparse }).then(
		() => undefined,
		(e: unknown) => e
	);
	expect(error).toMatchObject({ code: 'invalid-request' });
	expect(reads).toBe(0);
	const result = await diagnoseDataset({ data, classLabels: ['only'] });
	expect(result.classBalance?.labels).toEqual(['only']);
	expect(reads).toBe(1);
});

test('pre-aborted diagnostics rejects with AbortError', async () => {
	const controller = new AbortController();
	controller.abort();
	const data = new ArrayDatasetProvider(2, 1, 0, new Float64Array([1, 2]));
	const error = await diagnoseDataset({ data }, { signal: controller.signal }).then(
		() => undefined,
		(e: unknown) => e
	);
	expect((error as Error).name).toBe('AbortError');
});

test('diagnostics does not create a compute worker and releases the lock for training', async () => {
	const data = new ArrayDatasetProvider(
		4,
		1,
		1,
		new Float64Array([1, 2, 3, 4]),
		new Float64Array([0, 0, 1, 1])
	);
	const before = getComputeWorkerCountForTests();
	await diagnoseDataset({ data });
	expect(getComputeWorkerCountForTests()).toBe(before);
	const result = await createTrainingClient().train({
		algorithm: 'decision-tree-classifier',
		classLabels: ['a', 'b'],
		data
	}).result;
	expect(result.model).toBeDefined();
	// The engine retains the previous pool briefly. A different worker profile
	// guarantees at least one construction even if the tree pool was reused.
	await createTrainingClient().train({ algorithm: 'gaussian-nb', classLabels: ['a', 'b'], data })
		.result;
	expect(getComputeWorkerCountForTests()).toBeGreaterThan(before);
}, 30000);

test('dense missing values and unwritten cells follow the documented ingestion rules', async () => {
	const makeStream = () => ({
		sampleCount: 3,
		featureCount: 1,
		targetCount: 0,
		batches: (async function* () {
			yield { rowCount: 3, features: new Float64Array([1, NaN, 3]) };
		})()
	});
	for (const data of [
		new ArrayDatasetProvider(3, 1, 0, new Float64Array([1, NaN, 3])),
		new BatchDatasetProvider(makeStream()),
		makeStream()
	]) {
		const result = await diagnoseDataset({ data });
		expect(result.columns[0]).toMatchObject({ missingCount: 1 });
		expect(result.findings.some((f) => f.code === 'missing-without-imputation')).toBe(true);
	}
	for (const value of [Infinity, -Infinity]) {
		const error = await diagnoseDataset({
			data: new ArrayDatasetProvider(2, 1, 0, new Float64Array([0, value]))
		}).then(
			() => undefined,
			(e: unknown) => e
		);
		expect(error).toMatchObject({
			code: 'invalid-request',
			message: 'features contain an infinite value or a cell the provider never filled.'
		});
	}
	const unfinished = {
		sampleCount: 2,
		featureCount: 1,
		targetCount: 0,
		async load(features: Float64Array) {
			features[0] = 1;
		}
	};
	const error = await diagnoseDataset({ data: unfinished }).then(
		() => undefined,
		(e: unknown) => e
	);
	expect(error).toMatchObject({
		code: 'invalid-request',
		message: 'features contain an infinite value or a cell the provider never filled.'
	});
});

test('used classification targets are checked while model-specific fit restrictions are not applied', async () => {
	const make = (target: number) =>
		new ArrayDatasetProvider(2, 1, 1, new Float64Array([1, 2]), new Float64Array([0, target]));
	for (const [value, message] of [
		[NaN, 'targets must not contain NaN or infinity.'],
		[-1, 'Classification targets must be non-negative integers.'],
		[0.5, 'Classification targets must be non-negative integers.'],
		[2, 'Invalid classLabels or target indices.']
	] as const) {
		const error = await diagnoseDataset({
			data: make(value),
			model: { algorithm: 'decision-tree-classifier' },
			classLabels: ['a', 'b']
		}).then(
			() => undefined,
			(e: unknown) => e
		);
		expect(error).toMatchObject({ code: 'invalid-request', message });
	}
	for (const algorithm of ['support-vector-classifier', 'gaussian-nb'] as const) {
		const result = await diagnoseDataset({ data: make(0), model: { algorithm } });
		expect(result.findings.some((f) => f.code === 'single-observed-class')).toBe(true);
	}
	const result = await diagnoseDataset({
		data: make(-2),
		model: { algorithm: 'decision-tree-regressor', options: { criterion: 'poisson' } }
	});
	expect(result.classBalance).toBeNull();
});

test('diagnostics waits for an active training run and training emits its normal phases', async () => {
	let release!: () => void;
	let loaded!: () => void;
	const started = new Promise<void>((resolve) => {
		loaded = resolve;
	});
	const pending = new Promise<void>((resolve) => {
		release = resolve;
	});
	const source = {
		sampleCount: 4,
		featureCount: 1,
		targetCount: 1,
		async load(features: Float64Array, targets?: Float64Array) {
			loaded();
			await pending;
			features.set([1, 2, 3, 4]);
			targets!.set([0, 0, 1, 1]);
		}
	};
	const client = createTrainingClient();
	const run = client.train({
		algorithm: 'decision-tree-classifier',
		classLabels: ['a', 'b'],
		data: source
	});
	const events = (async () => {
		const items: string[] = [];
		for await (const event of run.events) if (event.type === 'phase') items.push(event.phase);
		return items;
	})();
	await started;
	let finished = false;
	const result = diagnoseDataset({
		data: new ArrayDatasetProvider(2, 1, 0, new Float64Array([1, 2]))
	}).then((value) => {
		finished = true;
		return value;
	});
	await new Promise<void>((resolve) => setTimeout(resolve, 25));
	expect(finished).toBe(false);
	release();
	await run.result;
	await result;
	expect(await events).toContain('queued');
	expect(await events).toContain('loading-data');
}, 30000);

test('cancellation during provider loading and after streaming releases the lock', async () => {
	for (const stage of ['load', 'stream'] as const) {
		const controller = new AbortController();
		const data =
			stage === 'load'
				? {
						sampleCount: 2,
						featureCount: 1,
						targetCount: 0,
						async load(features: Float64Array) {
							features.set([1, 2]);
							controller.abort();
						}
					}
				: {
						sampleCount: 2050,
						featureCount: 1,
						targetCount: 0,
						batches: (async function* () {
							yield {
								rowCount: 2050,
								features: Float64Array.from({ length: 2050 }, (_, i) => i)
							};
							controller.abort();
						})()
					};
		const error = await diagnoseDataset({ data }, { signal: controller.signal }).then(
			() => undefined,
			(e: unknown) => e
		);
		expect(error).toBeInstanceOf(DOMException);
		expect((error as DOMException).name).toBe('AbortError');
		const next = await diagnoseDataset({
			data: new ArrayDatasetProvider(2, 1, 0, new Float64Array([1, 2]))
		});
		expect(next.columns).toHaveLength(1);
	}
}, 30000);

test('diagnostic preprocessing width and mappings equal the fitted training result', async () => {
	const columns = [
		{ name: 'number', kind: 'numeric' },
		{ name: 'group', kind: 'categorical', categories: ['a', 'b', 'c'] },
		{ name: 'rank', kind: 'categorical', categories: ['low', 'high'] },
		{ name: 'date', kind: 'datetime' }
	] as const;
	const preprocessing = {
		columns,
		columnOptions: {
			number: { kind: 'numeric', missingIndicator: true, scaling: 'standard' },
			group: { kind: 'categorical', encoding: { kind: 'one-hot', minFrequency: 2 } },
			rank: { kind: 'categorical', encoding: { kind: 'ordinal', order: ['low', 'high'] } },
			date: { kind: 'datetime', features: ['year'], missingIndicator: true }
		}
	} as const;
	const features = new Float64Array([
		1,
		0,
		0,
		0,
		2,
		0,
		1,
		86400000,
		NaN,
		1,
		0,
		172800000,
		4,
		1,
		1,
		NaN,
		5,
		1,
		0,
		345600000,
		6,
		2,
		1,
		432000000,
		7,
		0,
		0,
		518400000,
		8,
		0,
		1,
		604800000
	]);
	const targets = new Float64Array([0, 0, 0, 0, 1, 1, 1, 1]);
	const data = new ArrayDatasetProvider(8, 4, 1, features, targets);
	const diagnostics = await diagnoseDataset({ data, preprocessing });
	const trained = await createTrainingClient().train({
		algorithm: 'logistic-regression',
		classLabels: ['a', 'b'],
		data,
		preprocessing,
		options: { solver: 'sgd', maxIter: 3 }
	}).result;
	expect(diagnostics.dimensionality.encodedColumnCount).toBe(trained.featureNamesOut!.length);
	expect(diagnostics.dimensionality.outputColumns).toEqual(trained.outputColumns);
	expect(diagnostics.columns[3]).toMatchObject({
		kind: 'datetime',
		encodedWidth: trained.outputColumns!.filter((x) => x.sourceIndex === 3).length
	});
	const dense = new ArrayDatasetProvider(
		4,
		2,
		1,
		new Float64Array([1, 2, 2, 3, 3, 4, 4, 5]),
		new Float64Array([0, 0, 1, 1])
	);
	const denseOut = await diagnoseDataset({ data: dense });
	const denseFit = await createTrainingClient().train({
		algorithm: 'logistic-regression',
		classLabels: ['a', 'b'],
		data: dense,
		options: { solver: 'sgd', maxIter: 3 }
	}).result;
	expect(denseOut.dimensionality.encodedColumnCount).toBe(denseFit.model.coef_!.shape.at(-1));
}, 30000);

test('cancelling diagnostics does not alter an existing cached training state', async () => {
	const key = 'dataset-diagnostics-cache-preservation';
	const data = new ArrayDatasetProvider(
		4,
		1,
		1,
		new Float64Array([1, 2, 3, 4]),
		new Float64Array([0, 0, 1, 1])
	);
	const client = createTrainingClient();
	await client.train(
		{ algorithm: 'decision-tree-classifier', classLabels: ['a', 'b'], data },
		{ cacheKey: key }
	).result;
	const before = await client.checkTrainingState(key);
	expect(before && before.status).toBe('completed');
	const controller = new AbortController();
	const aborting = {
		sampleCount: 2,
		featureCount: 1,
		targetCount: 0,
		async load(features: Float64Array) {
			features.set([1, 2]);
			controller.abort();
		}
	};
	const error = await diagnoseDataset({ data: aborting }, { signal: controller.signal }).then(
		() => undefined,
		(e: unknown) => e
	);
	expect((error as Error).name).toBe('AbortError');
	const after = await client.checkTrainingState(key);
	expect(after && after.status).toBe('completed');
	if (before && after && before.status === 'completed' && after.status === 'completed')
		expect(after.request).toEqual(before.request);
	if (after) await after.clear();
}, 30000);

test('training keeps its dense zero-fill baseline while diagnostics detects unwritten cells', async () => {
	const unfinished = {
		sampleCount: 3,
		featureCount: 1,
		targetCount: 0,
		async load(features: Float64Array) {
			features[0] = 1;
			features[1] = 2;
		}
	};
	const client = createTrainingClient();
	const trained = await client.train({
		algorithm: 'k-means',
		options: { nClusters: 1 },
		data: unfinished
	}).result;
	expect(trained.model).toBeDefined();
	const error = await diagnoseDataset({ data: unfinished }).then(
		() => undefined,
		(e: unknown) => e
	);
	expect(error).toMatchObject({
		code: 'invalid-request',
		message: 'features contain an infinite value or a cell the provider never filled.'
	});
	const nanTraining = new ArrayDatasetProvider(3, 1, 0, new Float64Array([1, NaN, 3]));
	const trainingError = await client
		.train({ algorithm: 'k-means', options: { nClusters: 1 }, data: nanTraining })
		.result.then(
			() => undefined,
			(e: unknown) => e
		);
	expect(trainingError).toMatchObject({ code: 'invalid-request' });
}, 30000);

test('missing tabular fits and unknown codes fail as they do during training', async () => {
	const preprocessing = {
		columns: [{ name: 'group', kind: 'categorical', categories: ['a', 'b'] }]
	} as const;
	const targets = new Float64Array([0, 1]);
	for (const values of [new Float64Array([NaN, NaN]), new Float64Array([0, -1])]) {
		const data = new ArrayDatasetProvider(2, 1, 1, values, targets);
		const diagnosticError = await diagnoseDataset({ data, preprocessing }).then(
			() => undefined,
			(e: unknown) => e
		);
		const trainingError = await createTrainingClient()
			.train({
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b'],
				data,
				preprocessing
			})
			.result.then(
				() => undefined,
				(e: unknown) => e
			);
		expect(diagnosticError).toBeInstanceOf(TrainingError);
		expect(diagnosticError).toMatchObject({
			code: (trainingError as TrainingError).code,
			message: (trainingError as Error).message
		});
	}
}, 30000);

test('diagnostic success, failure and cancellation do not emit unhandled rejections', async () => {
	const unhandled: unknown[] = [];
	const listener = (reason: unknown) => {
		unhandled.push(reason);
	};
	process.on('unhandledRejection', listener);
	try {
		await diagnoseDataset({
			data: new ArrayDatasetProvider(2, 1, 0, new Float64Array([1, 2]))
		});
		await diagnoseDataset({
			data: new ArrayDatasetProvider(2, 1, 0, new Float64Array([1, Infinity]))
		}).catch(() => undefined);
		const abort = new AbortController();
		abort.abort();
		await diagnoseDataset(
			{ data: new ArrayDatasetProvider(2, 1, 0, new Float64Array([1, 2])) },
			{ signal: abort.signal }
		).catch(() => undefined);
		await new Promise<void>((resolve) => setTimeout(resolve, 10));
		expect(unhandled).toEqual([]);
	} finally {
		process.off('unhandledRejection', listener);
	}
});

test('training ingestion preserves tree categorical validation order across direct and tuning fits', async () => {
	const data = new ArrayDatasetProvider(
		4,
		2,
		1,
		new Float64Array([1.5, NaN, 0, 2, 1, 3, 0, 4]),
		new Float64Array([0, 0, 1, 1])
	);
	const client = createTrainingClient();
	for (const algorithm of ['decision-tree-classifier', 'decision-tree-regressor'] as const) {
		const classification = algorithm === 'decision-tree-classifier';
		const direct = client.train({
			algorithm,
			data,
			...(classification ? { classLabels: ['a', 'b'] } : {}),
			options: { categoricalFeatures: [0] }
		} as never);
		const error = await direct.result.then(
			() => undefined,
			(e: unknown) => e
		);
		expect(error).toMatchObject({
			code: 'invalid-request',
			message: 'Invalid categorical code in input column 0.'
		});
		const tuning = client.train({
			algorithm: 'hyperparameter-tuning',
			targetAlgorithm: algorithm,
			data,
			trainingSampleCount: 3,
			validationSampleCount: 1,
			...(classification ? { classLabels: ['a', 'b'] } : {}),
			baseOptions: { categoricalFeatures: [0] },
			searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
			scoring: classification ? 'accuracy' : 'r2',
			strategy: { kind: 'random-search', nTrials: 1 }
		} as never);
		const tuneError = await tuning.result.then(
			() => undefined,
			(e: unknown) => e
		);
		expect(tuneError).toMatchObject({
			code: 'invalid-request',
			message: 'Invalid categorical code in input column 0.'
		});
	}
	const diagnostic = await diagnoseDataset({
		data: new ArrayDatasetProvider(3, 1, 0, new Float64Array([0.5, NaN, 1.5])),
		model: { algorithm: 'decision-tree-regressor' }
	});
	expect(diagnostic.columns[0]).toMatchObject({ kind: 'numeric', missingCount: 1 });
}, 30000);

test('request metadata validation happens before load, including unsupported partitions and labels', async () => {
	let reads = 0;
	const data = {
		sampleCount: 2,
		featureCount: 1,
		targetCount: 1,
		async load(features: Float64Array, targets?: Float64Array) {
			reads++;
			features.set([1, 2]);
			targets?.set([NaN, -1]);
		}
	};
	for (const settings of [
		{ thresholds: { vif: 1 } },
		{ limits: { maxCorrelationColumns: 1 } },
		{ partition: { kind: 'holdout', testRatio: 0.25 } },
		{
			model: { algorithm: 'decision-tree-classifier' },
			partition: { kind: ['k-fold'], folds: 2 }
		},
		{ model: { algorithm: 'pca-pipeline', estimator: { algorithm: 'multinomial-nb' } } },
		{ model: { algorithm: 'decision-tree-regressor' }, classLabels: ['a', 'b'] },
		{ classLabels: ['a', 'a'] }
	]) {
		const error = await diagnoseDataset({ data, ...settings } as never).then(
			() => undefined,
			(e: unknown) => e
		);
		expect(error).toMatchObject({ code: 'invalid-request' });
	}
	expect(reads).toBe(0);
	for (const model of [
		{ algorithm: 'k-means', options: { nClusters: 2 } },
		{ algorithm: 'pca' },
		{ algorithm: 'decision-tree-regressor' }
	] as const) {
		const result = await diagnoseDataset({ data, model });
		expect(result.classBalance).toBeNull();
	}
	expect(reads).toBe(3);
	const training = await createTrainingClient()
		.train({ algorithm: 'k-means', options: { nClusters: 2 }, data })
		.result.then(
			() => undefined,
			(e: unknown) => e
		);
	expect(training).toMatchObject({
		code: 'invalid-request',
		message: 'k-means requires targetCount to be zero.'
	});
	const noTargets = new ArrayDatasetProvider(2, 1, 0, new Float64Array([1, 2]));
	for (const options of [
		{ model: { algorithm: 'decision-tree-classifier' } },
		{ classLabels: ['a', 'b'] }
	]) {
		const error = await diagnoseDataset({ data: noTargets, ...options } as never).then(
			() => undefined,
			(e: unknown) => e
		);
		expect(error).toMatchObject({ code: 'invalid-request' });
	}
	expect(
		(
			await diagnoseDataset({
				data: noTargets,
				model: { algorithm: 'decision-tree-regressor' }
			})
		).classBalance
	).toBeNull();
});

test('cross-origin isolation is required before a diagnostics source is read', async () => {
	const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'crossOriginIsolated');
	let reads = 0;
	const data = {
		sampleCount: 1,
		featureCount: 1,
		targetCount: 0,
		async load(features: Float64Array) {
			reads++;
			features[0] = 1;
		}
	};
	Object.defineProperty(globalThis, 'crossOriginIsolated', { value: false, configurable: true });
	try {
		const error = await diagnoseDataset({ data }).then(
			() => undefined,
			(e: unknown) => e
		);
		expect(error).toMatchObject({ code: 'environment-not-supported' });
		expect(reads).toBe(0);
	} finally {
		if (descriptor) Object.defineProperty(globalThis, 'crossOriginIsolated', descriptor);
		else delete (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated;
	}
});

test('tree categorical source names reject before loading without preprocessing', async () => {
	let reads = 0;
	const data = {
		sampleCount: 4,
		featureCount: 1,
		targetCount: 1,
		async load(features: Float64Array, targets?: Float64Array) {
			reads++;
			features.set([0, 1, 0, 1]);
			targets?.set([0, 0, 1, 1]);
		}
	};
	const client = createTrainingClient();
	for (const algorithm of ['decision-tree-classifier', 'decision-tree-regressor'] as const) {
		const classification = algorithm === 'decision-tree-classifier';
		const options = { categoricalFeatures: { sourceColumns: ['category'] } };
		const direct = await client
			.train({
				algorithm,
				data,
				options,
				...(classification ? { classLabels: ['a', 'b'] } : {})
			} as never)
			.result.then(
				() => undefined,
				(e: unknown) => e
			);
		expect(direct).toMatchObject({
			code: 'invalid-request',
			message:
				'categoricalFeatures sourceColumns require unique source names and preprocessing.'
		});
		const tuning = await client
			.train({
				algorithm: 'hyperparameter-tuning',
				targetAlgorithm: algorithm,
				data,
				trainingSampleCount: 3,
				validationSampleCount: 1,
				baseOptions: options,
				searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
				scoring: classification ? 'accuracy' : 'r2',
				strategy: { kind: 'random-search', nTrials: 1 },
				...(classification ? { classLabels: ['a', 'b'] } : {})
			} as never)
			.result.then(
				() => undefined,
				(e: unknown) => e
			);
		expect(tuning).toMatchObject({
			code: 'invalid-request',
			message:
				'categoricalFeatures sourceColumns require unique source names and preprocessing.'
		});
	}
	expect(reads).toBe(0);
	const dense = await client.train({
		algorithm: 'decision-tree-classifier',
		data,
		classLabels: ['a', 'b'],
		options: { categoricalFeatures: [0] }
	}).result;
	expect(dense.model).toBeDefined();
	const preprocessing = {
		columns: [{ name: 'category', kind: 'categorical', categories: ['a', 'b'] }],
		columnOptions: {
			category: { kind: 'categorical', encoding: { kind: 'ordinal', order: ['a', 'b'] } }
		}
	} as const;
	const raw = await client.train({
		algorithm: 'decision-tree-classifier',
		data,
		classLabels: ['a', 'b'],
		preprocessing,
		options: { categoricalFeatures: { sourceColumns: ['category'] } }
	}).result;
	expect(raw.model).toBeDefined();
}, 30000);
