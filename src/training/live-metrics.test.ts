import { describe, expect, test } from 'bun:test';
import { finiteNorm, finiteR2, sumFiniteVectors } from './live-metrics';
import { progress } from './training-engine';
import type { ProgressMetricsFor, TrainingEvent } from './types';

type Equal<A, B> =
	(<T>() => T extends A ? 1 : 2) extends <T>() => T extends B ? 1 : 2 ? true : false;
type Assert<T extends true> = T;
type _PcaHasNoMetrics = Assert<Equal<ProgressMetricsFor<'pca'>, never>>;
type _TuningHasNoMetrics = Assert<Equal<ProgressMetricsFor<'hyperparameter-tuning'>, never>>;
type _CalibrationFlag = Assert<
	Equal<import('./types').SVMProgressMetrics['calibrating'], 0 | 1 | undefined>
>;
type _Distributes = Assert<
	Equal<
		ProgressMetricsFor<'linear-regression' | 'k-means'>,
		ProgressMetricsFor<'linear-regression'> | ProgressMetricsFor<'k-means'>
	>
>;
type MetricMap = {
	'linear-regression': import('./types').LinearProgressMetrics;
	'polynomial-regression': import('./types').LinearProgressMetrics;
	'logistic-regression': import('./types').LogisticRegressionProgressMetrics;
	'mlp-classifier': import('./types').MLPClassifierProgressMetrics;
	'mlp-regressor': import('./types').MLPRegressorProgressMetrics;
	'k-means': import('./types').KMeansProgressMetrics;
	'decision-tree-classifier': import('./types').DecisionTreeProgressMetrics;
	'decision-tree-regressor': import('./types').DecisionTreeProgressMetrics;
	'k-neighbors-classifier': import('./types').KNeighborsProgressMetrics;
	'k-neighbors-regressor': import('./types').KNeighborsProgressMetrics;
	'gaussian-nb': import('./types').GaussianNBProgressMetrics;
	'bernoulli-nb': import('./types').BernoulliNBProgressMetrics;
	'multinomial-nb': import('./types').MultinomialNBProgressMetrics;
	'support-vector-classifier': import('./types').SVMProgressMetrics;
	'support-vector-regressor': import('./types').SVMProgressMetrics;
};
type _EveryAlgorithm = Assert<Equal<{ [A in keyof MetricMap]: ProgressMetricsFor<A> }, MetricMap>>;
type PipelineAlgorithms = import('./types').PCAPipelineEstimatorRequest['algorithm'];
type _PipelineMetrics = Assert<
	Equal<ProgressMetricsFor<'pca-pipeline'>, MetricMap[PipelineAlgorithms]>
>;
type _PipelineDistribution = Assert<
	Equal<
		ProgressMetricsFor<'pca-pipeline' | 'k-means'>,
		MetricMap[PipelineAlgorithms] | MetricMap['k-means']
	>
>;
const pipelineMetrics: ProgressMetricsFor<'pca-pipeline'>[] = [
	{ gradientNorm: 1 },
	{ parameterChange: 1 },
	{ trainingAccuracy: 1 },
	{ trainingR2: 1 },
	{ treeDepth: 1 },
	{ indexDepth: 1 },
	{ varianceChange: 1 },
	{ prequentialLogLikelihood: 1 },
	{ calibrating: 0 },
	{ calibrating: 1 }
];
const pipelineEvents: TrainingEvent<'pca-pipeline'>[] = pipelineMetrics.map((metrics) => ({
	type: 'progress',
	phase: 'training',
	fraction: 0.5,
	completed: 1,
	total: 2,
	metrics
}));
const existingEvents: TrainingEvent[] = [
	{ type: 'phase', phase: 'queued' },
	{ type: 'progress', phase: 'training', fraction: 0, completed: 0, total: 1 },
	{ type: 'tuning-progress', trialsCompleted: 0, totalTrials: 1, activeTrials: 1, rung: 0 },
	{ type: 'warning', code: 'worker-retried', message: 'retry' },
	{ type: 'completed' },
	{ type: 'cancelled' },
	{ type: 'failed', error: { code: 'invalid-request', message: 'invalid', retriable: false } }
];

describe('live metrics helpers', () => {
	test('keeps finite results and omits invalid reductions', () => {
		expect(finiteNorm(new Float64Array([3, 4]))).toBe(5);
		expect(finiteNorm(new Float64Array([Infinity]))).toBeUndefined();
		expect(sumFiniteVectors([new Float64Array([1]), new Float64Array([2])])).toEqual(
			new Float64Array([3])
		);
		expect(sumFiniteVectors([new Float64Array([NaN])])).toBeUndefined();
		expect(() => sumFiniteVectors([new Float64Array(1), new Float64Array(2)])).toThrow();
		expect(finiteR2(new Float64Array([0, 1]), new Float64Array([0, 0]))).toBe(0.5);
		expect(finiteR2(new Float64Array([Infinity]), new Float64Array([1]))).toBeUndefined();
		expect(existingEvents).toHaveLength(7);
		expect(pipelineMetrics).toHaveLength(10);
		expect(pipelineEvents).toHaveLength(10);
	});
	test('does not calculate a throttled snapshot', () => {
		let calls = 0;
		const events: TrainingEvent[] = [];
		const run = {
			lastProgressAt: 0,
			stream: { push: (event: TrainingEvent) => events.push(event) }
		} as unknown as Parameters<typeof progress>[0];
		const factory = () => {
			calls++;
			return { loss: calls };
		};
		progress(run, 'training', 0, 0, 2, true, factory);
		progress(run, 'training', 0.5, 1, 2, false, factory);
		progress(run, 'training', 1, 2, 2, true, factory);
		expect(calls).toBe(2);
		expect(
			events.map((event) => (event.type === 'progress' ? event.metrics : undefined))
		).toEqual([{ loss: 1 }, { loss: 2 }]);
	});
	test('retains existing loss and inertia regardless of the request flag before coalescing', () => {
		for (const liveMetrics of [false, true]) {
			const events: TrainingEvent[] = [];
			const run = {
				request: { liveMetrics },
				lastProgressAt: 0,
				stream: { push: (event: TrainingEvent) => events.push(event) }
			} as unknown as Parameters<typeof progress>[0];
			progress(run, 'training', 0.5, 1, 2, true, { loss: 2 });
			progress(run, 'training', 1, 2, 2, true, { inertia: 3 });
			expect(
				events.map((event) => (event.type === 'progress' ? event.metrics : undefined))
			).toEqual([{ loss: 2 }, { inertia: 3 }]);
		}
	});
});
