import { describe, expect, test } from 'bun:test';
import { ArrayDatasetProvider, createTrainingClient } from '../../training';
import { PCAPipeline } from './pca-pipeline';

interface NodeState {
	samples?: number;
	classCounts?: number[];
	impurity?: number;
	left?: NodeState;
	right?: NodeState;
}

function stripStatistics(node: NodeState): void {
	delete node.samples;
	delete node.classCounts;
	delete node.impurity;
	if (node.left) stripStatistics(node.left);
	if (node.right) stripStatistics(node.right);
}

describe('PCAPipeline with a decision tree estimator', () => {
	const features = [
		[-3, -2, 0],
		[-2, -2, 1],
		[-3, -1, 0],
		[-1, -2, 1],
		[2, 1, 0],
		[3, 2, 1],
		[2, 2, 0],
		[3, 1, 1]
	];
	const targets = [0, 0, 0, 0, 1, 1, 1, 1];

	async function fitPipeline(): Promise<PCAPipeline> {
		const result = await createTrainingClient().train({
			algorithm: 'pca-pipeline',
			pcaOptions: { nComponents: 2 },
			estimator: { algorithm: 'decision-tree-classifier', classLabels: [0, 1] },
			data: new ArrayDatasetProvider(
				8,
				3,
				1,
				Float64Array.from(features.flat()),
				Float64Array.from(targets)
			)
		}).result;
		return result.model as PCAPipeline;
	}

	test('hydrates with and without node statistics and predicts identically', async () => {
		const pipeline = await fitPipeline();
		const expected = pipeline.predict(features);
		const state = JSON.parse(JSON.stringify(pipeline.toJSON())) as {
			estimator: { root: NodeState };
		};
		expect(state.estimator.root.samples).toBe(8);

		const withStatistics = await PCAPipeline.fromJSON(JSON.parse(JSON.stringify(state)));
		expect(withStatistics.predict(features)).toEqual(expected);

		stripStatistics(state.estimator.root);
		expect(state.estimator.root.samples).toBeUndefined();
		const legacy = await PCAPipeline.fromJSON(state);
		expect(legacy.predict(features)).toEqual(expected);
	});
});
