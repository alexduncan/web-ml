import type { BaseTrainingAlgorithm } from './types';

/** How a model's fit responds to changes in the scale of its input columns. */
export type InputScaleSensitivity = 'sensitive' | 'invariant' | 'not-applicable';

type ScaleRule = {
	readonly default: InputScaleSensitivity;
	readonly when?: readonly {
		readonly when: Readonly<Record<string, string | boolean>>;
		readonly value: InputScaleSensitivity;
	}[];
};

/** @internal */
export const INPUT_SCALE_SENSITIVITY = {
	'linear-regression': {
		default: 'sensitive',
		when: [{ when: { solver: 'ols', penalty: 'none' }, value: 'invariant' }]
	},
	'polynomial-regression': {
		default: 'sensitive',
		when: [{ when: { solver: 'ols', penalty: 'none' }, value: 'invariant' }]
	},
	'logistic-regression': { default: 'sensitive' },
	'k-neighbors-classifier': { default: 'sensitive' },
	'k-neighbors-regressor': { default: 'sensitive' },
	'support-vector-classifier': { default: 'sensitive' },
	'support-vector-regressor': { default: 'sensitive' },
	'mlp-classifier': { default: 'sensitive' },
	'mlp-regressor': { default: 'sensitive' },
	'k-means': { default: 'sensitive' },
	pca: { default: 'sensitive', when: [{ when: { scale: true }, value: 'invariant' }] },
	'pca-pipeline': { default: 'sensitive', when: [{ when: { scale: true }, value: 'invariant' }] },
	'decision-tree-classifier': { default: 'invariant' },
	'decision-tree-regressor': { default: 'invariant' },
	'gaussian-nb': { default: 'invariant' },
	'multinomial-nb': { default: 'not-applicable' },
	'bernoulli-nb': { default: 'not-applicable' }
} as const satisfies Record<BaseTrainingAlgorithm, ScaleRule>;

/** @internal */
export function resolveInputScaleSensitivity(model: {
	readonly algorithm: BaseTrainingAlgorithm;
	readonly options?: object;
	readonly pcaOptions?: object;
	readonly estimator?: { readonly algorithm: string };
}): InputScaleSensitivity {
	const rule: ScaleRule = INPUT_SCALE_SENSITIVITY[model.algorithm];
	const options = model.algorithm === 'pca-pipeline' ? model.pcaOptions : model.options;
	const effective: Record<string, unknown> = {
		...(model.algorithm === 'linear-regression' || model.algorithm === 'polynomial-regression'
			? { solver: 'ols', penalty: 'none' }
			: model.algorithm === 'pca' || model.algorithm === 'pca-pipeline'
				? { scale: false }
				: {}),
		...options
	};
	return (
		rule.when?.find(({ when }) =>
			Object.entries(when).every(([key, value]) => effective[key] === value)
		)?.value ?? rule.default
	);
}
