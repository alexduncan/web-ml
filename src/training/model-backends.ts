import type { TrainingAlgorithm } from './types';

/** @internal Model-specific WASM artifact and identity used by training workers. */
interface ModelWasmModule {
	readonly artifact: string;
	readonly identity: string;
}

/** @internal */
export const MODEL_WASM_MODULES: Partial<Record<TrainingAlgorithm, ModelWasmModule>> = {
	'linear-regression': {
		artifact: 'linear-regression.v2.wasm',
		identity: 'linear-regression-wasm@2'
	},
	'logistic-regression': {
		artifact: 'logistic-regression.v1.wasm',
		identity: 'logistic-regression-wasm@1'
	},
	'polynomial-regression': {
		artifact: 'linear-regression.v2.wasm',
		identity: 'linear-regression-wasm@2'
	}
};

/** @internal */
export const LINEAR_REGRESSION_WASM_ARTIFACT = MODEL_WASM_MODULES['linear-regression']!.artifact;

/**
 * Return the compute-backend identity used to retain or replace a worker pool.
 *
 * @param algorithm - Training algorithm discriminator.
 * @returns The model WASM identity, or the current TypeScript backend identity.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const identity = backendIdentityForAlgorithm('linear-regression');
 * ```
 * @internal
 */
export function backendIdentityForAlgorithm(algorithm: TrainingAlgorithm): string {
	return MODEL_WASM_MODULES[algorithm]?.identity ?? 'typescript@1';
}
