import type { ClassificationLabel, ClassWeight } from '../../types';

/** Supported LIBSVM kernel functions. */
export type SVMKernel = 'rbf' | 'linear' | 'poly' | 'sigmoid';

/** Kernel gamma parameter strategy or explicit numeric coefficient. */
export type KernelGamma = 'scale' | 'auto' | number;

/** Common configuration options supported by LIBSVM C-SVC and epsilon-SVR. */
export interface BaseSVMOptions {
	/** Regularization parameter C. Must be strictly positive. Default: `1.0`. */
	C?: number;
	/** Kernel type to be used in the algorithm. Default: `'rbf'`. */
	kernel?: SVMKernel;
	/** Degree of the polynomial kernel function (`'poly'`). Default: `3`. */
	degree?: number;
	/** Kernel coefficient. `'scale'` and `'auto'` are resolved before entering LIBSVM. */
	gamma?: KernelGamma;
	/** Independent term in the polynomial and sigmoid kernels. Default: `0.0`. */
	coef0?: number;
	/** LIBSVM stopping tolerance. Default: `1e-3`. */
	tol?: number;
}

/** Configuration options for the Support Vector Classifier (`SVC`). */
export interface SVCOptions extends BaseSVMOptions {
	/** Class balancing weights. Default: `null`. */
	classWeight?: ClassWeight;
	/** Whether to train probability calibration models. Default: `false`. */
	probability?: boolean;
}

/** Configuration options for the Support Vector Regressor (`SVR`). */
export interface SVROptions extends BaseSVMOptions {
	/** Epsilon-tube width for epsilon-SVR. Default: `0.1`. */
	epsilon?: number;
}

/** Portable LIBSVM state that can cross worker and realm boundaries. */
export interface SVMModelState {
	readonly version: 1;
	readonly kind: 'svc' | 'svr';
	readonly featureCount: number;
	readonly options: SVCOptions | SVROptions;
	readonly resolvedGamma: number;
	/** Dense row-major support vectors with shape `[supportCount, featureCount]`. */
	readonly supportVectors: Float64Array;
	/** LIBSVM coefficients with shape `coefficientShape`. */
	readonly dualCoefficients: Float64Array;
	readonly coefficientShape: readonly [number, number];
	/** LIBSVM rho values (the public intercepts are their negation). */
	readonly rho: Float64Array;
	/** Encoded labels in LIBSVM's model order; empty for regression. */
	readonly modelLabels: Float64Array;
	/** Support-vector counts in LIBSVM model-label order; empty for regression. */
	readonly nSupport: Uint32Array;
	/** Platt calibration values; empty unless probability was enabled. */
	readonly probabilityA: Float64Array;
	readonly probabilityB: Float64Array;
	/** Original classification labels in their encoded order; absent for regression. */
	readonly classLabels?: readonly ClassificationLabel[];
}
