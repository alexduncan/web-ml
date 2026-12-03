/** Neighbor search backends. */
export type NeighborAlgorithm = 'brute' | 'kd_tree' | 'ball_tree';

/** Weight function used in prediction. */
export type NeighborWeights = 'uniform' | 'distance';

/** Distance metric for nearest neighbor queries. */
export type DistanceMetric = 'minkowski' | 'euclidean' | 'manhattan';

/** Common options for nearest neighbors estimators. */
export interface BaseNeighborsOptions {
	/** Number of neighbors to use by default for kneighbors queries. Default: `5`. */
	nNeighbors?: number;
	/** Weight function used in prediction. Default: `'uniform'`. */
	weights?: NeighborWeights;
	/** Exact search algorithm. Default: `'brute'`. */
	algorithm?: NeighborAlgorithm;
	/** Minimum tree leaf size. Default: `30`; validated but ignored for brute force. */
	leafSize?: number;
	/** Metric to use for distance computation. Default: `'minkowski'`. */
	metric?: DistanceMetric;
	/** Power parameter for the Minkowski metric. Default: `2` (equivalent to Euclidean distance). */
	p?: number;
}

/** Configuration options for KNeighborsClassifier. */
export interface KNeighborsClassifierOptions extends BaseNeighborsOptions {}

/** Configuration options for KNeighborsRegressor. */
export interface KNeighborsRegressorOptions extends BaseNeighborsOptions {}
