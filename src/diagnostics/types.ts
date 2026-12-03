export interface SystemStatus {
	orchestrator: {
		/** True if the library is using a SharedWorker, false if falling back to Dedicated Workers */
		isSharedWorker: boolean;
		/** Number of active compute workers processing tasks across all clients */
		activeComputeWorkers: number;
		/** Number of active orchestrators */
		activeOrchestrators: number;
		/** Number of training jobs waiting in the queue for a worker slot */
		queuedJobs: number;
	};
	memory: {
		/** Total memory explicitly allocated by web-ml for datasets and tensors (in bytes) */
		managedBufferBytes: number;
		/** Approximate JS heap size (if supported by the browser, e.g. Chrome) */
		jsHeapBytes?: number;
	};
	cache: {
		/** Number of items, estimated bytes, and hit rates in the TrainingStateCache */
		trainingState: { items: number; estimatedBytes: number; hits: number; misses: number };
		/** Number of items, estimated bytes, and hit rates in the WeightCache */
		weights: { items: number; estimatedBytes: number; hits: number; misses: number };
		/** Dataset Provider tracked memory footprint */
		datasets: { inMemoryBytes: number };
	};
	hardwareConcurrency: number;
}

export interface WebMLErrorContext {
	/** The original unhandled error object */
	error: Error;
	/** The system component where the error originated */
	component: 'orchestrator' | 'compute-worker' | 'main-thread' | 'dataset-provider';
	/** Optional identifier for the specific training/tuning job */
	jobId?: string;
	/** The underlying compute backend used when the error occurred */
	backend?: 'typescript' | 'wasm';
}

export type StatusSubscriptionOptions = {
	/** Minimum milliseconds between status updates (default 500) */
	throttleMs?: number;
};
