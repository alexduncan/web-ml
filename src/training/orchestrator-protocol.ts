import type {
	TrainingBatch,
	TrainingData,
	TrainingErrorCode,
	TrainingEvent,
	TrainingMetrics,
	TrainingRequest,
	TrainingResult
} from './types';
import type { DatasetDiagnostics, DatasetDiagnosticsRequest } from './dataset-diagnostics-types';

type WithoutData<T> = T extends TrainingRequest ? Omit<T, 'data' | 'validation'> : never;
export type InputPartition = 'training' | 'validation';
export interface PartitionMetadata {
	readonly kind: 'batches' | 'provider';
	readonly sampleCount: number;
	readonly featureCount: number;
	readonly targetCount: number;
}

/**
 * Page-to-orchestrator protocol version carried by every message.
 *
 * Version 2 moved run timing out of the per-algorithm result payloads into the `result`
 * message's `trainingMetrics` envelope. Version 3 adds persistent training-state requests and
 * cached-result hydration metadata. Both sides ignore run messages with another version, and
 * the page client rejects a `ready` handshake from a mismatched orchestrator with a
 * `worker-protocol-error` instead of silently waiting for messages it cannot read. Version 5 adds
 * the outer `preprocessing` request field. Version 6 adds `liveMetrics`; version 7 adds
 * dataset-diagnostics runs and their result message. Version 8 adds queue events and
 * client liveness metadata.
 */
export const ORCHESTRATOR_PROTOCOL_VERSION = 8;

/** Literal type of {@link ORCHESTRATOR_PROTOCOL_VERSION}. */
export type OrchestratorProtocolVersion = typeof ORCHESTRATOR_PROTOCOL_VERSION;

export type TrainingRequestMetadata = WithoutData<TrainingRequest> & {
	readonly data: Omit<TrainingData, 'batches'> & { readonly kind?: 'batches' | 'provider' };
	readonly validation?: PartitionMetadata & {
		readonly completeMetrics?: boolean;
		readonly positiveLabel?: import('../types').ClassificationLabel;
	};
};

/** Metadata needed to validate and stream a dataset-diagnostics request. @internal */
export type DatasetDiagnosticsRunMetadata = Omit<DatasetDiagnosticsRequest, 'data'> & {
	readonly data: Omit<TrainingData, 'batches'>;
};

export type OrchestratorWorkerMode = 'shared' | 'dedicated' | 'fallback-required';

export type OrchestratorRequestMessage =
	| {
			readonly type: 'run-start';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			readonly clientLock: string;
			readonly mode?: 'train';
			readonly request: TrainingRequestMetadata;
			readonly cacheKey?: string;
	  }
	| {
			readonly type: 'run-start';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			readonly clientLock: string;
			readonly mode: 'dataset-diagnostics';
			readonly request: DatasetDiagnosticsRunMetadata;
	  }
	| {
			readonly type: 'run-batch';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			readonly sequence: number;
			readonly partition?: InputPartition;
			readonly batch: TrainingBatch;
	  }
	| {
			readonly type: 'run-partition-end';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			readonly partition: InputPartition;
	  }
	| {
			readonly type: 'run-provider-filled';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			readonly partition: InputPartition;
			readonly features: Float64Array;
			readonly targets?: Float64Array;
	  }
	| {
			readonly type: 'cache-check';
			readonly version: OrchestratorProtocolVersion;
			readonly requestId: number;
			readonly cacheKey: string;
	  }
	| {
			readonly type: 'cache-clear';
			readonly version: OrchestratorProtocolVersion;
			readonly requestId: number;
			readonly cacheKey: string;
	  }
	| {
			readonly type: 'run-input-complete';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
	  }
	| {
			readonly type: 'run-input-error';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			readonly message: string;
	  }
	| {
			readonly type: 'cancel';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
	  }
	| {
			readonly type: 'status-request';
			readonly version: OrchestratorProtocolVersion;
			readonly requestId: number;
	  }
	| { readonly type: 'disconnect'; readonly version: OrchestratorProtocolVersion };

export type OrchestratorResponseMessage =
	| {
			readonly type: 'ready';
			readonly version: OrchestratorProtocolVersion;
			readonly workerMode?: OrchestratorWorkerMode;
			readonly error?: { readonly code: TrainingErrorCode; readonly message: string };
	  }
	| {
			readonly type: 'run-input-ready';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
	  }
	| {
			readonly type: 'batch-ack';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			readonly sequence: number;
			readonly partition?: InputPartition;
	  }
	| {
			readonly type: 'provider-destination';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			readonly partition: InputPartition;
			readonly features: Float64Array;
			readonly targets?: Float64Array;
	  }
	| {
			readonly type: 'provider-ack';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			readonly partition: InputPartition;
	  }
	| {
			readonly type: 'event';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			readonly event: TrainingEvent;
	  }
	| {
			readonly type: 'result';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			/** Portable model state; never contains wall-clock timing. */
			readonly result: TrainingResult;
			/** Orchestrator-side run measurements, resolved by the page as `run.trainingMetrics`. */
			readonly trainingMetrics: TrainingMetrics;
			readonly validationMetrics?:
				| import('../metrics/types').ClassificationMetrics
				| import('../metrics/types').RegressionMetrics;
	  }
	| {
			readonly type: 'diagnostics-result';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			readonly result: DatasetDiagnostics;
	  }
	| {
			readonly type: 'failure';
			readonly version: OrchestratorProtocolVersion;
			readonly runId: number;
			readonly code: TrainingErrorCode;
			readonly message: string;
	  }
	| {
			readonly type: 'cache-state';
			readonly version: OrchestratorProtocolVersion;
			readonly requestId: number;
			readonly state:
				| false
				| { readonly status: 'incomplete' }
				| {
						readonly status: 'completed';
						readonly request: TrainingRequestMetadata;
						readonly result: TrainingResult;
						readonly validationMetrics?:
							| import('../metrics/types').ClassificationMetrics
							| import('../metrics/types').RegressionMetrics;
				  };
	  }
	| {
			readonly type: 'cache-cleared';
			readonly version: OrchestratorProtocolVersion;
			readonly requestId: number;
	  }
	| {
			readonly type: 'cache-error';
			readonly version: OrchestratorProtocolVersion;
			readonly requestId: number;
			readonly code: TrainingErrorCode;
			readonly message: string;
	  }
	| {
			readonly type: 'status-response';
			readonly version: OrchestratorProtocolVersion;
			readonly requestId: number;
			readonly status: {
				readonly activeComputeWorkers: number;
				readonly queuedJobs: number;
			};
	  };
