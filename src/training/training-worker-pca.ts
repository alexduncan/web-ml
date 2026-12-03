/// <reference lib="webworker" />

import { executePcaWorkerTask } from './worker-compute';
import { COMPUTE_BACKEND_ABI_VERSION } from './backend-contract';
import { initializeNumericWorker, installTrainingWorker } from './training-worker-runtime';

installTrainingWorker({
	abiVersion: COMPUTE_BACKEND_ABI_VERSION,
	initialize: () => initializeNumericWorker(executePcaWorkerTask),
	execute: executePcaWorkerTask
});
