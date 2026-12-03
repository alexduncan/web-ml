/// <reference lib="webworker" />

import { executeLinearWorkerTask } from './worker-compute';
import { initializeLinearRegressionWasm } from '../models/linear/linear-regression-wasm';
import { COMPUTE_BACKEND_ABI_VERSION } from './backend-contract';
import { initializeNumericWorker, installTrainingWorker } from './training-worker-runtime';

installTrainingWorker({
	abiVersion: COMPUTE_BACKEND_ABI_VERSION,
	initialize: async () => {
		initializeNumericWorker(executeLinearWorkerTask);
		await initializeLinearRegressionWasm();
	},
	execute: executeLinearWorkerTask
});
