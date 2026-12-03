/// <reference lib="webworker" />

import { executeLogisticWorkerTask } from './worker-compute';
import { COMPUTE_BACKEND_ABI_VERSION } from './backend-contract';
import { initializeLogisticRegressionWasm } from '../models/linear/logistic-regression-wasm';
import { initializeNumericWorker, installTrainingWorker } from './training-worker-runtime';

installTrainingWorker({
	abiVersion: COMPUTE_BACKEND_ABI_VERSION,
	initialize: async () => {
		initializeNumericWorker(executeLogisticWorkerTask);
		await initializeLogisticRegressionWasm();
	},
	execute: executeLogisticWorkerTask
});
