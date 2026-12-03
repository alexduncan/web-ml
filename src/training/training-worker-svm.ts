/// <reference lib="webworker" />

import { executeSVMWorkerTask } from '../models/support-vector-machines/worker-compute';
import { initializeSvmWasm } from '../models/support-vector-machines/libsvm-wasm';
import type { WorkerExecutionTask } from './worker-protocol';
import { COMPUTE_BACKEND_ABI_VERSION } from './backend-contract';
import type { SVMModelState } from '../models/support-vector-machines/types';
import { installTrainingWorker } from './training-worker-runtime';

installTrainingWorker({
	abiVersion: COMPUTE_BACKEND_ABI_VERSION,
	initialize: initializeSvmWasm,
	execute: (task: WorkerExecutionTask, isCancelled, report) => {
		if (task.kind !== 'svc-train' && task.kind !== 'svr-train')
			throw new Error(`SVM worker profile does not support task "${task.kind}".`);
		return executeSVMWorkerTask(task, isCancelled, report);
	},
	transferModel: svmModelTransferables
});

/**
 * Return the native model's typed buffers for zero-copy transfer to the orchestrator.
 *
 * @param model - Portable SVM model state returned by LIBSVM.
 * @returns Transferable buffers owned by the model state.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const buffers = svmModelTransferables(modelState);
 * ```
 */
function svmModelTransferables(model: object): Transferable[] {
	const state = model as SVMModelState;
	return [
		state.supportVectors.buffer,
		state.dualCoefficients.buffer,
		state.rho.buffer,
		state.modelLabels.buffer,
		state.nSupport.buffer,
		state.probabilityA.buffer,
		state.probabilityB.buffer
	].filter((buffer): buffer is ArrayBuffer => buffer instanceof ArrayBuffer);
}
