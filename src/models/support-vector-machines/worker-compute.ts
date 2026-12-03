import { fitSVMData, disposeSVM } from './adapter';
import type { SVMWorkerTask } from '../../training/worker-protocol';
import type { SVMModelState } from './types';

/**
 * Fit one SVM from the complete packed dataset and return realm-portable state.
 *
 * @param task - Full-data SVC or SVR worker task.
 * @param isCancelled - Cooperative cancellation callback polled in the solver.
 * @param report - Receives scalar snapshots from the native solver.
 * @returns Model state copied out of the worker's private WebAssembly memory.
 * @throws {Error} If input data is invalid or LIBSVM training fails.
 * @example
 * ```ts
 * const state = executeSVMWorkerTask(task);
 * ```
 */
export function executeSVMWorkerTask(
	task: SVMWorkerTask,
	isCancelled?: () => boolean,
	report?: (update: import('../../training/worker-protocol').WorkerProgressUpdate) => void
): SVMModelState {
	const fitted =
		task.kind === 'svc-train'
			? fitSVMData(
					'svc',
					{
						features: task.features,
						targets: task.targets,
						rows: task.rows,
						columns: task.columns
					},
					task.options,
					task.classLabels,
					{ isCancelled, report, liveMetrics: Boolean(task.liveMetrics) }
				)
			: fitSVMData(
					'svr',
					{
						features: task.features,
						targets: task.targets,
						rows: task.rows,
						columns: task.columns
					},
					task.options,
					undefined,
					{ isCancelled, report, liveMetrics: Boolean(task.liveMetrics) }
				);
	try {
		return fitted.state;
	} finally {
		disposeSVM(fitted.handle);
	}
}
