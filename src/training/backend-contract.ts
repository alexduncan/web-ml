/** @internal
 * Version of the internal numeric compute-backend contract.
 * It is independent from the public training-message protocol version.
 */
export const COMPUTE_BACKEND_ABI_VERSION = 2 as const;

/** @internal
 * Execution boundary implemented by a compute backend in one worker realm.
 * Tasks contain typed numeric buffers with explicit dimensions; object results must be portable
 * model state and must not contain backend-owned pointers or memory views.
 */
export interface ComputeBackend<Task, Result> {
	/** ABI version implemented by this backend. */
	readonly abiVersion: typeof COMPUTE_BACKEND_ABI_VERSION;

	/** Initialize this backend in the current worker realm. */
	initialize(): void | Promise<void>;

	/** Execute one typed task, checking the cancellation callback between cooperative chunks. */
	execute(
		task: Task,
		isCancelled: () => boolean,
		report?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
	): Result;
}
