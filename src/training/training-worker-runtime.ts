/// <reference lib="webworker" />

import type {
	WorkerExecutionTask,
	WorkerRequestMessage,
	WorkerResponseMessage
} from './worker-protocol';
import { COMPUTE_BACKEND_ABI_VERSION, type ComputeBackend } from './backend-contract';
import { configureWasm } from 'numpy-ts/core';

/** @internal The task execution and runtime initialization hooks for one worker bundle. */
export interface TrainingWorkerRuntime extends ComputeBackend<
	WorkerExecutionTask,
	Float64Array | object
> {
	readonly transferModel?: (model: object) => Transferable[];
}

/**
 * Configure the numeric WASM runtime and run one tiny kernel before accepting work.
 *
 * @param execute - Profile-specific task executor.
 * @returns Nothing; initializes WASM memory for the current worker realm.
 * @throws {Error} If the profile cannot execute its required warmup task.
 * @example
 * ```ts
 * initializeNumericWorker(executeLinearWorkerTask);
 * ```
 * @internal
 */
export function initializeNumericWorker(execute: TrainingWorkerRuntime['execute']): void {
	configureWasm({
		maxMemory: 256 * 1024 * 1024,
		scratchSize: 8 * 1024 * 1024
	});
	const result = execute({ kind: 'warmup' }, () => false);
	if (!(result instanceof Float64Array))
		throw new Error('Numeric worker warmup did not return a Float64Array.');
}

/**
 * Install the shared protocol shell around one tree-shaken compute-worker profile.
 *
 * @param runtime - The initializer and task executor for the worker entrypoint.
 * @returns Nothing; installs message handling on the current worker scope.
 * @throws {Error} If a task returns a payload that does not match its declared result kind.
 * @example
 * ```ts
 * installTrainingWorker({ initialize, execute });
 * ```
 * @internal
 */
export function installTrainingWorker(runtime: TrainingWorkerRuntime): void {
	if (runtime.abiVersion !== COMPUTE_BACKEND_ABI_VERSION)
		throw new Error(
			`Compute backend ABI ${runtime.abiVersion} is incompatible with worker ABI ${COMPUTE_BACKEND_ABI_VERSION}.`
		);
	const scope = self as unknown as DedicatedWorkerGlobalScope;
	const cancelledRuns = new Set<number>();
	const reply = (message: WorkerResponseMessage, transfer: Transferable[] = []): void => {
		scope.postMessage(message, transfer);
	};

	const handleMessage = async (message: WorkerRequestMessage): Promise<void> => {
		if (message.version !== 2) return;
		if (message.type === 'initialize') {
			await runtime.initialize();
			reply({ type: 'ready', version: 2 });
			return;
		}
		if (message.type === 'cancel') {
			cancelledRuns.add(message.runId);
			return;
		}
		const identity = {
			version: 2 as const,
			runId: message.runId,
			taskId: message.taskId,
			iteration: message.iteration,
			attempt: message.attempt
		};
		let terminal = false;
		const cancel = () => {
			if (!terminal) {
				terminal = true;
				reply({ type: 'cancelled', ...identity });
			}
		};
		const isCancelled = () =>
			cancelledRuns.has(message.runId) ||
			(message.cancelFlag !== undefined && Atomics.load(message.cancelFlag, 0) !== 0);
		if (isCancelled()) {
			cancel();
			return;
		}
		let lastReport = -Infinity;
		const report = (update: import('./worker-protocol').WorkerProgressUpdate) => {
			if (terminal || isCancelled()) return;
			const now = performance.now();
			if (!update.force && now - lastReport < 50) return;
			lastReport = now;
			reply({ ...update, ...identity, type: 'progress' });
		};

		try {
			const output = runtime.execute(message.task, isCancelled, report);
			if (isCancelled()) {
				cancel();
				return;
			}
			if (!(output instanceof Float64Array)) {
				if (!message.modelResult || !runtime.transferModel)
					throw new Error('Worker expected numeric output for this task.');
				const transfer = runtime.transferModel(output);
				terminal = true;
				reply(
					{
						type: 'result',
						version: 2,
						runId: message.runId,
						taskId: message.taskId,
						iteration: message.iteration,
						attempt: message.attempt,
						model: output as import('../models/support-vector-machines/types').SVMModelState
					},
					transfer
				);
				return;
			}
			if (message.modelResult)
				throw new Error('Worker expected SVM model state for this task.');
			if (message.output) {
				if (
					message.output.runId !== message.runId ||
					message.output.taskId !== message.taskId ||
					message.output.iteration !== message.iteration ||
					message.output.attempt !== message.attempt
				)
					throw new Error('Shared output slot has invalid ownership identifiers.');
				if (message.output.values.length !== output.length)
					throw new Error('Shared output slot has an invalid length.');
				message.output.values.set(output);
				terminal = true;
				reply({
					type: 'result',
					version: 2,
					runId: message.runId,
					taskId: message.taskId,
					iteration: message.iteration,
					attempt: message.attempt
				});
			} else {
				terminal = true;
				reply(
					{
						type: 'result',
						version: 2,
						runId: message.runId,
						taskId: message.taskId,
						iteration: message.iteration,
						attempt: message.attempt,
						values: output
					},
					[output.buffer]
				);
			}
		} catch (error) {
			if (error instanceof Error && error.message === '__WEB_ML_CANCELLED__') {
				cancel();
				return;
			}
			if (terminal) return;
			terminal = true;
			reply({
				type: 'error',
				version: 2,
				runId: message.runId,
				taskId: message.taskId,
				iteration: message.iteration,
				attempt: message.attempt,
				message: error instanceof Error ? error.message : String(error)
			});
		}
	};

	scope.addEventListener('message', (event: MessageEvent<WorkerRequestMessage>) => {
		void handleMessage(event.data);
	});
}
