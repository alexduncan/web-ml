import { describe, expect, test } from 'bun:test';
import { COMPUTE_BACKEND_ABI_VERSION } from './backend-contract';
import { installTrainingWorker, type TrainingWorkerRuntime } from './training-worker-runtime';
import type { WorkerRequestMessage, WorkerResponseMessage } from './worker-protocol';

function harness(execute: TrainingWorkerRuntime['execute']) {
	const replies: WorkerResponseMessage[] = [];
	let listener: ((event: MessageEvent<WorkerRequestMessage>) => void) | undefined;
	const original = Object.getOwnPropertyDescriptor(globalThis, 'self');
	Object.defineProperty(globalThis, 'self', {
		configurable: true,
		value: {
			postMessage: (message: WorkerResponseMessage) => replies.push(message),
			addEventListener: (_type: string, callback: typeof listener) => {
				listener = callback;
			}
		}
	});
	installTrainingWorker({ abiVersion: COMPUTE_BACKEND_ABI_VERSION, initialize() {}, execute });
	return {
		replies,
		send: (data: WorkerRequestMessage) =>
			listener?.({ data } as MessageEvent<WorkerRequestMessage>),
		restore: () =>
			original
				? Object.defineProperty(globalThis, 'self', original)
				: Reflect.deleteProperty(globalThis, 'self')
	};
}

const command = {
	type: 'execute',
	version: 2,
	runId: 1,
	taskId: 2,
	iteration: 3,
	attempt: 4,
	task: { kind: 'warmup' }
} as const;

describe('compute worker runtime', () => {
	test('acknowledges cancellation before dispatch, after output, and on sentinel', () => {
		for (const mode of ['before', 'after', 'sentinel'] as const) {
			const flag = new Int32Array(new SharedArrayBuffer(4));
			let calls = 0;
			const worker = harness(() => {
				calls++;
				if (mode === 'after') Atomics.store(flag, 0, 1);
				if (mode === 'sentinel') throw new Error('__WEB_ML_CANCELLED__');
				return new Float64Array([1]);
			});
			try {
				if (mode === 'before') Atomics.store(flag, 0, 1);
				worker.send({ ...command, cancelFlag: flag });
				expect(calls).toBe(mode === 'before' ? 0 : 1);
				expect(worker.replies).toEqual([
					{ type: 'cancelled', version: 2, runId: 1, taskId: 2, iteration: 3, attempt: 4 }
				]);
			} finally {
				worker.restore();
			}
		}
	});
	test('throttles snapshots, carries identity and force, and suppresses late reports', () => {
		let late: Parameters<TrainingWorkerRuntime['execute']>[2];
		const worker = harness((_task, _cancelled, report) => {
			late = report;
			report?.({ completed: 1, total: 3 });
			report?.({ completed: 2, total: 3 });
			report?.({ completed: 3, total: 3, force: true, metrics: { count: 3 } });
			return new Float64Array([1]);
		});
		try {
			worker.send(command);
			late?.({ completed: 4, total: 4, force: true });
			expect(worker.replies.map((reply) => reply.type)).toEqual([
				'progress',
				'progress',
				'result'
			]);
			expect(worker.replies[1]).toMatchObject({
				type: 'progress',
				version: 2,
				runId: 1,
				taskId: 2,
				iteration: 3,
				attempt: 4,
				completed: 3,
				total: 3,
				force: true,
				metrics: { count: 3 }
			});
		} finally {
			worker.restore();
		}
	});
});
