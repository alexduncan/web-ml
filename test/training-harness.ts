import type { LockManagerLike } from './training-harness-types';
import type { TrainingOrchestratorEndpoint } from '../src/training/training-orchestrator-runtime';
import { ORCHESTRATOR_PROTOCOL_VERSION } from '../src/training/orchestrator-protocol';

interface QueuedLockRequest<T> {
	readonly callback: () => Promise<T>;
	readonly resolve: (value: T) => void;
	readonly reject: (error: unknown) => void;
	readonly signal: AbortSignal;
	readonly clientId: string;
	abortHandler?: () => void;
	callbackStarted?: boolean;
}

/** A small exclusive-lock implementation for exercising the real orchestrator in Bun. */
class TestLockManager implements LockManagerLike {
	private readonly queues = new Map<string, QueuedLockRequest<unknown>[]>();
	private readonly held = new Map<string, QueuedLockRequest<unknown>>();
	private readonly grantGates = new Set<string>();
	private readonly callbackGates = new Set<string>();

	request<T>(
		name: string,
		options: { readonly mode: 'exclusive'; readonly signal: AbortSignal },
		callback: () => Promise<T>
	): Promise<T> {
		return this.requestFor('default', name, options, callback);
	}

	view(clientId: string): LockManagerLike {
		return {
			request: (name, options, callback) =>
				this.requestFor(clientId, name, options, callback),
			query: () => this.query()
		};
	}

	async query(): Promise<{
		held: { name: string; mode: 'exclusive'; clientId: string }[];
		pending: { name: string; mode: 'exclusive'; clientId: string }[];
	}> {
		const entry = (name: string, request: QueuedLockRequest<unknown>) => ({
			name,
			mode: 'exclusive' as const,
			clientId: request.clientId
		});
		return {
			held: Array.from(this.held, ([name, request]) => entry(name, request)),
			pending: Array.from(this.queues, ([name, requests]) =>
				requests.map((request) => entry(name, request))
			).flat()
		};
	}

	releaseClient(clientId: string): void {
		const affected = new Set<string>();
		for (const [name, queue] of this.queues) {
			for (let i = queue.length - 1; i >= 0; i--) {
				const request = queue[i]!;
				if (request.clientId !== clientId) continue;
				request.abortHandler &&
					request.signal.removeEventListener('abort', request.abortHandler);
				queue.splice(i, 1);
				affected.add(name);
			}
		}
		for (const [name, request] of this.held) {
			if (request.clientId !== clientId) continue;
			this.held.delete(name);
			affected.add(name);
		}
		for (const name of affected) this.drain(name);
	}

	holdGrants(namePrefix: string): { release(): void } {
		return this.hold(this.grantGates, namePrefix, () => {
			for (const name of this.queues.keys()) this.drain(name);
		});
	}

	holdCallbacks(namePrefix: string): { release(): void } {
		return this.hold(this.callbackGates, namePrefix, () => {
			for (const [name, request] of this.held) this.invoke(name, request);
		});
	}

	private hold(gates: Set<string>, prefix: string, onRelease: () => void): { release(): void } {
		gates.add(prefix);
		return {
			release: () => {
				if (gates.delete(prefix)) onRelease();
			}
		};
	}

	private requestFor<T>(
		clientId: string,
		name: string,
		options: { readonly mode: 'exclusive'; readonly signal: AbortSignal },
		callback: () => Promise<T>
	): Promise<T> {
		return new Promise<T>((resolve, reject) => {
			const request: QueuedLockRequest<T> = {
				callback,
				resolve,
				reject,
				signal: options.signal,
				clientId
			};
			if (request.signal.aborted) {
				reject(abortError());
				return;
			}
			const queue = this.queues.get(name) ?? [];
			queue.push(request as QueuedLockRequest<unknown>);
			this.queues.set(name, queue);
			request.abortHandler = () => {
				const currentQueue = this.queues.get(name);
				const index = currentQueue?.indexOf(request as QueuedLockRequest<unknown>) ?? -1;
				if (index >= 0) currentQueue?.splice(index, 1);
				reject(abortError());
				this.drain(name);
			};
			request.signal.addEventListener('abort', request.abortHandler, { once: true });
			this.drain(name);
		});
	}

	private drain(name: string): void {
		if (this.held.has(name)) return;
		if (Array.from(this.grantGates).some((prefix) => name.startsWith(prefix))) return;
		const queue = this.queues.get(name);
		const request = queue?.shift();
		if (!request) {
			this.queues.delete(name);
			return;
		}
		if (request.signal.aborted) {
			request.abortHandler &&
				request.signal.removeEventListener('abort', request.abortHandler);
			request.reject(abortError());
			this.drain(name);
			return;
		}
		this.held.set(name, request);
		request.abortHandler && request.signal.removeEventListener('abort', request.abortHandler);
		this.invoke(name, request);
	}

	private invoke(name: string, request: QueuedLockRequest<unknown>): void {
		if (
			request.callbackStarted ||
			this.held.get(name) !== request ||
			Array.from(this.callbackGates).some((prefix) => name.startsWith(prefix))
		)
			return;
		request.callbackStarted = true;
		void Promise.resolve()
			.then(() =>
				this.held.get(name) === request ? request.callback() : new Promise<never>(() => {})
			)
			.then(
				(value) => {
					if (this.held.get(name) === request) request.resolve(value);
				},
				(error: unknown) => {
					if (this.held.get(name) === request) request.reject(error);
				}
			)
			.finally(() => {
				if (this.held.get(name) === request) {
					this.held.delete(name);
					this.drain(name);
				}
			});
	}
}

class TestSharedWorker {
	readonly port: MessagePort;
	private readonly channel: MessageChannel;
	private readonly errorListeners = new Set<(event: { readonly message?: string }) => void>();

	constructor(_url: URL, _options: { readonly type: 'module'; readonly name: string }) {
		this.channel = new MessageChannel();
		this.port = this.channel.port1;
		sharedWorkerScope.dispatchEvent(
			new MessageEvent('connect', { ports: [this.channel.port2] })
		);
	}

	addEventListener(
		_type: 'error',
		listener: (event: { readonly message?: string }) => void
	): void {
		this.errorListeners.add(listener);
	}
}

class TestCapabilityWorker extends EventTarget {
	constructor(_url: URL, _options: { readonly type: 'module'; readonly name: string }) {
		super();
		queueMicrotask(() => {
			this.dispatchEvent(
				new MessageEvent('message', {
					data: { type: 'ready', version: ORCHESTRATOR_PROTOCOL_VERSION }
				})
			);
		});
	}

	terminate(): void {}
}

class TestDedicatedWorker extends EventTarget {
	private readonly channel = new MessageChannel();

	constructor() {
		super();
		this.channel.port1.addEventListener('message', (event) =>
			this.dispatchEvent(new MessageEvent('message', { data: event.data }))
		);
		this.channel.port1.addEventListener('messageerror', () =>
			this.dispatchEvent(new Event('messageerror'))
		);
		this.channel.port1.start();
	}

	postMessage(message: unknown, transfer: Transferable[] = []): void {
		this.channel.port1.postMessage(message, transfer);
	}

	start(): void {
		this.channel.port1.start();
	}

	terminate(): void {
		this.channel.port1.close();
		this.channel.port2.close();
	}

	get orchestratorEndpoint(): MessagePort {
		return this.channel.port2;
	}
}

export const fakeLockManager = new TestLockManager();
export function simulatePageLoss(clientId: string): void {
	fakeLockManager.releaseClient(clientId);
}
let dedicatedWorkerCount = 0;
let computeWorkerCount = 0;

const sharedWorkerScope = new EventTarget() as EventTarget & {
	navigator: { locks: TestLockManager; hardwareConcurrency: number };
};
const browserNavigator = { locks: fakeLockManager, hardwareConcurrency: 8 };
Object.defineProperty(sharedWorkerScope, 'navigator', {
	configurable: true,
	value: browserNavigator
});
Object.defineProperty(sharedWorkerScope, 'Worker', {
	configurable: true,
	value: TestCapabilityWorker
});

/** Install the SharedWorker, dedicated-worker, and Web Locks test bridges. */
export async function installTrainingBrowserHarness(): Promise<void> {
	computeWorkerCount = 0;
	Object.defineProperty(globalThis, 'self', { configurable: true, value: sharedWorkerScope });
	Object.defineProperty(globalThis, 'SharedWorker', {
		configurable: true,
		writable: true,
		value: TestSharedWorker
	});
	Object.defineProperty(globalThis, 'navigator', {
		configurable: true,
		value: browserNavigator
	});
	const { createTrainingOrchestratorRuntime } =
		await import('../src/training/training-orchestrator-runtime');
	const NativeWorker = globalThis.Worker;
	const WorkerBridge = function (
		this: unknown,
		url: string | URL,
		options?: WorkerOptions
	): Worker {
		if (String(url).includes('training-orchestrator-dedicated')) {
			dedicatedWorkerCount += 1;
			const worker = new TestDedicatedWorker();
			createTrainingOrchestratorRuntime({
				scope: {
					navigator: { locks: fakeLockManager.view(`dedicated-${dedicatedWorkerCount}`) }
				}
			}).attachTrainingClient(
				worker.orchestratorEndpoint as unknown as TrainingOrchestratorEndpoint,
				'dedicated'
			);
			return worker as unknown as Worker;
		}
		if (!NativeWorker)
			throw new Error('Native compute workers are unavailable in this test runtime.');
		computeWorkerCount += 1;
		return new NativeWorker(url, options);
	} as unknown as typeof Worker;
	Object.defineProperty(globalThis, 'Worker', {
		configurable: true,
		writable: true,
		value: WorkerBridge
	});
}

/**
 * Read how many dedicated orchestrator instances the harness has created.
 *
 * @returns The dedicated-worker instance count.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * expect(getDedicatedWorkerCountForTests()).toBe(1);
 * ```
 */
export function getDedicatedWorkerCountForTests(): number {
	return dedicatedWorkerCount;
}

/** Read the number of compute workers created since the harness was installed. @internal */
export function getComputeWorkerCountForTests(): number {
	return computeWorkerCount;
}

export function abortError(): DOMException {
	return new DOMException('The operation was aborted.', 'AbortError');
}
