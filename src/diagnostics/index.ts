import { diagnosticsTracker } from './tracker';
import type { SystemStatus, WebMLErrorContext, StatusSubscriptionOptions } from './types';
import { ORCHESTRATOR_PROTOCOL_VERSION as PROTOCOL_VERSION } from '../training/orchestrator-protocol';
import type {
	OrchestratorRequestMessage,
	OrchestratorResponseMessage
} from '../training/orchestrator-protocol';
import { TrainingError } from '../training/errors';

export type { SystemStatus, WebMLErrorContext, StatusSubscriptionOptions };

/**
 * Ephemeral client to query the orchestrator without initiating a full TrainingClient session.
 */
async function queryOrchestratorStats(): Promise<{
	activeComputeWorkers: number;
	queuedJobs: number;
	isSharedWorker: boolean;
}> {
	let endpoint: MessagePort | Worker;
	let isSharedWorker = false;
	const SharedWorkerApi = (globalThis as unknown as { readonly SharedWorker?: any }).SharedWorker;

	const { endpoint: localEndpoint, isShared: localIsShared } =
		diagnosticsTracker.getLocalOrchestrator();

	if (localEndpoint) {
		return new Promise((resolve, reject) => {
			const timer = setTimeout(() => {
				reject(
					new TrainingError('worker-timeout', 'Timeout waiting for orchestrator status')
				);
			}, 2000);

			const listener = (e: Event) => {
				const event = e as MessageEvent<OrchestratorResponseMessage>;
				if (event.data.type === 'status-response') {
					clearTimeout(timer);
					localEndpoint.removeEventListener('message', listener);
					resolve({
						activeComputeWorkers: event.data.status.activeComputeWorkers,
						queuedJobs: event.data.status.queuedJobs,
						isSharedWorker: localIsShared
					});
				}
			};

			localEndpoint.addEventListener('message', listener);
			localEndpoint.postMessage({
				type: 'status-request',
				version: PROTOCOL_VERSION,
				requestId: Date.now()
			} as OrchestratorRequestMessage);
		});
	}

	const isTs = import.meta.url.endsWith('.ts');
	const sharedFile = isTs ? '../training/training-orchestrator.ts' : './training-orchestrator.js';
	const dedicatedFile = isTs
		? '../training/training-orchestrator-dedicated.ts'
		: './training-orchestrator-dedicated.js';

	if (typeof SharedWorkerApi === 'function') {
		try {
			const worker = new SharedWorkerApi(new URL(sharedFile, import.meta.url), {
				type: 'module',
				name: 'web-ml-training-orchestrator'
			});
			endpoint = worker.port;
			isSharedWorker = true;
		} catch {
			// Cannot query dedicated workers across contexts easily
			return { activeComputeWorkers: 0, queuedJobs: 0, isSharedWorker: false };
		}
	} else {
		return { activeComputeWorkers: 0, queuedJobs: 0, isSharedWorker: false };
	}

	return new Promise((resolve, reject) => {
		const timer = setTimeout(() => {
			reject(new TrainingError('worker-timeout', 'Timeout waiting for orchestrator status'));
			if ('terminate' in endpoint) (endpoint as Worker).terminate();
		}, 5000);

		endpoint.addEventListener('message', (e: Event) => {
			const event = e as MessageEvent<OrchestratorResponseMessage>;
			if (event.data.type === 'ready') {
				// Connected. Ask for status.
				const msg: OrchestratorRequestMessage = {
					type: 'status-request',
					version: PROTOCOL_VERSION,
					requestId: 1
				};
				endpoint.postMessage(msg);
			} else if (event.data.type === 'status-response') {
				clearTimeout(timer);
				resolve({
					activeComputeWorkers: event.data.status.activeComputeWorkers,
					queuedJobs: event.data.status.queuedJobs,
					isSharedWorker
				});
				const msg: OrchestratorRequestMessage = {
					type: 'disconnect',
					version: PROTOCOL_VERSION
				};
				endpoint.postMessage(msg);
				if ('terminate' in endpoint) (endpoint as Worker).terminate();
				else if ('close' in endpoint) (endpoint as MessagePort).close();
			}
		});

		endpoint.addEventListener('error', (e: Event) => {
			clearTimeout(timer);
			reject(e);
		});

		if ('start' in endpoint && typeof endpoint.start === 'function') endpoint.start();
	});
}

class DiagnosticsAPI {
	/**
	 * Retrieves the current status of the library, querying the worker pool and caches.
	 */
	async getStatus(): Promise<SystemStatus> {
		const cacheStats = diagnosticsTracker.getCacheStats();
		let orchestratorStats = { activeComputeWorkers: 0, queuedJobs: 0, isSharedWorker: false };
		try {
			orchestratorStats = await queryOrchestratorStats();
		} catch (e) {
			// Ignore. Orchestrator might not be available or timed out.
		}

		let jsHeapBytes: number | undefined;
		if (typeof (performance as any).memory !== 'undefined') {
			jsHeapBytes = (performance as any).memory.usedJSHeapSize;
		}

		return {
			orchestrator: {
				isSharedWorker: orchestratorStats.isSharedWorker,
				activeComputeWorkers: orchestratorStats.activeComputeWorkers,
				activeOrchestrators: 1, // Assumed 1 for this origin, unless dedicated in many tabs
				queuedJobs: orchestratorStats.queuedJobs
			},
			memory: {
				managedBufferBytes: diagnosticsTracker.getManagedBytes(),
				jsHeapBytes
			},
			cache: cacheStats,
			hardwareConcurrency: navigator.hardwareConcurrency || 1
		};
	}

	/**
	 * Subscribes to global error events emitted by the orchestrator, compute workers, or datasets.
	 */
	onError(listener: (context: WebMLErrorContext) => void): () => void {
		return diagnosticsTracker.onError(listener);
	}

	/**
	 * Subscribes to periodic updates of the SystemStatus.
	 * The updates are throttled according to `options.throttleMs` (default 500ms).
	 */
	subscribeToStatus(
		listener: (status: SystemStatus) => void,
		options: StatusSubscriptionOptions = {}
	): () => void {
		const throttleMs = options.throttleMs ?? 500;
		let timeout: ReturnType<typeof setTimeout> | undefined;
		let active = true;

		const poll = async () => {
			if (!active) return;
			try {
				const status = await this.getStatus();
				if (!active) return;
				listener(status);
			} catch (e) {
				// Ignore polling errors
			}
			timeout = setTimeout(poll, throttleMs);
		};

		timeout = setTimeout(poll, 0);

		return () => {
			active = false;
			if (timeout) clearTimeout(timeout);
		};
	}
}

export const diagnostics = new DiagnosticsAPI();
