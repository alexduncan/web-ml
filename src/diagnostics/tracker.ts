import type { WebMLErrorContext } from './types';
import type {
	OrchestratorRequestMessage,
	OrchestratorResponseMessage
} from '../training/orchestrator-protocol';

export interface DiagnosticsOrchestratorEndpoint {
	postMessage(message: OrchestratorRequestMessage): void;
	addEventListener(
		type: 'message',
		listener: (event: MessageEvent<OrchestratorResponseMessage>) => void
	): void;
	addEventListener(type: 'messageerror', listener: () => void): void;
	removeEventListener(
		type: 'message',
		listener: (event: MessageEvent<OrchestratorResponseMessage>) => void
	): void;
	start?(): void;
}

class DiagnosticsTracker {
	private managedBytes = 0;
	private stateCacheItems = 0;
	private stateCacheBytes = 0;
	private stateCacheHits = 0;
	private stateCacheMisses = 0;
	private weightCacheItems = 0;
	private weightCacheBytes = 0;
	private weightCacheHits = 0;
	private weightCacheMisses = 0;
	private datasetCacheBytes = 0;

	private errorListeners = new Set<(context: WebMLErrorContext) => void>();
	private localEndpoint?: DiagnosticsOrchestratorEndpoint;
	private localEndpointIsShared = false;

	setLocalOrchestrator(endpoint: DiagnosticsOrchestratorEndpoint, isShared: boolean) {
		this.localEndpoint = endpoint;
		this.localEndpointIsShared = isShared;
	}

	getLocalOrchestrator() {
		return { endpoint: this.localEndpoint, isShared: this.localEndpointIsShared };
	}

	trackBufferAllocation(bytes: number) {
		this.managedBytes += bytes;
	}

	trackBufferDeallocation(bytes: number) {
		this.managedBytes -= bytes;
	}

	setStateCacheStats(items: number, bytes: number) {
		this.stateCacheItems = items;
		this.stateCacheBytes = bytes;
	}

	trackStateCacheHit(hit: boolean) {
		if (hit) this.stateCacheHits++;
		else this.stateCacheMisses++;
	}

	setWeightCacheStats(items: number, bytes: number) {
		this.weightCacheItems = items;
		this.weightCacheBytes = bytes;
	}

	trackWeightCacheHit(hit: boolean) {
		if (hit) this.weightCacheHits++;
		else this.weightCacheMisses++;
	}

	setDatasetCacheBytes(bytes: number) {
		this.datasetCacheBytes = bytes;
	}

	getManagedBytes() {
		return this.managedBytes;
	}

	getCacheStats() {
		return {
			trainingState: {
				items: this.stateCacheItems,
				estimatedBytes: this.stateCacheBytes,
				hits: this.stateCacheHits,
				misses: this.stateCacheMisses
			},
			weights: {
				items: this.weightCacheItems,
				estimatedBytes: this.weightCacheBytes,
				hits: this.weightCacheHits,
				misses: this.weightCacheMisses
			},
			datasets: { inMemoryBytes: this.datasetCacheBytes }
		};
	}

	dispatchError(context: WebMLErrorContext) {
		for (const listener of this.errorListeners) {
			try {
				listener(context);
			} catch {
				// Ignore errors in error listeners
			}
		}
	}

	onError(listener: (context: WebMLErrorContext) => void): () => void {
		this.errorListeners.add(listener);
		return () => {
			this.errorListeners.delete(listener);
		};
	}

	resetForTesting() {
		this.managedBytes = 0;
		this.stateCacheItems = 0;
		this.stateCacheBytes = 0;
		this.stateCacheHits = 0;
		this.stateCacheMisses = 0;
		this.weightCacheItems = 0;
		this.weightCacheBytes = 0;
		this.weightCacheHits = 0;
		this.weightCacheMisses = 0;
		this.datasetCacheBytes = 0;
		this.errorListeners.clear();
	}
}

export const diagnosticsTracker = new DiagnosticsTracker();
