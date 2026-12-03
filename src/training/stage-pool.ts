import type { WorkerProfile } from './worker-protocol';

/** @internal Identity of a tuning stage pool. Pool size is deliberately not part of it. */
export interface StagePoolKey {
	readonly resource: number | undefined;
	readonly profile: WorkerProfile;
	readonly backendIdentity: string;
	readonly shared: boolean;
}

/** @internal The part of a worker pool that the holder drives. */
export interface StagePoolLifecycle {
	initialize(): Promise<void>;
	terminate(): void;
}

/** @internal Serialised owner of at most one tuning stage pool. */
export interface StagePoolHolder<P extends StagePoolLifecycle> {
	acquire(key: StagePoolKey, size: number): Promise<P>;
	release(resource?: number): Promise<void>;
}

function equal(a: StagePoolKey, b: StagePoolKey): boolean {
	return (
		a.resource === b.resource &&
		a.profile === b.profile &&
		a.backendIdentity === b.backendIdentity &&
		a.shared === b.shared
	);
}

/**
 * Serialises pool acquisition and release through startup. Callers must finish
 * using a pool before requesting a replacement or release. Waiting acquisitions
 * with the same key receive the original startup failure; later calls may retry.
 *
 * @internal
 * @param create - Constructs a pool for a key and size.
 * @param afterTerminate - Called after each holder-issued termination.
 * @returns A holder that owns at most one pool.
 * @throws The factory or startup failure from an acquisition.
 */
export function createStagePoolHolder<P extends StagePoolLifecycle>(
	create: (key: StagePoolKey, size: number) => P,
	afterTerminate?: (pool: P) => void
): StagePoolHolder<P> {
	let held: { key: StagePoolKey; pool: P } | undefined;
	let tail: Promise<void> = Promise.resolve();
	const pending = new Set<{ key: StagePoolKey; failure?: { value: unknown } }>();
	function enqueue<T>(operation: () => Promise<T>): Promise<T> {
		const result = tail.then(operation);
		tail = result.then(
			() => undefined,
			() => undefined
		);
		return result;
	}
	function clear(): void {
		const previous = held;
		held = undefined;
		if (previous) {
			previous.pool.terminate();
			afterTerminate?.(previous.pool);
		}
	}
	return {
		acquire(key, size) {
			const request: { key: StagePoolKey; failure?: { value: unknown } } = { key };
			pending.add(request);
			return enqueue(async () => {
				pending.delete(request);
				if (request.failure) throw request.failure.value;
				if (held && equal(held.key, key)) return held.pool;
				clear();
				try {
					const pool = create(key, size);
					held = { key, pool };
					await pool.initialize();
					return pool;
				} catch (error) {
					for (const waiter of pending) {
						if (equal(waiter.key, key)) waiter.failure = { value: error };
					}
					clear();
					throw error;
				}
			});
		},
		release(resource) {
			return enqueue(async () => {
				if (held && (resource === undefined || held.key.resource === resource)) clear();
			});
		}
	};
}
