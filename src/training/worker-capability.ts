/** Worker constructor surface used by the SharedWorker nested-worker probe. */
export interface ProbeWorkerConstructor {
	new (scriptURL: URL, options: { readonly type: 'module'; readonly name: string }): ProbeWorker;
}

/** Worker instance surface needed to complete a nested-worker capability probe. */
export interface ProbeWorker {
	addEventListener(
		type: 'message',
		listener: (event: MessageEvent<{ readonly type?: string }>) => void
	): void;
	addEventListener(type: 'error', listener: () => void): void;
	terminate(): void;
}

/**
 * Determine whether the current worker context can start a module worker.
 *
 * @param WorkerApi - Worker constructor available in the current worker context.
 * @param scriptURL - URL of the lightweight probe worker entrypoint.
 * @param timeoutMs - Maximum time to wait for the probe's ready message.
 * @returns True only when the probe worker reports ready before the timeout.
 * @throws Worker construction, load, and runtime errors resolve to false for fallback selection.
 * @example
 * ```ts
 * const supported = await probeNestedWorker(Worker, new URL('./worker-probe.js', import.meta.url));
 * ```
 */
export function probeNestedWorker(
	WorkerApi: ProbeWorkerConstructor | undefined,
	scriptURL: URL,
	timeoutMs = 5000
): Promise<boolean> {
	if (typeof WorkerApi !== 'function') return Promise.resolve(false);
	let worker: ProbeWorker;
	try {
		worker = new WorkerApi(scriptURL, {
			type: 'module',
			name: 'web-ml-worker-capability-probe'
		});
	} catch {
		return Promise.resolve(false);
	}
	return new Promise<boolean>((resolve) => {
		let finished = false;
		let timer: ReturnType<typeof setTimeout>;
		const finish = (supported: boolean) => {
			if (finished) return;
			finished = true;
			clearTimeout(timer);
			worker.terminate();
			resolve(supported);
		};
		timer = setTimeout(() => finish(false), timeoutMs);
		worker.addEventListener('message', (event) => {
			if (event.data?.type === 'ready') finish(true);
		});
		worker.addEventListener('error', () => finish(false));
	});
}
