/// <reference lib="webworker" />

import {
	attachTrainingClient,
	type TrainingOrchestratorEndpoint
} from './training-orchestrator-runtime';
import { probeNestedWorker } from './worker-capability';

const scope = self as unknown as SharedWorkerGlobalScope & {
	readonly Worker?: typeof Worker;
};
let nestedWorkerSupport: Promise<boolean> | undefined;

/**
 * Test whether this SharedWorker can load a module compute worker.
 *
 * @returns True when the probe worker reports ready before its timeout.
 * @throws Worker startup failures are converted to `false` so the caller can select the fallback.
 * @example
 * ```ts
 * const nestedWorkersAvailable = await canSpawnNestedWorker();
 * ```
 */
function canSpawnNestedWorker(): Promise<boolean> {
	if (nestedWorkerSupport) return nestedWorkerSupport;
	nestedWorkerSupport = probeNestedWorker(
		scope.Worker,
		new URL('./training-worker-probe.js', import.meta.url)
	);
	return nestedWorkerSupport;
}

const connectHandler: EventListener = (event) => {
	const port = (event as MessageEvent).ports[0] as MessagePort | undefined;
	if (!port) return;
	void canSpawnNestedWorker().then((supported) =>
		attachTrainingClient(
			port as unknown as TrainingOrchestratorEndpoint,
			supported ? 'shared' : 'fallback-required'
		)
	);
};

scope.addEventListener('connect', connectHandler);
