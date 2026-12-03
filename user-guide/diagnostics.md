# Instrumentation and Diagnostics

`web-ml` exposes a global `diagnostics` module to help you monitor the health, memory usage, and performance of the library in your browser environment. This is especially useful for live dashboards or when routing errors to your observability stack in locked-down browser tabs.

## Getting Started

Import the module from the root:

```typescript
import { diagnostics } from 'web-ml';
```

## Global Error Handling

When running models in the background (especially with `SharedWorker`), errors might occur outside the context of a single active training job or after the job has already rejected. You can intercept all system errors (from the Orchestrator, Compute Workers, or Main Thread) to forward them to your manual error-tracking sink:

```typescript
const unsubscribe = diagnostics.onError((context) => {
	console.error(`[web-ml ${context.component}] Error:`, context.error.message);
	if (context.jobId) {
		console.error(`Associated with Job: ${context.jobId}`);
	}

	// Push to an export queue for later manual forwarding
	myOfflineQueue.push(context);
});
```

## Live System Status

### Investigating worker startup

A `worker-startup-failed` message can identify a compute script, for example:

> Compute worker training-worker-linear.js failed before it became ready. The browser provided no error details. Check the browser’s Network and Console panels for the worker script and its dependencies.

Search the browser's Network panel for that filename and inspect its request and
dependencies; check Console for initialization exceptions. A browser can send a
plain error event without a message, HTTP status or network reason, so the library
cannot include those details in an opaque failure. Preserve the packaged relative
worker and WASM asset layout described in [package distribution](../specification/public-api/package-distribution.md).

The same code can also arise from an orchestrator constructor or client preparation
failure. An asynchronous orchestrator connection failure may be `worker-crashed`;
unsupported environments and protocol errors use separate codes. The private
status request can time out (`worker-timeout`), but `diagnostics.getStatus()`
handles that timeout and returns default orchestrator counts. It is not an
evaluation error. Awaiting a fitted-model hook is outside both startup and status
timers; a later fit can still fail to start independently.

To power live resource usage widgets, use `subscribeToStatus`. It provides throttled, periodic updates (default 500ms) without overwhelming the worker IPC channel:

```typescript
const unsubscribeStatus = diagnostics.subscribeToStatus(
	(status) => {
		console.log(
			`Active workers: ${status.orchestrator.activeComputeWorkers} / ${status.hardwareConcurrency}`
		);
		console.log(`Queued jobs: ${status.orchestrator.queuedJobs}`);
		console.log(
			`Library memory allocated: ${Math.round(status.memory.managedBufferBytes / 1024 / 1024)} MB`
		);
	},
	{ throttleMs: 1000 }
);
```

### Understanding Memory Metrics

Since accurate browser memory measurements usually require restrictive `Cross-Origin-Opener-Policy` headers, `web-ml` provides two memory tracking techniques in `status.memory`:

1. **`managedBufferBytes`**: This counts the explicit `ArrayBuffer` allocations made by the library's caches and `DatasetProvider`s. Because tensor math uses typed arrays heavily, this number accurately tracks the library's primary payload footprint across all browsers, requiring no special headers.
2. **`jsHeapBytes`**: A heuristic estimate of the overall V8 Javascript VM heap size.
   - **Note for Safari / Firefox**: This uses the non-standard `performance.memory` API, which is only supported in Chromium browsers (Chrome, Edge, Brave). In Safari, Firefox, and other non-Chromium browsers, `jsHeapBytes` will be returned as `undefined`. You should fall back to `managedBufferBytes` for reliable cross-browser metrics.

### Orchestrator Modes

`web-ml` uses `SharedWorker` when available to share compute resources across tabs. The status object will tell you if this was successful:

- `status.orchestrator.isSharedWorker === true`: You are running in a shared cross-tab context.
- `status.orchestrator.isSharedWorker === false`: The library fell back to Dedicated Workers (e.g., in Safari or Android Chrome).
