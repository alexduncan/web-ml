import { installTrainingBrowserHarness } from './training-harness';

const browserFetch = globalThis.fetch;
const fileAwareFetch = Object.assign(
	async (input: RequestInfo | URL, init?: RequestInit) => {
		const inputUrl =
			input instanceof URL
				? input.href
				: input instanceof Request
					? input.url
					: input.toString();
		let url: URL | undefined;
		try {
			url = new URL(inputUrl);
		} catch {
			url = undefined;
		}
		if (url?.protocol === 'file:') {
			return new Response(await Bun.file(url).arrayBuffer(), {
				status: 200,
				headers: { 'content-type': 'application/wasm' }
			});
		}
		return browserFetch(input, init);
	},
	{ preconnect: browserFetch.preconnect }
);
globalThis.fetch = fileAwareFetch;
Object.defineProperty(globalThis, 'crossOriginIsolated', {
	value: true,
	configurable: true,
	writable: true
});

await installTrainingBrowserHarness();

await import('../src/training/training-orchestrator');
