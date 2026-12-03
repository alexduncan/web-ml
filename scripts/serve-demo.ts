import { watch } from 'fs';
import { join } from 'path';
import { DEMO_DIR, isTrainingWorkerPath } from './demo-utils';

// Resolve paths relative to where this script lives (./scripts)
const configuredPort = Number(Bun.env.DEMO_PORT ?? 3000);
if (!Number.isInteger(configuredPort) || configuredPort < 0 || configuredPort > 65535) {
	throw new Error('DEMO_PORT must be a port number from 0 to 65535.');
}

// A small client-side script we will inject into the HTML
// to listen for reload events from the server.
const liveReloadScript = `
<script>
  (function() {
    const ws = new WebSocket(\`ws://\${location.host}/___livereload\`);
    ws.onmessage = (event) => {
      if (event.data === 'reload') {
        console.log("Reloading page...");
        location.reload();
      }
    };
    ws.onopen = () => console.log("[Live Reload] Connected");
  })();
</script>
`;

const server = Bun.serve({
	port: configuredPort,
	async fetch(req, server) {
		const url = new URL(req.url);
		if (url.pathname === '/___livereload') {
			const upgraded = server.upgrade(req);
			if (!upgraded) {
				return new Response('Upgrade failed', { status: 400 });
			}
			return undefined; // Let Bun handle the websocket connection
		}

		const response = await handleRequest(req, server);
		if (!response) return new Response('Not found', { status: 404 });

		// Apply security headers required for SharedArrayBuffer and WASM
		const headers = new Headers(response.headers);
		headers.set('Cross-Origin-Opener-Policy', 'same-origin');
		headers.set('Cross-Origin-Embedder-Policy', 'require-corp');

		// Note: 'unsafe-inline' is required for the live-reload script injected into index.html
		headers.set(
			'Content-Security-Policy',
			"script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; worker-src 'self' blob:;"
		);

		return new Response(response.body, {
			status: response.status,
			statusText: response.statusText,
			headers
		});
	},
	websocket: {
		open(ws) {
			ws.subscribe('livereload');
		},
		message() {}
	}
});

async function handleRequest(req: Request, server: any): Promise<Response | null> {
	const url = new URL(req.url);

	if (url.pathname === '/demo.js') {
		const build = await Bun.build({
			entrypoints: [join(DEMO_DIR, 'demo.ts')]
		});
		if (!build.success) {
			console.error(build.logs);
			return new Response('Build failed', { status: 500 });
		}
		return new Response(build.outputs[0], {
			headers: { 'Content-Type': 'application/javascript' }
		});
	}

	if (url.pathname === '/demo.css') {
		const build = await Bun.build({
			entrypoints: [join(DEMO_DIR, 'demo.css')]
		});
		if (!build.success) {
			console.error(build.logs);
			return new Response('Build failed', { status: 500 });
		}
		return new Response(build.outputs[0], {
			headers: { 'Content-Type': 'text/css; charset=utf-8' }
		});
	}

	if (isTrainingWorkerPath(url.pathname)) {
		const tsName = url.pathname.replace('.js', '.ts').replace(/^\//, '');
		const srcFile = join(import.meta.dir, '../src/training', tsName);
		const build = await Bun.build({
			entrypoints: [srcFile]
		});
		if (!build.success) {
			console.error(build.logs);
			return new Response('Build failed', { status: 500 });
		}
		return new Response(build.outputs[0], {
			headers: { 'Content-Type': 'application/javascript' }
		});
	}

	if (url.pathname.startsWith('/wasm/')) {
		const wasmName = url.pathname.replace(/^\/wasm\//, '');
		const file = Bun.file(join(import.meta.dir, '../dist/wasm', wasmName));
		if (await file.exists()) {
			return new Response(file);
		}
	}

	if (url.pathname === '/' || url.pathname === '/index.html') {
		const file = Bun.file(join(DEMO_DIR, 'index.html'));
		if (await file.exists()) {
			let html = await file.text();
			html = html.replace('</body>', `${liveReloadScript}\n</body>`);
			return new Response(html, {
				headers: { 'Content-Type': 'text/html' }
			});
		}
	}

	const filePath = join(DEMO_DIR, url.pathname);
	const file = Bun.file(filePath);
	if (await file.exists()) {
		return new Response(file);
	}

	return null;
}

// Watch the demo directory for changes
let debounceTimer: ReturnType<typeof setTimeout>;

watch(DEMO_DIR, { recursive: true }, (event, filename) => {
	// Debounce prevents multiple reloads firing rapidly when a file is saved
	clearTimeout(debounceTimer);
	debounceTimer = setTimeout(() => {
		console.log(`\n[Watch] Detected change in ${filename}. Sending reload signal...`);
		// Broadcast the reload message to all connected browser tabs
		server.publish('livereload', 'reload');
	}, 50);
});

console.log(`🚀 Demo server with live-reload running at http://localhost:${server.port}`);
