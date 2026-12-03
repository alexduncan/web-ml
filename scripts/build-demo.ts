import { join } from 'path';
import { readdir, rm, mkdir, copyFile, readFile, writeFile } from 'fs/promises';
import { $, build } from 'bun';
import { DEMO_DIR, DIST_DIR, isTrainingWorkerPath } from './demo-utils';

const ROOT_DIR = join(import.meta.dir, '..');

async function run() {
	await rm(DIST_DIR, { recursive: true, force: true });
	await mkdir(DIST_DIR, { recursive: true });

	// 1. Gather all entrypoints
	const trainingDir = join(ROOT_DIR, 'src/training');
	const trainingFiles = await readdir(trainingDir);

	const workerEntrypoints = trainingFiles
		.filter((f) => isTrainingWorkerPath('/' + f.replace('.ts', '.js')))
		.filter((f) => !f.endsWith('.test.ts') && !f.includes('runtime'))
		.map((f) => join(trainingDir, f));

	console.log('Building demo files...');
	const demoBuild = await build({
		entrypoints: [join(DEMO_DIR, 'demo.ts'), join(DEMO_DIR, 'demo.css')],
		outdir: DIST_DIR,
		target: 'browser',
		format: 'esm',
		naming: '[name]-[hash].[ext]',
		minify: true
	});

	if (!demoBuild.success) {
		console.error(demoBuild.logs);
		process.exit(1);
	}

	console.log('Building worker files...');
	const workerBuild = await build({
		entrypoints: workerEntrypoints,
		outdir: DIST_DIR,
		target: 'browser',
		format: 'esm',
		naming: '[name].[ext]',
		minify: true
	});

	if (!workerBuild.success) {
		console.error(workerBuild.logs);
		process.exit(1);
	}

	// 2. Map original filenames to hashed filenames
	const distFiles = await readdir(DIST_DIR);
	const nameMap: Record<string, string> = {};
	for (const output of demoBuild.outputs) {
		const filename = output.path.split('/').pop() || '';
		// Output is like demo-[hash].js
		// We know the entrypoints were demo.ts -> demo-[hash].js, demo.css -> demo-[hash].css
		const match = filename.match(/^(demo)-([a-z0-9]+)\.(js|css)$/);
		if (match) {
			nameMap[`${match[1]}.${match[3]}`] = filename;
		}
	}

	// 3. Rewrite references in generated JS files
	for (const file of distFiles) {
		if (!file.endsWith('.js')) continue;
		const filePath = join(DIST_DIR, file);
		let content = await readFile(filePath, 'utf-8');
		let changed = false;
		for (const [original, hashed] of Object.entries(nameMap)) {
			if (content.includes(original)) {
				content = content.replaceAll(original, hashed);
				changed = true;
			}
		}
		if (changed) {
			await writeFile(filePath, content);
		}
	}

	// 4. Copy and rewrite index.html
	let html = await readFile(join(DEMO_DIR, 'index.html'), 'utf-8');
	for (const [original, hashed] of Object.entries(nameMap)) {
		html = html.replaceAll(original, hashed);
	}
	await writeFile(join(DIST_DIR, 'index.html'), html);

	// 5. Copy WASM files
	const wasmDir = join(ROOT_DIR, 'dist/wasm');
	const wasmDest = join(DIST_DIR, 'wasm');
	await mkdir(wasmDest, { recursive: true });

	try {
		const wasmFiles = await readdir(wasmDir);
		for (const file of wasmFiles) {
			if (file.endsWith('.wasm') || file.endsWith('.js') || file === 'LIBSVM-COPYRIGHT') {
				await copyFile(join(wasmDir, file), join(wasmDest, file));
			}
		}
	} catch (e: any) {
		console.warn('Could not copy WASM files (did you run build:wasm?):', e.message);
	}

	// 6. Copy _headers for Cloudflare Pages
	try {
		await copyFile(join(DEMO_DIR, '_headers'), join(DIST_DIR, '_headers'));
	} catch (e: any) {
		console.warn('Could not copy _headers file:', e.message);
	}

	// 7. Compress the directory into demo-dist.zip
	console.log('Compressing to demo-dist.zip...');
	await $`rm -f ${join(ROOT_DIR, 'demo-dist.zip')}`;
	await $`cd ${DIST_DIR} && zip -q -r ../demo-dist.zip .`;

	// 8. Clean up the uncompressed directory
	console.log('Cleaning up uncompressed demo-dist folder...');
	await rm(DIST_DIR, { recursive: true, force: true });

	console.log('Demo built and compressed successfully.');
}

run().catch((err) => {
	console.error(err);
	process.exit(1);
});
