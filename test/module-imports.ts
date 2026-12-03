import { existsSync, readFileSync } from 'node:fs';
import { dirname, extname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

type ModulePath = string | URL;

/** Find literal runtime module specifiers in a TypeScript source file. */
export function runtimeImports(path: ModulePath): readonly string[] {
	const source = readFileSync(path, 'utf8');
	const statements =
		/^\s*(?:import\s+(?!type\b)(?:[^;'"]*?\bfrom\s*)?|export\s+(?:\{[^}]*\}|\*(?:\s+as\s+\w+)?)\s+from\s*)(['"])([^'"]+)\1/gm;
	const dynamicImports = /\bimport\(\s*(['"])([^'"]+)\1\s*\)/g;
	return [...source.matchAll(statements), ...source.matchAll(dynamicImports)].map(
		(match) => match[2]!
	);
}

/**
 * Follow relative runtime imports from an entry file. Relative imports are returned as
 * absolute file paths, and bare imports retain their module specifiers.
 */
export function transitiveRuntimeImports(path: ModulePath): readonly string[] {
	const entry = typeof path === 'string' ? resolve(path) : fileURLToPath(path);
	const visited = new Set([entry]);
	const imports = new Set<string>();

	function visit(file: string): void {
		for (const specifier of runtimeImports(file)) {
			if (!specifier.startsWith('.')) {
				imports.add(specifier);
				continue;
			}
			const base = resolve(dirname(file), specifier);
			const dependency = extname(base)
				? base
				: existsSync(`${base}.ts`)
					? `${base}.ts`
					: resolve(base, 'index.ts');
			imports.add(dependency);
			if (visited.has(dependency)) continue;
			visited.add(dependency);
			visit(dependency);
		}
	}

	visit(entry);
	return [...imports];
}

/**
 * List every repository `.ts` file reachable from `entry` through relative runtime imports.
 * Imports are read with Bun's transpiler (`import type` is erased), so the graph is what a
 * bundler would follow. Bare specifiers (packages) are not followed.
 * @param entry - Repository-relative or absolute path of the entry module.
 * @returns Absolute paths of the entry and every reachable module.
 */
export function collectModuleGraph(entry: string): string[] {
	const transpiler = new Bun.Transpiler({ loader: 'ts' });
	const root = resolve(entry);
	const seen = new Set<string>([root]);
	const queue = [root];
	while (queue.length > 0) {
		const file = queue.pop()!;
		for (const { path } of transpiler.scanImports(readFileSync(file, 'utf8'))) {
			if (!path.startsWith('.')) continue;
			const base = resolve(dirname(file), path);
			const candidates = extname(base) ? [base] : [`${base}.ts`, resolve(base, 'index.ts')];
			const dependency = candidates.find((candidate) => existsSync(candidate));
			if (dependency === undefined || seen.has(dependency)) continue;
			seen.add(dependency);
			queue.push(dependency);
		}
	}
	return [...seen];
}
