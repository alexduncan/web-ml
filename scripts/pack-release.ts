import {
	cpSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	readdirSync,
	rmSync,
	writeFileSync
} from 'node:fs';
import { copyFile, unlink } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import {
	WEB_ML_REQUIRED_FILES,
	checkPackedPackage,
	formatChecksumLine,
	parseReleaseVersion,
	releaseTarballName,
	sha256File
} from './package-release';

/** Options for {@link packRelease}. */
export interface PackReleaseOptions {
	/** Repository root; the CLI passes the directory above `scripts/`. */
	readonly root: string;
	/** Output directory. Default: `${root}/releases`. */
	readonly outDir?: string;
	/** Build command. Default `['bun', 'run', 'build']`; `null` skips the build (tests only). */
	readonly buildCommand?: readonly string[] | null;
	/** Files that must be packed. Default: `WEB_ML_REQUIRED_FILES`. */
	readonly requiredFiles?: readonly string[];
	/** Installed dependencies. Default: `${root}/node_modules`. */
	readonly nodeModulesDir?: string;
	/** Function exports that the packed entry must provide. */
	readonly expectedFunctionExports?: readonly string[];
}

const DEFAULT_FUNCTION_EXPORTS = [
	'createTrainingClient',
	'holdoutValidate',
	'crossValidate',
	'bayesianCorrelatedTTest',
	'permutationImportance'
] as const;

/**
 * Runs a command and captures its exit code and output, or inherits stdio when requested.
 *
 * @param command - Executable and arguments.
 * @param cwd - Working directory.
 * @param inheritOutput - When true, stream output to this process instead of capturing it.
 * @returns Exit code plus captured output (empty when inherited).
 * @throws Error when the executable cannot be spawned.
 * @example
 * const { stdout } = await run(['git', 'status', '--porcelain'], process.cwd());
 */
export async function run(
	command: readonly string[],
	cwd: string,
	inheritOutput = false
): Promise<{ exitCode: number; stdout: string; stderr: string }> {
	const child = Bun.spawn([...command], {
		cwd,
		stdout: inheritOutput ? 'inherit' : 'pipe',
		stderr: inheritOutput ? 'inherit' : 'pipe'
	});
	const [stdout, stderr, exitCode] = await Promise.all([
		inheritOutput ? Promise.resolve('') : new Response(child.stdout as ReadableStream).text(),
		inheritOutput ? Promise.resolve('') : new Response(child.stderr as ReadableStream).text(),
		child.exited
	]);
	return { exitCode, stdout, stderr };
}

/**
 * Checks that `root` is clean without writing refreshed Git index stat information.
 *
 * @param root - Repository root.
 * @param context - Message prefix used when the tree is dirty.
 * @returns Resolves when the tree is clean.
 * @throws Error when git fails or the tree has uncommitted or untracked changes.
 * @example
 * await requireCleanTree(process.cwd(), 'the working tree is not clean');
 */
export async function requireCleanTree(root: string, context: string): Promise<void> {
	const status = await run(['git', '--no-optional-locks', 'status', '--porcelain'], root);
	if (status.exitCode !== 0)
		throw new Error(`git status failed in ${root}: ${status.stderr.trim()}`);
	if (status.stdout.trim() !== '') throw new Error(`${context}:\n${status.stdout.trimEnd()}`);
}

function listFiles(directory: string, prefix = ''): string[] {
	const result: string[] = [];
	for (const entry of readdirSync(join(directory, prefix), { withFileTypes: true })) {
		const path = prefix === '' ? entry.name : `${prefix}/${entry.name}`;
		if (entry.isDirectory()) result.push(...listFiles(directory, path));
		else result.push(path);
	}
	return result.sort();
}

function modelIds(packageDirectory: string): string[] {
	const indexPath = join(
		packageDirectory,
		'specification/public-api/model-specifications/index.json'
	);
	if (!existsSync(indexPath)) return [];
	const index = JSON.parse(readFileSync(indexPath, 'utf8')) as { models?: { id?: string }[] };
	return (index.models ?? []).flatMap((model) =>
		typeof model.id === 'string' ? [model.id] : []
	);
}

async function checkConsumerResolution(
	temporary: string,
	packageDirectory: string,
	name: string,
	version: string,
	expectedFunctionExports: readonly string[]
): Promise<string[]> {
	const consumer = join(temporary, 'consumer');
	const installed = join(consumer, 'node_modules', name);
	mkdirSync(dirname(installed), { recursive: true });
	cpSync(packageDirectory, installed, { recursive: true });
	writeFileSync(
		join(consumer, 'package.json'),
		JSON.stringify({
			name: 'consumer',
			private: true,
			type: 'module',
			dependencies: { [name]: version }
		})
	);
	const manifest = JSON.parse(readFileSync(join(installed, 'package.json'), 'utf8')) as {
		exports?: Record<string, unknown>;
	};
	const problems: string[] = [];
	const specifiers: string[] = [];
	for (const key of Object.keys(manifest.exports ?? {})) {
		if (key === '.') specifiers.push(name);
		else if (!key.includes('*')) specifiers.push(`${name}/${key.slice(2)}`);
		else if (key === './model-specifications/*')
			for (const id of modelIds(installed))
				specifiers.push(`${name}/model-specifications/${id}`);
	}
	for (const specifier of specifiers) {
		try {
			const resolved = Bun.resolveSync(specifier, consumer);
			if (!existsSync(resolved))
				problems.push(`${specifier} resolved to missing file ${resolved}`);
		} catch (error) {
			problems.push(
				`${specifier} does not resolve from a consumer directory: ${(error as Error).message}`
			);
		}
	}
	if (problems.length > 0) return problems;
	try {
		const entry = Bun.resolveSync(name, consumer);
		const module = (await import(entry)) as Record<string, unknown>;
		for (const exportName of expectedFunctionExports)
			if (typeof module[exportName] !== 'function')
				problems.push(`${name} entry does not export function ${exportName}`);
	} catch (error) {
		problems.push(`${name} entry could not be imported: ${(error as Error).message}`);
	}
	return problems;
}

function fail(step: string, problems: readonly string[]): never {
	throw new Error(`${step}:\n${problems.map((problem) => `- ${problem}`).join('\n')}`);
}

/**
 * Rebuilds `dist/`, packs the package with `bun pm pack`, verifies the extracted tarball and
 * writes `<outDir>/<name>-<version>.tgz` plus a `.sha256` file. Nothing is written to `outDir`
 * unless every check passes, and existing release files are never overwritten.
 *
 * @param options - Repository root and optional overrides.
 * @returns Paths of the tarball and checksum file and the tarball SHA-256.
 * @throws Error when any step fails; the message lists every problem found by that step.
 * @example
 * const { tarball } = await packRelease({ root: process.cwd() });
 */
export async function packRelease(
	options: PackReleaseOptions
): Promise<{ readonly tarball: string; readonly checksum: string; readonly sha256: string }> {
	const root = resolve(options.root);
	const outDir = options.outDir ?? join(root, 'releases');
	const buildCommand =
		options.buildCommand === undefined ? ['bun', 'run', 'build'] : options.buildCommand;
	const requiredFiles = options.requiredFiles ?? WEB_ML_REQUIRED_FILES;
	const nodeModulesDir = options.nodeModulesDir ?? join(root, 'node_modules');
	const expectedFunctionExports = options.expectedFunctionExports ?? DEFAULT_FUNCTION_EXPORTS;

	const manifest = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8')) as {
		name?: unknown;
		version?: unknown;
	};
	if (typeof manifest.name !== 'string' || typeof manifest.version !== 'string')
		throw new Error('package.json must define a string name and version');
	const { name, version } = manifest;
	parseReleaseVersion(version);
	const tarballName = releaseTarballName(name, version);

	await requireCleanTree(root, 'the working tree is not clean; commit or discard changes first');

	const tarball = join(outDir, tarballName);
	const checksum = `${tarball}.sha256`;
	for (const path of [tarball, checksum])
		if (existsSync(path))
			throw new Error(`${path} already exists; increment the version in package.json`);

	if (buildCommand !== null) {
		const dist = resolve(root, 'dist');
		if (dist !== join(root, 'dist')) throw new Error(`refusing to remove ${dist}`);
		rmSync(dist, { recursive: true, force: true });
		const build = await run(buildCommand, root, true);
		if (build.exitCode !== 0)
			throw new Error(`build command failed with exit code ${build.exitCode}`);
		await requireCleanTree(root, 'the build modified tracked files');
	}

	const temporary = mkdtempSync(join(tmpdir(), 'pack-release-'));
	try {
		const packDirectory = join(temporary, 'pack');
		mkdirSync(packDirectory);
		const pack = await run(
			['bun', 'pm', 'pack', '--destination', packDirectory, '--ignore-scripts', '--quiet'],
			root
		);
		if (pack.exitCode !== 0) throw new Error(`bun pm pack failed: ${pack.stderr.trim()}`);
		const produced = readdirSync(packDirectory);
		if (produced.length !== 1 || produced[0] !== tarballName)
			throw new Error(
				`bun pm pack produced ${JSON.stringify(produced)}, expected ["${tarballName}"]`
			);
		const packed = join(packDirectory, tarballName);

		const extractDirectory = join(temporary, 'extract');
		mkdirSync(extractDirectory);
		const extract = await run(['tar', '-xzf', packed, '-C', extractDirectory], root);
		if (extract.exitCode !== 0)
			throw new Error(`tar extraction failed: ${extract.stderr.trim()}`);
		const packageDirectory = join(extractDirectory, 'package');

		const contentProblems = checkPackedPackage({
			root: packageDirectory,
			files: listFiles(packageDirectory),
			expectedVersion: version,
			requiredFiles,
			nodeModulesDir
		});
		if (contentProblems.length > 0) fail('packed package check failed', contentProblems);

		const consumerProblems = await checkConsumerResolution(
			temporary,
			packageDirectory,
			name,
			version,
			expectedFunctionExports
		);
		if (consumerProblems.length > 0) fail('consumer resolution check failed', consumerProblems);

		mkdirSync(outDir, { recursive: true });
		await copyFile(packed, tarball);
		await unlink(packed);
		const sha256 = await sha256File(tarball);
		writeFileSync(checksum, formatChecksumLine(sha256, tarballName), { flag: 'wx' });
		return { tarball, checksum, sha256 };
	} finally {
		rmSync(temporary, { recursive: true, force: true });
	}
}

if (import.meta.main) {
	const root = resolve(import.meta.dir, '..');
	try {
		const result = await packRelease({ root });
		console.log(`Packed ${result.tarball}`);
		console.log(`SHA-256 ${result.sha256}`);
	} catch (error) {
		console.error((error as Error).message);
		process.exit(1);
	}
}
