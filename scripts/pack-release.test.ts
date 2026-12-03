import { afterEach, describe, expect, test } from 'bun:test';
import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	readdirSync,
	rmSync,
	writeFileSync
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { formatChecksumLine, sha256File } from './package-release';
import { packRelease } from './pack-release';

const temporary: string[] = [];

afterEach(() => {
	for (const directory of temporary.splice(0))
		rmSync(directory, { recursive: true, force: true });
});

function write(root: string, path: string, content: string): void {
	const absolute = join(root, path);
	mkdirSync(dirname(absolute), { recursive: true });
	writeFileSync(absolute, content);
}

function git(root: string, ...args: string[]): void {
	const result = Bun.spawnSync(['git', ...args], { cwd: root });
	if (result.exitCode !== 0)
		throw new Error(`git ${args.join(' ')}: ${result.stderr.toString()}`);
}

const DIST_FILES: Record<string, string> = {
	'dist/index.js': 'export function hello() { return 1; }\n',
	'dist/index.d.ts': 'export declare function hello(): number;\n'
};

interface Fixture {
	readonly root: string;
	readonly outDir: string;
	readonly nodeModules: string;
}

interface FixtureOptions {
	readonly version?: string;
	readonly exports?: Record<string, unknown>;
	readonly withDist?: boolean;
	readonly extraFiles?: Record<string, string>;
}

/** Creates a committed fixture repository; `dist/` is ignored and written only when requested. */
function createFixture(options: FixtureOptions = {}): Fixture {
	const base = mkdtempSync(join(tmpdir(), 'pack-release-test-'));
	temporary.push(base);
	const root = join(base, 'repo');
	mkdirSync(root);
	write(
		root,
		'package.json',
		JSON.stringify({
			name: 'fixture-pkg',
			version: options.version ?? '0.2.0',
			main: './dist/index.js',
			types: './dist/index.d.ts',
			exports: options.exports ?? {
				'.': { types: './dist/index.d.ts', default: './dist/index.js' },
				'./model-specifications':
					'./specification/public-api/model-specifications/index.json',
				'./model-specifications/*':
					'./specification/public-api/model-specifications/models/*.json'
			},
			files: ['dist', 'specification/public-api']
		})
	);
	write(root, 'README.md', '# fixture\n');
	write(root, '.gitignore', 'dist\nreleases\n');
	write(
		root,
		'specification/public-api/model-specifications/index.json',
		JSON.stringify({ models: [{ id: 'pca' }] })
	);
	write(
		root,
		'specification/public-api/model-specifications/models/pca.json',
		JSON.stringify({ id: 'pca', documentation: {} })
	);
	write(
		root,
		'build.js',
		`const fs = require('fs');
fs.mkdirSync('dist', { recursive: true });
fs.writeFileSync('dist/index.js', ${JSON.stringify(DIST_FILES['dist/index.js'])});
fs.writeFileSync('dist/index.d.ts', ${JSON.stringify(DIST_FILES['dist/index.d.ts'])});
`
	);
	for (const [path, content] of Object.entries(options.extraFiles ?? {}))
		write(root, path, content);
	git(root, 'init', '-q');
	git(root, 'config', 'user.name', 'Fixture');
	git(root, 'config', 'user.email', 'fixture@example.invalid');
	git(root, 'add', '.');
	git(root, 'commit', '-q', '-m', 'fixture');
	if (options.withDist !== false)
		for (const [path, content] of Object.entries(DIST_FILES)) write(root, path, content);
	return { root, outDir: join(base, 'out'), nodeModules: join(base, 'node_modules') };
}

const baseOptions = (fixture: Fixture) => ({
	root: fixture.root,
	outDir: fixture.outDir,
	nodeModulesDir: fixture.nodeModules,
	requiredFiles: ['README.md', 'dist/index.js'],
	expectedFunctionExports: ['hello']
});

function outputs(fixture: Fixture): string[] {
	return existsSync(fixture.outDir) ? readdirSync(fixture.outDir) : [];
}

function leftoverTemporaryDirectories(): string[] {
	return readdirSync(tmpdir()).filter(
		(entry) => entry.startsWith('pack-release-') && !entry.startsWith('pack-release-test-')
	);
}

describe('packRelease', () => {
	test('writes a verified tarball and a matching checksum file', async () => {
		const before = leftoverTemporaryDirectories();
		const fixture = createFixture();
		const result = await packRelease({ ...baseOptions(fixture), buildCommand: null });
		expect(result.tarball).toBe(join(fixture.outDir, 'fixture-pkg-0.2.0.tgz'));
		expect(outputs(fixture).sort()).toEqual([
			'fixture-pkg-0.2.0.tgz',
			'fixture-pkg-0.2.0.tgz.sha256'
		]);
		const digest = await sha256File(result.tarball);
		expect(result.sha256).toBe(digest);
		expect(readFileSync(result.checksum, 'utf8')).toBe(
			formatChecksumLine(digest, 'fixture-pkg-0.2.0.tgz')
		);
		expect(leftoverTemporaryDirectories()).toEqual(before);
	});

	test('rejects an uncommitted change', async () => {
		const fixture = createFixture();
		write(fixture.root, 'README.md', '# changed\n');
		await expect(packRelease({ ...baseOptions(fixture), buildCommand: null })).rejects.toThrow(
			'the working tree is not clean'
		);
		expect(outputs(fixture)).toEqual([]);
	});

	test('rejects an invalid version', async () => {
		const fixture = createFixture({ version: '0.2.0+build.1' });
		await expect(packRelease({ ...baseOptions(fixture), buildCommand: null })).rejects.toThrow(
			'build metadata is not allowed'
		);
		expect(outputs(fixture)).toEqual([]);
	});

	test('rejects a failing build command', async () => {
		const fixture = createFixture();
		await expect(
			packRelease({ ...baseOptions(fixture), buildCommand: ['bun', '-e', 'process.exit(3)'] })
		).rejects.toThrow('build command failed with exit code 3');
		expect(outputs(fixture)).toEqual([]);
	});

	test('rejects a package that lacks a required file', async () => {
		const fixture = createFixture();
		await expect(
			packRelease({
				...baseOptions(fixture),
				requiredFiles: ['README.md', 'dist/index.js', 'LICENSE.md'],
				buildCommand: null
			})
		).rejects.toThrow('LICENSE.md: required file is missing');
		expect(outputs(fixture)).toEqual([]);
	});

	test('rejects an export subpath that does not resolve from the consumer directory', async () => {
		const fixture = createFixture({
			exports: {
				'.': './dist/index.js',
				'./unreachable': { 'no-such-condition': './dist/index.js' }
			}
		});
		await expect(packRelease({ ...baseOptions(fixture), buildCommand: null })).rejects.toThrow(
			'fixture-pkg/unreachable does not resolve'
		);
		expect(outputs(fixture)).toEqual([]);
	});

	test('rejects a packed entry that lacks an expected function export', async () => {
		const fixture = createFixture();
		await expect(
			packRelease({
				...baseOptions(fixture),
				expectedFunctionExports: ['missingFunction'],
				buildCommand: null
			})
		).rejects.toThrow('does not export function missingFunction');
		expect(outputs(fixture)).toEqual([]);
	});

	test('does not pack stale output left in dist/', async () => {
		const fixture = createFixture();
		write(fixture.root, 'dist/stale.js', 'export {};\n');
		const result = await packRelease({
			...baseOptions(fixture),
			buildCommand: ['bun', 'build.js']
		});
		const listing = Bun.spawnSync(['tar', '-tzf', result.tarball]).stdout.toString();
		expect(listing).toContain('package/dist/index.js');
		expect(listing).not.toContain('dist/stale.js');
	});

	test('rejects a build that modifies a tracked file', async () => {
		const fixture = createFixture();
		await expect(
			packRelease({
				...baseOptions(fixture),
				buildCommand: [
					'bun',
					'-e',
					"require('fs').appendFileSync('README.md', 'x'); require('fs').mkdirSync('dist', {recursive: true}); require('fs').writeFileSync('dist/index.js', '')"
				]
			})
		).rejects.toThrow('the build modified tracked files');
		expect(outputs(fixture)).toEqual([]);
	});

	test('refuses to overwrite an existing release and leaves it unchanged', async () => {
		const fixture = createFixture();
		const first = await packRelease({ ...baseOptions(fixture), buildCommand: null });
		const tarballBefore = readFileSync(first.tarball);
		const checksumBefore = readFileSync(first.checksum, 'utf8');
		await expect(packRelease({ ...baseOptions(fixture), buildCommand: null })).rejects.toThrow(
			'already exists; increment the version'
		);
		expect(readFileSync(first.tarball).equals(tarballBefore)).toBe(true);
		expect(readFileSync(first.checksum, 'utf8')).toBe(checksumBefore);
	});
});
