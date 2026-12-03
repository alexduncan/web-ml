import { afterEach, describe, expect, test } from 'bun:test';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import {
	checkPackedPackage,
	findBundledPackages,
	formatChecksumLine,
	parseReleaseVersion,
	readPackageLicence,
	releaseTarballName,
	sha256File
} from './package-release';

const temporary: string[] = [];

afterEach(() => {
	for (const directory of temporary.splice(0))
		rmSync(directory, { recursive: true, force: true });
});

function temporaryDirectory(): string {
	const directory = mkdtempSync(join(tmpdir(), 'package-release-test-'));
	temporary.push(directory);
	return directory;
}

const LIBSVM_TEXT = 'LIBSVM copyright text\nsecond line';
const MIT_TEXT = 'MIT License\n\nCopyright (c) Example';

interface Fixture {
	readonly root: string;
	readonly nodeModules: string;
	files: string[];
}

function write(root: string, path: string, content: string): void {
	const absolute = join(root, path);
	mkdirSync(dirname(absolute), { recursive: true });
	writeFileSync(absolute, content);
}

/** Builds a valid fixture package; `mutate` may change files before the file list is collected. */
function buildFixture(mutate?: (fixture: Fixture) => void): Fixture {
	const base = temporaryDirectory();
	const root = join(base, 'package');
	const nodeModules = join(base, 'node_modules');
	write(
		root,
		'package.json',
		JSON.stringify({
			name: 'fixture-pkg',
			version: '0.2.0',
			main: './dist/index.js',
			types: './dist/index.d.ts',
			exports: {
				'.': { types: './dist/index.d.ts', import: './dist/index.js' },
				'./model-specifications':
					'./specification/public-api/model-specifications/index.json',
				'./model-specifications/*':
					'./specification/public-api/model-specifications/models/*.json',
				'./wasm/a.wasm': './dist/wasm/a.wasm'
			},
			files: ['dist', 'specification/public-api', 'user-guide/', 'THIRD-PARTY-NOTICES.md']
		})
	);
	write(root, 'README.md', '# fixture');
	write(root, 'LICENSE.md', 'licence');
	write(
		root,
		'dist/index.js',
		'// node_modules/numpy-ts/dist/index.js\nconst a = new URL("./wasm/a.wasm", import.meta.url);\n'
	);
	write(root, 'dist/index.d.ts', 'export {};\n');
	write(root, 'dist/src/a.d.ts', 'export {};\n');
	write(root, 'dist/wasm/a.wasm', 'wasm');
	write(root, 'dist/wasm/LIBSVM-COPYRIGHT', LIBSVM_TEXT);
	write(
		root,
		'specification/public-api/model-specifications/index.json',
		JSON.stringify({ models: [{ id: 'pca' }] })
	);
	write(
		root,
		'specification/public-api/model-specifications/models/pca.json',
		JSON.stringify({ id: 'pca', documentation: { guide: 'user-guide/models/pca.md' } })
	);
	write(root, 'user-guide/models/pca.md', '# pca');
	write(
		root,
		'THIRD-PARTY-NOTICES.md',
		`# Notices\n\n## numpy-ts\n\n${MIT_TEXT}\n\n## LIBSVM\n\n${LIBSVM_TEXT}\n`
	);
	write(nodeModules, 'numpy-ts/LICENSE', MIT_TEXT);
	const fixture: Fixture = { root, nodeModules, files: [] };
	mutate?.(fixture);
	fixture.files = collectFiles(root);
	return fixture;
}

function collectFiles(root: string, prefix = ''): string[] {
	const result: string[] = [];
	for (const entry of readdirSync(join(root, prefix), { withFileTypes: true })) {
		const path = prefix === '' ? entry.name : `${prefix}/${entry.name}`;
		if (entry.isDirectory()) result.push(...collectFiles(root, path));
		else result.push(path);
	}
	return result.sort();
}

function check(fixture: Fixture, requiredFiles: readonly string[] = ['README.md']): string[] {
	return checkPackedPackage({
		root: fixture.root,
		files: fixture.files,
		expectedVersion: '0.2.0',
		requiredFiles,
		nodeModulesDir: fixture.nodeModules
	});
}

function expectProblem(problems: string[], text: string): void {
	expect(problems.some((problem) => problem.includes(text))).toBe(true);
}

describe('parseReleaseVersion', () => {
	test('accepts release and pre-release versions', () => {
		expect(parseReleaseVersion('0.2.0')).toEqual({
			major: 0,
			minor: 2,
			patch: 0,
			prerelease: []
		});
		expect(parseReleaseVersion('1.0.0').major).toBe(1);
		expect(parseReleaseVersion('1.0.0-rc.1').prerelease).toEqual(['rc', '1']);
	});

	test('rejects malformed versions', () => {
		for (const version of ['0.2', 'v0.2.0', '01.2.3', '0.2.0-', '0.2.0-01', '0.2.0-a..b'])
			expect(() => parseReleaseVersion(version)).toThrow(
				`Invalid release version "${version}"`
			);
	});

	test('rejects build metadata with a specific reason', () => {
		expect(() => parseReleaseVersion('0.2.0+build.1')).toThrow(
			'Invalid release version "0.2.0+build.1": build metadata is not allowed'
		);
	});
});

describe('releaseTarballName', () => {
	test('matches the file name produced by bun pm pack', () => {
		const directory = temporaryDirectory();
		write(
			directory,
			'package.json',
			JSON.stringify({ name: 'fixture-pkg', version: '0.2.0', files: ['index.js'] })
		);
		write(directory, 'index.js', 'export {};\n');
		const destination = join(directory, 'out');
		mkdirSync(destination);
		const result = Bun.spawnSync(
			['bun', 'pm', 'pack', '--destination', destination, '--ignore-scripts', '--quiet'],
			{ cwd: directory }
		);
		expect(result.exitCode).toBe(0);
		expect(readdirSync(destination)).toEqual([releaseTarballName('fixture-pkg', '0.2.0')]);
	});

	test('rejects scoped names', () => {
		expect(() => releaseTarballName('@scope/pkg', '0.2.0')).toThrow('scoped');
		expect(() => releaseTarballName('a/b', '0.2.0')).toThrow('scoped');
	});
});

describe('checkPackedPackage', () => {
	test('passes a valid fixture including dist/src declarations', () => {
		const fixture = buildFixture();
		expect(fixture.files).toContain('dist/src/a.d.ts');
		expect(check(fixture)).toEqual([]);
	});

	test('flags forbidden content', () => {
		const forbidden = [
			'src/a.ts',
			'specification/internals/x.md',
			'kernel.zig',
			'dist/index.js.map',
			'x.test.js',
			'dist/extra.ts'
		];
		const fixture = buildFixture((value) => {
			for (const path of forbidden) write(value.root, path, 'x');
		});
		const problems = check(fixture);
		for (const path of forbidden) expectProblem(problems, `${path}:`);
	});

	test('flags files not covered by the files allowlist', () => {
		const fixture = buildFixture((value) => write(value.root, 'extra/a.txt', 'x'));
		expectProblem(check(fixture), 'extra/a.txt: not covered by package.json files');
	});

	test('does not treat a sibling prefix as covered', () => {
		const fixture = buildFixture((value) => write(value.root, 'dist-old/a.js', 'x'));
		expectProblem(check(fixture), 'dist-old/a.js: not covered');
	});

	test('flags missing required files and export targets', () => {
		const fixture = buildFixture();
		expectProblem(check(fixture, ['README.md', 'missing.md']), 'missing.md: required file');
		const withoutWasm = {
			...fixture,
			files: fixture.files.filter((file) => file !== 'dist/wasm/a.wasm')
		};
		expectProblem(check(withoutWasm), 'dist/wasm/a.wasm: required file is missing');
	});

	test('expands the model wildcard export and flags a missing expansion', () => {
		const fixture = buildFixture();
		const without = {
			...fixture,
			files: fixture.files.filter((file) => !file.endsWith('models/pca.json'))
		};
		expectProblem(check(without), 'models/pca.json: required file is missing');
	});

	test('flags a missing model documentation target', () => {
		const fixture = buildFixture();
		const without = {
			...fixture,
			files: fixture.files.filter((file) => file !== 'user-guide/models/pca.md')
		};
		expectProblem(check(without), 'user-guide/models/pca.md: required file is missing');
	});

	test('flags an export target without a ./ prefix and walks conditional exports', () => {
		const fixture = buildFixture((value) => {
			const manifest = JSON.parse(readFileSync(join(value.root, 'package.json'), 'utf8'));
			manifest.exports['./nested'] = {
				browser: { import: './dist/missing-nested.js' },
				default: 'dist/index.js'
			};
			write(value.root, 'package.json', JSON.stringify(manifest));
		});
		const problems = check(fixture);
		expectProblem(problems, 'dist/missing-nested.js: required file is missing');
		expectProblem(problems, 'must start with ./');
	});

	test('flags a packed version that differs from the expected version', () => {
		const fixture = buildFixture();
		const problems = checkPackedPackage({
			root: fixture.root,
			files: fixture.files,
			expectedVersion: '0.3.0',
			requiredFiles: [],
			nodeModulesDir: fixture.nodeModules
		});
		expectProblem(problems, 'packed version 0.2.0 differs from expected 0.3.0');
	});

	test('flags a string-literal URL that does not resolve', () => {
		const fixture = buildFixture((value) =>
			write(
				value.root,
				'dist/other.js',
				'new URL("./wasm/missing.wasm", import.meta.url);\nnew URL("../training/training-orchestrator.ts", import.meta.url);\n'
			)
		);
		const problems = check(fixture);
		expectProblem(problems, 'dist/wasm/missing.wasm');
		expect(problems.some((problem) => problem.includes('.ts'))).toBe(false);
	});

	test('flags a bundled package without a notices section', () => {
		const fixture = buildFixture((value) =>
			write(value.root, 'dist/other.js', '// node_modules/left-pad/index.js\n')
		);
		const problems = check(fixture);
		expectProblem(problems, 'no licence file found for bundled package left-pad');
		write(fixture.nodeModules, 'left-pad/LICENSE', 'Left pad licence');
		const second = check(fixture);
		expectProblem(second, 'no "## left-pad" section');
		expectProblem(second, 'lacks the licence text of bundled package left-pad');
	});

	test('flags a notices file lacking an installed licence text', () => {
		const fixture = buildFixture();
		write(fixture.nodeModules, 'numpy-ts/LICENSE', 'Different licence text');
		expectProblem(check(fixture), 'lacks the licence text of bundled package numpy-ts');
	});

	test('flags a notices file lacking the LIBSVM copyright text', () => {
		const fixture = buildFixture();
		write(fixture.root, 'dist/wasm/LIBSVM-COPYRIGHT', 'Another copyright text');
		expectProblem(check(fixture), 'lacks the text of dist/wasm/LIBSVM-COPYRIGHT');
	});

	test('normalises whitespace when matching licence text', () => {
		const fixture = buildFixture((value) =>
			write(
				value.root,
				'THIRD-PARTY-NOTICES.md',
				`## numpy-ts\n\nMIT License Copyright\n(c) Example\n\n## LIBSVM\n\nLIBSVM   copyright text second line\n`
			)
		);
		expect(check(fixture)).toEqual([]);
	});
});

describe('findBundledPackages and readPackageLicence', () => {
	test('returns sorted unique package names', () => {
		const fixture = buildFixture((value) =>
			write(
				value.root,
				'dist/more.js',
				'// node_modules/numpy-ts/a.js\n// node_modules/numpy-ts/b.js\n// node_modules/@scope/pkg/index.js\n// node_modules/a/node_modules/b/index.js\n'
			)
		);
		expect(findBundledPackages(fixture.root, fixture.files)).toEqual([
			'@scope/pkg',
			'b',
			'numpy-ts'
		]);
	});

	test('finds licence files case-insensitively and returns null when none exists', () => {
		const directory = temporaryDirectory();
		write(directory, 'one/LICENSE', 'one');
		write(directory, 'two/licence.md', 'two');
		write(directory, 'three/COPYING', 'three');
		write(directory, 'four/README.md', 'four');
		expect(readPackageLicence(directory, 'one')).toBe('one');
		expect(readPackageLicence(directory, 'two')).toBe('two');
		expect(readPackageLicence(directory, 'three')).toBe('three');
		expect(readPackageLicence(directory, 'four')).toBeNull();
		expect(readPackageLicence(directory, 'absent')).toBeNull();
	});
});

describe('checksums', () => {
	test('formats a sha256sum line', () => {
		expect(formatChecksumLine('ab12', 'x.tgz')).toBe('ab12  x.tgz\n');
	});

	test('sha256File matches node:crypto', async () => {
		const directory = temporaryDirectory();
		write(directory, 'file.bin', 'hello world');
		const expected = createHash('sha256').update('hello world').digest('hex');
		expect(await sha256File(join(directory, 'file.bin'))).toBe(expected);
	});
});
