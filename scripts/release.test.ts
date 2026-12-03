import { afterEach, describe, expect, test } from 'bun:test';
import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	rmSync,
	symlinkSync,
	utimesSync,
	writeFileSync
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { compareReleaseVersions, parseReleaseVersion } from './package-release';
import {
	extractReleaseNotes,
	parseReleaseArguments,
	prepareRelease,
	promoteChangelog
} from './release';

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

function git(root: string, ...args: string[]): string {
	const result = Bun.spawnSync(['git', ...args], { cwd: root });
	if (result.exitCode !== 0)
		throw new Error(`git ${args.join(' ')}: ${result.stderr.toString()}`);
	return result.stdout.toString();
}

const CHANGELOG = `# Changelog

## [Unreleased]

- Added a thing.

## [0.2.0] - 2026-01-01

- Older notes.
`;

const DIST_FILES: Record<string, string> = {
	'dist/index.js': 'export function hello() { return 1; }\n',
	'dist/index.d.ts': 'export declare function hello(): number;\n'
};

interface Fixture {
	readonly root: string;
	readonly outDir: string;
	readonly nodeModules: string;
	readonly base: string;
}

interface FixtureOptions {
	readonly repository?: unknown;
	readonly changelog?: string;
	readonly branch?: string;
}

/** Creates a committed fixture repository on `main`; `dist/` is ignored and written afterwards. */
function createFixture(options: FixtureOptions = {}): Fixture {
	const base = mkdtempSync(join(tmpdir(), 'release-test-'));
	temporary.push(base);
	const root = join(base, 'repo');
	mkdirSync(root);
	const manifest: Record<string, unknown> = {
		name: 'fixture-pkg',
		version: '0.2.0',
		main: './dist/index.js',
		types: './dist/index.d.ts',
		exports: { '.': { types: './dist/index.d.ts', default: './dist/index.js' } },
		files: ['dist', 'specification/public-api']
	};
	const repository =
		'repository' in options
			? options.repository
			: { type: 'git', url: 'git+https://github.com/someone/fixture-pkg.git' };
	if (repository !== undefined) manifest.repository = repository;
	// Tab indentation, matching the repository's formatting.
	write(root, 'package.json', `${JSON.stringify(manifest, null, '\t')}\n`);
	write(
		root,
		'specification/public-api/model-specifications/index.json',
		JSON.stringify({ models: [] })
	);
	write(root, 'README.md', '# fixture\n');
	write(root, '.gitignore', 'dist\nreleases\n');
	write(root, 'CHANGELOG.md', options.changelog ?? CHANGELOG);
	git(root, 'init', '-q', '-b', options.branch ?? 'main');
	git(root, 'config', 'user.name', 'Fixture');
	git(root, 'config', 'user.email', 'fixture@example.invalid');
	git(root, 'add', '.');
	git(root, 'commit', '-q', '-m', 'fixture');
	for (const [path, content] of Object.entries(DIST_FILES)) write(root, path, content);
	return {
		root,
		base,
		outDir: join(base, 'out'),
		nodeModules: join(base, 'node_modules')
	};
}

const releaseOptions = (fixture: Fixture, version = '0.3.0') => ({
	root: fixture.root,
	version,
	date: '2026-12-04',
	formatCheck: null,
	runVerify: null,
	log: () => undefined,
	pack: {
		outDir: fixture.outDir,
		buildCommand: null,
		nodeModulesDir: fixture.nodeModules,
		requiredFiles: ['README.md', 'dist/index.js'],
		expectedFunctionExports: ['hello']
	}
});

function snapshot(fixture: Fixture): { head: string; tags: string; status: string } {
	return {
		head: git(fixture.root, 'rev-parse', 'HEAD'),
		tags: git(fixture.root, 'tag', '--list'),
		status: git(fixture.root, 'status', '--porcelain')
	};
}

const v = parseReleaseVersion;

describe('compareReleaseVersions', () => {
	test('orders by major, minor and patch numerically', () => {
		expect(compareReleaseVersions(v('0.3.0'), v('0.2.9'))).toBeGreaterThan(0);
		expect(compareReleaseVersions(v('0.2.10'), v('0.2.9'))).toBeGreaterThan(0);
		expect(compareReleaseVersions(v('1.0.0'), v('0.99.99'))).toBeGreaterThan(0);
		expect(compareReleaseVersions(v('0.3.0'), v('0.3.0'))).toBe(0);
	});

	test('ranks a release above its prereleases (SemVer 2.0.0 section 11 example chain)', () => {
		const chain = [
			'1.0.0-alpha',
			'1.0.0-alpha.1',
			'1.0.0-alpha.beta',
			'1.0.0-beta',
			'1.0.0-beta.2',
			'1.0.0-beta.11',
			'1.0.0-rc.1',
			'1.0.0'
		];
		for (let index = 1; index < chain.length; index += 1) {
			const lower = v(chain[index - 1] as string);
			const higher = v(chain[index] as string);
			expect(compareReleaseVersions(lower, higher)).toBeLessThan(0);
			expect(compareReleaseVersions(higher, lower)).toBeGreaterThan(0);
		}
	});

	test('compares large numeric identifiers without losing precision', () => {
		expect(
			compareReleaseVersions(v('1.0.0-rc.9007199254740993'), v('1.0.0-rc.9007199254740992'))
		).toBeGreaterThan(0);
	});

	test.each([
		['major', '9007199254740992.0.0', '9007199254740993.0.0'],
		['minor', '0.9007199254740992.0', '0.9007199254740993.0'],
		['patch', '0.0.9007199254740992', '0.0.9007199254740993']
	])('compares large %s identifiers exactly in both directions', (_part, lower, higher) => {
		expect(compareReleaseVersions(v(lower), v(higher))).toBeLessThan(0);
		expect(compareReleaseVersions(v(higher), v(lower))).toBeGreaterThan(0);
	});

	test('compares core identifiers across the safe integer boundary', () => {
		const lower = v('9007199254740991.0.0');
		const higher = v('9007199254740992.0.0');
		expect(compareReleaseVersions(lower, higher)).toBeLessThan(0);
		expect(compareReleaseVersions(higher, lower)).toBeGreaterThan(0);
	});
});

describe('promoteChangelog and extractReleaseNotes', () => {
	test('promotes notes under a fresh empty Unreleased heading', () => {
		const promoted = promoteChangelog(CHANGELOG, '0.3.0', '2026-12-04');
		expect(promoted).toBe(`# Changelog

## [Unreleased]

## [0.3.0] - 2026-12-04

- Added a thing.

## [0.2.0] - 2026-01-01

- Older notes.
`);
		expect(extractReleaseNotes(promoted, '0.3.0')).toBe('- Added a thing.');
	});

	test('stops the notes at link reference definitions', () => {
		const text =
			'## [Unreleased]\n\n- Added x.\n\n[Unreleased]: https://example.test/compare\n';
		const promoted = promoteChangelog(text, '1.0.0', '2026-12-04');
		expect(extractReleaseNotes(promoted, '1.0.0')).toBe('- Added x.');
		expect(promoted).toContain('[Unreleased]: https://example.test/compare');
	});

	test('rejects a missing, empty or whitespace-only Unreleased section', () => {
		expect(() => promoteChangelog('# Changelog\n', '0.3.0', '2026-12-04')).toThrow(
			'no "## [Unreleased]" section'
		);
		expect(() =>
			promoteChangelog(
				'## [Unreleased]\n\n## [0.2.0] - 2026-01-01\n\n- x\n',
				'0.3.0',
				'2026-12-04'
			)
		).toThrow('no release notes');
		expect(() => promoteChangelog('## [Unreleased]\n   \n', '0.3.0', '2026-12-04')).toThrow(
			'no release notes'
		);
	});

	test('rejects a version that already has a section and a malformed date', () => {
		expect(() => promoteChangelog(CHANGELOG, '0.2.0', '2026-12-04')).toThrow(
			'already contains'
		);
		expect(() => promoteChangelog(CHANGELOG, '0.3.0', '04/12/2026')).toThrow('YYYY-MM-DD');
	});

	test('extractReleaseNotes rejects a missing or empty section', () => {
		expect(() => extractReleaseNotes(CHANGELOG, '9.9.9')).toThrow('no section for 9.9.9');
		expect(() =>
			extractReleaseNotes('## [1.0.0] - 2026-12-04\n\n## [0.9.0]\n\n- x\n', '1.0.0')
		).toThrow('is empty');
	});
});

describe('release workflow note extraction', () => {
	function runExtraction(changelog: string) {
		const root = mkdtempSync(join(tmpdir(), 'release-notes-test-'));
		temporary.push(root);
		write(root, 'CHANGELOG.md', changelog);
		symlinkSync(import.meta.dir, join(root, 'scripts'), 'dir');
		const workflowPath = new URL('../.github/workflows/release.yml', import.meta.url);
		const workflow = Bun.YAML.parse(readFileSync(workflowPath, 'utf8')) as {
			jobs: { release: { steps: { name?: string; run?: string }[] } };
		};
		const script = workflow.jobs.release.steps.find(
			(step) => step.name === 'Extract release notes'
		)?.run;
		if (script === undefined) throw new Error('Release workflow has no notes extraction step');
		const result = Bun.spawnSync(['bash', '-e', '-o', 'pipefail', '-c', script], {
			cwd: root,
			env: { ...process.env, RUNNER_TEMP: root, GITHUB_REF_NAME: 'v0.4.0' }
		});
		return { result, notesPath: join(root, 'release-notes.md') };
	}

	test('rejects a release section containing only link definitions', () => {
		const { result } = runExtraction('## [0.4.0]\n\n[0.4.0]: https://example.test/compare\n');
		expect(result.exitCode).not.toBe(0);
		expect(result.stderr.toString()).toContain('section for 0.4.0 is empty');
	});

	test('rejects a heading that shares only the release heading prefix', () => {
		const { result } = runExtraction('## [0.4.0]extra\n\n- Unrelated notes.\n');
		expect(result.exitCode).not.toBe(0);
		expect(result.stderr.toString()).toContain('no section for 0.4.0');
	});

	test('writes only the matching release notes, excluding link definitions', () => {
		const { result, notesPath } = runExtraction(
			'## [0.4.0] - 2026-12-04\n\n- Release notes.\n\n[0.4.0]: https://example.test/compare\n'
		);
		expect(result.exitCode).toBe(0);
		expect(readFileSync(notesPath, 'utf8')).toBe('- Release notes.\n');
	});
});

describe('parseReleaseArguments', () => {
	test('reads the version and flags', () => {
		expect(
			parseReleaseArguments(['0.4.0', '--dry-run', '--push', '--allow-branch', 'release'])
		).toEqual({ version: '0.4.0', dryRun: true, push: true, expectedBranch: 'release' });
		expect(parseReleaseArguments(['0.4.0'])).toEqual({
			version: '0.4.0',
			dryRun: false,
			push: false
		});
	});

	test('rejects a missing version, unknown flag and valueless --allow-branch', () => {
		expect(() => parseReleaseArguments([])).toThrow('Usage');
		expect(() => parseReleaseArguments(['0.4.0', '--force'])).toThrow('Unknown option');
		expect(() => parseReleaseArguments(['0.4.0', '--allow-branch'])).toThrow('branch name');
	});
});

describe('prepareRelease', () => {
	test('creates the release commit, annotated tag, tarball and checksum', async () => {
		const fixture = createFixture();
		const result = await prepareRelease(releaseOptions(fixture));

		expect(result.tag).toBe('v0.3.0');
		expect(result.pushed).toBe(false);
		expect(git(fixture.root, 'log', '-1', '--format=%s').trim()).toBe(
			'chore: release fixture-pkg 0.3.0'
		);
		expect(git(fixture.root, 'cat-file', '-t', 'v0.3.0').trim()).toBe('tag');
		expect(git(fixture.root, 'status', '--porcelain')).toBe('');
		const manifestText = readFileSync(join(fixture.root, 'package.json'), 'utf8');
		expect(JSON.parse(manifestText).version).toBe('0.3.0');
		expect(manifestText).toContain('\t"version": "0.3.0"');
		const changelog = readFileSync(join(fixture.root, 'CHANGELOG.md'), 'utf8');
		expect(changelog).toContain('## [Unreleased]\n\n## [0.3.0] - 2026-12-04');
		expect(existsSync(join(fixture.outDir, 'fixture-pkg-0.3.0.tgz'))).toBe(true);
		expect(
			readFileSync(join(fixture.outDir, 'fixture-pkg-0.3.0.tgz.sha256'), 'utf8')
		).toContain(result.sha256 as string);
	});

	test('pushes only the branch and release tag even when Git follows tags', async () => {
		const fixture = createFixture();
		const remote = join(fixture.base, 'remote.git');
		git(fixture.base, 'init', '-q', '--bare', '-b', 'main', remote);
		git(fixture.root, 'remote', 'add', 'origin', remote);
		git(fixture.root, 'branch', 'side');
		git(fixture.root, 'config', 'push.followTags', 'true');
		git(fixture.root, 'tag', '-a', 'v0.2.0', '-m', 'Previous release');
		const result = await prepareRelease({ ...releaseOptions(fixture), push: true });

		expect(result.pushed).toBe(true);
		expect(git(remote, 'for-each-ref', '--format=%(refname)', 'refs/heads').trim()).toBe(
			'refs/heads/main'
		);
		expect(git(remote, 'tag', '--list').trim()).toBe('v0.3.0');
	});

	test('dry run validates and reports without mutating files or Git state', async () => {
		const fixture = createFixture();
		const before = snapshot(fixture);
		const indexPath = join(fixture.root, '.git', 'index');
		const indexBefore = readFileSync(indexPath);
		const readmePath = join(fixture.root, 'README.md');
		const oldTimestamp = new Date('2000-01-01T00:00:00Z');
		utimesSync(readmePath, oldTimestamp, oldTimestamp);
		const messages: string[] = [];
		const result = await prepareRelease({
			...releaseOptions(fixture),
			dryRun: true,
			log: (message) => messages.push(message)
		});

		expect(result.dryRun).toBe(true);
		expect(result.tarball).toBeUndefined();
		expect(messages.join('\n')).toContain('v0.3.0');
		expect(messages.join('\n')).toContain('- Added a thing.');
		expect(readFileSync(indexPath)).toEqual(indexBefore);
		expect(snapshot(fixture)).toEqual(before);
		expect(readFileSync(readmePath, 'utf8')).toBe('# fixture\n');
		expect(readFileSync(join(fixture.root, 'CHANGELOG.md'), 'utf8')).toBe(CHANGELOG);
		expect(existsSync(fixture.outDir)).toBe(false);
	});

	test('rolls back files and leaves no commit or tag when verification fails', async () => {
		const fixture = createFixture();
		const before = snapshot(fixture);
		const manifestBefore = readFileSync(join(fixture.root, 'package.json'), 'utf8');

		await expect(
			prepareRelease({
				...releaseOptions(fixture),
				runVerify: ['bun', '-e', 'process.exit(3)']
			})
		).rejects.toThrow('verify failed with exit code 3');

		expect(snapshot(fixture)).toEqual(before);
		expect(readFileSync(join(fixture.root, 'package.json'), 'utf8')).toBe(manifestBefore);
		expect(readFileSync(join(fixture.root, 'CHANGELOG.md'), 'utf8')).toBe(CHANGELOG);
		expect(existsSync(fixture.outDir)).toBe(false);
	});

	test('rolls back and skips verification when the format check fails', async () => {
		const fixture = createFixture();
		const before = snapshot(fixture);
		const marker = join(fixture.base, 'verify-ran');

		await expect(
			prepareRelease({
				...releaseOptions(fixture),
				formatCheck: ['bun', '-e', 'process.exit(1)'],
				runVerify: [
					'bun',
					'-e',
					`require('fs').writeFileSync(${JSON.stringify(marker)}, '')`
				]
			})
		).rejects.toThrow('format:check failed');

		expect(existsSync(marker)).toBe(false);
		expect(snapshot(fixture)).toEqual(before);
	});

	test('rejects a version that is not greater than the current version', async () => {
		const fixture = createFixture();
		const before = snapshot(fixture);
		for (const version of ['0.2.0', '0.1.9', '0.2.0-rc.1'])
			await expect(prepareRelease(releaseOptions(fixture, version))).rejects.toThrow(
				'must be greater than'
			);
		await expect(prepareRelease(releaseOptions(fixture, '0.3'))).rejects.toThrow(
			'Invalid release version'
		);
		expect(snapshot(fixture)).toEqual(before);
	});

	test('rejects a missing repository field without mutating anything', async () => {
		const fixture = createFixture({ repository: undefined });
		const before = snapshot(fixture);
		await expect(prepareRelease(releaseOptions(fixture))).rejects.toThrow('"repository"');
		expect(snapshot(fixture)).toEqual(before);
	});

	test('rejects placeholder repository URLs', async () => {
		for (const url of [
			'git+https://github.com/<owner>/<repo>.git',
			'<repository-url>',
			'https://example.com/x/y.git'
		]) {
			const fixture = createFixture({ repository: { type: 'git', url } });
			const before = snapshot(fixture);
			await expect(prepareRelease(releaseOptions(fixture))).rejects.toThrow('"repository"');
			expect(snapshot(fixture)).toEqual(before);
		}
	});

	test.each([
		['a whitespace-only repository string', ' \t\n'],
		['a whitespace-only repository URL', { type: 'git', url: ' \t\n' }],
		[
			'an alternate repository placeholder',
			{ type: 'git', url: 'git+https://github.com/<org>/<repo>.git' }
		]
	])('rejects %s without mutating anything', async (_label, repository) => {
		const fixture = createFixture({ repository });
		const before = snapshot(fixture);
		await expect(prepareRelease(releaseOptions(fixture))).rejects.toThrow('"repository"');
		expect(snapshot(fixture)).toEqual(before);
	});

	test('accepts a GitHub repository URL in string form', async () => {
		const fixture = createFixture({
			repository: 'git+https://github.com/someone/fixture-pkg.git'
		});
		const result = await prepareRelease({ ...releaseOptions(fixture), dryRun: true });
		expect(result.dryRun).toBe(true);
	});

	test('rejects a branch other than main unless allowed', async () => {
		const fixture = createFixture({ branch: 'feature' });
		const before = snapshot(fixture);
		await expect(prepareRelease(releaseOptions(fixture))).rejects.toThrow(
			'current branch is feature'
		);
		expect(snapshot(fixture)).toEqual(before);

		const result = await prepareRelease({
			...releaseOptions(fixture),
			expectedBranch: 'feature'
		});
		expect(result.tag).toBe('v0.3.0');
	});

	test('rejects a dirty working tree', async () => {
		const fixture = createFixture();
		write(fixture.root, 'README.md', '# changed\n');
		const before = snapshot(fixture);
		await expect(prepareRelease(releaseOptions(fixture))).rejects.toThrow('not clean');
		expect(snapshot(fixture)).toEqual(before);
	});

	test('rejects an existing tag', async () => {
		const fixture = createFixture();
		git(fixture.root, 'tag', 'v0.3.0');
		const before = snapshot(fixture);
		await expect(prepareRelease(releaseOptions(fixture))).rejects.toThrow(
			'Tag v0.3.0 already exists'
		);
		expect(snapshot(fixture)).toEqual(before);
	});

	test('rejects an empty Unreleased section without mutating anything', async () => {
		const fixture = createFixture({
			changelog: '# Changelog\n\n## [Unreleased]\n\n## [0.2.0] - 2026-01-01\n\n- Older.\n'
		});
		const before = snapshot(fixture);
		await expect(prepareRelease(releaseOptions(fixture))).rejects.toThrow('no release notes');
		expect(snapshot(fixture)).toEqual(before);
	});

	test('rejects existing release outputs', async () => {
		const fixture = createFixture();
		write(fixture.base, 'out/fixture-pkg-0.3.0.tgz', 'stale');
		const before = snapshot(fixture);
		await expect(prepareRelease(releaseOptions(fixture))).rejects.toThrow('already exists');
		expect(snapshot(fixture)).toEqual(before);
	});

	test('explains how to undo the local commit and tag when packing fails', async () => {
		const fixture = createFixture();
		rmSync(join(fixture.root, 'dist'), { recursive: true, force: true });
		await expect(prepareRelease(releaseOptions(fixture))).rejects.toThrow('git tag -d v0.3.0');
		expect(existsSync(fixture.outDir)).toBe(false);
	});
});
