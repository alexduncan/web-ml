import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { compareReleaseVersions, parseReleaseVersion, releaseTarballName } from './package-release';
import { type PackReleaseOptions, packRelease, requireCleanTree, run } from './pack-release';

/** Options for {@link prepareRelease}. */
export interface PrepareReleaseOptions {
	/** Repository root; the CLI passes the directory above `scripts/`. */
	readonly root: string;
	/** Version to release, for example `0.4.0` or `0.5.0-rc.1`. */
	readonly version: string;
	/** Validate and report the plan without changing files or Git state. */
	readonly dryRun?: boolean;
	/** Push the branch and the release tag to `origin` after packing. */
	readonly push?: boolean;
	/** Branch the release must be cut from. Default `'main'`. */
	readonly expectedBranch?: string;
	/** Release date as `YYYY-MM-DD`. Default: today in UTC. */
	readonly date?: string;
	/** Formatting check run before `runVerify`. Default `['bun', 'run', 'format:check']`; `null` skips it. */
	readonly formatCheck?: readonly string[] | null;
	/** Verification run after formatting. Default `['bun', 'run', 'verify']`; `null` skips it. */
	readonly runVerify?: readonly string[] | null;
	/** Overrides forwarded to {@link packRelease} (tests only). */
	readonly pack?: Omit<PackReleaseOptions, 'root'>;
	/** Progress sink. Default `console.log`. */
	readonly log?: (message: string) => void;
}

/** Outcome of {@link prepareRelease}. */
export interface PrepareReleaseResult {
	readonly version: string;
	readonly tag: string;
	readonly commitMessage: string;
	/** Release notes that were promoted from `[Unreleased]`. */
	readonly notes: string;
	readonly dryRun: boolean;
	readonly pushed: boolean;
	/** Absent on a dry run. */
	readonly tarball?: string;
	/** Absent on a dry run. */
	readonly checksum?: string;
	/** Absent on a dry run. */
	readonly sha256?: string;
}

const UNRELEASED_HEADING = '## [Unreleased]';
const PLACEHOLDER_PATTERN = /[<>]|example\.com/i;
const DATE_PATTERN = /^\d{4}-\d{2}-\d{2}$/;

function isSectionEnd(line: string): boolean {
	return /^## \[/.test(line) || /^\[[^\]]+\]:\s/.test(line);
}

function hasHeading(lines: readonly string[], heading: string): boolean {
	return lines.some((line) => line === heading || line.startsWith(`${heading} `));
}

function findSection(
	lines: readonly string[],
	heading: string
): { start: number; end: number } | null {
	const start = lines.findIndex((line) => line === heading || line.startsWith(`${heading} `));
	if (start === -1) return null;
	let end = start + 1;
	while (end < lines.length && !isSectionEnd(lines[end] as string)) end += 1;
	return { start, end };
}

function sectionBody(lines: readonly string[], start: number, end: number): string {
	return lines
		.slice(start + 1, end)
		.join('\n')
		.trim();
}

/**
 * Moves the notes under `## [Unreleased]` into a new `## [<version>] - <date>` section and leaves
 * an empty `## [Unreleased]` heading above it.
 *
 * @param markdown - Full `CHANGELOG.md` text.
 * @param version - Version being released.
 * @param date - Release date as `YYYY-MM-DD`.
 * @returns The promoted changelog text.
 * @throws Error when `[Unreleased]` is missing or empty, the version section already exists, or
 * the date is malformed.
 * @example
 * promoteChangelog('## [Unreleased]\n\n- Added x.\n', '0.4.0', '2026-12-04');
 */
export function promoteChangelog(markdown: string, version: string, date: string): string {
	if (!DATE_PATTERN.test(date)) throw new Error(`Invalid release date "${date}": use YYYY-MM-DD`);
	const lines = markdown.split('\n');
	if (hasHeading(lines, `## [${version}]`))
		throw new Error(`CHANGELOG.md already contains a section for ${version}`);
	const section = findSection(lines, UNRELEASED_HEADING);
	if (section === null) throw new Error(`CHANGELOG.md has no "${UNRELEASED_HEADING}" section`);
	const body = sectionBody(lines, section.start, section.end);
	if (body === '')
		throw new Error(`CHANGELOG.md "${UNRELEASED_HEADING}" has no release notes to promote`);
	const rest = lines.slice(section.end);
	const promoted = [
		...lines.slice(0, section.start),
		UNRELEASED_HEADING,
		'',
		`## [${version}] - ${date}`,
		'',
		body,
		...(rest.length > 0 ? [''] : []),
		...rest
	];
	return promoted.join('\n');
}

/**
 * Returns the notes of the `## [<version>]` section of a changelog.
 *
 * @param markdown - Full `CHANGELOG.md` text.
 * @param version - Version whose notes to extract.
 * @returns The trimmed section body, without its heading.
 * @throws Error when the section is missing or empty.
 * @example
 * extractReleaseNotes('## [0.4.0] - 2026-12-04\n\n- Added x.\n', '0.4.0'); // '- Added x.'
 */
export function extractReleaseNotes(markdown: string, version: string): string {
	const lines = markdown.split('\n');
	const section = findSection(lines, `## [${version}]`);
	if (section === null) throw new Error(`CHANGELOG.md has no section for ${version}`);
	const body = sectionBody(lines, section.start, section.end);
	if (body === '') throw new Error(`CHANGELOG.md section for ${version} is empty`);
	return body;
}

function repositoryUrl(manifest: { repository?: unknown }): string {
	const { repository } = manifest;
	if (typeof repository === 'string') return repository;
	if (
		typeof repository === 'object' &&
		repository !== null &&
		typeof (repository as { url?: unknown }).url === 'string'
	)
		return (repository as { url: string }).url;
	return '';
}

async function git(root: string, ...args: string[]): Promise<string> {
	const result = await run(['git', ...args], root);
	if (result.exitCode !== 0)
		throw new Error(`git ${args.join(' ')} failed: ${result.stderr.trim()}`);
	return result.stdout;
}

async function runGate(
	command: readonly string[] | null,
	root: string,
	label: string
): Promise<void> {
	if (command === null) return;
	const result = await run(command, root, true);
	if (result.exitCode !== 0)
		throw new Error(`${label} failed with exit code ${result.exitCode}; nothing was committed`);
}

/**
 * Cuts a release from a clean branch: validates, bumps `package.json`, promotes the changelog,
 * runs formatting and verification, commits, tags, and packs the tarball. Every check runs before
 * any file is written, and a formatting or verification failure restores both edited files so no
 * dirty state, commit, or tag remains. Pushes only the branch and `v<version>` when requested.
 *
 * @param options - Repository root, version and optional overrides.
 * @returns What was (or, for a dry run, would be) released.
 * @throws Error when a pre-flight check, gate, Git command or the pack step fails.
 * @example
 * await prepareRelease({ root: process.cwd(), version: '0.4.0', dryRun: true });
 */
export async function prepareRelease(
	options: PrepareReleaseOptions
): Promise<PrepareReleaseResult> {
	const root = resolve(options.root);
	const dryRun = options.dryRun ?? false;
	const push = options.push ?? false;
	const expectedBranch = options.expectedBranch ?? 'main';
	const date = options.date ?? new Date().toISOString().slice(0, 10);
	const formatCheck =
		options.formatCheck === undefined ? ['bun', 'run', 'format:check'] : options.formatCheck;
	const runVerify =
		options.runVerify === undefined ? ['bun', 'run', 'verify'] : options.runVerify;
	const log = options.log ?? ((message: string) => console.log(message));
	const { version } = options;
	const tag = `v${version}`;

	const packagePath = join(root, 'package.json');
	const changelogPath = join(root, 'CHANGELOG.md');
	const manifestText = readFileSync(packagePath, 'utf8');
	const manifest = JSON.parse(manifestText) as {
		name?: unknown;
		version?: unknown;
		repository?: unknown;
	};
	if (typeof manifest.name !== 'string' || typeof manifest.version !== 'string')
		throw new Error('package.json must define a string name and version');
	const { name, version: currentVersion } = manifest;

	// Pre-flight: every check runs before any file is written.
	const next = parseReleaseVersion(version);
	if (compareReleaseVersions(next, parseReleaseVersion(currentVersion)) <= 0)
		throw new Error(
			`Release version ${version} must be greater than the current version ${currentVersion}`
		);
	const branch = (await git(root, 'branch', '--show-current')).trim();
	if (branch !== expectedBranch)
		throw new Error(
			`Releases are cut from ${expectedBranch}, but the current branch is ${branch === '' ? '(detached HEAD)' : branch}`
		);
	await requireCleanTree(root, 'the working tree is not clean; commit or discard changes first');
	const tagLookup = await run(['git', 'rev-parse', '-q', '--verify', `refs/tags/${tag}`], root);
	if (tagLookup.exitCode === 0) throw new Error(`Tag ${tag} already exists`);
	const repository = repositoryUrl(manifest).trim();
	if (repository === '' || PLACEHOLDER_PATTERN.test(repository))
		throw new Error(
			'package.json "repository" must be set to the real GitHub URL without placeholders'
		);
	const changelog = readFileSync(changelogPath, 'utf8');
	const promoted = promoteChangelog(changelog, version, date);
	const notes = extractReleaseNotes(promoted, version);
	const outDir = options.pack?.outDir ?? join(root, 'releases');
	const tarballName = releaseTarballName(name, version);
	for (const path of [join(outDir, tarballName), join(outDir, `${tarballName}.sha256`)])
		if (existsSync(path)) throw new Error(`${path} already exists`);

	const commitMessage = `chore: release ${name} ${version}`;
	if (dryRun) {
		log(`Dry run: no files or Git state will change.`);
		log(`Would set package.json version ${currentVersion} -> ${version}`);
		log(`Would promote CHANGELOG.md [Unreleased] to [${version}] - ${date}:\n${notes}`);
		log(`Would run: ${(formatCheck ?? ['(skipped)']).join(' ')}`);
		log(`Would run: ${(runVerify ?? ['(skipped)']).join(' ')}`);
		log(`Would commit "${commitMessage}" on ${branch} and tag ${tag}`);
		log(`Would pack ${join(outDir, tarballName)} and ${tarballName}.sha256`);
		if (push) log(`Would push ${branch} and refs/tags/${tag} to origin`);
		return { version, tag, commitMessage, notes, dryRun: true, pushed: false };
	}

	const updatedManifest = manifestText.replace(
		/^(\s*"version":\s*)"[^"]*"/m,
		`$1${JSON.stringify(version)}`
	);
	if (updatedManifest === manifestText)
		throw new Error('Could not update the "version" field in package.json');
	writeFileSync(packagePath, updatedManifest);
	writeFileSync(changelogPath, promoted);
	try {
		await runGate(formatCheck, root, 'format:check');
		await runGate(runVerify, root, 'verify');
	} catch (error) {
		await git(root, 'checkout', 'HEAD', '--', 'package.json', 'CHANGELOG.md');
		throw error;
	}

	await git(root, 'add', 'package.json', 'CHANGELOG.md');
	await git(root, 'commit', '-m', commitMessage);
	await git(root, 'tag', '-a', tag, '-m', `Release ${name} ${version}`);
	log(`Committed "${commitMessage}" and tagged ${tag}`);

	let packed: Awaited<ReturnType<typeof packRelease>>;
	try {
		packed = await packRelease({ root, ...options.pack });
	} catch (error) {
		throw new Error(
			`${(error as Error).message}\nThe release commit and tag ${tag} exist locally and were not pushed. ` +
				`Undo them with "git tag -d ${tag}" and "git reset --hard HEAD~1" before retrying.`
		);
	}
	log(`Packed ${packed.tarball}`);
	log(`SHA-256 ${packed.sha256}`);

	if (push) {
		await git(root, 'push', '--no-follow-tags', 'origin', `refs/heads/${branch}`);
		await git(root, 'push', '--no-follow-tags', 'origin', `refs/tags/${tag}`);
		log(`Pushed ${branch} and ${tag} to origin`);
	}
	return {
		version,
		tag,
		commitMessage,
		notes,
		dryRun: false,
		pushed: push,
		tarball: packed.tarball,
		checksum: packed.checksum,
		sha256: packed.sha256
	};
}

/**
 * Parses CLI arguments for `bun run release <version> [--dry-run] [--push] [--allow-branch <name>]`.
 *
 * @param args - Arguments after the script name.
 * @returns The version and flags.
 * @throws Error when the version is missing, a flag is unknown, or `--allow-branch` has no value.
 * @example
 * parseReleaseArguments(['0.4.0', '--dry-run']); // { version: '0.4.0', dryRun: true, ... }
 */
export function parseReleaseArguments(args: readonly string[]): {
	readonly version: string;
	readonly dryRun: boolean;
	readonly push: boolean;
	readonly expectedBranch?: string;
} {
	let version: string | undefined;
	let dryRun = false;
	let push = false;
	let expectedBranch: string | undefined;
	for (let index = 0; index < args.length; index += 1) {
		const argument = args[index] as string;
		if (argument === '--dry-run') dryRun = true;
		else if (argument === '--push') push = true;
		else if (argument === '--allow-branch') {
			const value = args[index + 1];
			if (value === undefined || value.startsWith('--'))
				throw new Error('--allow-branch requires a branch name');
			expectedBranch = value;
			index += 1;
		} else if (argument.startsWith('--')) throw new Error(`Unknown option ${argument}`);
		else if (version === undefined) version = argument;
		else throw new Error(`Unexpected argument ${argument}`);
	}
	if (version === undefined)
		throw new Error(
			'Usage: bun run release <version> [--dry-run] [--push] [--allow-branch <name>]'
		);
	return { version, dryRun, push, ...(expectedBranch === undefined ? {} : { expectedBranch }) };
}

if (import.meta.main) {
	try {
		const parsed = parseReleaseArguments(process.argv.slice(2));
		await prepareRelease({ root: resolve(import.meta.dir, '..'), ...parsed });
	} catch (error) {
		console.error((error as Error).message);
		process.exit(1);
	}
}
