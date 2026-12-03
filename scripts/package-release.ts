import { createHash } from 'node:crypto';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { dirname, join, posix } from 'node:path';

/**
 * Parsed SemVer 2.0.0 release version without build metadata.
 * Core identifiers above the safe integer range use `bigint`.
 */
export interface ReleaseVersion {
	readonly major: number | bigint;
	readonly minor: number | bigint;
	readonly patch: number | bigint;
	readonly prerelease: readonly string[];
}

const NUMERIC_IDENTIFIER = /^(0|[1-9]\d*)$/;
const PRERELEASE_IDENTIFIER = /^[0-9A-Za-z-]+$/;

function invalidVersion(version: string, reason: string): Error {
	return new Error(`Invalid release version "${version}": ${reason}`);
}

function parseCoreIdentifier(identifier: string): number | bigint {
	const value = Number(identifier);
	return Number.isSafeInteger(value) ? value : BigInt(identifier);
}

/**
 * Parses a SemVer 2.0.0 `MAJOR.MINOR.PATCH[-prerelease]` version. Build metadata is rejected
 * because SemVer precedence ignores it, so two builds could not be told apart.
 *
 * @param version - Version text from `package.json`.
 * @returns The parsed version.
 * @throws Error when the text is not a valid release version.
 * @example
 * parseReleaseVersion('1.0.0-rc.1').prerelease; // ['rc', '1']
 */
export function parseReleaseVersion(version: string): ReleaseVersion {
	if (version.includes('+')) throw invalidVersion(version, 'build metadata is not allowed');
	const dash = version.indexOf('-');
	const core = dash === -1 ? version : version.slice(0, dash);
	const parts = core.split('.');
	if (parts.length !== 3) throw invalidVersion(version, 'expected MAJOR.MINOR.PATCH');
	for (const part of parts)
		if (!NUMERIC_IDENTIFIER.test(part))
			throw invalidVersion(
				version,
				`"${part}" is not a numeric identifier without leading zeros`
			);
	const prerelease: string[] = [];
	if (dash !== -1) {
		const identifiers = version.slice(dash + 1).split('.');
		for (const identifier of identifiers) {
			if (identifier === '') throw invalidVersion(version, 'empty prerelease identifier');
			if (!PRERELEASE_IDENTIFIER.test(identifier))
				throw invalidVersion(version, `invalid prerelease identifier "${identifier}"`);
			if (/^\d+$/.test(identifier) && !NUMERIC_IDENTIFIER.test(identifier))
				throw invalidVersion(
					version,
					`numeric prerelease identifier "${identifier}" has a leading zero`
				);
			prerelease.push(identifier);
		}
	}
	const [major, minor, patch] = parts as [string, string, string];
	return {
		major: parseCoreIdentifier(major),
		minor: parseCoreIdentifier(minor),
		patch: parseCoreIdentifier(patch),
		prerelease
	};
}

/**
 * Compares two release versions by SemVer 2.0.0 section 11 precedence: major, minor and patch
 * numerically; a release outranks any of its prereleases; prerelease identifiers compare left to
 * right, numeric identifiers numerically and below alphanumeric ones, alphanumeric identifiers in
 * ASCII order, and a shorter list ranks lower when all shared identifiers are equal.
 *
 * @param a - First version.
 * @param b - Second version.
 * @returns A negative number when `a` has lower precedence, positive when higher, zero when equal.
 * @throws Never.
 * @example
 * compareReleaseVersions(parseReleaseVersion('1.0.0-rc.1'), parseReleaseVersion('1.0.0')); // -1
 */
export function compareReleaseVersions(a: ReleaseVersion, b: ReleaseVersion): number {
	for (const key of ['major', 'minor', 'patch'] as const) {
		if (a[key] < b[key]) return -1;
		if (a[key] > b[key]) return 1;
	}
	if (a.prerelease.length === 0 || b.prerelease.length === 0) {
		if (a.prerelease.length === b.prerelease.length) return 0;
		return a.prerelease.length === 0 ? 1 : -1;
	}
	const shared = Math.min(a.prerelease.length, b.prerelease.length);
	for (let index = 0; index < shared; index += 1) {
		const left = a.prerelease[index] as string;
		const right = b.prerelease[index] as string;
		if (left === right) continue;
		const leftNumeric = /^\d+$/.test(left);
		const rightNumeric = /^\d+$/.test(right);
		if (leftNumeric && rightNumeric) return BigInt(left) < BigInt(right) ? -1 : 1;
		if (leftNumeric) return -1;
		if (rightNumeric) return 1;
		return left < right ? -1 : 1;
	}
	if (a.prerelease.length === b.prerelease.length) return 0;
	return a.prerelease.length < b.prerelease.length ? -1 : 1;
}

/**
 * Names the tarball `bun pm pack` produces for an unscoped package.
 *
 * @param name - Unscoped package name.
 * @param version - Package version.
 * @returns `${name}-${version}.tgz`.
 * @throws Error when the name is scoped or contains a slash.
 * @example
 * releaseTarballName('web-ml', '0.2.0'); // 'web-ml-0.2.0.tgz'
 */
export function releaseTarballName(name: string, version: string): string {
	if (name.startsWith('@') || name.includes('/'))
		throw new Error(`Unsupported package name "${name}": scoped names are not supported`);
	return `${name}-${version}.tgz`;
}

/** Inputs for {@link checkPackedPackage}. */
export interface PackedPackageInput {
	/** Extracted package directory (the tarball's `package/`). */
	readonly root: string;
	/** Every packed file, POSIX paths relative to `root`. */
	readonly files: readonly string[];
	readonly expectedVersion: string;
	readonly requiredFiles: readonly string[];
	/** Installed dependencies, used to read bundled packages' licence files. */
	readonly nodeModulesDir: string;
}

/** Files that every web-ml package must contain. */
export const WEB_ML_REQUIRED_FILES: readonly string[] = [
	'LICENSE.md',
	'README.md',
	'THIRD-PARTY-NOTICES.md',
	'dist/index.js',
	'dist/index.d.ts',
	'dist/wasm/libsvm.js',
	'dist/wasm/libsvm.wasm',
	'dist/wasm/LIBSVM-COPYRIGHT',
	'user-guide/model-specifications.md'
];

const ALWAYS_INCLUDED = new Set(['package.json', 'README.md', 'LICENSE.md']);
const NOTICES_FILE = 'THIRD-PARTY-NOTICES.md';
const LIBSVM_COPYRIGHT = 'dist/wasm/LIBSVM-COPYRIGHT';
const MODEL_SPECIFICATIONS = 'specification/public-api/model-specifications';
const FORBIDDEN_PREFIXES = [
	'src/',
	'scripts/',
	'test/',
	'tests/',
	'specification/internals/',
	'specification/plans/',
	'specification/requests/',
	'docs/',
	'scratch/',
	'tmp/',
	'.claude/',
	'.github/'
];
const FORBIDDEN_EXTENSIONS = ['.zig', '.c', '.cc', '.cpp', '.h', '.map', '.tgz', '.tsbuildinfo'];
const LICENCE_FILE_NAMES = new Set([
	'license',
	'license.md',
	'license.txt',
	'licence',
	'licence.md',
	'licence.txt',
	'copying'
]);

function normaliseWhitespace(text: string): string {
	return text.replace(/\s+/g, ' ').trim();
}

function stripDotSlash(path: string): string {
	return path.startsWith('./') ? path.slice(2) : path;
}

function isCoveredByFiles(path: string, entries: readonly string[]): boolean {
	return entries.some((raw) => {
		const entry = stripDotSlash(raw).replace(/\/+$/, '');
		return path === entry || path.startsWith(`${entry}/`);
	});
}

function forbiddenReason(path: string): string | null {
	for (const prefix of FORBIDDEN_PREFIXES)
		if (path.startsWith(prefix)) return `forbidden location ${prefix}`;
	if (path.split('/').includes('node_modules')) return 'node_modules path segment';
	const base = path.slice(path.lastIndexOf('/') + 1);
	for (const extension of FORBIDDEN_EXTENSIONS)
		if (base.endsWith(extension)) return `forbidden extension ${extension}`;
	if (base.endsWith('.ts') && !base.endsWith('.d.ts')) return 'TypeScript source file';
	if (base.includes('.test.')) return 'test file';
	if (base === '.DS_Store') return 'operating system metadata';
	if (base.startsWith('.env')) return 'environment file';
	return null;
}

function collectStrings(value: unknown, into: string[]): void {
	if (typeof value === 'string') into.push(value);
	else if (Array.isArray(value)) for (const item of value) collectStrings(item, into);
	else if (typeof value === 'object' && value !== null)
		for (const item of Object.values(value)) collectStrings(item, into);
}

function readJson(path: string): unknown {
	return JSON.parse(readFileSync(path, 'utf8')) as unknown;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function readText(root: string, path: string): string | null {
	const absolute = join(root, path);
	return existsSync(absolute) ? readFileSync(absolute, 'utf8') : null;
}

function isDistModule(path: string): boolean {
	return path.startsWith('dist/') && path.endsWith('.js');
}

/**
 * Finds third-party packages bundled into packed `dist/**\/*.js` files from the
 * `// node_modules/<package>/` origin comments the bundler writes.
 *
 * @param root - Extracted package directory.
 * @param files - Packed file paths relative to `root`.
 * @returns Sorted unique package names.
 * @example
 * findBundledPackages('/tmp/package', ['dist/index.js']); // ['numpy-ts']
 */
export function findBundledPackages(root: string, files: readonly string[]): string[] {
	const names = new Set<string>();
	for (const file of files) {
		if (!isDistModule(file)) continue;
		const text = readText(root, file);
		if (text === null) continue;
		for (const line of text.split('\n')) {
			if (!line.startsWith('// node_modules/')) continue;
			const marker = 'node_modules/';
			const rest = line.slice(line.lastIndexOf(marker) + marker.length).trim();
			const segments = rest.split('/');
			const name = segments[0]?.startsWith('@')
				? segments.slice(0, 2).join('/')
				: segments[0];
			if (name !== undefined && name !== '') names.add(name);
		}
	}
	return [...names].sort();
}

/**
 * Reads the licence text of an installed package.
 *
 * @param nodeModulesDir - Installed dependencies directory.
 * @param name - Package name, optionally scoped.
 * @returns The licence file text, or `null` when no licence file exists.
 * @example
 * readPackageLicence('node_modules', 'idb'); // 'ISC License ...'
 */
export function readPackageLicence(nodeModulesDir: string, name: string): string | null {
	const directory = join(nodeModulesDir, name);
	if (!existsSync(directory)) return null;
	for (const entry of readdirSync(directory).sort())
		if (LICENCE_FILE_NAMES.has(entry.toLowerCase()))
			return readFileSync(join(directory, entry), 'utf8');
	return null;
}

const URL_LITERAL = /new\s+URL\(\s*(["'])([^"'`$\n]+?)\1\s*,\s*import\.meta\.url\s*\)/g;

function checkUrlLiterals(root: string, files: ReadonlySet<string>, problems: string[]): void {
	for (const file of files) {
		if (!isDistModule(file)) continue;
		const text = readText(root, file);
		if (text === null) continue;
		for (const match of text.matchAll(URL_LITERAL)) {
			const target = match[2] ?? '';
			if (!target.endsWith('.js') && !target.endsWith('.wasm')) continue;
			const resolved = posix.normalize(posix.join(dirname(file), target));
			if (!files.has(resolved))
				problems.push(
					`${file}: URL "${target}" does not resolve to a packed file (${resolved})`
				);
		}
	}
}

function exportTargets(
	manifest: Record<string, unknown>,
	modelIds: readonly string[] | null,
	problems: string[]
): string[] {
	const targets: string[] = [];
	for (const field of ['main', 'module', 'types']) {
		const value = manifest[field];
		if (typeof value === 'string') targets.push(value);
	}
	const exportsField = manifest.exports;
	if (isRecord(exportsField)) {
		for (const [subpath, value] of Object.entries(exportsField)) {
			const strings: string[] = [];
			collectStrings(value, strings);
			for (const target of strings) {
				if (!target.startsWith('./')) {
					problems.push(`exports ${subpath}: target "${target}" must start with ./`);
					continue;
				}
				if (!target.includes('*')) {
					targets.push(target);
					continue;
				}
				if (subpath !== './model-specifications/*' || modelIds === null) {
					problems.push(`exports ${subpath}: cannot expand wildcard target "${target}"`);
					continue;
				}
				for (const id of modelIds) targets.push(target.replace('*', id));
			}
		}
	}
	return targets;
}

function readModelCatalogue(
	root: string,
	files: ReadonlySet<string>,
	problems: string[]
): { ids: string[] | null; documentation: string[] } {
	const indexPath = `${MODEL_SPECIFICATIONS}/index.json`;
	if (!files.has(indexPath)) {
		problems.push(`missing model specification index ${indexPath}`);
		return { ids: null, documentation: [] };
	}
	const index = readJson(join(root, indexPath));
	const models = isRecord(index) && Array.isArray(index.models) ? index.models : [];
	const ids: string[] = [];
	const documentation: string[] = [];
	for (const model of models) {
		if (!isRecord(model) || typeof model.id !== 'string') continue;
		ids.push(model.id);
		const modelPath = `${MODEL_SPECIFICATIONS}/models/${model.id}.json`;
		if (!files.has(modelPath)) continue;
		const document = readJson(join(root, modelPath));
		if (isRecord(document) && isRecord(document.documentation))
			for (const path of Object.values(document.documentation))
				if (typeof path === 'string') documentation.push(path);
	}
	return { ids, documentation };
}

function checkNotices(
	input: PackedPackageInput,
	files: ReadonlySet<string>,
	problems: string[]
): void {
	const bundled = findBundledPackages(input.root, input.files);
	const libsvm = files.has(LIBSVM_COPYRIGHT) ? readText(input.root, LIBSVM_COPYRIGHT) : null;
	if (bundled.length === 0 && libsvm === null) return;
	const notices = files.has(NOTICES_FILE) ? readText(input.root, NOTICES_FILE) : null;
	if (notices === null) {
		problems.push(`${NOTICES_FILE} is missing`);
		return;
	}
	const normalisedNotices = normaliseWhitespace(notices);
	for (const name of bundled) {
		const licence = readPackageLicence(input.nodeModulesDir, name);
		if (licence === null) {
			problems.push(`no licence file found for bundled package ${name}`);
			continue;
		}
		const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
		if (!new RegExp(`^## ${escaped}\\s*$`, 'm').test(notices))
			problems.push(
				`${NOTICES_FILE} has no "## ${name}" section for bundled package ${name}`
			);
		if (!normalisedNotices.includes(normaliseWhitespace(licence)))
			problems.push(`${NOTICES_FILE} lacks the licence text of bundled package ${name}`);
	}
	if (libsvm !== null && !normalisedNotices.includes(normaliseWhitespace(libsvm)))
		problems.push(`${NOTICES_FILE} lacks the text of ${LIBSVM_COPYRIGHT}`);
}

/**
 * Checks an extracted package against the allowlist, forbidden content, required files,
 * export targets, relative URLs and bundled-package notices.
 *
 * @param input - Extracted package location, file list and expectations.
 * @returns One string per problem; an empty array means the package passes.
 * @example
 * checkPackedPackage({ root, files, expectedVersion: '0.2.0', requiredFiles: [], nodeModulesDir }); // []
 */
export function checkPackedPackage(input: PackedPackageInput): string[] {
	const problems: string[] = [];
	const files = new Set(input.files);
	let manifest: Record<string, unknown>;
	try {
		const parsed = readJson(join(input.root, 'package.json'));
		if (!isRecord(parsed)) return ['packed package.json is not an object'];
		manifest = parsed;
	} catch (error) {
		return [`packed package.json is unreadable: ${(error as Error).message}`];
	}
	if (manifest.version !== input.expectedVersion)
		problems.push(
			`packed version ${String(manifest.version)} differs from expected ${input.expectedVersion}`
		);

	const entries = Array.isArray(manifest.files)
		? manifest.files.filter((entry): entry is string => typeof entry === 'string')
		: [];
	for (const file of input.files) {
		if (!ALWAYS_INCLUDED.has(file) && !isCoveredByFiles(file, entries))
			problems.push(`${file}: not covered by package.json files`);
		const reason = forbiddenReason(file);
		if (reason !== null) problems.push(`${file}: ${reason}`);
	}

	const catalogue = readModelCatalogue(input.root, files, problems);
	const required = new Set<string>(input.requiredFiles);
	for (const target of exportTargets(manifest, catalogue.ids, problems))
		required.add(stripDotSlash(target));
	for (const path of catalogue.documentation) required.add(path);
	for (const path of [...required].sort())
		if (!files.has(path)) problems.push(`${path}: required file is missing`);

	checkUrlLiterals(input.root, files, problems);
	checkNotices(input, files, problems);
	return problems;
}

/**
 * Hashes a file with SHA-256.
 *
 * @param path - File to hash.
 * @returns Lowercase hex digest.
 * @example
 * await sha256File('releases/web-ml-0.2.0.tgz'); // 'ab12...'
 */
export async function sha256File(path: string): Promise<string> {
	return createHash('sha256')
		.update(await readFile(path))
		.digest('hex');
}

/**
 * Formats one `sha256sum` line.
 *
 * @param hex - Lowercase hex digest.
 * @param fileName - Name of the hashed file.
 * @returns `<hex>  <fileName>\n`.
 * @example
 * formatChecksumLine('ab', 'web-ml-0.2.0.tgz'); // 'ab  web-ml-0.2.0.tgz\n'
 */
export function formatChecksumLine(hex: string, fileName: string): string {
	return `${hex}  ${fileName}\n`;
}
