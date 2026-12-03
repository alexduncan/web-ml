import { afterEach, describe, expect, setDefaultTimeout, test } from 'bun:test';
import { createHash } from 'node:crypto';
import {
	chmodSync,
	copyFileSync,
	existsSync,
	lstatSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	realpathSync,
	rmSync,
	symlinkSync,
	writeFileSync
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

/*
 * Hermetic tests for scripts/check-test-environment.sh. Every case builds a
 * fixture checkout and a fake PATH of stub executables, runs the real script
 * under /bin/bash (Bash 3.2 on macOS) from an unrelated working directory and
 * asserts on stdout, exit status, the stubs' call log and a before/after
 * snapshot of the fixture.
 */

const BASH = existsSync('/bin/bash') ? '/bin/bash' : (Bun.which('bash') ?? '/usr/bin/env bash');
const SCRIPT_SOURCE = join(import.meta.dir, 'check-test-environment.sh');
const ACTIVATE_SOURCE = join(import.meta.dir, 'activate-emsdk.sh');
const REAL_UTILITIES = ['awk', 'sed', 'grep', 'tr', 'head', 'dirname'];
const REAL_TOOL_PATHS: Record<string, string> = {};
for (const name of REAL_UTILITIES) {
	const found = Bun.which(name);
	if (found === null) {
		throw new Error(`The test needs ${name} on PATH.`);
	}
	REAL_TOOL_PATHS[name] = found;
}

const EMCC_BANNER = 'emcc (Emscripten gcc/clang-like replacement + linker emulating GNU ld)';
const PYTHON_NAMES = ['python3', 'venv-python', 'env-python', 'rel-python', 'sdk-python3'];
const REQUIREMENTS = 'scripts/sklearn-reference/requirements.txt';
const VENV_PYTHON_FIX = 'export WEB_ML_SKLEARN_PYTHON="$HOME/.venvs/web-ml-sklearn/bin/python"';

setDefaultTimeout(60_000);

const bases: string[] = [];

afterEach(() => {
	for (const base of bases.splice(0)) {
		rmSync(base, { force: true, recursive: true });
	}
});

function shq(value: string): string {
	return `'${value.replace(/'/g, `'\\''`)}'`;
}

function writeExec(path: string, content: string): void {
	mkdirSync(dirname(path), { recursive: true });
	writeFileSync(path, content);
	chmodSync(path, 0o755);
}

function stub(body: string): string {
	return `#!${BASH}\n${body}\n`;
}

function logLine(name: string, extra = ''): string {
	return `printf '%s\\n' "${name} $* ${extra}" >> "$STUB_LOG"`;
}

interface PythonStubOptions {
	name: string;
	version: string;
	sklearn: string | null;
	pip?: boolean;
}

function writePython(path: string, options: PythonStubOptions): void {
	const sklearn =
		options.sklearn === null
			? 'echo "ModuleNotFoundError: No module named sklearn" >&2; exit 1'
			: `echo ${shq(options.sklearn)}; exit 0`;
	const pip = options.pip
		? `echo "pip 24.2 from /somewhere (python 3.12)"; exit 0`
		: `echo "No module named pip" >&2; exit 1`;
	writeExec(
		path,
		stub(`${logLine(options.name, '[PYTHONDONTWRITEBYTECODE=${PYTHONDONTWRITEBYTECODE-unset} PIP_DISABLE_PIP_VERSION_CHECK=${PIP_DISABLE_PIP_VERSION_CHECK-unset}]')}
case "$1" in
	-c)
		case "$2" in
			*sys.version_info*) echo ${shq(options.version)}; exit 0 ;;
			*"import sklearn"*) ${sklearn} ;;
		esac
		;;
	-m)
		if [ "$2" = pip ]; then
			if [ "$3" = --version ]; then ${pip}; fi
			echo pip-install >> "$STUB_LOG"
			exit 1
		fi
		;;
esac
exit 1`)
	);
}

/** An `emcc` that cannot run: prints `stderr` and exits with `exit`. */
interface EmccFailure {
	stderr: string;
	exit: number;
}

const DENIED_LOCK = '/sdk/upstream/emscripten/cache/cache.lock';
const DENIED_STDERR = [
	'Traceback (most recent call last):',
	'  File "/sdk/upstream/emscripten/tools/cache.py", line 40, in acquire_cache_lock',
	`PermissionError: [Errno 1] Operation not permitted: '${DENIED_LOCK}'`
].join('\n');

function writeEmcc(path: string, version: string, failure?: EmccFailure): void {
	const body =
		failure === undefined
			? `if [ "$1" = --version ]; then echo ${shq(`${EMCC_BANNER} ${version} (abcdef)`)}; exit 0; fi
exit 1`
			: `printf '%s\\n' ${shq(failure.stderr)} >&2
exit ${failure.exit}`;
	writeExec(
		path,
		stub(`${logLine('emcc', '[PYTHONDONTWRITEBYTECODE=${PYTHONDONTWRITEBYTECODE-unset} EMCC_SKIP_SANITY_CHECK=${EMCC_SKIP_SANITY_CHECK-unset} EM_CACHE=${EM_CACHE-unset}]')}
${body}`)
	);
}

/**
 * A fake emsdk checkout: launcher files, an `emcc` and a decoy `python3`. Like
 * the real `emsdk_env.sh`, sourcing it unsets `EM_CACHE`.
 */
function writeSdk(dir: string, options: { env?: boolean; emcc?: EmccFailure } = {}): void {
	mkdirSync(dir, { recursive: true });
	writeFileSync(join(dir, 'emsdk'), '');
	if (options.env !== false) {
		writeFileSync(
			join(dir, 'emsdk_env.sh'),
			`printf '%s\\n' "source emsdk_env.sh sdk=${dir} [PYTHONDONTWRITEBYTECODE=\${PYTHONDONTWRITEBYTECODE-unset}]" >> "$STUB_LOG"
echo "Setting up EMSDK stdout line"
echo "Setting up EMSDK stderr line" >&2
export PATH=${shq(join(dir, 'upstream', 'emscripten'))}:"$PATH"
unset EM_CACHE
`
		);
		writeEmcc(join(dir, 'upstream', 'emscripten', 'emcc'), '3.1.64', options.emcc);
		writePython(join(dir, 'upstream', 'emscripten', 'python3'), {
			name: 'sdk-python3',
			version: '3.99.0',
			sklearn: null
		});
	}
}

interface LockEntry {
	key: string;
	id: string;
	meta: string;
	dir: string;
	installed?: boolean;
}

const LOCK_ENTRIES: LockEntry[] = [
	{
		key: '@types/bun',
		id: '@types/bun@1.4.3',
		meta: '{ "dependencies": { "bun-types": "1.4.3" } }',
		dir: '@types/bun'
	},
	{
		key: 'cpu-cli',
		id: 'cpu-cli@2.0.0',
		meta: '{ "bin": { "os": "bin/os.js", "cpu": "bin/cpu.js" } }',
		dir: 'cpu-cli'
	},
	{
		key: 'eslint',
		id: 'eslint@9.0.0',
		meta: '{ "peerDependencies": { "jiti": "*" }, "optionalPeers": ["jiti"], "bin": { "eslint": "bin/eslint.js" } }',
		dir: 'eslint'
	},
	{
		key: 'eslint/ajv',
		id: 'ajv@6.15.0',
		meta: '{ "dependencies": { "uri-js": "^4.2.2" } }',
		dir: 'eslint/node_modules/ajv'
	},
	{ key: 'os', id: 'os@0.1.2', meta: '{}', dir: 'os' },
	{
		key: 'playwright-core',
		id: 'playwright-core@1.65.1',
		meta: '{ "bin": { "playwright-core": "cli.js" } }',
		dir: 'playwright-core'
	},
	{
		key: 'uses-os',
		id: 'uses-os@1.0.0',
		meta: '{ "dependencies": { "os": "^0.1.2" }, "peerDependencies": { "os": "*" }, "peerDependenciesMeta": { "os": { "optional": true } } }',
		dir: 'uses-os'
	},
	{
		key: 'win-only',
		id: 'win-only@1.0.0',
		meta: '{ "os": "win32" }',
		dir: 'win-only',
		installed: false
	}
];

function lockText(lockfileVersion: number): string {
	const entries = LOCK_ENTRIES.map(
		(entry) => `    "${entry.key}": ["${entry.id}", "", ${entry.meta}, "sha512-AAAA"],`
	).join('\n\n');
	return `{
  "lockfileVersion": ${lockfileVersion},
  "configVersion": 1,
  "workspaces": {
    "": {
      "name": "fixture",
      "devDependencies": {
        "playwright-core": "1.65.1",
      },
    },
  },
  "packages": {
${entries}
  }
}
`;
}

function writeNodeModules(root: string): void {
	for (const entry of LOCK_ENTRIES) {
		if (entry.installed === false) {
			continue;
		}
		const version = entry.id.slice(entry.id.lastIndexOf('@') + 1);
		const dir = join(root, 'node_modules', entry.dir);
		mkdirSync(dir, { recursive: true });
		writeFileSync(
			join(dir, 'package.json'),
			`{\n  "name": "${entry.key}",\n  "version": "${version}"\n}\n`
		);
	}
}

interface PythonConfig {
	version: string;
	sklearn: string | null;
	pip?: boolean;
}

interface EnvOptions {
	os?: 'Darwin' | 'Linux';
	arch?: string;
	clt?: 'ok' | 'missing' | 'incomplete';
	bun?: boolean;
	zig?: string | null;
	pathEmcc?: string | null;
	pathEmccFailure?: EmccFailure;
	python3?: PythonConfig | null;
	python312?: boolean;
	uv?: boolean;
	brew?: boolean;
	git?: boolean;
	porcelain?: string[];
	revParseFails?: boolean;
	bunChromium?: 'executable' | 'missing';
	homeSdk?: boolean;
}

interface Env {
	base: string;
	root: string;
	home: string;
	fakebin: string;
	extra: string;
	log: string;
	chromium: string;
}

function createEnv(options: EnvOptions = {}): Env {
	const base = realpathSync(mkdtempSync(join(tmpdir(), 'check-test-environment-')));
	bases.push(base);
	const root = join(base, 'root');
	const home = join(base, 'home');
	const fakebin = join(base, 'fakebin');
	const extra = join(base, 'extra');
	const log = join(base, 'calls.log');
	for (const dir of [root, home, fakebin, extra]) {
		mkdirSync(dir, { recursive: true });
	}

	const os = options.os ?? 'Darwin';
	const arch = options.arch ?? (os === 'Darwin' ? 'arm64' : 'x86_64');

	// Fixture checkout.
	mkdirSync(join(root, 'scripts', 'sklearn-reference'), { recursive: true });
	copyFileSync(SCRIPT_SOURCE, join(root, 'scripts', 'check-test-environment.sh'));
	copyFileSync(ACTIVATE_SOURCE, join(root, 'scripts', 'activate-emsdk.sh'));
	writeFileSync(join(root, 'scripts', 'zig.version'), '0.17.0\n');
	writeFileSync(join(root, 'scripts', 'emsdk.version'), '3.1.64\n');
	writeFileSync(
		join(root, 'scripts', 'sklearn-reference', 'requirements.txt'),
		'scikit-learn==1.9.1\n'
	);
	writeFileSync(join(root, 'bun.lock'), lockText(1));
	writeNodeModules(root);

	// Real utilities and stubs.
	for (const name of REAL_UTILITIES) {
		symlinkSync(REAL_TOOL_PATHS[name] ?? '', join(fakebin, name));
	}
	writeExec(
		join(fakebin, 'uname'),
		stub(`case "$1" in -m) echo ${shq(arch)} ;; *) echo ${shq(os)} ;; esac`)
	);

	const clt = join(base, 'clt');
	const cltMode = options.clt ?? 'ok';
	if (cltMode === 'ok') {
		writeExec(
			join(clt, 'usr', 'bin', 'git'),
			stub(`printf '%s\\n' "clt-git $*" >> "$STUB_LOG"; exit 1`)
		);
	} else if (cltMode === 'incomplete') {
		mkdirSync(clt, { recursive: true });
	}
	writeExec(
		join(fakebin, 'xcode-select'),
		stub(`${logLine('xcode-select')}
if [ "$1" = -p ]; then
	${cltMode === 'missing' ? 'exit 2' : `echo ${shq(clt)}; exit 0`}
fi
exit 1`)
	);

	const chromium = join(extra, 'chromium-bin');
	writeExec(chromium, stub('exit 0'));
	if (options.bun !== false) {
		const chromiumPath =
			options.bunChromium === 'missing' ? join(extra, 'no-such-chromium') : chromium;
		writeExec(
			join(fakebin, 'bun'),
			stub(`${logLine('bun', '[BUN_RUNTIME_TRANSPILER_CACHE_PATH=${BUN_RUNTIME_TRANSPILER_CACHE_PATH-unset}]')}
case "$1" in
	--version) echo 1.4.3; exit 0 ;;
	--no-install) if [ "$2" = -e ]; then echo ${shq(chromiumPath)}; exit 0; fi ;;
esac
exit 1`)
		);
	}

	const zig = options.zig === undefined ? '0.17.0' : options.zig;
	if (zig !== null) {
		writeExec(
			join(fakebin, 'zig'),
			stub(`if [ "$1" = version ]; then echo ${shq(zig)}; exit 0; fi; exit 1`)
		);
	}

	const pathEmcc = options.pathEmcc === undefined ? '3.1.64' : options.pathEmcc;
	if (pathEmcc !== null) {
		writeEmcc(join(fakebin, 'emcc'), pathEmcc, options.pathEmccFailure);
	}
	if (options.homeSdk === true) {
		writeSdk(join(home, 'emsdk'));
	}

	const python3 =
		options.python3 === undefined
			? { version: '3.12.8', sklearn: '1.9.1', pip: false }
			: options.python3;
	if (python3 !== null) {
		writePython(join(fakebin, 'python3'), { name: 'python3', ...python3 });
	}
	const banned = ['curl', 'sudo', 'pip'];
	if (options.python312 === true) {
		banned.push('python3.12');
	}
	if (options.uv === true) {
		banned.push('uv');
	}
	if (options.brew === true) {
		banned.push('brew');
	}
	for (const name of banned) {
		writeExec(join(fakebin, name), stub(`${logLine(name)}\nexit 1`));
	}

	if (options.git !== false) {
		const lines = options.porcelain ?? [];
		const printLines = lines.length === 0 ? ':' : `printf '%s\\n' ${lines.map(shq).join(' ')}`;
		writeExec(
			join(fakebin, 'git'),
			stub(`${logLine('git')}
case "$*" in
	*rev-parse*--is-inside-work-tree*)
		${options.revParseFails === true ? 'exit 128' : 'echo true; exit 0'}
		;;
	*status*)
		case "$*" in *--no-optional-locks*) ;; *) exit 1 ;; esac
		${printLines}
		exit 0
		;;
esac
exit 1`)
		);
	}

	return { base, root, home, fakebin, extra, log, chromium };
}

interface FileRecord {
	path: string;
	mode: number;
	sha256: string;
}

function snapshot(dirs: string[]): FileRecord[] {
	const records: FileRecord[] = [];
	const walk = (dir: string): void => {
		for (const entry of readdirSync(dir, { withFileTypes: true })) {
			const path = join(dir, entry.name);
			const stat = lstatSync(path);
			if (entry.isDirectory()) {
				records.push({ path, mode: stat.mode, sha256: 'directory' });
				walk(path);
			} else if (entry.isSymbolicLink()) {
				records.push({ path, mode: stat.mode, sha256: 'symlink' });
			} else {
				records.push({
					path,
					mode: stat.mode,
					sha256: createHash('sha256').update(readFileSync(path)).digest('hex')
				});
			}
		}
	};
	for (const dir of dirs) {
		walk(dir);
	}
	return records.sort((a, b) => a.path.localeCompare(b.path));
}

interface Item {
	status: string;
	id: string;
	message: string;
	fixes: string[];
	notes: string[];
}

interface Result {
	code: number;
	stdout: string;
	stderr: string;
	lines: string[];
	items: Item[];
	byId: Record<string, Item>;
	summary: string;
	calls: string[];
}

function parseItems(lines: string[]): Item[] {
	const items: Item[] = [];
	for (const line of lines) {
		const header = /^ {2}(PASS|FAIL|WARN|SKIP) {2}(\S+)\s+(.*)$/.exec(line);
		if (header !== null) {
			items.push({
				status: header[1] ?? '',
				id: header[2] ?? '',
				message: header[3] ?? '',
				fixes: [],
				notes: []
			});
			continue;
		}
		const detail = /^ {8}(fix|note): (.*)$/.exec(line);
		const current = items[items.length - 1];
		if (detail !== null && current !== undefined) {
			(detail[1] === 'fix' ? current.fixes : current.notes).push(detail[2] ?? '');
		}
	}
	return items;
}

function itemOf(result: Result, id: string): Item {
	const item = result.byId[id];
	if (item === undefined) {
		throw new Error(`No ${id} item in the output:\n${result.stdout}`);
	}
	return item;
}

function callsStartingWith(result: Result, name: string): string[] {
	return result.calls.filter((line) => line === name || line.startsWith(`${name} `));
}

/** Runs the copy of the script inside the fixture and checks the invariants every run must keep. */
function runCheck(env: Env, args: string[] = [], extraEnv: Record<string, string> = {}): Result {
	const before = snapshot([env.root, env.home]);
	const proc = Bun.spawnSync(
		[BASH, join(env.root, 'scripts', 'check-test-environment.sh'), ...args],
		{
			cwd: env.home,
			env: { PATH: env.fakebin, HOME: env.home, STUB_LOG: env.log, ...extraEnv },
			stdout: 'pipe',
			stderr: 'pipe'
		}
	);
	const stdout = proc.stdout.toString();
	const stderr = proc.stderr.toString();
	const lines = stdout.split('\n');
	const items = parseItems(lines);
	const byId: Record<string, Item> = {};
	for (const item of items) {
		byId[item.id] = item;
	}
	const calls = existsSync(env.log)
		? readFileSync(env.log, 'utf8')
				.split('\n')
				.filter((line) => line !== '')
		: [];
	const result: Result = {
		code: proc.exitCode,
		stdout,
		stderr,
		lines,
		items,
		byId,
		summary: lines.find((line) => line.startsWith('Summary: ')) ?? '',
		calls
	};

	// Read-only: the fixture root and HOME are unchanged.
	expect(snapshot([env.root, env.home])).toEqual(before);
	if (result.code <= 1) {
		expect(stderr).toBe('');
	}

	// Nothing that installs, downloads or elevates ever runs.
	for (const name of ['curl', 'sudo', 'brew', 'pip', 'uv', 'python3.12']) {
		expect(callsStartingWith(result, name)).toEqual([]);
	}
	for (const forbidden of [
		'pip-install',
		'bun install',
		'bun add',
		'git clone',
		'xcode-select --install'
	]) {
		expect(calls.filter((line) => line.startsWith(forbidden))).toEqual([]);
	}
	for (const line of callsStartingWith(result, 'bun')) {
		expect(line.startsWith('bun --version') || line.startsWith('bun --no-install -e')).toBe(
			true
		);
	}

	// Every Python, emcc and emsdk_env.sh run disables bytecode; every emcc skips its sanity check.
	for (const line of calls) {
		const name = line.split(' ')[0] ?? '';
		if (
			PYTHON_NAMES.includes(name) ||
			name === 'emcc' ||
			line.startsWith('source emsdk_env.sh')
		) {
			expect(line).toContain('PYTHONDONTWRITEBYTECODE=1');
		}
		if (name === 'emcc') {
			expect(line).toContain('EMCC_SKIP_SANITY_CHECK=1');
		}
		if (line.startsWith('bun --no-install -e')) {
			expect(line).toContain('BUN_RUNTIME_TRANSPILER_CACHE_PATH=0');
		}
		if (line.startsWith('git ') && line.includes(' status')) {
			expect(line).toContain('--no-optional-locks');
		}
		if (name === 'python3' && line.includes('-m pip')) {
			expect(line).toContain('PIP_DISABLE_PIP_VERSION_CHECK=1');
		}
	}
	return result;
}

const ITEM_IDS = [
	'xcode-clt',
	'bun',
	'zig',
	'emsdk',
	'node-modules',
	'python',
	'chromium',
	'git-clean'
];

describe('check-test-environment.sh', () => {
	describe('classification', () => {
		test('all present on Darwin arm64: eight PASS lines in order and no fixes', () => {
			const env = createEnv();
			const result = runCheck(env);
			expect(result.code).toBe(0);
			expect(result.items.map((item) => item.id)).toEqual(ITEM_IDS);
			expect(result.items.map((item) => item.status)).toEqual(Array(8).fill('PASS'));
			expect(result.items.flatMap((item) => item.fixes)).toEqual([]);
			expect(result.summary).toBe(
				'Summary: 8 passed, 0 failed, 0 warnings, 0 skipped. Required items: OK.'
			);
			expect(result.lines[0]).toBe('web-ml test environment check');
			expect(result.lines[1]).toBe(`Repository: ${env.root}`);
			const headings = [
				'Required for unit tests (bun run test)',
				'Optional: scikit-learn reference (Layers A, B and D)',
				'Optional: Chromium (Layer D)',
				'Optional: evaluation evidence'
			].map((heading) => result.lines.indexOf(heading));
			expect(headings.every((index) => index > 0)).toBe(true);
			expect([...headings].sort((a, b) => a - b)).toEqual(headings);
			expect(callsStartingWith(result, 'clt-git')).toEqual([]);
		});

		test('Linux: xcode-clt is SKIP "not macOS" and xcode-select never runs', () => {
			const env = createEnv({ os: 'Linux' });
			const result = runCheck(env);
			expect(result.code).toBe(0);
			expect(itemOf(result, 'xcode-clt')).toMatchObject({
				status: 'SKIP',
				message: 'not macOS'
			});
			expect(callsStartingWith(result, 'xcode-select')).toEqual([]);
		});

		test('CLT missing on Darwin fails with the installer fix', () => {
			const result = runCheck(createEnv({ clt: 'missing' }));
			expect(result.code).toBe(1);
			const item = itemOf(result, 'xcode-clt');
			expect(item.status).toBe('FAIL');
			expect(item.message).toBe('Xcode Command Line Tools not installed');
			expect(item.fixes).toEqual(['xcode-select --install']);
		});

		test('CLT incomplete on Darwin fails with the installer fix and the reinstall note', () => {
			const result = runCheck(createEnv({ clt: 'incomplete' }));
			expect(result.code).toBe(1);
			const item = itemOf(result, 'xcode-clt');
			expect(item.status).toBe('FAIL');
			expect(item.message).toContain('are incomplete (no usr/bin/git)');
			expect(item.fixes).toEqual(['xcode-select --install']);
			expect(item.notes).toEqual([
				'If it reports that the tools are already installed, reinstall them from https://developer.apple.com/download/all/.'
			]);
		});

		test('Bun missing fails with the installer fix and skips Chromium', () => {
			const result = runCheck(createEnv({ bun: false }));
			expect(result.code).toBe(1);
			const bun = itemOf(result, 'bun');
			expect(bun.status).toBe('FAIL');
			expect(bun.fixes).toEqual(['curl -fsSL https://bun.com/install | bash']);
			expect(bun.notes).toEqual(['Open a new terminal afterwards.']);
			expect(itemOf(result, 'chromium').status).toBe('SKIP');
		});
	});

	describe('macOS installer-prompt shims', () => {
		const shimmed = (clt: 'missing' | 'incomplete'): Env =>
			createEnv({
				clt,
				pathEmcc: '6.0.1',
				python312: true,
				uv: true,
				brew: true,
				homeSdk: true
			});

		const expectNothingStarted = (result: Result): void => {
			for (const id of ['emsdk', 'python', 'git-clean']) {
				expect(itemOf(result, id)).toMatchObject({
					status: 'SKIP',
					message: 'needs the Xcode Command Line Tools'
				});
			}
			for (const name of [
				'emcc',
				'python3',
				'python3.12',
				'uv',
				'brew',
				'git',
				'clt-git',
				'env-python',
				'sdk-python3'
			]) {
				expect(callsStartingWith(result, name)).toEqual([]);
			}
			expect(result.calls.filter((line) => line.startsWith('source emsdk_env.sh'))).toEqual(
				[]
			);
			expect(result.code).toBe(1);
			expect(
				result.items.filter((item) => item.status === 'FAIL').map((item) => item.id)
			).toEqual(['xcode-clt']);
		};

		for (const clt of ['missing', 'incomplete'] as const) {
			test(`runs no emcc, emsdk file, Python or git when the CLT are ${clt}`, () => {
				expectNothingStarted(runCheck(shimmed(clt)));
			});

			test(`ignores WEB_ML_SKLEARN_PYTHON and EMSDK when the CLT are ${clt}`, () => {
				const env = shimmed(clt);
				const second = join(env.base, 'second-sdk');
				writeSdk(second);
				const configured = join(env.extra, 'env-python');
				writePython(configured, {
					name: 'env-python',
					version: '3.12.8',
					sklearn: '1.9.1'
				});
				const result = runCheck(env, [], {
					EMSDK: second,
					WEB_ML_SKLEARN_PYTHON: configured
				});
				expectNothingStarted(result);
			});
		}

		test('Linux control: the same stubs and SDK make emsdk, python and git-clean run', () => {
			const env = createEnv({
				os: 'Linux',
				pathEmcc: '6.0.1',
				python312: true,
				uv: true,
				brew: true,
				homeSdk: true
			});
			const result = runCheck(env);
			expect(result.code).toBe(0);
			expect(itemOf(result, 'emsdk').status).toBe('PASS');
			expect(callsStartingWith(result, 'emcc').length).toBeGreaterThan(0);
			expect(result.calls.some((line) => line.startsWith('source emsdk_env.sh'))).toBe(true);
			expect(callsStartingWith(result, 'python3').length).toBeGreaterThan(0);
			expect(callsStartingWith(result, 'git').length).toBeGreaterThan(0);
		});
	});

	describe('zig', () => {
		test('an old Zig on Darwin arm64 prints the download and PATH fixes', () => {
			const env = createEnv({ zig: '0.16.0' });
			const result = runCheck(env);
			expect(result.code).toBe(1);
			const item = itemOf(result, 'zig');
			expect(item.status).toBe('FAIL');
			expect(item.message).toBe(`Expected Zig 0.17.0; found 0.16.0 at ${env.fakebin}/zig`);
			expect(item.fixes).toHaveLength(2);
			expect(item.fixes[0]?.startsWith('( cd "$(mktemp -d)" && ')).toBe(true);
			expect(item.fixes[0]?.endsWith(')')).toBe(true);
			expect(item.fixes[0]).toContain('zig-aarch64-macos-0.17.0.tar.xz');
			expect(item.fixes[1]).toBe('export PATH="$HOME/.local/opt/zig-0.17.0:$PATH"');
			expect(item.notes).toEqual(['Add that line to your shell startup file to keep it.']);
		});

		test('Linux x86_64 picks the Linux archive', () => {
			const result = runCheck(createEnv({ os: 'Linux', zig: '0.16.0' }));
			expect(result.code).toBe(1);
			expect(itemOf(result, 'zig').fixes[0]).toContain('zig-x86_64-linux-0.17.0.tar.xz');
		});

		test('no zig on PATH is reported', () => {
			const result = runCheck(createEnv({ zig: null }));
			expect(result.code).toBe(1);
			expect(itemOf(result, 'zig').message).toBe('Expected Zig 0.17.0; zig is not on PATH');
		});

		test('an existing pinned install under $HOME/.local/opt only needs the PATH fix', () => {
			const env = createEnv({ zig: '0.16.0' });
			writeExec(
				join(env.home, '.local', 'opt', 'zig-0.17.0', 'zig'),
				stub('if [ "$1" = version ]; then echo 0.17.0; exit 0; fi; exit 1')
			);
			const result = runCheck(env);
			expect(result.code).toBe(1);
			expect(itemOf(result, 'zig').fixes).toEqual([
				'export PATH="$HOME/.local/opt/zig-0.17.0:$PATH"'
			]);
		});
	});

	describe('emsdk', () => {
		test('activates the SDK when the PATH emcc is another version, and hides emsdk output', () => {
			const env = createEnv({ pathEmcc: '6.0.1', homeSdk: true });
			const result = runCheck(env);
			expect(result.code).toBe(0);
			const item = itemOf(result, 'emsdk');
			expect(item.status).toBe('PASS');
			expect(item.message).toBe(`Emscripten 3.1.64 from ${env.home}/emsdk`);
			expect(item.notes).toEqual([
				`emcc on PATH is 6.0.1 at ${env.fakebin}/emcc; builds switch to ${env.home}/emsdk automatically.`,
				`To use the pinned SDK in this terminal: source "${env.home}/emsdk/emsdk_env.sh"`
			]);
			expect(result.stdout).not.toContain('Setting up EMSDK');
			// The activation PATH change does not reach later items: the decoy python3 never runs.
			expect(callsStartingWith(result, 'sdk-python3')).toEqual([]);
			expect(itemOf(result, 'python').message).toContain(`${env.fakebin}/python3`);
		});

		test('a PATH emcc that already matches is accepted without sourcing the SDK', () => {
			const env = createEnv({ pathEmcc: '3.1.64', homeSdk: true });
			const result = runCheck(env);
			const item = itemOf(result, 'emsdk');
			expect(item.status).toBe('PASS');
			expect(item.message).toBe(`Emscripten 3.1.64 at ${env.fakebin}/emcc`);
			expect(item.notes).toEqual([]);
			expect(result.calls.filter((line) => line.startsWith('source emsdk_env.sh'))).toEqual(
				[]
			);
		});

		test('EMSDK is preferred over $HOME/emsdk', () => {
			const env = createEnv({ pathEmcc: '6.0.1', homeSdk: true });
			const second = join(env.base, 'second-sdk');
			writeSdk(second);
			const result = runCheck(env, [], { EMSDK: second });
			expect(itemOf(result, 'emsdk').message).toBe(`Emscripten 3.1.64 from ${second}`);
			const sourced = result.calls.filter((line) => line.startsWith('source emsdk_env.sh'));
			expect(sourced).toHaveLength(1);
			expect(sourced[0]).toContain(`sdk=${second}`);
		});

		test('no matching SDK fails with the clone, install, activate and source fixes', () => {
			const result = runCheck(createEnv({ pathEmcc: '6.0.1' }));
			expect(result.code).toBe(1);
			const item = itemOf(result, 'emsdk');
			expect(item.status).toBe('FAIL');
			expect(item.message).toBe('Expected Emscripten 3.1.64; found 6.0.1');
			expect(item.fixes).toEqual([
				'git clone https://github.com/emscripten-core/emsdk.git "$HOME/emsdk"',
				'"$HOME/emsdk/emsdk" install 3.1.64',
				'"$HOME/emsdk/emsdk" activate 3.1.64',
				'source "$HOME/emsdk/emsdk_env.sh"'
			]);
		});

		test('no emcc on PATH says so', () => {
			const result = runCheck(createEnv({ pathEmcc: null }));
			expect(itemOf(result, 'emsdk').message).toBe(
				'Expected Emscripten 3.1.64; found no emcc on PATH'
			);
		});

		test('an EMSDK directory with only the launcher skips the clone fix and uses the expanded path', () => {
			const env = createEnv({ pathEmcc: '6.0.1' });
			const sdk = join(env.base, 'half-sdk');
			writeSdk(sdk, { env: false });
			const result = runCheck(env, [], { EMSDK: sdk });
			expect(itemOf(result, 'emsdk').fixes).toEqual([
				`"${sdk}/emsdk" install 3.1.64`,
				`"${sdk}/emsdk" activate 3.1.64`,
				`source "${sdk}/emsdk_env.sh"`
			]);
		});

		test('a wrong version names the emcc that reports it', () => {
			const env = createEnv({ pathEmcc: '6.0.1' });
			const item = itemOf(runCheck(env), 'emsdk');
			expect(item.message).toBe('Expected Emscripten 3.1.64; found 6.0.1');
			expect(item.notes).toEqual([
				`emcc at ${env.fakebin}/emcc reports: ${EMCC_BANNER} 6.0.1 (abcdef)`
			]);
		});

		test('an SDK at another version reports the SDK emcc, not the PATH one', () => {
			const env = createEnv({ pathEmcc: '6.0.1', homeSdk: true });
			writeEmcc(join(env.home, 'emsdk', 'upstream', 'emscripten', 'emcc'), '3.1.50');
			const item = itemOf(runCheck(env), 'emsdk');
			expect(item.message).toBe('Expected Emscripten 3.1.64; found 3.1.50');
			expect(item.notes).toEqual([
				`emcc at ${env.home}/emsdk/upstream/emscripten/emcc reports: ${EMCC_BANNER} 3.1.50 (abcdef)`
			]);
		});

		test('an emcc that fails with a write denial is reported as a sandbox denial, not a missing emcc', () => {
			const env = createEnv({
				pathEmcc: '3.1.64',
				pathEmccFailure: { stderr: DENIED_STDERR, exit: 1 }
			});
			const result = runCheck(env);
			expect(result.code).toBe(1);
			const item = itemOf(result, 'emsdk');
			expect(item.status).toBe('FAIL');
			expect(item.message).toBe(
				`Expected Emscripten 3.1.64; emcc at ${env.fakebin}/emcc failed to run (exit 1)`
			);
			expect(item.message).not.toContain('no emcc on PATH');
			expect(item.notes).toEqual([
				'emcc output:',
				...DENIED_STDERR.split('\n').map((line) => `  ${line}`),
				`This is probably a sandbox write denial on ${DENIED_LOCK}, not a missing or wrong SDK; emcc needs write access there.`
			]);
			expect(item.fixes).toEqual([]);
		});

		test('an SDK emcc that fails is reported with its output after the PATH emcc mismatched', () => {
			const env = createEnv({ pathEmcc: '6.0.1' });
			writeSdk(join(env.home, 'emsdk'), {
				emcc: { stderr: 'bash: /sdk/python3: Permission denied', exit: 126 }
			});
			const item = itemOf(runCheck(env), 'emsdk');
			expect(item.message).toBe(
				`Expected Emscripten 3.1.64; emcc at ${env.home}/emsdk/upstream/emscripten/emcc failed to run (exit 126)`
			);
			expect(item.notes).toEqual([
				'emcc output:',
				'  bash: /sdk/python3: Permission denied',
				'This is probably a sandbox write denial on /sdk/python3, not a missing or wrong SDK; emcc needs write access there.'
			]);
		});

		test('any other emcc failure shows the last ten output lines and the reinstall fixes', () => {
			const lines = Array.from({ length: 12 }, (_, index) => `error line ${index + 1}`);
			const env = createEnv({
				pathEmcc: '3.1.64',
				pathEmccFailure: { stderr: lines.join('\n'), exit: 2 }
			});
			const item = itemOf(runCheck(env), 'emsdk');
			expect(item.message).toBe(
				`Expected Emscripten 3.1.64; emcc at ${env.fakebin}/emcc failed to run (exit 2)`
			);
			expect(item.notes).toEqual([
				'emcc output (last 10 of 12 lines):',
				...lines.slice(2).map((line) => `  ${line}`)
			]);
			expect(item.fixes).toEqual([
				'git clone https://github.com/emscripten-core/emsdk.git "$HOME/emsdk"',
				'"$HOME/emsdk/emsdk" install 3.1.64',
				'"$HOME/emsdk/emsdk" activate 3.1.64',
				'source "$HOME/emsdk/emsdk_env.sh"'
			]);
		});

		test('a failing PATH emcc is noted when the SDK passes', () => {
			const env = createEnv({
				pathEmcc: '3.1.64',
				pathEmccFailure: { stderr: 'boom', exit: 3 },
				homeSdk: true
			});
			const item = itemOf(runCheck(env), 'emsdk');
			expect(item.status).toBe('PASS');
			expect(item.message).toBe(`Emscripten 3.1.64 from ${env.home}/emsdk`);
			expect(item.notes[0]).toBe(
				`emcc on PATH at ${env.fakebin}/emcc failed to run (exit 3); builds switch to ${env.home}/emsdk automatically.`
			);
		});

		test('emcc sees the checkout cache, kept after emsdk_env.sh unsets it, and the check never creates it', () => {
			const env = createEnv({ pathEmcc: '6.0.1', homeSdk: true });
			const result = runCheck(env);
			const emccCalls = callsStartingWith(result, 'emcc');
			expect(emccCalls).toHaveLength(2);
			for (const line of emccCalls) {
				expect(line).toContain(`EM_CACHE=${env.root}/.cache/emscripten]`);
			}
			expect(existsSync(join(env.root, '.cache'))).toBe(false);
		});

		test('an EM_CACHE already set is passed to emcc unchanged', () => {
			const env = createEnv({ pathEmcc: '6.0.1', homeSdk: true });
			const cache = join(env.base, 'own-cache');
			const result = runCheck(env, [], { EM_CACHE: cache });
			for (const line of callsStartingWith(result, 'emcc')) {
				expect(line).toContain(`EM_CACHE=${cache}]`);
			}
			expect(existsSync(cache)).toBe(false);
		});
	});

	describe('node-modules', () => {
		const failing = (env: Env): Item => itemOf(runCheck(env), 'node-modules');

		test('a missing playwright-core is named and fixed with a frozen install', () => {
			const env = createEnv();
			rmSync(join(env.root, 'node_modules', 'playwright-core'), { recursive: true });
			const result = runCheck(env);
			expect(result.code).toBe(1);
			const item = itemOf(result, 'node-modules');
			expect(item.status).toBe('FAIL');
			expect(item.message).toBe(
				'1 of 7 locked packages missing or at another version: playwright-core 1.65.1 (missing)'
			);
			expect(item.fixes).toEqual(['bun install --frozen-lockfile']);
			expect(itemOf(result, 'chromium').status).toBe('SKIP');
		});

		test('a changed version of a scoped package is reported with the found version', () => {
			const env = createEnv();
			writeFileSync(
				join(env.root, 'node_modules', '@types', 'bun', 'package.json'),
				'{ "name": "@types/bun", "version": "1.4.2" }\n'
			);
			expect(failing(env).message).toContain('@types/bun 1.4.3 (found 1.4.2)');
		});

		test('nested installs are mapped through node_modules segments', () => {
			const env = createEnv();
			expect(failing(env)).toMatchObject({
				status: 'PASS',
				message: '7 locked packages installed'
			});
			rmSync(join(env.root, 'node_modules', 'eslint', 'node_modules', 'ajv'), {
				recursive: true
			});
			expect(failing(env).message).toContain('eslint/ajv 6.15.0 (missing)');
		});

		test('entries with platform metadata are never reported', () => {
			const env = createEnv();
			expect(existsSync(join(env.root, 'node_modules', 'win-only'))).toBe(false);
			expect(failing(env).status).toBe('PASS');
		});

		test('a dependency, key or bin command named os or cpu does not hide an entry', () => {
			const env = createEnv();
			rmSync(join(env.root, 'node_modules', 'uses-os'), { recursive: true });
			expect(failing(env).message).toContain('uses-os 1.0.0 (missing)');
			writeNodeModules(env.root);
			rmSync(join(env.root, 'node_modules', 'os'), { recursive: true });
			expect(failing(env).message).toContain('os 0.1.2 (missing)');
			writeNodeModules(env.root);
			rmSync(join(env.root, 'node_modules', 'cpu-cli'), { recursive: true });
			expect(failing(env).message).toContain('cpu-cli 2.0.0 (missing)');
		});

		test('more than five problems are truncated', () => {
			const env = createEnv();
			rmSync(join(env.root, 'node_modules'), { recursive: true });
			mkdirSync(join(env.root, 'node_modules'));
			const message = failing(env).message;
			expect(message).toContain('7 of 7 locked packages missing');
			expect(message.endsWith(', …')).toBe(true);
		});

		test('a missing node_modules directory has its own message', () => {
			const env = createEnv();
			rmSync(join(env.root, 'node_modules'), { recursive: true });
			const item = failing(env);
			expect(item.status).toBe('FAIL');
			expect(item.message).toBe('node_modules not found');
			expect(item.fixes).toEqual(['bun install --frozen-lockfile']);
		});

		test('a missing bun.lock is restored from Git', () => {
			const env = createEnv();
			rmSync(join(env.root, 'bun.lock'));
			const item = failing(env);
			expect(item.message).toBe('bun.lock not found');
			expect(item.fixes).toEqual(['git restore bun.lock']);
		});

		test('an unsupported lockfileVersion is skipped and does not fail the run', () => {
			const env = createEnv();
			writeFileSync(join(env.root, 'bun.lock'), lockText(2));
			const result = runCheck(env);
			expect(result.code).toBe(0);
			const item = itemOf(result, 'node-modules');
			expect(item.status).toBe('SKIP');
			expect(item.message).toBe('unsupported bun.lock layout (lockfileVersion 2)');
			expect(item.notes).toEqual([
				'Run bun install --frozen-lockfile to be sure dependencies are current.'
			]);
		});
	});

	describe('python', () => {
		const wrongPython = { version: '3.15.0', sklearn: null };

		test('an unsupported python3 warns, and fails under --strict', () => {
			const env = createEnv({ python3: wrongPython });
			const result = runCheck(env);
			expect(result.code).toBe(0);
			const item = itemOf(result, 'python');
			expect(item.status).toBe('WARN');
			expect(item.message).toBe(
				`python3 is Python 3.15.0 at ${env.fakebin}/python3; Layers A, B and D need Python 3.12`
			);
			const strict = runCheck(env, ['--strict']);
			expect(strict.code).toBe(1);
			expect(itemOf(strict, 'python').status).toBe('FAIL');
			expect(strict.summary.endsWith('All items: FAILED.')).toBe(true);
		});

		test('--strict on a healthy environment ends with All items: OK', () => {
			const result = runCheck(createEnv(), ['--strict']);
			expect(result.code).toBe(0);
			expect(result.summary).toBe(
				'Summary: 8 passed, 0 failed, 0 warnings, 0 skipped. All items: OK.'
			);
		});

		test('creation fixes use uv when available', () => {
			const result = runCheck(createEnv({ python3: wrongPython, uv: true, python312: true }));
			const fixes = itemOf(result, 'python').fixes;
			expect(fixes[0]).toBe('uv venv --python 3.12 "$HOME/.venvs/web-ml-sklearn"');
			expect(fixes[fixes.length - 1]).toBe(VENV_PYTHON_FIX);
		});

		test('creation fixes use python3.12 without uv', () => {
			const result = runCheck(createEnv({ python3: wrongPython, python312: true }));
			const fixes = itemOf(result, 'python').fixes;
			expect(fixes[0]).toBe('python3.12 -m venv "$HOME/.venvs/web-ml-sklearn"');
			expect(fixes[fixes.length - 1]).toBe(VENV_PYTHON_FIX);
		});

		test('creation fixes install python@3.12 with Homebrew on macOS only', () => {
			const mac = runCheck(createEnv({ python3: wrongPython, brew: true }));
			expect(itemOf(mac, 'python').fixes[0]).toBe('brew install python@3.12');
			const linux = runCheck(createEnv({ os: 'Linux', python3: wrongPython, brew: true }));
			expect(itemOf(linux, 'python').fixes[0]).toBe(
				'python3.12 -m venv "$HOME/.venvs/web-ml-sklearn"'
			);
			expect(itemOf(linux, 'python').notes).toEqual([
				"Install Python 3.12 with your system's package manager."
			]);
		});

		test('no fix ever installs packages through an unset python3', () => {
			for (const options of [
				{ python3: wrongPython },
				{ python3: { version: '3.12.8', sklearn: null, pip: true } },
				{ python3: null }
			]) {
				const result = runCheck(createEnv({ ...options, python312: true }));
				const fixes = itemOf(result, 'python').fixes;
				expect(fixes.length).toBeGreaterThan(0);
				for (const fix of fixes) {
					expect(fix).not.toMatch(/^"?python3"? -m pip/);
					expect(fix).not.toMatch(/^pip /);
				}
			}
		});

		test('WEB_ML_SKLEARN_PYTHON with the pinned scikit-learn passes without touching python3', () => {
			const env = createEnv({ python3: wrongPython, python312: true });
			const configured = join(env.extra, 'env-python');
			writePython(configured, { name: 'env-python', version: '3.12.8', sklearn: '1.9.1' });
			const result = runCheck(env, [], { WEB_ML_SKLEARN_PYTHON: configured });
			const item = itemOf(result, 'python');
			expect(item.status).toBe('PASS');
			expect(item.message).toBe(`Python 3.12.8 with scikit-learn 1.9.1 at ${configured}`);
			expect(item.notes).toEqual([]);
			expect(callsStartingWith(result, 'python3')).toEqual([]);
			expect(callsStartingWith(result, 'env-python').length).toBe(2);
		});

		test('an unset variable passing with python3 adds the unset note', () => {
			const result = runCheck(createEnv());
			expect(itemOf(result, 'python').notes).toEqual([
				'WEB_ML_SKLEARN_PYTHON is unset; the runners use python3.'
			]);
		});

		test('a stale scikit-learn is fixed with pip when pip is available', () => {
			const env = createEnv();
			const configured = join(env.extra, 'env-python');
			writePython(configured, {
				name: 'env-python',
				version: '3.12.8',
				sklearn: '1.8.0',
				pip: true
			});
			const result = runCheck(env, [], { WEB_ML_SKLEARN_PYTHON: configured });
			const item = itemOf(result, 'python');
			expect(item.status).toBe('WARN');
			expect(item.message).toBe(
				`WEB_ML_SKLEARN_PYTHON has scikit-learn 1.8.0; expected 1.9.1`
			);
			expect(item.fixes).toEqual([`"${configured}" -m pip install -r ${REQUIREMENTS}`]);
			const pipProbe = result.calls.filter((line) =>
				line.startsWith('env-python -m pip --version')
			);
			expect(pipProbe).toHaveLength(1);
			expect(pipProbe[0]).toContain('PIP_DISABLE_PIP_VERSION_CHECK=1');
		});

		test('a stale scikit-learn without pip is fixed with uv, which is only looked up', () => {
			const env = createEnv({ uv: true, python312: true });
			const configured = join(env.extra, 'env-python');
			writePython(configured, { name: 'env-python', version: '3.12.8', sklearn: '1.8.0' });
			const result = runCheck(env, [], { WEB_ML_SKLEARN_PYTHON: configured });
			expect(itemOf(result, 'python').fixes).toEqual([
				`uv pip install --python "${configured}" -r ${REQUIREMENTS}`
			]);
			expect(callsStartingWith(result, 'uv')).toEqual([]);
		});

		test('a stale scikit-learn with neither pip nor uv gets the creation sequence', () => {
			const env = createEnv({ python312: true });
			const configured = join(env.extra, 'env-python');
			writePython(configured, { name: 'env-python', version: '3.12.8', sklearn: '1.8.0' });
			const result = runCheck(env, [], { WEB_ML_SKLEARN_PYTHON: configured });
			const item = itemOf(result, 'python');
			expect(item.message).toBe(
				'WEB_ML_SKLEARN_PYTHON has scikit-learn 1.8.0; expected 1.9.1'
			);
			expect(item.fixes[0]).toBe('python3.12 -m venv "$HOME/.venvs/web-ml-sklearn"');
			expect(item.fixes[item.fixes.length - 1]).toBe(VENV_PYTHON_FIX);
		});

		test('a nonexistent path is not found and a command is rejected', () => {
			const env = createEnv();
			const missing = runCheck(env, [], { WEB_ML_SKLEARN_PYTHON: '/no/such/python' });
			expect(itemOf(missing, 'python')).toMatchObject({
				status: 'WARN',
				message: '/no/such/python not found'
			});
			const command = runCheck(env, [], { WEB_ML_SKLEARN_PYTHON: 'uv run python' });
			expect(itemOf(command, 'python').message).toBe(
				'WEB_ML_SKLEARN_PYTHON must be the path to a Python executable, not a command'
			);
			const empty = runCheck(env, [], { WEB_ML_SKLEARN_PYTHON: '' });
			expect(itemOf(empty, 'python').message).toContain('not a command');
		});

		test('a working $HOME/.venvs environment is suggested through the export alone', () => {
			const env = createEnv({ python3: wrongPython, uv: true, python312: true });
			writePython(join(env.home, '.venvs', 'web-ml-sklearn', 'bin', 'python'), {
				name: 'venv-python',
				version: '3.12.8',
				sklearn: '1.9.1'
			});
			const result = runCheck(env);
			expect(itemOf(result, 'python').fixes).toEqual([VENV_PYTHON_FIX]);
			expect(callsStartingWith(result, 'venv-python').length).toBe(2);
		});

		test('a relative WEB_ML_SKLEARN_PYTHON is resolved against the repository root', () => {
			const env = createEnv({ python3: wrongPython });
			writePython(join(env.root, 'venv', 'bin', 'python'), {
				name: 'rel-python',
				version: '3.12.8',
				sklearn: '1.9.1'
			});
			const result = runCheck(env, [], { WEB_ML_SKLEARN_PYTHON: 'venv/bin/python' });
			expect(itemOf(result, 'python').status).toBe('PASS');
		});
	});

	describe('chromium', () => {
		test('WEB_ML_CHROMIUM_PATH naming an executable passes without asking Bun', () => {
			const env = createEnv();
			const result = runCheck(env, [], { WEB_ML_CHROMIUM_PATH: env.chromium });
			expect(itemOf(result, 'chromium')).toMatchObject({
				status: 'PASS',
				message: `Chromium at ${env.chromium} (WEB_ML_CHROMIUM_PATH)`
			});
			expect(result.calls.filter((line) => line.startsWith('bun --no-install'))).toEqual([]);
		});

		test('WEB_ML_CHROMIUM_PATH naming a missing file warns', () => {
			const env = createEnv();
			const missing = join(env.extra, 'missing');
			const result = runCheck(env, [], { WEB_ML_CHROMIUM_PATH: missing });
			const item = itemOf(result, 'chromium');
			expect(item.status).toBe('WARN');
			expect(item.message).toBe(
				`WEB_ML_CHROMIUM_PATH is set but ${missing} is not an executable file`
			);
			expect(item.fixes).toEqual(['unset WEB_ML_CHROMIUM_PATH']);
			expect(result.code).toBe(0);
		});

		test('an empty WEB_ML_CHROMIUM_PATH is set, so it warns like the runners fail', () => {
			const env = createEnv();
			const result = runCheck(env, [], { WEB_ML_CHROMIUM_PATH: '' });
			const item = itemOf(result, 'chromium');
			expect(item.status).toBe('WARN');
			expect(item.message).toBe('WEB_ML_CHROMIUM_PATH is set but  is not an executable file');
			expect(item.fixes).toEqual(['unset WEB_ML_CHROMIUM_PATH']);
			expect(result.code).toBe(0);
			expect(result.calls.filter((line) => line.startsWith('bun --no-install -e'))).toEqual(
				[]
			);
		});

		test('the playwright-core path is used when the variable is unset', () => {
			const env = createEnv();
			const result = runCheck(env);
			expect(itemOf(result, 'chromium')).toMatchObject({
				status: 'PASS',
				message: `Chromium for playwright-core 1.65.1 at ${env.chromium}`
			});
			expect(
				result.calls.filter((line) => line.startsWith('bun --no-install -e'))
			).toHaveLength(1);
		});

		test('a Chromium that is not installed warns with the install fix', () => {
			const result = runCheck(createEnv({ bunChromium: 'missing' }));
			const item = itemOf(result, 'chromium');
			expect(item.status).toBe('WARN');
			expect(item.message).toBe('Chromium for playwright-core 1.65.1 not installed');
			expect(item.fixes).toEqual(['bunx playwright-core install chromium']);
			expect(result.code).toBe(0);
		});

		test('without playwright-core the item is skipped', () => {
			const env = createEnv();
			rmSync(join(env.root, 'node_modules', 'playwright-core'), { recursive: true });
			const result = runCheck(env);
			expect(itemOf(result, 'chromium')).toMatchObject({
				status: 'SKIP',
				message: 'needs Bun and playwright-core (see node-modules)'
			});
		});
	});

	describe('git-clean', () => {
		test('a clean tree passes and only ever runs status with --no-optional-locks', () => {
			const result = runCheck(createEnv());
			expect(itemOf(result, 'git-clean')).toMatchObject({
				status: 'PASS',
				message: 'working tree clean'
			});
			const status = result.calls.filter(
				(line) => line.startsWith('git ') && line.includes(' status')
			);
			expect(status).toHaveLength(1);
			expect(status[0]).toContain('--no-optional-locks');
		});

		test('dirty paths warn with quoted notes and do not fail the run', () => {
			const result = runCheck(
				createEnv({ porcelain: [' M README.md', '?? .venv-sklearn/'] })
			);
			expect(result.code).toBe(0);
			const item = itemOf(result, 'git-clean');
			expect(item.status).toBe('WARN');
			expect(item.message).toBe(
				'2 uncommitted or untracked paths; evaluation manifests will record dirty: true'
			);
			expect(item.notes.slice(0, 2)).toEqual([' M README.md', '?? .venv-sklearn/']);
			expect(item.fixes).toEqual(['git status']);
		});

		test('more than five dirty paths are truncated', () => {
			const lines = ['a', 'b', 'c', 'd', 'e', 'f', 'g'].map((name) => `?? ${name}`);
			const item = itemOf(runCheck(createEnv({ porcelain: lines })), 'git-clean');
			expect(item.notes.slice(0, 6)).toEqual([...lines.slice(0, 5), '…']);
		});

		test('a directory that is not a work tree warns', () => {
			const result = runCheck(createEnv({ revParseFails: true }));
			expect(result.code).toBe(0);
			expect(itemOf(result, 'git-clean')).toMatchObject({
				status: 'WARN',
				message: 'not a Git checkout; evaluation manifests will record dirty: unknown'
			});
		});

		test('a missing git warns on Linux', () => {
			const result = runCheck(createEnv({ os: 'Linux', git: false }));
			expect(result.code).toBe(0);
			expect(itemOf(result, 'git-clean').message).toBe(
				'git not found; evaluation manifests will record dirty: unknown'
			);
		});
	});

	describe('arguments, shell and working directory', () => {
		test('an unknown option exits 2 with usage on stderr and runs no probe', () => {
			const env = createEnv();
			const result = runCheck(env, ['--bogus']);
			expect(result.code).toBe(2);
			expect(result.stdout).toBe('');
			expect(result.stderr).toContain('Unknown option: --bogus');
			expect(result.stderr).toContain('Usage:');
			expect(result.items).toEqual([]);
			expect(existsSync(env.log)).toBe(false);
		});

		test('--help exits 0 with usage on stdout and runs no probe', () => {
			const env = createEnv();
			const result = runCheck(env, ['--help']);
			expect(result.code).toBe(0);
			expect(result.stdout).toContain(
				'Usage: bash scripts/check-test-environment.sh [--strict] [--help]'
			);
			expect(existsSync(env.log)).toBe(false);
		});

		test('runs under the platform Bash from another directory and reads the fixture pins', () => {
			const env = createEnv();
			const result = runCheck(env);
			expect(result.stderr).toBe('');
			expect(result.lines[1]).toBe(`Repository: ${env.root}`);
			writeFileSync(join(env.root, 'scripts', 'emsdk.version'), '3.1.65\n');
			const changed = runCheck(env);
			expect(itemOf(changed, 'emsdk').status).toBe('FAIL');
			expect(itemOf(changed, 'emsdk').message).toBe(
				'Expected Emscripten 3.1.65; found 3.1.64'
			);
		});
	});
});
