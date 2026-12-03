import { afterEach, describe, expect, setDefaultTimeout, test } from 'bun:test';
import {
	chmodSync,
	copyFileSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	realpathSync,
	rmSync,
	symlinkSync,
	unlinkSync,
	writeFileSync
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

/*
 * Hermetic tests for scripts/activate-emsdk.sh as the build scripts use it:
 * sourced under `set -euo pipefail` from a fixture checkout, with a PATH of
 * stub `emcc` executables and real core utilities only.
 */

const BASH = existsSync('/bin/bash') ? '/bin/bash' : (Bun.which('bash') ?? '/usr/bin/env bash');
const HELPER_SOURCE = join(import.meta.dir, 'activate-emsdk.sh');
const UTILITIES = ['sed', 'grep', 'dirname', 'mkdir'];
const BANNER = 'emcc (Emscripten gcc/clang-like replacement + linker emulating GNU ld)';
const LOCK = '/sdk/upstream/emscripten/cache/cache.lock';
const DENIED = `PermissionError: [Errno 1] Operation not permitted: '${LOCK}'`;
const INSTALL_LINE =
	'Install and activate the pinned SDK, or set EMSDK to its directory. See CONTRIBUTING.md.';

setDefaultTimeout(30_000);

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

type EmccBehaviour = { version: string } | { stderr: string; exit: number };

function writeEmcc(path: string, behaviour: EmccBehaviour): void {
	const body =
		'version' in behaviour
			? `echo 'emcc: warning: a stderr line before the banner' >&2
echo ${shq(`${BANNER} ${behaviour.version} (abcdef)`)}
exit 0`
			: `printf '%s\\n' ${shq(behaviour.stderr)} >&2
exit ${behaviour.exit}`;
	writeExec(
		path,
		`#!${BASH}
printf '%s\\n' "emcc $* [EMCC_SKIP_SANITY_CHECK=\${EMCC_SKIP_SANITY_CHECK-unset} EM_CACHE=\${EM_CACHE-unset}]" >> "$STUB_LOG"
${body}
`
	);
}

interface Env {
	base: string;
	root: string;
	home: string;
	fakebin: string;
	log: string;
}

function createEnv(options: { pathEmcc?: EmccBehaviour; sdk?: EmccBehaviour | 'no-emcc' }): Env {
	const base = realpathSync(mkdtempSync(join(tmpdir(), 'activate-emsdk-')));
	bases.push(base);
	const root = join(base, 'root');
	const home = join(base, 'home');
	const fakebin = join(base, 'fakebin');
	const log = join(base, 'calls.log');
	for (const dir of [join(root, 'scripts'), home, fakebin]) {
		mkdirSync(dir, { recursive: true });
	}
	copyFileSync(HELPER_SOURCE, join(root, 'scripts', 'activate-emsdk.sh'));
	for (const name of UTILITIES) {
		const found = Bun.which(name);
		if (found === null) {
			throw new Error(`The test needs ${name} on PATH.`);
		}
		symlinkSync(found, join(fakebin, name));
	}
	if (options.pathEmcc !== undefined) {
		writeEmcc(join(fakebin, 'emcc'), options.pathEmcc);
	}
	if (options.sdk !== undefined) {
		const sdk = join(home, 'emsdk');
		const bin = join(sdk, 'upstream', 'emscripten');
		mkdirSync(sdk, { recursive: true });
		// Like the real emsdk_env.sh: talks on stderr and unsets EM_CACHE.
		writeFileSync(
			join(sdk, 'emsdk_env.sh'),
			`echo "Setting up EMSDK environment" >&2
export PATH=${shq(bin)}:"$PATH"
unset EM_CACHE
`
		);
		if (options.sdk !== 'no-emcc') {
			writeEmcc(join(bin, 'emcc'), options.sdk);
		}
	}
	return { base, root, home, fakebin, log };
}

interface Result {
	code: number;
	stdout: string;
	stderr: string;
	calls: string[];
	values: Record<string, string>;
}

/** Sources the helper like scripts/build-svm-wasm.sh does, then prints the resulting state. */
function activate(env: Env, extraEnv: Record<string, string> = {}, expected = '3.1.64'): Result {
	const script = `set -euo pipefail
source scripts/activate-emsdk.sh
activate_pinned_emsdk ${shq(expected)}
printf 'EM_CACHE=%s\\n' "$EM_CACHE"
printf 'EMCC=%s\\n' "$(command -v emcc)"
printf 'SKIP=%s\\n' "\${EMCC_SKIP_SANITY_CHECK-unset}"
`;
	const proc = Bun.spawnSync([BASH, '-c', script], {
		cwd: env.root,
		env: { PATH: env.fakebin, HOME: env.home, STUB_LOG: env.log, ...extraEnv },
		stdout: 'pipe',
		stderr: 'pipe'
	});
	const stdout = proc.stdout.toString();
	const values: Record<string, string> = {};
	for (const line of stdout.split('\n')) {
		const match = /^([A-Z_]+)=(.*)$/.exec(line);
		if (match !== null) {
			values[match[1] ?? ''] = match[2] ?? '';
		}
	}
	const calls = existsSync(env.log)
		? readFileSync(env.log, 'utf8')
				.split('\n')
				.filter((line) => line !== '')
		: [];
	return { code: proc.exitCode, stdout, stderr: proc.stderr.toString(), calls, values };
}

function stderrLines(result: Result): string[] {
	return result.stderr.split('\n').filter((line) => line !== '');
}

describe('activate-emsdk.sh', () => {
	describe('EM_CACHE', () => {
		test('defaults to the checkout .cache/emscripten, created before any emcc run and kept after emsdk_env.sh', () => {
			const env = createEnv({ pathEmcc: { version: '6.0.1' }, sdk: { version: '3.1.64' } });
			const result = activate(env);
			const cache = join(env.root, '.cache', 'emscripten');
			expect(result.code).toBe(0);
			expect(result.values['EM_CACHE']).toBe(cache);
			expect(existsSync(cache)).toBe(true);
			expect(result.calls).toEqual([
				`emcc --version [EMCC_SKIP_SANITY_CHECK=1 EM_CACHE=${cache}]`,
				`emcc --version [EMCC_SKIP_SANITY_CHECK=1 EM_CACHE=${cache}]`
			]);
			expect(result.values['EMCC']).toBe(
				join(env.home, 'emsdk', 'upstream', 'emscripten', 'emcc')
			);
		});

		test('never overrides an EM_CACHE that is already set, and does not create the default', () => {
			const env = createEnv({ pathEmcc: { version: '6.0.1' }, sdk: { version: '3.1.64' } });
			const own = join(env.base, 'own-cache');
			const result = activate(env, { EM_CACHE: own });
			expect(result.code).toBe(0);
			expect(result.values['EM_CACHE']).toBe(own);
			for (const line of result.calls) {
				expect(line).toContain(`EM_CACHE=${own}]`);
			}
			expect(existsSync(join(env.root, '.cache'))).toBe(false);
		});

		test('the version probe skips the sanity check without exporting the skip to the build', () => {
			const env = createEnv({ pathEmcc: { version: '3.1.64' } });
			const result = activate(env);
			expect(result.code).toBe(0);
			expect(result.calls).toHaveLength(1);
			expect(result.calls[0]).toContain('EMCC_SKIP_SANITY_CHECK=1');
			expect(result.values['SKIP']).toBe('unset');
		});

		test.each([
			['a BSD diagnostic', 'mkdir: {path}: Permission denied', true],
			[
				'a GNU diagnostic',
				"mkdir: cannot create directory '{path}': Permission denied",
				true
			],
			['a pathless diagnostic', 'mkdir: Permission denied', false]
		])(
			'reports an uncreatable cache directory with %s',
			(_description, diagnostic, hasPath) => {
				const env = createEnv({ pathEmcc: { version: '3.1.64' } });
				const deniedPath = join(env.root, '.cache');
				const cache = join(deniedPath, 'emscripten');
				const message = diagnostic.replace('{path}', deniedPath);
				const mkdir = join(env.fakebin, 'mkdir');
				unlinkSync(mkdir);
				writeExec(
					mkdir,
					`#!${BASH}
printf '%s\\n' ${shq(message)} >&2
exit 1
`
				);

				const result = activate(env);
				expect(result.code).toBe(1);
				expect(result.calls).toEqual([]);
				const location = hasPath ? deniedPath : 'the path in the error above';
				expect(stderrLines(result)).toEqual([
					`Cannot create the Emscripten cache directory ${cache}:`,
					`    ${message}`,
					`This is probably a sandbox write denial on ${location}, not a missing or wrong SDK.`,
					`emcc needs write access there. Its cache is EM_CACHE=${cache}.`
				]);
			}
		);
	});

	describe('failure reports', () => {
		test('(a) no SDK and no emcc on PATH', () => {
			const env = createEnv({});
			const result = activate(env);
			expect(result.code).toBe(1);
			expect(stderrLines(result)).toEqual([
				`Expected Emscripten 3.1.64; found no SDK at ${env.home}/emsdk and no emcc on PATH.`,
				INSTALL_LINE
			]);
		});

		test('(a) an SDK whose emsdk_env.sh puts no emcc on PATH', () => {
			const env = createEnv({ sdk: 'no-emcc' });
			const result = activate(env);
			expect(result.code).toBe(1);
			expect(stderrLines(result)).toContain(
				`Expected Emscripten 3.1.64; sourced ${env.home}/emsdk/emsdk_env.sh but found no emcc on PATH.`
			);
		});

		test('(b) emcc runs but reports another version, which is shown', () => {
			const env = createEnv({ pathEmcc: { version: '6.0.1' } });
			const result = activate(env);
			expect(result.code).toBe(1);
			expect(stderrLines(result)).toEqual([
				`Expected Emscripten 3.1.64; found ${BANNER} 6.0.1 (abcdef) at ${env.fakebin}/emcc.`,
				`There is no SDK at ${env.home}/emsdk.`,
				INSTALL_LINE
			]);
		});

		test('(c) emcc fails with a write denial: output included and the denied path named', () => {
			const stderr = ['Traceback (most recent call last):', DENIED].join('\n');
			const env = createEnv({ pathEmcc: { stderr, exit: 1 } });
			const result = activate(env);
			expect(result.code).toBe(1);
			expect(stderrLines(result)).toEqual([
				`Expected Emscripten 3.1.64; emcc at ${env.fakebin}/emcc failed to run (exit 1). Its output:`,
				'    Traceback (most recent call last):',
				`    ${DENIED}`,
				`This is probably a sandbox write denial on ${LOCK}, not a missing or wrong SDK.`,
				`emcc needs write access there. Its cache is EM_CACHE=${env.root}/.cache/emscripten.`
			]);
			expect(result.stderr).not.toContain('no emcc on PATH');
		});

		test('(c) the SDK emcc fails after a PATH mismatch: the SDK failure is reported', () => {
			const env = createEnv({
				pathEmcc: { version: '6.0.1' },
				sdk: { stderr: 'OSError: [Errno 30] Read-only file system: "/ro/cache"', exit: 1 }
			});
			const result = activate(env);
			expect(result.code).toBe(1);
			const lines = stderrLines(result);
			expect(lines).toContain(
				`Expected Emscripten 3.1.64; emcc at ${env.home}/emsdk/upstream/emscripten/emcc failed to run (exit 1). Its output:`
			);
			expect(lines).toContain(
				'This is probably a sandbox write denial on /ro/cache, not a missing or wrong SDK.'
			);
		});

		test('(c) any other failure includes the output and the install advice, without a denial line', () => {
			const env = createEnv({
				pathEmcc: { stderr: "ModuleNotFoundError: No module named 'tools'", exit: 1 }
			});
			const result = activate(env);
			expect(result.code).toBe(1);
			expect(stderrLines(result)).toEqual([
				`Expected Emscripten 3.1.64; emcc at ${env.fakebin}/emcc failed to run (exit 1). Its output:`,
				"    ModuleNotFoundError: No module named 'tools'",
				INSTALL_LINE
			]);
		});
	});
});
