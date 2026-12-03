import { catalogue } from './catalogue';
import { datasetIds } from './datasets';
export type Runner = 'quality' | 'robustness' | 'browser' | 'report';
export interface EvaluationOptions {
	profile: 'fast' | 'dissertation';
	seeds: number[];
	models: string[];
	datasets: string[];
	datasetManifests: string[];
	inputs: string[];
	output: string;
	format: 'json' | 'csv' | 'md';
	maxRuntimeMs: number;
	caseTimeoutMs: number;
	teardownMs: number;
	threads: number;
	chromiumPath?: string;
	nativeOnly: boolean;
	help: boolean;
}
export class CliError extends Error {
	readonly exitCode = 2;
}
export function parseCli(
	runner: Runner,
	args: readonly string[],
	now = new Date()
): EvaluationOptions {
	let profile: EvaluationOptions['profile'] = 'fast',
		seed: number | undefined,
		budget: number | undefined,
		output: string | undefined,
		format: EvaluationOptions['format'] = 'md',
		threads = 1,
		chromiumPath: string | undefined,
		nativeOnly = false,
		help = false;
	const models: string[] = [],
		datasets: string[] = [],
		datasetManifests: string[] = [],
		inputs: string[] = [];
	const positive = (value: string, flag: string, allowZero = false) => {
		const n = Number(value);
		if (!/^\d+$/.test(value) || !Number.isSafeInteger(n) || n < (allowZero ? 0 : 1))
			throw new CliError(
				`${flag} requires a ${allowZero ? 'non-negative' : 'positive'} safe integer`
			);
		return n;
	};
	for (let i = 0; i < args.length; i++) {
		const flag = args[i]!;
		if (flag === '--help') {
			help = true;
			continue;
		}
		if (flag === '--native-only' && runner === 'browser') {
			nativeOnly = true;
			continue;
		}
		const allowed =
			runner === 'report'
				? ['--input', '--output', '--format', '--model', '--dataset']
				: [
						'--model',
						'--dataset',
						'--dataset-manifest',
						'--profile',
						'--seed',
						'--output',
						'--format',
						'--max-runtime-ms',
						...(runner === 'quality' || runner === 'browser' ? ['--threads'] : []),
						...(runner === 'browser' ? ['--chromium-path'] : [])
					];
		if (!allowed.includes(flag)) throw new CliError(`Unknown or inapplicable option: ${flag}`);
		const value = args[++i];
		if (!value || value.startsWith('--')) throw new CliError(`${flag} requires a value`);
		switch (flag) {
			case '--model':
				if (
					!catalogue.some((x) => x.id === value) ||
					(value === 'pca-pipeline' && runner !== 'robustness' && runner !== 'report')
				)
					throw new CliError(`Unknown or inapplicable model: ${value}`);
				models.push(value);
				break;
			case '--dataset':
				if (
					!datasetIds.includes(value) &&
					runner !== 'report' &&
					!args.includes('--dataset-manifest')
				)
					throw new CliError(`Unknown dataset: ${value}`);
				datasets.push(value);
				break;
			case '--dataset-manifest':
				datasetManifests.push(value);
				break;
			case '--input':
				inputs.push(value);
				break;
			case '--output':
				output = value;
				break;
			case '--profile':
				if (value !== 'fast' && value !== 'dissertation')
					throw new CliError(`Invalid profile: ${value}`);
				profile = value;
				break;
			case '--format':
				if (value !== 'json' && value !== 'csv' && value !== 'md')
					throw new CliError(`Invalid format: ${value}`);
				format = value;
				break;
			case '--seed':
				seed = positive(value, flag, true);
				if (seed > 0xffffffff) throw new CliError('--seed must fit uint32');
				break;
			case '--max-runtime-ms':
				budget = positive(value, flag);
				break;
			case '--threads':
				threads = positive(value, flag);
				break;
			case '--chromium-path':
				chromiumPath = value;
				break;
		}
	}
	if (runner === 'report' && !inputs.length && !help)
		throw new CliError('At least one --input is required');
	return {
		profile,
		seeds: seed === undefined ? (profile === 'fast' ? [17] : [17, 29, 43]) : [seed],
		models: [...new Set(models)],
		datasets: [...new Set(datasets)],
		datasetManifests,
		inputs,
		output:
			output ??
			`reports/model-evaluation/${runner}-${now.toISOString().replace(/[:.]/g, '-')}`,
		format,
		maxRuntimeMs: budget ?? (profile === 'fast' ? 300000 : 3600000),
		caseTimeoutMs: profile === 'fast' ? 30000 : 120000,
		teardownMs: 5000,
		threads,
		...(chromiumPath ? { chromiumPath } : {}),
		nativeOnly,
		help
	};
}
export const SUMMARY_CSV_COLUMNS = [
	'schema_version',
	'run_id',
	'family',
	'model_id',
	'dataset_id',
	'dataset_sha256',
	'comparability',
	'split_seed',
	'repeat_index',
	'fold_index',
	'implementation',
	'metric',
	'value',
	'status',
	'reason'
] as const;
export function csvCell(value: unknown): string {
	if (value === null || value === undefined) return '';
	const s = String(value);
	return /[",\r\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
}
export function csvRows(rows: readonly Record<string, unknown>[]): string {
	return (
		[
			SUMMARY_CSV_COLUMNS.join(','),
			...rows.map((row) => SUMMARY_CSV_COLUMNS.map((key) => csvCell(row[key])).join(','))
		].join('\n') + '\n'
	);
}
export async function runBoundedProcess(
	command: string[],
	timeoutMs: number,
	signal?: AbortSignal
): Promise<{
	stdout: string;
	stderr: string;
	exitCode: number;
	timedOut: boolean;
	interrupted: boolean;
}> {
	if (!command.length || !Number.isSafeInteger(timeoutMs) || timeoutMs <= 0)
		throw new Error('Invalid process command or timeout');
	if (signal?.aborted)
		return { stdout: '', stderr: '', exitCode: 1, timedOut: false, interrupted: true };
	const child = Bun.spawn(command, { stdout: 'pipe', stderr: 'pipe' });
	let timedOut = false,
		interrupted = false;
	const timer = setTimeout(() => {
		timedOut = true;
		child.kill('SIGKILL');
	}, timeoutMs);
	const abort = () => {
		interrupted = true;
		child.kill('SIGKILL');
	};
	signal?.addEventListener('abort', abort, { once: true });
	try {
		const [stdout, stderr, exitCode] = await Promise.all([
			new Response(child.stdout).text(),
			new Response(child.stderr).text(),
			child.exited
		]);
		return { stdout, stderr, exitCode, timedOut, interrupted };
	} finally {
		clearTimeout(timer);
		signal?.removeEventListener('abort', abort);
		if (child.exitCode === null) {
			child.kill('SIGKILL');
			await child.exited;
		}
	}
}
