import { catalogue, qualityOptions, type CatalogueEntry } from './catalogue';
import { parseCli, csvRows, CliError, type EvaluationOptions } from './cli';
import {
	canonicalJson,
	collectRunManifest,
	nonQualityResultFields,
	datasetHash,
	validateDataset,
	sha256Canonical,
	type Label,
	type MaterialisedDataset
} from './manifest';
import type { TrainingRequest } from '../../src/training/types';

type Operation =
	| 'fit'
	| 'empty'
	| 'train-nan'
	| 'train-infinity'
	| 'target-nan'
	| 'invalid-option'
	| 'invalid-request'
	| 'predict-width'
	| 'predict-nan'
	| 'predict-infinity'
	| 'single-class'
	| 'negative-counts'
	| 'unfitted'
	| 'persistence'
	| 'pre-aborted'
	| 'active-cancel'
	| 'unsupported'
	| 'nb-zero-json'
	| 'gaussian-offset';
interface Scenario {
	id: string;
	model_id: string;
	seed: number;
	task: CatalogueEntry['task'];
	dataset: MaterialisedDataset;
	query: number[][];
	options: Record<string, unknown>;
	operation: Operation;
	expected: 'resolve' | 'reject' | 'unsupported';
	expected_code: string | null;
	known_discrepancy: boolean;
	reason: string | null;
	specification_refs: string[];
	stimulus: {
		target: string;
		operation: string;
		offset: number | null;
		value: unknown;
	} | null;
}
interface Observation {
	outcome: 'resolve' | 'reject';
	contract_ok?: boolean;
	code: string | null;
	message: string;
	details: Record<string, unknown>;
}
interface RobustRecord extends ReturnType<typeof nonQualityResultFields> {
	schema_version: 1;
	run_id: string;
	id: string;
	model_id: string;
	family: 'robustness';
	dataset_id: string;
	dataset_sha256: string;
	case_sha256: string;
	input_sha256: string;
	design_sha256: string;
	seed: number;
	status: 'pass' | 'fail' | 'unsupported' | 'error';
	reason: string | null;
	diagnostics: {
		code: string;
		severity: 'info' | 'fail' | 'error';
		message: string;
		expected: string | null;
		observed: string | null;
		specification_ref: string | null;
		known_discrepancy: boolean;
	}[];
	expected: string;
	observed: string;
	predictions_ref: string | null;
}
type Tensor = { data: ArrayLike<number>; shape: readonly number[] };
type Model = {
	predict(x: number[][]): Tensor | readonly Label[];
	transform?(x: number[][]): Tensor;
	classes_?: readonly Label[];
	var_?: Tensor | null;
	toJSON?(): unknown;
	dispose?(): void;
	constructor: { fromJSON?(state: unknown): Model | Promise<Model> };
};
type Adapter = (scenario: Scenario, timeoutMs: number, signal: AbortSignal) => Promise<Observation>;
export interface RobustnessOptions extends Partial<EvaluationOptions> {
	profile: 'fast' | 'dissertation';
	outputDir?: string;
}

function dataset(
	entry: CatalogueEntry,
	n: number,
	p: number,
	mode: string,
	labels: Label[]
): MaterialisedDataset {
	const classification = entry.task === 'classification' || entry.id === 'pca-pipeline';
	const unsupervised = entry.task === 'clustering' || entry.task === 'dimensionality-reduction';
	const features = new Float64Array(n * p),
		targets: Label[] = [];
	for (let i = 0; i < n; i++) {
		const code = mode === 'imbalance' ? Number(i >= Math.floor(n * 0.9)) : i % labels.length;
		for (let j = 0; j < p; j++) {
			let value = Math.sin((i + 1) * (j + 1) * 0.37) + i * 0.03 + j * 0.02;
			if (mode === 'duplicates' && i % 2) value = features[(i - 1) * p + j]!;
			if (mode === 'constant' && j > 0) value = 1;
			if (mode === 'collinear' && j > 0) value = features[i * p]! * (j + 1);
			if (mode === 'magnitudes') value *= j % 2 ? 1e4 : 1e-4;
			if (mode === 'boundary') value *= 1e-12;
			if (mode === 'offset') value += 1e12;
			if (entry.id === 'multinomial-nb' || entry.id === 'bernoulli-nb')
				value = Math.abs(value);
			features[i * p + j] = value;
		}
		if (!unsupervised) targets.push(classification ? labels[code]! : 1 + 2 * features[i * p]!);
	}
	const base: MaterialisedDataset = {
		schema_version: 1,
		dataset_id: `robustness-${entry.id}-${n}-${p}-${mode}-${sha256Canonical(labels).slice(0, 12)}`,
		task_type: classification
			? 'classification'
			: unsupervised
				? (entry.task as 'clustering' | 'dimensionality-reduction')
				: 'regression',
		sha256: '',
		n_samples: n,
		n_features: p,
		target_count: unsupervised ? 0 : 1,
		feature_names: Array.from({ length: p }, (_, i) => `x${i}`),
		target_name: 'target',
		class_labels: classification ? labels : null,
		x: Array.from(features),
		y: unsupervised ? null : targets,
		subgroup_attribute: null,
		provenance: {
			source: 'deterministic robustness generator',
			license: 'CC0-1.0',
			generator_seed: null,
			notes: `sin((row+1)*(column+1)*0.37)+0.03*row+0.02*column; mode=${mode}`,
			limitations: 'Synthetic contract stress only.'
		}
	};
	return { ...base, sha256: datasetHash(base) };
}
function optionsFor(entry: CatalogueEntry): Record<string, unknown> {
	if (entry.id === 'pca-pipeline')
		return {
			pcaOptions: { nComponents: 1 },
			estimator: { algorithm: 'decision-tree-classifier', options: { maxDepth: 2 } }
		};
	const options = { ...qualityOptions(entry.id, 30).web };
	if (entry.id === 'pca') options.nComponents = 1;
	if (entry.id === 'mlp-classifier' || entry.id === 'mlp-regressor') {
		options.hiddenLayerSizes = [4];
		options.maxIter = 20;
		options.randomState = 7;
	}
	if (entry.id === 'k-means') options.randomState = 7;
	return options;
}
function invalidOption(model: string): { key: string; value: number | { nComponents: number } } {
	if (model === 'pca-pipeline') return { key: 'pcaOptions', value: { nComponents: 0 } };
	if (model === 'pca') return { key: 'nComponents', value: 0 };
	if (model === 'k-means') return { key: 'nClusters', value: 0 };
	if (model.startsWith('k-neighbors')) return { key: 'nNeighbors', value: 0 };
	if (model === 'gaussian-nb') return { key: 'varSmoothing', value: -1 };
	if (model.endsWith('-nb')) return { key: 'alpha', value: -1 };
	if (model.startsWith('decision-tree')) return { key: 'maxDepth', value: 0 };
	if (model.startsWith('support-vector')) return { key: 'C', value: -1 };
	if (model === 'polynomial-regression') return { key: 'degree', value: 0 };
	return { key: 'maxIter', value: 0 };
}
function knownDataset(entry: CatalogueEntry): MaterialisedDataset {
	const base = dataset(entry, 4, entry.id === 'multinomial-nb' ? 2 : 1, 'base', ['a', 'b']);
	const rows =
		entry.id === 'bernoulli-nb'
			? [[0], [1]]
			: entry.id === 'multinomial-nb'
				? [
						[1, 0],
						[0, 1]
					]
				: [[1e9 - 2], [1e9 + 2], [1e9 - 1], [1e9 + 1]];
	const changed = {
		...base,
		dataset_id: `robustness-${entry.id}-documented-${entry.id === 'gaussian-nb' ? 'large-offset' : 'zero-smoothing'}`,
		sha256: '',
		n_samples: rows.length,
		x: rows.flat(),
		y: entry.id === 'gaussian-nb' ? ['a', 'a', 'b', 'b'] : ['a', 'b'],
		provenance: {
			...base.provenance,
			source: 'specification/public-api/current-limitations.md',
			notes: 'Documented zero-smoothing or large-offset reproduction fixture.'
		}
	};
	return { ...changed, sha256: datasetHash(changed) };
}
function variants(id: string): Record<string, unknown>[] {
	switch (id) {
		case 'linear-regression':
			return [
				{ solver: 'ols', penalty: 'l2', alpha: 0.1 },
				{ solver: 'sgd', penalty: 'none', maxIter: 10 }
			];
		case 'polynomial-regression':
			return [{ degree: 1, solver: 'ols', penalty: 'none' }];
		case 'logistic-regression':
			return [
				{ solver: 'adam', penalty: 'l2', C: 1, maxIter: 20 },
				{ solver: 'sgd', penalty: 'none', maxIter: 20 }
			];
		case 'mlp-classifier':
		case 'mlp-regressor':
			return [{ solver: 'adam', learningRate: 0.001, maxIter: 20, randomState: 7 }];
		case 'k-means':
			return [{ nClusters: 2, maxIterations: 20, tolerance: 1e-6, randomState: 7 }];
		case 'support-vector-classifier':
		case 'support-vector-regressor':
			return [{ kernel: 'linear', C: 1 }];
		case 'decision-tree-classifier':
			return [{ criterion: 'entropy', maxDepth: 2 }];
		case 'decision-tree-regressor':
			return [{ criterion: 'absolute_error', maxDepth: 2 }];
		case 'k-neighbors-classifier':
		case 'k-neighbors-regressor':
			return [{ nNeighbors: 3, weights: 'distance', metric: 'manhattan' }];
		case 'bernoulli-nb':
		case 'multinomial-nb':
			return [{ alpha: 0.5 }];
		case 'pca':
			return [
				{ nComponents: 1, center: true, scale: true },
				{ nComponents: 1, center: false, scale: false }
			];
		default:
			return [];
	}
}
export function buildRobustnessSchedule(
	config: Pick<EvaluationOptions, 'profile' | 'models'> &
		Partial<Pick<EvaluationOptions, 'seeds'>>
): Scenario[] {
	const result: Scenario[] = [];
	const add = (
		entry: CatalogueEntry,
		op: Operation,
		expected: Scenario['expected'],
		d: MaterialisedDataset,
		options: Record<string, unknown>,
		suffix: string,
		known = false,
		reason: string | null = null,
		expectedCode: string | null = null
	) => {
		const query = [d.x.slice(0, d.n_features), d.x.slice(d.n_features, 2 * d.n_features)];
		const operation =
			op === 'train-nan' || op === 'predict-nan' || op === 'target-nan'
				? 'set-nan'
				: op === 'train-infinity' || op === 'predict-infinity'
					? 'set-infinity'
					: op === 'empty'
						? 'remove-rows'
						: op === 'predict-width'
							? 'replace-width'
							: 'set-value';
		const target =
			op.startsWith('train-') || op === 'negative-counts'
				? 'training-features'
				: op.startsWith('predict-')
					? 'prediction-features'
					: op === 'target-nan'
						? 'targets'
						: 'request-option';
		result.push({
			id: `${entry.id}/${suffix}`,
			model_id: entry.id,
			seed: 17,
			task: entry.task,
			dataset: d,
			query,
			options,
			operation: op,
			expected,
			expected_code: expectedCode,
			known_discrepancy: known,
			reason,
			specification_refs: [
				'specification/public-api/current-limitations.md',
				'specification/internals/worker-training.md'
			],
			stimulus: [
				'fit',
				'persistence',
				'unfitted',
				'unsupported',
				'single-class',
				'nb-zero-json',
				'gaussian-offset',
				'invalid-request'
			].includes(op)
				? null
				: {
						target,
						operation,
						offset: 0,
						value:
							op === 'invalid-option'
								? invalidOption(entry.id)
								: op === 'predict-width'
									? d.n_features + 1
									: op === 'negative-counts'
										? -1
										: op === 'pre-aborted'
											? 'abort-before-submit'
											: op === 'active-cancel'
												? 'abort-on-training-phase'
												: op.includes('infinity')
													? 'positive-infinity'
													: op.includes('nan')
														? 'NaN'
														: null
					}
		});
	};
	for (const entry of catalogue.filter(
		(e) => !config.models.length || config.models.includes(e.id)
	)) {
		const classification = entry.task === 'classification' || entry.id === 'pca-pipeline',
			baseLabels: Label[] = classification ? ['left', 'right'] : [];
		const base = dataset(
				entry,
				30,
				entry.id === 'polynomial-regression' ? 2 : 4,
				'base',
				baseLabels
			),
			options = optionsFor(entry);
		add(
			entry,
			'fit',
			'resolve',
			dataset(entry, 6, 1, 'base', baseLabels),
			options,
			'tiny-1-feature'
		);
		add(
			entry,
			'fit',
			'resolve',
			dataset(entry, config.profile === 'fast' ? 30 : 120, 25, 'base', baseLabels),
			options,
			'medium-25-features'
		);
		for (const mode of ['duplicates', 'constant', 'collinear', 'magnitudes', 'boundary'])
			add(
				entry,
				'fit',
				'resolve',
				dataset(entry, 30, 4, mode, baseLabels),
				options,
				`stress-${mode}`
			);
		if (classification) {
			add(
				entry,
				'fit',
				'resolve',
				dataset(entry, 30, 4, 'imbalance', [false, true]),
				options,
				'boolean-imbalance'
			);
			add(
				entry,
				'fit',
				'resolve',
				dataset(entry, 30, 4, 'base', [0, 1, 2]),
				options,
				'numeric-three-class'
			);
		}
		for (const [index, variant] of variants(entry.id).entries())
			add(entry, 'fit', 'resolve', base, { ...options, ...variant }, `option-${index}`);
		for (const op of [
			'empty',
			'train-nan',
			'train-infinity',
			'invalid-option',
			'predict-width',
			'predict-nan',
			'predict-infinity',
			'unfitted'
		] as const)
			add(
				entry,
				op,
				'reject',
				base,
				options,
				op,
				entry.id === 'k-neighbors-regressor' &&
					(op === 'predict-nan' || op === 'predict-infinity'),
				null,
				['empty', 'train-nan', 'train-infinity', 'invalid-option'].includes(op)
					? 'invalid-request'
					: null
			);
		if (!['clustering', 'dimensionality-reduction'].includes(entry.task))
			add(
				entry,
				'target-nan',
				'reject',
				base,
				options,
				'target-nan',
				false,
				null,
				'invalid-request'
			);
		if (classification && entry.id !== 'pca-pipeline')
			add(
				entry,
				'single-class',
				entry.id === 'decision-tree-classifier' ? 'resolve' : 'reject',
				dataset(entry, 6, 2, 'base', ['only']),
				options,
				'single-class',
				false,
				null,
				entry.id === 'decision-tree-classifier' ? null : 'invalid-request'
			);
		if (entry.id === 'multinomial-nb')
			add(entry, 'negative-counts', 'reject', base, options, 'negative-counts');
		if (entry.id === 'k-neighbors-classifier' || entry.id === 'k-neighbors-regressor')
			add(
				entry,
				'invalid-request',
				'reject',
				base,
				{ ...options, nNeighbors: 31 },
				'neighbors-exceed-samples'
			);
		if (entry.id === 'pca') {
			add(
				entry,
				'invalid-request',
				'reject',
				base,
				{ ...options, nComponents: 31 },
				'pca-too-many-components'
			);
			add(
				entry,
				'invalid-request',
				'reject',
				base,
				{ ...options, center: false, scale: true },
				'pca-scale-without-center'
			);
		}
		if (entry.id === 'bernoulli-nb' || entry.id === 'multinomial-nb')
			add(
				entry,
				'nb-zero-json',
				'resolve',
				knownDataset(entry),
				{ ...options, alpha: 0 },
				'zero-smoothing-json',
				false,
				'Zero-smoothing JSON round trip must preserve predictions and probabilities.'
			);
		if (entry.id === 'gaussian-nb')
			add(
				entry,
				'gaussian-offset',
				'resolve',
				knownDataset(entry),
				{ varSmoothing: 0 },
				'large-offset-variance'
			);
		if (entry.id === 'k-means')
			add(
				entry,
				'unsupported',
				'unsupported',
				base,
				options,
				'json-unsupported',
				false,
				'KMeans does not provide JSON persistence.'
			);
		else add(entry, 'persistence', 'resolve', base, options, 'json-roundtrip');
		if (entry.id === 'support-vector-classifier')
			add(
				entry,
				'unsupported',
				'unsupported',
				base,
				options,
				'probability-disabled-unsupported',
				false,
				'predictProba requires probability: true.'
			);
		if (entry.task === 'regression' && entry.id !== 'mlp-regressor')
			add(
				entry,
				'unsupported',
				'unsupported',
				base,
				options,
				'multioutput-unsupported',
				false,
				'Multi-output regression is unsupported for this estimator.'
			);
		if (entry.id === 'pca')
			add(
				entry,
				'unsupported',
				'unsupported',
				base,
				options,
				'one-sample-unsupported',
				false,
				'PCA requires at least two samples.'
			);
		if (entry.id === 'pca-pipeline')
			add(
				entry,
				'invalid-request',
				'reject',
				base,
				{ ...options, estimator: { algorithm: 'multinomial-nb' } },
				'multinomial-pipeline-rejected',
				false,
				'PCA pipeline does not support MultinomialNB.',
				'invalid-request'
			);
		if (entry.id === 'linear-regression') {
			add(entry, 'pre-aborted', 'reject', base, options, 'pre-aborted');
			add(entry, 'active-cancel', 'reject', base, options, 'active-cancellation-recovery');
		}
	}
	const seeds = config.seeds ?? (config.profile === 'fast' ? [17] : [17, 29, 43]);
	return seeds.flatMap((seed) =>
		result.map((item) => {
			const seeded =
				item.model_id === 'mlp-classifier' ||
				item.model_id === 'mlp-regressor' ||
				item.model_id === 'k-means';
			return {
				...item,
				seed,
				id: seeds.length === 1 && seed === 17 ? item.id : `${item.id}/seed-${seed}`,
				options: seeded ? { ...item.options, randomState: seed } : item.options
			};
		})
	);
}

async function isolated(s: Scenario, timeoutMs: number, signal: AbortSignal): Promise<Observation> {
	const child = Bun.spawn({
		cmd: [process.execPath, import.meta.path, '--case-worker'],
		stdin: 'pipe',
		stdout: 'pipe',
		stderr: 'pipe'
	});
	let timedOut = false;
	let force: ReturnType<typeof setTimeout> | undefined;
	const terminate = () => {
		child.kill('SIGTERM');
		force ??= setTimeout(() => child.kill('SIGKILL'), 5000);
	};
	const timer = setTimeout(
		() => {
			timedOut = true;
			terminate();
		},
		Math.max(1, timeoutMs)
	);
	if (signal.aborted) terminate();
	else signal.addEventListener('abort', terminate, { once: true });
	try {
		child.stdin.write(JSON.stringify(s));
		child.stdin.end();
		const [stdout, stderr, code] = await Promise.all([
			new Response(child.stdout).text(),
			new Response(child.stderr).text(),
			child.exited
		]);
		if (timedOut) throw new Error('case-timeout');
		if (signal.aborted) throw new Error('interrupted');
		if (code !== 0) throw new Error(`case process exited ${code}: ${stderr || stdout}`);
		const value = JSON.parse(stdout) as Observation;
		if (!value || !['resolve', 'reject'].includes(value.outcome))
			throw new Error('Invalid case observation');
		return value;
	} finally {
		clearTimeout(timer);
		if (force) clearTimeout(force);
		signal.removeEventListener('abort', terminate);
		if (child.exitCode === null) {
			child.kill('SIGKILL');
			await child.exited;
		}
	}
}
export async function runRobustnessEvaluation(
	options: RobustnessOptions,
	adapter: Adapter = isolated
): Promise<{ exitCode: number; records: RobustRecord[] }> {
	const config = {
		...parseCli('robustness', ['--profile', options.profile]),
		...options,
		output:
			options.outputDir ??
			options.output ??
			parseCli('robustness', ['--profile', options.profile]).output
	};
	if (config.datasets.length || config.datasetManifests.length)
		throw new CliError(
			'Dataset filters are inapplicable to the fixed robustness stress matrix.'
		);
	const schedule = buildRobustnessSchedule(config),
		started = Date.now(),
		started_utc = new Date().toISOString(),
		run_id = `robustness-${crypto.randomUUID()}`,
		abort = new AbortController(),
		stop = () => abort.abort();
	process.once('SIGINT', stop);
	process.once('SIGTERM', stop);
	try {
		const design = {
				schema_version: 1,
				id: 'robustness-v1',
				profile: config.profile,
				cases: schedule.map(({ dataset, ...s }) => ({
					...s,
					dataset_sha256: dataset.sha256
				}))
			},
			design_sha256 = sha256Canonical(design);
		await Bun.write(`${config.output}/design.json`, canonicalJson(design) + '\n');
		const datasets = new Map(schedule.map((s) => [s.dataset.sha256, s.dataset]));
		for (const d of datasets.values()) {
			validateDataset(d);
			await Bun.write(`${config.output}/datasets/${d.sha256}.json`, canonicalJson(d) + '\n');
		}
		const refs: { id: string; case_sha256: string; path: string }[] = [],
			records: RobustRecord[] = [];
		for (const s of schedule) {
			const input = {
					schema_version: 1,
					hash_mode: 'baseline-and-stimulus',
					dataset_sha256: s.dataset.sha256,
					query: s.query,
					stimulus: s.stimulus
				},
				input_sha256 = sha256Canonical(input);
			const fixture = {
				schema_version: 1,
				...s,
				dataset: undefined,
				dataset_sha256: s.dataset.sha256,
				input_sha256,
				design_sha256
			};
			const canonicalFixture = JSON.parse(JSON.stringify(fixture)) as Record<string, unknown>,
				case_sha256 = sha256Canonical(canonicalFixture);
			await Bun.write(
				`${config.output}/inputs/${input_sha256}.json`,
				canonicalJson(input) + '\n'
			);
			await Bun.write(
				`${config.output}/cases/${case_sha256}.json`,
				canonicalJson(canonicalFixture) + '\n'
			);
			refs.push({ id: s.id, case_sha256, path: `cases/${case_sha256}.json` });
			const record: RobustRecord = {
				...nonQualityResultFields(),
				schema_version: 1,
				run_id,
				id: s.id,
				model_id: s.model_id,
				family: 'robustness',
				dataset_id: s.dataset.dataset_id,
				dataset_sha256: s.dataset.sha256,
				case_sha256,
				input_sha256,
				design_sha256,
				seed: s.seed,
				status: 'pass',
				reason: null,
				diagnostics: [],
				expected: s.expected,
				observed: 'not-run',
				predictions_ref: null
			};
			if (s.expected === 'unsupported') {
				record.status = 'unsupported';
				record.reason = s.reason;
				record.observed = 'unsupported';
			} else if (abort.signal.aborted || Date.now() - started >= config.maxRuntimeMs) {
				record.status = 'error';
				record.reason = abort.signal.aborted ? 'interrupted' : 'budget-exceeded';
			} else
				try {
					const observation = await adapter(
						s,
						Math.max(
							1,
							Math.min(
								config.caseTimeoutMs,
								config.maxRuntimeMs - (Date.now() - started)
							)
						),
						abort.signal
					);
					record.observed = observation.outcome;
					const matches =
						observation.outcome === s.expected &&
						observation.contract_ok !== false &&
						(!s.expected_code || observation.code === s.expected_code);
					if (!matches) {
						record.status = 'fail';
						record.reason = observation.message;
						record.diagnostics.push({
							code: 'contract-mismatch',
							severity: 'fail',
							message: observation.message,
							expected: s.expected_code
								? `${s.expected}:${s.expected_code}`
								: s.expected,
							observed: observation.code
								? `${observation.outcome}:${observation.code}`
								: observation.outcome,
							specification_ref: s.specification_refs[0]!,
							known_discrepancy: s.known_discrepancy
						});
					}
					record.predictions_ref = `predictions/${case_sha256}.json`;
					await Bun.write(
						`${config.output}/${record.predictions_ref}`,
						canonicalJson({ schema_version: 1, case_sha256, observation }) + '\n'
					);
				} catch (e) {
					record.status = 'error';
					record.reason = e instanceof Error ? e.message : String(e);
					record.diagnostics.push({
						code: 'case-error',
						severity: 'error',
						message: record.reason,
						expected: s.expected,
						observed: null,
						specification_ref: s.specification_refs[0]!,
						known_discrepancy: s.known_discrepancy
					});
				}
			records.push(record);
		}
		const manifest = collectRunManifest({
			run_id,
			family: 'robustness',
			started_utc,
			command: process.argv.slice(1),
			resolved_config: { ...config },
			threads: {
				requested_native: 'unknown',
				effective_native: 'unknown',
				web_ml_policy: 'dynamic maximum four',
				hardware_concurrency: 'unknown'
			},
			profile: config.profile,
			seeds: config.seeds,
			budgets: {
				run_ms: config.maxRuntimeMs,
				case_ms: config.caseTimeoutMs,
				teardown_ms: config.teardownMs
			},
			datasets: [...datasets.values()].map((d) => ({
				id: d.dataset_id,
				sha256: d.sha256,
				path: `datasets/${d.sha256}.json`
			})),
			cases: refs,
			design_sha256,
			metric_policy_version: 'robustness-v1',
			source_runs: []
		});
		await Bun.write(`${config.output}/manifest.json`, canonicalJson(manifest) + '\n');
		await Bun.write(
			`${config.output}/cases.jsonl`,
			records.map(canonicalJson).join('\n') + '\n'
		);
		await Bun.write(
			`${config.output}/summary.csv`,
			csvRows(
				records.map((r) => ({
					...r,
					split_seed: r.seed,
					implementation: 'web-ml',
					metric: 'contract',
					value: r.observed
				}))
			)
		);
		const escape = (v: unknown) =>
			String(v ?? '')
				.replaceAll('&', '&amp;')
				.replaceAll('<', '&lt;')
				.replaceAll('>', '&gt;')
				.replaceAll('|', '\\|')
				.replaceAll('\n', ' ');
		const counts = ['pass', 'fail', 'unsupported', 'error']
			.map((status) => `${status}: ${records.filter((r) => r.status === status).length}`)
			.join(', ');
		await Bun.write(
			`${config.output}/report.md`,
			[
				'# Robustness and specification compliance',
				'',
				counts,
				'',
				'| Case | Expected | Observed | Status | Reason |',
				'| --- | --- | --- | --- | --- |',
				...records.map(
					(r) =>
						`| ${escape(r.id)} | ${escape(r.expected)} | ${escape(r.observed)} | ${r.status} | ${escape(r.reason)} |`
				),
				''
			].join('\n')
		);
		return {
			exitCode: records.some((r) => r.status === 'fail' || r.status === 'error') ? 1 : 0,
			records
		};
	} finally {
		process.removeListener('SIGINT', stop);
		process.removeListener('SIGTERM', stop);
	}
}

if (import.meta.main) {
	if (process.argv.includes('--case-worker')) {
		try {
			const unhandled: string[] = [];
			process.on('unhandledRejection', (error) =>
				unhandled.push(error instanceof Error ? error.message : String(error))
			);
			const s = JSON.parse(await Bun.stdin.text()) as Scenario;
			const observed = await executeScenario(s);
			await new Promise<void>((resolve) => setTimeout(resolve, 0));
			if (unhandled.length)
				throw new Error(`Unhandled promise rejection: ${unhandled.join('; ')}`);
			await Bun.stdout.write(JSON.stringify(observed) + '\n');
			process.exit(0);
		} catch (e) {
			await Bun.stderr.write(`${e instanceof Error ? e.message : String(e)}\n`);
			process.exit(1);
		}
	} else {
		try {
			const config = parseCli('robustness', Bun.argv.slice(2));
			if (config.help) {
				await Bun.stdout.write(
					'Usage: bun run evaluation:robustness -- [--model ID] [--profile fast|dissertation] [--seed N] [--output DIR] [--format json|csv|md] [--max-runtime-ms N]\n'
				);
				process.exit(0);
			}
			const result = await runRobustnessEvaluation(config);
			await Bun.stdout.write(
				config.format === 'json'
					? JSON.stringify({ schema_version: 1, ...result }) + '\n'
					: config.format === 'csv'
						? await Bun.file(`${config.output}/summary.csv`).text()
						: await Bun.file(`${config.output}/report.md`).text()
			);
			process.exit(result.exitCode);
		} catch (e) {
			await Bun.stderr.write(`${e instanceof Error ? e.message : String(e)}\n`);
			process.exit(e && typeof e === 'object' && 'exitCode' in e ? Number(e.exitCode) : 1);
		}
	}
}

async function executeScenario(s: Scenario): Promise<Observation> {
	await import('../../test/setup');
	const library = await import('../../index');
	const constructors: Record<string, unknown> = {
		'linear-regression': library.LinearRegression,
		'polynomial-regression': library.PolynomialRegression,
		'logistic-regression': library.LogisticRegression,
		'mlp-classifier': library.MLPClassifier,
		'mlp-regressor': library.MLPRegressor,
		'k-means': library.KMeans,
		pca: library.PCA,
		'support-vector-classifier': library.SVC,
		'support-vector-regressor': library.SVR,
		'decision-tree-classifier': library.DecisionTreeClassifier,
		'decision-tree-regressor': library.DecisionTreeRegressor,
		'k-neighbors-classifier': library.KNeighborsClassifier,
		'k-neighbors-regressor': library.KNeighborsRegressor,
		'gaussian-nb': library.GaussianNB,
		'multinomial-nb': library.MultinomialNB,
		'bernoulli-nb': library.BernoulliNB
	};
	const d = s.dataset,
		source = Float64Array.from(d.x),
		sourceBefore = Array.from(source),
		query = s.query.map((row) => [...row]);
	const controller = new AbortController(),
		stop = () => controller.abort();
	process.once('SIGTERM', stop);
	process.once('SIGINT', stop);
	try {
		if (s.operation === 'unfitted') {
			const ModelConstructor = constructors[s.model_id] as new (
				options: Record<string, unknown>
			) => Model;
			const model =
				s.model_id === 'pca-pipeline'
					? (new library.PCAPipeline(
							new library.PCA(),
							new library.DecisionTreeClassifier(),
							'decision-tree-classifier'
						) as unknown as Model)
					: new ModelConstructor(s.options);
			try {
				if (s.task === 'dimensionality-reduction') model.transform!(query);
				else model.predict(query);
				return {
					outcome: 'resolve',
					code: null,
					message: 'Unfitted inference unexpectedly resolved.',
					details: {}
				};
			} catch (e) {
				return {
					outcome: 'reject',
					code: null,
					message: e instanceof Error ? e.message : String(e),
					details: {}
				};
			} finally {
				model.dispose?.();
			}
		}
		const build = () => {
			let features = source.slice(),
				targets = d.y
					? Float64Array.from(d.y, (y) =>
							d.class_labels ? d.class_labels.indexOf(y) : Number(y)
						)
					: undefined;
			let sampleCount = d.n_samples,
				options = { ...s.options };
			if (s.operation === 'empty') {
				sampleCount = 0;
				features = new Float64Array(0);
				if (targets) targets = new Float64Array(0);
			}
			if (s.operation === 'train-nan') features[0] = NaN;
			if (s.operation === 'train-infinity') features[0] = Infinity;
			if (s.operation === 'negative-counts') features[0] = -1;
			if (s.operation === 'target-nan' && targets) targets[0] = NaN;
			if (s.operation === 'invalid-option') {
				const { key, value } = invalidOption(s.model_id);
				options[key] = value;
			}
			const pipeline =
				s.model_id === 'pca-pipeline'
					? {
							...options,
							estimator: {
								...(options.estimator as Record<string, unknown>),
								...(d.class_labels ? { classLabels: d.class_labels } : {})
							}
						}
					: { options, ...(d.class_labels ? { classLabels: d.class_labels } : {}) };
			const request = {
				algorithm: s.model_id,
				...pipeline,
				data: {
					sampleCount,
					featureCount: d.n_features,
					targetCount: d.target_count,
					batches: (async function* () {
						yield { rowCount: sampleCount, features, ...(targets ? { targets } : {}) };
					})()
				}
			} as unknown as TrainingRequest;
			return { request, features, targets };
		};
		const client = library.createTrainingClient(),
			prepared = build();
		if (s.operation === 'pre-aborted') controller.abort();
		const run = client.train(prepared.request, { signal: controller.signal });
		let terminalEvent = '';
		const eventDrain = (async () => {
			for await (const event of run.events) {
				terminalEvent = event.type;
				if (
					s.operation === 'active-cancel' &&
					event.type === 'phase' &&
					event.phase === 'training'
				)
					controller.abort();
			}
		})();
		let result;
		try {
			result = await run.result;
			await eventDrain;
		} catch (e) {
			await Promise.allSettled([run.trainingMetrics, eventDrain]);
			if (s.operation === 'pre-aborted' || s.operation === 'active-cancel') {
				if (
					!(e instanceof Error) ||
					e.name !== 'AbortError' ||
					terminalEvent !== 'cancelled' ||
					!controller.signal.aborted
				)
					return {
						outcome: 'reject',
						contract_ok: false,
						code: null,
						message: `Expected AbortError and cancelled event; got ${e instanceof Error ? e.name : String(e)} and ${terminalEvent}.`,
						details: { recovered: false }
					};
				const recovery = client.train(build().request);
				const [recovered] = await Promise.all([
					recovery.result,
					(async () => {
						for await (const _ of recovery.events) {
						}
					})()
				]);
				if (!('model' in recovered)) throw new Error('Recovery returned tuning result');
				(recovered.model as unknown as Model).dispose?.();
			}
			return {
				outcome: 'reject',
				code: typeof e === 'object' && e !== null && 'code' in e ? String(e.code) : null,
				message: e instanceof Error ? e.message : String(e),
				details: {
					recovered: s.operation === 'pre-aborted' || s.operation === 'active-cancel'
				}
			};
		}
		if (!('model' in result)) throw new Error('Unexpected tuning result');
		const model = result.model as unknown as Model;
		try {
			if (s.expected === 'reject' && !s.operation.startsWith('predict-'))
				return {
					outcome: 'resolve',
					code: null,
					message: 'Training resolved when rejection was expected.',
					details: {}
				};
			if (s.operation === 'predict-width') query[0]!.push(0);
			if (s.operation === 'predict-nan') query[0]![0] = NaN;
			if (s.operation === 'predict-infinity') query[0]![0] = Infinity;
			const queryBefore = JSON.stringify(query);
			let output: Tensor | readonly Label[];
			try {
				output =
					s.task === 'dimensionality-reduction'
						? model.transform!(query)
						: model.predict(query);
			} catch (e) {
				return {
					outcome: 'reject',
					code:
						typeof e === 'object' && e !== null && 'code' in e ? String(e.code) : null,
					message: e instanceof Error ? e.message : String(e),
					details: {}
				};
			}
			const values = Array.isArray(output)
				? [...output]
				: Array.from((output as Tensor).data, Number);
			if (s.operation === 'predict-nan' || s.operation === 'predict-infinity')
				return {
					outcome: 'resolve',
					code: null,
					message: 'Inference resolved on a non-finite query.',
					details: {
						predictions: values.map((v) =>
							typeof v === 'number' && !Number.isFinite(v)
								? Number.isNaN(v)
									? 'NaN'
									: v > 0
										? 'positive-infinity'
										: 'negative-infinity'
								: v
						),
						inference_preserved: queryBefore === JSON.stringify(query),
						source_preserved: sourceBefore.every((v, i) => v === source[i]),
						transfer_detached:
							prepared.features.byteLength === 0 &&
							(!prepared.targets || prepared.targets.byteLength === 0)
					}
				};
			if (values.some((v) => typeof v === 'number' && !Number.isFinite(v)))
				return {
					outcome: 'resolve',
					contract_ok: false,
					code: null,
					message: 'Non-finite prediction output',
					details: {
						predictions: values.map((v) =>
							typeof v === 'number' && !Number.isFinite(v)
								? Number.isNaN(v)
									? 'NaN'
									: v > 0
										? 'positive-infinity'
										: 'negative-infinity'
								: v
						)
					}
				};
			const details: Record<string, unknown> = {
				prediction_shape: Array.isArray(output)
					? [output.length]
					: (output as Tensor).shape,
				predictions: values,
				source_preserved: sourceBefore.every((v, i) => v === source[i]),
				transfer_detached:
					prepared.features.byteLength === 0 &&
					(!prepared.targets || prepared.targets.byteLength === 0),
				inference_preserved: queryBefore === JSON.stringify(query)
			};
			if (s.operation === 'gaussian-offset') {
				const observed = Array.from(model.var_?.data ?? [], Number);
				details.variances = observed;
				if (
					observed.length !== 2 ||
					observed.some(
						(variance, i) =>
							!Number.isFinite(variance) ||
							Math.abs(variance - (i === 0 ? 4 : 1)) > 1e-8
					)
				)
					return {
						outcome: 'resolve',
						contract_ok: false,
						code: null,
						message: `Expected class variances [4,1], observed ${JSON.stringify(observed)}.`,
						details
					};
			}
			if (
				d.class_labels &&
				model.classes_ &&
				canonicalJson(model.classes_) !== canonicalJson(d.class_labels)
			)
				throw new Error('Class-label mapping changed');
			if (s.operation === 'persistence' || s.operation === 'nb-zero-json') {
				if (!model.toJSON || !model.constructor.fromJSON)
					throw new Error('Expected persistence API unavailable');
				const restored = await model.constructor.fromJSON(
					JSON.parse(JSON.stringify(model.toJSON()))
				);
				try {
					const again =
						s.task === 'dimensionality-reduction'
							? restored.transform!(query)
							: restored.predict(query);
					const restoredValues = Array.isArray(again)
						? [...again]
						: Array.from((again as Tensor).data, Number);
					if (
						values.length !== restoredValues.length ||
						values.some((v, i) =>
							typeof v === 'number' && typeof restoredValues[i] === 'number'
								? Math.abs(v - (restoredValues[i] as number)) > 1e-10
								: v !== restoredValues[i]
						)
					)
						return {
							outcome: 'resolve',
							contract_ok: false,
							code: null,
							message: 'Persistence prediction mismatch',
							details: { ...details, restored_predictions: restoredValues }
						};
				} finally {
					restored.dispose?.();
				}
			}
			if (
				!details.source_preserved ||
				!details.transfer_detached ||
				!details.inference_preserved
			)
				throw new Error('Input ownership contract failed');
			return { outcome: 'resolve', code: null, message: 'Completed', details };
		} finally {
			model.dispose?.();
		}
	} catch (e) {
		return {
			outcome: 'reject',
			code: typeof e === 'object' && e !== null && 'code' in e ? String(e.code) : null,
			message: e instanceof Error ? e.message : String(e),
			details: {}
		};
	} finally {
		process.removeListener('SIGTERM', stop);
		process.removeListener('SIGINT', stop);
	}
}
