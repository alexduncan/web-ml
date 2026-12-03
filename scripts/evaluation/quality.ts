import { catalogue, seededQualityOptions, type CatalogueEntry } from './catalogue';
import { parseCli, csvRows, CliError, type EvaluationOptions } from './cli';
import {
	applyStandardScaler,
	buildSklearnDataset,
	buildSynthetic,
	canonicalDataset,
	fitStandardScaler,
	loadDatasetManifest,
	makeFolds,
	syntheticIds
} from './datasets';
import {
	canonicalJson,
	caseHash,
	collectRunManifest,
	datasetHash,
	persistDesign,
	persistEvidence,
	sha256Canonical,
	validateCaseManifest,
	validateInput,
	type CaseResultRecord,
	type Diagnostic,
	type EvaluationCaseManifest,
	type Label,
	type MaterialisedDataset,
	type MaterialisedInput
} from './manifest';
import {
	accuracyScore,
	balancedAccuracyScore,
	diagnosticThresholds,
	f1Score,
	groupWarnings,
	logLoss,
	rocAucScore,
	majorityBaseline,
	meanAbsoluteError,
	meanBaseline,
	pairedSummary,
	predictionAgreement,
	probabilityDistance,
	r2Score,
	residualDiagnostics,
	rootMeanSquaredError,
	subgroupMetrics
} from './compare';
import type { TrainingRequest } from '../../src/training/types';

interface Prediction {
	schema_version: 1;
	model_id: string;
	predictions: number[];
	prediction_shape: number[];
	probabilities: number[] | null;
	probability_shape: number[] | null;
	class_codes: number[] | null;
	decision_scores: number[] | null;
	reconstruction: number[] | null;
	explained_variance_ratio: number[] | null;
	heldout_inertia: number | null;
	cluster_counts: number[] | null;
	environment?: Record<string, unknown>;
}
interface WorkCase {
	manifest: EvaluationCaseManifest;
	dataset: MaterialisedDataset;
	input: MaterialisedInput;
	options: { web: Record<string, unknown>; estimator: string; sklearn: Record<string, unknown> };
	task: CatalogueEntry['task'];
}
type Adapter = (work: WorkCase, timeoutMs: number, signal: AbortSignal) => Promise<Prediction>;
export interface QualityDependencies {
	web?: Adapter;
	reference?: Adapter;
	clock?: () => number;
}
type Tensor = { data: ArrayLike<number>; shape: readonly number[] };
type Fitted = {
	predict(x: number[][]): Tensor | readonly number[];
	predictProba?(x: number[][]): Tensor;
	decisionFunction?(x: number[][]): Tensor;
	transform?(x: number[][]): Tensor;
	inverseTransform?(x: Tensor): Tensor;
	clusterCenters_?: Tensor | null;
	explained_variance_ratio_?: Tensor | null;
	dispose?(): void;
};

async function webCase(work: WorkCase): Promise<Prediction> {
	const cancellation = new AbortController();
	const cancel = () => cancellation.abort();
	process.once('SIGTERM', cancel);
	process.once('SIGINT', cancel);
	await import('../../test/setup');
	const { createTrainingClient } = await import('../../src/training/training-client');
	const input = work.input,
		features = Float64Array.from(input.train_x),
		targets = input.train_y ? Float64Array.from(input.train_y) : undefined;
	const classLabels = input.class_labels?.map((_, i) => i);
	const request = {
		algorithm: work.manifest.model_id,
		options: work.options.web,
		...(classLabels ? { classLabels } : {}),
		data: {
			sampleCount: input.train_rows,
			featureCount: input.n_features,
			targetCount: input.target_count,
			batches: (async function* () {
				yield { rowCount: input.train_rows, features, ...(targets ? { targets } : {}) };
			})()
		}
	} as unknown as TrainingRequest;
	const run = createTrainingClient().train(request, { signal: cancellation.signal });
	const events = (async () => {
		for await (const _ of run.events) {
		}
	})();
	let result;
	try {
		result = await run.result;
	} finally {
		await Promise.allSettled([run.trainingMetrics, events]);
		process.removeListener('SIGTERM', cancel);
		process.removeListener('SIGINT', cancel);
	}
	if (!('model' in result)) throw new Error('Unexpected tuning result');
	const model = result.model as unknown as Fitted;
	try {
		const rows = Array.from({ length: input.test_rows }, (_, i) =>
			input.test_x.slice(i * input.n_features, (i + 1) * input.n_features)
		);
		const tensor =
			work.task === 'dimensionality-reduction' ? model.transform!(rows) : model.predict(rows);
		const predictions = Array.isArray(tensor)
			? [...tensor]
			: Array.from((tensor as Tensor).data, Number);
		const prediction_shape = Array.isArray(tensor)
			? [tensor.length]
			: [...(tensor as Tensor).shape];
		const output: Prediction = {
			schema_version: 1,
			model_id: work.manifest.model_id,
			predictions,
			prediction_shape,
			probabilities: null,
			probability_shape: null,
			class_codes: classLabels ?? null,
			decision_scores: null,
			reconstruction: null,
			explained_variance_ratio: null,
			heldout_inertia: null,
			cluster_counts: null
		};
		if (
			work.task === 'classification' &&
			model.predictProba &&
			work.manifest.model_id !== 'support-vector-classifier'
		) {
			const p = model.predictProba(rows);
			output.probabilities = Array.from(p.data, Number);
			output.probability_shape = [...p.shape];
		}
		if (
			work.manifest.model_id === 'support-vector-classifier' &&
			classLabels?.length === 2 &&
			model.decisionFunction
		)
			output.decision_scores = Array.from(model.decisionFunction(rows).data, Number);
		if (work.task === 'dimensionality-reduction') {
			output.reconstruction = Array.from(
				model.inverseTransform!(tensor as Tensor).data,
				Number
			);
			output.explained_variance_ratio = Array.from(
				model.explained_variance_ratio_!.data,
				Number
			);
		}
		if (work.task === 'clustering') {
			const centres = model.clusterCenters_!;
			let sum = 0;
			const counts = new Array<number>(3).fill(0);
			for (let i = 0; i < input.test_rows; i++) {
				const label = predictions[i]!;
				counts[label]!++;
				for (let j = 0; j < input.n_features; j++)
					sum +=
						(input.test_x[i * input.n_features + j]! -
							Number(centres.data[label * input.n_features + j])) **
						2;
			}
			output.heldout_inertia = sum;
			output.cluster_counts = counts;
		}
		return output;
	} finally {
		model.dispose?.();
	}
}

async function subprocess(
	command: string[],
	payload: unknown,
	timeoutMs: number,
	signal: AbortSignal
): Promise<Prediction> {
	if (signal.aborted) throw new Error('interrupted');
	const child = Bun.spawn({ cmd: command, stdin: 'pipe', stdout: 'pipe', stderr: 'pipe' });
	let timedOut = false;
	let forceTimer: ReturnType<typeof setTimeout> | undefined;
	const terminate = () => {
		child.kill('SIGTERM');
		forceTimer ??= setTimeout(() => child.kill('SIGKILL'), 5000);
	};
	const timer = setTimeout(
		() => {
			timedOut = true;
			terminate();
		},
		Math.max(1, timeoutMs)
	);
	const abort = () => terminate();
	signal.addEventListener('abort', abort, { once: true });
	try {
		child.stdin.write(JSON.stringify(payload));
		child.stdin.end();
		const [stdout, stderr, exit] = await Promise.all([
			new Response(child.stdout).text(),
			new Response(child.stderr).text(),
			child.exited
		]);
		if (timedOut) throw new Error('case-timeout');
		if (signal.aborted) throw new Error('interrupted');
		if (exit !== 0) throw new Error(`reference/process exit ${exit}: ${stderr || stdout}`);
		let result: Prediction;
		try {
			result = JSON.parse(stdout) as Prediction;
		} catch {
			throw new Error('Invalid process JSON');
		}
		if (stderr.trim()) result.environment = { ...result.environment, stderr: stderr.trim() };
		return result;
	} finally {
		clearTimeout(timer);
		if (forceTimer) clearTimeout(forceTimer);
		signal.removeEventListener('abort', abort);
		if (child.exitCode === null) {
			child.kill('SIGKILL');
			await child.exited;
		}
	}
}
const defaultWeb: Adapter = (work, timeoutMs, signal) =>
	subprocess([process.execPath, import.meta.path, '--case-worker'], work, timeoutMs, signal);
function referenceAdapter(threads: number): Adapter {
	return (work, timeoutMs, signal) =>
		subprocess(
			[
				process.env.WEB_ML_SKLEARN_PYTHON ?? 'python3',
				new URL('../sklearn-reference/quality_reference.py', import.meta.url).pathname
			],
			{
				...work.input,
				model_id: work.manifest.model_id,
				sklearn_options: work.options.sklearn,
				threads
			},
			timeoutMs,
			signal
		);
}
function validatePrediction(output: Prediction, work: WorkCase): void {
	if (
		output.schema_version !== 1 ||
		output.model_id !== work.manifest.model_id ||
		!Array.isArray(output.predictions) ||
		!Array.isArray(output.prediction_shape) ||
		output.prediction_shape[0] !== work.input.test_rows ||
		output.prediction_shape.reduce((a, b) => a * b, 1) !== output.predictions.length ||
		output.predictions.some((x) => !Number.isFinite(x))
	)
		throw new Error('Invalid prediction schema, shape or values');
	if (
		work.task !== 'dimensionality-reduction' &&
		output.predictions.length !== work.input.test_rows
	)
		throw new Error('Invalid prediction width');
	if (
		work.task === 'dimensionality-reduction' &&
		(output.prediction_shape.length !== 2 || output.prediction_shape[1] !== 2)
	)
		throw new Error('Invalid PCA prediction shape');
	if (
		output.probabilities !== null &&
		(!output.probability_shape ||
			output.probability_shape[0] !== work.input.test_rows ||
			output.probability_shape[1] !== work.input.class_labels?.length ||
			output.probabilities.length !==
				output.probability_shape[0]! * output.probability_shape[1]! ||
			output.probabilities.some((x) => !Number.isFinite(x) || x < 0 || x > 1))
	)
		throw new Error('Invalid probabilities');
	if (
		work.task === 'classification' &&
		(output.predictions.some(
			(x) => !Number.isInteger(x) || x < 0 || x >= work.input.class_labels!.length
		) ||
			canonicalJson(output.class_codes) !==
				canonicalJson(work.input.class_labels!.map((_, i) => i)))
	)
		throw new Error('Invalid classification class axis');
	if (
		work.task === 'dimensionality-reduction' &&
		(!output.reconstruction ||
			output.reconstruction.length !== work.input.test_rows * work.input.n_features ||
			output.reconstruction.some((x) => !Number.isFinite(x)))
	)
		throw new Error('Invalid PCA reconstruction');
	if (
		work.task === 'clustering' &&
		(!Number.isFinite(output.heldout_inertia) || !output.cluster_counts)
	)
		throw new Error('Invalid clustering output');
}

function materialise(
	id: string,
	profile: EvaluationOptions['profile'],
	seed: number
): Promise<MaterialisedDataset> {
	if (syntheticIds.includes(id as (typeof syntheticIds)[number]))
		return Promise.resolve(buildSynthetic(id as (typeof syntheticIds)[number], seed, profile));
	if (id === 'iris' || id === 'diabetes') return Promise.resolve(canonicalDataset(id));
	if (id === 'wine' || id === 'breast-cancer') return buildSklearnDataset(id);
	throw new Error(`Unknown dataset ${id}`);
}
const scaleModels = new Set([
	'linear-regression',
	'polynomial-regression',
	'logistic-regression',
	'mlp-classifier',
	'mlp-regressor',
	'support-vector-classifier',
	'support-vector-regressor',
	'k-neighbors-classifier',
	'k-neighbors-regressor',
	'pca',
	'k-means'
]);
function resolvedOptions(entry: CatalogueEntry, trainCount: number, seed: number) {
	return seededQualityOptions(entry.id, trainCount, seed);
}
const diagnostic = (
	code: string,
	severity: Diagnostic['severity'],
	message: string
): Diagnostic => ({
	code,
	severity,
	message,
	expected: null,
	observed: null,
	specification_ref: null,
	known_discrepancy: false
});

function metrics(work: WorkCase, web: Prediction, ref: Prediction) {
	const input = work.input,
		train = input.train_y ?? [],
		truth = input.test_y ?? [];
	const webMetrics: Record<string, number | null> = {},
		refMetrics: Record<string, number | null> = {},
		baseline: Record<string, number | null> = {};
	let classification: CaseResultRecord['classification'] = null,
		residuals: CaseResultRecord['residuals'] = null,
		subgroups: CaseResultRecord['subgroup_metrics'] = null;
	const diagnostics: Diagnostic[] = [];
	if (work.task === 'classification') {
		const calculate = (predictions: number[]) => ({
			accuracy: accuracyScore(truth, predictions),
			balanced_accuracy: balancedAccuracyScore(truth, predictions),
			macro_f1: f1Score(truth, predictions, {
				average: 'macro',
				labels: input.class_labels!.map((_, i) => i)
			})
		});
		Object.assign(webMetrics, calculate(web.predictions));
		Object.assign(refMetrics, calculate(ref.predictions));
		Object.assign(baseline, calculate(majorityBaseline(train, truth.length) as number[]));
		const classes = input.class_labels!,
			n = classes.length,
			matrix = new Uint32Array(n * n);
		for (let i = 0; i < truth.length; i++) matrix[truth[i]! * n + web.predictions[i]!]!++;
		const per_class = classes.map((label, i) => {
			let support = 0,
				predicted = 0;
			for (let j = 0; j < n; j++) {
				support += matrix[i * n + j]!;
				predicted += matrix[j * n + i]!;
			}
			const tp = matrix[i * n + i]!,
				precision = predicted ? tp / predicted : 0,
				recall = support ? tp / support : 0;
			return {
				label,
				support,
				precision,
				recall,
				f1: precision + recall ? (2 * precision * recall) / (precision + recall) : 0
			};
		});
		classification = {
			class_labels: classes,
			per_class,
			confusion: { shape: [n, n], values: Array.from(matrix) },
			positive_label: n === 2 ? classes[1]! : null
		};
		if (work.dataset.subgroup_attribute && n === 2) {
			const groups = work.manifest.test_indices.map(
				(i) => work.dataset.subgroup_attribute!.values[i]!
			);
			subgroups = [
				...subgroupMetrics(
					work.dataset.subgroup_attribute.name,
					groups,
					truth,
					web.predictions,
					1,
					'web-ml',
					0.5
				),
				...subgroupMetrics(
					work.dataset.subgroup_attribute.name,
					groups,
					truth,
					ref.predictions,
					1,
					'scikit-learn',
					0.5
				)
			].map((row) => ({ ...row, positive_label: classes[1]! }));
		}
		webMetrics.prediction_agreement = predictionAgreement(web.predictions, ref.predictions);
		if (web.probabilities && ref.probabilities) {
			const distance = probabilityDistance(web.probabilities, ref.probabilities);
			webMetrics.probability_distance_mean = distance.mean;
			webMetrics.probability_distance_max = distance.max;
		} else
			diagnostics.push(
				diagnostic(
					'probability-unavailable',
					'info',
					'Comparable probabilities are unavailable for this case.'
				)
			);
		webMetrics.log_loss = null;
		refMetrics.log_loss = null;
		webMetrics.roc_auc = null;
		refMetrics.roc_auc = null;
		if (web.probabilities && ref.probabilities) {
			const asRows = (values: number[]) =>
				Array.from({ length: truth.length }, (_, i) => {
					const row = values.slice(i * n, (i + 1) * n);
					const sum = row.reduce((a, b) => a + b, 0);
					if (!(sum > 0)) throw new Error('Invalid probability row');
					return row.map((x) => x / sum);
				});
			const w = asRows(web.probabilities),
				r = asRows(ref.probabilities);
			webMetrics.log_loss = logLoss(truth, w, { labels: classes.map((_, i) => i) });
			refMetrics.log_loss = logLoss(truth, r, { labels: classes.map((_, i) => i) });
			if (n === 2 && new Set(truth).size === 2) {
				webMetrics.roc_auc = rocAucScore(
					truth,
					Float64Array.from(w, (x) => x[1]!),
					{ labels: [0, 1] }
				);
				refMetrics.roc_auc = rocAucScore(
					truth,
					Float64Array.from(r, (x) => x[1]!),
					{ labels: [0, 1] }
				);
			}
			if (work.manifest.model_id === 'logistic-regression' && n > 2)
				diagnostics.push(
					diagnostic(
						'normalised-ovr-log-loss',
						'info',
						'Raw OvR sigmoid rows are normalised only for the log-loss projection.'
					)
				);
		} else if (
			n === 2 &&
			new Set(truth).size === 2 &&
			web.decision_scores &&
			ref.decision_scores
		) {
			webMetrics.roc_auc = rocAucScore(truth, Float64Array.from(web.decision_scores), {
				labels: [0, 1]
			});
			refMetrics.roc_auc = rocAucScore(truth, Float64Array.from(ref.decision_scores), {
				labels: [0, 1]
			});
		}
		if (webMetrics.log_loss === null || webMetrics.roc_auc === null)
			diagnostics.push(
				diagnostic(
					'ranking-unavailable',
					'info',
					'Some ranking or probability metrics are unavailable for this case.'
				)
			);
	} else if (work.task === 'regression') {
		const mean = train.reduce((a, b) => a + b, 0) / train.length,
			sd = Math.sqrt(train.reduce((a, b) => a + (b - mean) ** 2, 0) / train.length),
			denominator = sd || 1;
		if (!sd)
			diagnostics.push(
				diagnostic(
					'zero-target-sd',
					'info',
					'Normalised error uses a denominator of 1 because training-target SD is zero.'
				)
			);
		const calculate = (p: readonly number[]) => {
			const mae = meanAbsoluteError(truth, p),
				rmse = rootMeanSquaredError(truth, p);
			return {
				mae,
				rmse,
				normalized_mae: mae / denominator,
				normalized_rmse: rmse / denominator,
				r2: r2Score(truth, p)
			};
		};
		Object.assign(webMetrics, calculate(web.predictions));
		Object.assign(refMetrics, calculate(ref.predictions));
		Object.assign(baseline, calculate(Array.from(meanBaseline(train, truth.length))));
		residuals = residualDiagnostics(truth, web.predictions);
	} else if (work.task === 'clustering') {
		let variance = 0;
		for (let j = 0; j < input.n_features; j++) {
			let mean = 0;
			for (let i = 0; i < input.train_rows; i++)
				mean += input.train_x[i * input.n_features + j]! / input.train_rows;
			for (let i = 0; i < input.train_rows; i++)
				variance +=
					(input.train_x[i * input.n_features + j]! - mean) ** 2 / input.train_rows;
		}
		if (!variance)
			diagnostics.push(
				diagnostic(
					'zero-feature-variance',
					'info',
					'Normalisation uses 1 for zero training feature variance.'
				)
			);
		webMetrics.normalized_inertia = web.heldout_inertia! / input.test_rows / (variance || 1);
		refMetrics.normalized_inertia = ref.heldout_inertia! / input.test_rows / (variance || 1);
	} else {
		let centered = 0;
		for (let j = 0; j < input.n_features; j++) {
			let mean = 0;
			for (let i = 0; i < input.train_rows; i++)
				mean += input.train_x[i * input.n_features + j]! / input.train_rows;
			for (let i = 0; i < input.train_rows; i++)
				centered +=
					(input.train_x[i * input.n_features + j]! - mean) ** 2 /
					(input.train_rows * input.n_features);
		}
		const denominator = Math.sqrt(centered) || 1;
		if (!centered)
			diagnostics.push(
				diagnostic(
					'zero-feature-rms',
					'info',
					'Normalisation uses 1 for zero training centered RMS.'
				)
			);
		webMetrics.normalized_reconstruction_rmse =
			rootMeanSquaredError(input.test_x, web.reconstruction!) / denominator;
		refMetrics.normalized_reconstruction_rmse =
			rootMeanSquaredError(input.test_x, ref.reconstruction!) / denominator;
	}
	for (const value of [
		...Object.values(webMetrics),
		...Object.values(refMetrics),
		...Object.values(baseline)
	])
		if (value !== null && !Number.isFinite(value)) throw new Error('Non-finite metric');
	const differences: Record<string, number | null> = {};
	for (const [name, value] of Object.entries(webMetrics))
		if (name in refMetrics)
			differences[name] =
				value === null || refMetrics[name] === null ? null : value - refMetrics[name]!;
	return {
		webMetrics,
		refMetrics,
		baseline,
		differences,
		classification,
		residuals,
		subgroups,
		diagnostics
	};
}

export async function runQualityEvaluation(
	config: EvaluationOptions,
	dependencies: QualityDependencies = {}
): Promise<{ exitCode: number; records: CaseResultRecord[] }> {
	const clock = dependencies.clock ?? Date.now,
		started = clock(),
		run_id = `quality-${crypto.randomUUID()}`,
		started_utc = new Date().toISOString();
	const controller = new AbortController(),
		interrupt = () => controller.abort();
	process.once('SIGINT', interrupt);
	process.once('SIGTERM', interrupt);
	try {
		const entries = catalogue.filter(
			(e) =>
				e.id !== 'pca-pipeline' && (!config.models.length || config.models.includes(e.id))
		);
		const pairs = entries.flatMap((entry) =>
			(config.datasets.length ? config.datasets : entry.datasets).map((datasetId) => ({
				entry,
				datasetId
			}))
		);
		const datasets = new Map<string, MaterialisedDataset>();
		const externalIds = new Set<string>();
		for (const path of config.datasetManifests) {
			const dataset = await loadDatasetManifest(path),
				existing = datasets.get(dataset.dataset_id);
			if (existing && existing.sha256 !== dataset.sha256)
				throw new Error(`Conflicting dataset ID ${dataset.dataset_id}`);
			datasets.set(dataset.dataset_id, dataset);
			externalIds.add(dataset.dataset_id);
			for (const entry of entries)
				if (
					!pairs.some(
						(p) => p.entry.id === entry.id && p.datasetId === dataset.dataset_id
					)
				)
					pairs.push({ entry, datasetId: dataset.dataset_id });
		}
		for (const { datasetId } of pairs)
			if (!datasets.has(datasetId)) {
				if (
					config.datasets.includes(datasetId) &&
					!syntheticIds.includes(datasetId as (typeof syntheticIds)[number]) &&
					!['iris', 'diabetes', 'wine', 'breast-cancer'].includes(datasetId)
				)
					throw new CliError(`Unknown dataset: ${datasetId}`);
				datasets.set(
					datasetId,
					await materialise(datasetId, config.profile, config.seeds[0]!)
				);
			}
		const preplanned = pairs.flatMap(({ entry, datasetId }) => {
			const dataset = datasets.get(datasetId)!;
			const folds = makeFolds(
				dataset.n_samples,
				config.profile === 'fast' ? 3 : 5,
				config.seeds,
				entry.task === 'classification' && dataset.class_labels ? dataset.y! : undefined
			);
			const multiTarget = entry.task === 'regression' && dataset.target_count > 1;
			return folds.map((fold) => ({
				entry,
				dataset,
				fold,
				multiTarget,
				supported:
					!multiTarget &&
					(entry.datasets.includes(datasetId) ||
						(externalIds.has(datasetId) &&
							(entry.task === dataset.task_type ||
								(['clustering', 'dimensionality-reduction'].includes(entry.task) &&
									dataset.task_type !== 'regression'))))
			}));
		});
		const design = {
			schema_version: 1,
			id: 'quality-v1',
			policy: 'diagnostic-v1',
			profile: config.profile,
			seeds: config.seeds,
			cases: preplanned.map(({ entry, dataset, fold, supported }) => ({
				model_id: entry.id,
				dataset_id: dataset.dataset_id,
				dataset_sha256: dataset.sha256,
				fold,
				supported,
				options: resolvedOptions(entry, fold.train_indices.length, fold.split_seed),
				preprocessing: scaleModels.has(entry.id) ? 'standard-scaling' : 'none'
			}))
		};
		const design_sha256 = await persistDesign(config.output, design);
		for (const dataset of datasets.values())
			await persistEvidence(config.output, 'datasets', dataset, dataset.sha256);
		const work: WorkCase[] = preplanned.map(
			({ entry, dataset, fold, supported, multiTarget }) => {
				const unsupervised =
					entry.task === 'clustering' || entry.task === 'dimensionality-reduction';
				const scaler = scaleModels.has(entry.id)
					? fitStandardScaler(dataset.x, dataset.n_features, fold.train_indices)
					: null;
				const take = (rows: readonly number[]) =>
					scaler
						? applyStandardScaler(dataset.x, dataset.n_features, rows, scaler)
						: Float64Array.from(
								rows.flatMap((i) =>
									dataset.x.slice(
										i * dataset.n_features,
										(i + 1) * dataset.n_features
									)
								)
							);
				const classLabels = entry.task === 'classification' ? dataset.class_labels : null;
				const targets = (rows: number[]) =>
					unsupervised || !dataset.y
						? null
						: rows.flatMap((i) =>
								dataset
									.y!.slice(
										i * dataset.target_count,
										(i + 1) * dataset.target_count
									)
									.map((y) => (classLabels ? classLabels.indexOf(y) : Number(y)))
							);
				const input: MaterialisedInput = {
					schema_version: 1,
					n_features: dataset.n_features,
					target_count: unsupervised ? 0 : dataset.target_count,
					train_rows: fold.train_indices.length,
					test_rows: fold.test_indices.length,
					train_x: Array.from(take(fold.train_indices)),
					test_x: Array.from(take(fold.test_indices)),
					train_y: targets(fold.train_indices),
					test_y: targets(fold.test_indices),
					class_labels: classLabels,
					hash_mode: 'transformed-input',
					stimulus: null
				};
				const input_sha256 = sha256Canonical(input),
					options = resolvedOptions(entry, fold.train_indices.length, fold.split_seed);
				const stub: EvaluationCaseManifest = {
					schema_version: 1,
					id: `${entry.id}/${dataset.dataset_id}/${fold.repeat_index}/${fold.fold_index}`,
					model_id: entry.id,
					family: 'quality',
					dataset_id: dataset.dataset_id,
					dataset_sha256: dataset.sha256,
					design_sha256,
					case_sha256: '',
					input_sha256,
					...fold,
					class_labels: classLabels,
					preprocessing: scaler
						? {
								name: 'standard-scaling',
								fit_scope: 'train-only',
								mean: Array.from(scaler.mean),
								scale: Array.from(scaler.scale),
								ddof: 0
							}
						: { name: 'none', fit_scope: 'none', mean: null, scale: null, ddof: 0 },
					web_ml_options: options.web,
					sklearn_estimator: options.estimator,
					sklearn_options: options.sklearn,
					comparability: supported ? entry.comparability : 'not-comparable',
					exclusion_reason: supported
						? entry.exclusions.join('; ') || null
						: multiTarget
							? 'quality-v1 supports only single-target regression.'
							: 'Pair is outside the quality-v1 comparable schedule.',
					expected_contract: {
						outcome: supported ? 'resolve' : 'unsupported',
						error_code: null,
						specification_refs: ['specification/plans/rigorous-model-evaluation.md']
					},
					stimulus: null,
					metrics:
						entry.task === 'classification'
							? ['accuracy', 'balanced_accuracy', 'macro_f1', 'log_loss', 'roc_auc']
							: entry.task === 'regression'
								? ['mae', 'rmse', 'normalized_mae', 'normalized_rmse', 'r2']
								: entry.task === 'clustering'
									? ['normalized_inertia']
									: ['normalized_reconstruction_rmse'],
					output_shapes: {
						predictions:
							entry.task === 'dimensionality-reduction'
								? [input.test_rows, 2]
								: entry.id === 'mlp-regressor'
									? [input.test_rows, 1]
									: [input.test_rows]
					},
					mapping: {
						id: `quality-v1/${entry.id}`,
						version: '1',
						specification_refs: ['specification/plans/rigorous-model-evaluation.md'],
						exclusions: entry.exclusions
					},
					diagnostics_policy_id: 'diagnostic-v1',
					subgroup_attribute: dataset.subgroup_attribute?.name ?? null,
					notes: ''
				};
				const manifest = { ...stub, case_sha256: caseHash(stub) };
				if (supported) {
					validateCaseManifest(manifest, dataset);
					validateInput(input, input_sha256);
				}
				return { manifest, dataset, input, options, task: entry.task };
			}
		);
		for (const item of work) {
			await persistEvidence(config.output, 'cases', item.manifest, item.manifest.case_sha256);
			await persistEvidence(config.output, 'inputs', item.input, item.manifest.input_sha256);
		}
		const records: CaseResultRecord[] = [],
			webAdapter = dependencies.web ?? defaultWeb,
			refAdapter = dependencies.reference ?? referenceAdapter(config.threads);
		let referenceEnvironment: Record<string, unknown> | undefined;
		for (const item of work) {
			const c = item.manifest,
				record: CaseResultRecord = {
					schema_version: 1,
					run_id,
					id: c.id,
					case_sha256: c.case_sha256,
					design_sha256,
					input_sha256: c.input_sha256,
					model_id: c.model_id,
					family: 'quality',
					dataset_id: c.dataset_id,
					dataset_sha256: c.dataset_sha256,
					split_seed: c.split_seed,
					fold_index: c.fold_index,
					repeat_index: c.repeat_index,
					comparability: c.comparability,
					status: 'pass',
					reason: null,
					diagnostics: [],
					web_ml_metrics: {},
					sklearn_metrics: null,
					baseline_metrics: null,
					paired_differences: null,
					error_measures: null,
					classification: null,
					residuals: null,
					subgroup_metrics: null,
					predictions_ref: null
				};
			if (c.comparability === 'not-comparable') {
				record.status = 'not-comparable';
				record.reason = c.exclusion_reason;
			} else if (controller.signal.aborted || clock() - started >= config.maxRuntimeMs) {
				record.status = 'error';
				record.reason = controller.signal.aborted ? 'interrupted' : 'budget-exceeded';
			} else
				try {
					const caseStart = clock(),
						timeout = () =>
							Math.max(
								1,
								Math.min(
									config.caseTimeoutMs - (clock() - caseStart),
									config.maxRuntimeMs - (clock() - started)
								)
							);
					const web = await webAdapter(item, timeout(), controller.signal);
					validatePrediction(web, item);
					const reference = await refAdapter(item, timeout(), controller.signal);
					validatePrediction(reference, item);
					if (reference.environment?.sklearn !== '1.9.1')
						throw new Error(
							'Reference scikit-learn version mismatch or missing metadata'
						);
					referenceEnvironment ??= reference.environment;
					const values = metrics(item, web, reference);
					record.web_ml_metrics = values.webMetrics;
					record.sklearn_metrics = values.refMetrics;
					record.baseline_metrics = values.baseline;
					record.paired_differences = values.differences;
					record.classification = values.classification;
					record.residuals = values.residuals;
					record.subgroup_metrics = values.subgroups;
					record.diagnostics = values.diagnostics;
					if (
						typeof reference.environment.stderr === 'string' &&
						reference.environment.stderr
					) {
						record.status = 'warn';
						record.diagnostics.push(
							diagnostic('reference-stderr', 'warn', reference.environment.stderr)
						);
					}
					record.error_measures = {
						prediction_agreement: values.webMetrics.prediction_agreement ?? null,
						probability_distance_mean:
							values.webMetrics.probability_distance_mean ?? null,
						probability_distance_max: values.webMetrics.probability_distance_max ?? null
					};
					record.predictions_ref = `predictions/${c.case_sha256}.json`;
					await Bun.write(
						`${config.output}/${record.predictions_ref}`,
						canonicalJson({
							schema_version: 1,
							case_sha256: c.case_sha256,
							source_row_indices: c.test_indices,
							targets: item.input.test_y,
							class_labels: item.input.class_labels,
							web_ml: web,
							sklearn: reference
						}) + '\n'
					);
				} catch (error) {
					record.status = 'error';
					record.reason = error instanceof Error ? error.message : String(error);
					record.diagnostics.push(diagnostic('case-error', 'error', record.reason));
				}
			records.push(record);
		}
		const summaries = [];
		for (const pair of pairs)
			for (const metric of work.find(
				(w) =>
					w.manifest.model_id === pair.entry.id &&
					w.manifest.dataset_id === pair.datasetId
			)?.manifest.metrics ?? []) {
				const subset = records.filter(
						(r) => r.model_id === pair.entry.id && r.dataset_id === pair.datasetId
					),
					rows = subset.map((r) => {
						const c = work.find((w) => w.manifest.id === r.id)!.manifest;
						return {
							id: r.id,
							web: r.web_ml_metrics[metric] ?? null,
							sklearn: r.sklearn_metrics?.[metric] ?? null,
							n_train: c.train_indices.length,
							n_test: c.test_indices.length,
							status: r.status
						};
					});
				const rope = diagnosticThresholds[metric] ?? 0;
				const baseSummary = pairedSummary(rows, rope, {
					design_sha256,
					model_id: pair.entry.id,
					dataset_sha256: datasets.get(pair.datasetId)!.sha256,
					mapping_id: `quality-v1/${pair.entry.id}`,
					metric,
					preprocessing: scaleModels.has(pair.entry.id) ? 'standard-scaling' : 'none'
				});
				const summary =
					metric in diagnosticThresholds
						? baseSummary
						: {
								...baseSummary,
								status:
									baseSummary.status === 'incomplete'
										? ('incomplete' as const)
										: ('not-defined' as const),
								corrected: null,
								bayesian: null,
								diagnostics: [
									diagnostic(
										'descriptive-only',
										'info',
										'This metric is descriptive and has no preregistered ROPE.'
									)
								]
							};
				summaries.push(summary);
				const count = subset.reduce(
						(s, r) => s + work.find((w) => w.manifest.id === r.id)!.input.test_rows,
						0
					),
					agreement = count
						? subset.reduce(
								(s, r) =>
									s +
									(r.error_measures?.prediction_agreement ?? 0) *
										work.find((w) => w.manifest.id === r.id)!.input.test_rows,
								0
							) / count
						: undefined,
					maxProb = Math.max(
						...subset.map((r) => r.error_measures?.probability_distance_max ?? 0)
					);
				for (const warning of groupWarnings(
					metric,
					summary,
					metric === 'accuracy' ? agreement : undefined,
					metric === 'accuracy' ? maxProb : undefined
				))
					for (const r of subset)
						if (r.status === 'pass' || r.status === 'warn') {
							r.status = 'warn';
							r.diagnostics.push(diagnostic('diagnostic-v1', 'warn', warning));
						}
			}
		const datasetRefs = [...datasets.values()].map((d) => ({
			id: d.dataset_id,
			sha256: d.sha256,
			path: `datasets/${d.sha256}.json`
		}));
		const manifest = collectRunManifest({
			run_id,
			family: 'quality',
			started_utc,
			command: process.argv.slice(1),
			resolved_config: { ...config },
			threads: {
				requested_native: config.threads,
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
			datasets: datasetRefs,
			cases: work.map(({ manifest: c }) => ({
				id: c.id,
				case_sha256: c.case_sha256,
				path: `cases/${c.case_sha256}.json`
			})),
			design_sha256,
			metric_policy_version: 'diagnostic-v1',
			source_runs: []
		});
		for (const key of ['python', 'numpy', 'scipy', 'sklearn'] as const)
			if (typeof referenceEnvironment?.[key] === 'string')
				manifest.environment[key] = referenceEnvironment[key] as string;
		if (Array.isArray(referenceEnvironment?.threadpools)) {
			const counts = referenceEnvironment.threadpools
				.map((p: unknown) =>
					typeof p === 'object' && p !== null && 'num_threads' in p
						? Number(p.num_threads)
						: NaN
				)
				.filter(Number.isFinite);
			if (counts.length) manifest.threads.effective_native = Math.max(...counts);
		}
		await Bun.write(`${config.output}/manifest.json`, canonicalJson(manifest) + '\n');
		await Bun.write(
			`${config.output}/cases.jsonl`,
			records.map(canonicalJson).join('\n') + '\n'
		);
		await Bun.write(
			`${config.output}/paired-summaries.json`,
			canonicalJson({ schema_version: 1, summaries }) + '\n'
		);
		const csv: Record<string, unknown>[] = [];
		for (const r of records) {
			const before = csv.length;
			for (const [implementation, values] of [
				['web-ml', r.web_ml_metrics],
				['scikit-learn', r.sklearn_metrics],
				['baseline', r.baseline_metrics],
				['paired-diff', r.paired_differences]
			] as const)
				if (values)
					for (const [metric, value] of Object.entries(values))
						csv.push({ ...r, implementation, metric, value });
			if (csv.length === before)
				csv.push({ ...r, implementation: 'web-ml', metric: 'availability', value: null });
		}
		await Bun.write(`${config.output}/summary.csv`, csvRows(csv));
		const escape = (value: unknown) =>
			String(value ?? '')
				.replaceAll('&', '&amp;')
				.replaceAll('<', '&lt;')
				.replaceAll('>', '&gt;')
				.replaceAll('|', '\\|')
				.replaceAll('\n', ' ');
		const lines = [
			`# Paired quality evaluation`,
			``,
			`Run: ${escape(run_id)}`,
			``,
			`Differences are web-ml minus scikit-learn. Provisional thresholds are diagnostics, not equivalence claims.`,
			``,
			`| Model | Dataset | Fold | Status | Reason |`,
			`| --- | --- | --- | --- | --- |`,
			...records.map(
				(r) =>
					`| ${escape(r.model_id)} | ${escape(r.dataset_id)} | ${r.repeat_index}/${r.fold_index} | ${r.status} | ${escape(
						r.reason ??
							r.diagnostics
								.filter(
									(d) =>
										d.severity === 'warn' ||
										d.severity === 'fail' ||
										d.severity === 'error'
								)
								.map((d) => d.message)
								.join('; ')
					)} |`
			),
			``,
			`## Fold metrics and baselines`,
			``,
			`| Model | Dataset | Fold | Web-ml | scikit-learn | Baseline | Difference |`,
			`| --- | --- | --- | --- | --- | --- | --- |`,
			...records
				.filter((r) => r.sklearn_metrics)
				.map(
					(r) =>
						`| ${escape(r.model_id)} | ${escape(r.dataset_id)} | ${r.repeat_index}/${r.fold_index} | ${escape(JSON.stringify(r.web_ml_metrics))} | ${escape(JSON.stringify(r.sklearn_metrics))} | ${escape(JSON.stringify(r.baseline_metrics))} | ${escape(JSON.stringify(r.paired_differences))} |`
				),
			``,
			`## Paired summaries`,
			``,
			...summaries.map(
				(s) =>
					`- ${escape(s.group.model_id)} / ${escape(s.group.metric)}: ${s.status}, mean ${s.mean}, SD ${s.sd}, median ${s.median}, IQR ${s.q1}–${s.q3}, ROPE ${s.rope}; corrected ${JSON.stringify(s.corrected)}; Bayesian ${JSON.stringify(s.bayesian)}`
			),
			``,
			`## Descriptive subgroup statistics`,
			``,
			`Subgroup statistics are descriptive and do not constitute a fairness assessment.`,
			``,
			...records.flatMap((r) =>
				(r.subgroup_metrics ?? []).map(
					(s) =>
						`- ${escape(r.model_id)} / ${escape(r.dataset_id)} / ${escape(s.attribute)}=${escape(s.value)} (${escape(s.implementation)}): n=${s.count}, PPR=${s.ppr}, TPR=${s.tpr}, FPR=${s.fpr}.`
				)
			)
		];
		await Bun.write(`${config.output}/report.md`, lines.join('\n') + '\n');
		return {
			exitCode: records.some((r) => r.status === 'fail' || r.status === 'error') ? 1 : 0,
			records
		};
	} finally {
		process.removeListener('SIGINT', interrupt);
		process.removeListener('SIGTERM', interrupt);
	}
}

export async function qualityOutput(
	config: EvaluationOptions,
	result: Awaited<ReturnType<typeof runQualityEvaluation>>
): Promise<string> {
	return config.format === 'json'
		? JSON.stringify({ schema_version: 1, ...result }) + '\n'
		: await Bun.file(
				`${config.output}/${config.format === 'csv' ? 'summary.csv' : 'report.md'}`
			).text();
}

if (import.meta.main) {
	if (process.argv.includes('--case-worker')) {
		try {
			const input = await Bun.stdin.text();
			const result = await webCase(JSON.parse(input) as WorkCase);
			await Bun.stdout.write(JSON.stringify(result) + '\n');
			process.exit(0);
		} catch (error) {
			await Bun.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
			process.exit(1);
		}
	} else {
		try {
			const config = parseCli('quality', Bun.argv.slice(2));
			if (config.help) {
				await Bun.stdout.write(
					'Usage: bun run evaluation:quality -- [--model ID] [--dataset ID] [--dataset-manifest PATH] [--profile fast|dissertation] [--seed N] [--output DIR] [--format json|csv|md] [--max-runtime-ms N] [--threads N]\n'
				);
				process.exit(0);
			}
			const result = await runQualityEvaluation(config);
			await Bun.stdout.write(await qualityOutput(config, result));
			process.exit(result.exitCode);
		} catch (error) {
			await Bun.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
			process.exit(
				error && typeof error === 'object' && 'exitCode' in error
					? Number(error.exitCode)
					: 1
			);
		}
	}
}
