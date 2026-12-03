import { array } from 'numpy-ts/core';
import {
	classifierCases,
	checkClassifierCoverage,
	type ClassifierId
} from './sklearn-reference/classifier-cases';
import { categoricalTrainingData, numericTrainingData } from '../test/datasets/training-data';
import {
	compareNumericArrays,
	compareClassifier,
	compareClassifierParameters,
	centreClassifierParameters,
	compareBinaryMargins,
	readBinaryMarginTensor,
	type CaseIdentity,
	parseReferenceOutput,
	compareRegressor,
	compareKMeans,
	comparePca,
	compareTreeInspection,
	pcaProjector,
	checkFullCatalogueCoverage,
	type ClassifierReference,
	type ExtendedReference,
	type ReferenceCaseOutput
} from './sklearn-reference/compare';
import { extendedCases, type ExtendedCase } from './sklearn-reference/extended-cases';
import type { TrainingRequest } from '../src/training/types';
import {
	sha256Canonical,
	canonicalJson,
	datasetHash,
	collectRunManifest,
	nonQualityResultFields,
	type Label,
	type MaterialisedDataset
} from './evaluation/manifest';

interface TensorLike {
	readonly data: ArrayLike<number>;
	readonly shape: readonly number[];
}
interface ExtendedModel {
	predict(x: number[][]): TensorLike;
	transform(x: number[][]): TensorLike;
	inverseTransform(x: TensorLike): TensorLike;
	coef_?: TensorLike | null;
	intercept_?: number;
	labels_?: TensorLike | null;
	inertia_?: number;
	components_?: TensorLike | null;
	explained_variance_?: TensorLike | null;
	explained_variance_ratio_?: TensorLike | null;
	singular_values_?: TensorLike | null;
	nLeaves_?: number;
	costComplexityPruningPath?: () => {
		ccpAlphas: ArrayLike<number>;
		impurities: ArrayLike<number>;
	};
	dispose?: () => void;
}

const OLS_ID = 'linear-regression';

interface BenchmarkCase {
	readonly caseId: string;
	readonly description: string;
	readonly fitIntercept: boolean;
	readonly rankDeficient: boolean;
	readonly xTrain: readonly (readonly number[])[];
	readonly yTrain: readonly number[];
	readonly xPredict: readonly (readonly number[])[];
	readonly atol: number;
	readonly rtol: number;
}

interface CaseResult {
	readonly caseId: string;
	readonly description: string;
	readonly fitIntercept: boolean;
	readonly rankDeficient: boolean;
	readonly passed: boolean;
	readonly tolerances: { readonly atol: number; readonly rtol: number };
	readonly comparisons: Readonly<Record<string, ComparisonReport>>;
}

interface ComparisonReport {
	readonly passed: boolean;
	readonly maxAbsoluteError: number | string;
	readonly maxThresholdRatio: number | string;
	readonly valueCount: number;
}

const fullRankFeatures = [
	[0, 0],
	[1, 0],
	[0, 1],
	[2, 1],
	[1, 3],
	[3, 2],
	[4, -1]
] as const;

export const benchmarkCases: readonly BenchmarkCase[] = [
	{
		caseId: 'full-rank-intercept',
		description: 'Well-conditioned full-rank OLS with a learned intercept.',
		fitIntercept: true,
		rankDeficient: false,
		xTrain: fullRankFeatures,
		yTrain: [5, 7, 2, 6, -2, 5, 16],
		xPredict: [
			[0.5, 2],
			[4, 0],
			[-2, 1]
		],
		atol: 1e-9,
		rtol: 1e-9
	},
	{
		caseId: 'full-rank-no-intercept',
		description: 'Well-conditioned full-rank OLS with the intercept disabled.',
		fitIntercept: false,
		rankDeficient: false,
		xTrain: fullRankFeatures,
		yTrain: [0, 2, -3, 1, -7, 0, 11],
		xPredict: [
			[0.5, 2],
			[4, 0],
			[-2, 1]
		],
		atol: 1e-9,
		rtol: 1e-9
	},
	{
		caseId: 'rank-deficient',
		description: 'Collinear feature columns; compare fitted predictions and residuals only.',
		fitIntercept: true,
		rankDeficient: true,
		xTrain: [
			[1, 2],
			[2, 4],
			[3, 6],
			[4, 8],
			[5, 10]
		],
		yTrain: [1, 1.5, 4, 4.5, 7],
		xPredict: [
			[0.5, 1],
			[6, 12],
			[-2, -4]
		],
		atol: 1e-8,
		rtol: 1e-8
	}
];

async function main(): Promise<void> {
	const { modelId, legacy, output } = parseArguments(Bun.argv.slice(2));
	checkClassifierCoverage(classifierCases.map((testCase) => testCase.worker.algorithm));
	checkFullCatalogueCoverage([
		OLS_ID,
		...classifierCases.map((c) => c.worker.algorithm),
		...extendedCases.map((c) => c.model_id)
	]);
	const ols = !modelId || modelId === OLS_ID ? benchmarkCases : [];
	const classifiers = classifierCases.filter(
		(testCase) =>
			(!legacy || !testCase.expandedOnly) &&
			(!modelId || testCase.worker.algorithm === modelId)
	);
	const extended = legacy ? [] : extendedCases.filter((c) => !modelId || c.model_id === modelId);
	const cases = [
		...ols.map((testCase) => ({
			...(!legacy ? { reference_kind: 'ols' as const } : {}),
			model_id: OLS_ID,
			case_id: testCase.caseId,
			x_train: testCase.xTrain,
			y_train: testCase.yTrain,
			x_predict: testCase.xPredict,
			reference_options: { fit_intercept: testCase.fitIntercept }
		})),
		...classifiers.map((testCase) => ({
			...(!legacy ? { reference_kind: 'classifier' as const } : {}),
			model_id: testCase.worker.algorithm,
			case_id: testCase.caseId,
			x_train: testCase.xTrain,
			y_train: testCase.yTrain,
			x_predict: testCase.xPredict,
			reference_options: testCase.referenceOptions,
			compare_probabilities: testCase.probabilityTolerance !== null,
			compare_ovr_heads: testCase.ovrHeadOrder !== undefined,
			compare_margins: testCase.margin !== undefined,
			...(testCase.parameters ? { compare_parameters: true } : {}),
			tree_inspection: testCase.treeInspection === true
		})),
		...extended
	];
	const referenceOutput = await runReferenceProcess(cases, !legacy);
	// Installs the Bun bridges around the real production orchestrator and compute workers.
	await import('../test/setup');
	const caseResults = [];
	const rawWorker: Record<string, unknown> = {};
	for (const reference of referenceOutput.cases) {
		try {
			if ('reference_kind' in reference) {
				const fixture = extended.find(
					(c) => c.model_id === reference.model_id && c.case_id === reference.case_id
				);
				if (!fixture) throw new Error('Unknown extended reference');
				caseResults.push(await compareExtendedCase(fixture, reference, rawWorker));
				continue;
			}
			if (!('classes' in reference)) {
				const testCase = ols.find((item) => item.caseId === reference.case_id)!;
				caseResults.push({
					modelId: OLS_ID,
					workerOptions: {
						solver: 'ols',
						penalty: 'none',
						fitIntercept: testCase.fitIntercept
					},
					referenceOptions: { fit_intercept: testCase.fitIntercept },
					...(await compareCase(testCase, reference, rawWorker))
				});
				continue;
			}
			const testCase = classifiers.find(
				(item) =>
					item.worker.algorithm === reference.model_id &&
					item.caseId === reference.case_id
			)!;
			caseResults.push(await compareClassifierCase(testCase, reference, rawWorker));
		} catch (error) {
			if (legacy) throw error;
			const message = error instanceof Error ? error.message : String(error);
			rawWorker[`${reference.model_id}/${reference.case_id}`] = { error: message };
			caseResults.push({
				modelId: reference.model_id,
				caseId: reference.case_id,
				passed: false,
				error: message
			});
		}
	}
	const passed = caseResults.every((result) => result.passed);
	const report = buildReport(modelId, legacy, referenceOutput.sklearn_version, caseResults);
	if (output) {
		const clean = (value: unknown): unknown => JSON.parse(JSON.stringify(value)) as unknown;
		const fixtures = cases.map((c) => ({
			...c,
			source_fixture:
				ols.find((x) => c.model_id === OLS_ID && c.case_id === x.caseId) ??
				classifiers.find(
					(x) => c.model_id === x.worker.algorithm && c.case_id === x.caseId
				) ??
				extended.find((x) => c.model_id === x.model_id && c.case_id === x.case_id)
		}));
		const design = clean({ schema_version: 1, family: 'numerical', cases: fixtures });
		const design_sha256 = sha256Canonical(design),
			run_id = `numerical-${crypto.randomUUID()}`;
		await Bun.write(`${output}/design.json`, canonicalJson(design) + '\n');
		const records = [],
			datasetRefs: { id: string; sha256: string; path: string }[] = [];
		for (let i = 0; i < cases.length; i++) {
			const item = cases[i]!,
				x = item.x_train,
				y = item.y_train,
				p = x[0]!.length;
			const task =
				item.model_id === 'pca'
					? 'dimensionality-reduction'
					: item.model_id === 'k-means'
						? 'clustering'
						: classifierCases.some(
									(c) => c.worker.algorithm === (item.model_id as never)
							  )
							? 'classification'
							: 'regression';
			const labels = task === 'classification' && y ? [...new Set(y as Label[])] : null;
			const datasetBase: MaterialisedDataset = {
				schema_version: 1,
				dataset_id: `${item.model_id}/${item.case_id}/training`,
				task_type: task,
				sha256: '',
				n_samples: x.length,
				n_features: p,
				target_count: y ? 1 : 0,
				feature_names: Array.from({ length: p }, (_, j) => `x${j}`),
				target_name: 'target',
				class_labels: labels,
				x: x.flat(),
				y: y ? ([...y] as Label[]) : null,
				subgroup_attribute: null,
				provenance: {
					source: 'pre-registered numerical fixture',
					license: 'repository license',
					generator_seed: null,
					notes: 'Training rows only; prediction query has no supplied ground truth.',
					limitations: 'Small deterministic numerical fixture.'
				}
			};
			const dataset = { ...datasetBase, sha256: datasetHash(datasetBase) };
			await Bun.write(
				`${output}/datasets/${dataset.sha256}.json`,
				canonicalJson(dataset) + '\n'
			);
			datasetRefs.push({
				id: dataset.dataset_id,
				sha256: dataset.sha256,
				path: `datasets/${dataset.sha256}.json`
			});
			const input = {
					schema_version: 1,
					mode: 'numerical-fixture',
					training_dataset_sha256: dataset.sha256,
					query_shape: [item.x_predict.length, p],
					query: item.x_predict.flat()
				},
				input_sha256 = sha256Canonical(input);
			await Bun.write(`${output}/inputs/${input_sha256}.json`, canonicalJson(input) + '\n');
			const fixture = clean({
					schema_version: 1,
					...fixtures[i]!,
					dataset_sha256: dataset.sha256,
					input_sha256,
					design_sha256
				}) as { model_id: string; case_id: string },
				case_sha256 = sha256Canonical(fixture),
				identity = `${fixture.model_id}/${fixture.case_id}`;
			await Bun.write(`${output}/cases/${case_sha256}.json`, canonicalJson(fixture) + '\n');
			const evidence = clean({
				schema_version: 1,
				fixture_sha256: case_sha256,
				reference: referenceOutput.cases[i],
				worker: rawWorker[identity],
				comparison: caseResults[i]
			});
			await Bun.write(
				`${output}/predictions/${case_sha256}.json`,
				canonicalJson(evidence) + '\n'
			);
			records.push({
				...nonQualityResultFields(),
				schema_version: 1,
				run_id,
				id: fixture.case_id,
				model_id: fixture.model_id,
				dataset_id: dataset.dataset_id,
				family: 'numerical',
				case_sha256,
				dataset_sha256: dataset.sha256,
				input_sha256,
				design_sha256,
				status: caseResults[i]!.passed ? 'pass' : 'fail',
				reason: caseResults[i]!.passed ? null : 'numerical comparison failed',
				diagnostics: [],
				predictions_ref: `predictions/${case_sha256}.json`
			});
		}
		const manifest = collectRunManifest({
			run_id,
			family: 'numerical',
			started_utc: new Date().toISOString(),
			command: Bun.argv.slice(1),
			resolved_config: { modelId: modelId ?? 'all', legacy: false },
			threads: {
				requested_native: 'unknown',
				effective_native: 'unknown',
				web_ml_policy: 'dynamic maximum four',
				hardware_concurrency: 'unknown'
			},
			profile: 'numerical',
			seeds: [],
			budgets: { run_ms: 0, case_ms: 0, teardown_ms: 0 },
			datasets: datasetRefs,
			cases: records.map((r) => ({
				id: r.id,
				case_sha256: r.case_sha256,
				path: `cases/${r.case_sha256}.json`
			})),
			design_sha256,
			metric_policy_version: 'numerical-case-tolerances-v1',
			source_runs: []
		});
		manifest.environment.sklearn = referenceOutput.sklearn_version;
		await Bun.write(`${output}/manifest.json`, canonicalJson(manifest) + '\n');
		await Bun.write(`${output}/cases.jsonl`, records.map(canonicalJson).join('\n') + '\n');
	}
	await Bun.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
	if (!passed) process.exitCode = 1;
}

export function buildReport(
	modelId: string | undefined,
	legacy: boolean,
	version: string,
	cases: readonly { passed: boolean }[]
) {
	return {
		...(!legacy ? { schema_version: 1, suite: 'all-model-differential' } : {}),
		modelId: modelId ?? 'all',
		scikitLearnVersion: version,
		configuration:
			modelId === OLS_ID && legacy
				? { solver: 'ols', penalty: 'none', fitIntercept: 'case-specific' }
				: undefined,
		caseCount: cases.length,
		passed: cases.every((result) => result.passed),
		cases
	};
}

/**
 * Reject a multinomial differential fixture whose reference cannot test the implementation.
 *
 * @param caseId - Case identifier used in the error message.
 * @param reference - Scikit-learn probabilities and parameters.
 * @param parameters - The case's parameter-comparison settings.
 * @throws {Error} If a probability row has a near-tied top two, no centred coefficient is large
 * enough to test parameters, or a requested zero-pattern check lacks zero or non-zero coefficients.
 * @example
 * ```ts
 * assertNonDegenerateMultinomialReference('case', reference, { tolerance: 1e-5, centreCoefficients: true });
 * ```
 */
export function assertNonDegenerateMultinomialReference(
	caseId: string,
	reference: Pick<ClassifierReference, 'probabilities' | 'coefficients' | 'intercepts'>,
	parameters: NonNullable<(typeof classifierCases)[number]['parameters']>
): void {
	const degenerate = (reason: string): never => {
		throw new Error(`Multinomial differential case ${caseId} is degenerate: ${reason}.`);
	};
	for (const row of reference.probabilities ?? []) {
		const [first = 0, second = 0] = [...row].sort((left, right) => right - left);
		if (first - second < 1e-3)
			degenerate('a reference probability row has near-tied top two classes');
	}
	if (!reference.coefficients || !reference.intercepts)
		return degenerate('the reference carries no parameters');
	const centred = centreClassifierParameters(
		{ coefficients: reference.coefficients, intercepts: reference.intercepts },
		parameters.centreCoefficients
	).coefficients.flat();
	if (!centred.some((value) => Math.abs(value) >= 100 * parameters.tolerance))
		degenerate('no reference coefficient is large enough to test parameters');
	if (parameters.zeroPatternThreshold !== undefined) {
		const threshold = parameters.zeroPatternThreshold;
		if (
			!centred.some((value) => Math.abs(value) > threshold) ||
			!centred.some((value) => Math.abs(value) <= threshold)
		)
			degenerate(
				'the zero-pattern check needs both non-zero and zero reference coefficients'
			);
	}
}

async function compareClassifierCase(
	testCase: (typeof classifierCases)[number],
	reference: ClassifierReference,
	rawWorker: Record<string, unknown>
) {
	try {
		if (testCase.parameters)
			assertNonDegenerateMultinomialReference(
				testCase.caseId,
				reference,
				testCase.parameters
			);
		const { createTrainingClient } = await import('../src/training/training-client');
		const features = array(testCase.xTrain);
		const classLabels = testCase.ovrHeadOrder;
		const training = classLabels
			? {
					classLabels,
					data: numericTrainingData(
						features,
						array(testCase.yTrain.map((label) => classLabels.indexOf(label)))
					)
				}
			: categoricalTrainingData(features, testCase.yTrain);
		const run = createTrainingClient().train<ClassifierId>({ ...testCase.worker, ...training });
		const [{ model }] = await Promise.all([run.result, drainEvents(run.events)]);
		const tensor =
			testCase.probabilityTolerance === null
				? undefined
				: model.predictProba(testCase.xPredict);
		if (
			tensor &&
			(tensor.ndim !== 2 ||
				tensor.shape[0] !== testCase.xPredict.length ||
				tensor.shape[1] !== model.classes_.length)
		)
			throw new Error(`Worker returned unexpected probability shape [${tensor.shape}].`);
		const actual = {
			classes: model.classes_,
			predictions: model.predict(testCase.xPredict),
			probabilities:
				tensor &&
				testCase.xPredict.map((_, row) =>
					model.classes_.map((_, col) => Number(tensor.get([row, col])))
				)
		};
		rawWorker[`${reference.model_id}/${testCase.caseId}`] = actual;
		const comparisons = compareClassifier(
			actual,
			reference,
			testCase.yTrain,
			testCase.xPredict.length,
			testCase.probabilityTolerance
		);
		let treeInspection;
		if (testCase.treeInspection) {
			if (!('costComplexityPruningPath' in model) || !('nLeaves_' in model))
				throw new Error('Missing tree inspection.');
			const path = model.costComplexityPruningPath();
			const observed = {
				nLeaves: model.nLeaves_,
				ccpAlphas: path.ccpAlphas,
				impurities: path.impurities
			};
			(
				rawWorker[`${reference.model_id}/${testCase.caseId}`] as Record<string, unknown>
			).treeInspection = observed;
			treeInspection = compareTreeInspection(reference, observed, {
				atol: 1e-9,
				rtol: 1e-9,
				comparePath: testCase.referenceOptions.ccp_alpha === 0
			});
		}
		if (classLabels) {
			if (
				classLabels.some((label, col) => actual.classes[col] !== label) ||
				classLabels.every((label, col) => reference.classes[col] === label)
			)
				throw new Error('OvR fixture must exercise the requested reordered class axis.');
			if (
				new Set(reference.predictions).size !== classLabels.length ||
				!reference.probabilities?.some(
					(row) => Math.abs(1 - row.reduce((sum, p) => sum + p, 0)) > 1e-3
				)
			)
				throw new Error(
					'OvR holdouts must predict every class and distinguish raw from normalised probabilities.'
				);
		}
		let margins;
		if (testCase.margin) {
			if (!('decisionFunction' in model))
				throw new Error('Worker model has no decision function.');
			const raw = readBinaryMarginTensor(
				model.decisionFunction(testCase.xPredict),
				testCase.xPredict.length
			);
			(
				rawWorker[`${reference.model_id}/${testCase.caseId}`] as Record<string, unknown>
			).margins = raw;
			margins = compareBinaryMargins(
				{ ...actual, margins: raw },
				reference,
				testCase.xPredict.length,
				testCase.margin.positiveLabel,
				testCase.margin.tolerance
			);
		}
		let parameters;
		if (testCase.parameters) {
			if (
				!('coef_' in model) ||
				!('intercept_' in model) ||
				!model.coef_ ||
				!model.intercept_
			)
				throw new Error('Worker model has no fitted parameters.');
			const coefficientTensor = model.coef_;
			const interceptTensor = model.intercept_;
			const observed = {
				classes: model.classes_,
				coefficients: model.classes_.map((_, row) =>
					Array.from({ length: coefficientTensor.shape[1]! }, (_, column) =>
						Number(coefficientTensor.get([row, column]))
					)
				),
				intercepts: model.classes_.map((_, row) => Number(interceptTensor.get([row])))
			};
			(
				rawWorker[`${reference.model_id}/${testCase.caseId}`] as Record<string, unknown>
			).parameters = observed;
			parameters = compareClassifierParameters(
				observed,
				{
					classes: reference.classes,
					coefficients: reference.coefficients!,
					intercepts: reference.intercepts!
				},
				testCase.parameters
			);
		}
		return {
			modelId: reference.model_id,
			caseId: testCase.caseId,
			workerOptions: testCase.worker.options,
			referenceOptions: testCase.referenceOptions,
			passed:
				comparisons.labels.passed &&
				(treeInspection?.passed ?? true) &&
				(comparisons.probabilities?.passed ?? true) &&
				(margins?.passed ?? true) &&
				(parameters?.passed ?? true),
			comparisons: {
				treeInspection,
				labels: comparisons.labels,
				probabilities: comparisons.probabilities && {
					atol: comparisons.probabilities.atol,
					rtol: comparisons.probabilities.rtol,
					...toComparisonReport(comparisons.probabilities)
				},
				margins: margins && {
					positiveLabel: testCase.margin?.positiveLabel,
					atol: margins.atol,
					rtol: margins.rtol,
					...toComparisonReport(margins)
				},
				parameters: parameters && {
					tolerance: testCase.parameters!.tolerance,
					coefficients: toComparisonReport(parameters.coefficients),
					intercepts: toComparisonReport(parameters.intercepts),
					zeroPattern: parameters.zeroPattern,
					referenceNonZeroCoefficients: reference
						.coefficients!.flat()
						.filter(
							(value) =>
								Math.abs(value) > (testCase.parameters!.zeroPatternThreshold ?? 0)
						).length
				}
			}
		};
	} catch (error) {
		throw new Error(
			`${reference.model_id}/${testCase.caseId}: ${error instanceof Error ? error.message : String(error)}`
		);
	}
}

async function compareExtendedCase(
	testCase: ExtendedCase,
	reference: ExtendedReference,
	rawWorker: Record<string, unknown>
) {
	const { createTrainingClient } = await import('../src/training/training-client');
	const x = testCase.x_train;
	const data = testCase.y_train
		? numericTrainingData(array(x), array(testCase.y_train))
		: {
				sampleCount: x.length,
				featureCount: x[0]!.length,
				targetCount: 0,
				batches: (async function* () {
					yield { rowCount: x.length, features: Float64Array.from(x.flat()) };
				})()
			};
	const run = createTrainingClient().train({
		algorithm: testCase.model_id,
		options: testCase.worker_options,
		data
	} as unknown as TrainingRequest);
	const [result] = await Promise.all([run.result, drainEvents(run.events)]);
	if (!('model' in result)) throw new Error('Unexpected tuning result');
	const model = result.model as unknown as ExtendedModel;
	try {
		const values = (tensor: TensorLike | null | undefined): number[] => {
			if (!tensor) throw new Error('Missing model tensor');
			return Array.from(tensor.data, Number);
		};
		const comparisons: Record<string, unknown> = {};
		let passed = true;
		const check = (
			name: string,
			actual: number[],
			expected: readonly number[],
			expectedLength = expected.length
		) => {
			const comparison = compareRegressor(
				actual,
				expected,
				expectedLength,
				testCase.atol,
				testCase.rtol
			);
			comparisons[name] = toComparisonReport(comparison);
			passed &&= comparison.passed;
		};
		if (testCase.reference_kind === 'pca') {
			const components = model.components_;
			if (!components || components.shape[0] !== 2 || components.shape[1] !== 3)
				throw new Error('Invalid PCA component shape');
			const projector = pcaProjector(values(components), 2, 3);
			const reconstruction = values(
				model.inverseTransform(model.transform(testCase.x_predict))
			);
			const actual = {
				explained_variance: values(model.explained_variance_),
				explained_variance_ratio: values(model.explained_variance_ratio_),
				singular_values: values(model.singular_values_),
				reconstruction,
				projector: Array.from(projector)
			};
			rawWorker[`${testCase.model_id}/${testCase.case_id}`] = actual;
			if (
				!reference.explained_variance ||
				!reference.explained_variance_ratio ||
				!reference.singular_values ||
				!reference.reconstruction ||
				!reference.projector
			)
				throw new Error('Missing PCA reference fields');
			if (
				actual.explained_variance.length !== 2 ||
				actual.explained_variance_ratio.length !== 2 ||
				actual.singular_values.length !== 2 ||
				actual.reconstruction.length !== 6 ||
				actual.projector.length !== 9 ||
				reference.explained_variance.length !== 2 ||
				reference.explained_variance_ratio.length !== 2 ||
				reference.singular_values.length !== 2 ||
				reference.reconstruction.length !== 6 ||
				reference.projector.length !== 9
			)
				throw new Error('Invalid PCA output shape');
			for (const [name, cmp] of Object.entries(
				comparePca(
					actual,
					{
						explained_variance: reference.explained_variance,
						explained_variance_ratio: reference.explained_variance_ratio,
						singular_values: reference.singular_values,
						reconstruction: reference.reconstruction,
						projector: reference.projector
					},
					testCase.atol,
					testCase.rtol
				)
			)) {
				comparisons[name] = toComparisonReport(cmp);
				passed &&= cmp.passed;
			}
		} else if (testCase.reference_kind === 'kmeans') {
			if (
				!reference.labels ||
				reference.inertia === undefined ||
				model.inertia_ === undefined
			)
				throw new Error('Missing KMeans fields');
			const actual = {
				labels: values(model.labels_),
				predictions: values(model.predict(testCase.x_predict)),
				inertia: model.inertia_
			};
			rawWorker[`${testCase.model_id}/${testCase.case_id}`] = actual;
			const cmp = compareKMeans(
				actual,
				{
					labels: reference.labels,
					predictions: reference.predictions,
					inertia: reference.inertia
				},
				testCase.atol,
				testCase.rtol
			);
			comparisons.inertia = toComparisonReport(cmp.inertia);
			comparisons.partition = cmp.partition;
			passed =
				cmp.passed && Math.abs(model.inertia_ - 24) <= testCase.atol + testCase.rtol * 24;
		} else {
			const tensor = model.predict(testCase.x_predict);
			const actual = values(tensor);
			const raw: Record<string, unknown> = { predictions: actual, shape: [...tensor.shape] };
			rawWorker[`${testCase.model_id}/${testCase.case_id}`] = raw;
			if (testCase.model_id === 'mlp-regressor') {
				if (
					tensor.shape.length !== 2 ||
					tensor.shape[0] !== testCase.x_predict.length ||
					tensor.shape[1] !== 1 ||
					actual.some((x) => !Number.isFinite(x))
				)
					throw new Error('Invalid MLP prediction shape or values');
				const truth = testCase.x_predict.map(([x]) => 0.5 * x! + 0.1 * x! ** 2);
				const { r2Score } = await import('../src/metrics');
				const web = r2Score(truth, actual),
					sklearn = r2Score(truth, reference.predictions);
				passed = web >= 0.85 && sklearn >= 0.85;
				comparisons.r2 = { web, sklearn, minimum: 0.85, passed };
			} else check('predictions', actual, reference.predictions, testCase.x_predict.length);
			if (testCase.reference_kind === 'ridge') {
				if (!reference.coefficients || reference.intercept === undefined)
					throw new Error('Missing Ridge state');
				raw.coefficients = values(model.coef_);
				raw.intercept = model.intercept_;
				check('coefficients', raw.coefficients as number[], reference.coefficients, 2);
				check('intercept', [model.intercept_!], [reference.intercept], 1);
			}
			if (testCase.reference_kind === 'ridge' || testCase.reference_kind === 'polynomial') {
				if (!reference.residuals || !testCase.y_train) throw new Error('Missing residuals');
				const fit = values(model.predict(testCase.x_train));
				raw.residuals = testCase.y_train.map((y, i) => y - fit[i]!);
				check(
					'residuals',
					raw.residuals as number[],
					reference.residuals,
					testCase.x_train.length
				);
			}
			if (testCase.tree_inspection) {
				if (model.nLeaves_ === undefined || !model.costComplexityPruningPath)
					throw new Error('Missing tree inspection.');
				const path = model.costComplexityPruningPath();
				const observed = {
					nLeaves: model.nLeaves_,
					ccpAlphas: path.ccpAlphas,
					impurities: path.impurities
				};
				raw.treeInspection = observed;
				const tree = compareTreeInspection(reference, observed, {
					atol: testCase.atol,
					rtol: testCase.rtol,
					comparePath: testCase.reference_options.ccp_alpha === 0
				});
				comparisons.treeInspection = tree;
				passed &&= tree.passed;
			}
		}
		return {
			modelId: testCase.model_id,
			caseId: testCase.case_id,
			workerOptions: testCase.worker_options,
			referenceOptions: testCase.reference_options,
			passed,
			comparisons
		};
	} finally {
		model.dispose?.();
	}
}

export function parseArguments(arguments_: readonly string[]): {
	modelId?: string;
	legacy: boolean;
	output?: string;
} {
	const ids: string[] = [
		OLS_ID,
		...classifierCases.map((c) => c.worker.algorithm),
		...extendedCases.map((c) => c.model_id)
	];
	let modelId: string | undefined,
		output: string | undefined,
		legacy = false;
	for (let i = 0; i < arguments_.length; i++) {
		const arg = arguments_[i];
		if (arg === '--legacy' && !legacy) legacy = true;
		else if (arg === '--model' && !modelId) modelId = arguments_[++i];
		else if (arg === '--output' && !output) output = arguments_[++i];
		else
			throw new Error(
				'Usage: bun run benchmark:sklearn [-- --legacy] [--model <model-id>] [--output <dir>]'
			);
	}
	if (
		(arguments_.includes('--model') && !modelId) ||
		(arguments_.includes('--output') && !output)
	)
		throw new Error('Missing option value');
	if (legacy && output) throw new Error('--legacy cannot be combined with --output');
	if (
		modelId &&
		(!ids.includes(modelId) ||
			(legacy &&
				![OLS_ID, ...classifierCases.map((c) => c.worker.algorithm)].includes(modelId)))
	)
		throw new Error(`Unsupported model "${modelId}". Supported models: ${ids.join(', ')}.`);
	return { modelId, legacy, output };
}

async function runReferenceProcess(cases: readonly CaseIdentity[], expanded: boolean) {
	const python = Bun.env.WEB_ML_SKLEARN_PYTHON ?? 'python3';
	const referenceScript = decodeURIComponent(
		new URL('./sklearn-reference/reference.py', import.meta.url).pathname
	);
	if (!Bun.which(python))
		throw new Error(
			`Could not find Python executable "${python}". Install Python and/or set WEB_ML_SKLEARN_PYTHON to its path.`
		);
	const child = (() => {
		try {
			return Bun.spawn({
				cmd: [python, referenceScript],
				stdin: 'pipe',
				stdout: 'pipe',
				stderr: 'pipe'
			});
		} catch (error) {
			throw new Error(
				`Could not start Python executable "${python}". ${error instanceof Error ? error.message : String(error)}`
			);
		}
	})();

	child.stdin.write(JSON.stringify(expanded ? { schema_version: 1, cases } : { cases }));
	child.stdin.end();
	const [stdout, stderr, exitCode] = await Promise.all([
		new Response(child.stdout).text(),
		new Response(child.stderr).text(),
		child.exited
	]);

	const temporaryDirectory =
		(Bun.env.TMPDIR ?? Bun.env.TEMP ?? '/tmp').replace(/[\\/]+$/, '') || '/tmp';
	const temporaryReference = `${temporaryDirectory}/web-ml-sklearn-reference-${crypto.randomUUID()}.json`;
	try {
		await Bun.write(temporaryReference, stdout);
		const rawOutput = await Bun.file(temporaryReference).text();
		let output;
		try {
			output = parseReferenceOutput(rawOutput, cases);
		} catch (error) {
			const detail = error instanceof Error ? error.message : String(error);
			throw new Error(stderr.trim() ? `${detail}\nPython stderr: ${stderr.trim()}` : detail);
		}
		if (exitCode !== 0)
			throw new Error(
				`Python reference helper exited with status ${exitCode}.${stderr.trim() ? `\nPython stderr: ${stderr.trim()}` : ''}`
			);
		return output;
	} catch (error) {
		if (error instanceof Error && error.message.includes('Scikit-learn reference')) throw error;
		throw new Error(
			`Could not read temporary scikit-learn reference data: ${error instanceof Error ? error.message : String(error)}`
		);
	} finally {
		await Bun.file(temporaryReference)
			.delete()
			.catch(() => undefined);
	}
}

async function compareCase(
	testCase: BenchmarkCase,
	reference: ReferenceCaseOutput,
	rawWorker: Record<string, unknown>
): Promise<CaseResult> {
	const { createTrainingClient } = await import('../src/training/training-client');
	const run = createTrainingClient().train<'linear-regression'>({
		algorithm: 'linear-regression',
		options: {
			solver: 'ols',
			penalty: 'none',
			fitIntercept: testCase.fitIntercept
		},
		data: numericTrainingData(array(testCase.xTrain), array(testCase.yTrain))
	});
	const events = drainEvents(run.events);
	const model = (await run.result).model;
	await events;

	const coefficientTensor = model.coef_;
	if (!coefficientTensor)
		throw new Error(`Worker returned no coefficients for ${testCase.caseId}.`);
	const coefficients = Array.from(coefficientTensor.data, Number);
	const intercept = model.intercept_;
	const predictions = Array.from(model.predict(testCase.xPredict).data, Number);
	const fittedTrainingValues = Array.from(model.predict(testCase.xTrain).data, Number);
	const residuals = testCase.yTrain.map((value, index) => value - fittedTrainingValues[index]!);
	rawWorker[`${OLS_ID}/${testCase.caseId}`] = { coefficients, intercept, predictions, residuals };

	const values: Record<string, { actual: readonly number[]; expected: readonly number[] }> = {
		predictions: { actual: predictions, expected: reference.predictions },
		residuals: { actual: residuals, expected: reference.residuals }
	};
	if (!testCase.rankDeficient) {
		values.coefficients = { actual: coefficients, expected: reference.coefficients };
		values.intercept = { actual: [intercept], expected: [reference.intercept] };
	}

	const comparisons = Object.fromEntries(
		Object.entries(values).map(([name, value]) => {
			const result = compareNumericArrays(
				value.actual,
				value.expected,
				testCase.atol,
				testCase.rtol
			);
			return [name, toComparisonReport(result)];
		})
	);
	return {
		caseId: testCase.caseId,
		description: testCase.description,
		fitIntercept: testCase.fitIntercept,
		rankDeficient: testCase.rankDeficient,
		passed: Object.values(comparisons).every((comparison) => comparison.passed),
		tolerances: { atol: testCase.atol, rtol: testCase.rtol },
		comparisons
	};
}

function toComparisonReport(result: ReturnType<typeof compareNumericArrays>): ComparisonReport {
	return {
		passed: result.passed,
		maxAbsoluteError: printableNumber(result.maxAbsoluteError),
		maxThresholdRatio: printableNumber(result.maxThresholdRatio),
		valueCount: result.valueCount
	};
}

function printableNumber(value: number): number | string {
	return Number.isFinite(value) ? value : String(value);
}

async function drainEvents(events: AsyncIterable<unknown>): Promise<void> {
	for await (const _event of events) {
		// Consume the real worker stream so the harness observes the normal completion protocol.
	}
}

if (import.meta.main) {
	await main().catch(async (error: unknown) => {
		await Bun.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
		process.exitCode = 1;
	});

	// The Bun test harness intentionally retains worker ports; exit after the report is flushed.
	process.exit(process.exitCode ?? 0);
}
