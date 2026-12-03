import { existsSync, mkdirSync, writeFileSync } from 'fs';
import { resolve, dirname } from 'path';

/**
 * Ingestion script to pull canonical, public-domain toy datasets (Iris and Diabetes)
 * and generate typed TypeScript test modules for web-ml.
 *
 * Run with: bun run scripts/fetch-datasets.ts
 */

const IRIS_URL =
	'https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/data/iris.csv';
const DIABETES_URL = 'https://www4.stat.ncsu.edu/~boos/var.select/diabetes.tab.txt';

async function fetchIris() {
	console.log(`Fetching Iris dataset from ${IRIS_URL}...`);
	const res = await fetch(IRIS_URL);
	if (!res.ok) throw new Error(`Failed to fetch Iris: ${res.statusText}`);
	const text = await res.text();
	const lines = text.trim().split('\n');

	// Header line: 150,4,setosa,versicolor,virginica
	const header = lines[0]!.split(',');
	const targetNames = header.slice(2);
	const featureNames = [
		'sepal length (cm)',
		'sepal width (cm)',
		'petal length (cm)',
		'petal width (cm)'
	];

	const data: number[][] = [];
	const target: number[] = [];
	const targetLabels: string[] = [];

	for (let i = 1; i < lines.length; i++) {
		const line = lines[i]!.trim();
		if (!line) continue;
		const parts = line.split(',');
		const features = parts.slice(0, 4).map(Number);
		const classIdx = Number(parts[4]);
		data.push(features);
		target.push(classIdx);
		targetLabels.push(targetNames[classIdx]!);
	}

	return {
		featureNames,
		targetNames,
		data,
		target,
		targetLabels
	};
}

async function fetchDiabetes() {
	console.log(`Fetching Diabetes dataset from ${DIABETES_URL}...`);
	const res = await fetch(DIABETES_URL);
	if (!res.ok) throw new Error(`Failed to fetch Diabetes: ${res.statusText}`);
	const text = await res.text();
	const lines = text.trim().split('\n');

	// Header: AGE  SEX  BMI  BP  S1  S2  S3  S4  S5  S6  Y
	const header = lines[0]!.trim().split(/\s+/);
	const featureNames = header.slice(0, 10).map((name) => name.toLowerCase());

	const data: number[][] = [];
	const target: number[] = [];

	for (let i = 1; i < lines.length; i++) {
		const line = lines[i]!.trim();
		if (!line) continue;
		const parts = line.split(/\s+/).map(Number);
		data.push(parts.slice(0, 10));
		target.push(parts[10]!);
	}

	return {
		featureNames,
		data,
		target
	};
}

async function main() {
	const outDir = resolve(import.meta.dir, '../test/datasets');
	if (!existsSync(outDir)) {
		mkdirSync(outDir, { recursive: true });
	}

	// 1. Fetch datasets
	const iris = await fetchIris();
	const diabetes = await fetchDiabetes();

	console.log(
		`Fetched Iris: ${iris.data.length} samples, ${iris.featureNames.length} features, ${iris.targetNames.length} classes.`
	);
	console.log(
		`Fetched Diabetes: ${diabetes.data.length} samples, ${diabetes.featureNames.length} features.`
	);

	// 2. Write types.ts
	const typesContent = `import type { NDArrayCore } from 'numpy-ts/core';
import type { ClassificationLabel } from '../../src/types';

/**
 * Generic dataset representation containing data matrix, target vector, and metadata.
 */
export interface Dataset<TTarget = NDArrayCore> {
	/** Feature matrix with shape \`[nSamples, nFeatures]\`. */
	readonly data: NDArrayCore;
	/** Target values array with shape \`[nSamples]\`. */
	readonly target: TTarget;
	/** Human-readable names of the feature columns. */
	readonly featureNames: readonly string[];
	/** Names of target categories (if applicable). */
	readonly targetNames?: readonly string[];
}

/**
 * Dataset for classification problems, including categorical label strings.
 */
export interface ClassificationDataset extends Dataset<NDArrayCore> {
	/** Categorical string labels for each sample (e.g. ['setosa', ...]). */
	readonly targetLabels: readonly ClassificationLabel[];
}

/**
 * Options for splitting datasets into train and test sets.
 */
export interface TrainTestSplitOptions {
	/**
	 * Proportion of the dataset to include in the test split (between 0.0 and 1.0).
	 * Default: \`0.25\`.
	 */
	testSize?: number;

	/**
	 * Seed for deterministic pseudorandom shuffling.
	 * Default: \`42\`.
	 */
	randomState?: number;

	/**
	 * Whether or not to shuffle the data before splitting.
	 * Default: \`true\`.
	 */
	shuffle?: boolean;
}

/**
 * Result of trainTestSplit.
 */
export interface TrainTestSplitResult<TTarget = NDArrayCore> {
	readonly XTrain: NDArrayCore;
	readonly XTest: NDArrayCore;
	readonly yTrain: TTarget;
	readonly yTest: TTarget;
}
`;
	writeFileSync(resolve(outDir, 'types.ts'), typesContent);

	// 3. Write iris.ts
	const irisContent = `import { array, type NDArrayCore } from 'numpy-ts/core';
import type { ClassificationDataset } from './types';

/**
 * Raw Fisher's Iris data: 150 samples with 4 features:
 * [sepal length, sepal width, petal length, petal width]
 */
const IRIS_DATA: readonly (readonly number[])[] = ${JSON.stringify(iris.data, null, 2)};

/**
 * Encoded integer targets (0: setosa, 1: versicolor, 2: virginica).
 */
const IRIS_TARGET: readonly number[] = ${JSON.stringify(iris.target)};

/**
 * Categorical label names for each of the 150 samples.
 */
const IRIS_LABELS: readonly string[] = ${JSON.stringify(iris.targetLabels)};

/**
 * Feature names for the 4 measurement columns.
 */
const FEATURE_NAMES: readonly string[] = ${JSON.stringify(iris.featureNames)};

/**
 * Class names corresponding to target integers 0, 1, 2.
 */
const TARGET_NAMES: readonly string[] = ${JSON.stringify(iris.targetNames)};

/**
 * Load Fisher's classic 1936 Iris flower dataset.
 *
 * Samples: 150 (50 per class)
 * Features: 4 continuous measurements (cm)
 * Classes: 'setosa', 'versicolor', 'virginica'
 *
 * @returns ClassificationDataset containing data matrix, targets, and metadata.
 *
 * @example
 * \`\`\`ts
 * import { loadIris, trainTestSplit } from '../test/datasets';
 *
 * const { data, target, targetLabels } = loadIris();
 * const { XTrain, XTest, yTrain, yTest } = trainTestSplit(data, target, { testSize: 0.2 });
 * \`\`\`
 */
export function loadIris(): ClassificationDataset {
	return {
		data: array(IRIS_DATA as number[][]),
		target: array(IRIS_TARGET as number[]),
		targetLabels: IRIS_LABELS,
		featureNames: FEATURE_NAMES,
		targetNames: TARGET_NAMES
	};
}
`;
	writeFileSync(resolve(outDir, 'iris.ts'), irisContent);

	// 4. Write diabetes.ts
	const diabetesContent = `import { array, type NDArrayCore } from 'numpy-ts/core';
import type { Dataset } from './types';

/**
 * Raw Efron's Diabetes dataset: 442 samples with 10 physiological features:
 * [age, sex, bmi, bp, s1, s2, s3, s4, s5, s6]
 */
const DIABETES_DATA: readonly (readonly number[])[] = ${JSON.stringify(diabetes.data, null, 2)};

/**
 * Quantitative target measure of disease progression one year after baseline.
 */
const DIABETES_TARGET: readonly number[] = ${JSON.stringify(diabetes.target)};

/**
 * Feature column names.
 */
const FEATURE_NAMES: readonly string[] = ${JSON.stringify(diabetes.featureNames)};

/**
 * Load the Efron et al. (2004) Diabetes progression dataset.
 *
 * Samples: 442 patients
 * Features: 10 physiological variables
 * Target: Quantitative measure of disease progression (continuous integers [25, 346])
 *
 * @returns Dataset containing feature matrix, continuous targets, and column names.
 *
 * @example
 * \`\`\`ts
 * import { loadDiabetes, trainTestSplit } from '../test/datasets';
 *
 * const { data, target } = loadDiabetes();
 * const { XTrain, XTest, yTrain, yTest } = trainTestSplit(data, target, { testSize: 0.2 });
 * \`\`\`
 */
export function loadDiabetes(): Dataset<NDArrayCore> {
	return {
		data: array(DIABETES_DATA as number[][]),
		target: array(DIABETES_TARGET as number[]),
		featureNames: FEATURE_NAMES
	};
}
`;
	writeFileSync(resolve(outDir, 'diabetes.ts'), diabetesContent);

	// 5. Write split.ts
	const splitContent = `import { array, type NDArrayCore } from 'numpy-ts/core';
import type { TrainTestSplitOptions, TrainTestSplitResult } from './types';

/**
 * Deterministic pseudo-random number generator (Linear Congruential Generator / Mulberry32).
 */
function createSeededRNG(seed: number): () => number {
	let s = Math.floor(seed) >>> 0;
	return function () {
		s |= 0;
		s = (s + 0x6d2b79f5) | 0;
		let t = Math.imul(s ^ (s >>> 15), 1 | s);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

/**
 * Split matrices or arrays into random train and test subsets deterministically.
 *
 * @param X - Feature matrix with shape \`[nSamples, nFeatures]\`.
 * @param y - Target vector with shape \`[nSamples]\` or array of labels.
 * @param options - Split options (\`testSize\`, \`randomState\`, \`shuffle\`).
 * @returns TrainTestSplitResult containing \`{ XTrain, XTest, yTrain, yTest }\`.
 *
 * @example
 * \`\`\`ts
 * const { XTrain, XTest, yTrain, yTest } = trainTestSplit(X, y, { testSize: 0.2, randomState: 42 });
 * \`\`\`
 */
export function trainTestSplit<TTarget extends NDArrayCore | readonly (string | number | boolean)[]>(
	X: NDArrayCore,
	y: TTarget,
	options: TrainTestSplitOptions = {}
): TrainTestSplitResult<TTarget> {
	const nSamples = X.shape[0]!;
	const nFeatures = X.shape[1]!;
	const testSize = options.testSize ?? 0.25;
	const randomState = options.randomState ?? 42;
	const shuffle = options.shuffle ?? true;

	if (testSize <= 0 || testSize >= 1) {
		throw new Error('testSize must be between 0.0 and 1.0.');
	}

	const nTest = Math.max(1, Math.round(nSamples * testSize));
	const nTrain = nSamples - nTest;

	const indices: number[] = Array.from({ length: nSamples }, (_, i) => i);

	if (shuffle) {
		const rng = createSeededRNG(randomState);
		for (let i = nSamples - 1; i > 0; i--) {
			const j = Math.floor(rng() * (i + 1));
			const temp = indices[i]!;
			indices[i] = indices[j]!;
			indices[j] = temp;
		}
	}

	const trainIndices = indices.slice(0, nTrain);
	const testIndices = indices.slice(nTrain);

	// Build XTrain and XTest
	const xTrainRows: number[][] = [];
	for (const idx of trainIndices) {
		const row: number[] = [];
		for (let j = 0; j < nFeatures; j++) {
			row.push(Number(X.get([idx, j])));
		}
		xTrainRows.push(row);
	}

	const xTestRows: number[][] = [];
	for (const idx of testIndices) {
		const row: number[] = [];
		for (let j = 0; j < nFeatures; j++) {
			row.push(Number(X.get([idx, j])));
		}
		xTestRows.push(row);
	}

	const XTrain = array(xTrainRows);
	const XTest = array(xTestRows);

	// Build yTrain and yTest
	let yTrain: any;
	let yTest: any;

	if (Array.isArray(y)) {
		yTrain = trainIndices.map((idx) => y[idx]!);
		yTest = testIndices.map((idx) => y[idx]!);
	} else {
		const yNd = y as NDArrayCore;
		const yTrainRows: number[] = trainIndices.map((idx) => Number(yNd.get([idx])));
		const yTestRows: number[] = testIndices.map((idx) => Number(yNd.get([idx])));
		yTrain = array(yTrainRows);
		yTest = array(yTestRows);
	}

	return {
		XTrain,
		XTest,
		yTrain,
		yTest
	};
}
`;
	writeFileSync(resolve(outDir, 'split.ts'), splitContent);

	// 6. Write index.ts
	const indexContent = `export * from './types';
export * from './iris';
export * from './diabetes';
export * from './split';
`;
	writeFileSync(resolve(outDir, 'index.ts'), indexContent);

	console.log(`Generated typed dataset files in ${outDir}:`);
	console.log(`- types.ts`);
	console.log(`- iris.ts`);
	console.log(`- diabetes.ts`);
	console.log(`- split.ts`);
	console.log(`- index.ts`);
}

main().catch((err) => {
	console.error('Failed to fetch datasets:', err);
	process.exit(1);
});
