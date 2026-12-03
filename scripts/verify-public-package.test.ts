import { expect, test } from 'bun:test';
import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	writeFileSync
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import ts from 'typescript';
import * as publicApi from '../index';
import { assertModelSpecificationsPackage } from './model-specifications-package';
import {
	collectGuideExamples,
	compileGuideExamples,
	REGISTERED_GUIDE_EXAMPLES
} from './public-guide-examples';
import {
	crossValidate,
	holdoutValidate,
	rocCurve,
	precisionRecallCurve,
	oneVsRestCurves,
	calibrationCurve,
	confusionMatrix,
	binaryThresholdSweep,
	diagnoseModel,
	classificationDiagnostics,
	ArrayDatasetProvider,
	regressionDiagnostics,
	MAX_DIAGNOSTIC_CLASSES,
	evaluateClassification,
	evaluateRegression,
	evaluateClassifier,
	evaluateRegressor,
	rocAucScore,
	averagePrecisionScore,
	nestedCrossValidate,
	bayesianCorrelatedTTest,
	correctedResampledTTest
} from '../index';
import type {
	HoldoutValidationRequest,
	ClassifierEvaluationResult,
	BinaryCurveOptions,
	ClassificationDiagnostics,
	RegressionDiagnostics,
	ModelDiagnostics,
	DiagnoseModelOptions,
	DiagnoseClassifierOptions,
	CrossValidationAlgorithm,
	CrossValidationScoring,
	CrossValidationMetrics,
	CrossValidationDiagnostics,
	CrossValidationRequest,
	CrossValidationFoldResult,
	CrossValidationRefit,
	CrossValidationResult,
	CrossValidationEvent,
	CrossValidationRun,
	TuningTrainingRun,
	ClassificationMetrics,
	RegressionMetrics,
	MetricValue,
	TrainingClient,
	TrainingData,
	TuningResult,
	LogisticRegression,
	SVC
} from '../index';

type PublicTypes = [
	ClassificationDiagnostics,
	RegressionDiagnostics,
	ModelDiagnostics,
	DiagnoseModelOptions,
	DiagnoseClassifierOptions,
	CrossValidationAlgorithm,
	CrossValidationScoring<'linear-regression'>,
	CrossValidationMetrics<'linear-regression'>,
	CrossValidationDiagnostics<'linear-regression'>,
	CrossValidationRequest<'linear-regression'>,
	CrossValidationFoldResult,
	CrossValidationRefit<'linear-regression'>,
	CrossValidationResult<'linear-regression'>,
	CrossValidationEvent,
	CrossValidationRun<'linear-regression'>,
	TuningTrainingRun<'logistic-regression'>
];
const typeCount: PublicTypes['length'] = 16;

test('the source entry point exports diagnostics, reports and cross-validation', () => {
	expect(
		[
			crossValidate,
			holdoutValidate,
			rocCurve,
			precisionRecallCurve,
			oneVsRestCurves,
			calibrationCurve,
			confusionMatrix,
			binaryThresholdSweep,
			nestedCrossValidate,
			diagnoseModel,
			classificationDiagnostics,
			regressionDiagnostics,
			evaluateClassification,
			evaluateRegression,
			evaluateClassifier,
			evaluateRegressor,
			rocAucScore,
			averagePrecisionScore,
			bayesianCorrelatedTTest,
			correctedResampledTTest
		].every((value) => typeof value === 'function')
	).toBe(true);
	expect(MAX_DIAGNOSTIC_CLASSES).toBe(4096);
	expect(typeCount).toBe(16);
	for (const name of [
		'SCORER_DEFINITIONS',
		'selectSingleLabelScore',
		'classificationDiagnosticsFromIndices',
		'disposeHydratedResult',
		'createClassificationExtraction',
		'evaluateClassificationInternal',
		'pooledOuterMetrics',
		'studentTCdf',
		'logClassPriors',
		'normaliseLogPriors',
		'logPosteriorRow',
		'predictedClassIndex',
		'classPriorProblem',
		'resolveClassPrior',
		'effectivePriorOption'
	])
		expect(name in publicApi).toBe(false);
});

function declarationFixture(
	client: TrainingClient,
	data: TrainingData,
	classification: ClassificationMetrics,
	regression: RegressionMetrics
): void {
	const result: Promise<TuningResult<'logistic-regression'>> = client.train({
		algorithm: 'hyperparameter-tuning',
		targetAlgorithm: 'logistic-regression',
		data,
		trainingSampleCount: 1,
		validationSampleCount: 1,
		searchSpace: {},
		scoring: 'accuracy',
		strategy: { kind: 'random-search', nTrials: 1 }
	}).result;
	void result.then((value) => {
		const model: LogisticRegression = value.bestModel;
		// @ts-expect-error a LogisticRegression result is not an SVC
		const wrong: SVC = value.bestModel;
		void [model, wrong];
	});
	declareHoldoutFixture(data);
	const metric: MetricValue<number> = classification.logLoss;
	const score: number = regression.r2;
	void [metric, score];
}
function declareHoldoutFixture(data: TrainingData): void {
	const provider = new ArrayDatasetProvider(
		data.sampleCount,
		data.featureCount,
		data.targetCount,
		new Float64Array(data.sampleCount * data.featureCount),
		new Float64Array(data.sampleCount * data.targetCount)
	);
	const good: HoldoutValidationRequest = {
		algorithm: 'decision-tree-classifier',
		data: provider,
		testRatio: 0.25,
		options: { maxDepth: 2 }
	};
	const wrong: HoldoutValidationRequest = {
		algorithm: 'decision-tree-classifier',
		data: provider,
		testRatio: 0.25,
		// @ts-expect-error SVC's C is not a decision-tree option.
		options: { C: 2 }
	};
	const options: BinaryCurveOptions = { positiveLabel: 'yes' };
	const result: ClassifierEvaluationResult | undefined = undefined;
	void [good, wrong, options, result];
}
void declarationFixture;

test('public type and overload fixtures compile', () => {
	const config = ts.readConfigFile('tsconfig.test.json', ts.sys.readFile);
	if (config.error)
		throw new Error(ts.flattenDiagnosticMessageText(config.error.messageText, '\n'));
	const parsed = ts.parseJsonConfigFileContent(config.config, ts.sys, '.');
	const program = ts.createProgram(
		['scripts/verify-public-package.test.ts', 'src/training/live-metrics.test.ts'],
		parsed.options
	);
	const diagnostics = ts.getPreEmitDiagnostics(program);
	expect(
		ts.formatDiagnosticsWithColorAndContext(diagnostics, {
			getCurrentDirectory: ts.sys.getCurrentDirectory,
			getCanonicalFileName: (name) => name,
			getNewLine: () => '\n'
		})
	).toBe('');
}, 30000);

test('documented examples compile against the public source entry', () => {
	expect(collectGuideExamples().size).toBeGreaterThan(REGISTERED_GUIDE_EXAMPLES.length);
	expect(compileGuideExamples('.', { kind: 'source', entry: 'index.ts' })).toBe('');
}, 60000);

function fixturePackage(
	declarations: string,
	documents: Record<string, string>,
	manifest: Record<string, unknown> = {
		name: 'web-ml',
		types: './dist/index.d.ts',
		exports: { '.': { types: './dist/index.d.ts', import: './dist/index.js' } }
	}
): string {
	const root = mkdtempSync(join(tmpdir(), 'web-ml-fixture-'));
	writeFileSync(join(root, 'package.json'), JSON.stringify(manifest));
	mkdirSync(join(root, 'dist'), { recursive: true });
	writeFileSync(join(root, 'dist/index.d.ts'), declarations);
	for (const [path, text] of Object.entries(documents)) {
		mkdirSync(dirname(join(root, path)), { recursive: true });
		writeFileSync(join(root, path), text);
	}
	return root;
}

const fixtureEntry = { document: 'docs/guide.md', heading: 'Usage' } as const;
const fixtureDocument = (snippet: string) =>
	`# Guide\n\n## Usage\n\n\`\`\`ts\n${snippet}\n\`\`\`\n`;
const fixtureDeclarations = 'export declare function present(value: number): number;\n';

test('the declaration checker compiles snippets as consumers of the built entry', () => {
	const good = fixturePackage(fixtureDeclarations, {
		'docs/guide.md': fixtureDocument(
			"import { present } from 'web-ml';\nconst n: number = present(1);\nvoid n;"
		)
	});
	try {
		expect(compileGuideExamples(good, { kind: 'package' }, [fixtureEntry], false)).toBe('');
	} finally {
		rmSync(good, { recursive: true });
	}
});

test('the checker rejects a missing or ambiguous fence naming document and heading', () => {
	const cases: [string, Record<string, string>, string][] = [
		['no heading', { 'docs/guide.md': '# Guide\n' }, 'docs/guide.md "Usage"'],
		[
			'no fence',
			{ 'docs/guide.md': '# Guide\n\n## Usage\n\nNo code.\n' },
			'Missing TypeScript fence'
		],
		[
			'two fences',
			{
				'docs/guide.md': `${fixtureDocument('const a = 1; void a;')}\n\`\`\`ts\nconst b = 2; void b;\n\`\`\`\n`
			},
			'Ambiguous TypeScript fences'
		],
		[
			'duplicate heading',
			{
				'docs/guide.md': `${fixtureDocument('const a = 1; void a;')}\n${fixtureDocument('const b = 2; void b;')}`
			},
			'Ambiguous guide example heading'
		],
		['no document', {}, 'Missing guide example document']
	];
	for (const [name, documents, message] of cases) {
		const root = fixturePackage(fixtureDeclarations, documents);
		try {
			expect(
				() => compileGuideExamples(root, { kind: 'package' }, [fixtureEntry], false),
				name
			).toThrow(message);
		} finally {
			rmSync(root, { recursive: true });
		}
	}
});

test('the checker reports an export missing from the built declarations even if the source has it', () => {
	// `crossValidate` exists in this repository's source tree but not in the fixture's declarations.
	const root = fixturePackage(fixtureDeclarations, {
		'docs/guide.md': fixtureDocument(
			"import { crossValidate } from 'web-ml';\nvoid crossValidate;"
		)
	});
	try {
		const diagnostics = compileGuideExamples(root, { kind: 'package' }, [fixtureEntry], false);
		expect(diagnostics).toContain('docs/guide.md#Usage.example.ts');
		expect(diagnostics).toContain('crossValidate');
		const privateImport = fixturePackage(fixtureDeclarations, {
			'docs/guide.md': fixtureDocument("import { x } from '../src/training';\nvoid x;")
		});
		try {
			expect(
				compileGuideExamples(privateImport, { kind: 'package' }, [fixtureEntry], false)
			).toContain('Cannot find module');
		} finally {
			rmSync(privateImport, { recursive: true });
		}
	} finally {
		rmSync(root, { recursive: true });
	}
});

test('the checker refuses a source entry or a missing declaration file', () => {
	const document = {
		'docs/guide.md': fixtureDocument("import { present } from 'web-ml';\nvoid present;")
	};
	const source = fixturePackage(fixtureDeclarations, document, {
		name: 'web-ml',
		types: './index.ts',
		exports: { '.': { types: './src/index.ts' } }
	});
	const missing = fixturePackage(fixtureDeclarations, document, { name: 'web-ml' });
	try {
		expect(() =>
			compileGuideExamples(source, { kind: 'package' }, [fixtureEntry], false)
		).toThrow('not a source entry');
		expect(() =>
			compileGuideExamples(missing, { kind: 'package' }, [fixtureEntry], false)
		).toThrow('no types entry');
	} finally {
		rmSync(source, { recursive: true });
		rmSync(missing, { recursive: true });
	}
});

test('user guide relative markdown links resolve', () => {
	const files = readdirSync('user-guide', { recursive: true, withFileTypes: true })
		.filter((entry) => entry.isFile() && entry.name.endsWith('.md'))
		.map((entry) => resolve(entry.parentPath, entry.name));
	const missing: string[] = [];
	for (const file of files) {
		for (const match of readFileSync(file, 'utf8').matchAll(/\]\(([^\s)]+)(?:\s+[^)]*)?\)/g)) {
			const target = match[1]?.split('#')[0];
			if (
				target &&
				!/^(?:[a-z]+:|\/\/)/i.test(target) &&
				!existsSync(resolve(dirname(file), target))
			)
				missing.push(`${file}: ${target}`);
		}
	}
	expect(missing).toEqual([]);
});

const documents = [
	{
		id: 'pca',
		documentation: {
			modelGuide: 'user-guide/models/pca.md',
			inventory: 'specification/public-api/models.md',
			hyperparameters: 'specification/public-api/hyperparameters.md',
			metrics: 'specification/public-api/metrics.md'
		}
	}
];

const availableFiles = new Set([
	'specification/public-api/model-specifications/index.json',
	'specification/public-api/model-specifications/schema.json',
	'specification/public-api/model-specifications/models/pca.json',
	'user-guide/models/pca.md',
	'specification/public-api/models.md',
	'specification/public-api/hyperparameters.md',
	'specification/public-api/metrics.md'
]);

function manifest() {
	return {
		exports: {
			'./model-specifications': './specification/public-api/model-specifications/index.json',
			'./model-specifications/schema':
				'./specification/public-api/model-specifications/schema.json',
			'./model-specifications/*':
				'./specification/public-api/model-specifications/models/*.json'
		},
		files: ['specification/public-api', 'user-guide/']
	};
}

test('accepts package exports and all documentation allow-list paths', () => {
	expect(() =>
		assertModelSpecificationsPackage(manifest(), documents, availableFiles)
	).not.toThrow();
});

test('rejects a missing documentation directory pattern', () => {
	const pkg = manifest();
	pkg.files = pkg.files.map((pattern) =>
		pattern === 'user-guide/' ? 'user-guide-old/' : pattern
	);
	expect(() => assertModelSpecificationsPackage(pkg, documents, availableFiles)).toThrow(
		'package.json.files: missing required model specification pattern user-guide/models/'
	);
});

test('accepts the narrow and the whole user-guide entries as covering the required patterns', () => {
	const narrow = manifest();
	narrow.files = [
		'specification/public-api',
		'user-guide/models/',
		'user-guide/model-specifications.md'
	];
	expect(() => assertModelSpecificationsPackage(narrow, documents, availableFiles)).not.toThrow();
	expect(() =>
		assertModelSpecificationsPackage(manifest(), documents, availableFiles)
	).not.toThrow();
});

test('rejects missing and stale model export targets', () => {
	const missing = manifest();
	Reflect.deleteProperty(missing.exports, './model-specifications/*');
	expect(() => assertModelSpecificationsPackage(missing, documents, availableFiles)).toThrow(
		'missing or stale model specification export ./model-specifications/*'
	);

	const stale = manifest();
	stale.exports['./model-specifications/*'] =
		'./specification/public-api/model-specifications/models/*.txt';
	expect(() => assertModelSpecificationsPackage(stale, documents, availableFiles)).toThrow(
		'missing or stale model specification export ./model-specifications/*'
	);
});

test('does not treat a sibling directory sharing a name prefix as covered by a files entry', () => {
	const siblingPath = 'specification/public-api-draft/models.md';
	const siblingDocuments = [
		{ id: 'pca', documentation: { ...documents[0]!.documentation, inventory: siblingPath } }
	];
	const files = new Set([...availableFiles, siblingPath]);
	expect(() => assertModelSpecificationsPackage(manifest(), siblingDocuments, files)).toThrow(
		`package.json.files: documentation target ${siblingPath} is not included by a file pattern`
	);
});

test('rejects a missing documentation target file pattern', () => {
	const pkg = manifest();
	pkg.files = pkg.files.filter((pattern) => pattern !== 'specification/public-api');
	expect(() => assertModelSpecificationsPackage(pkg, documents, availableFiles)).toThrow(
		'package.json.files: missing required model specification pattern specification/public-api'
	);
});
