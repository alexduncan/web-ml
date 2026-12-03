import { expect, test } from 'bun:test';
import ts from 'typescript';
import {
	crossValidate,
	holdoutValidate,
	nestedCrossValidate,
	type DatasetProvider,
	type HoldoutPartitionPlan,
	type KFoldPartitionPlan,
	type NestedPartitionPlan
} from '../../index';

function assertTypes(
	data: DatasetProvider,
	kFold: KFoldPartitionPlan,
	holdout: HoldoutPartitionPlan,
	nested: NestedPartitionPlan
): void {
	const classifier = {
		algorithm: 'decision-tree-classifier',
		data,
		scoring: 'accuracy'
	} as const;
	crossValidate({ ...classifier, folds: 3, randomState: 7 });
	crossValidate({ ...classifier, partitions: kFold });
	crossValidate({ ...classifier, partitions: kFold, folds: 3 });
	// @ts-expect-error Supplying partitions and a seed is ambiguous.
	crossValidate({ ...classifier, partitions: kFold, randomState: 7 });
	// @ts-expect-error This entry point needs a k-fold plan.
	crossValidate({ ...classifier, partitions: nested });
	// @ts-expect-error Seeded requests still require a fold count.
	crossValidate(classifier);

	const holdoutClassifier = { algorithm: 'decision-tree-classifier', data } as const;
	holdoutValidate({ ...holdoutClassifier, testRatio: 0.5, randomState: 7 });
	holdoutValidate({ ...holdoutClassifier, partitions: holdout });
	// @ts-expect-error The plan determines the holdout indices.
	holdoutValidate({ ...holdoutClassifier, partitions: holdout, testRatio: 0.5 });
	// @ts-expect-error Seeded requests still require a ratio.
	holdoutValidate(holdoutClassifier);

	const nestedClassifier = {
		...classifier,
		searchSpace: {},
		strategy: { kind: 'random-search', nTrials: 1 }
	} as const;
	nestedCrossValidate({ ...nestedClassifier, outerFolds: 3, innerFolds: 2 });
	nestedCrossValidate({ ...nestedClassifier, partitions: nested });
	// @ts-expect-error This entry point needs a nested plan.
	nestedCrossValidate({ ...nestedClassifier, partitions: kFold });
	// @ts-expect-error A supplied plan and a seed cannot be combined.
	nestedCrossValidate({ ...nestedClassifier, partitions: nested, randomState: 7 });
}

test('partition request signatures compile without starting training', () => {
	void assertTypes;
	const config = ts.readConfigFile('tsconfig.test.json', ts.sys.readFile);
	if (config.error)
		throw new Error(ts.flattenDiagnosticMessageText(config.error.messageText, '\n'));
	const parsed = ts.parseJsonConfigFileContent(config.config, ts.sys, '.');
	const program = ts.createProgram(['src/training/partition-plan-types.test.ts'], parsed.options);
	const diagnostics = ts.getPreEmitDiagnostics(program);
	expect(
		ts.formatDiagnosticsWithColorAndContext(diagnostics, {
			getCurrentDirectory: ts.sys.getCurrentDirectory,
			getCanonicalFileName: (name) => name,
			getNewLine: () => '\n'
		})
	).toBe('');
}, 15_000);
