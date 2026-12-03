import { expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import ts from 'typescript';

test('new public metric declarations retain equations and describe their inputs', () => {
	const equationIdentifiers: Record<string, string> = {
		balancedAccuracyScore: 'BA =',
		precisionScore: 'P = TP/(TP+FP)',
		recallScore: 'R = TP/(TP+FN)',
		truePositiveRate: 'TPR = TP/(TP+FN)',
		trueNegativeRate: 'TNR = TN/(TN+FP)',
		falsePositiveRate: 'FPR = FP/(FP+TN)',
		falseNegativeRate: 'FNR = FN/(FN+TP)',
		perClassClassificationScores: 'F1_k = 2TP_k/(2TP_k+FP_k+FN_k)',
		matthewsCorrelationCoefficient: 'MCC = (c n',
		brierScoreLoss: 'Brier =',
		rocAucScore: 'AUC =',
		averagePrecisionScore: 'AP =',
		rootMeanSquaredError: 'RMSE =',
		meanAbsolutePercentageError: 'MAPE =',
		medianAbsoluteError: 'MedAE =',
		explainedVarianceScore: 'EV =',
		maxError: 'ME =',
		meanSquaredLogarithmicError: 'MSLE =',
		rootMeanSquaredLogarithmicError: 'RMSLE =',
		adjustedR2Score: 'R^2_{adj} ='
	};
	const metrics = {
		classification: [
			'balancedAccuracyScore',
			'precisionScore',
			'recallScore',
			'truePositiveRate',
			'trueNegativeRate',
			'falsePositiveRate',
			'falseNegativeRate',
			'perClassClassificationScores',
			'matthewsCorrelationCoefficient',
			'brierScoreLoss'
		],
		ranking: ['rocAucScore', 'averagePrecisionScore'],
		regression: [
			'rootMeanSquaredError',
			'meanAbsolutePercentageError',
			'medianAbsoluteError',
			'explainedVarianceScore',
			'maxError',
			'meanSquaredLogarithmicError',
			'rootMeanSquaredLogarithmicError',
			'adjustedR2Score'
		]
	};
	for (const [module, names] of Object.entries(metrics)) {
		const path = `src/metrics/${module}.ts`;
		const declaration = ts.transpileDeclaration(readFileSync(path, 'utf8'), {
			fileName: path,
			compilerOptions: { stripInternal: true }
		}).outputText;
		const parsed = ts.createSourceFile(
			path + '.d.ts',
			declaration,
			ts.ScriptTarget.Latest,
			true
		);
		for (const name of names) {
			const declarationNode = parsed.statements.find(
				(node): node is ts.FunctionDeclaration =>
					ts.isFunctionDeclaration(node) && node.name?.text === name
			);
			expect(declarationNode).toBeDefined();
			const docs = declaration.slice(
				declarationNode!.getFullStart(),
				declarationNode!.getStart()
			);
			expect(docs).toContain('$$');
			expect(docs).toContain(equationIdentifiers[name]!);
			expect(docs).toContain('@param yTrue');
			expect(docs).toContain(module === 'ranking' ? '@param scores' : '@param yPred');
			if (module === 'classification' && name !== 'brierScoreLoss') {
				expect(docs).toContain('Ground-truth class labels');
				expect(docs).toContain('Predicted class labels');
			}
			if (name === 'brierScoreLoss') expect(docs).toContain('Predicted probabilities');
		}
	}
});
