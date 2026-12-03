import { expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import ts from 'typescript';
import * as publicApi from '../../index';

test('fitted model evaluation examples compile and run with worker training', async () => {
	const source = readFileSync('src/training/model-evaluation.ts', 'utf8');
	const examples = new Map<string, string>();
	for (const name of ['evaluateClassifier', 'evaluateRegressor']) {
		const functionIndex = source.indexOf(`export function ${name}(`);
		const comment = source.slice(source.lastIndexOf('/**', functionIndex), functionIndex);
		const example = comment.match(/\* ```ts\n([\s\S]*?)\s*\* ```/);
		if (!example?.[1]) throw new Error(`Missing example for ${name}`);
		examples.set(`src/training/${name}.example.ts`, example[1].replace(/^ \* ?/gm, ''));
	}
	const config = ts.readConfigFile('tsconfig.test.json', ts.sys.readFile);
	if (config.error)
		throw new Error(ts.flattenDiagnosticMessageText(config.error.messageText, '\n'));
	const parsed = ts.parseJsonConfigFileContent(config.config, ts.sys, '.');
	const options: ts.CompilerOptions = {
		...parsed.options,
		baseUrl: '.',
		paths: { 'web-ml': ['index.ts'] }
	};
	const host = ts.createCompilerHost(options);
	const original = host.getSourceFile.bind(host);
	host.getSourceFile = (fileName, languageVersion, onError, shouldCreateNewSourceFile) => {
		const content = examples.get(fileName);
		return content === undefined
			? original(fileName, languageVersion, onError, shouldCreateNewSourceFile)
			: ts.createSourceFile(fileName, content, languageVersion);
	};
	const diagnostics = ts.getPreEmitDiagnostics(
		ts.createProgram([...examples.keys()], options, host)
	);
	expect(
		ts.formatDiagnosticsWithColorAndContext(diagnostics, {
			getCurrentDirectory: ts.sys.getCurrentDirectory,
			getCanonicalFileName: (name) => name,
			getNewLine: () => '\n'
		})
	).toBe('');
	const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor as new (
		...args: string[]
	) => (...values: unknown[]) => Promise<unknown>;
	for (const [file, example] of examples) {
		const withoutImport = example.replace(/^import .* from 'web-ml';\n/m, '');
		const js = ts.transpileModule(withoutImport, {
			compilerOptions: { target: ts.ScriptTarget.ES2022 }
		}).outputText;
		const run = new AsyncFunction(
			'ArrayDatasetProvider',
			'createTrainingClient',
			'evaluateClassifier',
			'evaluateRegressor',
			`${js}\nreturn report;`
		);
		const result = await run(
			publicApi.ArrayDatasetProvider,
			publicApi.createTrainingClient,
			publicApi.evaluateClassifier,
			publicApi.evaluateRegressor
		);
		if (file.includes('evaluateClassifier'))
			expect(result).toMatchObject({ task: 'binary', accuracy: 1 });
		else expect(result).toMatchObject({ task: 'regression', r2: expect.closeTo(1, 8) });
	}
}, 60000);
