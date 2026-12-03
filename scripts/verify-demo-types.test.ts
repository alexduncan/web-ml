import { expect, test } from 'bun:test';
import ts from 'typescript';

test('the demo compiles against public declarations', () => {
	const config = ts.readConfigFile('tsconfig.demo.json', ts.sys.readFile);
	if (config.error)
		throw new Error(ts.flattenDiagnosticMessageText(config.error.messageText, '\n'));
	const parsed = ts.parseJsonConfigFileContent(config.config, ts.sys, '.');
	const program = ts.createProgram(parsed.fileNames, parsed.options);
	const diagnostics = [...parsed.errors, ...ts.getPreEmitDiagnostics(program)];
	expect(
		ts.formatDiagnosticsWithColorAndContext(diagnostics, {
			getCurrentDirectory: ts.sys.getCurrentDirectory,
			getCanonicalFileName: (name) => name,
			getNewLine: () => '\n'
		})
	).toBe('');
}, 30000);
