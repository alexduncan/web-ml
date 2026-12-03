import { expect, test } from 'bun:test';
import ts from 'typescript';
import { readFileSync } from 'node:fs';

test('public duration summaries match the canonical table', () => {
	const config = ts.readConfigFile('tsconfig.json', ts.sys.readFile);
	if (config.error)
		throw new Error(ts.flattenDiagnosticMessageText(config.error.messageText, '\n'));
	const parsed = ts.parseJsonConfigFileContent(config.config, ts.sys, '.');
	const program = ts.createProgram(['index.ts'], parsed.options);
	const checker = program.getTypeChecker();
	const entry = program.getSourceFile('index.ts');
	if (!entry) throw new Error('Missing root entry point');
	const module = checker.getSymbolAtLocation(entry);
	if (!module) throw new Error('Missing root module');
	const found = new Map<string, string>();
	for (const exported of checker.getExportsOfModule(module)) {
		const symbol =
			exported.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(exported) : exported;
		for (const declaration of symbol.declarations ?? []) {
			if (!ts.isInterfaceDeclaration(declaration) && !ts.isTypeAliasDeclaration(declaration))
				continue;
			const visit = (node: ts.Node, discriminator = ''): void => {
				if (ts.isTypeLiteralNode(node)) {
					const tag = node.members.find(
						(member) =>
							ts.isPropertySignature(member) &&
							member.name?.getText() === 'type' &&
							member.type &&
							ts.isLiteralTypeNode(member.type)
					);
					if (
						tag &&
						ts.isPropertySignature(tag) &&
						tag.type &&
						ts.isLiteralTypeNode(tag.type) &&
						ts.isStringLiteral(tag.type.literal)
					)
						discriminator = '[' + tag.type.literal.text + ']';
				}
				if (
					ts.isPropertySignature(node) &&
					node.name &&
					/^(durationMs|.*DurationMs)$/.test(node.name.getText())
				) {
					const key = exported.name + discriminator + '.' + node.name.getText();
					const property = checker.getSymbolAtLocation(node.name);
					if (!property) throw new Error('Missing symbol: ' + key);
					if (found.has(key)) throw new Error('Duplicate declaration: ' + key);
					found.set(
						key,
						ts.displayPartsToString(property.getDocumentationComment(checker))
					);
				}
				ts.forEachChild(node, (child) => visit(child, discriminator));
			};
			visit(declaration);
		}
	}
	const text = readFileSync('specification/public-api/timing.md', 'utf8');
	const section = text.split(/^## Duration definitions\s*$/m)[1]?.split(/^## /m)[0];
	if (!section) throw new Error('Missing duration definitions table');
	const lines = section.trim().split('\n');
	if (
		!/^\|\s*Declaration\s*\|\s*Definition\s*\|$/.test(lines[0] ?? '') ||
		!/^\|[\s:-]+\|[\s:-]+\|$/.test(lines[1] ?? '')
	)
		throw new Error('Malformed duration table header');
	const rows = new Map<string, string>();
	for (const line of lines.slice(2)) {
		const match = line.match(/^\|\s*`([^`]+)`\s*\|\s*([^|]+?)\s*\|$/);
		if (!match) throw new Error('Malformed duration row: ' + line);
		const [, key, value] = match;
		if (rows.has(key!)) throw new Error('Duplicate duration row: ' + key);
		rows.set(key!, value!);
	}
	const normalise = (value: string) => value.replace(/\s+/g, ' ').trim();
	for (const key of new Set([...found.keys(), ...rows.keys()])) {
		expect(found.has(key), 'Missing declaration: ' + key).toBe(true);
		expect(rows.has(key), 'Missing table row: ' + key).toBe(true);
		expect(normalise(found.get(key) ?? ''), 'Definition mismatch: ' + key).toBe(
			normalise(rows.get(key) ?? '')
		);
	}
});
