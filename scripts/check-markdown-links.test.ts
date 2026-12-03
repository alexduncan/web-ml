import { afterEach, expect, test } from 'bun:test';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import {
	checkMarkdownLinks,
	githubSlug,
	isCheckedMarkdown,
	markdownAnchors,
	repositoryCandidates,
	specificationIndexGaps
} from './check-markdown-links';

const temporaryRoots: string[] = [];
const repoRoot = join(import.meta.dir, '..');

async function fixture(files: Record<string, string>): Promise<string> {
	const root = await mkdtemp(join(tmpdir(), 'web-ml-markdown-links-'));
	temporaryRoots.push(root);
	for (const [relative, contents] of Object.entries(files)) {
		const path = join(root, relative);
		await mkdir(dirname(path), { recursive: true });
		await writeFile(path, contents);
	}
	return root;
}

afterEach(async () => {
	await Promise.all(
		temporaryRoots.splice(0).map((root) => rm(root, { recursive: true, force: true }))
	);
});

test('repository Markdown links resolve', () => {
	const problems = checkMarkdownLinks(repoRoot, repositoryCandidates(repoRoot));
	expect(
		problems.map(({ file, line, target, reason }) => `${file}:${line} ${target} (${reason})`)
	).toEqual([]);
});

test('the specification index links every eligible document', () => {
	expect(specificationIndexGaps(repoRoot, repositoryCandidates(repoRoot))).toEqual([]);
});

test('reports missing, ignored, and outside-repository targets', async () => {
	const root = await fixture({
		'README.md': '[missing](missing.md)\n[ignored](docs/)\n[outside](../escape.md)\n',
		'docs/index.html': '<h1>Generated docs</h1>'
	});
	expect(checkMarkdownLinks(root, ['README.md'])).toEqual([
		{ file: 'README.md', line: 1, target: 'missing.md', reason: 'missing-target' },
		{ file: 'README.md', line: 2, target: 'docs/', reason: 'ignored-target' },
		{ file: 'README.md', line: 3, target: '../escape.md', reason: 'outside-repository' }
	]);
});

test('resolves duplicate headings, explicit anchors, images, title syntax, and line ranges', async () => {
	const root = await fixture({
		'README.md': [
			'[duplicate](<guide/My File.md#repeat-1> "duplicate heading")',
			'[explicit](guide/My%20File.md#manual)',
			'[named](guide/My%20File.md#named)',
			'[lines](code.ts#L12-L20)',
			'[bad](guide/My%20File.md#absent)',
			'![plot](guide/plot(1).png "plot title")',
			'[directory](guide/)'
		].join('\n'),
		'guide/My File.md': '# Repeat\n# Repeat\n<a id="manual"></a>\n<a name="named"></a>',
		'guide/plot(1).png': '',
		'code.ts': ''
	});
	expect(
		checkMarkdownLinks(root, ['README.md', 'guide/My File.md', 'guide/plot(1).png', 'code.ts'])
	).toEqual([
		{
			file: 'README.md',
			line: 5,
			target: 'guide/My%20File.md#absent',
			reason: 'missing-anchor'
		}
	]);
});

test('skips fenced and inline code and external URLs, and checks references and same-file anchors', async () => {
	const root = await fixture({
		'README.md': [
			'# Local heading',
			'```md',
			'[not checked](missing.md)',
			'```',
			'~~~',
			'## Hidden heading',
			'[also skipped](missing.md)',
			'~~~',
			'`[example](missing.md)` and `` `[example](missing.md)` ``',
			'[external](https://example.test) [email](mailto:dev@example.test) [remote](//example.test)',
			'[good]: local.md',
			'[bad]: <missing ref.md> "reference title"',
			'[same](#local-heading) [hidden](#hidden-heading)'
		].join('\n'),
		'local.md': '# Local'
	});
	expect(checkMarkdownLinks(root, ['README.md', 'local.md'])).toEqual([
		{ file: 'README.md', line: 12, target: 'missing ref.md', reason: 'missing-target' },
		{ file: 'README.md', line: 13, target: '#hidden-heading', reason: 'missing-anchor' }
	]);
});

test('slugs preserve heading text and apply the GitHub character rules', () => {
	expect(githubSlug('2. Workflow & Domain Skills')).toBe('2-workflow--domain-skills');
	expect(githubSlug('PolynomialRegression migration work')).toBe(
		'polynomialregression-migration-work'
	);
	expect(githubSlug('`Bun` [Über_1](guide.md) <em>tests</em>')).toBe('bun-über_1-tests');
	expect([...markdownAnchors('## Hello ##\n## Hello\n### Hello')]).toEqual([
		'hello',
		'hello-1',
		'hello-2'
	]);
});

test('tracks multiline links and linked images while skipping literal Markdown', async () => {
	const root = await fixture({
		'README.md': [
			'[![badge](missing-badge.svg)](status.md)',
			'[nested](missing(a(b)).md)',
			'[wrapped](',
			'  missing.md "optional title")',
			'',
			'This code span starts here: `example',
			'[inside code](literal.md)`.',
			'',
			'> ```md',
			'> [inside a quoted fence](quoted-example.md)',
			'> ```',
			'\\[escaped opener](escaped-example.md)'
		].join('\n'),
		'status.md': '# Status'
	});
	expect(checkMarkdownLinks(root, ['README.md', 'status.md'])).toEqual([
		{ file: 'README.md', line: 1, target: 'missing-badge.svg', reason: 'missing-target' },
		{ file: 'README.md', line: 2, target: 'missing(a(b)).md', reason: 'missing-target' },
		{ file: 'README.md', line: 3, target: 'missing.md', reason: 'missing-target' }
	]);
});

test.each([
	['a bullet', ['- ```md', '  [literal](example.md)', '  ```']],
	['an ordered item', ['10. Setup', '', '    ~~~md', '    [literal](example.md)', '    ~~~']],
	['a nested quoted item', ['> - 1. ~~~md', '>      [literal](example.md)', '>      ~~~']],
	['a blockquote in a bullet', ['- > ~~~md', '  > [literal](example.md)', '  > ~~~']],
	[
		'a blockquote in an ordered item',
		['10. Setup', '    > ~~~md', '    > [literal](example.md)', '    > ~~~']
	],
	['a tab-indented item', ['-\t~~~md', '\t[literal](example.md)', '\t~~~']],
	['an item with an unclosed fence', ['- ```md', '  [literal](example.md)']]
])('skips fences inside %s and checks the next link', async (_label, example) => {
	const root = await fixture({
		'README.md': [...example, '', '[real](missing.md)'].join('\n')
	});
	expect(checkMarkdownLinks(root, ['README.md'])).toEqual([
		{
			file: 'README.md',
			line: example.length + 2,
			target: 'missing.md',
			reason: 'missing-target'
		}
	]);
});

test('only an ordered list starting at 1 can interrupt a paragraph', async () => {
	const root = await fixture({
		'README.md': ['Introductory paragraph', '2. ~~~md', '   [real](missing.md)', '   ~~~'].join(
			'\n'
		),
		'CONTRIBUTING.md': [
			'Another paragraph',
			'1. ~~~md',
			'   [literal](example.md)',
			'   ~~~',
			'',
			'[real](after.md)'
		].join('\n')
	});
	expect(checkMarkdownLinks(root, ['README.md', 'CONTRIBUTING.md'])).toEqual([
		{ file: 'README.md', line: 3, target: 'missing.md', reason: 'missing-target' },
		{ file: 'CONTRIBUTING.md', line: 6, target: 'after.md', reason: 'missing-target' }
	]);
});

test.each(['01.', '000000001)'])('allows %s to interrupt a paragraph', async (marker) => {
	const indent = ' '.repeat(marker.length + 1);
	const root = await fixture({
		'README.md': [
			'Introductory paragraph',
			`${marker} ~~~md`,
			`${indent}[literal](example.md)`,
			`${indent}~~~`,
			'[real](missing.md)'
		].join('\n')
	});
	expect(checkMarkdownLinks(root, ['README.md'])).toEqual([
		{ file: 'README.md', line: 5, target: 'missing.md', reason: 'missing-target' }
	]);
});

test.each([
	['document', '    indented code', ''],
	['blockquote', '>     indented code', '> '],
	['list item', '-     indented code', '  ']
])('allows a list to start at 2 after indented code inside a %s', async (_label, code, prefix) => {
	const root = await fixture({
		'README.md': [
			code,
			`${prefix}2. ~~~md`,
			`${prefix}   [literal](example.md)`,
			`${prefix}   ~~~`,
			`${prefix}[real](missing.md)`
		].join('\n')
	});
	expect(checkMarkdownLinks(root, ['README.md'])).toEqual([
		{ file: 'README.md', line: 5, target: 'missing.md', reason: 'missing-target' }
	]);
});

test('preserves a paragraph across hanging indentation before a zero-padded 2', async () => {
	const root = await fixture({
		'README.md': [
			'Introductory paragraph',
			'    continuation',
			'02. ~~~md',
			'    [real](missing.md)'
		].join('\n')
	});
	expect(checkMarkdownLinks(root, ['README.md'])).toEqual([
		{ file: 'README.md', line: 4, target: 'missing.md', reason: 'missing-target' }
	]);
});

test.each([
	['a reference-shaped continuation', ['Paragraph', '[ref]: README.md']],
	['an invalid definition', ['[ref]: README.md trailing content']]
])('keeps hanging indentation in a paragraph after %s', async (_label, paragraph) => {
	const root = await fixture({
		'README.md': [...paragraph, '    [real](missing.md)'].join('\n')
	});
	expect(checkMarkdownLinks(root, ['README.md'])).toEqual([
		{
			file: 'README.md',
			line: paragraph.length + 1,
			target: 'missing.md',
			reason: 'missing-target'
		}
	]);
});

test.each([
	['Paragraph', '001.'],
	['    Indented code', '002.']
])('skips indented code after a dedented list fence (%s, %s)', async (before, marker) => {
	const root = await fixture({
		'README.md': [
			before,
			marker + ' ```md',
			'    [literal](example.md)',
			'    ```',
			'[real](missing.md)'
		].join('\n')
	});
	expect(checkMarkdownLinks(root, ['README.md'])).toEqual([
		{ file: 'README.md', line: 5, target: 'missing.md', reason: 'missing-target' }
	]);
});

test('checks index and receipt Markdown while excluding plan and consumer request bodies', () => {
	for (const path of [
		'README.md',
		'user-guide/models/example.md',
		'specification/plans/README.md',
		'specification/plans/BACKLOG.md',
		'specification/requests/README.md',
		'specification/requests/receipts/request.md'
	])
		expect(isCheckedMarkdown(path)).toBe(true);
	for (const path of [
		'specification/plans/active.md',
		'specification/plans/history/active.md',
		'specification/plans/archive/old.md',
		'specification/requests/consumer.md',
		'specification/requests/archive/consumer.md',
		'other/README.md'
	])
		expect(isCheckedMarkdown(path)).toBe(false);
});

test('reports only unlinked documents eligible for the specification index', async () => {
	const files = {
		'specification/README.md': '[linked](internals/linked.md#heading)',
		'specification/internals/linked.md': '# Heading',
		'specification/internals/x.md': '# Unlinked',
		'specification/plans/active.md': '',
		'specification/requests/receipts/request.md': ''
	};
	const root = await fixture(files);
	expect(specificationIndexGaps(root, Object.keys(files))).toEqual([
		'specification/internals/x.md'
	]);
});
