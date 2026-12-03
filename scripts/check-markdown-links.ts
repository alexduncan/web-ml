import { existsSync, readFileSync } from 'node:fs';
import { join, posix } from 'node:path';

export interface MarkdownLinkProblem {
	file: string;
	line: number;
	target: string;
	reason: 'missing-target' | 'ignored-target' | 'outside-repository' | 'missing-anchor';
}

const index = 'specification/README.md';
const referenceLink = /^[ \t]{0,3}\[[^\]]+\]:[ \t]*(<[^>]*>|\S+)/;
const referenceTitle =
	/^(?:[ \t]+(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\((?:\\.|[^()\\])*\)))?[ \t]*$/;
const fenceStart = /^ {0,3}(`{3,}|~{3,})(.*)$/;
const listMarker = /^ {0,3}([-+*]|\d{1,9}[.)])(?=[ \t]|$)/;
const quoteMarker = /^ {0,3}>/;
const headingStart = /^ {0,3}#{1,6}(?:[ \t]+(.*)|$)/;
const thematicBreak = /^ {0,3}(?:(?:\* *){3,}|(?:- *){3,}|(?:_ *){3,})$/;
const setextUnderline = /^ {0,3}(?:=+|-+)[ \t]*$/;
const punctuation = /[!-/:-@\[-`{-~]/;

export function githubSlug(heading: string): string {
	let labelText = '';
	let cursor = 0;
	for (const { labelEnd, end } of inlineLinks(withoutInlineCode(heading), 1)) {
		labelText += heading.slice(cursor, labelEnd);
		cursor = end;
	}
	return (labelText + heading.slice(cursor))
		.replace(/<[^>]*>/g, '')
		.trim()
		.toLowerCase()
		.replace(/[^\p{L}\p{N} _-]/gu, '')
		.replace(/ /g, '-');
}

function expandIndentTabs(text: string, column = 0): string {
	return text.replace(/^[ \t]*\t[ \t]*/, (indentation) => {
		let end = column;
		for (const character of indentation) end += character === '\t' ? 4 - (end % 4) : 1;
		return ' '.repeat(end - column);
	});
}

function indentWidth(text: string): number {
	return /^ */.exec(text)?.[0].length ?? 0;
}

interface MarkdownLine {
	content: string;
	column: number;
}

type Container = { kind: 'quote' } | { kind: 'item'; indent: number; style: string };

function consume(line: MarkdownLine, width: number): MarkdownLine {
	const column = line.column + width;
	return { content: expandIndentTabs(line.content.slice(width), column), column };
}

function consumeQuote(line: MarkdownLine): MarkdownLine | undefined {
	const marker = quoteMarker.exec(line.content)?.[0];
	if (!marker) return undefined;
	const body = consume(line, marker.length);
	return body.content.startsWith(' ') ? consume(body, 1) : body;
}

function* markdownBlocks(text: string): Iterable<{ text: string; line: number }> {
	let fence: string | undefined;
	let indentedAfterFence = false;
	let containers: Container[] = [];
	let paragraph: boolean = false;
	let lines: string[] = [];
	let firstLine = 1;
	for (const [offset, raw] of text.split(/\r?\n/).entries()) {
		let line = { content: expandIndentTabs(raw), column: 0 };
		let matched = 0;
		for (const container of containers) {
			if (container.kind === 'quote') {
				const body = consumeQuote(line);
				if (!body) break;
				line = body;
			} else {
				if (line.content.trim() && indentWidth(line.content) < container.indent) break;
				line = consume(line, container.indent);
			}
			matched++;
		}
		if (fence && matched === containers.length) {
			const [, marker = '', info = ''] = fenceStart.exec(line.content) ?? [];
			if (
				marker.charAt(0) === fence.charAt(0) &&
				marker.length >= fence.length &&
				!info.trim()
			)
				fence = undefined;
			continue;
		}
		// An unclosed fence ends with its enclosing list item or blockquote.
		const leftFence = fence !== undefined;
		fence = undefined;
		const previous = containers;
		containers = previous.slice(0, matched);
		let changed = matched !== previous.length;
		let inParagraph: boolean = paragraph;
		while (line.content.trim()) {
			const quote = consumeQuote(line);
			if (quote) {
				containers.push({ kind: 'quote' });
				line = quote;
			} else {
				const match = listMarker.exec(line.content);
				const list = match?.[1];
				if (!match || !list || thematicBreak.test(line.content)) break;
				const body = consume(line, match[0].length);
				const style = list.slice(-1);
				const oldItem = previous[matched];
				const sibling = oldItem?.kind === 'item' && oldItem.style === style;
				const startsWithOne = list.length === 1 || Number(list.slice(0, -1)) === 1;
				if (inParagraph && !sibling && (!body.content.trim() || !startsWithOne)) break;
				const padding = indentWidth(body.content);
				// More than four spaces leave indented code after the item's first padding space.
				const gap = padding >= 1 && padding <= 4 && body.content.trim() ? padding : 1;
				containers.push({ kind: 'item', indent: match[0].length + gap, style });
				line = consume(body, gap);
			}
			changed = true;
			inParagraph = false;
		}
		const textLine = line.content;
		const [, marker = '', info = ''] = fenceStart.exec(textLine) ?? [];
		const opensFence = marker && (marker.startsWith('~') || !info.includes('`'));
		const blank = !textLine.trim();
		const heading = headingStart.test(textLine);
		const separator: boolean =
			thematicBreak.test(textLine) ||
			(inParagraph && !changed && setextUnderline.test(textLine));
		// Indentation starts code only outside a paragraph and after consuming container prefixes.
		const indentedCode: boolean = !blank && !inParagraph && indentWidth(textLine) >= 4;
		// After a fence loses its container, the still-indented body can be a new code block.
		const skipIndentedCode: boolean = indentedCode && (leftFence || indentedAfterFence);
		if (
			lines.length &&
			(opensFence || blank || heading || separator || changed || skipIndentedCode)
		) {
			yield { text: lines.join('\n'), line: firstLine };
			lines = [];
		}
		if (opensFence) {
			fence = marker;
		} else if (heading) {
			yield { text: textLine, line: offset + 1 };
		} else if (!blank && !separator && !skipIndentedCode) {
			if (!lines.length) firstLine = offset + 1;
			lines.push(textLine);
		}
		const reference = !inParagraph && referenceLink.exec(textLine);
		const definition = reference && referenceTitle.test(textLine.slice(reference[0].length));
		paragraph = !opensFence && !blank && !heading && !separator && !indentedCode && !definition;
		indentedAfterFence = skipIndentedCode || (blank && (leftFence || indentedAfterFence));
	}
	if (lines.length) yield { text: lines.join('\n'), line: firstLine };
}

function withoutInlineCode(text: string): string {
	const runs = [...text.matchAll(/`+/g)];
	let result = '';
	let cursor = 0;
	for (const [i, opening] of runs.entries()) {
		if (opening.index < cursor) continue;
		const escapes = /\\+$/.exec(text.slice(cursor, opening.index))?.[0].length ?? 0;
		if (escapes % 2) continue;
		const closing = runs.find((run, j) => j > i && run[0].length === opening[0].length);
		if (!closing) continue;
		const end = closing.index + closing[0].length;
		result +=
			text.slice(cursor, opening.index) +
			text.slice(opening.index, end).replace(/[^\n]/g, ' ');
		cursor = end;
	}
	return result + text.slice(cursor);
}

export function markdownAnchors(text: string): Set<string> {
	const headings = new Set<string>();
	const anchors = new Set<string>();
	for (const block of markdownBlocks(text)) {
		const heading = headingStart.exec(block.text);
		if (heading) {
			const base = githubSlug((heading[1] ?? '').replace(/[ \t]+#+[ \t]*$/, ''));
			let slug = base;
			for (let suffix = 1; headings.has(slug); suffix++) slug = `${base}-${suffix}`;
			headings.add(slug);
			anchors.add(slug);
		}
		const html = withoutInlineCode(block.text);
		for (const tag of html.matchAll(/<a\b[^>]*>/gi)) {
			for (const [, , anchor] of tag[0].matchAll(/\s(?:id|name)\s*=\s*(["'])(.*?)\1/gi))
				if (anchor !== undefined) anchors.add(anchor);
		}
	}
	return anchors;
}

export function isCheckedMarkdown(path: string): boolean {
	if (!path.endsWith('.md')) return false;
	if (!path.includes('/') || path.startsWith('user-guide/')) return true;
	if (!path.startsWith('specification/')) return false;
	if (path.startsWith('specification/plans/'))
		return (
			path === 'specification/plans/README.md' || path === 'specification/plans/BACKLOG.md'
		);
	if (path.startsWith('specification/requests/')) {
		const record = path.slice('specification/requests/'.length);
		return record === 'README.md' || (record.includes('/') && !record.startsWith('archive/'));
	}
	return true;
}

function unwrapTarget(target: string): string {
	return target.startsWith('<') ? target.slice(1, -1) : target;
}

function linkDestination(
	text: string,
	offset: number
): { target: string; end: number } | undefined {
	const leading = /^\s*/.exec(text.slice(offset))?.[0].length ?? 0;
	const start = offset + leading;
	const angle = /^<(?:\\[^\n]|[^<>\n])*?>/.exec(text.slice(start))?.[0];
	let end = start + (angle?.length ?? 0);
	if (angle === undefined) {
		let parentheses = 0;
		for (; end < text.length; end++) {
			const character = text.charAt(end);
			if (character === '\\' && punctuation.test(text.charAt(end + 1))) end++;
			else if (character === '(') parentheses++;
			else if (character === ')' && parentheses) parentheses--;
			else if (/[\s<>()]/.test(character)) break;
		}
		if (parentheses) return undefined;
	}
	const close = /^(?:\s+"(?:\\.|[^"\\])*"\s*|\s*)\)/.exec(text.slice(end));
	if (!close) return undefined;
	return { target: unwrapTarget(text.slice(start, end)), end: end + close[0].length };
}

interface InlineLink {
	target: string;
	line: number;
	labelEnd: number;
	end: number;
}

function* inlineLinks(text: string, firstLine: number): Iterable<InlineLink> {
	const labels: number[] = [];
	let line = firstLine;
	for (let offset = 0; offset < text.length; offset++) {
		const character = text.charAt(offset);
		if (character === '\n') line++;
		else if (character === '\\' && punctuation.test(text.charAt(offset + 1))) offset++;
		else if (character === '[') labels.push(line);
		else if (character === ']') {
			const openingLine = labels.pop();
			if (openingLine === undefined || text.charAt(offset + 1) !== '(') continue;
			const destination = linkDestination(text, offset + 2);
			if (!destination) continue;
			yield { ...destination, line: openingLine, labelEnd: offset };
			line += text.slice(offset, destination.end).match(/\n/g)?.length ?? 0;
			offset = destination.end - 1;
		}
	}
}

function* markdownLinks(text: string): Iterable<{ target: string; line: number }> {
	for (const block of markdownBlocks(text)) {
		const links: { target: string; line: number }[] = [];
		const prose = withoutInlineCode(block.text)
			.split('\n')
			.map((line, offset) => {
				const reference = referenceLink.exec(line)?.[1];
				if (reference === undefined) return line;
				links.push({ target: unwrapTarget(reference), line: block.line + offset });
				return ' '.repeat(line.length);
			});
		links.push(...inlineLinks(prose.join('\n'), block.line));
		yield* links.sort((left, right) => left.line - right.line);
	}
}

function decode(target: string): string {
	const unescaped = target.replace(/\\([!-/:-@\[-`{-~])/g, '$1');
	try {
		return decodeURIComponent(unescaped);
	} catch {
		return unescaped;
	}
}

function resolveTarget(
	file: string,
	target: string
): { path: string; fragment: string } | undefined {
	if (/^(?:[A-Za-z][A-Za-z0-9+.-]*:|\/\/)/.test(target)) return undefined;
	const hash = target.indexOf('#');
	const path = decode(hash < 0 ? target : target.slice(0, hash));
	const relative = posix.join(posix.dirname(file), path).replace(/\/$/, '');
	return {
		path: !path ? file : posix.isAbsolute(path) ? path : relative,
		fragment: hash < 0 ? '' : decode(target.slice(hash + 1))
	};
}

export function checkMarkdownLinks(
	root: string,
	candidates: readonly string[]
): MarkdownLinkProblem[] {
	const files = new Set(candidates);
	const anchorsByFile = new Map<string, Set<string>>();
	const problems: MarkdownLinkProblem[] = [];
	for (const file of files) {
		if (!isCheckedMarkdown(file) || !existsSync(join(root, file))) continue;
		for (const { target, line } of markdownLinks(readFileSync(join(root, file), 'utf8'))) {
			const resolved = resolveTarget(file, target);
			if (!resolved) continue;
			const { path, fragment } = resolved;
			const absolute = join(root, path);
			const directory = path === '.' ? '' : `${path}/`;
			let reason: MarkdownLinkProblem['reason'] | undefined;
			if (posix.isAbsolute(path) || path === '..' || path.startsWith('../'))
				reason = 'outside-repository';
			else if (!existsSync(absolute)) reason = 'missing-target';
			else if (
				!files.has(path) &&
				!candidates.some((candidate) => candidate.startsWith(directory))
			)
				reason = 'ignored-target';
			else if (
				fragment &&
				files.has(path) &&
				path.endsWith('.md') &&
				!/^L\d+(?:-L\d+)?$/.test(fragment)
			) {
				let anchors = anchorsByFile.get(path);
				if (!anchors) {
					anchors = markdownAnchors(readFileSync(absolute, 'utf8'));
					anchorsByFile.set(path, anchors);
				}
				if (!anchors.has(fragment)) reason = 'missing-anchor';
			}
			if (reason) problems.push({ file, line, target, reason });
		}
	}
	return problems;
}

export function specificationIndexGaps(root: string, candidates: readonly string[]): string[] {
	const linked = new Set<string>();
	for (const { target } of markdownLinks(readFileSync(join(root, index), 'utf8'))) {
		const resolved = resolveTarget(index, target);
		if (resolved) linked.add(resolved.path);
	}
	return candidates.filter(
		(path) =>
			path.startsWith('specification/') &&
			path.endsWith('.md') &&
			path !== index &&
			!path.startsWith('specification/plans/') &&
			!path.startsWith('specification/requests/') &&
			!linked.has(path)
	);
}

export function repositoryCandidates(root: string): string[] {
	const result = Bun.spawnSync(
		['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'],
		{
			cwd: root
		}
	);
	if (result.exitCode !== 0) throw new Error(`git ls-files failed: ${result.stderr.toString()}`);
	return result.stdout.toString().split('\0').filter(Boolean);
}
