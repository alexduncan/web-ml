import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import ts from 'typescript';

/** One documented example: a TypeScript fence inside a `##` section of a published document. */
export interface GuideExample {
	/** Repository-relative path of the Markdown document. */
	readonly document: string;
	/** Exact text of the `##` heading whose section holds the fence. */
	readonly heading: string;
	/** Zero-based fence to use when the section holds more than one TypeScript fence. */
	readonly fence?: number;
}

/**
 * Every registered public usage example. Each snippet is a standalone module that imports from
 * the package root. Model guide "Quick Example" fences are discovered separately.
 */
export const REGISTERED_GUIDE_EXAMPLES: readonly GuideExample[] = [
	{
		document: 'user-guide/progress-events.md',
		heading: 'Waiting for another training run',
		fence: 0
	},
	{ document: 'README.md', heading: 'Comparing models' },
	{ document: 'README.md', heading: 'Class weights, priors and cutoffs' },
	{ document: 'README.md', heading: 'Reproducible stratified holdouts', fence: 0 },
	{ document: 'README.md', heading: 'Reproducible stratified holdouts', fence: 1 },
	{ document: 'README.md', heading: 'Mixed and incomplete tabular data' },
	{
		document: 'specification/public-api/tabular-preprocessing.md',
		heading: 'Standalone example'
	},
	{
		document: 'specification/public-api/tabular-preprocessing.md',
		heading: 'Fold mappings and the tuning winner'
	},
	{
		document: 'specification/public-api/stratified-partitions.md',
		heading: 'Standalone example'
	},
	{
		document: 'specification/public-api/model-comparison.md',
		heading: 'Standalone example'
	},
	{ document: 'specification/public-api/partition-plans.md', heading: 'Standalone example' },
	{ document: 'user-guide/evaluation.md', heading: 'Comparing two cross-validated models' },
	{ document: 'user-guide/evaluation.md', heading: 'Sharing folds across models' },
	{ document: 'user-guide/evaluation.md', heading: 'Diagnosing a dataset before training' },
	{ document: 'user-guide/training.md', heading: 'Persistent Training State' },
	{ document: 'user-guide/training.md', heading: 'Tabular preprocessing' },
	{ document: 'user-guide/training.md', heading: 'Per-column preprocessing options' },
	{ document: 'user-guide/training.md', heading: 'Datetime columns' },
	{ document: 'user-guide/models/decision-tree-classifier.md', heading: 'Categorical splits' },
	{ document: 'user-guide/dataset-provider.md', heading: 'Raw tabular sources' },
	{ document: 'user-guide/evaluation.md', heading: 'Scoring a model on validation data' },
	{ document: 'user-guide/evaluation.md', heading: 'Metric functions' },
	{ document: 'user-guide/evaluation.md', heading: 'Partitioned classifier evaluation' },
	{ document: 'user-guide/evaluation.md', heading: 'Fixed options and shared diagnostics' },
	{ document: 'user-guide/evaluation.md', heading: 'Running an Evaluation' },
	{ document: 'user-guide/evaluation.md', heading: 'Nested trial histories and refit' },
	{ document: 'user-guide/evaluation.md', heading: 'Inspecting fitted fold models', fence: 0 },
	{ document: 'user-guide/evaluation.md', heading: 'Inspecting fitted fold models', fence: 1 },
	{ document: 'user-guide/evaluation.md', heading: 'Keeping the evaluated holdout fit' },
	{ document: 'user-guide/evaluation.md', heading: 'Evaluate a fitted model' },
	{
		document: 'user-guide/evaluation.md',
		heading: 'Cross-validation with tabular preprocessing'
	},
	{
		document: 'user-guide/evaluation.md',
		heading: 'Checking stratified partition feasibility'
	},
	{ document: 'specification/public-api/training-cost.md', heading: 'Standalone example' },
	{ document: 'user-guide/tuning.md', heading: 'Estimating training cost' },
	{ document: 'README.md', heading: 'Estimating training cost' },
	{ document: 'user-guide/tuning.md', heading: 'Trial reports and scorer axes' },
	{ document: 'user-guide/tuning.md', heading: 'Fold scores and the winning trial' },
	{ document: 'user-guide/tuning.md', heading: 'Multi-label tuning' },
	{
		document: 'user-guide/tuning.md',
		heading: 'Target-specific result from the training client'
	},
	{ document: 'user-guide/tuning.md', heading: 'Basic Tuning' },
	{ document: 'user-guide/tuning.md', heading: 'Tuning with tabular preprocessing' },
	{ document: 'user-guide/model-inspection.md', heading: 'Decision tree structure' },
	{ document: 'user-guide/model-inspection.md', heading: 'Feature contributions' },
	{ document: 'user-guide/model-inspection.md', heading: 'MLP validation loss' },
	{ document: 'user-guide/model-inspection.md', heading: 'MLP early stopping and weight decay' },
	{ document: 'user-guide/model-inspection.md', heading: 'Permutation importance' },
	{ document: 'user-guide/model-inspection.md', heading: 'Grouped permutation importance' },
	{ document: 'user-guide/models/logistic-regression.md', heading: 'One-vs-rest or multinomial' },
	{ document: 'user-guide/models/logistic-regression.md', heading: 'Class weights' },
	{
		document: 'user-guide/models/decision-tree-classifier.md',
		heading: 'Pruning and leaf budgets'
	},
	{ document: 'user-guide/models/decision-tree-classifier.md', heading: 'Class weights' },
	{ document: 'user-guide/models/support-vector-classifier.md', heading: 'Class weights' },
	{ document: 'user-guide/models/gaussian-nb.md', heading: 'Class priors' },
	{ document: 'user-guide/models/multinomial-nb.md', heading: 'Class priors' },
	{ document: 'user-guide/models/bernoulli-nb.md', heading: 'Class priors' }
];

const FENCE = /```(?:ts|typescript)\n([\s\S]*?)```/g;

/**
 * Read the source of one registered example, failing on a missing or ambiguous fence.
 *
 * @param root - Directory that contains the documents.
 * @param example - The registered document and heading.
 * @returns The TypeScript source of the selected fence.
 * @throws {Error} Naming the document and heading when the document, the heading, or the fence is
 * missing, when the heading occurs more than once, or when several fences exist without an index.
 */
export function readGuideExample(root: string, example: GuideExample): string {
	const label = `${example.document} "${example.heading}"`;
	const path = join(root, example.document);
	if (!existsSync(path)) throw new Error(`Missing guide example document: ${label}`);
	const text = readFileSync(path, 'utf8');
	const marker = `\n## ${example.heading}\n`;
	const padded = `\n${text}`;
	const start = padded.indexOf(marker);
	if (start < 0) throw new Error(`Missing guide example heading: ${label}`);
	if (padded.indexOf(marker, start + 1) >= 0)
		throw new Error(`Ambiguous guide example heading appears more than once: ${label}`);
	const end = padded.indexOf('\n## ', start + marker.length);
	const section = padded.slice(start, end < 0 ? undefined : end);
	const fences = [...section.matchAll(FENCE)].map((match) => match[1]!);
	if (fences.length === 0) throw new Error(`Missing TypeScript fence: ${label}`);
	if (example.fence === undefined && fences.length > 1)
		throw new Error(
			`Ambiguous TypeScript fences (${fences.length}) with no fence index: ${label}`
		);
	const source = fences[example.fence ?? 0];
	if (source === undefined)
		throw new Error(`Missing TypeScript fence ${example.fence}: ${label}`);
	return source;
}

/**
 * Collect every registered example, plus each model guide's first "Quick Example" fence.
 *
 * @param root - Directory that contains the documents.
 * @param registry - Examples to read; defaults to {@link REGISTERED_GUIDE_EXAMPLES}.
 * @param modelGuides - Whether to include `user-guide/models/*.md` quick examples.
 * @returns Virtual file names (which identify document and heading) mapped to their sources.
 * @throws {Error} If a registered example is missing or ambiguous.
 */
export function collectGuideExamples(
	root = '.',
	registry: readonly GuideExample[] = REGISTERED_GUIDE_EXAMPLES,
	modelGuides = true
): Map<string, string> {
	const examples = new Map<string, string>();
	if (modelGuides && existsSync(join(root, 'user-guide/models')))
		for (const file of readdirSync(join(root, 'user-guide/models')).filter((name) =>
			name.endsWith('.md')
		)) {
			const text = readFileSync(join(root, 'user-guide/models', file), 'utf8');
			const example = text.match(
				/## Quick Example[\s\S]*?```(?:ts|typescript)\n([\s\S]*?)```/
			);
			if (example?.[1] !== undefined)
				examples.set(
					join(root, `user-guide/models/${file}#Quick-Example.example.ts`),
					example[1]
				);
		}
	for (const example of registry)
		examples.set(
			join(root, `${example.document}#${example.heading.replaceAll(' ', '-')}.example.ts`),
			readGuideExample(root, example)
		);
	return examples;
}

/** How snippets resolve `web-ml`. */
export type GuideExampleMode =
	{ readonly kind: 'source'; readonly entry: string } | { readonly kind: 'package' };

/**
 * Compile every example as its own strict consumer module.
 *
 * `source` mode maps `web-ml` to a source entry, for isolated Bun tests. `package` mode resolves
 * `web-ml` through the package manifest at `root` and requires its types entry to be the built
 * `dist/index.d.ts`. In both modes only `web-ml` can be imported: relative paths, source
 * aliases and private modules fail as unresolved.
 *
 * @param root - Package root holding `package.json` and the documents.
 * @param mode - Resolution mode.
 * @param registry - Examples to compile; defaults to the registered set.
 * @param modelGuides - Whether to include model guide quick examples.
 * @returns Formatted diagnostics, or an empty string when every snippet compiles.
 * @throws {Error} For a missing or ambiguous fence, a manifest without a usable types entry, a
 * types entry that is not the emitted `dist/index.d.ts`, or a missing declaration file.
 */
export function compileGuideExamples(
	root: string,
	mode: GuideExampleMode,
	registry: readonly GuideExample[] = REGISTERED_GUIDE_EXAMPLES,
	modelGuides = true
): string {
	const examples = collectGuideExamples(root, registry, modelGuides);
	if (examples.size === 0) throw new Error('No guide examples were registered.');
	let entry: string;
	if (mode.kind === 'package') {
		const manifest = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8')) as {
			readonly types?: string;
			readonly exports?: { readonly '.'?: { readonly types?: string } | string };
		};
		const rootExport = manifest.exports?.['.'];
		const declared =
			(typeof rootExport === 'object' ? rootExport.types : undefined) ?? manifest.types;
		if (!declared) throw new Error('package.json declares no types entry for web-ml.');
		entry = resolve(root, declared);
		if (entry !== resolve(root, 'dist/index.d.ts'))
			throw new Error(
				`The types entry ${declared} must resolve to the built dist/index.d.ts, not a source entry.`
			);
		if (!existsSync(entry)) throw new Error(`The built declaration entry ${entry} is missing.`);
	} else entry = resolve(root, mode.entry);
	const options: ts.CompilerOptions = {
		noEmit: true,
		strict: true,
		skipLibCheck: true,
		target: ts.ScriptTarget.ESNext,
		module: ts.ModuleKind.ESNext,
		moduleResolution: ts.ModuleResolutionKind.Bundler,
		lib: ['lib.esnext.d.ts', 'lib.dom.d.ts', 'lib.dom.iterable.d.ts'],
		types: []
	};
	const host = ts.createCompilerHost(options);
	const names = new Set([...examples.keys()].map((name) => resolve(name)));
	const sources = new Map([...examples].map(([name, source]) => [resolve(name), source]));
	const originalGetSourceFile = host.getSourceFile.bind(host);
	host.getSourceFile = (fileName, languageVersion, onError, shouldCreateNewSourceFile) => {
		const source = sources.get(resolve(fileName));
		return source === undefined
			? originalGetSourceFile(fileName, languageVersion, onError, shouldCreateNewSourceFile)
			: ts.createSourceFile(fileName, source, languageVersion);
	};
	const originalFileExists = host.fileExists.bind(host);
	host.fileExists = (fileName) => names.has(resolve(fileName)) || originalFileExists(fileName);
	host.resolveModuleNames = (moduleNames, containingFile) =>
		moduleNames.map((name) => {
			// Declarations and sources behind the entry resolve normally; snippets see only `web-ml`.
			if (!names.has(resolve(containingFile)))
				return ts.resolveModuleName(name, containingFile, options, host).resolvedModule;
			return name === 'web-ml'
				? {
						resolvedFileName: entry,
						extension: entry.endsWith('.d.ts') ? ts.Extension.Dts : ts.Extension.Ts,
						isExternalLibraryImport: false
					}
				: undefined;
		});
	const program = ts.createProgram([...names], options, host);
	return ts.formatDiagnosticsWithColorAndContext(
		ts.getPreEmitDiagnostics(program).filter((diagnostic) => {
			// Only snippet diagnostics matter here; declaration health is verified separately.
			const file = diagnostic.file?.fileName;
			return file === undefined || names.has(resolve(file));
		}),
		{
			getCurrentDirectory: () => dirname(resolve(root, 'x')),
			getCanonicalFileName: (name) => name,
			getNewLine: () => '\n'
		}
	);
}
