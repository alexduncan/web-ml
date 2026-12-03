type ModelDocument = {
	id: string;
	documentation: Record<string, string>;
};

type PackageManifest = {
	exports?: Record<string, unknown>;
	files?: string[];
};

const requiredFilePatterns = [
	'specification/public-api',
	'user-guide/models/',
	'user-guide/model-specifications.md'
];

function coversPath(files: readonly string[], path: string): boolean {
	// npm treats a `files` entry as a directory with or without a trailing slash.
	return files.some((pattern) => {
		const directory = pattern.endsWith('/') ? pattern : `${pattern}/`;
		return path === pattern || path.startsWith(directory);
	});
}

function requireValue(condition: unknown, message: string): asserts condition {
	if (!condition) throw new Error(message);
}

export function assertModelSpecificationsPackage(
	manifestValue: unknown,
	models: ModelDocument[],
	availableFiles: ReadonlySet<string>
): void {
	requireValue(
		typeof manifestValue === 'object' && manifestValue !== null,
		'package.json: expected object'
	);
	const manifest = manifestValue as PackageManifest;
	requireValue(Array.isArray(manifest.files), 'package.json.files: expected an array');
	requireValue(
		manifest.exports !== undefined && typeof manifest.exports === 'object',
		'package.json.exports: expected object'
	);
	const exports = manifest.exports as Record<string, unknown>;
	const expectedExports: Record<string, string> = {
		'./model-specifications': './specification/public-api/model-specifications/index.json',
		'./model-specifications/schema':
			'./specification/public-api/model-specifications/schema.json',
		'./model-specifications/*': './specification/public-api/model-specifications/models/*.json'
	};
	for (const [subpath, target] of Object.entries(expectedExports))
		requireValue(
			exports[subpath] === target,
			`package.json.exports: missing or stale model specification export ${subpath}`
		);
	for (const pattern of requiredFilePatterns)
		requireValue(
			coversPath(manifest.files, pattern),
			`package.json.files: missing required model specification pattern ${pattern}`
		);
	for (const path of [
		'specification/public-api/model-specifications/index.json',
		'specification/public-api/model-specifications/schema.json'
	])
		requireValue(availableFiles.has(path), `package file is missing ${path}`);
	for (const model of models) {
		const modelPath = `specification/public-api/model-specifications/models/${model.id}.json`;
		requireValue(availableFiles.has(modelPath), `package file is missing ${modelPath}`);
		requireValue(
			exports[`./model-specifications/${model.id}`] === undefined ||
				exports[`./model-specifications/*`] === expectedExports['./model-specifications/*'],
			`package.json.exports: missing model export for ${model.id}`
		);
		for (const docPath of Object.values(model.documentation)) {
			requireValue(
				availableFiles.has(docPath),
				`package file is missing documentation target ${docPath}`
			);
			requireValue(
				coversPath(manifest.files, docPath),
				`package.json.files: documentation target ${docPath} is not included by a file pattern`
			);
		}
	}
}
