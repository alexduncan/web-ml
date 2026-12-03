import { readdir, readFile } from 'node:fs/promises';
import { join, relative } from 'node:path';

type JsonRecord = Record<string, unknown>;

const root = process.argv[2] ?? process.cwd();
const families = new Set([
	'bayesian',
	'distance-based',
	'linear',
	'neural-networks',
	'support-vector-machines',
	'trees',
	'clustering',
	'dimensionality-reduction'
]);
const tasks = new Set(['classification', 'regression', 'clustering', 'dimensionality-reduction']);
const defaultKinds = new Set([
	'fixed',
	'data-derived',
	'conditional',
	'random-if-omitted',
	'unspecified'
]);
const scaleSensitivities = new Set(['sensitive', 'invariant', 'not-applicable']);
const REQUIRED_MODEL_KEYS = [
	'schemaVersion',
	'id',
	'name',
	'lastUpdated',
	'taskType',
	'familyId',
	'acronym',
	'description',
	'documentation',
	'hyperparameters',
	'metrics'
];
const ALLOWED_MODEL_KEYS = [...REQUIRED_MODEL_KEYS, 'inputScaleSensitivity'];

function assert(condition: unknown, message: string): asserts condition {
	if (!condition) throw new Error(message);
}

function isRecord(value: unknown): value is JsonRecord {
	return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function enumValues(value: unknown): string[] {
	if (Array.isArray(value)) return value.flatMap(enumValues);
	if (!isRecord(value)) return [];
	const values = Array.isArray(value.enum)
		? value.enum.filter((entry): entry is string => typeof entry === 'string')
		: [];
	if (typeof value.const === 'string') values.push(value.const);
	return [...values, ...Object.values(value).flatMap(enumValues)];
}

function isIsoDate(value: unknown): value is string {
	if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
	const [year, month, day] = value.split('-').map(Number);
	const date = new Date(Date.UTC(year!, month! - 1, day));
	return (
		date.getUTCFullYear() === year &&
		date.getUTCMonth() === month! - 1 &&
		date.getUTCDate() === day
	);
}

function splitTableCells(line: string): string[] {
	return line
		.trim()
		.replace(/^\|/, '')
		.replace(/\|$/, '')
		.split(/(?<!\\)\|/)
		.map((cell) => cell.trim().replaceAll('\\|', '|'));
}

async function readJson(path: string): Promise<unknown> {
	let source: string;
	try {
		source = await readFile(path, 'utf8');
	} catch (error) {
		throw new Error(`${relative(root, path)}: could not read JSON file (${String(error)})`);
	}
	try {
		return JSON.parse(source);
	} catch (error) {
		throw new Error(`${relative(root, path)}: malformed JSON (${String(error)})`);
	}
}

function validateModel(value: unknown, path: string): asserts value is JsonRecord {
	assert(isRecord(value), `${path}: document must be an object`);
	assert(
		REQUIRED_MODEL_KEYS.every((key) => key in value),
		`${path}: missing required top-level field`
	);
	assert(
		Object.keys(value).every((key) => ALLOWED_MODEL_KEYS.includes(key)),
		`${path}: unknown top-level field`
	);
	assert(value.schemaVersion === 1, `${path}.schemaVersion: expected 1`);
	assert(
		typeof value.id === 'string' && /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(value.id),
		`${path}.id: invalid model ID`
	);
	assert(
		typeof value.name === 'string' && value.name.length > 0,
		`${path}.name: expected a non-empty string`
	);
	assert(isIsoDate(value.lastUpdated), `${path}.lastUpdated: expected YYYY-MM-DD`);
	if ('inputScaleSensitivity' in value) {
		const sensitivity = value.inputScaleSensitivity;
		const where = `${path}.inputScaleSensitivity`;
		assert(isRecord(sensitivity), `${where}: expected object`);
		assert(
			Object.keys(sensitivity).every((key) => ['default', 'when'].includes(key)),
			`${where}: unknown field`
		);
		assert(
			typeof sensitivity.default === 'string' && scaleSensitivities.has(sensitivity.default),
			`${where}.default: invalid enum value`
		);
		if ('when' in sensitivity) {
			assert(
				Array.isArray(sensitivity.when) && sensitivity.when.length > 0,
				`${where}.when: expected non-empty array`
			);
			for (const [index, rule] of sensitivity.when.entries()) {
				const loc = `${where}.when[${index}]`;
				assert(
					isRecord(rule) && Object.keys(rule).sort().join(',') === 'value,when',
					`${loc}: expected when and value`
				);
				assert(
					isRecord(rule.when) &&
						Object.keys(rule.when).length > 0 &&
						Object.values(rule.when).every(
							(v) => typeof v === 'string' || typeof v === 'boolean'
						),
					`${loc}.when: expected non-empty string or boolean values`
				);
				assert(
					typeof rule.value === 'string' && scaleSensitivities.has(rule.value),
					`${loc}.value: invalid enum value`
				);
			}
		}
	}
	assert(tasks.has(String(value.taskType)), `${path}.taskType: invalid enum value`);
	assert(families.has(String(value.familyId)), `${path}.familyId: invalid enum value`);
	assert(
		value.acronym === null || typeof value.acronym === 'string',
		`${path}.acronym: expected string or null`
	);
	assert(
		typeof value.description === 'string' && value.description.length > 0,
		`${path}.description: expected non-empty string`
	);
	assert(isRecord(value.documentation), `${path}.documentation: expected object`);
	const docs = value.documentation;
	assert(
		Object.keys(docs).sort().join(',') === 'hyperparameters,inventory,metrics,modelGuide',
		`${path}.documentation: invalid keys`
	);
	for (const [key, docPath] of Object.entries(docs)) {
		assert(
			typeof docPath === 'string' &&
				!docPath.includes('\\') &&
				!docPath.startsWith('/') &&
				!docPath.split('/').includes('..'),
			`${path}.documentation.${key}: expected package-relative POSIX path`
		);
	}
	assert(Array.isArray(value.hyperparameters), `${path}.hyperparameters: expected array`);
	const optionNames = new Set<string>();
	for (const [index, item] of value.hyperparameters.entries()) {
		const where = `${path}.hyperparameters[${index}]`;
		assert(isRecord(item), `${where}: expected object`);
		const allowed = [
			'name',
			'valueSchema',
			'required',
			'defaultKind',
			'default',
			'defaultNote',
			'defaultBy',
			'description',
			'enumDescriptions',
			'appliesWhen',
			'aliasOf',
			'aliasPrecedence',
			'scale',
			'example'
		];
		assert(
			Object.keys(item).every((key) => allowed.includes(key)),
			`${where}: unknown field`
		);
		assert(
			!('scale' in item) || item.scale === 'linear' || item.scale === 'log',
			`${where}.scale: invalid enum value`
		);
		assert(
			typeof item.name === 'string' && /^[A-Za-z][A-Za-z0-9]*$/.test(item.name),
			`${where}.name: invalid option name`
		);
		assert(!optionNames.has(item.name), `${where}.name: duplicate option ${item.name}`);
		optionNames.add(item.name);
		assert(isRecord(item.valueSchema), `${where}.valueSchema: expected JSON Schema object`);
		assert(typeof item.required === 'boolean', `${where}.required: expected boolean`);
		assert(
			defaultKinds.has(String(item.defaultKind)),
			`${where}.defaultKind: invalid enum value`
		);
		assert(
			typeof item.description === 'string' && item.description.length > 0,
			`${where}.description: expected non-empty string`
		);
		if (item.defaultKind === 'fixed') {
			assert(
				'default' in item && !('defaultNote' in item) && !('defaultBy' in item),
				`${where}: fixed default requires default and forbids defaultNote/defaultBy`
			);
		} else if (item.defaultKind === 'conditional') {
			assert(
				!('default' in item) &&
					!('defaultNote' in item) &&
					Array.isArray(item.defaultBy) &&
					item.defaultBy.length > 0,
				`${where}: conditional default requires defaultBy and forbids default/defaultNote`
			);
			for (const [ruleIndex, rule] of item.defaultBy.entries()) {
				assert(
					isRecord(rule) &&
						isRecord(rule.when) &&
						Object.keys(rule.when).length > 0 &&
						'value' in rule,
					`${where}.defaultBy[${ruleIndex}]: expected non-empty when and value`
				);
				assert(
					Object.keys(rule).every((key) => ['when', 'value'].includes(key)),
					`${where}.defaultBy[${ruleIndex}]: unknown field`
				);
			}
		} else {
			assert(
				!('default' in item) &&
					!('defaultBy' in item) &&
					typeof item.defaultNote === 'string' &&
					item.defaultNote.length > 0,
				`${where}: non-fixed default requires defaultNote and forbids default/defaultBy`
			);
		}
		const values = enumValues(item.valueSchema);
		if (values.length > 0) {
			assert(
				isRecord(item.enumDescriptions),
				`${where}.enumDescriptions: required for enum values`
			);
			const enumKeys = Object.keys(item.enumDescriptions);
			assert(
				values.length === enumKeys.length &&
					values.every(
						(value) =>
							typeof item.enumDescriptions?.[value] === 'string' &&
							(item.enumDescriptions[value] as string).length > 0
					),
				`${where}.enumDescriptions: keys must exactly match enum values`
			);
		} else
			assert(
				!('enumDescriptions' in item),
				`${where}.enumDescriptions: only valid when valueSchema has enum values`
			);
		assert(
			'aliasOf' in item === 'aliasPrecedence' in item,
			`${where}: aliasOf and aliasPrecedence must appear together`
		);
		if ('aliasOf' in item)
			assert(
				typeof item.aliasOf === 'string' &&
					['primary-wins', 'alias-wins'].includes(String(item.aliasPrecedence)),
				`${where}: invalid alias metadata`
			);
	}
	assert(Array.isArray(value.metrics), `${path}.metrics: expected array`);
	const metricIds = new Set<string>();
	for (const [index, item] of value.metrics.entries()) {
		const where = `${path}.metrics[${index}]`;
		assert(isRecord(item), `${where}: expected object`);
		const allowed = [
			'id',
			'name',
			'kind',
			'surface',
			'accessor',
			'valueType',
			'description',
			'direction',
			'unit',
			'availability'
		];
		assert(
			Object.keys(item).every((key) => allowed.includes(key)),
			`${where}: unknown field`
		);
		for (const key of ['id', 'name', 'kind', 'surface', 'accessor', 'valueType', 'description'])
			assert(key in item, `${where}: missing ${key}`);
		assert(
			typeof item.id === 'string' &&
				/^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$/.test(item.id) &&
				!metricIds.has(item.id),
			`${where}.id: invalid or duplicate metric ID`
		);
		metricIds.add(item.id);
		assert(
			typeof item.name === 'string' &&
				item.name.length > 0 &&
				typeof item.accessor === 'string' &&
				item.accessor.length > 0 &&
				typeof item.description === 'string' &&
				item.description.length > 0,
			`${where}: name, accessor, and description must be non-empty strings`
		);
		assert(
			['training-diagnostic', 'fit-statistic'].includes(String(item.kind)),
			`${where}.kind: invalid enum value`
		);
		assert(
			['fitted-model-property', 'fitted-model-method', 'progress-event'].includes(
				String(item.surface)
			),
			`${where}.surface: invalid enum value`
		);
		assert(
			[
				'number',
				'number-array',
				'numeric-tensor',
				'training-history',
				'numeric-record',
				'string'
			].includes(String(item.valueType)),
			`${where}.valueType: invalid enum value`
		);
		if ('direction' in item)
			assert(
				['lower-is-better', 'higher-is-better', 'informational'].includes(
					String(item.direction)
				),
				`${where}.direction: invalid enum value`
			);
		if ('unit' in item) assert(typeof item.unit === 'string', `${where}.unit: expected string`);
		if ('availability' in item)
			assert(
				Array.isArray(item.availability) &&
					item.availability.every((entry) => typeof entry === 'string'),
				`${where}.availability: expected string array`
			);
	}
}

export async function validateModelSpecifications(catalogueRoot: string): Promise<void> {
	const specRoot = join(catalogueRoot, 'specification/public-api');
	const modelRoot = join(specRoot, 'model-specifications');
	const modelDir = join(modelRoot, 'models');
	const inventory = await readFile(join(specRoot, 'models.md'), 'utf8');
	const hyperparameters = await readFile(join(specRoot, 'hyperparameters.md'), 'utf8');
	const index = await readJson(join(modelRoot, 'index.json'));
	assert(
		isRecord(index) &&
			Object.keys(index).sort().join(',') === 'models,schemaVersion' &&
			index.schemaVersion === 1 &&
			Array.isArray(index.models),
		'index.json: expected closed schemaVersion 1 object and models array'
	);
	const expected = new Map<string, { name: string; familyId: string; taskType: string }>();
	const documentIds = new Set<string>();
	const table = inventory
		.split('## Implemented models')[1]
		?.split('## Future model proposals')[0];
	assert(table, 'specification/public-api/models.md: implemented model table headings not found');
	for (const line of table.split('\n')) {
		const cells = splitTableCells(line);
		if (cells.length !== 7 || cells[2] === 'Model ID' || !/^`[a-z0-9-]+`$/.test(cells[2]))
			continue;
		const [, rawFamilyId, rawId, name, acronym, task] = cells;
		const familyId = rawFamilyId.slice(1, -1);
		const id = rawId.slice(1, -1);
		const taskType = (
			{
				Classification: 'classification',
				Regression: 'regression',
				'Unsupervised learning': 'clustering',
				'Dimensionality reduction': 'dimensionality-reduction'
			} as Record<string, string>
		)[task];
		assert(taskType, `specification/public-api/models.md: unsupported task ${task}`);
		assert(!expected.has(id), `specification/public-api/models.md: duplicate model ID ${id}`);
		expected.set(id, { name, familyId, taskType });
		const docPath = join(modelDir, `${id}.json`);
		const model = await readJson(docPath);
		validateModel(model, `models/${id}.json`);
		assert(
			!documentIds.has(String(model.id)),
			`models/${id}.json.id: duplicate model document ID ${String(model.id)}`
		);
		documentIds.add(String(model.id));
		assert(model.id === id, `models/${id}.json.id: does not match filename`);
		assert(model.name === name, `models/${id}.json.name: does not match inventory`);
		assert(model.familyId === familyId, `models/${id}.json.familyId: does not match inventory`);
		assert(model.taskType === taskType, `models/${id}.json.taskType: does not match inventory`);
		assert(
			model.acronym === (acronym === '—' ? null : acronym),
			`models/${id}.json.acronym: does not match inventory`
		);
		const block = hyperparameters.split(`**Algorithm:** \`${id}\``)[1]?.split('\n## ')[0];
		assert(block, `specification/public-api/hyperparameters.md: no option table for ${id}`);
		const optionRows = block
			.split('\n')
			.map(splitTableCells)
			.filter((cells) => cells.length >= 5 && /^`[A-Za-z][A-Za-z0-9]*`$/.test(cells[0]));
		const markdownOptions = new Set(optionRows.map((cells) => cells[0].slice(1, -1)));
		const jsonOptions = new Set(
			(model.hyperparameters as JsonRecord[]).map((item) => String(item.name))
		);
		assert(
			markdownOptions.size === jsonOptions.size &&
				[...markdownOptions].every((name) => jsonOptions.has(name)),
			`models/${id}.json.hyperparameters: names do not exactly match hyperparameters.md`
		);
		for (const docPath of Object.values(model.documentation as JsonRecord)) {
			assert(typeof docPath === 'string', `models/${id}.json.documentation: invalid path`);
			assert(
				await Bun.file(join(catalogueRoot, docPath)).exists(),
				`models/${id}.json.documentation: missing ${docPath}`
			);
		}
	}
	assert(
		expected.size === 16,
		`specification/public-api/models.md: expected 16 implemented models, found ${expected.size}`
	);
	const fileNames = (await readdir(modelDir)).filter((file) => file.endsWith('.json')).sort();
	const expectedFiles = [...expected.keys()].map((id) => `${id}.json`).sort();
	assert(
		fileNames.join(',') === expectedFiles.join(','),
		'models/: files do not exactly match implemented inventory'
	);
	const seen = new Set<string>();
	assert(
		index.models.length === expected.size,
		'index.json.models: entry count does not match inventory'
	);
	for (const [i, item] of index.models.entries()) {
		assert(isRecord(item), `index.json.models[${i}]: expected object`);
		assert(
			Object.keys(item).sort().join(',') === 'file,id,name,taskType',
			`index.json.models[${i}]: invalid keys`
		);
		assert(
			typeof item.id === 'string' && !seen.has(item.id),
			`index.json.models[${i}].id: duplicate or invalid ID`
		);
		seen.add(item.id);
		const source = expected.get(item.id);
		assert(source, `index.json.models[${i}].id: unknown model ${item.id}`);
		assert(item.file === `models/${item.id}.json`, `index.json.models[${i}].file: stale path`);
		assert(
			item.name === source.name && item.taskType === source.taskType,
			`index.json.models[${i}]: stale name or taskType`
		);
	}
}

if (import.meta.main) {
	await validateModelSpecifications(root);
	console.info(
		'Validated 16 model documents, index, documentation paths, and exact option-table coverage. TypeScript IDs, option semantics, and metric accessors still require the manual source audit described in specification/public-api/model-specifications/README.md.'
	);
}
