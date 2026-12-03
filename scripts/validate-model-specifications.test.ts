import { afterEach, expect, test } from 'bun:test';
import { cp, mkdtemp, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { LinearRegression } from '../src/models/linear/linear-regression';
import { validateModelSpecifications } from './validate-model-specifications';

type JsonRecord = Record<string, unknown>;

const temporaryRoots: string[] = [];

async function fixture(): Promise<string> {
	const root = await mkdtemp(join(tmpdir(), 'web-ml-model-spec-'));
	temporaryRoots.push(root);
	await mkdir(join(root, 'specification/public-api'), { recursive: true });
	await cp(
		'specification/public-api/model-specifications',
		join(root, 'specification/public-api/model-specifications'),
		{ recursive: true }
	);
	for (const file of ['models.md', 'hyperparameters.md', 'metrics.md'])
		await cp(
			join('specification/public-api', file),
			join(root, 'specification/public-api', file)
		);
	await cp('user-guide/models', join(root, 'user-guide/models'), { recursive: true });
	return root;
}

async function editJson(
	root: string,
	relativePath: string,
	edit: (value: JsonRecord) => void
): Promise<void> {
	const path = join(root, 'specification/public-api/model-specifications', relativePath);
	const value = JSON.parse(await readFile(path, 'utf8'));
	edit(value);
	await writeFile(path, `${JSON.stringify(value, null, 2)}\n`);
}

afterEach(async () => {
	await Promise.all(
		temporaryRoots.splice(0).map((root) => rm(root, { recursive: true, force: true }))
	);
});

test('accepts the complete catalogue fixture', async () => {
	await expect(validateModelSpecifications(await fixture())).resolves.toBeUndefined();
});

test('regression catalogue learning rates match the SGD and Adam defaults', async () => {
	const [linearRate, polynomialRate] = await Promise.all(
		['linear-regression', 'polynomial-regression'].map(async (id) => {
			const path = join('specification/public-api/model-specifications/models', `${id}.json`);
			const model = JSON.parse(await readFile(path, 'utf8')) as {
				hyperparameters: JsonRecord[];
			};
			return model.hyperparameters.find((option) => option.name === 'learningRate');
		})
	);
	expect(linearRate).toEqual(polynomialRate);
	expect(linearRate).toMatchObject({
		defaultKind: 'conditional',
		defaultBy: [
			{ when: { solver: 'sgd' }, value: 0.01 },
			{ when: { solver: 'adam' }, value: 0.001 }
		],
		appliesWhen: ["solver is 'sgd'"]
	});
	expect(new LinearRegression({ solver: 'sgd' }).learningRate).toBe(0.01);
	expect(new LinearRegression({ solver: 'adam' }).learningRate).toBe(0.001);
});

test('scale sensitivity is optional and accepts conditional rules', async () => {
	const root = await fixture();
	await editJson(root, 'models/pca.json', (model) => {
		delete model.inputScaleSensitivity;
	});
	await expect(validateModelSpecifications(root)).resolves.toBeUndefined();
	await editJson(root, 'models/pca.json', (model) => {
		model.inputScaleSensitivity = {
			default: 'sensitive',
			when: [
				{ when: { scale: true }, value: 'invariant' },
				{ when: { scale: true, solver: 'ols' }, value: 'sensitive' }
			]
		};
	});
	await expect(validateModelSpecifications(root)).resolves.toBeUndefined();
});

test('rejects malformed scale sensitivity and missing required model fields', async () => {
	for (const field of [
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
	]) {
		const root = await fixture();
		await editJson(root, 'models/pca.json', (model) => {
			delete model[field];
		});
		await expect(validateModelSpecifications(root)).rejects.toThrow(
			'missing required top-level field'
		);
	}
	for (const value of [
		{ default: 'unknown' },
		{ default: 'sensitive', extra: true },
		{ default: 'sensitive', when: [] },
		{ default: 'sensitive', when: [{}] },
		{ default: 'sensitive', when: [{ when: {}, value: 'invariant' }] },
		{ default: 'sensitive', when: [{ when: { scale: 1 }, value: 'invariant' }] },
		{ default: 'sensitive', when: [{ when: { scale: true }, value: 'unknown' }] },
		{ default: 'sensitive', when: [{ when: { scale: true }, value: 'invariant', extra: true }] }
	]) {
		const root = await fixture();
		await editJson(root, 'models/pca.json', (model) => {
			model.inputScaleSensitivity = value;
		});
		await expect(validateModelSpecifications(root)).rejects.toThrow('inputScaleSensitivity');
	}
});

test('hyperparameter scale hints and string metric value types are validated', async () => {
	let root = await fixture();
	await editJson(root, 'models/mlp-regressor.json', (model) => {
		const options = model.hyperparameters as JsonRecord[];
		expect(options.find((option) => option.name === 'alpha')?.scale).toBe('log');
		options.find((option) => option.name === 'tol')!.scale = 'linear';
		const metrics = model.metrics as JsonRecord[];
		expect(metrics.find((metric) => metric.id === 'stop-reason')?.valueType).toBe('string');
	});
	await expect(validateModelSpecifications(root)).resolves.toBeUndefined();
	root = await fixture();
	await editJson(root, 'models/mlp-regressor.json', (model) => {
		(model.hyperparameters as JsonRecord[]).find((option) => option.name === 'alpha')!.scale =
			'cubic';
	});
	await expect(validateModelSpecifications(root)).rejects.toThrow('scale: invalid enum value');
});

test('MLP catalogue defaults equal the constructor defaults', async () => {
	const { MLPClassifier } = await import('../src/models/neural-networks/mlp-classifier');
	const { MLPRegressor } = await import('../src/models/neural-networks/mlp-regressor');
	for (const [id, Model] of [
		['mlp-classifier', MLPClassifier],
		['mlp-regressor', MLPRegressor]
	] as const) {
		const document = JSON.parse(
			await readFile(
				`specification/public-api/model-specifications/models/${id}.json`,
				'utf8'
			)
		) as { hyperparameters: JsonRecord[] };
		const option = (name: string) =>
			document.hyperparameters.find((item) => item.name === name)!;
		const model = new Model() as unknown as Record<string, unknown>;
		expect(option('alpha').default).toBe(model.alpha);
		expect(option('earlyStopping').default).toBe(model.earlyStopping);
		expect(option('nIterNoChange').default).toBe(model.nIterNoChange);
		expect(option('restoreBestWeights').defaultBy).toEqual([
			{ when: { earlyStopping: true }, value: true },
			{ when: { earlyStopping: false }, value: false }
		]);
		expect(new Model({ validationFraction: 0.2, earlyStopping: true })).toHaveProperty(
			'restoreBestWeights',
			true
		);
	}
});

test('rejects malformed JSON with the file name', async () => {
	const root = await fixture();
	await writeFile(
		join(root, 'specification/public-api/model-specifications/models/pca.json'),
		'{'
	);
	await expect(validateModelSpecifications(root)).rejects.toThrow(
		'models/pca.json: malformed JSON'
	);
});

test('rejects the removed model status field', async () => {
	const root = await fixture();
	await editJson(root, 'models/pca.json', (model) => {
		model.status = 'implemented';
	});
	await expect(validateModelSpecifications(root)).rejects.toThrow('unknown top-level field');
});

test('rejects invalid enum, date, and default condition values', async () => {
	for (const [field, value, expected] of [
		['taskType', 'unsupervised', 'taskType: invalid enum'],
		['lastUpdated', '2026-02-31', 'lastUpdated: expected YYYY-MM-DD'],
		['schemaVersion', 2, 'schemaVersion: expected 1']
	] as const) {
		const root = await fixture();
		await editJson(root, 'models/pca.json', (model) => {
			model[field] = value;
		});
		await expect(validateModelSpecifications(root)).rejects.toThrow(expected);
	}
	const root = await fixture();
	await editJson(root, 'models/pca.json', (model) => {
		(model.hyperparameters as JsonRecord[])[0]!.defaultKind = 'conditional';
	});
	await expect(validateModelSpecifications(root)).rejects.toThrow(
		'conditional default requires defaultBy'
	);
});

test('rejects missing or mismatched enum descriptions', async () => {
	let root = await fixture();
	await editJson(root, 'models/logistic-regression.json', (model) => {
		const solver = (model.hyperparameters as JsonRecord[]).find(
			(option) => option.name === 'solver'
		)!;
		delete solver.enumDescriptions;
	});
	await expect(validateModelSpecifications(root)).rejects.toThrow(
		'enumDescriptions: required for enum values'
	);

	root = await fixture();
	await editJson(root, 'models/logistic-regression.json', (model) => {
		const solver = (model.hyperparameters as JsonRecord[]).find(
			(option) => option.name === 'solver'
		)!;
		(solver.enumDescriptions as JsonRecord).adam = '';
	});
	await expect(validateModelSpecifications(root)).rejects.toThrow(
		'enumDescriptions: keys must exactly match enum values'
	);
});

test('rejects duplicate IDs, missing and extra files, and stale index paths', async () => {
	let root = await fixture();
	await editJson(root, 'models/pca.json', (model) => {
		model.id = 'k-means';
	});
	await expect(validateModelSpecifications(root)).rejects.toThrow('duplicate model document ID');

	root = await fixture();
	await rm(join(root, 'specification/public-api/model-specifications/models/pca.json'));
	await expect(validateModelSpecifications(root)).rejects.toThrow(
		'models/pca.json: could not read JSON file'
	);

	root = await fixture();
	await writeFile(
		join(root, 'specification/public-api/model-specifications/models/extra.json'),
		'{}'
	);
	await expect(validateModelSpecifications(root)).rejects.toThrow(
		'files do not exactly match implemented inventory'
	);

	root = await fixture();
	await editJson(root, 'index.json', (index) => {
		index.models[0].file = 'models/stale.json';
	});
	await expect(validateModelSpecifications(root)).rejects.toThrow('stale path');
});

test('rejects missing documentation targets and option-table mismatches', async () => {
	let root = await fixture();
	await editJson(root, 'models/pca.json', (model) => {
		model.documentation.modelGuide = 'user-guide/models/missing.md';
	});
	await expect(validateModelSpecifications(root)).rejects.toThrow(
		'missing user-guide/models/missing.md'
	);

	root = await fixture();
	await editJson(root, 'models/pca.json', (model) => {
		(model.hyperparameters as JsonRecord[]).pop();
	});
	await expect(validateModelSpecifications(root)).rejects.toThrow(
		'names do not exactly match hyperparameters.md'
	);
});
