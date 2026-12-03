import { loadDiabetes, loadIris } from '../../test/datasets';
import {
	datasetHash,
	validateDataset,
	type Label,
	type MaterialisedDataset,
	type TaskType
} from './manifest';

export const syntheticIds = [
	'synthetic-binary-separable-v1',
	'synthetic-binary-overlap-v1',
	'synthetic-multiclass-3-v1',
	'synthetic-counts-v1',
	'synthetic-linear-v1',
	'synthetic-nonlinear-v1',
	'synthetic-clusters-3-v1',
	'synthetic-imbalanced-v1',
	'synthetic-collinear-scaled-v1',
	'synthetic-subgroup-v1'
] as const;
export const datasetIds: readonly string[] = [
	...syntheticIds,
	'iris',
	'diabetes',
	'wine',
	'breast-cancer'
];
function rng(seed: number): () => number {
	let x = seed >>> 0;
	return () => {
		x = (x + 0x6d2b79f5) >>> 0;
		let t = x;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}
function seal(body: Omit<MaterialisedDataset, 'sha256'>): MaterialisedDataset {
	const d: MaterialisedDataset = { ...body, sha256: '' };
	return { ...d, sha256: datasetHash(d) };
}
export function buildSynthetic(
	id: (typeof syntheticIds)[number],
	seed: number,
	profile: 'fast' | 'dissertation' = 'fast'
): MaterialisedDataset {
	if (!syntheticIds.includes(id)) throw new Error(`Unknown synthetic dataset ${id}`);
	const large = profile === 'dissertation';
	const n = large
		? 1000
		: id.includes('collinear') || id.includes('subgroup')
			? 300
			: id.includes('counts') || id.includes('imbalanced') || id.includes('linear')
				? 200
				: 150;
	const p = large
		? 10
		: id.includes('collinear') ||
			  id.includes('subgroup') ||
			  id.includes('counts') ||
			  id.includes('imbalanced')
			? 6
			: id.includes('linear')
				? 3
				: 4;
	const classification = /binary|multiclass|counts|imbalanced|subgroup/.test(id),
		clustering = id.includes('clusters');
	const random = rng(seed),
		x = new Float64Array(n * p),
		y: Label[] = [],
		groups: string[] = [];
	for (let i = 0; i < n; i++) {
		const group = i % 2 ? 'group_b' : 'group_a';
		groups.push(group);
		const label =
			id.includes('multiclass') || clustering
				? i % 3
				: id.includes('imbalanced')
					? Number(i % 5 === 0)
					: i % 2;
		for (let j = 0; j < p; j++) {
			const noise = (random() + random() + random() - 1.5) * 2;
			let value =
				noise +
				(classification || clustering
					? label * (id.includes('separable') || clustering ? 4 : 0.7)
					: 0);
			if (id.includes('counts')) value = Math.max(0, Math.floor(random() * 4 + label * 2));
			if (id.includes('collinear') && j > 0) value = x[i * p]! * (j + 1) + noise * 0.01;
			x[i * p + j] = value;
		}
		if (classification) y.push(label);
		else if (!clustering)
			y.push(
				2 * x[i * p]! -
					0.5 * x[i * p + 1]! +
					(id.includes('nonlinear') ? x[i * p]! ** 2 : 0) +
					(random() - 0.5) * 0.1
			);
	}
	const task_type: TaskType = classification
		? 'classification'
		: clustering
			? 'clustering'
			: 'regression';
	return seal({
		schema_version: 1,
		dataset_id: id,
		task_type,
		n_samples: n,
		n_features: p,
		target_count: clustering ? 0 : 1,
		feature_names: Array.from({ length: p }, (_, j) => `x${j}`),
		target_name: 'target',
		class_labels: classification ? (id.includes('multiclass') ? [0, 1, 2] : [0, 1]) : null,
		x: Array.from(x),
		y: clustering ? null : y,
		subgroup_attribute: id.includes('subgroup')
			? { name: 'synthetic_group', values: groups }
			: null,
		provenance: {
			source: 'seeded synthetic generator',
			license: 'CC0-1.0',
			generator_seed: seed,
			notes: 'Uniform noise is the sum of three independent uniforms minus 1.5, multiplied by two; label cycles by row, imbalance uses every fifth row. Features shift by label (4 for separable/clusters, 0.7 otherwise); regression is 2*x0 - 0.5*x1 plus optional x0 squared and uniform noise.',
			limitations: 'Synthetic data are not representative of a population.'
		}
	});
}
export function buildScalingDataset(
	n: number,
	p: number,
	task: 'classification' | 'regression' | 'clustering',
	seed: number
): MaterialisedDataset {
	if (!Number.isSafeInteger(n) || n < 2 || !Number.isSafeInteger(p) || p < 1)
		throw new Error('Invalid scaling dimensions');
	const random = rng(seed),
		x = new Float64Array(n * p),
		y: Label[] = [];
	for (let i = 0; i < n; i++) {
		for (let j = 0; j < p; j++)
			x[i * p + j] = random() * 2 - 1 + (task === 'clustering' ? (i % 3) * 4 : 0);
		if (task !== 'clustering')
			y.push(task === 'classification' ? Number(x[i * p]! >= 0) : 2 * x[i * p]!);
	}
	return seal({
		schema_version: 1,
		dataset_id: `scaling-${task}-${n}-${p}`,
		task_type: task,
		n_samples: n,
		n_features: p,
		target_count: task === 'clustering' ? 0 : 1,
		feature_names: Array.from({ length: p }, (_, i) => `x${i}`),
		target_name: 'target',
		class_labels: task === 'classification' ? [0, 1] : null,
		x: Array.from(x),
		y: task === 'clustering' ? null : y,
		subgroup_attribute: null,
		provenance: {
			source: 'seeded synthetic scaling generator',
			license: 'CC0-1.0',
			generator_seed: seed,
			notes: 'Independent uniform [-1,1] features, cluster shift 4*(row mod 3), or target 2*x0 / sign(x0).',
			limitations: 'Synthetic benchmark, not population data.'
		}
	});
}
export function canonicalDataset(id: 'iris' | 'diabetes'): MaterialisedDataset {
	const d = id === 'iris' ? loadIris() : loadDiabetes();
	const n = d.data.shape[0]!,
		p = d.data.shape[1]!;
	const x = Array.from({ length: n * p }, (_, i) =>
		Number(d.data.get([Math.floor(i / p), i % p]))
	);
	const y = Array.from({ length: n }, (_, i) => Number(d.target.get([i])));
	return seal({
		schema_version: 1,
		dataset_id: id,
		task_type: id === 'iris' ? 'classification' : 'regression',
		n_samples: n,
		n_features: p,
		target_count: 1,
		feature_names: [...d.featureNames],
		target_name: 'target',
		class_labels: id === 'iris' ? [0, 1, 2] : null,
		x,
		y,
		subgroup_attribute: null,
		provenance: {
			source: `bundled ${id} fixture`,
			license: 'public-domain/CC0',
			generator_seed: null,
			notes: 'Original bundled observations.',
			limitations: 'Small historical benchmark.'
		}
	});
}
export async function loadDatasetManifest(path: string): Promise<MaterialisedDataset> {
	const d = (await Bun.file(path).json()) as MaterialisedDataset;
	validateDataset(d);
	return d;
}
export async function buildSklearnDataset(
	id: 'wine' | 'breast-cancer',
	python = process.env.WEB_ML_SKLEARN_PYTHON ?? 'python3',
	timeoutMs = 30000
): Promise<MaterialisedDataset> {
	const child = Bun.spawn([python, 'scripts/sklearn-reference/dataset_builder.py', id], {
		stdout: 'pipe',
		stderr: 'pipe'
	});
	const timer = setTimeout(() => child.kill(), timeoutMs);
	try {
		const [stdout, stderr, exit] = await Promise.all([
			new Response(child.stdout).text(),
			new Response(child.stderr).text(),
			child.exited
		]);
		if (exit !== 0) throw new Error(`Dataset builder failed (${exit}): ${stderr}`);
		const raw = JSON.parse(stdout) as Pick<
			MaterialisedDataset,
			| 'dataset_id'
			| 'n_samples'
			| 'n_features'
			| 'feature_names'
			| 'x'
			| 'y'
			| 'class_labels'
			| 'provenance'
		>;
		const dataset = seal({
			...raw,
			schema_version: 1,
			task_type: 'classification',
			target_count: 1,
			target_name: 'target',
			subgroup_attribute: null
		});
		validateDataset(dataset);
		return dataset;
	} finally {
		clearTimeout(timer);
		if (child.exitCode === null) {
			child.kill();
			await child.exited;
		}
	}
}
export interface Fold {
	train_indices: number[];
	test_indices: number[];
	split_seed: number;
	repeat_index: number;
	fold_index: number;
}
export function makeFolds(
	n: number,
	folds: number,
	seeds: readonly number[],
	labels?: readonly Label[]
): Fold[] {
	if (
		!Number.isSafeInteger(n) ||
		!Number.isSafeInteger(folds) ||
		folds < 2 ||
		n < folds ||
		(labels && labels.length !== n)
	)
		throw new Error('Invalid fold inputs');
	return seeds.flatMap((seed, repeat_index) => {
		const random = rng(seed),
			buckets = Array.from({ length: folds }, () => [] as number[]),
			groups = new Map<string, number[]>();
		for (let i = 0; i < n; i++) {
			const key = labels ? `${typeof labels[i]}:${String(labels[i])}` : 'all';
			const g = groups.get(key) ?? [];
			g.push(i);
			groups.set(key, g);
		}
		let cursor = 0;
		for (const group of groups.values()) {
			for (let i = group.length - 1; i > 0; i--) {
				const j = Math.floor(random() * (i + 1));
				[group[i], group[j]] = [group[j]!, group[i]!];
			}
			for (const i of group) buckets[cursor++ % folds]!.push(i);
		}
		return buckets.map((test, fold_index) => {
			const held = new Set(test);
			return {
				train_indices: Array.from({ length: n }, (_, i) => i).filter((i) => !held.has(i)),
				test_indices: test.sort((a, b) => a - b),
				split_seed: seed,
				repeat_index,
				fold_index
			};
		});
	});
}
export function fitStandardScaler(
	x: ArrayLike<number>,
	nFeatures: number,
	rows: readonly number[]
): { mean: Float64Array; scale: Float64Array } {
	if (
		!rows.length ||
		nFeatures < 1 ||
		x.length % nFeatures ||
		rows.some((i) => !Number.isSafeInteger(i) || i < 0 || i >= x.length / nFeatures)
	)
		throw new Error('Invalid scaler rows or dimensions');
	const mean = new Float64Array(nFeatures),
		scale = new Float64Array(nFeatures);
	for (const i of rows)
		for (let j = 0; j < nFeatures; j++) {
			const v = x[i * nFeatures + j]!;
			if (!Number.isFinite(v)) throw new Error('Non-finite scaler input');
			mean[j]! += v / rows.length;
		}
	for (const i of rows)
		for (let j = 0; j < nFeatures; j++)
			scale[j]! += (x[i * nFeatures + j]! - mean[j]!) ** 2 / rows.length;
	for (let j = 0; j < nFeatures; j++) scale[j] = Math.sqrt(scale[j]!) || 1;
	return { mean, scale };
}
export function applyStandardScaler(
	x: ArrayLike<number>,
	nFeatures: number,
	rows: readonly number[],
	scaler: { mean: ArrayLike<number>; scale: ArrayLike<number> }
): Float64Array {
	const out = new Float64Array(rows.length * nFeatures);
	for (let i = 0; i < rows.length; i++)
		for (let j = 0; j < nFeatures; j++)
			out[i * nFeatures + j] =
				(x[rows[i]! * nFeatures + j]! - scaler.mean[j]!) / scaler.scale[j]!;
	return out;
}
