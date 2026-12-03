import { TrainingError } from '../../training/errors';
import type { CostComplexityPruningPath } from './types';

/** @internal One pre-order node; payload identifies the corresponding caller-owned node. */
export interface PruningNode {
	left: number;
	right: number;
	weight: number;
	impurity: number;
	payload: number;
	removed?: boolean;
}

/** @internal Mutable pre-order node table rooted at index zero. */
export type PruningTable = PruningNode[];

/** @internal Running maximum shared by pruning and its tests. */
export function recordPruningAlpha(previous: number, raw: number): number {
	return Math.max(previous, raw);
}

interface Snapshot {
	impurities: number;
	leaves: number;
	candidate: number;
	alpha: number;
}

function snapshot(table: PruningTable): Snapshot {
	const rootWeight = table[0]!.weight;
	let candidate = -1;
	let bestAlpha = Infinity;
	const walk = (index: number): { impurity: number; leaves: number } => {
		const node = table[index]!;
		const own = (node.weight / rootWeight) * node.impurity;
		if (!Number.isFinite(own))
			throw new TrainingError('numerical-failure', 'Tree pruning impurity is non-finite.');
		if (node.left < 0) return { impurity: own, leaves: 1 };
		const left = walk(node.left);
		const right = walk(node.right);
		const impurity = left.impurity + right.impurity;
		const leaves = left.leaves + right.leaves;
		const alpha = Math.max(0, (own - impurity) / (leaves - 1));
		if (!Number.isFinite(impurity) || !Number.isFinite(alpha))
			throw new TrainingError('numerical-failure', 'Tree pruning result is non-finite.');
		if (alpha < bestAlpha || (alpha === bestAlpha && index < candidate)) {
			bestAlpha = alpha;
			candidate = index;
		}
		return { impurity, leaves };
	};
	const result = walk(0);
	return { impurities: result.impurity, leaves: result.leaves, candidate, alpha: bestAlpha };
}

/** @internal Index of the next weakest link, also exposed for deterministic tie tests. */
export function weakestLinkIndex(table: PruningTable): number {
	return snapshot(table).candidate;
}

function collapse(table: PruningTable, index: number): void {
	const markRemoved = (child: number): void => {
		const node = table[child]!;
		node.removed = true;
		if (node.left >= 0) {
			markRemoved(node.left);
			markRemoved(node.right);
		}
	};
	const node = table[index]!;
	markRemoved(node.left);
	markRemoved(node.right);
	node.left = -1;
	node.right = -1;
}

function runPruning(
	source: readonly PruningNode[],
	limit?: number,
	onRecompute?: (index: number) => void
): {
	table: PruningTable;
	path: CostComplexityPruningPath;
} {
	const table = source.map((node) => ({ ...node }));
	const rootWeight = table[0]!.weight;
	const parents = new Int32Array(table.length).fill(-1);
	const states: Snapshot[] = new Array(table.length);
	const update = (index: number): void => {
		onRecompute?.(index);
		const node = table[index]!;
		const own = (node.weight / rootWeight) * node.impurity;
		if (!Number.isFinite(own))
			throw new TrainingError('numerical-failure', 'Tree pruning impurity is non-finite.');
		if (node.left < 0) {
			states[index] = { impurities: own, leaves: 1, candidate: -1, alpha: Infinity };
			return;
		}
		const left = states[node.left]!;
		const right = states[node.right]!;
		const impurities = left.impurities + right.impurities;
		const leaves = left.leaves + right.leaves;
		const alpha = Math.max(0, (own - impurities) / (leaves - 1));
		if (!Number.isFinite(impurities) || !Number.isFinite(alpha))
			throw new TrainingError('numerical-failure', 'Tree pruning result is non-finite.');
		let best = { candidate: index, alpha };
		for (const child of [left, right]) {
			if (
				child.candidate >= 0 &&
				(child.alpha < best.alpha ||
					(child.alpha === best.alpha && child.candidate < best.candidate))
			)
				best = child;
		}
		states[index] = { impurities, leaves, candidate: best.candidate, alpha: best.alpha };
	};
	const initialise = (index: number): void => {
		const node = table[index]!;
		if (node.left >= 0) {
			parents[node.left] = index;
			parents[node.right] = index;
			initialise(node.left);
			initialise(node.right);
		}
		update(index);
	};
	initialise(0);
	const first = states[0]!;
	const alphas = [0];
	const impurities = [first.impurities];
	const leaves = [first.leaves];
	let state = first;
	while (state.candidate >= 0) {
		const nextAlpha = recordPruningAlpha(alphas[alphas.length - 1]!, state.alpha);
		if (limit !== undefined && nextAlpha > limit) break;
		collapse(table, state.candidate);
		let changed = state.candidate;
		while (changed >= 0) {
			update(changed);
			changed = parents[changed]!;
		}
		state = states[0]!;
		alphas.push(nextAlpha);
		impurities.push(state.impurities);
		leaves.push(state.leaves);
	}
	return {
		table,
		path: {
			ccpAlphas: Float64Array.from(alphas),
			impurities: Float64Array.from(impurities),
			nLeaves: Uint32Array.from(leaves)
		}
	};
}

/** @internal Full weakest-link sequence, leaving the input unchanged. */
export function pruningPath(
	table: readonly PruningNode[],
	onRecompute?: (index: number) => void
): CostComplexityPruningPath {
	return runPruning(table, undefined, onRecompute).path;
}

/** @internal Apply the prefix of weakest-link steps whose alphas do not exceed alpha. */
export function pruneToAlpha(table: readonly PruningNode[], alpha: number): PruningTable {
	if (!(alpha > 0)) throw new RangeError('Pruning alpha must be positive.');
	return runPruning(table, alpha).table;
}

/** @internal Map old indices to contiguous pre-order indices; removed indices map to -1. */
export function renumberPreOrder(table: readonly PruningNode[]): Int32Array {
	const map = new Int32Array(table.length).fill(-1);
	let next = 0;
	const visit = (index: number): void => {
		map[index] = next++;
		const node = table[index]!;
		if (node.left >= 0) {
			visit(node.left);
			visit(node.right);
		}
	};
	visit(0);
	return map;
}
