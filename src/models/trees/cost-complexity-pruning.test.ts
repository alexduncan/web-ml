import { expect, test } from 'bun:test';
import {
	pruneToAlpha,
	pruningPath,
	recordPruningAlpha,
	renumberPreOrder,
	weakestLinkIndex,
	type PruningNode
} from './cost-complexity-pruning';

const fixture = (): PruningNode[] => [
	{ left: 1, right: 4, weight: 8, impurity: 0.9, payload: 0 },
	{ left: 2, right: 3, weight: 4, impurity: 0.5, payload: 1 },
	{ left: -1, right: -1, weight: 2, impurity: 0, payload: 2 },
	{ left: -1, right: -1, weight: 2, impurity: 0, payload: 3 },
	{ left: 5, right: 6, weight: 4, impurity: 0.5, payload: 4 },
	{ left: -1, right: -1, weight: 2, impurity: 0, payload: 5 },
	{ left: -1, right: -1, weight: 2, impurity: 0, payload: 6 }
];

test('prunes weakest links with stable preorder ties and renumbers survivors', () => {
	const tree = fixture();
	const path = pruningPath(tree);
	expect(weakestLinkIndex(tree)).toBe(1);
	expect(Array.from(path.ccpAlphas)).toEqual([0, 0.25, 0.25, 0.4]);
	expect(Array.from(path.impurities)).toEqual([0, 0.25, 0.5, 0.9]);
	expect(Array.from(path.nLeaves)).toEqual([4, 3, 2, 1]);
	const firstOnly = pruneToAlpha(tree, 0.24999999999999997);
	expect(renumberPreOrder(firstOnly)).toEqual(new Int32Array([0, 1, 2, 3, 4, 5, 6]));
	const both = pruneToAlpha(tree, 0.25);
	expect(renumberPreOrder(both)).toEqual(new Int32Array([0, 1, -1, -1, 2, -1, -1]));
	expect(both[1]!.removed).toBeUndefined();
	expect(both[2]!.removed).toBe(true);
	for (const alpha of path.ccpAlphas) {
		if (alpha <= 0) continue;
		const last = Array.from(path.ccpAlphas).findLastIndex((value) => value <= alpha);
		const pruned = pruneToAlpha(tree, alpha);
		const suffix = pruningPath(pruned);
		expect(suffix.nLeaves[0]).toBe(path.nLeaves[last]);
		expect(suffix.impurities[0]).toBe(path.impurities[last]);
		expect(Array.from(suffix.nLeaves)).toEqual(Array.from(path.nLeaves.slice(last)));
		expect(Array.from(suffix.impurities)).toEqual(Array.from(path.impurities.slice(last)));
	}
	expect(pruneToAlpha(tree, 1)[0]!.left).toBe(-1);
	expect(tree[0]!.left).toBe(1);
	expect(() => pruneToAlpha(tree, 0)).toThrow();
});

test('recomputes only the collapsed node and its ancestors', () => {
	const visited: number[] = [];
	const path = pruningPath(fixture(), (index) => visited.push(index));
	expect(visited).toEqual([2, 3, 1, 5, 6, 4, 0, 1, 0, 4, 0, 0]);
	expect(Array.from(path.ccpAlphas)).toEqual([0, 0.25, 0.25, 0.4]);
	expect(Array.from(path.impurities)).toEqual([0, 0.25, 0.5, 0.9]);
});

test('clamps a negative gain to zero and retains repeated zero alphas', () => {
	const tree = fixture();
	tree[1]!.impurity = 0;
	tree[2]!.impurity = 0.1;
	tree[3]!.impurity = 0.1;
	const path = pruningPath(tree);
	expect(Array.from(path.ccpAlphas).slice(0, 2)).toEqual([0, 0]);
	expect(path.nLeaves[1]).toBe(3);
});

test('running maximum absorbs a downward rounded gain', () => {
	expect(recordPruningAlpha(0.5, 0.49999999999999994)).toBe(0.5);
	const nodes: PruningNode[] = [
		{ left: 1, right: 2, weight: 2, impurity: 0.49999999999999994, payload: 0 },
		{ left: -1, right: -1, weight: 1, impurity: 0, payload: 1 },
		{ left: -1, right: -1, weight: 1, impurity: 0, payload: 2 }
	];
	expect(pruneToAlpha(nodes, 0.5)[0]!.left).toBe(-1);
});

test('near-maximum finite weights do not overflow pruning arithmetic', () => {
	const tree = fixture();
	for (const node of tree) node.weight *= 2e307;
	expect(Array.from(pruningPath(tree).impurities).every(Number.isFinite)).toBe(true);
});
