import * as np from 'numpy-ts/core';
import { type NDArrayCore } from 'numpy-ts/core';
import type {
	Classifier,
	ClassificationLabel,
	ClassWeight,
	FitOptions,
	MatrixLike,
	NumericTensor,
	VectorLike
} from '../../types';
import type {
	CostComplexityPruningPath,
	DecisionTreeClassifierOptions,
	TreeSplitCriterionClf
} from './types';
import { extractLabels, to2DArray } from '../../core/array-inputs';
import { nodeImpurity } from './node-impurity';
import { resolveTreeMinimums, validTreeMinimum } from './tree-minimums';
import { assertClassWeight } from '../../training/class-label-options';
import { TrainingError } from '../../training/errors';
import {
	classWeightedCounts,
	resolveTreeClassWeights,
	weightedClassifierGain,
	weightedCountTotal
} from './class-weighted-counts';
import { BestFirstFrontier } from './best-first-frontier';
import { pruneToAlpha, pruningPath, type PruningNode } from './cost-complexity-pruning';
import {
	buildClassifierLevelTable,
	classCountSums,
	enumerateCategoricalCandidates,
	leftChildClassCounts,
	leftCodeSet,
	routeCategorical,
	validateCategoricalCodes
} from './categorical-split';
import {
	decisionThresholdState,
	restoreDecisionThreshold,
	thresholdedPrediction
} from '../../core/classification-threshold';

interface TreeNode {
	isLeaf: boolean;
	/** Training rows reaching the node. Absent in states saved before node statistics. */
	samples?: number;
	/** Training rows per class on the sorted `classes_` axis. */
	classCounts?: number[];
	/** Criterion value of the node's training rows. */
	impurity?: number;
	prediction?: ClassificationLabel;
	probabilities?: number[];
	featureIndex?: number;
	threshold?: number;
	leftCategories?: number[];
	left?: TreeNode;
	right?: TreeNode;
}

interface ClassifierSplit {
	featureIndex: number;
	threshold: number;
	leftCategories?: number[];
	impurityDecrease: number;
	leftMask: NDArrayCore;
	rightMask: NDArrayCore;
}

interface PendingClassifierSplit {
	node: TreeNode;
	split: ClassifierSplit;
	depth: number;
}

/**
 * Structure of a fitted decision tree as parallel typed arrays, one entry per node in
 * pre-order (root 0, left child before right child).
 */
export interface DecisionTreeStructure {
	/** Number of nodes; equals `nodeCount_`. */
	readonly nodeCount: number;
	/** Copy of `classes_`, the class axis of `classCounts`. */
	readonly classes: readonly ClassificationLabel[];
	/** Index of each node's left child, `-1` for a leaf. */
	readonly childrenLeft: Int32Array;
	/** Index of each node's right child, `-1` for a leaf. */
	readonly childrenRight: Int32Array;
	/** Split feature of each node, `-1` for a leaf. */
	readonly feature: Int32Array;
	/** Split threshold of each node (`x <= threshold` goes left), `NaN` for a leaf. */
	readonly threshold: Float64Array;
	/** One for categorical internal nodes. */
	readonly categorical: Uint8Array;
	/** Offsets into the ascending per-node left category codes. */
	readonly leftCategoriesIndptr: Uint32Array;
	/** Concatenated categorical left code sets. */
	readonly leftCategories: Uint32Array;
	/** Criterion value of each node's training rows: Gini, or base-2 entropy. */
	readonly impurity: Float64Array;
	/** Training rows reaching each node. */
	readonly nodeSamples: Uint32Array;
	/** Depth of each node, root 0. */
	readonly depth: Uint32Array;
	/** `nodeCount x classes.length` training rows per class, row-major. */
	readonly classCounts: Uint32Array;
	/** Weighted samples per node. */
	readonly weightedNodeSamples: Float64Array;
	/** Weighted class counts in row-major order. */
	readonly weightedClassCounts: Float64Array;
}

/**
 * Root-to-leaf node indices for a batch of rows in compressed sparse row form.
 */
export interface DecisionTreePath {
	/** Length `rows + 1`, `indptr[0] = 0`; row `i` owns `indices[indptr[i]..indptr[i + 1])`. */
	readonly indptr: Uint32Array;
	/** Node indices from the root to the leaf, per row. */
	readonly indices: Uint32Array;
}

interface FlatTree {
	nodeCount: number;
	hasStatistics: boolean;
	childrenLeft: Int32Array;
	childrenRight: Int32Array;
	feature: Int32Array;
	threshold: Float64Array;
	categorical: Uint8Array;
	leftCategoriesIndptr: Uint32Array;
	leftCategories: Uint32Array;
	impurity: Float64Array;
	nodeSamples: Uint32Array;
	depth: Uint32Array;
	classCounts: Uint32Array;
}

/**
 * Decision Tree Classifier (DTC).
 *
 * Measures node split quality using Gini Impurity:
 * $$ I_G(p) = 1 - \sum_{i=1}^J p_i^2 $$
 *
 * or Information Gain / Shannon Entropy:
 * $$ H(T) = -\sum_{i=1}^J p_i \log_2(p_i) $$
 *
 * The best split maximizes the impurity reduction:
 * $$ \Delta I = I_{\text{parent}} - \frac{N_{\text{left}}}{N} I_{\text{left}} - \frac{N_{\text{right}}}{N} I_{\text{right}} $$
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 *
 * const X = [[0, 0], [1, 1], [1, 0], [0, 1]];
 * const y = ['A', 'A', 'B', 'B'];
 * const run = createTrainingClient().train({
 *   algorithm: 'decision-tree-classifier', options: { criterion: 'gini', maxDepth: 3 },
 *   classLabels: ['A', 'B'],
 *   data: { sampleCount: 4, featureCount: 2, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 4, features: new Float64Array([0, 0, 1, 1, 1, 0, 0, 1]), targets: new Float64Array([0, 0, 1, 1]) };
 *   })() }
 * });
 * const { model: clf } = await run.result;
 *
 * const predictions = clf.predict([[0.5, 0.5]]);
 * console.log('Predicted class:', predictions[0]);
 * console.log('Accuracy:', clf.score(X, y));
 * ```
 */
export class DecisionTreeClassifier implements Classifier<DecisionTreeClassifierOptions> {
	decisionThreshold?: number;
	decisionThresholdPositiveLabel?: ClassificationLabel;
	readonly criterion: TreeSplitCriterionClf;
	readonly maxDepth: number | null;
	readonly minSamplesSplit: number;
	readonly minSamplesLeaf: number;
	readonly minImpurityDecrease: number;
	readonly ccpAlpha: number;
	readonly maxLeafNodes: number | null;
	readonly classWeight: ClassWeight;
	readonly categoricalFeatures: readonly number[] | null;
	private resolvedCategoricalFeatures = new Uint32Array();
	private resolvedMinSplit = 2;
	private resolvedMinLeaf = 1;
	private classWeights: Float64Array = new Float64Array();

	private root: TreeNode | null = null;
	private classes: ClassificationLabel[] = [];
	private nFeatures = 0;
	private depth = 0;
	private nodes = 0;
	private flat: FlatTree | null = null;

	/**
	 * Construct a DecisionTreeClassifier.
	 *
	 * @param options - Tree structure and splitting hyperparameters.
	 * @throws {Error} If hyperparameters are invalid.
	 */
	constructor(options: DecisionTreeClassifierOptions = {}) {
		this.criterion = options.criterion ?? 'gini';
		this.maxDepth = options.maxDepth ?? null;
		this.minSamplesSplit = options.minSamplesSplit ?? 2;
		this.minSamplesLeaf = options.minSamplesLeaf ?? 1;
		this.minImpurityDecrease = options.minImpurityDecrease ?? 0.0;
		this.ccpAlpha = options.ccpAlpha ?? 0;
		this.maxLeafNodes = options.maxLeafNodes ?? null;
		this.classWeight = options.classWeight ?? null;
		if (options.categoricalFeatures != null && !Array.isArray(options.categoricalFeatures))
			throw new Error(
				'Source categoricalFeatures require a training request with preprocessing.'
			);
		this.categoricalFeatures =
			(options.categoricalFeatures as readonly number[] | null | undefined) ?? null;
		if (
			this.criterion !== 'gini' &&
			this.criterion !== 'entropy' &&
			this.criterion !== 'log_loss'
		)
			throw new Error(`Unsupported criterion: ${String(this.criterion)}.`);

		if (this.maxDepth !== null && (!Number.isInteger(this.maxDepth) || this.maxDepth < 1)) {
			throw new Error('maxDepth must be an integer >= 1 or null.');
		}
		if (!validTreeMinimum(this.minSamplesSplit, 2)) {
			throw new Error('minSamplesSplit must be an integer >= 2 or a number in (0, 1).');
		}
		if (!validTreeMinimum(this.minSamplesLeaf, 1)) {
			throw new Error('minSamplesLeaf must be an integer >= 1 or a number in (0, 1).');
		}
		if (
			options.ccpAlpha !== undefined &&
			(!Number.isFinite(options.ccpAlpha) || options.ccpAlpha < 0)
		)
			throw new Error('ccpAlpha must be a non-negative finite number.');
		if (
			options.maxLeafNodes != null &&
			(!Number.isInteger(options.maxLeafNodes) || options.maxLeafNodes < 2)
		)
			throw new Error('maxLeafNodes must be an integer >= 2 or null.');
		assertClassWeight(options.classWeight);
		if (this.minImpurityDecrease < 0) {
			throw new Error('minImpurityDecrease must be non-negative.');
		}
	}

	/**
	 * Sorted unique class labels discovered during training.
	 */
	get classes_(): readonly ClassificationLabel[] {
		return [...this.classes];
	}

	/** Resolved categorical input indices of the fitted model.
	 * @returns A fresh array of sorted input-column indices.
	 * @throws {Error} If access fails due to an invalid model state.
	 * @example
	 * ```ts
	 * const indices = tree.categoricalFeatures_;
	 * ```
	 */
	get categoricalFeatures_(): Uint32Array {
		return this.resolvedCategoricalFeatures.slice();
	}

	/**
	 * The maximum depth achieved by the tree: the realised depth with the root at depth 0,
	 * not the configured `maxDepth` limit.
	 */
	get maxDepth_(): number {
		return this.depth;
	}

	/**
	 * Fitted tree structure as parallel typed arrays in pre-order (root 0, left before right).
	 * Every access builds fresh arrays.
	 *
	 * @returns The tree structure with node statistics.
	 * @throws {Error} If the model is not fitted, or its state predates node statistics and
	 * must be refitted.
	 * @example
	 * ```ts
	 * const { childrenLeft, nodeSamples } = tree.tree_;
	 * ```
	 */
	get tree_(): DecisionTreeStructure {
		const flat = this.requireStatistics();
		const weightedClassCounts = new Float64Array(flat.classCounts.length);
		const weightedNodeSamples = new Float64Array(flat.nodeCount);
		for (let node = 0; node < flat.nodeCount; node++) {
			const counts = flat.classCounts.subarray(
				node * this.classes.length,
				(node + 1) * this.classes.length
			);
			const weighted = classWeightedCounts(counts, this.resolvedWeights());
			weightedClassCounts.set(weighted, node * this.classes.length);
			weightedNodeSamples[node] = weightedCountTotal(weighted);
		}
		return {
			nodeCount: flat.nodeCount,
			classes: [...this.classes],
			childrenLeft: flat.childrenLeft.slice(),
			childrenRight: flat.childrenRight.slice(),
			feature: flat.feature.slice(),
			threshold: flat.threshold.slice(),
			categorical: flat.categorical.slice(),
			leftCategoriesIndptr: flat.leftCategoriesIndptr.slice(),
			leftCategories: flat.leftCategories.slice(),
			impurity: flat.impurity.slice(),
			nodeSamples: flat.nodeSamples.slice(),
			depth: flat.depth.slice(),
			classCounts: flat.classCounts.slice(),
			weightedNodeSamples,
			weightedClassCounts
		};
	}

	/**
	 * Number of leaves in the fitted tree.
	 *
	 * @returns The leaf count.
	 * @throws {Error} If the model is not fitted.
	 * @example
	 * ```ts
	 * const leaves = tree.nLeaves_;
	 * ```
	 */
	get nLeaves_(): number {
		const flat = this.flatTree();
		let leaves = 0;
		for (let node = 0; node < flat.nodeCount; node += 1) {
			if (flat.feature[node] === -1) leaves += 1;
		}
		return leaves;
	}

	/**
	 * Mean decrease in impurity per input column, normalised to sum to 1 (all zeros when the
	 * tree has no impurity decrease). Length `nFeaturesIn_`.
	 *
	 * @returns A fresh importance vector.
	 * @throws {Error} If the model is not fitted, or its state predates node statistics and
	 * must be refitted.
	 * @example
	 * ```ts
	 * const importances = tree.featureImportances_;
	 * ```
	 */
	get featureImportances_(): Float64Array {
		const flat = this.requireStatistics();
		if (this.resolvedWeights().some((weight) => weight !== 1)) {
			const tree = this.tree_;
			const totals = new Float64Array(this.nFeatures);
			const root = tree.weightedNodeSamples[0]!;
			for (let node = 0; node < flat.nodeCount; node++) {
				const feature = flat.feature[node]!;
				if (feature < 0) continue;
				const left = flat.childrenLeft[node]!;
				const right = flat.childrenRight[node]!;
				const contribution =
					(tree.weightedNodeSamples[node]! / root) * flat.impurity[node]! -
					(tree.weightedNodeSamples[left]! / root) * flat.impurity[left]! -
					(tree.weightedNodeSamples[right]! / root) * flat.impurity[right]!;
				totals[feature] = totals[feature]! + contribution;
				if (!Number.isFinite(contribution) || !Number.isFinite(totals[feature]))
					throw new TrainingError(
						'numerical-failure',
						'Tree feature importance is non-finite.'
					);
			}
			let sum = 0;
			for (const total of totals) sum += total;
			if (!Number.isFinite(sum))
				throw new TrainingError(
					'numerical-failure',
					'Tree feature importance is non-finite.'
				);
			if (!(sum > 0)) return new Float64Array(totals.length);
			for (let feature = 0; feature < totals.length; feature++)
				totals[feature] = totals[feature]! / sum;
			return totals;
		}
		const totals = new Float64Array(this.nFeatures);
		for (let node = 0; node < flat.nodeCount; node += 1) {
			const feature = flat.feature[node]!;
			if (feature < 0) continue;
			const left = flat.childrenLeft[node]!;
			const right = flat.childrenRight[node]!;
			totals[feature] =
				totals[feature]! +
				(flat.nodeSamples[node]! * flat.impurity[node]! -
					flat.nodeSamples[left]! * flat.impurity[left]! -
					flat.nodeSamples[right]! * flat.impurity[right]!);
		}
		const rootSamples = flat.nodeSamples[0]!;
		let sum = 0;
		for (let feature = 0; feature < totals.length; feature += 1) {
			totals[feature] = totals[feature]! / rootSamples;
			sum += totals[feature]!;
		}
		if (!(sum > 0)) return new Float64Array(totals.length);
		for (let feature = 0; feature < totals.length; feature += 1) {
			totals[feature] = totals[feature]! / sum;
		}
		return totals;
	}

	/**
	 * Return the index of the leaf each row of `X` reaches. A row goes left when
	 * `x[feature] <= threshold` and right otherwise, including `NaN`, as prediction routes it.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Leaf node index per row, in the node order of `tree_`.
	 * @throws {Error} If the model is not fitted or `X` has the wrong number of columns.
	 * @example
	 * ```ts
	 * const leaves = tree.apply([[5.1, 3.5, 1.4, 0.2]]);
	 * ```
	 */
	apply(X: MatrixLike): Uint32Array {
		const { flat, xNd } = this.validatedTraversalInput(X);
		const rows = xNd.shape[0]!;
		const leaves = new Uint32Array(rows);
		for (let row = 0; row < rows; row += 1) {
			let node = 0;
			while (flat.feature[node]! >= 0) node = this.routeRow(flat, node, xNd, row);
			leaves[row] = node;
		}
		return leaves;
	}

	/**
	 * Return the root-to-leaf node indices visited by each row of `X`.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Compressed sparse row paths: row `i` visits
	 * `indices[indptr[i]..indptr[i + 1])`, starting at node 0 and ending at its leaf.
	 * @throws {Error} If the model is not fitted or `X` has the wrong number of columns.
	 * @example
	 * ```ts
	 * const { indptr, indices } = tree.decisionPath([[5.1, 3.5, 1.4, 0.2]]);
	 * ```
	 */
	decisionPath(X: MatrixLike): DecisionTreePath {
		const { flat, xNd } = this.validatedTraversalInput(X);
		const rows = xNd.shape[0]!;
		const indptr = new Uint32Array(rows + 1);
		let total = 0;
		for (let row = 0; row < rows; row += 1) {
			let node = 0;
			total += 1;
			while (flat.feature[node]! >= 0) {
				node = this.routeRow(flat, node, xNd, row);
				total += 1;
			}
			indptr[row + 1] = total;
		}
		const indices = new Uint32Array(total);
		let cursor = 0;
		for (let row = 0; row < rows; row += 1) {
			let node = 0;
			indices[cursor++] = node;
			while (flat.feature[node]! >= 0) {
				node = this.routeRow(flat, node, xNd, row);
				indices[cursor++] = node;
			}
		}
		return { indptr, indices };
	}

	/**
	 * The total number of nodes in the fitted tree.
	 */
	get nodeCount_(): number {
		return this.nodes;
	}

	/**
	 * Number of input features observed during worker-backed training.
	 */
	get nFeaturesIn_(): number {
		return this.nFeatures;
	}

	/**
	 * Build a decision tree classifier from training set `(X, y)`.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @param y - Class labels with length `nSamples`.
	 * @param options - Fit options including optional sample weights.
	 * @returns The fitted tree instance for method chaining.
	 * @throws {Error} If `X` or `y` are empty, or length mismatch.
	 
	 * @internal
*/
	fitInternal(
		X: MatrixLike,
		y: readonly ClassificationLabel[] | VectorLike,
		options?: FitOptions
	): this {
		const xNd = to2DArray(X);
		const nSamples = xNd.shape[0];
		const nFeatures = xNd.shape[1];
		if (
			nSamples === undefined ||
			nFeatures === undefined ||
			nSamples === 0 ||
			nFeatures === 0
		) {
			throw new Error('X must be a non-empty 2D array.');
		}

		const rawLabels = extractLabels(y);
		if (rawLabels.length !== nSamples) {
			throw new Error('X and y must contain matching sample counts.');
		}

		this.nFeatures = nFeatures;
		if (this.categoricalFeatures !== null) {
			if (
				!Array.isArray(this.categoricalFeatures) ||
				Array.from(this.categoricalFeatures).some(
					(i) => !Number.isInteger(i) || i < 0 || i >= nFeatures
				) ||
				new Set(this.categoricalFeatures).size !== this.categoricalFeatures.length
			)
				throw new Error('Invalid categoricalFeatures input indices.');
			this.resolvedCategoricalFeatures = Uint32Array.from(
				[...this.categoricalFeatures].sort((a, b) => a - b)
			);
		} else this.resolvedCategoricalFeatures = new Uint32Array();
		for (const column of this.resolvedCategoricalFeatures)
			validateCategoricalCodes(xNd.slice(':', String(column)).tolist() as number[], column);
		this.classes = Array.from(new Set(rawLabels)).sort((a, b) => {
			if (typeof a === 'number' && typeof b === 'number') return a - b;
			return String(a).localeCompare(String(b));
		});

		if (this.classes.length === 0)
			throw new Error('DecisionTreeClassifier requires at least one class.');

		const labelToIndex = new Map(this.classes.map((c, i) => [c, i]));
		const yIndices = rawLabels.map((l) => labelToIndex.get(l)!);
		assertClassWeight(this.classWeight, this.classes);
		const counts = this.countClasses(yIndices);
		this.classWeights = resolveTreeClassWeights(
			this.classWeight,
			this.classes,
			counts,
			nSamples
		);
		classWeightedCounts(counts, this.classWeights);
		const minimums = resolveTreeMinimums(this, nSamples);
		this.resolvedMinSplit = minimums.minSamplesSplit;
		this.resolvedMinLeaf = minimums.minSamplesLeaf;
		const yNd = np.array(yIndices, 'int32');

		this.nodes = 0;
		this.depth = 0;
		this.flat = null;

		const initialMask = np.ones([nSamples], 'bool') as NDArrayCore;
		if (this.maxLeafNodes === null) {
			this.root = this.buildTree(xNd, yNd, initialMask, 0);
		} else {
			const frontier = new BestFirstFrontier<PendingClassifierSplit>();
			const rootWeight = weightedCountTotal(classWeightedCounts(counts, this.classWeights));
			this.root = this.buildTree(xNd, yNd, initialMask, 0, frontier, rootWeight);
			let leaves = 1;
			while (leaves < this.maxLeafNodes) {
				const pending = frontier.pop()?.value;
				if (!pending) break;
				const { node, split, depth } = pending;
				node.isLeaf = false;
				node.featureIndex = split.featureIndex;
				if (split.leftCategories) node.leftCategories = split.leftCategories;
				else node.threshold = split.threshold;
				node.left = this.buildTree(
					xNd,
					yNd,
					split.leftMask,
					depth + 1,
					frontier,
					rootWeight
				);
				node.right = this.buildTree(
					xNd,
					yNd,
					split.rightMask,
					depth + 1,
					frontier,
					rootWeight
				);
				leaves++;
			}
		}
		if (this.ccpAlpha > 0) this.applyPruning(this.ccpAlpha);
		return this;
	}

	/**
	 * Predict class labels for samples in `X`.
	 *
	 * @param X - Test feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Array of predicted class labels.
	 * @throws {Error} If the tree has not been fitted.
	 */
	predict(X: MatrixLike): ClassificationLabel[] {
		if (this.decisionThreshold !== undefined)
			return thresholdedPrediction(this, this.predictProba(X))!;
		if (!this.root) {
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		}
		const xNd = to2DArray(X);
		if (xNd.shape[1] !== this.nFeatures) {
			throw new Error(
				`X has ${xNd.shape[1]} features, but DecisionTreeClassifier is expecting ${this.nFeatures} features.`
			);
		}
		const nSamples = xNd.shape[0]!;

		const out = np.zeros([nSamples], 'int32') as NDArrayCore;
		const initialMask = np.ones([nSamples], 'bool') as NDArrayCore;

		this.predictMaskedIndex(this.root, xNd, initialMask, out);

		const predictions: ClassificationLabel[] = [];
		for (let i = 0; i < nSamples; i++) {
			predictions.push(this.classes[Number(out.iget(i))]!);
		}

		return predictions;
	}

	private predictMaskedIndex(
		node: TreeNode,
		X: NDArrayCore,
		mask: NDArrayCore,
		out: NDArrayCore
	) {
		if (Number(np.sum(mask)) === 0) return;

		if (!this.isInternal(node)) {
			const classIndex = this.classes.indexOf(node.prediction!);
			np.copyto(out, np.where(mask, classIndex, out) as NDArrayCore);
			return;
		}

		const col = X.slice(':', String(node.featureIndex));
		const goesLeft = node.leftCategories
			? np.array(
					(col.tolist() as number[]).map((v) =>
						routeCategorical(v, node.leftCategories!)
					),
					'bool'
				)
			: np.less_equal(col, node.threshold!);
		const leftMask = np.logical_and(mask, goesLeft);
		const rightMask = np.logical_and(mask, np.logical_not(goesLeft));

		this.predictMaskedIndex(node.left!, X, leftMask, out);
		this.predictMaskedIndex(node.right!, X, rightMask, out);
	}

	/**
	 * Predict class probability estimates for samples in `X`.
	 *
	 * @param X - Test feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns 2D matrix of shape `[nSamples, nClasses]` containing class probabilities.
	 * @throws {Error} If the tree has not been fitted.
	 */
	predictProba(X: MatrixLike): NumericTensor {
		if (!this.root) {
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		}
		const xNd = to2DArray(X);
		if (xNd.shape[1] !== this.nFeatures) {
			throw new Error(
				`X has ${xNd.shape[1]} features, but DecisionTreeClassifier is expecting ${this.nFeatures} features.`
			);
		}
		const nSamples = xNd.shape[0]!;

		const out = np.zeros([nSamples, this.classes.length], 'float64') as NDArrayCore;
		const initialMask = np.ones([nSamples], 'bool') as NDArrayCore;

		this.predictMaskedProba(this.root, xNd, initialMask, out);

		return out;
	}

	private predictMaskedProba(
		node: TreeNode,
		X: NDArrayCore,
		mask: NDArrayCore,
		out: NDArrayCore
	) {
		if (Number(np.sum(mask)) === 0) return;

		if (!this.isInternal(node)) {
			const probs = node.probabilities ?? this.classes.map(() => 1 / this.classes.length);
			const probsNd = np.array(probs);
			const mask2d = np.expand_dims(mask, 1);
			np.copyto(out, np.where(mask2d, probsNd, out) as NDArrayCore);
			return;
		}

		const col = X.slice(':', String(node.featureIndex));
		const goesLeft = node.leftCategories
			? np.array(
					(col.tolist() as number[]).map((v) =>
						routeCategorical(v, node.leftCategories!)
					),
					'bool'
				)
			: np.less_equal(col, node.threshold!);
		const leftMask = np.logical_and(mask, goesLeft);
		const rightMask = np.logical_and(mask, np.logical_not(goesLeft));

		this.predictMaskedProba(node.left!, X, leftMask, out);
		this.predictMaskedProba(node.right!, X, rightMask, out);
	}

	/**
	 * Return the mean accuracy on given test data and labels.
	 *
	 * @param X - Test samples.
	 * @param y - True class labels.
	 * @returns Accuracy fraction between 0.0 and 1.0.
	 */
	score(X: MatrixLike, y: readonly ClassificationLabel[] | VectorLike): number {
		const predictions = this.predict(X);
		const trueLabels = extractLabels(y);

		if (predictions.length !== trueLabels.length || trueLabels.length === 0) {
			throw new Error('X and y must have the same non-zero number of samples.');
		}

		let correct = 0;
		for (let i = 0; i < predictions.length; i++) {
			if (predictions[i] === trueLabels[i]) {
				correct++;
			}
		}

		return correct / trueLabels.length;
	}

	/**
	 * Hyperparameters configured for this estimator.
	 */
	getParams(): Record<string, unknown> {
		return {
			criterion: this.criterion,
			maxDepth: this.maxDepth,
			minSamplesSplit: this.minSamplesSplit,
			minSamplesLeaf: this.minSamplesLeaf,
			minImpurityDecrease: this.minImpurityDecrease,
			ccpAlpha: this.ccpAlpha,
			maxLeafNodes: this.maxLeafNodes,
			classWeight: this.classWeight,
			categoricalFeatures: this.categoricalFeatures
		};
	}

	/**
	 * Export the fitted tree state and hyperparameters to JSON.
	 */
	toJSON(): Record<string, unknown> {
		return {
			params: this.getParams(),
			classes: this.classes,
			nFeatures: this.nFeatures,
			depth: this.depth,
			nodes: this.nodes,
			root: this.root,
			...(this.resolvedCategoricalFeatures.length
				? { categoricalFeatures: Array.from(this.resolvedCategoricalFeatures) }
				: {}),
			...(this.classWeight !== null ? { classWeights: Array.from(this.classWeights) } : {}),
			...decisionThresholdState(this)
		};
	}

	/**
	 * Reconstruct a DecisionTreeClassifier from JSON.
	 */
	static fromJSON(state: Record<string, unknown>): DecisionTreeClassifier {
		const params = (state.params ?? {}) as DecisionTreeClassifierOptions;
		const model = new DecisionTreeClassifier(params);
		if (Array.isArray(state.classes)) {
			model.classes = state.classes as ClassificationLabel[];
		}
		model.nFeatures = (state.nFeatures as number) ?? 0;
		model.depth = (state.depth as number) ?? 0;
		model.nodes = (state.nodes as number) ?? 0;
		if (state.categoricalFeatures !== undefined) {
			const features = state.categoricalFeatures;
			if (
				!Array.isArray(features) ||
				Array.from(features).some(
					(v, i) =>
						!Number.isInteger(v) ||
						v < 0 ||
						v >= model.nFeatures ||
						(i > 0 && v <= features[i - 1])
				)
			)
				throw new Error('Invalid stored categoricalFeatures.');
			model.resolvedCategoricalFeatures = Uint32Array.from(features as number[]);
		}
		if (state.root) {
			model.root = state.root as TreeNode;
		}
		if (state.classWeights !== undefined) {
			if (
				!Array.isArray(state.classWeights) ||
				state.classWeights.length !== model.classes.length ||
				!Array.from(state.classWeights).every(
					(weight) => typeof weight === 'number' && Number.isFinite(weight) && weight > 0
				)
			)
				throw new TrainingError('invalid-request', 'Invalid stored tree class weights.');
			model.classWeights = Float64Array.from(state.classWeights as number[]);
		}
		let nodeIndex = 0;
		const validate = (node: TreeNode): void => {
			const index = nodeIndex++;
			if (node.leftCategories !== undefined) {
				const codes = node.leftCategories;
				if (
					node.threshold !== undefined ||
					!Array.isArray(codes) ||
					node.featureIndex === undefined ||
					!model.resolvedCategoricalFeatures.includes(node.featureIndex) ||
					Array.from(codes).some(
						(v, i) =>
							!Number.isInteger(v) ||
							v < 0 ||
							v > 255 ||
							(i > 0 && v <= codes[i - 1]!)
					)
				)
					throw new Error(`Invalid categorical split at node ${index}.`);
			}
			if (Array.isArray(node.classCounts) && typeof node.samples === 'number') {
				try {
					const weighted = classWeightedCounts(node.classCounts, model.resolvedWeights());
					if (node.samples > 0 && !(weightedCountTotal(weighted) > 0))
						throw new Error('Non-positive weighted count.');
				} catch {
					throw new TrainingError(
						'invalid-request',
						'Invalid stored weighted tree statistics.'
					);
				}
			}
			if (node.left) validate(node.left);
			if (node.right) validate(node.right);
		};
		if (model.root) validate(model.root);
		model.flat = null;
		restoreDecisionThreshold(model, state);
		return model;
	}

	private resolvedWeights(): Float64Array {
		return this.classWeights.length === this.classes.length
			? this.classWeights
			: new Float64Array(this.classes.length).fill(1);
	}

	private pruningNodes(): { table: PruningNode[]; nodes: TreeNode[] } {
		if (!this.root)
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		const nodes: TreeNode[] = [];
		const table: PruningNode[] = [];
		const visit = (node: TreeNode): number => {
			if (
				typeof node.samples !== 'number' ||
				typeof node.impurity !== 'number' ||
				!Array.isArray(node.classCounts)
			)
				throw new Error(
					'This DecisionTreeClassifier state lacks node statistics (it was saved before they were recorded). Refit the model to use costComplexityPruningPath().'
				);
			const index = nodes.length;
			nodes.push(node);
			const weight = weightedCountTotal(
				classWeightedCounts(node.classCounts, this.resolvedWeights())
			);
			table.push({ left: -1, right: -1, weight, impurity: node.impurity, payload: index });
			if (this.isInternal(node)) {
				table[index]!.left = visit(node.left!);
				table[index]!.right = visit(node.right!);
			}
			return index;
		};
		visit(this.root);
		return { table, nodes };
	}

	/** Return the weakest-link pruning path of the fitted tree.
	 * @returns Fresh alpha, impurity and leaf-count arrays.
	 * @throws {Error} If unfitted or saved without node statistics.
	 * @example
	 * ```ts
	 * import { createTrainingClient } from 'web-ml';
	 * const data = { sampleCount: 2, featureCount: 1, targetCount: 1, batches: (async function* () {
	 *   yield { rowCount: 2, features: new Float64Array([0, 1]), targets: new Float64Array([0, 1]) };
	 * })() };
	 * const { model: tree } = await createTrainingClient().train({ algorithm: 'decision-tree-classifier', classLabels: ['a', 'b'], data }).result;
	 * const path = tree.costComplexityPruningPath();
	 * console.log(path.ccpAlphas);
	 * ```
	 */
	costComplexityPruningPath(): CostComplexityPruningPath {
		return pruningPath(this.pruningNodes().table);
	}

	private applyPruning(alpha: number): void {
		const { table, nodes } = this.pruningNodes();
		const pruned = pruneToAlpha(table, alpha);
		for (let index = 0; index < pruned.length; index++) {
			if (pruned[index]!.removed || table[index]!.left < 0 || pruned[index]!.left >= 0)
				continue;
			const node = nodes[index]!;
			node.isLeaf = true;
			delete node.featureIndex;
			delete node.threshold;
			delete node.leftCategories;
			delete node.left;
			delete node.right;
		}
		this.nodes = 0;
		this.depth = 0;
		const count = (node: TreeNode, depth: number): void => {
			this.nodes++;
			this.depth = Math.max(this.depth, depth);
			if (this.isInternal(node)) {
				count(node.left!, depth + 1);
				count(node.right!, depth + 1);
			}
		};
		count(this.root!, 0);
		this.flat = null;
	}

	private flatTree(): FlatTree {
		if (!this.root) {
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		}
		if (this.flat) return this.flat;
		const classCount = this.classes.length;
		const nodes: TreeNode[] = [];
		const depths: number[] = [];
		const childrenLeft: number[] = [];
		const childrenRight: number[] = [];
		const stack: Array<{ node: TreeNode; parent: number; left: boolean; depth: number }> = [
			{ node: this.root, parent: -1, left: true, depth: 0 }
		];
		while (stack.length > 0) {
			const { node, parent, left, depth } = stack.pop()!;
			const index = nodes.length;
			nodes.push(node);
			depths.push(depth);
			childrenLeft.push(-1);
			childrenRight.push(-1);
			if (parent >= 0) (left ? childrenLeft : childrenRight)[parent] = index;
			if (!this.isInternal(node)) continue;
			stack.push({ node: node.right!, parent: index, left: false, depth: depth + 1 });
			stack.push({ node: node.left!, parent: index, left: true, depth: depth + 1 });
		}
		const nodeCount = nodes.length;
		const categorical = new Uint8Array(nodeCount);
		const leftCategoriesIndptr = new Uint32Array(nodeCount + 1);
		const leftCodes: number[] = [];
		for (let i = 0; i < nodeCount; i++) {
			const codes = nodes[i]!.leftCategories;
			if (this.isInternal(nodes[i]!) && codes) {
				categorical[i] = 1;
				leftCodes.push(...codes);
			}
			leftCategoriesIndptr[i + 1] = leftCodes.length;
		}
		const flat: FlatTree = {
			nodeCount,
			hasStatistics: nodes.every(
				(node) =>
					typeof node.samples === 'number' &&
					typeof node.impurity === 'number' &&
					Array.isArray(node.classCounts) &&
					node.classCounts.length === classCount
			),
			childrenLeft: Int32Array.from(childrenLeft),
			childrenRight: Int32Array.from(childrenRight),
			feature: new Int32Array(nodeCount).fill(-1),
			threshold: new Float64Array(nodeCount).fill(Number.NaN),
			categorical,
			leftCategoriesIndptr,
			leftCategories: Uint32Array.from(leftCodes),
			impurity: new Float64Array(nodeCount),
			nodeSamples: new Uint32Array(nodeCount),
			depth: Uint32Array.from(depths),
			classCounts: new Uint32Array(nodeCount * classCount)
		};
		for (let index = 0; index < nodeCount; index += 1) {
			const node = nodes[index]!;
			if (this.isInternal(node)) {
				flat.feature[index] = node.featureIndex!;
				if (node.threshold !== undefined) flat.threshold[index] = node.threshold;
			}
			if (flat.hasStatistics) {
				flat.impurity[index] = node.impurity!;
				flat.nodeSamples[index] = node.samples!;
				flat.classCounts.set(node.classCounts!, index * classCount);
			}
		}
		this.flat = flat;
		return flat;
	}

	private isInternal(node: TreeNode): boolean {
		return (
			!node.isLeaf &&
			node.featureIndex !== undefined &&
			(node.threshold !== undefined) !== (node.leftCategories !== undefined)
		);
	}

	private requireStatistics(): FlatTree {
		const flat = this.flatTree();
		if (!flat.hasStatistics) {
			throw new Error(
				'This DecisionTreeClassifier state lacks node statistics (it was saved before they were recorded). Refit the model to use tree_ and featureImportances_.'
			);
		}
		return flat;
	}

	private validatedTraversalInput(X: MatrixLike): { flat: FlatTree; xNd: NDArrayCore } {
		const flat = this.flatTree();
		const xNd = to2DArray(X);
		if (xNd.shape[1] !== this.nFeatures) {
			throw new Error(
				`X has ${xNd.shape[1]} features, but DecisionTreeClassifier is expecting ${this.nFeatures} features.`
			);
		}
		return { flat, xNd };
	}

	private routeRow(flat: FlatTree, node: number, X: NDArrayCore, row: number): number {
		const value = Number(X.get([row, flat.feature[node]!]));
		return (
			flat.categorical[node]
				? routeCategorical(
						value,
						flat.leftCategories.subarray(
							flat.leftCategoriesIndptr[node]!,
							flat.leftCategoriesIndptr[node + 1]!
						)
					)
				: value <= flat.threshold[node]!
		)
			? flat.childrenLeft[node]!
			: flat.childrenRight[node]!;
	}

	private buildTree(
		X: NDArrayCore,
		y: NDArrayCore,
		mask: NDArrayCore,
		currentDepth: number,
		frontier?: BestFirstFrontier<PendingClassifierSplit>,
		rootWeight?: number
	): TreeNode {
		this.nodes++;
		if (currentDepth > this.depth) {
			this.depth = currentDepth;
		}

		const y_node = np.compress(mask, y, 0);
		const nodeLabels = y_node.tolist() as number[];
		const nSamples = nodeLabels.length;

		const classCounts = this.countClasses(nodeLabels);
		const weighted = classWeightedCounts(classCounts, this.resolvedWeights());
		const total = weightedCountTotal(weighted);
		const probabilities = Array.from(weighted, (count) => count / total);
		const impurity = nodeImpurity(weighted, total, this.criterion);

		let majorityClassIndex = 0;
		let nonZeroClasses = 0;
		for (let index = 0; index < classCounts.length; index += 1) {
			if (classCounts[index]! > 0) nonZeroClasses += 1;
			if (weighted[index]! > weighted[majorityClassIndex]!) majorityClassIndex = index;
		}
		const majorityClass = this.classes[majorityClassIndex]!;

		// Check stopping criteria
		const isPure = nonZeroClasses <= 1;
		const depthReached = this.maxDepth !== null && currentDepth >= this.maxDepth;
		const tooFewSamples = nSamples < this.resolvedMinSplit;

		if (isPure || depthReached || tooFewSamples) {
			return {
				isLeaf: true,
				samples: nSamples,
				classCounts,
				impurity,
				prediction: majorityClass,
				probabilities
			};
		}

		// Find best split
		const split = this.findBestSplit(X, y_node, mask);
		if (!split || split.impurityDecrease < this.minImpurityDecrease) {
			return {
				isLeaf: true,
				samples: nSamples,
				classCounts,
				impurity,
				prediction: majorityClass,
				probabilities
			};
		}

		if (frontier) {
			const node: TreeNode = {
				isLeaf: true,
				samples: nSamples,
				classCounts,
				impurity,
				prediction: majorityClass,
				probabilities
			};
			frontier.push({
				priority: (total / rootWeight!) * split.impurityDecrease,
				sequence: this.nodes,
				value: { node, split, depth: currentDepth }
			});
			return node;
		}

		const leftChild = this.buildTree(X, y, split.leftMask, currentDepth + 1);
		const rightChild = this.buildTree(X, y, split.rightMask, currentDepth + 1);

		return {
			isLeaf: false,
			samples: nSamples,
			classCounts,
			impurity,
			featureIndex: split.featureIndex,
			...(split.leftCategories
				? { leftCategories: split.leftCategories }
				: { threshold: split.threshold }),
			prediction: majorityClass,
			probabilities,
			left: leftChild,
			right: rightChild
		};
	}

	private findBestSplit(X: NDArrayCore, y_node: NDArrayCore, mask: NDArrayCore) {
		let bestImpurityDecrease = -1;
		let bestSplit: {
			featureIndex: number;
			threshold: number;
			leftCategories?: number[];
			impurityDecrease: number;
		} | null = null;

		const nSamples = Number(np.sum(mask));
		const parentImpurity = this.computeImpurity(y_node);
		const classCounts = this.countClasses(y_node.tolist() as number[]);

		for (let featureIndex = 0; featureIndex < this.nFeatures; featureIndex++) {
			const col_full = X.slice(':', String(featureIndex));
			const col_node = np.compress(mask, col_full, 0);
			const values = col_node.tolist() as number[];
			const targets = y_node.tolist() as number[];
			if (this.resolvedCategoricalFeatures.includes(featureIndex)) {
				const k = this.classes.length;
				const table = buildClassifierLevelTable(values, targets, this.resolvedWeights(), k);
				const mode =
					k === 2 ? 'ordered' : table.codes.length <= 8 ? 'exhaustive' : 'one-vs-rest';
				for (const candidate of enumerateCategoricalCandidates(table, mode, k)) {
					const left = leftChildClassCounts(table, candidate, k);
					const right = Float64Array.from(left, (v, i) => classCounts[i]! - v);
					const ls = classCountSums(left),
						rs = classCountSums(right);
					if (ls.total < this.resolvedMinLeaf || rs.total < this.resolvedMinLeaf)
						continue;
					const gain = this.resolvedWeights().some((weight) => weight !== 1)
						? weightedClassifierGain(
								classCounts,
								left,
								this.resolvedWeights(),
								this.criterion
							)
						: parentImpurity -
							(ls.total / nSamples) *
								classifierImpurityFromStats(
									ls.total,
									ls.sumSquares,
									ls.entropyTerms,
									this.criterion
								) -
							(rs.total / nSamples) *
								classifierImpurityFromStats(
									rs.total,
									rs.sumSquares,
									rs.entropyTerms,
									this.criterion
								);
					if (gain > bestImpurityDecrease) {
						bestImpurityDecrease = gain;
						bestSplit = {
							featureIndex,
							threshold: Number.NaN,
							leftCategories: Array.from(leftCodeSet(table, candidate)),
							impurityDecrease: gain
						};
					}
				}
				continue;
			}
			const ordered = values
				.map((value, index) => ({ value, target: targets[index]!, index }))
				.sort((left, right) => left.value - right.value || left.index - right.index);
			const leftCounts = new Float64Array(classCounts.length);
			let leftSquares = 0;
			let rightSquares = classCounts.reduce((sum, count) => sum + count * count, 0);
			let leftEntropyTerms = 0;
			let rightEntropyTerms = classCounts.reduce((sum, count) => sum + countLog2(count), 0);
			let leftCount = 0;

			for (let index = 0; index < ordered.length - 1; index++) {
				const item = ordered[index]!;
				const classIndex = item.target;
				const oldLeft = leftCounts[classIndex]!;
				const oldRight = classCounts[classIndex]! - oldLeft;
				leftCounts[classIndex] = oldLeft + 1;
				leftSquares += 2 * oldLeft + 1;
				rightSquares += -2 * oldRight + 1;
				leftEntropyTerms += countLog2(oldLeft + 1) - countLog2(oldLeft);
				rightEntropyTerms += countLog2(oldRight - 1) - countLog2(oldRight);
				leftCount += 1;

				const next = ordered[index + 1]!;
				const rightCount = nSamples - leftCount;
				if (
					item.value === next.value ||
					leftCount < this.resolvedMinLeaf ||
					rightCount < this.resolvedMinLeaf
				)
					continue;
				const leftImpurity = classifierImpurityFromStats(
					leftCount,
					leftSquares,
					leftEntropyTerms,
					this.criterion
				);
				const rightImpurity = classifierImpurityFromStats(
					rightCount,
					rightSquares,
					rightEntropyTerms,
					this.criterion
				);
				const impurityDecrease = this.resolvedWeights().some((weight) => weight !== 1)
					? weightedClassifierGain(
							classCounts,
							leftCounts,
							this.resolvedWeights(),
							this.criterion
						)
					: parentImpurity -
						(leftCount / nSamples) * leftImpurity -
						(rightCount / nSamples) * rightImpurity;
				if (impurityDecrease > bestImpurityDecrease) {
					bestImpurityDecrease = impurityDecrease;
					bestSplit = {
						featureIndex,
						threshold: item.value / 2 + next.value / 2,
						impurityDecrease
					};
				}
			}
		}
		if (!bestSplit) return null;
		const col = X.slice(':', String(bestSplit.featureIndex));
		const goesLeft = bestSplit.leftCategories
			? np.array(
					(col.tolist() as number[]).map((v) =>
						routeCategorical(v, bestSplit!.leftCategories!)
					),
					'bool'
				)
			: np.less_equal(col, bestSplit.threshold);
		const leftMask = np.logical_and(mask, goesLeft) as NDArrayCore;
		return {
			...bestSplit,
			leftMask,
			rightMask: np.logical_and(mask, np.logical_not(goesLeft)) as NDArrayCore
		};
	}

	/**
	 * Count encoded class labels in plain JavaScript. `np.bincount` returned uninitialised memory
	 * in processes where numpy-ts WASM kernels were active, and node statistics must be exact
	 * integers.
	 */
	private countClasses(labels: readonly number[]): number[] {
		const counts = new Array<number>(this.classes.length).fill(0);
		for (const value of labels) counts[Number(value)]! += 1;
		return counts;
	}

	private computeImpurity(y_node: NDArrayCore): number {
		const total = y_node.size;
		if (total === 0) return 0;

		const counts = np.array(this.countClasses(y_node.tolist() as number[]));

		if (this.criterion === 'entropy' || this.criterion === 'log_loss') {
			const p = np.divide(counts, total) as NDArrayCore;
			// Ignore p=0 to avoid log2(0) = -Inf which becomes NaN when multiplied by 0.
			// Actually numpy-ts np.log2 handles 0 by returning -Inf.
			// p * np.where(p > 0, np.log2(p), 0)
			const p_gt_0 = np.greater(p, 0);
			const safe_p = np.where(p_gt_0, p, 1) as NDArrayCore; // log2(1) = 0
			const log2p = np.log2(safe_p);
			const entropyArr = np.multiply(np.negative(p), log2p);
			return Number(np.sum(entropyArr));
		}

		// Gini
		const p = np.divide(counts, total);
		const sumSq = Number(np.sum(np.square(p)));
		return 1 - sumSq;
	}
}

export function countLog2(count: number): number {
	return count === 0 ? 0 : count * Math.log2(count);
}

export function classifierImpurityFromStats(
	total: number,
	sumSquares: number,
	entropyTerms: number,
	criterion: TreeSplitCriterionClf
): number {
	if (criterion === 'gini') return 1 - sumSquares / (total * total);
	return Math.log2(total) - entropyTerms / total;
}
