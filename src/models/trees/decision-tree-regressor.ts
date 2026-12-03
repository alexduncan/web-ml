import * as np from 'numpy-ts/core';
import { type NDArrayCore } from 'numpy-ts/core';
import type { FitOptions, MatrixLike, NumericTensor, Regressor, VectorLike } from '../../types';
import type {
	CostComplexityPruningPath,
	DecisionTreeRegressorOptions,
	TreeSplitCriterionReg
} from './types';
import { r2Score } from '../../metrics/regression';
import { to1DArray, to2DArray } from '../../core/array-inputs';
import { resolveTreeMinimums, validTreeMinimum } from './tree-minimums';
import { BestFirstFrontier } from './best-first-frontier';
import { pruneToAlpha, pruningPath, type PruningNode } from './cost-complexity-pruning';
import { regressorNodeImpurity } from './regressor-node-impurity';
import {
	buildRegressorLevelTable,
	enumerateCategoricalCandidates,
	leftCodeSet,
	routeCategorical,
	validateCategoricalCodes
} from './categorical-split';

interface RegressorTreeNode {
	isLeaf: boolean;
	samples?: number;
	impurity?: number;
	prediction?: number;
	featureIndex?: number;
	threshold?: number;
	leftCategories?: number[];
	left?: RegressorTreeNode;
	right?: RegressorTreeNode;
}

interface RegressorSplit {
	featureIndex: number;
	threshold: number;
	leftCategories?: number[];
	varianceReduction: number;
	leftMask: NDArrayCore;
	rightMask: NDArrayCore;
}

interface PendingRegressorSplit {
	node: RegressorTreeNode;
	split: RegressorSplit;
	depth: number;
}

function isInternal(node: RegressorTreeNode): boolean {
	return (
		!node.isLeaf &&
		node.featureIndex !== undefined &&
		(node.threshold !== undefined) !== (node.leftCategories !== undefined)
	);
}

/**
 * Decision Tree Regressor (DTR).
 *
 * Split quality uses squared error, Friedman MSE, mean absolute error, or Poisson deviance:
 * $$ H(Q) = \frac{1}{N} \sum_{i \in Q} (y_i - \bar{y})^2 $$
 *
 * Absolute-error impurity is mean absolute deviation from the median:
 * $$ H_A(Q) = \frac{1}{N} \sum_{i \in Q} |y_i - \operatorname{median}(Q)| $$
 * Poisson targets use mean Poisson deviance:
 * $$ H_P(Q) = \frac{2}{N} \sum_{i \in Q} \left[y_i \log\left(\frac{y_i}{\bar{y}}\right) - y_i + \bar{y}\right] $$
 * where the logarithmic term is zero when $y_i=0$. Squared-error, Friedman-MSE, and Poisson leaves
 * output the mean; absolute-error leaves output the median:
 * $$ \hat{y}_{\text{leaf}} = \frac{1}{|Q_{\text{leaf}}|} \sum_{i \in Q_{\text{leaf}}} y_i $$
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 *
 * const X = [[1], [2], [3], [4], [5]];
 * const y = [10.5, 20.0, 31.2, 40.1, 50.8];
 *
 * const run = createTrainingClient().train({
 *   algorithm: 'decision-tree-regressor', options: { maxDepth: 3, criterion: 'squared_error' },
 *   data: { sampleCount: 5, featureCount: 1, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 5, features: new Float64Array([1, 2, 3, 4, 5]), targets: new Float64Array([10.5, 20, 31.2, 40.1, 50.8]) };
 *   })() }
 * });
 * const { model: tree } = await run.result;
 *
 * const predictions = tree.predict([[2.5], [6.0]]);
 * console.log('R^2 Score:', tree.score(X, y));
 * ```
 */
export class DecisionTreeRegressor implements Regressor<DecisionTreeRegressorOptions> {
	readonly criterion: TreeSplitCriterionReg;
	readonly maxDepth: number | null;
	readonly minSamplesSplit: number;
	readonly minSamplesLeaf: number;
	readonly minImpurityDecrease: number;
	readonly ccpAlpha: number;
	readonly maxLeafNodes: number | null;
	readonly categoricalFeatures: readonly number[] | null;
	private resolvedCategoricalFeatures = new Uint32Array();
	private resolvedMinSplit = 2;
	private resolvedMinLeaf = 1;

	private root: RegressorTreeNode | null = null;
	private nFeatures = 0;
	private depth = 0;
	private nodes = 0;

	/**
	 * Construct a DecisionTreeRegressor.
	 *
	 * @param options - Hyperparameters controlling tree topology and split criteria.
	 * @throws {Error} If hyperparameters are outside their valid ranges.
	 */
	constructor(options: DecisionTreeRegressorOptions = {}) {
		this.criterion = options.criterion ?? 'squared_error';
		this.maxDepth = options.maxDepth ?? null;
		this.minSamplesSplit = options.minSamplesSplit ?? 2;
		this.minSamplesLeaf = options.minSamplesLeaf ?? 1;
		this.minImpurityDecrease = options.minImpurityDecrease ?? 0.0;
		this.ccpAlpha = options.ccpAlpha ?? 0;
		this.maxLeafNodes = options.maxLeafNodes ?? null;
		if (options.categoricalFeatures != null && !Array.isArray(options.categoricalFeatures))
			throw new Error(
				'Source categoricalFeatures require a training request with preprocessing.'
			);
		this.categoricalFeatures =
			(options.categoricalFeatures as readonly number[] | null | undefined) ?? null;
		if (
			!['squared_error', 'friedman_mse', 'absolute_error', 'poisson'].includes(this.criterion)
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
		if (this.minImpurityDecrease < 0) {
			throw new Error('minImpurityDecrease must be non-negative.');
		}
	}

	/**
	 * Maximum depth of the fitted tree.
	 */
	get maxDepth_(): number {
		return this.depth;
	}

	/**
	 * Total count of nodes in the fitted tree.
	 */
	get nodeCount_(): number {
		return this.nodes;
	}

	/** Number of leaves in the fitted tree.
	 * @returns Leaf count.
	 * @throws {Error} If the tree is unfitted.
	 * @example
	 * ```ts
	 * import { createTrainingClient } from 'web-ml';
	 * const data = { sampleCount: 2, featureCount: 1, targetCount: 1, batches: (async function* () {
	 *   yield { rowCount: 2, features: new Float64Array([0, 1]), targets: new Float64Array([0, 1]) };
	 * })() };
	 * const { model: tree } = await createTrainingClient().train({ algorithm: 'decision-tree-regressor', data }).result;
	 * console.log(tree.nLeaves_);
	 * ```
	 */
	get nLeaves_(): number {
		if (!this.root)
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		const count = (node: RegressorTreeNode): number =>
			isInternal(node) ? count(node.left!) + count(node.right!) : 1;
		return count(this.root);
	}

	/**
	 * Number of input features observed during worker-backed training.
	 */
	get nFeaturesIn_(): number {
		return this.nFeatures;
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
	 * Fit the decision tree regressor to training data `(X, y)`.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @param y - Target vector with shape `[nSamples]`.
	 * @param options - Fit options including optional sample weights.
	 * @returns This fitted regressor.
	 * @throws {Error} If `X` or `y` are empty, have dimension mismatches, or Poisson targets are negative.
	 * @example
	 * ```ts
	 * const tree = new DecisionTreeRegressor().fitInternal([[0], [1]], [0, 1]);
	 * console.log(tree.predict([[0]]));
	 * ```
	 * @internal
	 */
	fitInternal(X: MatrixLike, y: VectorLike, options?: FitOptions): this {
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

		const targets = to1DArray(y);
		if (targets.shape[0] !== nSamples) {
			throw new Error('X and y must have the same number of samples.');
		}
		if (
			this.criterion === 'poisson' &&
			(targets.tolist() as number[]).some((target) => target < 0)
		)
			throw new Error('Poisson tree targets must be non-negative.');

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
		this.nodes = 0;
		this.depth = 0;
		const minimums = resolveTreeMinimums(this, nSamples);
		this.resolvedMinSplit = minimums.minSamplesSplit;
		this.resolvedMinLeaf = minimums.minSamplesLeaf;

		const initialMask = np.ones([nSamples], 'bool') as NDArrayCore;
		if (this.maxLeafNodes === null) {
			this.root = this.buildTree(xNd, targets, initialMask, 0);
		} else {
			const frontier = new BestFirstFrontier<PendingRegressorSplit>();
			this.root = this.buildTree(xNd, targets, initialMask, 0, frontier, nSamples);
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
					targets,
					split.leftMask,
					depth + 1,
					frontier,
					nSamples
				);
				node.right = this.buildTree(
					xNd,
					targets,
					split.rightMask,
					depth + 1,
					frontier,
					nSamples
				);
				leaves++;
			}
		}
		if (this.ccpAlpha > 0) this.applyPruning(this.ccpAlpha);
		return this;
	}

	/**
	 * Predict continuous values for samples in `X`.
	 *
	 * @param X - Input feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Vector of continuous predicted targets.
	 * @throws {Error} If called before worker-backed training completes.
	 */
	predict(X: MatrixLike): NumericTensor {
		if (!this.root) {
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		}
		const xNd = to2DArray(X);
		if (xNd.shape[1] !== this.nFeatures) {
			throw new Error(
				`X has ${xNd.shape[1]} features, but DecisionTreeRegressor is expecting ${this.nFeatures} features.`
			);
		}
		const nSamples = xNd.shape[0]!;
		const out = np.zeros([nSamples], 'float64') as NDArrayCore;
		const initialMask = np.ones([nSamples], 'bool') as NDArrayCore;

		return this.predictMasked(this.root, xNd, initialMask, out);
	}

	private predictMasked(
		node: RegressorTreeNode,
		X: NDArrayCore,
		mask: NDArrayCore,
		out: NDArrayCore
	): NDArrayCore {
		const maskCount = Number(np.sum(mask));
		if (maskCount === 0) return out;

		if (!isInternal(node)) {
			np.copyto(out, np.where(mask, node.prediction ?? 0, out) as NDArrayCore);
			return out;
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

		out = this.predictMasked(node.left!, X, leftMask, out);
		out = this.predictMasked(node.right!, X, rightMask, out);
		return out;
	}

	/**
	 * Compute the coefficient of determination $R^2$ on test data.
	 *
	 * @param X - Test samples with shape `[nSamples, nFeatures]`.
	 * @param y - True targets with shape `[nSamples]`.
	 * @returns The $R^2$ score.
	 */
	score(X: MatrixLike, y: VectorLike): number {
		const yPred = this.predict(X);
		const yTrue = to1DArray(y);
		return r2Score(yTrue, yPred);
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
			categoricalFeatures: this.categoricalFeatures
		};
	}

	/**
	 * Export the fitted tree state and hyperparameters to JSON.
	 */
	toJSON(): Record<string, unknown> {
		return {
			params: this.getParams(),
			nFeatures: this.nFeatures,
			depth: this.depth,
			nodes: this.nodes,
			root: this.root,
			...(this.resolvedCategoricalFeatures.length
				? { categoricalFeatures: Array.from(this.resolvedCategoricalFeatures) }
				: {})
		};
	}

	/**
	 * Reconstruct a DecisionTreeRegressor from JSON.
	 */
	static fromJSON(state: Record<string, unknown>): DecisionTreeRegressor {
		const params = (state.params ?? {}) as DecisionTreeRegressorOptions;
		const model = new DecisionTreeRegressor(params);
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
			model.root = state.root as RegressorTreeNode;
			let nodeIndex = 0;
			const validate = (node: RegressorTreeNode): void => {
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
				if (node.left) validate(node.left);
				if (node.right) validate(node.right);
			};
			validate(model.root);
		}
		return model;
	}

	private pruningNodes(): { table: PruningNode[]; nodes: RegressorTreeNode[] } {
		if (!this.root)
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		const table: PruningNode[] = [];
		const nodes: RegressorTreeNode[] = [];
		const visit = (node: RegressorTreeNode): number => {
			if (typeof node.samples !== 'number' || typeof node.impurity !== 'number')
				throw new Error(
					'This DecisionTreeRegressor state lacks node statistics (it was saved before they were recorded). Refit the model to use costComplexityPruningPath().'
				);
			const index = nodes.length;
			nodes.push(node);
			table.push({
				left: -1,
				right: -1,
				weight: node.samples,
				impurity: node.impurity,
				payload: index
			});
			if (isInternal(node)) {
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
	 * const { model: tree } = await createTrainingClient().train({ algorithm: 'decision-tree-regressor', data }).result;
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
		const count = (node: RegressorTreeNode, depth: number): void => {
			this.nodes++;
			this.depth = Math.max(this.depth, depth);
			if (isInternal(node)) {
				count(node.left!, depth + 1);
				count(node.right!, depth + 1);
			}
		};
		count(this.root!, 0);
	}

	private buildTree(
		X: NDArrayCore,
		y: NDArrayCore,
		mask: NDArrayCore,
		currentDepth: number,
		frontier?: BestFirstFrontier<PendingRegressorSplit>,
		rootWeight?: number
	): RegressorTreeNode {
		this.nodes++;
		if (currentDepth > this.depth) {
			this.depth = currentDepth;
		}

		const nSamples = Number(np.sum(mask));
		const y_node = np.compress(mask, y, 0);
		const impurity = regressorNodeImpurity(y_node.tolist() as number[], this.criterion);
		const meanValue = Number(np.mean(y_node));
		const leafValue =
			this.criterion === 'absolute_error' ? median(y_node.tolist() as number[]) : meanValue;

		const depthReached = this.maxDepth !== null && currentDepth >= this.maxDepth;
		const tooFewSamples = nSamples < this.resolvedMinSplit;
		const zeroVariance = Number(np.min(y_node)) === Number(np.max(y_node));

		if (depthReached || tooFewSamples || zeroVariance) {
			return {
				isLeaf: true,
				samples: nSamples,
				impurity,
				prediction: leafValue
			};
		}

		const split = this.findBestSplit(X, y_node, mask);
		if (!split || split.varianceReduction < this.minImpurityDecrease) {
			return {
				isLeaf: true,
				samples: nSamples,
				impurity,
				prediction: leafValue
			};
		}

		if (frontier) {
			const node: RegressorTreeNode = {
				isLeaf: true,
				samples: nSamples,
				impurity,
				prediction: leafValue
			};
			frontier.push({
				priority: (nSamples / rootWeight!) * split.varianceReduction,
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
			impurity,
			featureIndex: split.featureIndex,
			...(split.leftCategories
				? { leftCategories: split.leftCategories }
				: { threshold: split.threshold }),
			prediction: leafValue,
			left: leftChild,
			right: rightChild
		};
	}

	private findBestSplit(X: NDArrayCore, y_node: NDArrayCore, mask: NDArrayCore) {
		let bestVarianceReduction = -1;
		let bestSplit: {
			featureIndex: number;
			threshold: number;
			leftCategories?: number[];
			varianceReduction: number;
		} | null = null;

		const nSamples = Number(np.sum(mask));
		const parentTargets = y_node.tolist() as number[];
		const parentImpurity = this.impurity(parentTargets);
		const targets = y_node.tolist() as number[];

		for (let featureIndex = 0; featureIndex < this.nFeatures; featureIndex++) {
			const col_full = X.slice(':', String(featureIndex));
			const col_node = np.compress(mask, col_full, 0);
			const values = col_node.tolist() as number[];
			if (this.resolvedCategoricalFeatures.includes(featureIndex)) {
				const table = buildRegressorLevelTable(values, targets);
				for (const candidate of enumerateCategoricalCandidates(table, 'ordered', 0)) {
					const codes = leftCodeSet(table, candidate);
					const leftTargets: number[] = [],
						rightTargets: number[] = [];
					for (let i = 0; i < values.length; i++)
						(routeCategorical(values[i]!, codes) ? leftTargets : rightTargets).push(
							targets[i]!
						);
					if (
						leftTargets.length < this.resolvedMinLeaf ||
						rightTargets.length < this.resolvedMinLeaf
					)
						continue;
					const weightedImpurity =
						(leftTargets.length / nSamples) * this.impurity(leftTargets) +
						(rightTargets.length / nSamples) * this.impurity(rightTargets);
					const gain = parentImpurity - weightedImpurity;
					if (gain > bestVarianceReduction) {
						bestVarianceReduction = gain;
						bestSplit = {
							featureIndex,
							threshold: Number.NaN,
							leftCategories: Array.from(codes),
							varianceReduction: gain
						};
					}
				}
				continue;
			}
			const ordered = values
				.map((value, index) => ({ value, target: targets[index]!, index }))
				.sort((left, right) => left.value - right.value || left.index - right.index);
			let leftCount = 0;

			for (let index = 0; index < ordered.length - 1; index++) {
				const item = ordered[index]!;
				leftCount += 1;
				const next = ordered[index + 1]!;
				const rightCount = nSamples - leftCount;
				if (
					item.value === next.value ||
					leftCount < this.resolvedMinLeaf ||
					rightCount < this.resolvedMinLeaf
				)
					continue;
				const leftTargets = ordered.slice(0, leftCount).map(({ target }) => target);
				const rightTargets = ordered.slice(leftCount).map(({ target }) => target);
				const weightedImpurity =
					(leftCount / nSamples) * this.impurity(leftTargets) +
					(rightCount / nSamples) * this.impurity(rightTargets);
				const varianceReduction = parentImpurity - weightedImpurity;
				if (varianceReduction > bestVarianceReduction) {
					bestVarianceReduction = varianceReduction;
					bestSplit = {
						featureIndex,
						threshold: item.value / 2 + next.value / 2,
						varianceReduction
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

	private impurity(targets: readonly number[]): number {
		if (targets.length === 0) return 0;
		if (this.criterion === 'absolute_error') {
			const center = median(targets);
			return (
				targets.reduce((total, target) => total + Math.abs(target - center), 0) /
				targets.length
			);
		}
		const mean = targets.reduce((total, target) => total + target, 0) / targets.length;
		if (this.criterion === 'poisson') {
			if (mean === 0) return 0;
			return (
				(2 *
					targets.reduce((total, target) => {
						const term = target === 0 ? 0 : target * Math.log(target / mean);
						return total + term - target + mean;
					}, 0)) /
				targets.length
			);
		}
		return targets.reduce((total, target) => total + (target - mean) ** 2, 0) / targets.length;
	}
}

function median(values: readonly number[]): number {
	const ordered = [...values].sort((left, right) => left - right);
	const middle = Math.floor(ordered.length / 2);
	return ordered.length % 2 === 0
		? (ordered[middle - 1]! + ordered[middle]!) / 2
		: ordered[middle]!;
}
