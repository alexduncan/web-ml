/** Shared per-level statistics for native categorical tree splits. */
export interface CategoricalLevelTable {
	readonly codes: Uint32Array;
	readonly rowCounts: Uint32Array;
	readonly classCounts?: Float64Array;
	readonly weightedClassCounts?: Float64Array;
	readonly targetSums?: Float64Array;
	readonly targetSquareSums?: Float64Array;
	readonly targetYLogYSums?: Float64Array;
}

export const CATEGORY_BITSET_WORDS = 8;

export function validateCategoricalCodes(values: ArrayLike<number>, column: number): void {
	for (let i = 0; i < values.length; i++) {
		const code = values[i]!;
		if (!Number.isInteger(code) || code < 0 || code > 255)
			throw new Error(`Invalid categorical code in input column ${column}.`);
	}
}

function levelLayout(values: ArrayLike<number>): {
	codes: Uint32Array;
	positions: Int16Array;
	rowCounts: Uint32Array;
} {
	const present = new Uint8Array(256);
	for (let i = 0; i < values.length; i++) present[values[i]!] = 1;
	const codes = Uint32Array.from(
		Array.from(present, (value, code) => (value ? code : -1)).filter((code) => code >= 0)
	);
	const positions = new Int16Array(256).fill(-1);
	for (let i = 0; i < codes.length; i++) positions[codes[i]!] = i;
	return { codes, positions, rowCounts: new Uint32Array(codes.length) };
}

export function buildClassifierLevelTable(
	values: ArrayLike<number>,
	classIndices: ArrayLike<number>,
	classWeights: ArrayLike<number>,
	classCount: number
): CategoricalLevelTable {
	const { codes, positions, rowCounts } = levelLayout(values);
	const classCounts = new Float64Array(codes.length * classCount);
	for (let i = 0; i < values.length; i++) {
		const level = positions[values[i]!]!;
		rowCounts[level]!++;
		classCounts[level * classCount + classIndices[i]!]!++;
	}
	const weightedClassCounts = new Float64Array(classCounts.length);
	for (let i = 0; i < classCounts.length; i++)
		weightedClassCounts[i]! = classCounts[i]! * classWeights[i % classCount]!;
	return { codes, rowCounts, classCounts, weightedClassCounts };
}

export function buildRegressorLevelTable(
	values: ArrayLike<number>,
	targets: ArrayLike<number>
): CategoricalLevelTable {
	const { codes, positions, rowCounts } = levelLayout(values);
	const targetSums = new Float64Array(codes.length);
	const targetSquareSums = new Float64Array(codes.length);
	const targetYLogYSums = new Float64Array(codes.length);
	for (let i = 0; i < values.length; i++) {
		const level = positions[values[i]!]!,
			target = targets[i]!;
		rowCounts[level]!++;
		targetSums[level]! += target;
		targetSquareSums[level]! += target * target;
		if (target > 0) targetYLogYSums[level]! += target * Math.log(target);
	}
	return { codes, rowCounts, targetSums, targetSquareSums, targetYLogYSums };
}

export function* enumerateCategoricalCandidates(
	table: CategoricalLevelTable,
	mode: 'ordered' | 'exhaustive' | 'one-vs-rest',
	classCount: number
): Iterable<Uint8Array> {
	const count = table.codes.length;
	if (count < 2) return;
	if (mode === 'exhaustive') {
		for (let bits = 0; bits < (1 << (count - 1)) - 1; bits++) {
			const mask = new Uint8Array(count);
			mask[0]! = 1;
			for (let i = 1; i < count; i++) mask[i]! = (bits >>> (i - 1)) & 1;
			yield mask;
		}
		return;
	}
	const classes = mode === 'one-vs-rest' ? classCount : 1;
	for (let c = 0; c < classes; c++) {
		const order = Array.from({ length: count }, (_, i) => i);
		const score = (i: number): number => {
			if (table.weightedClassCounts) {
				let total = 0;
				for (let k = 0; k < classCount; k++)
					total += table.weightedClassCounts[i * classCount + k]!;
				return (
					table.weightedClassCounts[i * classCount + (mode === 'ordered' ? 1 : c)]! /
					total
				);
			}
			return table.targetSums![i]! / table.rowCounts[i]!;
		};
		order.sort((a, b) => score(a) - score(b) || table.codes[a]! - table.codes[b]!);
		const mask = new Uint8Array(count);
		for (let i = 0; i < count - 1; i++) {
			mask[order[i]!] = 1;
			yield mask.slice();
		}
	}
}

export function leftChildClassCounts(
	table: CategoricalLevelTable,
	leftMask: Uint8Array,
	classCount: number
): Float64Array {
	const counts = new Float64Array(classCount);
	for (let i = 0; i < table.codes.length; i++)
		if (leftMask[i]!)
			for (let k = 0; k < classCount; k++)
				counts[k]! += table.classCounts![i * classCount + k]!;
	return counts;
}

export function classCountSums(counts: ArrayLike<number>): {
	total: number;
	sumSquares: number;
	entropyTerms: number;
} {
	let total = 0,
		sumSquares = 0,
		entropyTerms = 0;
	for (let i = 0; i < counts.length; i++) {
		const value = counts[i]!;
		total += value;
		sumSquares += value * value;
		if (value !== 0) entropyTerms += value * Math.log2(value);
	}
	return { total, sumSquares, entropyTerms };
}

export function leftChildRegressionSums(
	table: CategoricalLevelTable,
	leftMask: Uint8Array
): { count: number; sum: number; squareSum: number; yLogYSum: number } {
	let count = 0,
		sum = 0,
		squareSum = 0,
		yLogYSum = 0;
	for (let i = 0; i < table.codes.length; i++)
		if (leftMask[i]!) {
			count += table.rowCounts[i]!;
			sum += table.targetSums![i]!;
			squareSum += table.targetSquareSums![i]!;
			yLogYSum += table.targetYLogYSums![i]!;
		}
	return { count, sum, squareSum, yLogYSum };
}

export function leftCodeSet(table: CategoricalLevelTable, leftMask: Uint8Array): Uint32Array {
	return Uint32Array.from(table.codes.filter((_, i) => leftMask[i]! !== 0));
}

export function encodeCategoryBitset(
	codes: ArrayLike<number>,
	out: Float64Array,
	offset: number
): void {
	const words = new Uint32Array(CATEGORY_BITSET_WORDS);
	for (let i = 0; i < codes.length; i++) words[codes[i]! >>> 5]! |= 1 << (codes[i]! & 31);
	for (let i = 0; i < words.length; i++) out[offset + i]! = words[i]!;
}

export function decodeCategoryBitset(words: ArrayLike<number>, offset: number): Uint32Array {
	const codes: number[] = [];
	for (let code = 0; code < 256; code++)
		if ((words[offset + (code >>> 5)]! >>> (code & 31)) & 1) codes.push(code);
	return Uint32Array.from(codes);
}

export function routeCategorical(value: number, leftCodes: ArrayLike<number>): boolean {
	if (!Number.isInteger(value) || value < 0 || value > 255) return false;
	for (let i = 0; i < leftCodes.length; i++) if (leftCodes[i]! === value) return true;
	return false;
}

/** Simple two-pass reference for comparing categorical candidates in tests. */
export function referenceCategoricalGain(
	table: CategoricalLevelTable,
	mask: Uint8Array,
	classCount: number,
	criterion: 'gini' | 'entropy' | 'squared_error',
	values?: ArrayLike<number>,
	targets?: ArrayLike<number>
): number {
	if (classCount > 0) {
		const left = leftChildClassCounts(table, mask, classCount);
		const right = new Float64Array(classCount);
		for (let i = 0; i < table.codes.length; i++)
			if (!mask[i]!)
				for (let k = 0; k < classCount; k++)
					right[k]! += table.classCounts![i * classCount + k]!;
		const impurity = (counts: Float64Array): number => {
			const { total, sumSquares, entropyTerms } = classCountSums(counts);
			return total === 0
				? 0
				: criterion === 'gini'
					? 1 - sumSquares / (total * total)
					: Math.log2(total) - entropyTerms / total;
		};
		const parent = Float64Array.from(left, (v, k) => v + right[k]!);
		const l = classCountSums(left).total,
			r = classCountSums(right).total;
		return impurity(parent) - (l * impurity(left) + r * impurity(right)) / (l + r);
	}
	const leftCodes = leftCodeSet(table, mask);
	const variance = (side: boolean | null): { n: number; variance: number } => {
		let n = 0,
			sum = 0;
		for (let i = 0; i < targets!.length; i++)
			if (side === null || routeCategorical(values![i]!, leftCodes) === side) {
				n++;
				sum += targets![i]!;
			}
		const mean = sum / n;
		let squares = 0;
		for (let i = 0; i < targets!.length; i++)
			if (side === null || routeCategorical(values![i]!, leftCodes) === side)
				squares += (targets![i]! - mean) ** 2;
		return { n, variance: n ? squares / n : 0 };
	};
	const p = variance(null),
		l = variance(true),
		r = variance(false);
	return p.variance - (l.n * l.variance + r.n * r.variance) / p.n;
}
