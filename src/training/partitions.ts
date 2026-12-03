import { TrainingError } from './errors';
import { firstClassBelow, holdoutQuotaBounds, isValidTestRatio } from './partition-feasibility';

/**
 * Create a deterministic xorshift32 pseudorandom generator.
 *
 * The initial state is `(Math.trunc(seed) >>> 0) || 0x9e3779b9`, so a zero seed falls back to
 * the golden-ratio constant. Every seeded partition in the package draws from this generator.
 *
 * @param seed - Finite caller-selected seed.
 * @returns A generator producing values in `[0, 1)`.
 * @throws This helper does not throw for finite seeds.
 * @example
 * ```ts
 * const random = createRandom(7);
 * const first = random();
 * ```
 * @internal
 */
export function createRandom(seed: number): () => number {
	let state = Math.trunc(seed) >>> 0 || 0x9e3779b9;
	return () => {
		state ^= state << 13;
		state ^= state >>> 17;
		state ^= state << 5;
		return (state >>> 0) / 0x1_0000_0000;
	};
}

/**
 * Shuffle an index group in place with a descending Fisher-Yates pass.
 *
 * @param values - Row indices to reorder.
 * @param random - Seeded source returning values in `[0, 1)`.
 * @returns Nothing; the input index group is shuffled in place.
 * @throws This helper does not throw for a valid random source.
 * @example
 * ```ts
 * shuffle(indices, createRandom(9));
 * ```
 * @internal
 */
export function shuffle(values: number[], random: () => number): void {
	for (let index = values.length - 1; index > 0; index -= 1) {
		const other = Math.floor(random() * (index + 1));
		[values[index], values[other]] = [values[other]!, values[index]!];
	}
}

/** Options for {@link stratifiedTrainTestSplit}. */
export interface StratifiedTrainTestSplitOptions {
	/** Fraction of rows reserved for the test side, in the open interval (0, 1). */
	readonly testRatio: number;
	/** Finite seed for the deterministic shuffle. Default: `0`. */
	readonly randomState?: number;
}

/** Disjoint ascending row indices produced by {@link stratifiedTrainTestSplit}. */
export interface StratifiedTrainTestSplit {
	/** Source rows used for fitting, in ascending order. */
	readonly trainIndices: Uint32Array;
	/** Source rows held out for testing, in ascending order. */
	readonly testIndices: Uint32Array;
}

function invalid(message: string): never {
	throw new TrainingError('invalid-request', message);
}

/**
 * Split encoded class targets into a seeded, stratified train and test partition.
 *
 * `targets[i]` is the encoded class of source row `i`, a non-negative safe integer. Only the codes
 * that occur are grouped. For test ratio `r` and a class of `n` rows, the test quota is bounded
 * below by `floor(r * n)` and above by `ceil(r * n)`, each clamped to `[1, n - 1]` so that both
 * sides keep at least one row of every class. The required test total is `Math.round(r * N)`.
 * The slots between the lower bounds and that total go to classes with room, one each, by
 * decreasing fractional remainder (ties by ascending code). Each class's test rows are taken from
 * the start of its seeded shuffle. Groups are visited in ascending code order with one
 * xorshift32 stream, so equal inputs always give byte-identical results.
 *
 * @param targets - Encoded class of each source row; never mutated.
 * @param options - Test ratio and optional seed.
 * @returns Freshly owned ascending train and test indices that cover every row exactly once.
 * @throws {TrainingError} With `invalid-request` for empty input, a code that is not a
 * non-negative safe integer, a class with a single row, a ratio outside the finite open interval
 * (0, 1), a non-finite seed, more rows than a `Uint32Array` index can address, or a ratio whose
 * required test total lies outside what the per-class bounds allow.
 * @example
 * ```ts
 * import { stratifiedTrainTestSplit } from 'web-ml'
 *
 * const targets = Float64Array.from([0, 0, 0, 0, 1, 1, 1, 1])
 * const { trainIndices, testIndices } = stratifiedTrainTestSplit(targets, {
 *   testRatio: 0.25,
 *   randomState: 7
 * })
 * // testIndices holds one row of each class; both arrays are ascending.
 * ```
 */
export function stratifiedTrainTestSplit(
	targets: Float64Array,
	options: StratifiedTrainTestSplitOptions
): StratifiedTrainTestSplit {
	if (!(targets instanceof Float64Array)) invalid('targets must be a Float64Array.');
	if (targets.length === 0) invalid('targets must not be empty.');
	if (targets.length > 0xffff_ffff) invalid('Row indices must be representable as Uint32.');
	if (!options || typeof options !== 'object') invalid('Split options are required.');
	const ratio = options.testRatio;
	if (!isValidTestRatio(ratio))
		invalid('testRatio must be a finite number in the open interval (0, 1).');
	const seed = options.randomState ?? 0;
	if (typeof seed !== 'number' || !Number.isFinite(seed)) invalid('randomState must be finite.');
	const groups = new Map<number, number[]>();
	for (let row = 0; row < targets.length; row += 1) {
		const code = targets[row]!;
		if (!Number.isSafeInteger(code) || code < 0)
			invalid('targets must contain non-negative safe integer class codes.');
		const group = groups.get(code);
		if (group) group.push(row);
		else groups.set(code, [row]);
	}
	const codes = [...groups.keys()].sort((left, right) => left - right);
	const classes = codes.map((code) => ({ classIndex: code, count: groups.get(code)!.length }));
	const single = firstClassBelow(classes, 2);
	if (single !== undefined)
		invalid(`Class ${single} has a single row, so it cannot appear on both sides of a split.`);
	const { lower, upper, lowerTotal, upperTotal, required } = holdoutQuotaBounds(
		classes,
		ratio,
		targets.length
	);
	if (required < lowerTotal || required > upperTotal)
		invalid(
			`testRatio ${ratio} needs ${required} test rows, but per-class bounds allow only ${lowerTotal} to ${upperTotal}.`
		);
	const quota = Array.from(lower);
	let remaining = required - lowerTotal;
	const candidates = classes
		.map((_, index) => index)
		.filter((index) => upper[index]! > lower[index]!)
		.map((index) => {
			const scaled = ratio * classes[index]!.count;
			return { index, remainder: scaled - Math.floor(scaled) };
		})
		.sort((left, right) => right.remainder - left.remainder || left.index - right.index);
	for (const { index } of candidates) {
		if (remaining === 0) break;
		quota[index] = quota[index]! + 1;
		remaining -= 1;
	}
	const random = createRandom(seed);
	const isTest = new Uint8Array(targets.length);
	let testCount = 0;
	for (let index = 0; index < codes.length; index += 1) {
		const group = groups.get(codes[index]!)!;
		shuffle(group, random);
		const count = quota[index]!;
		for (let index = 0; index < count; index += 1) isTest[group[index]!] = 1;
		testCount += count;
	}
	const trainIndices = new Uint32Array(targets.length - testCount);
	const testIndices = new Uint32Array(testCount);
	let train = 0;
	let test = 0;
	for (let row = 0; row < targets.length; row += 1)
		if (isTest[row]) testIndices[test++] = row;
		else trainIndices[train++] = row;
	return { trainIndices, testIndices };
}
