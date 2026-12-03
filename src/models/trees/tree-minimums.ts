import type { BaseTreeOptions } from './types';

/** @internal Resolve minimum row counts independently for each fit. */
export function resolveTreeMinimums(
	options: Pick<BaseTreeOptions, 'minSamplesSplit' | 'minSamplesLeaf'>,
	rows: number
): { minSamplesSplit: number; minSamplesLeaf: number } {
	const split = options.minSamplesSplit ?? 2;
	const leaf = options.minSamplesLeaf ?? 1;
	return {
		minSamplesSplit: split < 1 ? Math.max(2, Math.ceil(split * rows)) : split,
		minSamplesLeaf: leaf < 1 ? Math.ceil(leaf * rows) : leaf
	};
}

/** @internal Test the supported integer or fractional minimum domain. */
export function validTreeMinimum(value: number, minimum: number): boolean {
	return (
		Number.isFinite(value) &&
		((value > 0 && value < 1) || (Number.isInteger(value) && value >= minimum))
	);
}
