import { array, reshape, type NDArrayCore } from 'numpy-ts/core';
import type { PolynomialRegressionOptions } from './polynomial-regression';

/**
 * Expand a feature matrix into polynomial basis columns.
 *
 * @param X - Input matrix with shape `[nSamples, nFeatures]`.
 * @param options - Polynomial degree and interaction/bias settings.
 * @returns Expanded feature matrix in deterministic degree and feature order.
 * @throws {Error} If the degree is not an integer greater than or equal to one.
 * @example
 * ```ts
 * const expanded = expandPolynomialFeatures(array([[2], [3]]), { degree: 2 });
 * ```
 * @internal
 */
export function expandPolynomialFeatures(
	X: NDArrayCore,
	options: Pick<PolynomialRegressionOptions, 'degree' | 'interactionOnly' | 'includeBias'> = {}
): NDArrayCore {
	const degree = options.degree ?? 2;
	if (!Number.isInteger(degree) || degree < 1)
		throw new Error('degree must be an integer greater than or equal to 1.');
	const nSamples = X.shape[0]!;
	const nFeatures = X.shape[1]!;
	const combinations = getPolynomialCombinations(
		nFeatures,
		degree,
		options.interactionOnly ?? false,
		options.includeBias ?? false
	);
	const result = new Float64Array(nSamples * combinations.length);
	for (let i = 0; i < nSamples; i += 1) {
		for (let column = 0; column < combinations.length; column += 1) {
			const combo = combinations[column]!;
			let product = 1;
			for (const featureIndex of combo) product *= Number(X.get([i, featureIndex]));
			result[i * combinations.length + column] = product;
		}
	}
	const flat = array(result);
	try {
		return reshape(flat, [nSamples, combinations.length]) as NDArrayCore;
	} finally {
		flat.dispose();
	}
}

function getPolynomialCombinations(
	nFeatures: number,
	degree: number,
	interactionOnly: boolean,
	includeBias: boolean
): number[][] {
	const combos: number[][] = [];
	if (includeBias) combos.push([]);
	for (let currentDegree = 1; currentDegree <= degree; currentDegree += 1)
		generateCombos(0, currentDegree, []);
	return combos;

	function generateCombos(
		startIdx: number,
		remainingDegree: number,
		currentCombo: number[]
	): void {
		if (remainingDegree === 0) {
			combos.push([...currentCombo]);
			return;
		}
		for (let feature = startIdx; feature < nFeatures; feature += 1) {
			currentCombo.push(feature);
			generateCombos(
				interactionOnly ? feature + 1 : feature,
				remainingDegree - 1,
				currentCombo
			);
			currentCombo.pop();
		}
	}
}
