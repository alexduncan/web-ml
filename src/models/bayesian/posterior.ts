import { empty } from 'numpy-ts/core';
import type { NumericTensor } from '../../types';

/** Take exact logarithms of class priors, with uniform weights for legacy all-zero state. @internal */
export function logClassPriors(priors: ArrayLike<number>): Float64Array {
	let hasPositive = false;
	const logPriors = Float64Array.from(priors, (prior) => {
		hasPositive ||= prior > 0;
		return Math.log(prior);
	});
	return hasPositive ? logPriors : logPriors.fill(0);
}

function bestIndex(scores: ArrayLike<number>): number {
	let best = -1;
	let maximum = -Infinity;
	for (let c = 0; c < scores.length; c++) {
		const score = scores[c]!;
		if (score > maximum) {
			maximum = score;
			best = c;
		}
	}
	return best;
}

/** Whether no class has a joint score above negative infinity. @internal */
export function isUnsupportedLogRow(scores: ArrayLike<number>): boolean {
	return bestIndex(scores) < 0;
}

function writeNormalised(scores: ArrayLike<number>, maximum: number, out: Float64Array): void {
	if (maximum === Infinity) {
		let count = 0;
		for (let c = 0; c < scores.length; c++) if (scores[c] === Infinity) count++;
		const logMass = 0 - Math.log(count);
		for (let c = 0; c < scores.length; c++)
			out[c] = scores[c] === Infinity ? logMass : -Infinity;
		return;
	}
	let sum = 0;
	let roundingError = 0;
	for (let c = 0; c < scores.length; c++) {
		const score = scores[c]!;
		const shifted = Number.isNaN(score) ? -Infinity : score - maximum;
		out[c] = shifted;
		// Carry rounding error forward so small terms still contribute after a dominant one.
		const term = Math.exp(shifted) - roundingError;
		const nextSum = sum + term;
		roundingError = nextSum - sum - term;
		sum = nextSum;
	}
	// Subtract the max before the log sum so large scores retain the normalising correction.
	const logSum = Math.log(sum);
	for (let c = 0; c < scores.length; c++) out[c] = out[c]! - logSum;
}

/** Normalise log priors in class order, using uniform probabilities for all-impossible state. @internal */
export function normaliseLogPriors(logPrior: ArrayLike<number>): Float64Array {
	const out = new Float64Array(logPrior.length);
	const best = bestIndex(logPrior);
	if (best < 0) return out.fill(Math.log(1 / logPrior.length));
	writeNormalised(logPrior, logPrior[best]!, out);
	return out;
}

/** Write one row of log posteriors and return whether prior fallback was used. @internal */
export function logPosteriorRow(
	scores: ArrayLike<number>,
	logPrior: ArrayLike<number>,
	out: Float64Array
): boolean {
	const best = bestIndex(scores);
	if (best < 0) {
		out.set(normaliseLogPriors(logPrior));
		return true;
	}
	writeNormalised(scores, scores[best]!, out);
	return false;
}

/** Select the first maximum joint score or, for an unsupported row, log prior. @internal */
export function predictedClassIndex(
	scores: ArrayLike<number>,
	logPrior: ArrayLike<number>
): number {
	const best = bestIndex(scores);
	return best < 0 ? Math.max(0, bestIndex(logPrior)) : best;
}

/** Preserve an impossible prior when a feature term has no defined sum with it. @internal */
export function featureTermWithLogPrior(term: number, logPrior: number): number {
	return logPrior === -Infinity && (Number.isNaN(term) || term === Infinity) ? 0 : term;
}

/** Compute log posteriors into an owned tensor in row-major class order. @internal */
export function logPosteriorTensor(
	rowCount: number,
	logPrior: ArrayLike<number>,
	scoreRow: (row: number) => ArrayLike<number>
): NumericTensor {
	const classCount = logPrior.length;
	const tensor = empty([rowCount, classCount], 'float64');
	const output = tensor.data as Float64Array;
	const rowOutput = new Float64Array(classCount);
	for (let i = 0; i < rowCount; i++) {
		logPosteriorRow(scoreRow(i), logPrior, rowOutput);
		output.set(rowOutput, i * classCount);
	}
	return tensor;
}

/** Convert an owned tensor of log posteriors to probabilities in place. @internal */
export function exponentiateLogPosteriors(logProba: NumericTensor): NumericTensor {
	for (let i = 0; i < logProba.size; i++) logProba.iset(i, Math.exp(Number(logProba.iget(i))));
	return logProba;
}

/** Decode a log-probability row from structured clone or JSON text. @internal */
export function decodeLogProbabilityRow(value: unknown, model: string, field: string): number[] {
	const message = `${model} state field ${field} must contain numbers`;
	if (!Array.isArray(value)) throw new Error(message);
	return Array.from(value as readonly unknown[], (entry) => {
		if (entry === null) return -Infinity;
		if (typeof entry !== 'number') throw new Error(message);
		return entry;
	});
}
