import type { TabularOutputColumn } from './tabular-preprocessing';
import { array, reshape } from 'numpy-ts/core';
import type { NumericTensor } from '../types';
import { createAbortError, TrainingError } from './errors';
import type { FittedTabularPreprocessor, TabularColumn } from './tabular-preprocessing';

/**
 * Transformed feature matrices handed to an `onModel` hook when the run uses `preprocessing`.
 * Both are owned `float64`, C-contiguous tensors that the library disposes once the hook settles.
 */
export interface FittedModelPreprocessingContext {
	/** Encoded feature names, in column order of both matrices. */
	readonly featureNamesOut: readonly string[];
	/** Source-column mapping aligned with featureNamesOut. */
	readonly outputColumns: readonly TabularOutputColumn[];
	/** Owned tensor of shape `[trainingIndices.length, featureNamesOut.length]`. */
	readonly trainingFeatures: NumericTensor;
	/** Owned tensor of shape `[validationIndices.length, featureNamesOut.length]`; absent for `'refit'`. */
	readonly validationFeatures?: NumericTensor;
}

/** What the library tells an `onModel` hook about the model it is handing over. */
export type FittedModelContext =
	| {
			readonly kind: 'fold';
			readonly foldIndex: number;
			readonly trainingIndices: Uint32Array;
			readonly validationIndices: Uint32Array;
			readonly preprocessing?: FittedModelPreprocessingContext;
	  }
	/** Produced once per run by `holdoutValidate` for its held-out fit. */
	| {
			readonly kind: 'holdout';
			readonly trainingIndices: Uint32Array;
			readonly validationIndices: Uint32Array;
			readonly preprocessing?: FittedModelPreprocessingContext;
	  }
	| {
			readonly kind: 'refit';
			readonly trainingIndices: Uint32Array;
			readonly preprocessing?: FittedModelPreprocessingContext;
	  };

/**
 * Page-side callback awaited with every fitted model a validation run produces, before the
 * model is disposed or returned.
 * @typeParam M - Hydrated model type handed to the callback.
 */
export type FittedModelHook<M> = (
	model: M,
	context: FittedModelContext
) => void | PromiseLike<void>;

/**
 * Reject a present `onModel` option that is not a function.
 *
 * @param hook - Value of the caller's `onModel` option.
 * @returns Nothing when the hook is absent or callable.
 * @throws {TrainingError} With `invalid-request` for any other value.
 * @example
 * ```ts
 * assertFittedModelHook(options.onModel);
 * ```
 * @internal
 */
export function assertFittedModelHook(hook: unknown): void {
	if (hook !== undefined && typeof hook !== 'function')
		throw new TrainingError('invalid-request', 'onModel must be a function.');
}

/**
 * Wrap a freshly allocated matrix as the library-owned tensor `transform` returns.
 *
 * @param values - Row-major values; the tensor takes ownership of this buffer.
 * @param rows - Number of rows.
 * @param width - Number of columns.
 * @returns An owned float64 tensor of shape `[rows, width]`.
 * @throws This helper does not throw for consistent dimensions.
 * @example
 * ```ts
 * const tensor = hookTensor(new Float64Array(6), 2, 3);
 * ```
 * @internal
 */
function hookTensor(values: Float64Array, rows: number, width: number): NumericTensor {
	return reshape(array(values as unknown as number[]), [rows, width]) as unknown as NumericTensor;
}

/**
 * Build the preprocessing context of one hook call from the model's frozen transformer.
 *
 * @param preprocessor - The fitted, frozen transformer of the model being handed over.
 * @param columns - Transport columns that give the meaning of the raw categorical codes.
 * @param trainingCodes - Raw coded training rows, row-major in source column order.
 * @param trainingRows - Number of training rows in `trainingCodes`.
 * @param validationFeatures - Transformed validation buffer computed for scoring; copied, never
 * shared, and omitted for a refit.
 * @param label - Location added to transform errors, for example `outer fold 2`.
 * @returns Context with owned tensors that the caller must pass to {@link invokeFittedModelHook}.
 * @throws {TrainingError} If the frozen transform fails on the training rows.
 * @example
 * ```ts
 * const preprocessing = buildHookPreprocessing(preprocessor, columns, codes, rows, scored, 'fold 0');
 * ```
 * @internal
 */
export function buildHookPreprocessing(
	preprocessor: FittedTabularPreprocessor,
	columns: readonly TabularColumn[],
	trainingCodes: Float64Array,
	trainingRows: number,
	validationFeatures: Float64Array | undefined,
	label: string
): FittedModelPreprocessingContext {
	const width = preprocessor.featureNamesOut.length;
	const encoded = new Float64Array(trainingRows * width);
	preprocessor.transformCoded(trainingCodes, trainingRows, columns, encoded, label);
	return {
		featureNamesOut: preprocessor.featureNamesOut,
		outputColumns: preprocessor.outputColumns,
		trainingFeatures: hookTensor(encoded, trainingRows, width),
		...(validationFeatures
			? {
					validationFeatures: hookTensor(
						Float64Array.from(validationFeatures),
						width === 0 ? 0 : validationFeatures.length / width,
						width
					)
				}
			: {})
	};
}

/**
 * Await a caller's `onModel` hook with the model and context, race it against cancellation and
 * own the disposal of the context's feature tensors.
 *
 * The tensors are disposed exactly once: when the hook settles (fulfils, rejects, returns or
 * throws), or at the moment the run stops waiting because the signal aborted. A late rejection of
 * an abandoned hook is swallowed. The caller still owns the model.
 *
 * @param hook - The caller's callback, or `undefined` to do nothing besides disposing the context.
 * @param model - Hydrated model handed to the callback.
 * @param context - Indices and optional transformed matrices.
 * @param signal - Run cancellation signal.
 * @returns A promise that settles when the hook has settled, or rejects with the run's abort error.
 * @throws {TrainingError} With `callback-failed` when the hook throws or rejects, with the
 * original value as `cause`; an `AbortError` when the signal aborts first.
 * @example
 * ```ts
 * await invokeFittedModelHook(options.onModel, model, { kind: 'refit', trainingIndices }, signal);
 * ```
 * @internal
 */
export async function invokeFittedModelHook<M>(
	hook: FittedModelHook<M> | undefined,
	model: M,
	context: FittedModelContext,
	signal: AbortSignal | undefined
): Promise<void> {
	const tensors = [
		context.preprocessing?.trainingFeatures,
		context.preprocessing?.validationFeatures
	];
	let disposed = false;
	const disposeTensors = (): void => {
		if (disposed) return;
		disposed = true;
		for (const tensor of tensors) tensor?.dispose();
	};
	if (!hook) {
		disposeTensors();
		return;
	}
	if (signal?.aborted) {
		disposeTensors();
		throw createAbortError();
	}
	const failure = (value: unknown): TrainingError =>
		new TrainingError(
			'callback-failed',
			`onModel hook failed: ${value instanceof Error ? value.message : String(value)}`,
			{ cause: value }
		);
	let returned: void | PromiseLike<void>;
	try {
		returned = hook(model, context);
	} catch (error) {
		disposeTensors();
		if (signal?.aborted) throw createAbortError();
		throw failure(error);
	}
	if (
		returned === undefined ||
		returned === null ||
		typeof (returned as PromiseLike<void>).then !== 'function'
	) {
		disposeTensors();
		return;
	}
	const pending = Promise.resolve(returned).then(
		() => {
			disposeTensors();
		},
		(error: unknown) => {
			disposeTensors();
			throw error;
		}
	);
	let onAbort: (() => void) | undefined;
	const aborted = new Promise<never>((_, reject) => {
		if (!signal) return;
		onAbort = () => {
			// The run stops waiting: release the tensors with the model and ignore the hook's fate.
			disposeTensors();
			pending.catch(() => undefined);
			reject(createAbortError());
		};
		signal.addEventListener('abort', onAbort, { once: true });
	});
	aborted.catch(() => undefined);
	try {
		await Promise.race([pending, aborted]);
	} catch (error) {
		if (error instanceof Error && error.name === 'AbortError' && signal?.aborted) throw error;
		throw failure(error);
	} finally {
		if (signal && onAbort) signal.removeEventListener('abort', onAbort);
	}
}
