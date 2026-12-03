import type { TrainingErrorCode, TrainingFailure } from './types';

/** Error rejected by a failed training result promise. */
export class TrainingError extends Error {
	/** Stable error category. */
	readonly code: TrainingErrorCode;

	/**
	 * Create a typed training failure.
	 *
	 * @param code - Stable machine-readable category.
	 * @param message - Human-readable failure description.
	 * @param options - Optional `cause`, forwarded to `Error`.
	 * @returns A typed error instance.
	 * @throws This constructor does not throw.
	 * @example
	 * ```ts
	 * throw new TrainingError('invalid-request', 'sampleCount must be positive.');
	 * ```
	 */
	constructor(code: TrainingErrorCode, message: string, options?: { readonly cause?: unknown }) {
		super(message, options);
		this.name = 'TrainingError';
		this.code = code;
	}

	/**
	 * Convert this error into event-safe failure data.
	 *
	 * @returns Serializable failure details.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * const failure = error.toFailure();
	 * ```
	 */
	toFailure(): TrainingFailure {
		return { code: this.code, message: this.message, retriable: false };
	}
}

/**
 * Create a standards-shaped cancellation error.
 *
 * @returns A DOM exception named `AbortError`.
 * @throws This function does not throw.
 * @example
 * ```ts
 * throw createAbortError();
 * ```
 */
export function createAbortError(): DOMException {
	return new DOMException('The training run was cancelled.', 'AbortError');
}
