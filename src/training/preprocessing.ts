/** A stateless record fill applied before packing; it never learns from records.
 * Use request-level `preprocessing` for fitted imputation and encoding.
 */
export interface ImputeStep {
	readonly type: 'impute';
	readonly column: string;
	readonly strategy: 'constant';
	readonly fillValue: number;
}

/** The supported provider-level preprocessing operation. */
export type PreprocessingStep = ImputeStep;
