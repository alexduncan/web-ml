import { resolveDatasetDiagnosticsRequest } from './dataset-diagnostics-kernel';
import { runDatasetDiagnostics } from './training-client';
import type {
	DatasetDiagnostics,
	DatasetDiagnosticsOptions,
	DatasetDiagnosticsRequest
} from './dataset-diagnostics-types';

/** Analyse a dataset before fitting, using the same worker lock as training.
 * @param request - Dataset and optional analysis settings.
 * @param options - Optional cancellation signal.
 * @returns The dataset summaries, analysis and findings.
 * @throws {TrainingError} If the request, input, or worker environment is invalid.
 * @example
 * ```ts
 * const report = await diagnoseDataset({ data: provider });
 * console.log(report.dimensionality.encodedColumnCount);
 * ```
 */
export async function diagnoseDataset(
	request: DatasetDiagnosticsRequest,
	options: DatasetDiagnosticsOptions = {}
): Promise<DatasetDiagnostics> {
	resolveDatasetDiagnosticsRequest(request);
	return runDatasetDiagnostics(request, options);
}
