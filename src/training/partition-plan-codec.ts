import { TrainingError } from './errors';
import { validatePartitionPlan, type PartitionPlan } from './partition-plan';

const ENCODING = 'base64-u32le';
const BYTE_CHUNK = 12_288; // A multiple of both 3 and 4.
const BASE64_CHUNK = (BYTE_CHUNK / 3) * 4;
const LITTLE_ENDIAN = new Uint8Array(Uint32Array.of(1).buffer)[0] === 1;
const COMMON_FIELDS = [
	'format',
	'version',
	'kind',
	'sampleCount',
	'targets',
	'provenance',
	'datasetKey',
	'partitionKey',
	'encoding'
];

function invalid(reason: string, cause?: unknown): never {
	throw new TrainingError('invalid-request', `Invalid partition plan: ${reason}`, { cause });
}

function object(value: unknown, name: string): Record<string, unknown> {
	if (!value || typeof value !== 'object' || Array.isArray(value))
		return invalid(`${name} must be an object.`);
	return value as Record<string, unknown>;
}

function checkFields(value: Record<string, unknown>, known: readonly string[], prefix = ''): void {
	for (const key of Object.keys(value))
		if (!known.includes(key)) invalid(`unknown field "${prefix}${key}".`);
}

function encodeArray(values: Uint32Array): string {
	const bytes = LITTLE_ENDIAN
		? new Uint8Array(values.buffer, values.byteOffset, values.byteLength)
		: new Uint8Array(values.byteLength);
	if (!LITTLE_ENDIAN) {
		const view = new DataView(bytes.buffer);
		for (let i = 0; i < values.length; i++) view.setUint32(i * 4, values[i]!, true);
	}
	const chunks: string[] = [];
	for (let start = 0; start < bytes.length; start += BYTE_CHUNK)
		chunks.push(btoa(String.fromCharCode(...bytes.subarray(start, start + BYTE_CHUNK))));
	return chunks.join('');
}

function decodeArray(value: unknown, name: string): Uint32Array {
	if (typeof value !== 'string' || value.length % 4 !== 0)
		return invalid(`${name} must be valid base64.`);
	const padding = value.endsWith('==') ? 2 : value.endsWith('=') ? 1 : 0;
	const byteLength = (value.length / 4) * 3 - padding;
	const bytes = new Uint8Array(byteLength);
	let offset = 0;
	for (let start = 0; start < value.length; start += BASE64_CHUNK) {
		const end = Math.min(start + BASE64_CHUNK, value.length);
		const chunk = value.slice(start, end);
		if (end < value.length && chunk.includes('='))
			return invalid(`${name} must be valid base64.`);
		let binary: string;
		try {
			binary = atob(chunk);
		} catch (error) {
			return invalid(`${name} must be valid base64.`, error);
		}
		if (btoa(binary) !== chunk) return invalid(`${name} must be valid base64.`);
		for (let i = 0; i < binary.length; i++) bytes[offset++] = binary.charCodeAt(i);
	}
	if (byteLength % 4 !== 0) return invalid(`${name} must encode whole Uint32 values.`);
	if (LITTLE_ENDIAN) return new Uint32Array(bytes.buffer);
	const view = new DataView(bytes.buffer);
	return Uint32Array.from({ length: byteLength / 4 }, (_, i) => view.getUint32(i * 4, true));
}

/**
 * Encode a partition plan as versioned JSON with little-endian assignment bytes.
 *
 * @param plan - A valid plan whose assignment arrays still match its keys.
 * @returns JSON text suitable for storing or sharing.
 * @throws {TrainingError} With `invalid-request` when the plan fails validation.
 * @example
 * ```ts
 * import { createPartitionPlan, encodePartitionPlan } from 'web-ml';
 * const plan = createPartitionPlan({
 *   kind: 'k-fold', task: 'classification', targets: Float64Array.of(0, 0, 1, 1), folds: 2
 * });
 * const json = encodePartitionPlan(plan);
 * ```
 */
export function encodePartitionPlan(plan: PartitionPlan): string {
	const snapshot = validatePartitionPlan(plan);
	const { format, version, kind, sampleCount, targets, provenance, datasetKey, partitionKey } =
		snapshot;
	const base = {
		format,
		version,
		kind,
		sampleCount,
		targets,
		provenance,
		...(datasetKey === undefined ? {} : { datasetKey }),
		partitionKey,
		encoding: ENCODING
	};
	switch (snapshot.kind) {
		case 'k-fold':
			return JSON.stringify({
				...base,
				folds: snapshot.folds,
				assignments: encodeArray(snapshot.assignments)
			});
		case 'nested':
			return JSON.stringify({
				...base,
				outerFolds: snapshot.outerFolds,
				innerFolds: snapshot.innerFolds,
				outerAssignments: encodeArray(snapshot.outerAssignments),
				innerAssignments: snapshot.innerAssignments.map(encodeArray),
				...(snapshot.refitAssignments === undefined
					? {}
					: {
							refitAssignments: encodeArray(snapshot.refitAssignments),
							refitKey: snapshot.refitKey
						})
			});
		case 'holdout':
			return JSON.stringify({
				...base,
				validationIndices: encodeArray(snapshot.validationIndices)
			});
	}
}

/**
 * Decode versioned partition-plan JSON and verify its structure and keys.
 *
 * @param text - JSON emitted by `encodePartitionPlan`.
 * @returns A frozen plan with owned assignment arrays. Treat those arrays as read-only.
 * @throws {TrainingError} With `invalid-request` when the text does not represent a valid plan.
 * @example
 * ```ts
 * import { createPartitionPlan, encodePartitionPlan, parsePartitionPlan } from 'web-ml';
 * const plan = createPartitionPlan({
 *   kind: 'holdout', targets: Float64Array.of(0, 0, 1, 1), testRatio: 0.5
 * });
 * const restored = parsePartitionPlan(encodePartitionPlan(plan));
 * ```
 */
export function parsePartitionPlan(text: string): PartitionPlan {
	let parsed: unknown;
	try {
		parsed = JSON.parse(text);
	} catch (error) {
		return invalid('malformed JSON.', error);
	}
	const record = object(parsed, 'plan');
	const { format, version, kind, targets, provenance, encoding } = record;
	if (format !== 'web-ml/partition-plan') return invalid('format must be web-ml/partition-plan.');
	if (version !== 1) return invalid('version must be 1.');
	if (encoding !== ENCODING) return invalid('encoding must be base64-u32le.');
	checkFields(object(targets, 'targets'), ['width', 'digest'], 'targets.');
	const origin = object(provenance, 'provenance');
	checkFields(
		origin,
		origin.source === 'seeded'
			? ['source', 'generator', 'randomState', 'task', 'stratification', 'testRatio']
			: ['source'],
		'provenance.'
	);
	switch (kind) {
		case 'k-fold':
			checkFields(record, [...COMMON_FIELDS, 'folds', 'assignments']);
			return validatePartitionPlan({
				...record,
				assignments: decodeArray(record.assignments, 'assignments')
			});
		case 'nested': {
			checkFields(record, [
				...COMMON_FIELDS,
				'outerFolds',
				'innerFolds',
				'outerAssignments',
				'innerAssignments',
				'refitAssignments',
				'refitKey'
			]);
			if ((record.refitAssignments === undefined) !== (record.refitKey === undefined))
				return invalid('refitAssignments and refitKey must be supplied together.');
			if (!Array.isArray(record.innerAssignments))
				return invalid('innerAssignments must be an array.');
			const outerAssignments = decodeArray(record.outerAssignments, 'outerAssignments');
			const innerAssignments = record.innerAssignments.map((array, i) =>
				decodeArray(array, `innerAssignments[${i}]`)
			);
			const refitAssignments =
				record.refitAssignments === undefined
					? undefined
					: decodeArray(record.refitAssignments, 'refitAssignments');
			return validatePartitionPlan({
				...record,
				outerAssignments,
				innerAssignments,
				refitAssignments
			});
		}
		case 'holdout':
			checkFields(record, [...COMMON_FIELDS, 'validationIndices']);
			return validatePartitionPlan({
				...record,
				validationIndices: decodeArray(record.validationIndices, 'validationIndices')
			});
		default:
			return invalid('kind must be k-fold, nested or holdout.');
	}
}
