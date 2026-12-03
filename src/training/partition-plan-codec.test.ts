import { describe, expect, test } from 'bun:test';
import { fileURLToPath } from 'node:url';
import { transitiveRuntimeImports } from '../../test/module-imports';
import { createPartitionPlan, partitionPlanFromAssignments } from './partition-plan';
import { encodePartitionPlan, parsePartitionPlan } from './partition-plan-codec';
import { TrainingError } from './errors';

const targets = Float64Array.from({ length: 16 }, (_, row) => row % 2);
const kFold = createPartitionPlan({
	kind: 'k-fold',
	task: 'classification',
	targets,
	folds: 2,
	randomState: -0
});
const nested = createPartitionPlan({
	kind: 'nested',
	task: 'classification',
	targets,
	outerFolds: 2,
	innerFolds: 2
});
const holdout = createPartitionPlan({
	kind: 'holdout',
	targets,
	testRatio: 0.25,
	datasetKey: 'example'
});
const caller = partitionPlanFromAssignments({
	kind: 'k-fold',
	folds: 2,
	targets: Float64Array.of(0, 0, 1, 1),
	assignments: Uint32Array.of(0, 1, 0, 1)
});
const frozenJson =
	'{"format":"web-ml/partition-plan","version":1,"kind":"k-fold","sampleCount":4,' +
	'"targets":{"width":1,"digest":"fnv1a64:5f673ae75f942905"},"provenance":{"source":"caller"},' +
	'"partitionKey":"wmlpk1:bd78ee94007a73cd","encoding":"base64-u32le","folds":2,' +
	'"assignments":"AAAAAAEAAAAAAAAAAQAAAA=="}';

function expectInvalid(text: string, reason: string): void {
	expect(() => parsePartitionPlan(text)).toThrow(
		new TrainingError('invalid-request', `Invalid partition plan: ${reason}`)
	);
}

describe('partition-plan JSON codec', () => {
	test('round-trips each kind with both provenances and optional refit', () => {
		for (const plan of [
			kFold,
			nested,
			holdout,
			caller,
			partitionPlanFromAssignments({ ...nested, targets }),
			partitionPlanFromAssignments({ ...holdout, targets }),
			createPartitionPlan({
				kind: 'nested',
				task: 'classification',
				targets,
				outerFolds: 2,
				innerFolds: 2,
				refit: false
			})
		]) {
			const restored = parsePartitionPlan(encodePartitionPlan(plan));
			expect(restored).toEqual(plan);
			expect(Object.isFrozen(restored)).toBe(true);
		}
	});

	test('emits the frozen version-one JSON for a small plan', () => {
		expect(encodePartitionPlan(caller)).toBe(frozenJson);
		expect(parsePartitionPlan(frozenJson)).toEqual(caller);
	});

	test('round-trips a buffer across base64 chunk boundaries', () => {
		const plan = partitionPlanFromAssignments({
			kind: 'k-fold',
			folds: 257,
			targets: new Float64Array(8_193),
			assignments: Uint32Array.from({ length: 8_193 }, (_, row) => row % 257)
		});
		expect(parsePartitionPlan(encodePartitionPlan(plan))).toEqual(plan);
	});

	test('reports malformed JSON and rejects a non-object root', () => {
		expectInvalid('{', 'malformed JSON.');
		expectInvalid('[]', 'plan must be an object.');
	});

	test.each([
		['format', { format: 'example' }, 'format must be web-ml/partition-plan.'],
		['version', { version: 2 }, 'version must be 1.'],
		['encoding', { encoding: 'base64-u32be' }, 'encoding must be base64-u32le.'],
		['kind', { kind: 'foreign' }, 'kind must be k-fold, nested or holdout.'],
		['unknown root field', { notes: true }, 'unknown field "notes".'],
		[
			'unknown binding field',
			{ targets: { ...caller.targets, label: 'x' } },
			'unknown field "targets.label".'
		],
		[
			'unknown provenance field',
			{ provenance: { source: 'caller', seed: 0 } },
			'unknown field "provenance.seed".'
		],
		[
			'malformed binding',
			{ targets: { ...caller.targets, digest: caller.targets.digest + '\n' } },
			'targets.digest must be an FNV-1a 64 digest.'
		],
		['malformed base64', { assignments: '!!!!' }, 'assignments must be valid base64.'],
		[
			'noncanonical base64',
			{ assignments: 'AAAAAAEAAAAAAAAAAQAAAB==' },
			'assignments must be valid base64.'
		],
		['partial word', { assignments: 'AA==' }, 'assignments must encode whole Uint32 values.'],
		['empty fold', { assignments: 'AAAAAAAAAAAAAAAAAAAAAA==' }, 'fold 1 is empty.'],
		[
			'tampered base64',
			{ assignments: 'AQAAAAAAAAAAAAAAAQAAAA==' },
			'partitionKey does not match its contents.'
		]
	] as const)('rejects %s', (_label, patch, message) => {
		expectInvalid(JSON.stringify({ ...JSON.parse(frozenJson), ...patch }), message);
	});

	test('checks nested refit fields together and verifies the refit key', () => {
		const encoded = JSON.parse(encodePartitionPlan(nested));
		const { refitKey, ...withoutKey } = encoded;
		expectInvalid(
			JSON.stringify(withoutKey),
			'refitAssignments and refitKey must be supplied together.'
		);
		expectInvalid(
			JSON.stringify({ ...encoded, refitKey: 'wmlpk1:0000000000000000' }),
			'refitKey does not match its contents.'
		);
	});

	test('validates plans on encode before serializing their bytes', () => {
		const invalidPlan = { ...caller, partitionKey: 'wmlpk1:0000000000000000' };
		expect(() => encodePartitionPlan(invalidPlan)).toThrow(
			new TrainingError(
				'invalid-request',
				'Invalid partition plan: partitionKey does not match its contents.'
			)
		);
	});

	test('has no runtime dependency on IndexedDB or training workers', () => {
		const entry = new URL('./partition-plan-codec.ts', import.meta.url);
		const allowed = new Set(
			[
				'partition-plan-codec',
				'partition-plan',
				'fold-assignments',
				'partitions',
				'partition-feasibility',
				'errors'
			].map((name) => fileURLToPath(new URL(`./${name}.ts`, import.meta.url)))
		);
		const dependencies = transitiveRuntimeImports(entry);
		expect(dependencies).toContain(
			fileURLToPath(new URL('./partition-plan.ts', import.meta.url))
		);
		expect(dependencies.filter((dependency) => !allowed.has(dependency))).toEqual([]);
	});
});
