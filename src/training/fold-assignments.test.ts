import { describe, expect, test } from 'bun:test';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runtimeImports, transitiveRuntimeImports } from '../../test/module-imports';
import * as oldCrossValidation from './cross-validation';
import * as folds from './fold-assignments';
import { validateMultiLabelAssignments as oldValidator } from './Tuner';

describe('fold assignments', () => {
	test('preserves frozen seeded assignments', () => {
		expect(folds.createFoldAssignments(8, 3, 7)).toEqual(
			new Uint32Array([2, 1, 1, 1, 0, 2, 0, 2])
		);
		expect(folds.createFoldAssignments(8, 3, 7, [1, 0, 0, 1, 1, 0, 1, 0])).toEqual(
			new Uint32Array([1, 2, 1, 2, 2, 0, 0, 2])
		);
		const targets = new Float64Array([0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1]);
		expect(folds.createMultiLabelFoldAssignments(targets, 2, 2, 7)).toEqual(
			new Uint32Array([0, 0, 1, 1, 1, 1, 0, 0])
		);
	});

	test('preserves derived seeds and source-order indices on both sides', () => {
		expect([folds.deriveSeed(7, 2), folds.deriveSeed(0, 1), folds.deriveSeed(-3.5, 6)]).toEqual(
			[342917902, 1690614022, 605246830]
		);
		const assignments = new Uint32Array([2, 1, 1, 1, 0, 2, 0, 2]);
		expect(folds.indicesForFold(assignments, 1, true)).toEqual(new Uint32Array([1, 2, 3]));
		expect(folds.indicesForFold(assignments, 1, false)).toEqual(
			new Uint32Array([0, 4, 5, 6, 7])
		);
	});

	test('preserves multi-label coverage validation and the failure message', () => {
		const targets = new Float64Array([0, 0, 1, 1]);
		expect(() =>
			folds.validateMultiLabelAssignments(targets, 1, new Uint32Array([0, 1, 0, 1]), 2)
		).not.toThrow();
		expect(() =>
			folds.validateMultiLabelAssignments(targets, 1, new Uint32Array([0, 0, 1, 1]), 2)
		).toThrow('Label 0 lacks positive or negative coverage in fold 0.');
	});

	test('re-exports the same functions from their previous modules', () => {
		expect(oldCrossValidation.createFoldAssignments).toBe(folds.createFoldAssignments);
		expect(oldCrossValidation.createMultiLabelFoldAssignments).toBe(
			folds.createMultiLabelFoldAssignments
		);
		expect(oldCrossValidation.deriveSeed).toBe(folds.deriveSeed);
		expect(oldCrossValidation.indicesForFold).toBe(folds.indicesForFold);
		expect(oldValidator).toBe(folds.validateMultiLabelAssignments);
	});

	test('has only page-safe runtime dependencies', () => {
		const allowed = new Set(
			['fold-assignments', 'partitions', 'partition-feasibility', 'errors'].map((name) =>
				fileURLToPath(new URL(`./${name}.ts`, import.meta.url))
			)
		);
		const entry = new URL('./fold-assignments.ts', import.meta.url);
		const dependencies = transitiveRuntimeImports(entry);
		expect(dependencies).toContain(fileURLToPath(new URL('./partitions.ts', import.meta.url)));
		expect(dependencies.filter((dependency) => !allowed.has(dependency))).toEqual([]);
	});

	test('the scanner finds a forbidden transitive import and skips type-only statements', () => {
		const root = mkdtempSync(join(tmpdir(), 'web-ml-module-imports-'));
		try {
			const entry = join(root, 'entry.ts');
			const nested = join(root, 'nested.ts');
			writeFileSync(
				entry,
				"import type { Type } from './type-only';\nexport type { Type } from './type-only';\nexport { openDB } from './nested';"
			);
			writeFileSync(nested, "export { openDB } from 'idb';");
			expect(runtimeImports(entry)).toEqual(['./nested']);
			expect(transitiveRuntimeImports(entry)).toEqual([nested, 'idb']);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});
});
