import type { ClassificationLabel } from '../types';

/** Compare supported labels in a stable, locale-independent order. @internal */
export function compareClassificationLabels(
	a: ClassificationLabel,
	b: ClassificationLabel
): number {
	for (const value of [a, b]) {
		if (typeof value !== 'boolean' && typeof value !== 'number' && typeof value !== 'string')
			throw new Error('Invalid class label.');
		if (typeof value === 'number' && !Number.isFinite(value))
			throw new Error('Numeric class labels must be finite.');
	}
	const order = { boolean: 0, number: 1, string: 2 } as const;
	const aType = typeof a as keyof typeof order;
	const bType = typeof b as keyof typeof order;
	if (aType !== bType) return order[aType] - order[bType];
	if (a === b) return 0;
	if (typeof a === 'boolean' && typeof b === 'boolean') return a ? 1 : -1;
	if (typeof a === 'number' && typeof b === 'number') return a < b ? -1 : 1;
	return String(a) < String(b) ? -1 : 1;
}
