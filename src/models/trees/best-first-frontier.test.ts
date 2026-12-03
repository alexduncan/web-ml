import { expect, test } from 'bun:test';
import { BestFirstFrontier } from './best-first-frontier';

test('pops highest priority first and resolves ties by creation sequence', () => {
	const frontier = new BestFirstFrontier<string>();
	frontier.push({ priority: 1, sequence: 5, value: 'deeper' });
	frontier.push({ priority: 3, sequence: 8, value: 'highest' });
	frontier.push({ priority: 1, sequence: 2, value: 'earlier' });
	expect(frontier.pop()?.value).toBe('highest');
	expect(frontier.pop()?.value).toBe('earlier');
	expect(frontier.pop()?.value).toBe('deeper');
	expect(frontier.pop()).toBeUndefined();
});
