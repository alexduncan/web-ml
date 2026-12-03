import { expect, test } from 'bun:test';
import { TrainingEventStream } from './event-stream';

test('coalesces adjacent unread progress while preserving terminal events', async () => {
	const stream = new TrainingEventStream();
	stream.push({ type: 'phase', phase: 'training' });
	stream.push({ type: 'progress', phase: 'training', fraction: 0.1, completed: 1, total: 10 });
	stream.push({ type: 'progress', phase: 'training', fraction: 0.2, completed: 2, total: 10 });
	stream.push({ type: 'completed' });
	stream.close();
	const events = [];
	for await (const event of stream) events.push(event);
	expect(events).toEqual([
		{ type: 'phase', phase: 'training' },
		{ type: 'progress', phase: 'training', fraction: 0.2, completed: 2, total: 10 },
		{ type: 'completed' }
	]);
});

test('coalesces waiting updates but preserves queue start and phase boundaries', async () => {
	const stream = new TrainingEventStream();
	stream.push({ type: 'queue', state: 'waiting', runsAhead: 2 });
	stream.push({ type: 'queue', state: 'waiting', runsAhead: 1 });
	stream.push({ type: 'queue', state: 'started', waitedMs: 12 });
	stream.push({ type: 'phase', phase: 'loading-data' });
	stream.close();
	const events = [];
	for await (const event of stream) events.push(event);
	expect(events).toEqual([
		{ type: 'queue', state: 'waiting', runsAhead: 1 },
		{ type: 'queue', state: 'started', waitedMs: 12 },
		{ type: 'phase', phase: 'loading-data' }
	]);
});
