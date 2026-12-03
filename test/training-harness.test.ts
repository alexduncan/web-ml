import { expect, test } from 'bun:test';
import { fakeLockManager, simulatePageLoss } from './training-harness';

function deferred(): { promise: Promise<void>; resolve: () => void } {
	let resolve!: () => void;
	const promise = new Promise<void>((done) => {
		resolve = done;
	});
	return { promise, resolve };
}

test('lock snapshots show per-client request order and granted locks before callbacks', async () => {
	const a = fakeLockManager.view('snapshot-a');
	const b = fakeLockManager.view('snapshot-b');
	const gate = fakeLockManager.holdCallbacks('snapshot:');
	const firstDone = deferred();
	let firstCalled = false;
	const first = a.request(
		'snapshot:lock',
		{ mode: 'exclusive', signal: new AbortController().signal },
		async () => {
			firstCalled = true;
			await firstDone.promise;
		}
	);
	const abort = new AbortController();
	const second = b.request(
		'snapshot:lock',
		{ mode: 'exclusive', signal: abort.signal },
		async () => {}
	);
	const rejected = second.then(
		() => undefined,
		(error: unknown) => error
	);
	const third = a.request(
		'snapshot:lock',
		{ mode: 'exclusive', signal: new AbortController().signal },
		async () => {}
	);
	expect(await fakeLockManager.query()).toEqual({
		held: [{ name: 'snapshot:lock', mode: 'exclusive', clientId: 'snapshot-a' }],
		pending: [
			{ name: 'snapshot:lock', mode: 'exclusive', clientId: 'snapshot-b' },
			{ name: 'snapshot:lock', mode: 'exclusive', clientId: 'snapshot-a' }
		]
	});
	expect(firstCalled).toBe(false);
	abort.abort();
	expect(await rejected).toMatchObject({ name: 'AbortError' });
	expect((await fakeLockManager.query()).pending).toEqual([
		{ name: 'snapshot:lock', mode: 'exclusive', clientId: 'snapshot-a' }
	]);
	gate.release();
	await Promise.resolve();
	expect(firstCalled).toBe(true);
	firstDone.resolve();
	await first;
	await third;
});

test('page loss releases held locks and drops pending callbacks without settling them', async () => {
	const a = fakeLockManager.view('loss-a');
	const b = fakeLockManager.view('loss-b');
	const callbackDone = deferred();
	const held = a.request(
		'loss:lock',
		{ mode: 'exclusive', signal: new AbortController().signal },
		async () => {
			await callbackDone.promise;
		}
	);
	let heldSettled = false;
	void held.then(
		() => {
			heldSettled = true;
		},
		() => {
			heldSettled = true;
		}
	);
	let pendingCalled = false;
	void a.request(
		'loss:lock',
		{ mode: 'exclusive', signal: new AbortController().signal },
		async () => {
			pendingCalled = true;
		}
	);
	let nextCalled = false;
	const next = b.request(
		'loss:lock',
		{ mode: 'exclusive', signal: new AbortController().signal },
		async () => {
			nextCalled = true;
		}
	);
	await Promise.resolve();
	simulatePageLoss('loss-a');
	await next;
	callbackDone.resolve();
	await Promise.resolve();
	await Promise.resolve();
	expect(nextCalled).toBe(true);
	expect(pendingCalled).toBe(false);
	expect(heldSettled).toBe(false);
	expect(await fakeLockManager.query()).toEqual({ held: [], pending: [] });
});

test('grant and callback gates control distinct phases across views', async () => {
	const view = fakeLockManager.view('gate-client');
	const grants = fakeLockManager.holdGrants('gate:');
	const controller = new AbortController();
	const blocked = view.request(
		'gate:one',
		{ mode: 'exclusive', signal: controller.signal },
		async () => {}
	);
	const rejected = blocked.then(
		() => undefined,
		(error: unknown) => error
	);
	expect((await fakeLockManager.query()).pending).toEqual([
		{ name: 'gate:one', mode: 'exclusive', clientId: 'gate-client' }
	]);
	controller.abort();
	expect(await rejected).toMatchObject({ name: 'AbortError' });
	expect(await fakeLockManager.query()).toEqual({ held: [], pending: [] });
	grants.release();
	const callbacks = fakeLockManager.holdCallbacks('gate:');
	let called = false;
	const next = view.request(
		'gate:one',
		{ mode: 'exclusive', signal: new AbortController().signal },
		async () => {
			called = true;
		}
	);
	expect((await fakeLockManager.query()).held).toEqual([
		{ name: 'gate:one', mode: 'exclusive', clientId: 'gate-client' }
	]);
	expect(called).toBe(false);
	callbacks.release();
	await next;
	expect(called).toBe(true);
});
