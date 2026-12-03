import type { TrainingEvent } from './types';

/** Whether an unread training event can be replaced by a newer update of the same type. @internal */
export function isCoalescibleTrainingEvent(event: TrainingEvent): boolean {
	return (
		event.type === 'progress' ||
		event.type === 'tuning-progress' ||
		(event.type === 'queue' && event.state === 'waiting')
	);
}

/** Bounded single-consumer asynchronous event queue. */
export class TrainingEventStream implements AsyncIterable<TrainingEvent> {
	private readonly values: TrainingEvent[] = [];
	private readonly waiters: Array<(value: IteratorResult<TrainingEvent>) => void> = [];
	private closed = false;

	/**
	 * Append an event, coalescing an unobserved trailing progress update.
	 *
	 * @param event - Event to make available to the consumer.
	 * @returns Nothing.
	 * @throws This method does not throw.
	 */
	push(event: TrainingEvent): void {
		if (this.closed) return;
		const waiter = this.waiters.shift();
		if (waiter) {
			waiter({ done: false, value: event });
			return;
		}
		const last = this.values[this.values.length - 1];
		if (
			last &&
			last.type === event.type &&
			isCoalescibleTrainingEvent(last) &&
			isCoalescibleTrainingEvent(event)
		)
			this.values[this.values.length - 1] = event;
		else this.values.push(event);
	}

	/**
	 * Close the event stream after queued events are consumed.
	 *
	 * @returns Nothing.
	 * @throws This method does not throw.
	 */
	close(): void {
		this.closed = true;
		while (this.waiters.length > 0) this.waiters.shift()?.({ done: true, value: undefined });
	}

	/**
	 * Create the single asynchronous iterator for this stream.
	 *
	 * @returns An asynchronous event iterator.
	 * @throws This method does not throw.
	 */
	[Symbol.asyncIterator](): AsyncIterator<TrainingEvent> {
		return {
			next: () => {
				const value = this.values.shift();
				if (value) return Promise.resolve({ done: false, value });
				if (this.closed) return Promise.resolve({ done: true, value: undefined });
				return new Promise((resolve) => this.waiters.push(resolve));
			}
		};
	}
}
