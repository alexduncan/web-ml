/** @internal A candidate keeps its stable creation order across tree depths. */
export interface FrontierEntry<T> {
	readonly priority: number;
	readonly sequence: number;
	readonly value: T;
}

/** @internal Priority queue ordered by descending gain, then ascending creation order. */
export class BestFirstFrontier<T> {
	private readonly entries: FrontierEntry<T>[] = [];

	push(entry: FrontierEntry<T>): void {
		this.entries.push(entry);
	}

	pop(): FrontierEntry<T> | undefined {
		if (this.entries.length === 0) return undefined;
		let best = 0;
		for (let index = 1; index < this.entries.length; index++) {
			const candidate = this.entries[index]!;
			const current = this.entries[best]!;
			if (
				candidate.priority > current.priority ||
				(candidate.priority === current.priority && candidate.sequence < current.sequence)
			)
				best = index;
		}
		return this.entries.splice(best, 1)[0];
	}
}
