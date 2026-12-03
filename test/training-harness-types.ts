export interface LockManagerLike {
	request<T>(
		name: string,
		options: { readonly mode: 'exclusive'; readonly signal: AbortSignal },
		callback: () => Promise<T>
	): Promise<T>;
	query?(): Promise<{
		readonly held: readonly {
			readonly name: string;
			readonly mode: 'exclusive';
			readonly clientId: string;
		}[];
		readonly pending: readonly {
			readonly name: string;
			readonly mode: 'exclusive';
			readonly clientId: string;
		}[];
	}>;
}
