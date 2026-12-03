const entrypoints = [
	'index.ts',
	'src/training/training-orchestrator.ts',
	'src/training/training-orchestrator-dedicated.ts',
	'src/training/training-worker-probe.ts',
	'src/training/training-worker-linear.ts',
	'src/training/training-worker-logistic.ts',
	'src/training/training-worker-mlp.ts',
	'src/training/training-worker-clustering.ts',
	'src/training/training-worker-pca.ts',
	'src/training/training-worker-tree.ts',
	'src/training/training-worker-neighbors.ts',
	'src/training/training-worker-naive-bayes.ts',
	'src/training/training-worker-svm.ts'
];

for (const entrypoint of entrypoints) {
	const result = await Bun.build({
		entrypoints: [entrypoint],
		outdir: 'dist',
		target: 'browser',
		format: 'esm',
		naming: { entry: '[name].js' },
		minify: { syntax: true }
	});
	if (!result.success)
		throw new AggregateError(result.logs, `Browser build failed for ${entrypoint}.`);
	const output = result.outputs.find((item) => item.kind === 'entry-point');
	console.info(`${entrypoint} -> ${output?.path ?? 'dist'}`);
}
