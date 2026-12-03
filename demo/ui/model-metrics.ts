function metric(metricName: string, value: number): HTMLDivElement {
	const metricContainer = document.createElement('div');
	metricContainer.className = 'metric';
	metricContainer.dataset.metric = metricName;

	const metricLabel = document.createElement('small');
	metricLabel.textContent = metricName;

	const metricValue = document.createElement('strong');
	metricValue.textContent = Number.isFinite(value) ? value.toFixed(3) : 'not available';

	metricContainer.append(metricLabel, metricValue);
	return metricContainer;
}

export function modelMetrics(
	container: HTMLElement,
	metrics: Readonly<Record<string, number>>
): void {
	container.querySelector('.model-metrics')?.remove();
	const metricsContainer = document.createElement('div');
	metricsContainer.className = 'model-metrics';
	for (const [name, value] of Object.entries(metrics))
		metricsContainer.appendChild(metric(name, value));
	container.appendChild(metricsContainer);
}
