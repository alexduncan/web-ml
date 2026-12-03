import type { Model } from '../models';

export function modelProgress(model: Model): [HTMLElement, HTMLProgressElement] {
	const container = document.createElement('article');
	container.className = 'model';
	container.dataset.state = 'running';

	const heading = document.createElement('h3');
	heading.className = 'model-name';
	heading.textContent = model.name;

	const progress = document.createElement('progress');
	progress.className = 'model-progress';
	progress.value = 0;
	progress.max = 100;
	progress.setAttribute('aria-label', `${model.name} nested cross-validation progress`);

	const status = document.createElement('p');
	status.className = 'model-status';
	status.textContent = 'Queued…';

	model.container = container;
	model.progress = progress;
	model.status = status;
	container.append(heading, progress, status);
	return [container, progress];
}
