import { join } from 'path';

export const DEMO_DIR = join(import.meta.dir, '../demo');
export const DIST_DIR = join(import.meta.dir, '../demo-dist');

export function isTrainingWorkerPath(pathname: string) {
	return (
		pathname === '/training-orchestrator.js' ||
		pathname === '/training-orchestrator-dedicated.js' ||
		pathname.startsWith('/training-worker-')
	);
}
