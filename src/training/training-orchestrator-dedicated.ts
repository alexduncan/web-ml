/// <reference lib="webworker" />

import {
	attachTrainingClient,
	type TrainingOrchestratorEndpoint
} from './training-orchestrator-runtime';

attachTrainingClient(self as unknown as TrainingOrchestratorEndpoint, 'dedicated');
