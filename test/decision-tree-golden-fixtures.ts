// Captured from the pre-change direct and worker trees, for both maxDepth null and 3.
// Both paths produced identical values on these deliberately gain-separated fixtures.
export const CLASSIFIER_GINI_ROOT = {
	isLeaf: false,
	samples: 6,
	classCounts: [2, 2, 2],
	impurity: 0.6666666666666667,
	featureIndex: 0,
	threshold: 1.5,
	prediction: 0,
	probabilities: [0.3333333333333333, 0.3333333333333333, 0.3333333333333333],
	left: {
		isLeaf: true,
		samples: 2,
		classCounts: [2, 0, 0],
		impurity: 0,
		prediction: 0,
		probabilities: [1, 0, 0]
	},
	right: {
		isLeaf: false,
		samples: 4,
		classCounts: [0, 2, 2],
		impurity: 0.5,
		featureIndex: 0,
		threshold: 3.5,
		prediction: 1,
		probabilities: [0, 0.5, 0.5],
		left: {
			isLeaf: true,
			samples: 2,
			classCounts: [0, 2, 0],
			impurity: 0,
			prediction: 1,
			probabilities: [0, 1, 0]
		},
		right: {
			isLeaf: true,
			samples: 2,
			classCounts: [0, 0, 2],
			impurity: 0,
			prediction: 2,
			probabilities: [0, 0, 1]
		}
	}
};

export const CLASSIFIER_ENTROPY_ROOT = {
	...CLASSIFIER_GINI_ROOT,
	impurity: 1.584962500721156,
	right: { ...CLASSIFIER_GINI_ROOT.right, impurity: 1 }
};

export const REGRESSOR_MEAN_ROOT = {
	isLeaf: false,
	featureIndex: 0,
	threshold: 2.5,
	prediction: 2.6666666666666665,
	left: {
		isLeaf: false,
		featureIndex: 0,
		threshold: 1.5,
		prediction: 1.3333333333333333,
		left: { isLeaf: true, prediction: 1 },
		right: { isLeaf: true, prediction: 2 }
	},
	right: {
		isLeaf: false,
		featureIndex: 0,
		threshold: 3.5,
		prediction: 4,
		left: { isLeaf: true, prediction: 3 },
		right: {
			isLeaf: false,
			featureIndex: 0,
			threshold: 4.5,
			prediction: 4.5,
			left: { isLeaf: true, prediction: 4 },
			right: { isLeaf: true, prediction: 5 }
		}
	}
};
export const REGRESSOR_MEDIAN_ROOT = {
	...REGRESSOR_MEAN_ROOT,
	prediction: 2.5,
	left: { ...REGRESSOR_MEAN_ROOT.left, prediction: 1 }
};
