#!/usr/bin/env python3
"""One isolated, version-pinned paired quality reference fit."""
import json
import os
import platform
import sys

def main():
    import numpy as np
    import scipy
    import sklearn
    from threadpoolctl import threadpool_limits, threadpool_info
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.pipeline import make_pipeline
    from sklearn.naive_bayes import BernoulliNB, MultinomialNB, GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.svm import SVC, SVR
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    if sklearn.__version__ != '1.9.1':
        raise ValueError(f'Expected scikit-learn 1.9.1, found {sklearn.__version__}')
    request = json.load(sys.stdin)
    if request['schema_version'] != 1:
        raise ValueError('Unknown request schema')
    n, m, p = request['train_rows'], request['test_rows'], request['n_features']
    train = np.asarray(request['train_x'], dtype=np.float64).reshape(n, p)
    test = np.asarray(request['test_x'], dtype=np.float64).reshape(m, p)
    target = None if request['train_y'] is None else np.asarray(request['train_y'], dtype=np.float64)
    options = dict(request['sklearn_options'])
    model = request['model_id']
    factories = {'linear-regression': LinearRegression, 'logistic-regression': LogisticRegression,
        'bernoulli-nb': BernoulliNB, 'multinomial-nb': MultinomialNB, 'gaussian-nb': GaussianNB,
        'k-neighbors-classifier': KNeighborsClassifier, 'k-neighbors-regressor': KNeighborsRegressor,
        'decision-tree-classifier': DecisionTreeClassifier, 'decision-tree-regressor': DecisionTreeRegressor,
        'mlp-classifier': MLPClassifier, 'mlp-regressor': MLPRegressor,
        'support-vector-classifier': SVC, 'support-vector-regressor': SVR, 'k-means': KMeans, 'pca': PCA}
    if model == 'polynomial-regression':
        estimator = make_pipeline(PolynomialFeatures(degree=options['degree'], include_bias=options['include_bias']), LinearRegression(fit_intercept=options['fit_intercept']))
    else:
        estimator = factories[model](**options)
    if model == 'logistic-regression' and len(request['class_labels']) > 2:
        estimator = OneVsRestClassifier(estimator)
    with threadpool_limits(limits=request['threads']):
        estimator.fit(train, target)
        result = {'schema_version': 1, 'model_id': model, 'predictions': None, 'prediction_shape': None,
                  'probabilities': None, 'probability_shape': None, 'class_codes': None,
                  'decision_scores': None, 'reconstruction': None, 'explained_variance_ratio': None,
                  'heldout_inertia': None, 'cluster_counts': None}
        if model == 'pca':
            transformed = estimator.transform(test)
            result['predictions'] = transformed.reshape(-1).tolist()
            result['prediction_shape'] = list(transformed.shape)
            result['reconstruction'] = estimator.inverse_transform(transformed).reshape(-1).tolist()
            result['explained_variance_ratio'] = estimator.explained_variance_ratio_.tolist()
        else:
            predictions = estimator.predict(test)
            result['predictions'] = predictions.reshape(-1).tolist()
            result['prediction_shape'] = list(predictions.shape)
            if model == 'k-means':
                distances = test - estimator.cluster_centers_[predictions]
                result['heldout_inertia'] = float(np.square(distances).sum())
                result['cluster_counts'] = np.bincount(predictions, minlength=options['n_clusters']).tolist()
            if hasattr(estimator, 'classes_'):
                result['class_codes'] = estimator.classes_.astype(int).tolist()
                if isinstance(estimator, OneVsRestClassifier):
                    probabilities = np.column_stack([head.predict_proba(test)[:, 1] for head in estimator.estimators_])
                elif hasattr(estimator, 'predict_proba'):
                    probabilities = estimator.predict_proba(test)
                else:
                    probabilities = None
                if probabilities is not None:
                    result['probabilities'] = probabilities.reshape(-1).tolist()
                    result['probability_shape'] = list(probabilities.shape)
                if model == 'support-vector-classifier' and len(estimator.classes_) == 2:
                    result['decision_scores'] = estimator.decision_function(test).reshape(-1).tolist()
        result['environment'] = {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'threadpools': threadpool_info(), 'requested_threads': request['threads'], 'pid': os.getpid()}
    print(json.dumps(result, allow_nan=False))

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(json.dumps({'schema_version': 1, 'error': str(exc)}, allow_nan=False))
        raise SystemExit(2)
