#!/usr/bin/env python3
"""Native scikit-learn estimator timing, separate from browser timing."""
import json
import platform
import sys
import time

def main():
    import numpy as np
    import scipy
    import sklearn
    from threadpoolctl import threadpool_limits, threadpool_info
    from sklearn.linear_model import LinearRegression, LogisticRegression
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
    request=json.load(sys.stdin)
    if request['schema_version'] != 1: raise ValueError('Unknown schema version')
    n,p=request['n'],request['p']; x=np.asarray(request['train_x'],dtype=np.float64).reshape(n,p)
    test=np.asarray(request['test_x'],dtype=np.float64).reshape(-1,p)
    y=None if request['train_y'] is None else np.asarray(request['train_y'],dtype=np.float64)
    model=request['model_id']; options=request['sklearn_options']
    factories={'linear-regression':LinearRegression,'logistic-regression':LogisticRegression,'bernoulli-nb':BernoulliNB,'multinomial-nb':MultinomialNB,'gaussian-nb':GaussianNB,'k-neighbors-classifier':KNeighborsClassifier,'k-neighbors-regressor':KNeighborsRegressor,'decision-tree-classifier':DecisionTreeClassifier,'decision-tree-regressor':DecisionTreeRegressor,'mlp-classifier':MLPClassifier,'mlp-regressor':MLPRegressor,'support-vector-classifier':SVC,'support-vector-regressor':SVR,'k-means':KMeans,'pca':PCA}
    def fresh():
        if model=='polynomial-regression': return make_pipeline(PolynomialFeatures(degree=options['degree'],include_bias=options['include_bias']),LinearRegression(fit_intercept=options['fit_intercept']))
        return factories[model](**options)
    rows=[]
    with threadpool_limits(limits=request['threads']):
        for i in range(1+request['warmups']+request['repeats']):
            phase='cold' if i==0 else 'warmup' if i<=request['warmups'] else 'warm'
            estimator=fresh(); start=time.perf_counter(); estimator.fit(x,y); fit=(time.perf_counter()-start)*1000
            start=time.perf_counter(); estimator.transform(test) if model=='pca' else estimator.predict(test); predict=(time.perf_counter()-start)*1000
            rows.append({'phase':phase,'repeat_index':0 if phase=='cold' else i-1 if phase=='warmup' else i-1-request['warmups'],'fit_native_ms':fit,'predict_ms':predict})
        metadata={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'threadpools':threadpool_info()}
    print(json.dumps({'schema_version':1,'model_id':model,'rows':rows,'environment':metadata},allow_nan=False))

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(json.dumps({'schema_version':1,'error':str(exc)},allow_nan=False))
        raise SystemExit(2)
