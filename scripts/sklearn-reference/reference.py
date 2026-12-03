#!/usr/bin/env python3
"""Fit pinned scikit-learn reference models for the Bun differential runner."""

from __future__ import annotations

import json
import sys
from typing import Any

EXPECTED_SKLEARN_VERSION = "1.9.1"


def emit_error(code: str, message: str, **details: Any) -> int:
    json.dump({"error": {"code": code, "message": message, **details}}, sys.stdout)
    sys.stdout.write("\n")
    return 2


def main() -> int:
    try:
        import sklearn
        from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
        from sklearn.multiclass import OneVsRestClassifier
        from sklearn.naive_bayes import BernoulliNB, MultinomialNB, GaussianNB
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        from sklearn.svm import SVC, SVR
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import PolynomialFeatures
        from sklearn.pipeline import make_pipeline
        import numpy as np
    except ImportError as error:
        return emit_error(
            "missing-dependency",
            "scikit-learn is unavailable; install scripts/sklearn-reference/requirements.txt.",
            detail=str(error),
        )

    installed_version = sklearn.__version__
    if installed_version != EXPECTED_SKLEARN_VERSION:
        return emit_error(
            "version-mismatch",
            f"Expected scikit-learn {EXPECTED_SKLEARN_VERSION}, found {installed_version}.",
            expected_version=EXPECTED_SKLEARN_VERSION,
            installed_version=installed_version,
        )

    try:
        request = json.load(sys.stdin)
        if "schema_version" in request and request["schema_version"] != 1:
            return emit_error("invalid-reference-input", "Unknown schema version.")
        estimators = {
            "linear-regression": LinearRegression,
            "bernoulli-nb": BernoulliNB,
            "multinomial-nb": MultinomialNB,
            "gaussian-nb": GaussianNB,
            "k-neighbors-classifier": KNeighborsClassifier,
            "decision-tree-classifier": DecisionTreeClassifier,
            "logistic-regression": LogisticRegression,
            "mlp-classifier": MLPClassifier,
            "support-vector-classifier": SVC,
            "k-neighbors-regressor": KNeighborsRegressor,
            "decision-tree-regressor": DecisionTreeRegressor,
            "mlp-regressor": MLPRegressor,
            "support-vector-regressor": SVR,
            "k-means": KMeans,
            "pca": PCA,
            "polynomial-regression": LinearRegression,
        }
        results = []
        for case in request["cases"]:
            model = case["model_id"]
            if model not in estimators:
                return emit_error("unsupported-model", f"Unsupported model id: {model!r}.")
            options = case["reference_options"]
            kind = case.get("reference_kind")
            if "schema_version" in request and kind is None:
                return emit_error("invalid-reference-input", "Expanded case requires reference_kind.")
            if kind is None:  # Legacy payloads retain the original model-based adapter.
                kind = "ols" if model == "linear-regression" else "classifier"
            if kind not in ("ols", "ridge", "polynomial", "classifier", "regressor", "kmeans", "pca"):
                return emit_error("invalid-reference-input", f"Unknown reference_kind: {kind!r}.")
            expected_kinds = {"linear-regression": {"ols", "ridge"}, "polynomial-regression": {"polynomial"}, "k-means": {"kmeans"}, "pca": {"pca"}, "k-neighbors-regressor": {"regressor"}, "decision-tree-regressor": {"regressor"}, "mlp-regressor": {"regressor"}, "support-vector-regressor": {"regressor"}}
            if kind not in expected_kinds.get(model, {"classifier"}):
                return emit_error("invalid-reference-input", f"reference_kind {kind!r} does not match {model!r}.")
            # JSON has no infinity literal. In sklearn 1.9, C=inf disables regularization.
            if model == "logistic-regression" and options.get("C") == "inf":
                options["C"] = float("inf")
            try:
                if kind == "ridge":
                    estimator = Ridge(**options)
                elif kind == "polynomial":
                    estimator = make_pipeline(PolynomialFeatures(degree=options["degree"], include_bias=options["include_bias"]), LinearRegression(fit_intercept=options["fit_intercept"]))
                else:
                    estimator = estimators[model](**options)
                if case.get("compare_ovr_heads"):
                    estimator = OneVsRestClassifier(estimator)
                estimator.fit(case["x_train"], case["y_train"])
            except (ValueError, TypeError) as error:
                return emit_error("reference-fit-failed", f"{model}/{case['case_id']}: {error}")
            predictions = estimator.transform(case["x_predict"]) if kind == "pca" else estimator.predict(case["x_predict"])
            result = {
                "model_id": model,
                "case_id": case["case_id"],
                "predictions": predictions.reshape(-1).tolist(),
            }
            if "reference_kind" in case:
                result["reference_kind"] = kind
            if case.get("tree_inspection"):
                path = estimator.cost_complexity_pruning_path(case["x_train"], case["y_train"])
                result.update(n_leaves=int(estimator.get_n_leaves()), pruning_path={"ccp_alphas": path.ccp_alphas.tolist(), "impurities": path.impurities.tolist()})
            if kind in ("ols", "ridge"):
                result.update(
                    coefficients=estimator.coef_.tolist(),
                    intercept=float(estimator.intercept_),
                    residuals=(case["y_train"] - estimator.predict(case["x_train"])).tolist(),
                )
            elif kind == "polynomial":
                result["residuals"] = (np.asarray(case["y_train"]) - estimator.predict(case["x_train"])).tolist()
            elif kind == "kmeans":
                result.update(labels=estimator.labels_.tolist(), inertia=float(estimator.inertia_))
            elif kind == "pca":
                result.update(explained_variance=estimator.explained_variance_.tolist(), explained_variance_ratio=estimator.explained_variance_ratio_.tolist(), singular_values=estimator.singular_values_.tolist(), reconstruction=estimator.inverse_transform(predictions).reshape(-1).tolist(), projector=(estimator.components_.T @ estimator.components_).reshape(-1).tolist())
            elif kind == "classifier":
                result["classes"] = estimator.classes_.tolist()
                if case.get("compare_ovr_heads"):
                    # The wrapper normalises its multiclass probabilities. Each fitted
                    # binary head instead gives the raw positive-class probability.
                    heads = [
                        head.predict_proba(case["x_predict"])[:, head.classes_.tolist().index(1)]
                        for head in estimator.estimators_
                    ]
                    result["probabilities"] = [list(row) for row in zip(*heads, strict=True)]
                elif case["compare_probabilities"]:
                    result["probabilities"] = estimator.predict_proba(case["x_predict"]).tolist()
                if case.get("compare_margins"):
                    result["margins"] = estimator.decision_function(case["x_predict"]).tolist()
                if case.get("compare_parameters"):
                    result["coefficients"] = estimator.coef_.tolist()
                    result["intercepts"] = estimator.intercept_.tolist()
            results.append(result)

        json.dump(
            {
                "sklearn_version": installed_version,
                "cases": results,
            },
            sys.stdout,
            allow_nan=False,
        )
        sys.stdout.write("\n")
        return 0
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return emit_error("invalid-reference-input", f"Invalid reference input: {error}")
    except Exception as error:  # Keep unexpected estimator/runtime failures structured.
        return emit_error("reference-fit-failed", f"Reference fit failed: {error}")


if __name__ == "__main__":
    raise SystemExit(main())
