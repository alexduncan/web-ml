"""Export bundled scikit-learn datasets without network access."""
import json
import sys
import sklearn
from sklearn.datasets import load_wine, load_breast_cancer

if sklearn.__version__ != "1.9.1":
    raise SystemExit("dataset_builder requires scikit-learn==1.9.1")
if len(sys.argv) != 2 or sys.argv[1] not in ("wine", "breast-cancer"):
    raise SystemExit("usage: dataset_builder.py wine|breast-cancer")
dataset = load_wine() if sys.argv[1] == "wine" else load_breast_cancer()
print(json.dumps({"dataset_id": sys.argv[1], "n_samples": int(dataset.data.shape[0]),
                  "n_features": int(dataset.data.shape[1]), "feature_names": list(dataset.feature_names),
                  "x": dataset.data.reshape(-1).tolist(), "y": dataset.target.tolist(),
                  "class_labels": sorted(set(dataset.target.tolist())),
                  "provenance": {"source": "scikit-learn bundled dataset", "license": "see scikit-learn dataset documentation", "generator_seed": None,
                                 "notes": "Bundled dataset; no network access.", "limitations": "Historical benchmark; not representative of all populations."}}, allow_nan=False))
