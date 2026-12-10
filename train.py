"""Reproduce el estimador ganador y exporta sus árboles y el análisis agregado."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split


def export_cases(X_test, y_test, report, destination):
    from model import predict

    assert X_test.columns.tolist() == [field["name"] for field in report["fields"]]
    cases = []
    for row, actual in zip(X_test.itertuples(index=False, name=None), y_test, strict=True):
        values = [None if pd.isna(v) else float(v) for v in row]
        inputs = dict(zip(X_test.columns, row))
        predicted = int(predict(report, inputs) >= report["threshold"])
        cases.append([int(actual), predicted, values])
    assert confusion_matrix(y_test, [item[1] for item in cases]).tolist() == report["cm"]
    destination.write_bytes(gzip.compress(json.dumps(cases, allow_nan=False, separators=(",", ":")).encode(), mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/bac.json.gz"))
    arguments = parser.parse_args()
    source = pd.read_csv(arguments.csv, sep=";", decimal=",", na_values=["NA"])
    y = source.pop("BloodCulture").map({"yes": 1, "no": 0})
    X = source.drop(columns=["ID", "PAMY"], errors="ignore").apply(pd.to_numeric)
    assert not y.isna().any()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    parameters = dict(
        class_weight="balanced", random_state=42, early_stopping=True,
        validation_fraction=0.15, l2_regularization=0.008160948743089917,
        learning_rate=0.03594843964212239, max_features=0.5, max_iter=300,
        max_leaf_nodes=10, min_samples_leaf=122,
    )
    model = HistGradientBoostingClassifier(**parameters)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    positive_scores = np.sort(oof[y_train.to_numpy() == 1])[::-1]
    threshold = positive_scores[int(np.ceil(0.9 * len(positive_scores))) - 1]
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]
    predicted = scores >= threshold
    cm = confusion_matrix(y_test, predicted)
    tn, fp, fn, tp = map(int, cm.ravel())
    fpr, tpr, _ = roc_curve(y_test, scores)
    importance = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42
    )
    top = pd.Series(importance.importances_mean, index=X.columns).nlargest(15)
    fields = []
    for name in X.columns:
        p01, p99 = X_train[name].quantile([0.01, 0.99])
        fields.append(dict(
            name=name, missing=float(X[name].isna().mean()),
            p01=float(p01), p99=float(p99),
            negative=float(X_train.loc[y_train == 0, name].median()),
            positive=float(X_train.loc[y_train == 1, name].median()),
        ))
    trees = []
    for (tree,) in model._predictors:
        nodes = []
        for node in tree.nodes:
            assert not node["is_categorical"]
            if node["is_leaf"]:
                nodes.append([float(node["value"])])
            else:
                split = float(node["num_threshold"])
                # scikit-learn usa +inf para separar los faltantes de los valores finitos.
                assert not np.isneginf(split)
                nodes.append([
                    int(node["feature_idx"]), split if np.isfinite(split) else None,
                    bool(node["missing_go_to_left"]), int(node["left"]), int(node["right"]),
                ])
        trees.append(nodes)
    report = dict(
        fields=fields, trees=trees, baseline=float(model._baseline_prediction.item()),
        threshold=float(threshold), n=len(y), n_train=len(y_train), n_test=len(y_test),
        n_positive=int(y.sum()), cv_sensitivity=float((positive_scores >= threshold).mean()),
        auc=float(roc_auc_score(y_test, scores)), cm=cm.tolist(),
        sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
        npv=tn / (tn + fn), ppv=tp / (tp + fp), low_fraction=(tn + fn) / len(y_test),
        roc=list(zip(fpr.tolist(), tpr.tolist())), importance=top.to_dict(),
        comparison=[["Regresión logística", 0.756, 0.021],
                    ["HistGradientBoosting", 0.762, 0.013],
                    ["HistGradientBoosting ajustado", 0.776, None]],
        parameters=parameters, iterations=model.n_iter_,
    )
    from model import predict

    portable = np.array([predict(report, row) for row in X_test.to_dict("records")])
    np.testing.assert_allclose(portable, scores, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(portable >= threshold, predicted)
    report["test_scores"] = portable.tolist()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_bytes(
        gzip.compress(json.dumps(report, ensure_ascii=False, allow_nan=False).encode(), mtime=0)
    )
    export_cases(X_test, y_test, report, arguments.output.with_name("cases.json.gz"))
    print(json.dumps({key: report[key] for key in (
        "n", "n_positive", "n_test", "auc", "threshold", "sensitivity", "cm", "iterations"
    )}, indent=2))
    print(f"Paridad de inferencia verificada en {len(scores)} filas.")


if __name__ == "__main__":
    main()
