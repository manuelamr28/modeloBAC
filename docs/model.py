"""Inferencia con los árboles exportados de HistGradientBoosting."""
import math


def predict(model, values):
    row = [values.get(field["name"], math.nan) for field in model["fields"]]
    raw = model["baseline"]
    for tree in model["trees"]:
        node = tree[0]
        while len(node) != 1:
            feature, threshold, missing_left, left, right = node
            value = row[feature]
            go_left = missing_left if math.isnan(value) else threshold is None or value <= threshold
            node = tree[left if go_left else right]
        raw += node[0]
    return 1 / (1 + math.exp(-raw))
