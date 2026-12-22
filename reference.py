"""Original InferenceAI educational reference; see lesson limits before reuse."""
from __future__ import annotations

import math


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a finite number")
    if not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return float(value)


def _integer(value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"Expected an integer >= {minimum}")
    return value


def _numbers(values, nonempty=True):
    result = [_number(value) for value in values]
    if nonempty and not result:
        raise ValueError("Expected a nonempty sequence")
    return result

from collections import Counter


def _paired(first, second):
    a, b = _numbers(first), _numbers(second)
    if len(a) != len(b):
        raise ValueError("Paired sequences must have the same length")
    return a, b


def mean_squared_error(actual, predicted):
    a, p = _paired(actual, predicted)
    return math.fsum((x - y) ** 2 for x, y in zip(a, p)) / len(a)


def linear_gradient(x, y, intercept, slope):
    x, y = _paired(x, y)
    intercept, slope = _number(intercept), _number(slope)
    residual = [intercept + slope * value - target for value, target in zip(x, y)]
    return {"intercept": 2 * math.fsum(residual) / len(x), "slope": 2 * math.fsum(r * v for r, v in zip(residual, x)) / len(x)}


def fit_linear(x, y, learning_rate=0.1, steps=1000):
    x, y = _paired(x, y)
    rate = _number(learning_rate)
    _integer(steps, 1)
    if rate <= 0 or steps > 10000:
        raise ValueError("Use a positive rate and at most 10000 steps")
    intercept, slope = 0.0, 0.0
    for _ in range(steps):
        gradient = linear_gradient(x, y, intercept, slope)
        intercept -= rate * gradient["intercept"]
        slope -= rate * gradient["slope"]
        if not math.isfinite(intercept) or not math.isfinite(slope):
            raise ValueError("Divergence: scale features or reduce the learning rate")
    return {"intercept": intercept, "slope": slope}


def knn_predict(points, labels, query, k):
    query = _numbers(query)
    points = [_numbers(point) for point in points]
    _integer(k, 1)
    if len(points) != len(labels) or not points or k > len(points):
        raise ValueError("Need matching nonempty points/labels and k <= count")
    if any(len(point) != len(query) for point in points):
        raise ValueError("All vectors must have matching dimensions")
    for label in labels:
        _integer(label)
    distances = [(math.fsum((a - b) ** 2 for a, b in zip(point, query)), index) for index, point in enumerate(points)]
    nearest = sorted(distances)[:k]
    votes = Counter(labels[index] for _, index in nearest)
    return min(votes, key=lambda label: (-votes[label], label))


def classification_metrics(actual, predicted):
    if not actual or len(actual) != len(predicted):
        raise ValueError("Need matching nonempty labels")
    for value in list(actual) + list(predicted):
        if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
            raise ValueError("Use integer binary labels")
    tp = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))
    tn = len(actual) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1)
