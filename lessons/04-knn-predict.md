# 04 · Nearest neighbors and deterministic ties

[Previous](./03-fit-linear.md) · [Course index](../README.md#curriculum) · [Next](./05-classification-metrics.md)

**Prerequisites:** Python functions and lists; introductory algebra. Complete Python for AI Engineers first if needed.

**Outcome:** Implement `knn_predict(points, labels, query, k)` and explain its assumptions.

Nearest-neighbor classification stores training examples and compares a query to them. For Euclidean distance, squared distance is enough to order neighbors: taking a square root changes no ranking. This implementation computes `sum((point_j-query_j)^2)` across matching feature dimensions.

Choose the `k` smallest distances, count their labels, and select the most common label. Two tie rules are part of the contract: equally distant examples retain their input index order, and a tied label vote chooses the smaller integer label. Without explicit tie rules, a change in data structure or sort behavior can change predictions for the same inputs.

For one-dimensional points zero and two with labels one and zero, query one is equally distant from both. With `k=1`, the first point wins and predicts one. With `k=2`, the votes tie and the smaller label wins, predicting zero. Neither tie rule is a statement about which class is more plausible.

**Exercise.** Validate matching lengths and dimensions, nonempty training data, positive `k`, and `k` no larger than the training count. Test both types of tie separately. Reject a dimension mismatch instead of allowing Python's `zip` to silently ignore trailing coordinates.

Distance is a modeling assumption. One large-unit feature can dominate all other dimensions. Fit scaling on training data, preserve the feature schema, and evaluate whether this metric represents useful similarity. A brute-force scan also costs roughly `O(number_of_examples * dimensions)` per query before sorting; it is a baseline rather than a large-scale serving index.

**Extension.** Build a counterexample where rescaling one feature changes the prediction. Compare several `k` values using a fixed validation protocol. Discuss group leakage if a nearly identical record from the same person appears in training and evaluation.

## Worked example

```python
from reference import knn_predict

result = knn_predict([[0, 0], [2, 2], [3, 3]], [0, 1, 1], [2.1, 2.1], 1)
print(result)
# Expected (numeric values may be represented as floats):
# 1
```

## Build and check

Edit [`exercises/04_knn_predict.py`](../exercises/04_knn_predict.py). The starter intentionally raises `NotImplementedError`; a fresh starter is supposed to fail until you implement it.

```bash
python3 check.py --exercise 04
python3 check.py --solutions
```

The [public cases](../cases/04_knn_predict.json) make the contract inspectable. Passing them establishes only the tested behavior. Add your own edge cases and explain one limitation before considering the exercise complete. The [reference implementation](../reference.py) is available when you are ready to compare approaches.

## Source and further study

- [Primary documentation or supporting reference](https://scikit-learn.org/stable/modules/neighbors.html#nearest-neighbors-classification)
- [Continue on InferenceAI](https://theinferenceai.tech/labs)

The explanation and code here are original InferenceAI teaching material. Source links provide further reading; they are not affiliations, copied lectures, or evidence of independent approval.
