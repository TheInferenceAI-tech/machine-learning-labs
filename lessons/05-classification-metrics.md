# 05 · Read a confusion matrix before its score

[Previous](./04-knn-predict.md) · [Course index](../README.md#curriculum)

**Prerequisites:** Python functions and lists; introductory algebra. Complete Python for AI Engineers first if needed.

**Outcome:** Implement `classification_metrics(actual, predicted)` and explain its assumptions.

A binary classifier has four outcomes. A true positive predicts one for an actual one; a false positive predicts one for an actual zero; a false negative misses an actual one; and a true negative predicts zero for an actual zero. Compute these counts before choosing a summary metric.

Precision is `TP/(TP+FP)`, while recall is `TP/(TP+FN)`. F1 is their harmonic mean: `2*precision*recall/(precision+recall)`. For actual labels `[1,1,0,0]` and predictions `[1,0,1,0]`, every cell has count one and all three scores equal `0.5`.

This exercise reports zero when a denominator is zero. That is an explicit reporting convention, not a discovery that the model has a measured zero recall in a dataset containing no positive examples. A production report should show support counts and mark undefined cases according to its chosen policy.

**Exercise.** Validate equally sized nonempty sequences of integer zero/one labels. Return the four counts and three scores. Verify perfect predictions, no predicted positives, no actual positives and a mixed case. Explain why booleans are rejected even though Python compares them equal to integer labels.

Thresholds turn model scores into decisions. Precision and recall can change sharply with the threshold and with class prevalence. Select the threshold on validation data using a stated cost or capacity constraint, then report performance on held-out data. Accuracy can be misleading on a rare class; F1 can also hide important costs and subgroup failures.

**Extension.** Compare thresholds on a fixed set of scores and calculate the resulting confusion matrices. State whether missing a positive or escalating a negative is more costly in your scenario. Avoid claiming that one aggregate score establishes real-world fairness, utility or reliability.

## Worked example

```python
from reference import classification_metrics

result = classification_metrics([1, 1, 0, 0], [1, 0, 1, 0])
print(result)
# Expected (numeric values may be represented as floats):
# {'tp': 1, 'fp': 1, 'fn': 1, 'tn': 1, 'precision': 0.5, 'recall': 0.5, 'f1': 0.5}
```

## Build and check

Edit [`exercises/05_classification_metrics.py`](../exercises/05_classification_metrics.py). The starter intentionally raises `NotImplementedError`; a fresh starter is supposed to fail until you implement it.

```bash
python3 check.py --exercise 05
python3 check.py --solutions
```

The [public cases](../cases/05_classification_metrics.json) make the contract inspectable. Passing them establishes only the tested behavior. Add your own edge cases and explain one limitation before considering the exercise complete. The [reference implementation](../reference.py) is available when you are ready to compare approaches.

## Source and further study

- [Primary documentation or supporting reference](https://scikit-learn.org/stable/modules/model_evaluation.html#precision-recall-f-measure-metrics)
- [Continue on InferenceAI](https://theinferenceai.tech/labs)

The explanation and code here are original InferenceAI teaching material. Source links provide further reading; they are not affiliations, copied lectures, or evidence of independent approval.
