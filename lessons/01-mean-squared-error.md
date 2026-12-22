# 01 · A baseline loss you can calculate

[Course index](../README.md#curriculum) · [Next](./02-linear-gradient.md)

**Prerequisites:** Python functions and lists; introductory algebra. Complete Python for AI Engineers first if needed.

**Outcome:** Implement `mean_squared_error(actual, predicted)` and explain its assumptions.

A model score is meaningful only after its definition is fixed. Mean squared error is the average squared difference between a numeric target and a prediction: `MSE = sum((prediction - target)^2) / n`. The square removes sign and makes large errors contribute more heavily. It also means the loss has squared units.

For targets `[1, 3]` and predictions `[2, 1]`, the residuals are one and minus two. Their squares are one and four, so MSE is `2.5`. Dividing by the number of predictions is legitimate only after checking that target and prediction lengths match. Silently zipping unequal arrays can discard observations and produce an apparently valid result.

A constant mean predictor is a useful first baseline for squared-error regression. Compute its constant from training targets, then measure its loss on held-out targets. Calculating the baseline from the held-out mean uses information that would not be available when serving an unseen request.

**Exercise.** Implement the loss for nonempty equally sized finite sequences. Verify a perfect prediction, the hand calculation, a length mismatch, and an empty evaluation set. Explain why an empty evaluation should not report zero error.

MSE alone can hide a poor result on a small but important subgroup. Its sensitivity to large residuals may match an application cost or may be dominated by bad labels. Always inspect the target units, residual distribution and a deployment-relevant slice before deciding that a lower score is useful.

**Extension.** Compare MSE and mean absolute error on one large outlier. Calculate both by hand and explain which loss penalizes the outlier more. Keep the train/test protocol fixed while comparing them, and avoid treating the training objective as a substitute for application utility.

## Worked example

```python
from reference import mean_squared_error

result = mean_squared_error([1, 3], [2, 1])
print(result)
# Expected (numeric values may be represented as floats):
# 2.5
```

## Build and check

Edit [`exercises/01_mean_squared_error.py`](../exercises/01_mean_squared_error.py). The starter intentionally raises `NotImplementedError`; a fresh starter is supposed to fail until you implement it.

```bash
python3 check.py --exercise 01
python3 check.py --solutions
```

The [public cases](../cases/01_mean_squared_error.json) make the contract inspectable. Passing them establishes only the tested behavior. Add your own edge cases and explain one limitation before considering the exercise complete. The [reference implementation](../reference.py) is available when you are ready to compare approaches.

## Source and further study

- [Primary documentation or supporting reference](https://scikit-learn.org/stable/modules/model_evaluation.html#mean-squared-error)
- [Continue on InferenceAI](https://theinferenceai.tech/labs)

The explanation and code here are original InferenceAI teaching material. Source links provide further reading; they are not affiliations, copied lectures, or evidence of independent approval.
