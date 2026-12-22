# 02 · Derive and check a gradient

[Previous](./01-mean-squared-error.md) · [Course index](../README.md#curriculum) · [Next](./03-fit-linear.md)

**Prerequisites:** Python functions and lists; introductory algebra. Complete Python for AI Engineers first if needed.

**Outcome:** Implement `linear_gradient(x, y, intercept, slope)` and explain its assumptions.

Consider a one-feature linear predictor `prediction = intercept + slope*x`. Under mean squared error, the intercept gradient is `2/n * sum(prediction-y)` and the slope gradient is `2/n * sum((prediction-y)*x)`. Both derivatives use the same residual. The input factor in the slope derivative follows from the chain rule, not from an arbitrary weighting choice.

At intercept and slope zero for points `(1, 3)` and `(2, 5)`, residuals are minus three and minus five. The intercept gradient is minus eight. The slope gradient is `(-3*1 + -5*2) = -13`, because `2/n` is one here. Moving a small distance opposite either negative gradient increases that parameter.

A gradient can have the correct shape and the wrong sign. Compare analytic derivatives with central finite differences: `(loss(theta+epsilon)-loss(theta-epsilon))/(2*epsilon)`. Use moderate finite inputs and test a point away from an optimum. At an optimum, a buggy implementation returning zero everywhere could pass.

**Exercise.** Return both derivatives as named fields. Compare them to the hand result and to finite differences for several nontrivial parameter pairs. Use the same loss normalization in both calculations. A missing factor of two changes the derivative even if a smaller effective learning rate later masks the error.

Finite differences are a diagnostic with numerical limits. Very small epsilon causes cancellation, while large epsilon can approximate the wrong local slope for nonlinear objectives. This smooth quadratic is intentionally simple enough to see the issue without an autodifferentiation library.

**Extension.** Add a squared-slope regularizer and derive its contribution. State whether the intercept is regularized. Check that the implementation and written objective agree, rather than borrowing a derivative from a different normalization convention.

## Worked example

```python
from reference import linear_gradient

result = linear_gradient([1, 2], [3, 5], 0, 0)
print(result)
# Expected (numeric values may be represented as floats):
# {'intercept': -8, 'slope': -13}
```

## Build and check

Edit [`exercises/02_linear_gradient.py`](../exercises/02_linear_gradient.py). The starter intentionally raises `NotImplementedError`; a fresh starter is supposed to fail until you implement it.

```bash
python3 check.py --exercise 02
python3 check.py --solutions
```

The [public cases](../cases/02_linear_gradient.json) make the contract inspectable. Passing them establishes only the tested behavior. Add your own edge cases and explain one limitation before considering the exercise complete. The [reference implementation](../reference.py) is available when you are ready to compare approaches.

## Source and further study

- [Primary documentation or supporting reference](https://cs229.stanford.edu/main_notes.pdf)
- [Continue on InferenceAI](https://theinferenceai.tech/labs)

The explanation and code here are original InferenceAI teaching material. Source links provide further reading; they are not affiliations, copied lectures, or evidence of independent approval.
