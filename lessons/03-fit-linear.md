# 03 · Fit a model and keep evaluation separate

[Previous](./02-linear-gradient.md) · [Course index](../README.md#curriculum) · [Next](./04-knn-predict.md)

**Prerequisites:** Python functions and lists; introductory algebra. Complete Python for AI Engineers first if needed.

**Outcome:** Implement `fit_linear(x, y, learning_rate=0.1, steps=1000)` and explain its assumptions.

Gradient descent repeatedly subtracts `learning_rate * gradient` from the parameters. This lab starts the intercept and slope at zero and performs a fixed number of full-batch updates. The algorithm is deterministic because there is no shuffled minibatch order or random initialization.

For points `(0,1)` and `(1,3)`, the initial gradients are minus four for the intercept and minus three for the slope. A learning rate of `0.1` produces intercept `0.4` and slope `0.3` after one update. This one-step example is valuable: it checks the update direction and scale before convergence can hide an implementation mistake.

On the small line `y = 1 + 2*x`, the supplied test expects the fitted parameters to approach one and two. That does not establish that the method converges for every finite dataset or every positive learning rate. Feature scaling and curvature determine a stable step range; a large rate can diverge even on a convex objective.

**Exercise.** Implement the fixed-step optimizer using the previous lab's gradient. Validate a positive rate and a bounded positive step count. Explain why a finite final answer alone is not a convergence test. Plot or print training loss across updates in a separate experiment and investigate increases rather than deleting them.

Fit parameters only on training data. Use a validation set for choices such as learning rate and step count, then evaluate the chosen procedure once on a held-out test set. Repeatedly adjusting the procedure after reading the test result makes that test another validation set.

**Extension.** Compare gradient descent with the closed-form least-squares line on well-conditioned data. Add a constant-feature case and explain parameter non-identifiability. Real optimizers need stronger numeric handling, stopping criteria and reproducible artifacts than this deliberately small reference.

## Worked example

```python
from reference import fit_linear

result = fit_linear([0, 1], [1, 3], 0.1, 1)
print(result)
# Expected (numeric values may be represented as floats):
# {'intercept': 0.4, 'slope': 0.3}
```

## Build and check

Edit [`exercises/03_fit_linear.py`](../exercises/03_fit_linear.py). The starter intentionally raises `NotImplementedError`; a fresh starter is supposed to fail until you implement it.

```bash
python3 check.py --exercise 03
python3 check.py --solutions
```

The [public cases](../cases/03_fit_linear.json) make the contract inspectable. Passing them establishes only the tested behavior. Add your own edge cases and explain one limitation before considering the exercise complete. The [reference implementation](../reference.py) is available when you are ready to compare approaches.

## Source and further study

- [Primary documentation or supporting reference](https://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares)
- [Continue on InferenceAI](https://theinferenceai.tech/labs)

The explanation and code here are original InferenceAI teaching material. Source links provide further reading; they are not affiliations, copied lectures, or evidence of independent approval.
