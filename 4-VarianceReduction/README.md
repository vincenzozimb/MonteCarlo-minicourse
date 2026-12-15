# Topic 4: Variance reduction

The Monte Carlo error is $\sigma/\sqrt{n}$: instead of buying more samples, we
can make $\sigma$ smaller. Here we see the idea of variance reduction, and the
most important technique for what follows: importance sampling.

## Learning goals

After this topic you should be able to:

- name the properties we want from an estimator (unbiasedness, consistency,
  efficiency, sufficiency) and explain why;
- reduce the variance of a Monte Carlo estimate with importance sampling, and
  recognise a bad proposal (light tails);
- use self-normalised importance sampling for targets known up to a constant,
  and judge the weights with the effective sample size;
- turn weighted samples into unweighted ones with sampling importance
  resampling.

## Material

| # | File | Content |
|---|---|---|
| 1 | [`04_variance_reduction.md`](04_variance_reduction.md) | Theory: properties of estimators, why variance reduction, importance sampling, self-normalised importance sampling, effective sample size, sampling importance resampling, weight degeneracy |
| 2 | [`04_variance_reduction.ipynb`](04_variance_reduction.ipynb) | Hands-on: rare-event probability, choice of the proposal, light-tailed proposals, self-normalised IS for a double well and its bias, sampling importance resampling, weight degeneracy in high dimensions |

The notebook ends with a short list of exercises. Solutions:
[`04_variance_reduction_solutions.ipynb`](../Solutions/04_variance_reduction_solutions.ipynb).

---

Previous topic: [3. Monte Carlo methods](../3-MonteCarlo/) ·
Next topic: [5. Markov chain Monte Carlo — Markov chains](../5-MarkovChains/)
