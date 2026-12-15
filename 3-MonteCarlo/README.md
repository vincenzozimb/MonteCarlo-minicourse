# Topic 3: Monte Carlo methods

Why can random samples compute deterministic quantities? Here we see the ideas
and motivations behind Monte Carlo methods: from samples to distributions
(Glivenko–Cantelli), Monte Carlo integration, and the curse of dimensionality.

## Learning goals

After this topic you should be able to:

- explain why samples can be used to estimate properties of a distribution
  (Glivenko–Cantelli, plug-in principle);
- compute integrals by Monte Carlo with error bars;
- explain why Monte Carlo wins over grid methods in many dimensions, and how
  high dimensions still make naive sampling hard (curse of dimensionality).

## Material

| # | File | Content |
|---|---|---|
| 1 | [`03_monte_carlo_methods.md`](03_monte_carlo_methods.md) | Theory: what Monte Carlo is, Glivenko–Cantelli and the plug-in principle, Monte Carlo integration, curse of dimensionality |
| 2 | [`03_monte_carlo_methods.ipynb`](03_monte_carlo_methods.ipynb) | Hands-on: empirical CDF and DKW band, plug-in estimates, estimating π, error bars and their coverage, Monte Carlo vs grid in $d$ dimensions, volume in the corners, thin shells and concentration of distances |

The notebook ends with a short list of exercises. Solutions:
[`03_monte_carlo_methods_solutions.ipynb`](../Solutions/03_monte_carlo_methods_solutions.ipynb).

---

Previous topic: [2. Sampling non-uniform distributions](../2-Sampling/) ·
Next topic: [4. Variance reduction](../4-VarianceReduction/)
