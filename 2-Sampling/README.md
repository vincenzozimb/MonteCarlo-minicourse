# Topic 2: Sampling non-uniform distributions

A PRNG gives uniform numbers in $[0, 1)$, but a simulation needs samples from
many other distributions. Here we see the three classic methods to transform
uniform numbers into samples from a target distribution.

## Learning goals

After this topic you should be able to:

- sample non-uniform distributions with the inverse transform method
  (continuous and discrete);
- generate Gaussian numbers with the Box–Muller transform;
- use rejection sampling, and relate its efficiency to the envelope.

## Material

| # | File | Content |
|---|---|---|
| 1 | [`02_sampling_distributions.md`](02_sampling_distributions.md) | Theory: inverse transform, Box–Muller, rejection sampling |
| 2 | [`02_sampling_distributions.ipynb`](02_sampling_distributions.ipynb) | Hands-on: exponential and discrete sampling, Gaussian numbers, accept–reject with different envelopes |

The notebook ends with a short list of exercises. Solutions:
[`02_sampling_distributions_solutions.ipynb`](../Solutions/02_sampling_distributions_solutions.ipynb).

---

Previous topic: [1. Pseudo-random numbers](../1-PseudoRandom/) ·
Next topic: [3. Monte Carlo methods](../3-MonteCarlo/)
