# Topic 1: Pseudo-random numbers

Every Monte Carlo method starts from a stream of uniform random numbers. Here we
see where these numbers come from, and why they are **not** really random (and
why that is good news for reproducibility).

## Learning goals

After this topic you should be able to:

- explain what a pseudo-random number generator (PRNG) is: seed, state, period;
- implement a Linear Congruential Generator and explore how its period depends
  on the parameters;
- recognise that a long period and a flat histogram do not guarantee good
  randomness (RANDU);
- use NumPy's `Generator` reproducibly: seeding, saving and restoring the
  state.

## Material

| # | File | Content |
|---|---|---|
| 1 | [`01_pseudorandom_numbers.md`](01_pseudorandom_numbers.md) | Theory: true vs pseudo-random, period, LCG in detail, tour of modern generators, reproducibility best practices |
| 2 | [`01_pseudorandom_numbers.ipynb`](01_pseudorandom_numbers.ipynb) | Hands-on: build an LCG, watch the period emerge as parameters change, histograms and consecutive pairs, RANDU's planes, NumPy generators |

---

Next topic: [2. Sampling non-uniform distributions](../2-Sampling/)
