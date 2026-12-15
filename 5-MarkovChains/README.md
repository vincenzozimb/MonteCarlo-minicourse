# Topic 5: Markov chain Monte Carlo — Markov chains

> **Warning:** the notes in this folder are incomplete. For more details, see
> the handwritten notes (pdf) in the [main folder](../) of the repository.

Independent sampling fails in high dimensions. Markov chain Monte Carlo builds
the samples step by step instead, as a Markov chain whose long-run
distribution is the target. Here we see the idea and the theory of Markov
chains that makes it work; the algorithms are the next topic.

## Learning goals

After this topic you should be able to:

- explain why direct, rejection and importance sampling fail in high
  dimensions, and what MCMC gains and pays by moving locally;
- simulate a Markov chain from its transition matrix and compute its
  stationary distribution;
- distinguish global and detailed balance, and explain why detailed balance
  is the tool to build MCMC algorithms;
- recognise what can prevent convergence: reducible and periodic chains;
- compute error bars for time averages with the integrated autocorrelation
  time.

## Material

| # | File | Content |
|---|---|---|
| 1 | [`05_markov_chains.md`](05_markov_chains.md) | Theory: motivation and idea of MCMC, Markov chains, stationary distributions, global and detailed balance, what can prevent convergence (reducible and periodic chains), ergodic theorem and CLT for Markov chains |

---

Previous topic: [4. Variance reduction](../4-VarianceReduction/) ·
Next topic: [6. MCMC algorithms](../6-MCMCAlgorithms/)
