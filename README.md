# MonteCarlo-minicourse
Material for a minicourse on Monte Carlo methods. 

Course on "Metodi Probabilistici per la Fisica", prof. Pietro Rotondo, bachelor degree in Physics, University of Parma.

## Contents

The handwritten notes are in the file [MCMC-lectures.pdf](MCMC-lectures.pdf)

One folder per topic, in suggested order. Each folder contains theory notes
(`.md`). Topics 1–4 also have a companion notebook (`.ipynb`), and those of
topics 2–4 end with exercises. Topic 6 has the notebook used in the lecture.
The notes of topics 5 and 6 are incomplete: for more details, see the
handwritten notes (pdf) in the main folder of the repository.

1. [`1-PseudoRandom/`](1-PseudoRandom/) — pseudo-random number generators,
   period, the LCG and RANDU, reproducibility with NumPy.
2. [`2-Sampling/`](2-Sampling/) — sampling non-uniform distributions: inverse
   transform, Box–Muller, rejection sampling.
3. [`3-MonteCarlo/`](3-MonteCarlo/) — the ideas behind Monte Carlo methods:
   Glivenko–Cantelli, Monte Carlo integration, curse of dimensionality.
4. [`4-VarianceReduction/`](4-VarianceReduction/) — variance reduction:
   importance sampling, self-normalised importance sampling, resampling.
5. [`5-MarkovChains/`](5-MarkovChains/) — the idea of Markov chain Monte
   Carlo and the theory of Markov chains: stationarity, detailed balance,
   convergence, autocorrelation time.
6. [`6-MCMCAlgorithms/`](6-MCMCAlgorithms/) — MCMC algorithms, in three
   parts: (a) Metropolis–Hastings, tuning and diagnostics, a particle in a
   double well; (b) Gibbs sampling as a special case;
   (c) gradient-based methods: Langevin, MALA, a glimpse of HMC. The end of
   note 6c has a table that summarises which method to use when. The lecture
   notebook runs random-walk Metropolis on the double well.

Solutions to the notebook exercises are in [`Solutions/`](Solutions/):

- [topic 2](Solutions/02_sampling_distributions_solutions.ipynb)
- [topic 3](Solutions/03_monte_carlo_methods_solutions.ipynb)
- [topic 4](Solutions/04_variance_reduction_solutions.ipynb)

---

Please notice that this repository is not final and will be updated and completed in the future.
If you have any questions or would like to report any typos or errors, please send an email to vincenzo.zimbardo@unipr.it

## Setup

All the material runs in a single conda environment defined in [`env.yml`](env.yml):

```bash
conda env create -f env.yml
conda activate mc
```

The notebooks are stored with their outputs, so they can also be read directly
on GitHub without running them.
