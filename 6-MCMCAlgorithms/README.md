# Topic 6: MCMC algorithms

> **Warning:** the notes in this folder are incomplete. For more details, see
> the handwritten notes (pdf) in the [main folder](../) of the repository.

Topic 5 explained why a Markov chain with the right stationary distribution
can be used to compute averages. Here we build such chains. Everything starts
from the Metropolis–Hastings algorithm; Gibbs sampling is a special case of
it with a clever proposal; Langevin-based methods and Hamiltonian Monte Carlo
use the gradient of the target to move further.

## Learning goals

After this topic you should be able to:

- implement Metropolis–Hastings and choose a proposal adapted to the problem;
- tune the step size with the acceptance rate, estimate the autocorrelation
  time and the error bars from a run, and use several chains and $\hat R$ to
  detect a chain that has not converged;
- apply Metropolis to a particle in a double well and recognise
  metastability (Arrhenius law);
- show that Gibbs sampling is Metropolis–Hastings with a special proposal,
  and know when it is the right tool;
- explain how Langevin dynamics, MALA and HMC use the gradient, why ULA is
  biased, and how the scaling with dimension improves from RWM to MALA to HMC.

## Material

| # | File | Content |
|---|---|---|
| 1 | [`06a_metropolis_hastings.md`](06a_metropolis_hastings.md) | Theory: the Metropolis–Hastings algorithm, proposals, tuning and optimal acceptance rate, diagnostics ($\tau$, $\hat R$), a particle in a double well |
| 2 | [`06b_gibbs_pcn.md`](06b_gibbs_pcn.md) | Theory: Gibbs sampling as MH with acceptance 1, correlations, heat bath; a pointer to preconditioned Crank–Nicolson |
| 3 | [`06c_gradient_methods.md`](06c_gradient_methods.md) | Theory: Langevin dynamics and Fokker–Planck, ULA, MALA, a glimpse of Hamiltonian Monte Carlo; "which method when", a map of the whole course |

Read the three parts in order.

The lecture uses a single notebook,
[`06_metropolis_testing.ipynb`](06_metropolis_testing.ipynb): random-walk
Metropolis for a particle in a double well, with parameters to change and
re-run. It shows trace plots, burn-in and convergence, autocorrelation and the
choice of the step size, and the effect of the temperature (metastability,
Arrhenius law), and ends with a playground with all the parameters in one
cell.

---

Previous topic: [5. Markov chain Monte Carlo — Markov chains](../5-MarkovChains/)
