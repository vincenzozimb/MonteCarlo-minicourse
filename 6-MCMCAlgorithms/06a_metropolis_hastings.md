# 6a. The Metropolis–Hastings algorithm

<!-- > Companion notebook: [`06a_metropolis_hastings.ipynb`](06a_metropolis_hastings.ipynb) -->

> **Warning:** these notes are incomplete. For more details, see the
> handwritten notes (pdf) in the [main folder](../) of the repository.

Note 5 explained why a Markov chain with stationary distribution $p$ can be
used to compute averages over $p$, and that **detailed balance** is the
simplest way to make $p$ stationary. This note gives the general recipe to
build such a chain, the **Metropolis–Hastings** (MH) algorithm, then shows how
to tune it and how to check its output, and applies it to two classic problems
of statistical physics.

As in note 5, the target is $\pi(x) = \tilde\pi(x)/Z$, known only up to $Z$.
The states can be discrete or continuous; for continuous states, sums over
states become integrals and probabilities become densities.


## 6.1 The algorithm

Choose a **proposal** $q(y \mid x)$: the probability (or density) of
suggesting $y$ as the next state when the chain is at $x$. It must be easy to
sample: for example, a small random displacement of $x$. From the current
state $X_t = x$:

**1.** **propose** $y \sim q(y \mid x)$;

**2.** compute the **acceptance probability**

$$
\alpha(y \mid x) = \min\left(1,\ \frac{\tilde\pi(y)\thinspace q(x \mid y)}{\tilde\pi(x)\thinspace q(y \mid x)}\right) ;
$$

**3.** with probability $\alpha$ **accept**: $X_{t+1} = y$. Otherwise **reject**:
$X_{t+1} = x$.

In practice step 3 is: draw $u \sim U(0, 1)$ and accept if $u \lt \alpha$.

That is all. A few remarks:

- Only the **ratio** $\tilde\pi(y)/\tilde\pi(x)$ enters: $Z$ is not needed.
- A rejection is not a lost step: the chain **stays** at $x$, and $x$ is
  counted **again** in the averages. Discarding rejected steps gives wrong
  results.
- Work with logarithms: accept if $\log u \lt \log\tilde\pi(y) - \log\tilde\pi(x) + \log q(x\mid y) - \log q(y \mid x)$. In the example of a physics application, ratios of tiny Boltzmann factors overflow or underflow; differences of energies do not.
- If $y$ is outside the support of $\pi$, $\tilde\pi(y) = 0$ and the move is
  always rejected. Constraints are therefore handled for free.

### Why it works: detailed balance

> see handwritten notes

For the convergence theorems of note 5 we also need:

- **irreducibility**: $q$ must be able to reach every region where $\pi \gt 0$
  (e.g. a Gaussian displacement);
- **aperiodicity**: guaranteed as soon as some moves are rejected, since the
  chain can then stay put.

### Variants

**Metropolis** (1953): for a **symmetric** proposal, $q(y \mid x) = q(x \mid y)$,
the $q$'s cancel,

$$
\alpha = \min\left(1, \frac{\tilde\pi(y)}{\tilde\pi(x)}\right) .
$$

Moves to more probable states are always accepted; moves to less probable
states are accepted with probability equal to the ratio. For a Boltzmann
distribution, $\alpha = \min(1, e^{-\beta\thinspace\Delta E})$.

**Hastings** (1970) generalised it to asymmetric proposals, adding the ratio
$q(x \mid y)/q(y \mid x)$, which compensates for a proposal that goes more
easily in one direction than in the other.


## 6.2 Choosing the proposal

- **Random-walk Metropolis (RWM):** $y = x + \sigma\thinspace\xi$, $\xi \sim \mathcal N(0, I)$.
  Symmetric, local, needs nothing but $\tilde\pi$. The step size $\sigma$ must
  be tuned (section 6.3). It is the default choice and the reference to beat.
- **Independence sampler:** $q(y \mid x) = q(y)$, independent of the current
  point. The acceptance ratio becomes $w(y)/w(x)$ with $w = \tilde\pi/q$: the
  importance weights of note 4. It works well only if $q$ is close to $\pi$,
  with heavier tails; otherwise the chain gets stuck for a long time on any
  point with a large weight.
- **Special cases with a clever proposal** (note 6b): Gibbs sampling, where
  the proposal is always accepted, and the preconditioned Crank–Nicolson
  proposal for high-dimensional Gaussian priors.
- **Proposals that use the gradient** of $\log\tilde\pi$ (note 6c): MALA and
  Hamiltonian Monte Carlo.


## 6.3 Tuning the step size

For RWM the step size $\sigma$ controls a trade-off:

- **$\sigma$ too small:** almost every move is accepted, but the chain moves
  by tiny steps. It explores like a slow random walk: large $\tau$.
- **$\sigma$ too large:** the proposals jump far, into regions of low
  probability, and are almost always rejected. The chain stays put for many
  steps: large $\tau$ again.

The best $\sigma$ is in between. Since the acceptance rate is easy to measure
and $\tau$ is not, the acceptance rate is used as a guide. A classic result
(Roberts, Gelman and Gilks, 1997): for targets made of $d$ independent
components, as $d \to \infty$ the optimal step is $\sigma \approx 2.38/\sqrt d$
(in units of the width of the target) and the optimal **acceptance rate is
0.234**.

> **Rule of thumb for RWM:** tune $\sigma$ so that 20–50% of the moves are
> accepted. An acceptance rate of 95% or of 1% means a badly tuned chain.

Two consequences:

- the step must shrink like $d^{-1/2}$, so RWM needs $\tau \propto d$ steps to
  produce an independent sample. Methods that use the gradient do better
  (note 6c);
- the rule is about the **scale** of the proposal. If the target is very
  elongated in some directions, no single $\sigma$ is good for all of them:
  the proposal should have the shape of the target (preconditioning).

The step can be tuned automatically, but **only during the burn-in**: a
proposal that keeps adapting to the past of the chain breaks the Markov
property, and the stationary distribution is no longer guaranteed. Tune, then
freeze, then collect samples.


## 6.4 Diagnostics: is the output trustworthy?

An MCMC run always returns numbers. Whether they mean anything must be
checked.

**Trace plots.** Plot $h(X_t)$ against $t$. A healthy chain looks like
stationary noise. Trends show that the burn-in is not
over; long flat segments show many rejections; jumps between levels show
metastability.

**Integrated autocorrelation time.** Estimate $\rho_k$ from the run and sum
it:

$$
\hat\tau = 1 + 2\sum_{k=1}^{M}\hat\rho_k .
$$

The sum must be **truncated**:
for large $k$ the estimates $\hat\rho_k$ are pure noise, and summing all of
them gives garbage. A standard choice (Sokal) is the smallest window $M$ with
$M \ge 5\thinspace\hat\tau\left(M\right)$. The error bar of the average is then

$$
\hat\sigma\sqrt{\hat\tau/n},
$$

and $\left.n/\hat\tau\right.$ is the effective sample size. The run should be much longer
than $\tau$ (say $n \gt 100\thinspace\tau$), otherwise $\hat\tau$ itself is unreliable.

**Batch means.** Alternatively, cut the run into $B$ batches much longer than
$\tau$: the batch averages are almost independent, and their spread gives
the error bar directly. Physicists call the same
method **blocking** (or binning) **analysis** (Flyvbjerg and Petersen, 1989),
and repeat it for block lengths $L = 1, 2, 4, 8, \dots$: the estimated error
grows with $L$, starting from the naive $\sigma/\sqrt n$, and reaches a
**plateau** at the correct value $\sigma\sqrt{\tau/n}$ once $L \gg \tau$.
The plateau is the error bar.

**Thinning**, keeping only every $k$-th state, does **not** make the estimate
more accurate. It throws information away: the average over all the states
always has an error at least as small, and the effective sample size of the
thinned chain is at most that of the full one. Its only use is to save memory
or disk when the chain must be stored.

**Multiple chains and $\hat R$.** Run $m$ chains from **different, dispersed**
starting points. If they have converged, they sample the same distribution:
the variance **between** the chain means must be consistent with the
variance **within** each chain. The Gelman–Rubin statistic, for chains of
length $n$ with means $\bar h_j$ and variances $s_j^2$, is

$$
W = \frac1m\sum_j s_j^2, \qquad
\frac Bn = \frac{1}{m-1}\sum_j \big(\bar h_j - \bar h\big)^2, \qquad
\hat R = \sqrt{\frac{\frac{n-1}{n}\thinspace W + \frac Bn}{W}} .
$$

$\hat R \approx 1$ is required (modern practice: $\hat R \lt 1.01$); a value
well above 1 shows that the chains have not mixed.

> **Diagnostics can prove that a chain has not converged, never that it has.**
> A chain stuck in one mode of a multimodal target (metastability)
> passes every test computed from its own samples. Several chains from
> dispersed starts are the best protection.


## 6.5 Examples from physics

### A particle in a potential

Sampling the Boltzmann distribution of a classical particle,
$\tilde\pi(x) = e^{-\beta V(x)}$, with RWM needs only energy differences:

$$
\alpha = \min\big(1,\ e^{-\beta\thinspace[V(y) - V(x)]}\big) .
$$

For the double well $V(x) = (x^2 - 1)^2$ (notebook 4) the two minima at
$x = \pm1$ are separated by a barrier $\Delta V = 1$. A local chain crosses it
only by climbing through states of relative probability $e^{-\beta\Delta V}$,
so the number of steps between crossings grows roughly like $e^{\beta\Delta V}$,
as the Arrhenius law of chemical kinetics. At low temperature the chain is
metastable, exactly as the nearly reducible chain of note 5, and only
diagnostics with several chains could reveal it.


## Summary

- **Metropolis–Hastings:** propose $y \sim q(y \mid x)$, accept with probability
  $\min\big(1, \frac{\tilde\pi(y)q(x\mid y)}{\tilde\pi(x)q(y\mid x)}\big)$,
  otherwise stay (and count $x$ again). It satisfies detailed balance for any
  proposal and needs $\tilde\pi$ only up to $Z$.
- **Random-walk Metropolis** is the default; the **independence sampler**
  links MCMC with importance weights.
- **Tuning:** too small and too large steps both give a large $\tau$. For RWMH, aim at an
  acceptance rate of about 0.234 (0.44 in 1D). Adapt only during burn-in.
- **Diagnostics:** trace plots, $\hat\tau$ with a truncated window and the error
  bar $\hat\sigma\sqrt{\hat\tau/n}$, several chains and $\hat R$. They can
  detect problems, not certify convergence.
- **Physics:** Boltzmann sampling needs only energy differences; local moves
  suffer from barriers (Arrhenius) and from critical slowing down in the presence of phase transitions (not covered).

## Further reading

- **Metropolis et al. (1953):** "[Equation of State Calculations by Fast Computing Machines](https://doi.org/10.1063/1.1699114)," *The Journal of Chemical Physics*, vol. 21, no. 6, pp. 1087–1092, June 1953.

- C. P. Robert and G. Casella, *Monte Carlo Statistical Methods*, 2nd ed.,
  Springer (2004), chapters 7 and 12,
  [doi:10.1007/978-1-4757-4145-2](https://doi.org/10.1007/978-1-4757-4145-2).
- W. K. Hastings, *Monte Carlo sampling methods using Markov chains and their
  applications*, Biometrika **57**, 97 (1970),
  [doi:10.1093/biomet/57.1.97](https://doi.org/10.1093/biomet/57.1.97).
- G. O. Roberts, A. Gelman and W. R. Gilks, *Weak convergence and optimal
  scaling of random walk Metropolis algorithms*, Ann. Appl. Probab. **7**, 110
  (1997), [doi: 10.1214/aoap/1034625254](https://projecteuclid.org/journals/annals-of-applied-probability/volume-7/issue-1/Weak-convergence-and-optimal-scaling-of-random-walk-Metropolis-algorithms/10.1214/aoap/1034625254.full).
- Gelman, A., Roberts, G.O. and Gilks, W.R. (1996) Efficient Metropolis Jumping Rules. In: Bernardo, J.M., et al., Eds., Bayesian Statistics 5, Oxford University Press, 599-608.
https://doi.org/10.1093/oso/9780198523567.003.0038

