# 6c. Gradient-based MCMC: Langevin, MALA and a glimpse of HMC

<!-- > Companion notebook: [`06c_gradient_methods.ipynb`](06c_gradient_methods.ipynb) -->

> **Warning:** these notes are incomplete. For more details, see the
> handwritten notes (pdf) in the [main folder](../) of the repository.

Random-walk Metropolis proposes moves blindly, in random directions, and
lets the acceptance step sort them out. In high dimension almost every random
direction leads downhill in probability, so the steps must be tiny: $\tau$
grows like $d$ (note 6a). If we can compute the **gradient** of
$\log\tilde\pi$, we know which way is uphill and can propose better moves.
As in note 6a, $\pi(x) = \tilde\pi(x)/Z$.


## 6.8 Langevin dynamics

Consider a Brownian particle in the potential $U$, in the **overdamped**
regime (friction dominates inertia, as for a colloid in water). Its position
obeys the Langevin equation

$$
dX_t = -\nabla U(X_t)\thinspace dt + \sqrt {2 T} \thinspace dW_t
$$

with $W_t$ a Brownian motion (Wiener process). The drift pushes the particle
towards low energy, the noise spreads it out. Their
balance is exactly $\pi$: the density $\rho(x, t)$ of $X_t$ obeys the
**Fokker–Planck** (Smoluchowski) equation

$$
\frac{\partial\rho}{\partial t} = \nabla\cdot\big(\rho\thinspace\nabla U + T \nabla\rho\big)
$$

whose stationary solution is $\pi \propto e^{-\beta U} = \tilde\pi$: the
probability current $J=-\pi\thinspace\nabla U - T \nabla\pi$ vanishes, the continuous-time
analogue of detailed balance. Under mild conditions every initial density
converges to it. So the Langevin dynamics is a continuous-time Markov process
with stationary distribution $\pi$, which needs only $\nabla\log\tilde\pi$ (the normalization vanished in calculating the gradient).

### The unadjusted Langevin algorithm (ULA)

To simulate it, discretise time with step $h$ (Euler–Maruyama scheme):

$$
X_{t+1} = X_t + h\thinspace\nabla\log\pi(X_t) + \sqrt{2Th}\ \xi_t, \qquad \xi_t \sim \mathcal N(0, I) .
$$

This is a Markov chain that drifts uphill and diffuses. In physics it is the
standard way to simulate **Brownian dynamics**. As an MCMC method it has two
problems:

- **Bias.** The discretised chain does not have $\pi$ as its stationary
  distribution, only an approximation $\pi_h$ with an error of order $h$.
- **Instability.** The explicit step overshoots if $h$ is too large compared
  with the curvature of $U$.

ULA (and its variant with noisy gradients, stochastic gradient Langevin
dynamics) is still used when the bias is acceptable and the cost of an
accept/reject step is not. The main example is **Bayesian neural networks**: the posterior over millions of weights is sampled with gradient Langevin dynamics, while an exact accept/reject step would require the whole data set at every step.


## 6.9 The Metropolis-adjusted Langevin algorithm (MALA)

Use the ULA step as an MH **proposal** and let the acceptance step remove the
bias:

$$
y = x + h\thinspace\nabla\log\pi(x) + \sqrt{2Th}\ \xi,
\qquad
q(y \mid x) \propto \exp\Big(-\frac{|y - x - h\nabla\log\pi(x)|^2}{4Th}\Big) .
$$

The proposal is **not symmetric** (the drift at $x$ and at $y$ differ), so the
Hastings ratio is needed:

$$
\alpha = \min\left(1,\ \frac{\tilde\pi(y)\thinspace q(x \mid y)}{\tilde\pi(x)\thinspace q(y \mid x)}\right) .
$$

The chain now has exactly $\pi$ as stationary distribution, for any $h$; $h$
only controls the efficiency. The idea comes from chemical physics (Rossky,
Doll and Friedman, 1978: "Brownian dynamics as smart Monte Carlo"); the name
and the analysis from statistics (Roberts and Tweedie, 1996).

**Scaling with dimension.** For targets with $d$ independent components
(Roberts and Rosenthal, 1998), the optimal step is $h \propto d^{-1/3}$, with
an optimal **acceptance rate of 0.574**, and the number of steps per
independent sample grows like $d^{1/3}$, compared with $d$ for RWM. In 1000
dimensions that is a factor of about 100.

Practical remarks:

- each step needs $\nabla\log\tilde\pi$; in practice it is computed by
  **automatic differentiation**;
- as for RWM, a proposal with the shape of the target helps
  (preconditioning: replace $h$ by $hM$ in the drift and $2h$ by $2hM$ in the
  noise covariance, for a fixed matrix $M$);
- far in light tails the drift is huge, the proposal overshoots, and MALA can
  stay stuck there for a very long time. Start the chain in a
  reasonable region.


## 6.10 A glimpse of Hamiltonian Monte Carlo

Langevin moves are still **diffusive**: the noise is fresh at each step, so
the chain forgets its direction and covers a distance that grows only like the
square root of the number of steps. To travel far in a single proposal we
need **inertia**. The idea of Hamiltonian (or Hybrid) Monte Carlo (HMC) is to
borrow it from classical mechanics.

**Add momenta.** Introduce an auxiliary momentum $p \in \mathbb R^d$ and the
Hamiltonian of a particle in the potential $U$,

$$
H(x, p) = U(x) + \tfrac12\thinspace|p|^2 , \qquad
\tilde\pi(x, p) = e^{-H(x, p)} = \tilde\pi(x)\thinspace e^{-|p|^2/2} .
$$

This is the canonical (Boltzmann) distribution of the particle. Its marginal in
$x$ is $\pi$, and $p$ is just an independent Gaussian. We sample $(x, p)$ and
throw $p$ away.

**Use Hamilton's equations as a proposal.**
$\dot x = \partial H/\partial p = p$, $\dot p = -\partial H/\partial x = -\nabla U(x)$.
Run them for a time $T$ from $(x, p)$ to $(x', p')$, and propose $(x', -p')$.
Three facts of analytical mechanics make this an excellent MH proposal:

1. **Energy conservation.** $H(x', p') = H(x, p)$, so $\tilde\pi$ is the same
   at the start and at the end: the acceptance probability is 1.
2. **Liouville's theorem.** The flow preserves volume in phase space, so a
   deterministic proposal needs no Jacobian factor in the acceptance.
3. **Time reversibility.** Flipping the momentum and running the dynamics again
   brings $(x', -p')$ back to $(x, -p)$: the proposal is its own inverse, which
   is what detailed balance needs.

The result is a proposal that moves far along a level set of $H$ and is always
accepted. Between trajectories the momentum is **redrawn** from
$\mathcal N(0, I)$, a Gibbs step for $p$ that changes the energy, like the
contact with a heat bath. Without it the chain would stay on one energy surface.

**Discretise.** Hamilton's equations cannot be solved exactly, so they are
integrated with the **leapfrog** (Störmer–Verlet) scheme, with $L$ steps of
size $\varepsilon$:

$$
p \leftarrow p - \tfrac\varepsilon2\nabla U(x), \qquad
x \leftarrow x + \varepsilon\thinspace p, \qquad
p \leftarrow p - \tfrac\varepsilon2\nabla U(x) .
$$

Leapfrog is a **symplectic** integrator: each of the three substeps is a shear
of phase space, so it preserves volume **exactly**, and it is exactly
reversible. Energy is not exactly conserved, but its error stays bounded, of
order $\varepsilon^2$, even over very long trajectories (a naive Euler scheme
instead drifts away). The small remaining error is
corrected by the MH acceptance, $\min(1, e^{-\Delta H})$.

Some facts worth knowing:

- with a single leapfrog step, HMC **is** MALA;
- the step must scale like $d^{-1/4}$, with optimal acceptance rate about
  0.65: even better than MALA;
- choosing the trajectory length is the hard part. The **No-U-Turn sampler**
  (NUTS) chooses it automatically, and is the default algorithm of many simulation software and packages (like Stan and PyMC);
- HMC was invented in **lattice QCD** (Duane, Kennedy, Pendleton and Roweth,
  1987), where it is still the main algorithm, and imported into statistics by
  Neal.


## Summary

- **Langevin dynamics** $dX = \nabla\log\pi\thinspace dt + \sqrt{2T}\thinspace dW$ (overdamped
  Brownian motion in the potential $U = -T\log\tilde\pi$) has stationary
  distribution $\pi$, by the Fokker–Planck equation.
- **ULA**, its Euler discretisation, has an $O(h)$ bias and can be unstable.
- **MALA** uses the ULA step as an MH proposal: exact for any $h$, optimal
  acceptance 0.574, cost $\propto d^{1/3}$ instead of $d$ for RWM.
- **HMC** adds momenta and uses Hamiltonian dynamics as a proposal. Energy
  conservation, Liouville's theorem and reversibility make it a long-distance
  proposal with high acceptance; the leapfrog integrator keeps these
  properties after discretisation.

| method | uses gradient | exact | step scaling | optimal acceptance |
|---|---|---|---|---|
| RWM | no | yes | $d^{-1/2}$ | 0.234 |
| ULA | yes | no ($O(h)$ bias) | — | — |
| MALA | yes | yes | $d^{-1/3}$ | 0.574 |
| HMC | yes | yes | $d^{-1/4}$ | ≈ 0.65 |

## Which method when: a map of the course

The table collects all the methods covered in this repository and the situations where
each one is the natural first choice.

| situation | method | where |
|---|---|---|
| 1D target with an invertible CDF | inverse transform | note 2 |
| low-dimensional density with a good envelope | rejection sampling | note 2 |
| smooth integrand in 1–3 dimensions | quadrature on a grid | note 3 |
| expectation under a distribution we can sample directly | plain Monte Carlo, error $\sigma/\sqrt n$ | note 3 |
| rare events, peaked integrands | importance sampling | note 4 |
| target known up to $Z$, low dimension, good proposal | self-normalised IS (+ SIR for samples); also estimates $Z$ | note 4 |
| target known up to $Z$, high dimension, no gradient | random-walk Metropolis, acceptance ≈ 0.234 | note 6a |
| full conditionals easy to sample (discrete, conjugate) | Gibbs sampling / heat bath | note 6b |
| Gaussian prior × likelihood | pCN | note 6b |
| smooth target, gradient available | MALA; HMC/NUTS (e.g. Stan, PyMC) | note 6c |
| any MCMC output | error bar $\sigma\sqrt{\tau/n}$, blocking, several chains and $\hat R$ | notes 5, 6a |
| several modes separated by barriers | detect with several chains and $\hat R$; tempering methods (not covered) | note 6a |

## Further reading

- R. M. Neal, *MCMC using Hamiltonian dynamics*, in *Handbook of Markov Chain
  Monte Carlo*, Chapman & Hall/CRC (2011),
  [arXiv:1206.1901](https://arxiv.org/abs/1206.1901).
- G. O. Roberts and R. L. Tweedie, *Exponential convergence of Langevin
  distributions and their discrete approximations*, Bernoulli **2**, 341 (1996).
- S. Duane, A. D. Kennedy, B. J. Pendleton and D. Roweth, *Hybrid Monte Carlo*,
  Phys. Lett. B **195**, 216 (1987).
- M. Betancourt, *A conceptual introduction to Hamiltonian Monte Carlo* (2017),
  [arXiv:1701.02434](https://arxiv.org/abs/1701.02434).
- M. Welling and Y. W. Teh, *Bayesian learning via stochastic gradient Langevin
  dynamics*, Proceedings of the 28th International Conference on Machine
  Learning (ICML), 681 (2011).
