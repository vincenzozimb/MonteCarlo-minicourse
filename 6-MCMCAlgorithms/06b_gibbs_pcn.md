# 6b. Gibbs sampling

<!-- > Companion notebook: [`06b_gibbs_pcn.ipynb`](06b_gibbs_pcn.ipynb) -->

> **Warning:** these notes are incomplete. For more details, see the
> handwritten notes (pdf) in the [main folder](../) of the repository.

Note 6a showed that Metropolis–Hastings (MH) works with **any** proposal
$q(y \mid x)$: the acceptance step does the correction. The art is to choose a
proposal adapted to the problem. This note presents a classic choice that
looks like a different algorithm but is a **special case of MH**: **Gibbs
sampling**, where the proposal is so good that it is always accepted. The note
ends with a pointer to another proposal of this kind, preconditioned
Crank–Nicolson, for Gaussian priors in many dimensions.

Notation as in note 6a: target $\pi(x) = \tilde\pi(x)/Z$, proposal
$q(y \mid x)$, acceptance
$\alpha = \min\big(1, \frac{\pi(y)\thinspace q(x\mid y)}{\pi(x)\thinspace q(y\mid x)}\big)$.


## 6.6 Gibbs sampling

### The algorithm

Split the state into components, $x = (x_1, \dots, x_d)$ (single variables or
blocks). The **full conditional** of component $i$ is its distribution given
all the others, $x_{-i}$:

$$
\pi(x_i \mid x_{-i}) \propto \tilde\pi(x_1, \dots, x_d) \quad \text{as a function of } x_i \text{ alone}.
$$

It needs no normalisation of $\pi$: keep only the factors of $\tilde\pi$ that
contain $x_i$. **Gibbs sampling** updates one component at a time, drawing it
**exactly** from its full conditional:

> for $i = 1, \dots, d$: draw $x_i \sim \pi(x_i \mid x_{-i})$, using the
> current values of all the other components.

One pass over all components is a **sweep**. The method needs the full
conditionals to be easy to sample: it shines for discrete variables (each
conditional is a short list of probabilities) and for Bayesian models with
**conjugate** priors (each conditional is a standard distribution). It was
popularised in image analysis by Geman and Geman (1984) and in Bayesian
statistics by Gelfand and Smith (1990).

### Gibbs is MH with acceptance 1

The update of component $i$ is an MH step with proposal

$$
q(y \mid x) = \pi(y_i \mid x_{-i}) \quad \text{if } y_{-i} = x_{-i}
\quad (\text{and 0 otherwise}) .
$$

Write $\pi(x) = \pi(x_i \mid x_{-i})\thinspace\pi(x_{-i})$, where $\pi(x_{-i})$ is
the marginal of the other components. Since $y_{-i} = x_{-i}$:

$$
\frac{\pi(y)\thinspace q(x \mid y)}{\pi(x)\thinspace q(y \mid x)}
= \frac{\pi(y_i \mid x_{-i})\thinspace\pi(x_{-i})\ \cdot\ \pi(x_i \mid x_{-i})}
       {\pi(x_i \mid x_{-i})\thinspace\pi(x_{-i})\ \cdot\ \pi(y_i \mid x_{-i})} = 1 .
$$

Every proposal is accepted. So each single update satisfies detailed balance
and leaves $\pi$ invariant. A remark about the coordinate sweep:

- A **systematic scan** ($i = 1, 2, \dots, d$ in order) leaves $\pi$ invariant
  but is in general not reversible; a **random scan** (choose $i$ at random)
  is reversible. Both are fine for MCMC (detailed balance is only a sufficient condition, not necessary).


### When Gibbs is slow: correlations

Take a bivariate Gaussian with unit variances and correlation $\rho$. The full
conditionals are

$$
x_1 \mid x_2 \sim \mathcal N\big(\rho\thinspace x_2,\ 1 - \rho^2\big), \qquad
x_2 \mid x_1 \sim \mathcal N\big(\rho\thinspace x_1,\ 1 - \rho^2\big) .
$$

Each update moves parallel to an axis, by a step of order $\sqrt{1-\rho^2}$.
When $\rho \to 1$ the target is a thin ellipse along the diagonal, and the chain
crawls along it in a staircase of tiny steps. The cure is to update strongly
correlated variables **together** (blocking), or to change variables so that
they are less correlated (reparametrisation).

If a full conditional cannot be sampled directly, its update can be replaced by
an MH step that targets that conditional (**Metropolis-within-Gibbs**): the
sweep still leaves $\pi$ invariant.

### Physics: the heat-bath algorithm

For the Ising model the full conditional of one spin depends only on
its neighbours, through the local field $h_k = \sum_{l\ \text{nn}\ k} s_l$:

$$
P(s_k = +1 \mid \text{rest}) = \frac{e^{h_k/T}}{e^{h_k/T} + e^{-h_k/T}}
= \frac{1}{1 + e^{-2h_k/T}} .
$$

Drawing $s_k$ from this distribution, regardless of its current value, is Gibbs
sampling. Physicists call it the **heat-bath** algorithm (or Glauber dynamics):
the spin is put in contact with a heat bath at temperature $T$, with its
neighbours fixed.


## 6.7 A pointer: preconditioned Crank–Nicolson

Many targets are a Gaussian "prior" times a non-Gaussian factor,
$\pi(x) \propto e^{-\Phi(x)}\ \mathcal N(x;\ 0, C)$, in a large dimension $d$:
a field reconstructed from a few noisy measurements (Bayesian inverse
problems), or a discretised path in physics. For these targets random-walk
Metropolis needs a step size that shrinks as the discretisation is refined (another instance of the curse of dimensionality).
The **preconditioned Crank–Nicolson (pCN)** proposal

$$
y = \sqrt{1 - \rho^2}\thinspace x + \rho\ \xi, \qquad \xi \sim \mathcal N(0, C),
\qquad 0 < \rho \le 1 ,
$$

It is reversible with respect
to the prior, so the prior cancels from the MH acceptance, which becomes
$\min\big(1,\ e^{\Phi(x) - \Phi(y)}\big)$, and the acceptance rate does not
degrade as $d \to \infty$. See Cotter, Roberts, Stuart and White (2013) in the
further reading.


## Summary

- MH works with any proposal; Gibbs sampling and pCN are particular examples of the general MH algorithm with non symmetric proposal $q(y \mid x)$.
- **Gibbs:** draw each component from its full conditional. It is MH with
  acceptance probability exactly 1. It needs conditionals that are easy to
  sample, and it is slow when the components are strongly correlated. In physics it is
  the **heat-bath** algorithm.
- **pCN:** for a Gaussian prior times a likelihood, a proposal reversible
  with respect to the prior, whose acceptance rate does not degrade with the
  dimension.

## Further reading

- C. P. Robert and G. Casella, *Monte Carlo Statistical Methods*, 2nd ed.,
  Springer (2004), chapters 9 and 10,
  [doi:10.1007/978-1-4757-4145-2](https://doi.org/10.1007/978-1-4757-4145-2).
- S. L. Cotter, G. O. Roberts, A. M. Stuart and D. White, *MCMC methods for
  functions: modifying old algorithms to make them faster*, Statistical
  Science **28**, 424 (2013),
  [doi:10.1214/13-STS421](https://doi.org/10.1214/13-STS421).
