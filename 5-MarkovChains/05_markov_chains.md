# 5. Markov chain Monte Carlo: ideas and Markov chains

<!-- > Companion notebook: [`05_markov_chains.ipynb`](05_markov_chains.ipynb) -->

> **Warning:** these notes are incomplete. For more details, see the
> handwritten notes (pdf) in the [main folder](../) of the repository.

Up to now every method produced **independent** samples: directly (notes 1
and 2), or as independent samples from a proposal corrected by weights
(note 4). Note 4 ended with a problem: in high dimensions the importance
weights degenerate. This note introduces the idea that solves it, **Markov
chain Monte Carlo** (MCMC), and the theory of Markov chains that explains why
it works. The algorithms themselves (Metropolis–Hastings, Gibbs sampling) are
the subject of the next topic.


## 5.1 Why we need something new

The typical target of a modern Monte Carlo calculation has two features:

- it is known only **up to a constant**, $\left.p(x) = \tilde p(x)/Z\right.$: a Boltzmann
  distribution $e^{-\beta E(x)}/Z$, or a Bayesian posterior;
- it lives in **many dimensions**: the positions of $N$ particles
  ($d = 3N$), the spins of a lattice, the parameters of a statistical model.

The methods we have seen so far do not scale to this situation:

- **Inverse transform** (note 2) needs the inverse of the CDF. In more than
  one dimension, and without $Z$, it is not available.
- **Rejection sampling** (note 2) accepts a fraction $1/M$ of the proposals,
  where $M = \sup_x p(x)/q(x)$. For the target $\mathcal N(0, I_d)$ and the
  envelope $\mathcal N(0, s^2 I_d)$, $M = s^d$. With $s = 1.2$ the acceptance
  rate is 0.16 in 10 dimensions, $1.2\times10^{-8}$ in 100 and
  $7\times10^{-80}$ in 1000.
- **Importance sampling** (note 4) has the same problem in another form: the
  effective sample size decays exponentially with $d$.

The reason is always the same. All these methods draw each sample **from
scratch**, from a fixed distribution, and in high dimensions the region where
$p$ is large is a tiny part of the space (the curse of dimensionality of
note 3). A fixed proposal almost never hits it.

Enumerating the states is not an option either. A $10\times10$ lattice of
spins $\pm1$ (the Ising model) has $2^{100} \approx 10^{30}$ configurations.


## 5.2 The idea of Markov chain Monte Carlo

Finding the important region **at random** is hard. But **once we are
there**, a point nearby is likely to be important too. MCMC exploits this: it
builds the samples **step by step**, each one a small random modification of
the previous one,

$$
X_0 \ \to\  X_1 \ \to\  X_2 \ \to\  \cdots,
$$

with the rule for the next step depending only on the current point. Such a
sequence is a **Markov chain**. The rule is designed so that, after many
steps, the chain visits each region with the right frequency: the
distribution of $X_t$ approaches $p$. Expectations are then estimated by
**time averages** along the chain:

$$
\hat I_n = \frac1n \sum_{t=1}^{n} h(X_t) \ \longrightarrow\  \mathbb{E}_p[h(X)] .
$$

The gains:

- the chain stays in the important region once it has found it, whatever the
  dimension;
- the rules we will build need only **ratios** $p(y)/p(x)$, in which the
  unknown $Z$ cancels.

The price:

- the samples are **correlated**: $X_{t+1}$ is close to $X_t$. $n$ correlated
  samples carry less information than $n$ independent ones;
- the chain starts from an arbitrary $X_0$, not from $p$: the first part of
  the chain (the **burn-in**) is not representative;
- it is hard to know when the chain has explored enough.

The method was introduced by **Metropolis, Rosenbluth, Rosenbluth, Teller and
Teller** (1953) to compute the equation of state of a system of hard disks on
the MANIAC computer at Los Alamos, and generalised by **Hastings** (1970). In
the 1990s it became the standard tool of Bayesian statistics.

To use it we need answers to three questions, which the theory of Markov
chains provides:

1. Does the chain have an **invariant** distribution, and is it $p$?
2. Does the distribution of $X_t$ **converge** to it, from any starting
   point?
3. Do the time averages converge to $\mathbb{E}_p[h]$, and **how large is the
   error**?


## 5.3 Markov chains

### Definition

A sequence of random variables $X_0, X_1, \dots$ taking values in a finite set
of states $\lbrace1, \dots, K\rbrace$ is a **Markov chain** if the next state depends on
the past only through the present:

$$
P(X_{t+1} = i \mid X_t = j, X_{t-1}, \dots, X_0) = P(X_{t+1} = i \mid X_t = j) = P_{ij} .
$$

We consider only **time-homogeneous** chains, where $P_{ij}$ does not depend
on $t$. The numbers $P_{ij}$ form the **transition matrix** $P$:
$P_{ij}$ is the probability of a jump **from $j$ to $i$**. Each column is a
probability distribution (where to go from $j$):

$$
P_{ij} \ge 0, \qquad \sum_i P_{ij} = 1 .
$$

> **Notation.** Here and in the notes we use the convention common in physics: the first index is
> the arrival state, the second the departure state, and distributions are
> column vectors. Mathematics and statistics texts (e.g. Robert &
> Casella) use the transpose: $P_{ij}$ is the probability from $i$ to $j$,
> rows sum to 1, distributions are row vectors and evolve as $\pi_{t+1} = \pi_t P$.


**Simulating a chain** needs nothing new: from the current state $j$, draw the
next state from the discrete distribution in column $j$ (discrete inverse
transform, note 2).

### Evolution of the distribution

Write the distribution of $X_t$ as a column vector $\pi_t$, with
$(\pi_t)_i = P(X_t = i)$. Summing over the state at time $t$,

```math
(\pi_{t+1})_i = \sum_j P_{ij}\thinspace(\pi_t)_j
\qquad\Longleftrightarrow\qquad
\pi_{t+1} = P\thinspace\pi_t,
\qquad
\pi_t = P^t\thinspace\pi_0 .
```

The element $(P^t)_{ij}$ is the probability of going from $j$ to $i$ in $t$
steps. The whole behaviour of the chain is in the powers of $P$.


## 5.4 Stationary distributions

A distribution $\pi$ is **stationary** (or **invariant**) if

$$
P\pi = \pi, \qquad\text{i.e.}\qquad \pi_i = \sum_j P_{ij}\thinspace\pi_j \quad \text{for all } i .
$$

If $X_t \sim \pi$, then $X_{t+1} \sim \pi$, and so on forever: the chain is in
**equilibrium**. The individual states keep changing; only the distribution
stays the same.

- Linear algebra: $\pi$ is an **eigenvector** of $P$ with eigenvalue 1,
  normalised so that its elements sum to 1. A chain in a finite state space always has at least
  one stationary distribution (Perron–Frobenius theorem). If the chain is irreducible, the stationary distributuion is also unique, and if the chain is aperiodic, there $\pi_t$ converge in distribution to the stationary distribution.
- Physics: write the condition as
  $\sum_j P_{ij}\thinspace\pi_j = \pi_i = \sum_j P_{ji}\thinspace\pi_i$. The probability flowing
  **into** $i$ in one step equals the probability flowing **out of** $i$. This
  is called **global balance**.


**MCMC reverses the usual question.** In a theoretical setting on Markov chains, $P$ is given and we look for $\pi$. In MCMC, $\pi = p$ is given and we must **build**
a $P$ that leaves it invariant.


## 5.5 Detailed balance

A chain satisfies **detailed balance** with respect to $\pi$ if

$$
P_{ij}\thinspace\pi_j = P_{ji}\thinspace\pi_i \qquad \text{for all } i, j .
$$

The flow from $j$ to $i$ equals the flow from $i$ to $j$, **for every pair**
of states. Such a chain is called **reversible**: in equilibrium, a movie of
the chain played backwards has the same statistics as the original.

**Detailed balance implies stationarity.** Sum over $j$:

$$
\sum_j P_{ij}\thinspace\pi_j = \sum_j P_{ji}\thinspace\pi_i = \pi_i \sum_j P_{ji} = \pi_i .
$$

The converse is false: detailed balance is **sufficient, not necessary**.

**Why it matters for MCMC.** Detailed balance is a **local** condition, one
pair of states at a time, and it involves $\pi$ only through ratios:

$$
\frac{P_{ij}}{P_{ji}} = \frac{\pi_i}{\pi_j} = \frac{\tilde p_i}{\tilde p_j} .
$$

The unknown normalisation $Z$ cancels. To build a chain with stationary
distribution $p$ it is enough to choose transition probabilities with the right
ratios. This is exactly what the Metropolis–Hastings algorithm does (next
topic).

Example: a **random walk on a graph**, which moves from a vertex to one of its
neighbours chosen uniformly: from vertex $j$, $P_{ij} = 1/\deg(j)$ for each
neighbour $i$. Then $\pi_j \propto \deg(j)$ satisfies detailed balance, since
$P_{ij}\thinspace\pi_j \propto 1$ is symmetric in $i$ and $j$. The walk spends more time
on the vertices with more connections.


## 5.6 Convergence to equilibrium

Having a stationary distribution is not enough. We need the chain to
**reach** it, from any starting point, and the stationary distribution to be
**unique**. Two things can go wrong.

### Reducible chains

A chain is **irreducible** if every state can be reached from every other
state, $(P^t)_{ij} \gt 0$ for some $t$. If it is not, the state space splits
into parts that do not communicate. Example: two groups of states with no
transitions between them. Then each group has its own stationary distribution,
any mixture of them is stationary too, and where the chain ends up depends on
where it started.

In MCMC the dangerous case is a chain that is irreducible only **in
principle**: two regions connected by a transition so improbable that it
never happens in a simulation. This is a multimodal target, e.g. the double
well of notebook 4 at low temperature. The chain converges, but so slowly that
in practice it behaves as if it were reducible.

### Periodic chains

The **period** of state $i$ is the greatest common divisor of the times $t$ at
which the chain can return to $i$, $(P^t)_{ii} \gt 0$. If the period is 1 for
every state, the chain is **aperiodic**. Example of a periodic chain: two
states, with

$$
P = \begin{pmatrix} 0 & 1 \cr 1 & 0 \end{pmatrix} .
$$

The chain jumps back and forth deterministically. $\pi = (\tfrac12, \tfrac12)$ is
stationary, but starting from state 1 the distribution oscillates between
$(1, 0)$ and $(0, 1)$ and never converges.


## 5.7 Ergodic theorem (SLLN for Markov chains)

> See handwritten notes

MCMC does not use the distribution of $X_t$ at one time $t$, but the **time
average** along one long run.

> **Theorem (law of large numbers for Markov chains).**

Aperiodicity is not needed here: the two-state flip chain spends exactly half
of its time in each state, even though its distribution never converges.

This is the statement that justifies MCMC: **time averages equal ensemble
averages**. In statistical mechanics this is the ergodic hypothesis, which
here holds by construction.


### 5.8 The CLT for Markov chains

> See handwritten notes.

> **Theorem (central limit theorem for Markov chains).**

So the error bar of an MCMC estimate is $\sigma\sqrt{\tau/n}$, not
$\sigma/\sqrt n$. Ignoring the correlations underestimates the error by a
factor $\sqrt\tau$, which can easily be 10 or more.


<!-- ## 5.8 Continuous state spaces -->


## Summary

- Direct sampling, rejection and importance sampling draw each sample from
  scratch, and fail in high dimensions. **MCMC** builds the samples as a
  **Markov chain** that moves locally and needs only ratios of $p$.
- A Markov chain is defined by its **transition matrix** (or kernel); the
  distribution evolves as $\pi_{t+1} = P\thinspace\pi_t$.
- A **stationary distribution** satisfies $P\pi = \pi$ (global balance).
  **Detailed balance**, $P_{ij}\thinspace\pi_j = P_{ji}\thinspace\pi_i$, is a sufficient local
  condition, and it involves only ratios of $\pi$: it is the tool to build MCMC
  algorithms.
- **Ergodic theorem:** time averages along the chain converge to
  $\mathbb{E}_\pi[h]$. 
- **CLT:** the error is $\sigma\sqrt{\tau/n}$, where
  $\tau = 1 + 2\sum_k \rho_k$ is the **integrated autocorrelation time**, and
  $n/\tau$ is the effective number of independent samples.
- Practical consequences: discard a **burn-in**; beware of chains that are
  irreducible only in principle (multimodal targets); compute error bars with
  $\tau$.

Next topic: the algorithms, i.e. how to build a chain with a given stationary
distribution (Metropolis–Hastings, Gibbs sampling) and how to tune and diagnose
it.

## Further reading

- van Kampen, N. G. (2007). *Stochastic processes in physics and chemistry* (3rd ed.). North-Holland / Elsevier, [https://doi.org/10.1016/B978-0-444-52965-7.X5000-4](https://doi.org/10.1016/B978-0-444-52965-7.X5000-4)
- C. P. Robert and G. Casella, *Monte Carlo Statistical Methods*, 2nd ed.,
  Springer, New York (2004),
  [doi:10.1007/978-1-4757-4145-2](https://doi.org/10.1007/978-1-4757-4145-2).
- Gilks, W. R., Richardson, S., & Spiegelhalter, D. J. (1996). *Markov Chain Monte Carlo in Practice*. Chapman and Hall/CRC. [https://doi.org/10.1201/b14835](https://doi.org/10.1201/b14835 )
- J. R. Norris, *Markov Chains*, Cambridge University Press (1997),
  [doi:10.1017/CBO9780511810633](https://doi.org/10.1017/CBO9780511810633).
- N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller and
  E. Teller, *Equation of state calculations by fast computing machines*,
  J. Chem. Phys. **21**, 1087 (1953),
  [doi:10.1063/1.1699114](https://doi.org/10.1063/1.1699114).
- Hastings, W. K. (1970). Monte Carlo sampling methods using Markov chains and their applications. *Biometrika*, *57*(1), 97–109. https://doi.org/10.1093/biomet/57.1.97
