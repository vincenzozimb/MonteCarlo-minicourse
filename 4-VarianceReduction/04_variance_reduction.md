# 4. Variance reduction and importance sampling

> Companion notebook: [`04_variance_reduction.ipynb`](04_variance_reduction.ipynb)

In note 3 we saw that the Monte Carlo estimator of $I = \mathbb{E}_p[h(X)]$,

$$
\hat I_n = \frac1n \sum_{i=1}^n h(X_i), \qquad X_i \sim p,
$$

has a standard error $\sigma/\sqrt n$. This note is about making $\sigma$
smaller. First, a short recap of the vocabulary used to judge an estimator.


## 4.1 Recap: properties of estimators

An **estimator** $\hat\theta_n$ is a function $T(X_1, \dots, X_n)$ of the samples,
used to guess an unknown quantity $\theta$. Since the samples are random, $\hat\theta_n$ is a random variable. These
are the properties we want it to have, and why:

**Unbiasedness**: $\mathbb{E}\left[\hat\theta_n\right] = \theta$. We do not want a
systematic error: averaging many independent runs should give the right answer.

**Consistency**: $\hat\theta_n$ converges to $\theta$ in probability as $n \to \infty$. More samples
must mean a better answer. This is the minimum requirement for a Monte Carlo
method.

Convergence in probability is hard to check directly. A sufficient condition
is that the **mean squared error** goes to zero,
$\mathrm{MSE}\left(\hat\theta_n\right) = \mathbb{E}\left[\left(\hat\theta_n - \theta\right)^2\right] \to 0$:
the estimator is then *quadratically consistent* (consistent in $L^2$), and
Markov's inequality gives

$$
P(|\hat\theta_n - \theta| \gt \varepsilon) = P((\hat\theta_n - \theta)^2 \gt \varepsilon^2) \le \mathrm{MSE}/\varepsilon^2 \to 0 .
$$

The MSE splits into a systematic and a random error, the **bias–variance decomposition**:

$$
\mathrm{MSE}(\hat\theta_n) = \mathrm{Bias}(\hat\theta_n)^2 + \mathrm{Var}(\hat\theta_n),
\qquad \mathrm{Bias}(\hat\theta_n) = \mathbb{E}[\hat\theta_n] - \theta,
$$

so it is enough that both bias and variance go to zero. In particular, a biased estimator could still be acceptable, as long it is _asymptotically unbiased_.

**Efficiency**: among the estimators of the same quantity, prefer the one
with the smallest variance. This is the whole point of this note.

How small can the variance be? If the samples come from a parametric model
$f(x; \theta)$, the **Cramér–Rao theorem** gives a lower bound for every
unbiased estimator:

$$
\mathrm{Var}(\hat\theta_n) \ge \frac{1}{n\thinspace\mathcal I(\theta)},
\qquad
\mathcal I(\theta) = \mathbb{E}\Big[\Big(\frac{\partial}{\partial\theta}\log f(X; \theta)\Big)^2\Big],
$$

where $\mathcal I(\theta)$ is the **Fisher information**: how much one sample
tells about $\theta$. An unbiased estimator that reaches the bound is called
**efficient**.

Only mention, more advanced:

**Sufficiency**: a good estimator should not throw away information that the
  samples contain about $\theta$.

## 4.2 Why variance reduction?

The error of plain Monte Carlo is $\sigma/\sqrt n$, so to reach an error
$\varepsilon$ we need

$$
n \approx \frac{\sigma^2}{\varepsilon^2} \quad \text{samples}.
$$

There are two ways to reduce the error: sample for longer or buy a faster computer (rarely the most feasible option), or reduce $\sigma^2$. Halving $\sigma$ is worth as much as four times
more samples. A **variance reduction technique** replaces $h(X)$ with another
random variable with the **same expectation** $I$ and a **smaller variance**.

Plain Monte Carlo is particularly bad when the integrand is large only in a
small region that the samples rarely visit:

- **Rare events.** A small probability $p$, estimated by the fraction of
  samples that hit the event, has relative error $\sqrt{(1-p)/(np)}$: a 10%
  error needs $n \approx 100/p$ samples, a huge number for rare events. Such probabilities are common in
  physics. A chemical reaction or the flip of a magnetic bit needs the system
  to climb an energy barrier $\Delta E$: the probability of finding it on top
  is of order $e^{-\beta\Delta E}$, about $2\times10^{-9}$ for
  $\beta\Delta E = 20$. A polymer is modelled as a self-avoiding walk, a
  lattice random walk that never visits the same site twice. Counting these
  walks by hit or miss, drawing random walks and keeping the self-avoiding
  ones, cannot work for long chains: the self-avoiding fraction decreases
  exponentially with the length, so almost every walk is rejected. Failure
  probabilities of structures, rare decays and extreme losses in finance can
  be $10^{-9}$ or smaller.
- **Peaked integrands**, e.g. a narrow resonance, or a Boltzmann factor
  $e^{-\beta E(x)}$ at low temperature.
- **High dimensions**: the probability mass sits in regions that uniform
  sampling almost never visits (note 3, curse of dimensionality).


## 4.3 Importance sampling

### The idea

We want $I = \int h(x)\thinspace p(x)\thinspace dx$. Choose another density $q$, the
**proposal** (or importance distribution), and multiply and divide by it:

$$
I = \int h(x)\thinspace\frac{p(x)}{q(x)}\thinspace q(x)\thinspace dx = \mathbb{E}_q\big[h(X)\thinspace w(X)\big],
\qquad w(x) = \frac{p(x)}{q(x)} .
$$

$w$ is the **importance weight**. The **importance sampling (IS) estimator** is

$$
\hat I_n^{\mathrm{IS}} = \frac1n \sum_{i=1}^n h(X_i)\thinspace w(X_i), \qquad X_i \sim q .
$$

The samples come from $q$; the weights correct for the fact that they do not
come from $p$. Points that $q$ draws too often ($q \gt p$) get weight below 1,
points that $q$ draws too rarely get weight above 1.

**Requirement:** $q(x) \gt 0$ wherever $h(x)\thinspace p(x) \ne 0$. Otherwise some part
of the integral is never sampled and the estimate is wrong, with no warning.

### Properties

**Unbiased:** $\mathbb{E}_q[h w] = I$, by the identity above.

**Consistent:** by the law of large numbers.

**Variance:** $\mathrm{Var}\left[\hat I_n^{\mathrm{IS}}\right] = \mathrm{Var}_q[h w]/n$, with

$$
\mathrm{Var}_q[h w] = \mathbb{E}_q\big[h^2 w^2\big] - I^2 = \mathbb{E}_p\big[h^2 w\big] - I^2
= \int \frac{h(x)^2\thinspace p(x)^2}{q(x)}\thinspace dx - I^2 ,
$$

where the middle step uses $w^2 q = w\thinspace p$.

It can be much smaller than the plain Monte Carlo variance, or much larger:
it depends entirely on the choice of $q$.

### The optimal proposal

If $h \ge 0$, take $q^\ast(x) = h(x)\thinspace p(x)/I$. Then $h(x)w(x) = I$ for every
$x$: every sample gives exactly $I$ and the variance is **zero**. (For a general
$h$ the optimum is $q^\ast \propto |h|\thinspace p$.)

This is useless in practice, because $q^\ast$ contains $I$, the quantity we want
to compute. But it tells us what a good proposal looks like:

> **Choose $q$ roughly proportional to $|h|\thinspace p$: sample more where the
> integrand is large.**

We already met an example: in the
[solution of the infinite-variance exercise](../Solutions/03_monte_carlo_methods_solutions.ipynb)
of notebook 3, sampling $x = U^4$, i.e. $q(x) = \tfrac14 x^{-3/4}$, made the
integrand of $\int_0^1 x^{-3/4}\thinspace dx$ constant.

### Example: a rare event

In an isothermal atmosphere at temperature $T$, the density of molecules
decreases with the height $z$ according to the barometric formula

$$
\rho(z) = \rho_0\thinspace e^{-mgz/k_BT},
$$

where $\rho_0$ is the density at the ground and $m$ the mass of a molecule.
The density drops by a factor $e$ every $H = k_BT/mg$, the **scale height**.
Measuring the height in units of $H$, i.e. with the dimensionless height
$x = z/H$, the formula becomes

$$
\frac{\rho}{\rho_0} = e^{-x}, \qquad x \ge 0 .
$$

the normalized $p(x) = \rho/\rho_0 = e^{-x}$ is the probability density of the height of a molecule, an **exponential distribution**. What is the probability to find a molecule above $a = 10$ scale heights, i.e. $z \gt 10H$?

$$
I = P(X \gt a) = \int_a^\infty e^{-x}\thinspace dx = e^{-a} \approx 4.5\times10^{-5} .
$$

We know the answer, so we can check the method.

**Plain Monte Carlo** samples heights from $p$ and counts those above $a$:
only about one molecule in 20 000 is up there. A 10% error needs
$n \approx 100/I \approx 2\times10^{6}$ samples (section 4.2).

**A hotter atmosphere.** At a higher temperature the molecules go higher. As
proposal, take the same atmosphere at a temperature $1/\lambda$ times higher:

$$
q(x) = \lambda e^{-\lambda x}, \qquad w(x) = \frac{p(x)}{q(x)} = \frac{e^{-(1-\lambda)x}}{\lambda} .
$$

With $\lambda = 1/a$, ten times hotter, a height of 10 becomes typical, and
over a third of the samples land above $a$. The weight is smaller the
higher the molecule: it corrects for the hot atmosphere putting too many
molecules up there.

**How much it helps.** The variance per sample is
$\mathrm{Var}_q[hw] = \mathbb{E}_q\big[(hw)^2\big] - I^2$, and the variance of
the estimator is this divided by $n$. The second moment is a simple
exponential integral, finite for $\lambda \lt 2$ (see "What can go wrong"
below):

$$
\mathbb{E}_q\big[(h w)^2\big] = \mathbb{E}_p\big[h^2 w\big] = \int_a^\infty \frac{p(x)^2}{q(x)}\thinspace dx
= \frac1\lambda \int_a^\infty e^{-(2-\lambda)x}\thinspace dx
= \frac{e^{-(2-\lambda)a}}{\lambda(2-\lambda)} .
$$

Subtracting $I^2$ and dividing by $I^2 = e^{-2a}$ gives the relative variance
per sample

$$
\frac{\sigma_\lambda^2}{I^2} = \frac{e^{\lambda a}}{\lambda(2-\lambda)} - 1 .
$$

For $\lambda = 1$ the proposal is $p$ itself and the formula gives plain Monte
Carlo, $e^{a} - 1 \approx 22\thinspace000$. For $\lambda = 1/a$ it gives about
13, which is 1700 times smaller: a 10% error needs about 1300 samples instead
of 2 million. In general, with $\lambda = 1/a$ the relative variance grows linearly with the height $a$ as $e\thinspace a/2$, while for plain Monte Carlo it grows exponentially, like $e^{a}$.

### What can go wrong: light tails

If $q$ goes to zero faster than $|h|\thinspace p$ somewhere (usually in the tails), the
weights $w = p/q$ can become huge there. Such points are rarely drawn, but when
they are, they dominate the sum. The variance can even be **infinite**.

Example: the same atmosphere, with the proposal $q(x) = \lambda e^{-\lambda x}$
at a temperature $T' = T/\lambda$. The weights average to 1,
$\mathbb E_q[w] = \int p\thinspace dx = 1$, so their variance is
$\mathbb{E}_q[w^2] - 1$, and

$$
\mathbb{E}_q[w^2] = \int_0^\infty \frac{p(x)^2}{q(x)}\thinspace dx
= \frac1\lambda \int_0^\infty e^{-(2-\lambda)x}\thinspace dx =
\begin{cases}
\dfrac{1}{\lambda(2-\lambda)} & \lambda < 2, \cr
\infty & \lambda \ge 2 .
\end{cases}
$$

- A **hotter** proposal ($T' \gt T$) has heavier tails than $p$.
  $\mathbb{E}_q[w^2]$ is $4/3$ for $T' = 2T$ and about 5 for $T' = 10T$: it
  grows only linearly with $T'$, the price of the samples wasted high up.
- A **colder** proposal ($T' \lt T$) keeps the molecules low. The few that
  reach a large height get the weight $w = e^{(\lambda-1)x}/\lambda$, which
  grows exponentially with the height. At $T' = T/2$ the variance is already
  infinite. The estimate still converges, but slowly, erratically, and with
  error bars that cannot be trusted (as in the infinite-variance exercise of
  notebook 3).

> **Rule of thumb:** the proposal must have **heavier tails** than $|h|\thinspace p$.
> For a Boltzmann distribution, sample at a higher temperature, not a lower one.
> A proposal that is a bit too wide wastes some samples; one that is too narrow
> can ruin the estimate.

## 4.4 Self-normalised importance sampling

### Motivation: unknown normalisation

Often we can evaluate the target density only **up to a constant**:

$$
p(x) = \frac{\tilde p(x)}{Z}, \qquad Z = \int \tilde p(x)\thinspace dx \ \text{unknown}.
$$

This is the typical situation in physics and statistics:

- **Statistical mechanics:** the Boltzmann distribution
  $p(x) = e^{-\beta E(x)}/Z$. The partition function $Z$ is a complex integral.
- **Bayesian statistics:** the posterior
  $p(\theta \mid \text{data}) \propto \text{likelihood} \times \text{prior}$.
  The normalisation (the *evidence*) is again an integral over all parameters.

We cannot compute $w = p/q$, but we can compute the **unnormalised weights**
$\left.\tilde w(x) = \tilde p(x)/q(x) = Z\thinspace w(x)\right.$ instead.

### The estimator

Since $\left.\mathbb{E}_q[\tilde w] = \int \tilde p\thinspace dx = Z\right.$, we can write

$$
I = \frac{\mathbb{E}_q[h\thinspace\tilde w]}{\mathbb{E}_q[\tilde w]}
$$

and estimate numerator and denominator with the same samples. The unknown $Z$
cancels:

$$
\hat I_n^{\mathrm{SN}} = \frac{\sum_{i=1}^n \tilde w(X_i)\thinspace h(X_i)}{\sum_{i=1}^n \tilde w(X_i)}
= \sum_{i=1}^n \bar w_i\thinspace h(X_i),
\qquad
\bar w_i = \frac{\tilde w(X_i)}{\sum_j \tilde w(X_j)}, \quad X_i \sim q .
$$

It is a **weighted average** of the $h(X_i)$, with normalised weights
$\bar w_i$ that sum to 1.

### Properties

**Consistent:** numerator and denominator both converge (law of large
numbers), so their ratio converges to $I$ (by continuous mapping theorem).

**Biased** for finite $n$: the expectation of a ratio is not the ratio of
the expectations. The bias is $O(1/n)$, while the statistical error is
$O(1/\sqrt n)$ (see next point about the variance), so for large $n$ the bias is negligible. This is the
"biased but consistent" case of section 4.1.

**Variance** (for large $n$, with the normalised weights $w = p/q$):

$$
\mathrm{Var}\big[\hat I_n^{\mathrm{SN}}\big] \approx
\frac1n\thinspace\mathbb{E}_q\left[w(X)^2\thinspace\big(h(X) - I\big)^2\right] .
$$

The optimal proposal is now $q \propto p\thinspace|h - I|$.

**Bonus:** $\hat Z_n = \frac1n \sum_i \tilde w(X_i)$ is an unbiased estimate
of the normalisation $Z$ (the partition function, or the Bayesian evidence).

**How to prove it.** $\hat I_n^{\mathrm{SN}}$ is a nonlinear function of two
sample means: it is the ratio $A_n/B_n$ of
$\left.A_n = \frac1n\sum_i \tilde w(X_i)\thinspace h(X_i)\right.$ and $B_n = \frac1n\sum_i \tilde w(X_i)$. You need to apply the [delta method](https://en.wikipedia.org/wiki/Delta_method).

### Diagnostic: the effective sample size

How many samples is a weighted sample worth? A common measure is the
**effective sample size**:

$$
\mathrm{ESS} = \frac{\left(\sum_i \tilde w_i\right)^2}{\sum_i \tilde w_i^2}
= \frac{1}{\sum_i \bar w_i^2} .
$$

It does not depend on the unknown $Z$, and $1 \le \mathrm{ESS} \le n$:

- all weights equal: $\mathrm{ESS} = n$, as good as $n$ samples from $p$;
- one weight dominates: $\mathrm{ESS} \approx 1$, the estimate rests on a
  single sample.

#### Where the formula comes from

Compare the variance of a weighted average with that of a plain average.
Consider $\sum_i \bar w_i Y_i$, where the $Y_i$ are independent with the same
variance $\sigma^2$, and treat the weights $\bar w_i$ as fixed numbers that
sum to 1. Then

$$
\mathrm{Var}\Big[\sum_i \bar w_i Y_i\Big] = \sigma^2 \sum_i \bar w_i^2 .
$$

A plain average of $m$ independent samples has variance $\sigma^2/m$. The
weighted average is therefore worth as many samples as the $m$ for which the
two variances are equal:

$$
\frac{\sigma^2}{m} = \sigma^2 \sum_i \bar w_i^2
\quad\Longrightarrow\quad
m = \frac{1}{\sum_i \bar w_i^2}
= \frac{\left(\sum_i \tilde w_i\right)^2}{\sum_i \tilde w_i^2} = \mathrm{ESS} .
$$

The bounds follow from $\tilde w_i \ge 0$: $\sum_i \tilde w_i^2 \le (\sum_i \tilde w_i)^2$
gives $\mathrm{ESS} \ge 1$, and the Cauchy–Schwarz inequality
$(\sum_i \tilde w_i)^2 \le n \sum_i \tilde w_i^2$ gives $\mathrm{ESS} \le n$.


This is a heuristic: in reality the weights are random and depend on the same
samples as the $Y_i = h(X_i)$, and the formula ignores $h$ altogether. It is a
rule of thumb, not an exact count.

A small ESS is a warning that $q$ is a poor match for $p$. A large ESS is not a guarantee: it
is computed from the same weights, and cannot see huge weights in regions that
the samples have not reached yet.

## 4.5 Sampling importance resampling (SIR)

Importance sampling gives **weighted** samples. Sometimes we need ordinary,
unweighted samples from $p$: to plot a histogram, or to feed them into a later
step of a simulation. Sampling importance resampling produces them:

1. draw $X_1, \dots, X_n \sim q$ and compute the normalised weights $\bar w_i$;
2. draw $m$ samples **from the set** $\lbrace X_1, \dots, X_n\rbrace$, choosing $X_i$ with
   probability $\bar w_i$, with replacement (a discrete inverse transform, as in
   note 2).

As $n \to \infty$ the resampled points are distributed according to $p$.

- Points with large weights are copied many times, points with small weights
  disappear. The number of **distinct** points after resampling behaves like
  the ESS.
- For finite $n$ the samples are only approximately distributed as $p$, and
  they contain duplicates.
- Resampling **adds** noise. To estimate an expectation, the weighted average
  $\sum_i \bar w_i\thinspace h(X_i)$ is always at least as good as the average over the
  resampled points. Use SIR only when you need samples, not to compute integrals.

**Just to mention, not covered on this notes:** 

Resampling is the key step of **particle filters** (sequential Monte Carlo), where it is repeated at every time step. In that context, it is usually called __bootstrap particle filter__.

## 4.6 Weight degeneracy in high dimensions

In $d$ dimensions the mismatch between $p$ and $q$ multiplies over the
coordinates. Take the atmosphere example of section 4.3 with $d$ independent
molecules at heights $x_1, \dots, x_d$, and as proposal the same atmosphere at
the temperature $T' = T/\lambda$. Both densities are products over the
molecules, so the weight is a product of one-molecule weights
$w_1(x) = e^{-(1-\lambda)x}/\lambda$. The molecules are independent, so the
expectation of the product is the product of the expectations, each given by
the one-molecule result of section 4.3 (for $\lambda \lt 2$; for
$\lambda \ge 2$ it is already infinite for one molecule):

$$
w = \prod_{i=1}^{d} w_1(x_i),
\qquad
\mathbb E_q[w^2] = \prod_{i=1}^{d} \mathbb E_q\big[w_1(x_i)^2\big] = \left(\frac{1}{\lambda(2-\lambda)}\right)^{d} .
$$

The weights average to 1, $\mathbb E_q[w] = 1$, so their
variance is

$$
\mathrm{Var}_q[w] = \mathbb E_q[w^2] - 1 = \big(\lambda(2-\lambda)\big)^{-d} - 1 .
$$

Since $\lambda(2-\lambda) = 1 - (1-\lambda)^2 \lt 1$ for every $\lambda \ne 1$,
the variance grows exponentially with $d$ for any valid proposal at a different
temperature, hotter or colder. The weights multiply every term of the
importance sampling estimate, so in general its variance, and the number of
samples needed for a given error, grow exponentially with $d$ as well. Even a
proposal slightly hotter or colder, harmless for one molecule, is useless for a
thousand: reweighting a macroscopic system to a different temperature is
hopeless.

Importance sampling with a fixed proposal suffers the curse of dimensionality
too. This motivates **Markov chain Monte Carlo**, which builds the samples step
by step instead of proposing them all from a fixed $q$.

## Summary

- Estimators: we want them to be **consistent**. **unbiased** (at least *asymptotically*),
  **efficient** (small variance per unit cost), and not wasting information
  (**sufficiency**).
- The cost of Monte Carlo is $n \approx \sigma^2/\varepsilon^2$: reducing
  $\sigma$ is as good as buying more samples.
- **Importance sampling:** $I = \mathbb{E}_q[h\thinspace p/q]$. Unbiased; the variance
  depends on $q$: choose it to sample where
  the integrand matters, with heavier tails than $|h|\thinspace p$.
- **Self-normalised importance sampling:** works with an unnormalised target
  $\tilde p$. It is a weighted average with weights $\left.\tilde p/q\right.$ normalised to
  sum to 1. It has an $O(1/n)$ bias but is consistent, and it also estimates $Z$.
- The **ESS** is an heuristic quantity that measures the quality of the weights. In high dimensions the weights degenerate.
- **Sampling importance resampling** turns weighted samples into (approximately)
  unweighted samples from $p$, by drawing from them with probabilities $\bar w_i$.

## Further reading

- C. P. Robert and G. Casella, *Monte Carlo Statistical Methods*, 2nd ed.,
  Springer, New York (2004),
  [doi:10.1007/978-1-4757-4145-2](https://doi.org/10.1007/978-1-4757-4145-2).
