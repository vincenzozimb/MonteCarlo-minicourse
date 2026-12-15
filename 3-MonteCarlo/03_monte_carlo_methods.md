# 3. Monte Carlo methods: ideas and motivation

> Companion notebook: [`03_monte_carlo_methods.ipynb`](03_monte_carlo_methods.ipynb)

In the previous notes we learned to produce samples $X_1, X_2, \dots, X_n$ from
(almost) any distribution. This note explains **why** this is useful:

1. What is a Monte Carlo method?
2. Why can a finite set of random samples tell us something exact about a
   distribution? (Glivenko–Cantelli theorem)
3. How do we use samples to compute integrals, and how large is the error?
4. Why is Monte Carlo the method of choice in many dimensions? (curse of
   dimensionality)


## 3.1 What is a Monte Carlo method?

A **Monte Carlo method** computes a *deterministic* quantity (an integral, a
probability, an average, ...) by using *random* samples. The answer is
approximate, but the error can be estimated and made as small as we want by
taking more samples.

A bit of history:

- **Buffon's needle (1777).** Drop a needle of length $\ell$ on a floor with
  parallel lines at distance $d \ge \ell$. The probability that it crosses a
  line is $2\ell/(\pi d)$, so counting crossings gives an estimate of $\pi$.
- **Los Alamos (1946–1949).** Stanisław Ulam, John von Neumann, Nicholas
  Metropolis and Enrico Fermi used random sampling on the first electronic
  computers (ENIAC) to simulate neutron transport. The name "Monte Carlo",
  after the casino in Monaco, was suggested by Metropolis
  [[Metropolis & Ulam 1949]](https://doi.org/10.1080/01621459.1949.10483310).

This is the whole idea in one sentence:

> **Replace a hard calculation with an average over random experiments.**

Typical applications: integrals in many dimensions (statistical mechanics,
Bayesian statistics, etc etc), particle transport, finance (option
prices), uncertainty propagation, optimisation.

## 3.2 From samples to distributions: the Glivenko–Cantelli theorem (the "fundamental theorem of statistics")

### The empirical CDF

Let $X_1, \dots, X_n$ be independent samples from a distribution with CDF
$F(x) = P(X \le x)$. The **empirical CDF** is the fraction of samples that are
$\le x$:

$$
F_n(x) = \frac{1}{n} \sum_{i=1}^{n} \mathbf{1}\lbrace X_i \le x\rbrace,
$$

where $\mathbf{1}\lbrace\cdot\rbrace$ is 1 if the condition is true and 0 otherwise.
$F_n$ is a staircase that jumps by $1/n$ at each sample.

**At a fixed point $x$.** The terms $\mathbf{1}\lbrace X_i \le x\rbrace$ are independent
Bernoulli variables with success probability $F(x)$. Therefore

- $\mathbb{E}[F_n(x)] = F(x)$: the estimate is unbiased;
- $\mathrm{Var}[F_n(x)] = F(x)\thinspace[1 - F(x)]/n$: it goes to zero as $1/n$;
- by the (strong) law of large numbers, $F_n(x) \to F(x)$ _a.s._ (i.e. with probability 1).

### Glivenko–Cantelli: uniform convergence

The law of large numbers works one point $x$ at a time. The
**Glivenko–Cantelli theorem** (Glivenko 1933, Cantelli 1933) says much more:
the convergence is *uniform* in $x$,

$$
D_n = \sup_{x \in \mathbb{R}} \left| F_n(x) - F(x) \right|
\ \xrightarrow[n \to \infty]{}\  0
\quad \textit{a.s.}  \qquad(\text{i.e. with probability 1}).
$$

It holds for **every** distribution: continuous, discrete or mixed. For this
reason it is sometimes called the *fundamental theorem of statistics*: the
whole distribution can be recovered from samples, not only a few numbers.

**How fast?** The Dvoretzky–Kiefer–Wolfowitz (DKW) inequality, with the
constant found by Massart (1990), gives a bound that holds for every $n$ and
every $F$:

$$
P\left( D_n > \varepsilon \right) \le 2\thinspace e^{-2 n \varepsilon^2}.
$$

Setting the right-hand side equal to $\alpha$, with probability at least
$1 - \alpha$ the whole empirical CDF lies in a band of half-width

$$
\varepsilon_n = \sqrt{\frac{\ln(2/\alpha)}{2n}}
$$

around $F$. The error decreases as $1/\sqrt{n}$. This rate will appear again
and again. The statistic $D_n$ is important in many statistical tests like for example the Kolmogorov–Smirnov test.

### Why this matters: the plug-in principle

Most quantities we care about are functionals of the distribution $F$:

| quantity | exact | Monte Carlo (plug-in) estimate |
|---|---|---|
| mean | $\mu = \int x\thinspace dF(x)$ | $\bar{X}_n = \frac1n\sum_i X_i$ |
| expectation of $h$ | $\mathbb{E}[h(X)] = \int h(x)\thinspace dF(x)$ | $\frac1n\sum_i h(X_i)$ |
| probability of a set $A$ | $P(X \in A)$ | fraction of samples in $A$ |
| median, quantiles | $F^{-1}(q)$ | sample quantiles $F_n^{-1}(q)$ |

The idea is to replace the unknown $F$ by $F_n$ (**plug-in principle**). Since
$F_n$ puts mass $1/n$ on each sample, every integral against $dF_n$ becomes an
average over the samples. Glivenko–Cantelli guarantees that $F_n$ is close to
$F$, so these estimates are close to the exact values.

**Caveat.** $F_n \to F$ always, but this does **not** mean that every
functional converges. For the Cauchy distribution the median is well defined
and the sample median converges, but the mean does not exist and the sample
mean never settles down. To estimate $\mathbb{E}[h(X)]$ we need
$\mathbb{E}[|h(X)|] \lt \infty$ (law of large numbers). For an error bar we also
need a finite variance (central limit theorem).

## 3.3 Monte Carlo integration

### The idea

Any integral can be written as an expectation:

$$
I = \int_\Omega f(x)\thinspace dx = |\Omega| \int_a^b f(x)\thinspace\frac{dx}{|\Omega|}
  = |\Omega| \thinspace \mathbb{E}[f(U)], \qquad U \sim \mathcal{U}(|\Omega|).
$$

More generally, if $p$ is a probability density,
$I = \int h(x)\thinspace p(x)\thinspace dx = \mathbb{E}_p[h(X)]$. Then the plug-in principle
gives the **Monte Carlo estimator**

$$
\hat I_n = \frac{1}{n} \sum_{i=1}^{n} h(X_i), \qquad X_i \overset{iid}{\sim} p
$$

The same formula works in any number of dimensions: $x$ can be a vector in
$\mathbb{R}^d$, and only the sampling of $X_i$ changes.

### Properties

Let $\sigma^2 = \mathrm{Var}[h(X)]$, assumed finite.

**Unbiased:** $\mathbb{E}\left[\hat I_n\right] = I$.

**Consistent:** $\hat I_n$ converges to $I$ with probability 1 (law of large numbers).

**Variance:** $\mathrm{Var}\left[\hat I_n\right] = \sigma^2 / n$, so the typical
error (standard error) is

$$
\sigma_{\hat I} = \frac{\sigma}{\sqrt{n}}.
$$

**Error bars:** by the central limit theorem, $\hat I_n$ is approximately
Gaussian with mean $I$ and standard deviation $\sigma/\sqrt n$. $\sigma$ is usually
unknown, but we can estimate it with the sample standard deviation
$s_n$ of the values $h(X_i)$. This allows to build confidence intervals.

The error goes down as $n^{-1/2}$: to gain **one more digit** of precision you
need **100 times** more samples. This is slow, but it comes with two big
advantages: the error estimate is computed from the same samples, and the rate
**does not depend on the dimension** $d$.

### Example: estimating $\pi$

Two Monte Carlo estimators for $\pi/4 = \int_0^1 \sqrt{1 - x^2}\thinspace dx$, the area
of a quarter of the unit disk:

- **Hit or miss.** Draw points $(U_1, U_2)$ uniformly in the unit square and
  count the fraction that fall inside the quarter disk, $U_1^2 + U_2^2 \le 1$.
  This is the average of a Bernoulli variable with $p = \pi/4$, so
  $\sigma^2 = p(1-p) \approx 0.169$.
- **Sample mean.** Average $h(U) = \sqrt{1 - U^2}$ with $U \sim \mathcal U(0,1)$.
  Here $\sigma^2 = \tfrac23 - (\pi/4)^2 \approx 0.050$.

Both converge to $\pi/4$ as $n^{-1/2}$. The second has a variance about 3.4
times smaller, so it needs 3.4 times fewer samples for the same error. Reducing
$\sigma$ is the goal of **variance reduction** techniques (like importance sampling).

### Comparison with deterministic quadrature

A quadrature rule divides $[a, b]$ into $n$ intervals of width $\Delta x$, so
that $b - a = n\thinspace\Delta x$, and adds up $\Delta x$ times a (weighted) average
of $f$ at one or more points of each interval. In one dimension the error decreases as
a power of $n$:

- **left endpoint** rule, $f$ at the left end of each interval: $O(n^{-1})$;
- **midpoint** rule, $f$ at the centre of each interval: $O(n^{-2})$;
- **trapezoid** rule, the average of $f$ at the two ends of each interval
  (i.e. $f$ replaced by a straight line): $O(n^{-2})$;
- **Simpson**'s rule, $f$ replaced by a parabola through the two ends and the
  centre: $O(n^{-4})$.

Even the left endpoint rule, the crudest method one can think of, has a better
scaling than Monte Carlo's $O(n^{-1/2})$ in one dimension.

**In $d$ dimensions** the natural extension is a **product grid**: the same
rule along each axis, with spacing $\Delta x$ and $k$ points per axis, so
$n = k^d$ points in total (in one dimension $k = n$). The error is still a
power of $\Delta x$ ($\Delta x$ for the left endpoint rule, $\Delta x^2$ for
the midpoint and trapezoid rules, $\Delta x^4$ for Simpson). But now
$\Delta x \propto 1/k = n^{-1/d}$, so in terms of the total number of points
the error becomes

$$
\text{left endpoint: } O(n^{-1/d}), \qquad
\text{midpoint, trapezoid: } O(n^{-2/d}), \qquad
\text{Simpson: } O(n^{-4/d}), \qquad
\text{Monte Carlo: } O(n^{-1/2}) \ \text{for every } d.
$$

Monte Carlo has the better rate when $d \gt 2$ (against the left endpoint rule),
$d \gt 4$ (against the midpoint and trapezoid rules) or $d \gt 8$ (against
Simpson). Physics problems often have $d$ in the hundreds or millions (or even more): e.g. a
gas of $N$ particles has $d = 3N$ positions.

## 3.4 The curse of dimensionality

The expression **curse of dimensionality** collects the ways
in which high-dimensional spaces defy our 3D intuition and make computations
expensive.

### 1. Grids explode

A grid with only $k = 10$ points per axis needs $10^d$ points: $10^3$ in 3D,
$10^{10}$ in 10D, $10^{100}$ in 100D (more than the number of atoms in the
observable universe). Any method that tries to cover the space evenly is hopeless.

### 2. Volume hides in the corners

The volume of the ball of radius 1 in $d$ dimensions is

$$
V_d = \frac{\pi^{d/2}}{\Gamma\left(\frac d2 + 1\right)},
$$

while the cube $[-1, 1]^d$ that contains it has volume $2^d$. The fraction
$V_d / 2^d$ is $\pi/4 \approx 0.79$ in 2D, $0.52$ in 3D, $0.0025$ in 10D and
about $2 \times 10^{-70}$ in 100D. Almost all of the volume of a hypercube is
in its corners, far from the centre.

Consequences:

- **Rejection sampling** from a box envelope (note 2) accepts a fraction
  $V_d/2^d$ of the proposals: it becomes useless already for $d \approx 20$.
- **Hit-or-miss** estimates of a small probability $p$ have relative error
  $\sqrt{(1-p)/(np)}$, which explodes when $p \to 0$. Example: estimate the
  volume of the ball in $d = 20$ by hit or miss. Here $p \approx 2.5\times10^{-8}$:
  with $n = 10^6$ points you expect $np \approx 0.025$ hits, so most likely you
  see none and the estimate is 0. For a 10% error you need about 100 hits,
  i.e. $n \approx 4\times10^{9}$ points.


### What Monte Carlo does and does not fix

- The **rate** $n^{-1/2}$ of plain Monte Carlo does not depend on $d$: the
  grid explosion (point 1) is avoided. This is the main reason why Monte Carlo
  is used for high-dimensional integrals.
- The **constant** $\sigma$ can still depend badly on $d$. If the integrand is
  large only in a tiny region (points 2), uniform samples almost never
  land there and $\sigma / I$ is huge.
- The cure is to sample *where the integrand matters*: importance sampling,
  and Markov chain Monte Carlo, which can sample complicated high-dimensional
  distributions known only up to a normalisation constant. This are the topic of
  the next parts.

## Summary

- A Monte Carlo method computes deterministic quantities as averages over
  random samples.
- **Glivenko–Cantelli:** the empirical CDF converges uniformly to the true CDF,
  for every distribution. DKW: the error is $O(1/\sqrt n)$ with an explicit bound.
- **Plug-in principle:** expectations, probabilities and quantiles of $F$ are
  estimated by the same quantities computed on the samples.
- **Monte Carlo integration:** the average $\hat I_n$ of the $h(X_i)$ is unbiased,
  with standard error $\sigma/\sqrt n$, estimated from the same samples.
- **Curse of dimensionality:** grid methods cost $k^d$. Monte Carlo's rate does
  not depend on $d$, but its variance can, which motivates smarter sampling.

## Further reading

- N. Metropolis and S. Ulam, "The Monte Carlo method", *J. Am. Stat. Assoc.*
  **44**(247), 335–341 (1949),
  [doi:10.1080/01621459.1949.10483310](https://doi.org/10.1080/01621459.1949.10483310).
- V. Glivenko, "Sulla determinazione empirica delle leggi di probabilità",
  *Giorn. Ist. Ital. Attuari* **4**, 92–99 (1933).
- F. P. Cantelli, "Sulla determinazione empirica delle leggi di probabilità",
  *Giorn. Ist. Ital. Attuari* **4**, 421–424 (1933).
- P. Massart, "The tight constant in the Dvoretzky–Kiefer–Wolfowitz
  inequality", *Ann. Probab.* **18**(3), 1269–1283 (1990),
  [doi:10.1214/aop/1176990746](https://doi.org/10.1214/aop/1176990746).
- C. P. Robert and G. Casella, *Monte Carlo Statistical Methods*, 2nd ed.,
  Springer, New York (2004),
  [doi:10.1007/978-1-4757-4145-2](https://doi.org/10.1007/978-1-4757-4145-2).
