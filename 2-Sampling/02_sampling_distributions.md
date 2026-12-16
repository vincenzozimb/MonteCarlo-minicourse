# 2. From uniform to any distribution

> Companion notebook: [`02_sampling_distributions.ipynb`](02_sampling_distributions.ipynb)

A PRNG gives us uniform numbers $U \sim \mathcal{U}(0,1)$. A simulation needs
samples from many other distributions: exponential waiting times, Gaussian
noise, angles of scattered particles, energies drawn from a spectrum, ...

This note presents the three classic methods to transform uniform numbers into
samples from a target probability density $f(x)$:

| Method | Needs | Cost per sample |
|---|---|---|
| Inverse transform | the inverse of the CDF, $F^{-1}$ | 1 uniform number |
| Box–Muller | nothing (specific to the Gaussian) | 2 uniforms → 2 Gaussians |
| Rejection sampling | an upper bound ("envelope") of $f$ | on average $M$ tries |

Notation: $f(x)$ is the probability density function (pdf) and
$F(x) = P(X \le x) = \int_{-\infty}^{x} f(t)\thinspace dt$ is the cumulative distribution
function (CDF). $F$ is non-decreasing and goes from 0 to 1.


## 2.1 Inverse transform sampling

### Idea

If $U \sim \mathcal{U}(0,1)$ and $F$ is a continuous, strictly increasing CDF, then

$$
X = F^{-1}(U)
$$

has CDF $F$.

**Proof (one line).** $P(X \le x) = P(F^{-1}(U) \le x) = P(U \le F(x)) = F(x)$,
where the last step uses $P(U \le t) = t$ for a uniform variable.

**Observation.** The inverse transform sampling is valid for every random variable (also r.v. with zero probability gaps and discrete ones). The general proof requires only right continuity and non decreasing CDF. In the previous proof we considered the less general case for simplicity.

**Picture.** Draw $U$ on the vertical axis of the plot of $F$, move horizontally
until you hit the curve, read off $X$ on the horizontal axis. Where $F$ is steep
(large density $f = F'$) a wide range of $U$ values is mapped into a narrow range
of $X$: that is where samples accumulate.

### Recipe

1. Compute $F(x)$ by integrating the pdf.
2. Solve $u = F(x)$ for $x$.
3. Generate $u$, return $x = F^{-1}(u)$.

### Example: exponential distribution

$f(x) = \lambda e^{-\lambda x}$ for $x \ge 0$ (e.g. waiting time for a radioactive decay).

$$
F(x) = 1 - e^{-\lambda x}
\quad\Longrightarrow\quad
x = -\frac{1}{\lambda}\ln(1-u).
$$

Since $1-U$ is also uniform one often writes $x = -\ln(u)/\lambda$, but be careful:
`rng.random()` returns values in $[0, 1)$, so $u = 0$ is possible and
$\ln(0) = -\infty$. Using $\ln(1-u)$ is safe.

### Discrete version

For a discrete variable taking values $x_1 \lt x_2 \lt \dots$ with probabilities
$p_1, p_2, \dots$, build the cumulative sums $F_k = p_1 + \dots + p_k$ and return

$$
X = x_k \quad \text{if} \quad F_{k-1} \le U < F_k \qquad (F_0 = 0).
$$

Think of the interval $[0,1)$ cut into pieces of length $p_1, p_2, \dots$: $U$
falls into piece $k$ with probability exactly $p_k$.

### Limitations

The method needs $F^{-1}$ in closed form (or a cheap numerical inversion).
For the most important distribution of all, the Gaussian, the CDF
$\Phi(x) = \tfrac12[1 + \mathrm{erf}(x/\sqrt2)]$ has **no** elementary
inverse. This motivates the next two methods.


## 2.2 Box–Muller transform (Gaussian samples)

### Idea

One Gaussian is hard; **two** independent Gaussians are easy. Take
$Z_0, Z_1 \sim \mathcal{N}(0,1)$ independent. Their joint density

$$
\frac{1}{2\pi} e^{-(z_0^2 + z_1^2)/2}
$$

depends only on the distance from the origin, so it is natural to switch to
polar coordinates $Z_0 = R\cos\Theta$, $Z_1 = R\sin\Theta$. Using
$dz_0\thinspace dz_1 = r\thinspace dr\thinspace d\theta$:

$$
\frac{1}{2\pi}\thinspace d\theta \ \times\  r\thinspace e^{-r^2/2}\thinspace dr .
$$

The density factorises, so $\Theta$ and $R$ are independent and

- $\Theta$ is uniform in $[0, 2\pi)$ → $\Theta = 2\pi U_2$;
- $R$ has CDF $1 - e^{-r^2/2}$, which **can** be inverted → $R = \sqrt{-2\ln(1-U_1)}$.

### Recipe (Box & Muller, 1958)

Given two independent uniforms $U_1, U_2$:

$$
Z_0 = \sqrt{-2\ln (1-U_1)}\thinspace\cos(2\pi U_2), \qquad
Z_1 = \sqrt{-2\ln (1-U_1)}\thinspace\sin(2\pi U_2).
$$

In theory, the fact that $U \overset{d}{=} 1-U$ can be used to avoid an extra calculation, but in practice $1-U$ is always safer because PRNGs sample $U$ in the interval $[0,1)$.

$Z_0$ and $Z_1$ a re two **independent** standard Gaussians. For a general
Gaussian $\mathcal{N}(\mu, \sigma^2)$ use $X = \mu + \sigma Z$.

### Remarks

- It is an inverse transform in 2D: the trick is that in polar coordinates the
  hard 1D problem becomes two easy 1D problems.
- Box–Muller assumes $U_1, U_2$ are independent. With a poor PRNG (e.g. a
  small LCG) the Gaussian pairs inherit its lattice structure and lie on
  visible spirals. Another reason to use a good generator.
- Modern libraries (including NumPy) use faster methods such as the *Ziggurat*
  algorithm, which is a sophisticated form of rejection sampling.



## 2.3 Rejection sampling (accept–reject method)

### Idea

Suppose we cannot invert $F$, but we can

- evaluate the target density $f(x)$ (even only up to a constant), and
- sample from a simpler **proposal** density $g(x)$ such that, for some constant $M \ge 1$,

$$
f(x) \le M\thinspace g(x) \quad \text{for all } x .
$$

$M g(x)$ is called the **envelope**: it lies above $f$ everywhere.

### Recipe

1. Draw a candidate $X \sim g$.
2. Draw $U \sim \mathcal{U}(0,1)$.
3. If $U \le \dfrac{f(X)}{M\thinspace g(X)}$, **accept** $X$; otherwise **reject** it and go back to 1.

### Why it works (geometric picture)

The pair $(X, U\thinspace M g(X))$ is a point uniformly distributed in the region under
the envelope curve $M g(x)$. We keep the point only if it also lies under
$f(x)$. Points uniformly distributed under the curve $f$ have $x$-coordinates
distributed with density proportional to $f$. This is called "fundamental theorem of simulation" (Robert & Casella, 2004)


### Efficiency

If $f$ and $g$ are both normalised, the probability of accepting a candidate is

$$
P(\text{accept}) = \frac{\text{area under } f}{\text{area under } M g} = \frac{1}{M}.
$$

On average we need $M$ candidates per accepted sample. The best envelope is the
one that "hugs" $f$ as tightly as possible, i.e. with $M$ close to 1, while
$g$ stays easy to sample.

#### See the notebook for examples

### Mathematical proof

See handwritten notes

### Limitations

- You need a bound $M$; if it is wrong (too small), the samples are silently wrong.
- In many dimensions the acceptance rate typically collapses exponentially
  (the "curse of dimensionality"). This is one of the reasons for Markov chain Monte Carlo methods, which we will see next.


## Summary

- **Inverse transform:** $X = F^{-1}(U)$. Exact and cheap whenever $F^{-1}$ is
  known. Also works for discrete distributions via cumulative sums.
- **Box–Muller:** two uniforms → two independent Gaussians, using polar coordinates.
- **Rejection sampling:** propose from an easy $g$, accept with probability
  $f/(Mg)$. Very general, efficiency $1/M$.
- In all cases the output is as good (and as reproducible!) as the uniform
  numbers you feed in.


## Further reading

- C. P. Robert and G. Casella, *Monte Carlo Statistical Methods*, 2nd ed.,
  Springer Texts in Statistics, Springer, New York (2004),
  [doi:10.1007/978-1-4757-4145-2](https://doi.org/10.1007/978-1-4757-4145-2).
