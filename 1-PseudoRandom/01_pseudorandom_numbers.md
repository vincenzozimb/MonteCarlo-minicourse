# 1. Pseudo-random numbers

> Companion notebook: [`01_pseudorandom_numbers.ipynb`](01_pseudorandom_numbers.ipynb)

Every Monte Carlo simulation is built on one ingredient: a long stream of numbers
$u_1, u_2, u_3, \dots$ that *behave as if* they were independent and uniformly
distributed in $[0, 1)$. Everything else (Gaussian noise, random walks, Markov chains, ...) is obtained by transforming these uniform numbers.

This note answers three questions:

1. Where do these numbers come from on a deterministic machine?
2. How can a deterministic sequence "look random"?
3. Why is the fact that they are **not** random actually a feature (reproducibility)?


## 1.1 Truly random vs pseudo-random

**Truly random numbers** come from physical processes that are unpredictable:
radioactive decay, thermal noise in a resistor, photon arrival times, atmospheric
noise. They are useful (e.g. for cryptographic keys) but they are

- slow to produce,
- impossible to reproduce: if you run the experiment again you get different numbers,
- hard to certify (how do you know the hardware is not biased?).

**Pseudo-random numbers** are produced by a completely deterministic algorithm.
A pseudo-random number generator (PRNG) is just:

$$
s_{n+1} = f(s_n), \qquad u_n = g(s_n),
$$

- $s_n$ is the **state** of the generator (one or more integers stored in memory),
- $f$ is the **transition function** that updates the state,
- $g$ is the **output function** that turns the state into a number in $[0,1)$,
- $s_0$ is fixed by the **seed**.

Given the seed, the whole sequence is determined. There is nothing random about
it: if you know $f$, $g$ and $s_0$ you can predict every number. The aim is only
that the sequence *passes for* random under the statistical tests we care about.

> **Important.** randomness here is not a property of the sequence. It is a claim about our inability to distinguish the sequence from an i.i.d. one using the tests we can afford to run. The sequence is perfectly predictable to anyone who knows the seed.

## 1.2 The period: every PRNG eventually repeats

The state is stored in a finite number of bits, so there are only finitely many
possible states, say $N$. Running the generator for $N+1$ steps must visit some
state twice (Dirichlet's box principle). Since the next state depends only on the
current one, from that moment on the sequence repeats:

$$
s_{n+P} = s_n \quad \text{for all } n.
$$

The smallest such $P$ is the **period**. A good generator has a period so large
that no simulation will ever come close to exhausting it ($2^{128}$ or more for
modern generators). A period of $2^{32} \approx 4\times 10^9$, common in old
generators, can be exhausted in seconds on a modern CPU.

## 1.3 A simple example in detail: the Linear Congruential Generator (LCG)

The LCG (Lehmer 1951, generalised by Thomson and Rotenberg 1958) is the simplest
useful PRNG and is ideal to understand the general ideas:

$$
x_{n+1} = (a\thinspace x_n + c) \bmod m, \qquad u_n = \frac{x_n}{m} \in [0, 1).
$$

- $m \gt 0$ is the **modulus**,
- $0 \lt a \lt m$ is the **multiplier**,
- $0 \le c \lt m$ is the **increment** (if $c = 0$ the generator is called *multiplicative*),
- $x_0$ is the **seed**.

If $c=0$, the LCG is called Multiplicative Congruential Generator.

The state is a single integer $x_n \in \lbrace0, 1, \dots, m-1\rbrace$, so the period is
**at most $m$**. Whether that maximum is reached depends entirely on the choice of
$a$ and $c$.

**Toy example.** $m = 16$, $a = 5$, $c = 3$, $x_0 = 7$:

```
7 → 6 → 1 → 8 → 11 → 10 → 5 → 12 → 15 → 14 → 9 → 0 → 3 → 2 → 13 → 4 → 7 → 6 → ...
```

All 16 values appear before the sequence repeats: period 16 (full period).
Change the multiplier to $a = 3$ and you get, from the same seed,

```
7 → 8 → 11 → 4 → 15 → 0 → 3 → 12 → 7 → ...
```

which has period only 8: half of the numbers are never produced.


### Full period is not sufficient

With $a = 1$, $c = 1$ the LGC $x_{n+1} = x_n + 1 \bmod m$ has full
period, yet the output $0, 1, 2, 3, \dots$ is obviously not random. A good PRNG
also needs **uniformity in many dimensions**: consecutive tuples
$(u_n, u_{n+1}, \dots, u_{n+d-1})$ should fill the $d$-dimensional unit cube evenly.

For an LCG this can never be perfectly true: Marsaglia showed that the
$d$-tuples always lie on a relatively small number of parallel hyperplanes,
in the famous paper "Random numbers fall mainly in the
planes" (Marsaglia 1968).

### A cautionary tale: RANDU

RANDU was the standard generator on IBM mainframes in the 1960s and was used in
countless scientific papers:

$$
x_{n+1} = 65539\thinspace x_n \bmod 2^{31}.
$$

Since $65539 = 2^{16} + 3$, a little algebra gives

$$
x_{n+2} = 6\thinspace x_{n+1} - 9\thinspace x_n \pmod{2^{31}},
$$

so every triple $(u_n, u_{n+1}, u_{n+2})$ satisfies
$9u_n - 6u_{n+1} + u_{n+2} \in \mathbb{Z}$: all points in 3D lie on just **15
planes**. In one dimension the numbers look perfectly uniform; in three
dimensions the structure is dramatic. Any simulation that used triples of RANDU
numbers (e.g. random points in 3D space) was potentially wrong.

## 1.4 Some other generators (without details)

The LCG is the starting point of a whole family of *linear* generators. The
natural ways to improve it are: use more past values, use vectors instead of
numbers, work with bits (modulus 2), or combine several generators.

### Multiple Recursive Generator (MRG)

The new value depends on the last $k$ values instead of only the last one:

$$
x_n = (a_1 x_{n-1} + a_2 x_{n-2} + \dots + a_k x_{n-k}) \bmod m,
\qquad u_n = \frac{x_n}{m}.
$$

- The state is the vector $(x_{n-1}, \dots, x_{n-k})$, so up to $m^k$ states.
- If $m$ is prime and the coefficients are chosen well, the period is
  $m^k - 1$. That is much longer than the LCG's limit of $m$ for the same $m$.

### Matrix Congruential Generator

The same recursion, written for a vector $\mathbf x_n \in \lbrace0, \dots, m-1\rbrace^k$:

$$
\mathbf x_n = (A\thinspace\mathbf x_{n-1} + \mathbf{c}) \bmod m,
$$

where $A$ is a $k \times k$ integer matrix and $\mathbf{c}$ a constant vector.
The output is taken from the components of $\mathbf x_n$ (e.g.
$u_n = x_n^{(1)}/m$). The MRG is a special case: write the state as
$\mathbf x_n = (x_n, x_{n-1}, \dots, x_{n-k+1})^T$ and take $A$ to be the
*companion matrix*

$$
A = \begin{pmatrix}
a_1 & a_2 & \cdots & a_{k-1} & a_k \cr
1 & 0 & \cdots & 0 & 0 \cr
0 & 1 & \cdots & 0 & 0 \cr
\vdots & & \ddots & & \vdots \cr
0 & 0 & \cdots & 1 & 0
\end{pmatrix}.
$$

### Linear Feedback Shift Register (LFSR, or Tausworthe) generator

This is an MRG with modulus $m = 2$. It works on **bits** $b_n \in \lbrace0, 1\rbrace$:

$$
b_n = (a_1 b_{n-1} + a_2 b_{n-2} + \dots + a_k b_{n-k}) \bmod 2
    = a_1 b_{n-1} \oplus \dots \oplus a_k b_{n-k},
$$

where $\oplus$ is XOR (addition modulo 2). A uniform number is then built from a
block of $L$ consecutive bits, read as a binary fraction (Tausworthe, 1965):

$$
u_n = \sum_{j=1}^{L} b_{ns + j - 1}\thinspace 2^{-j}
\qquad (s = \text{step between blocks}).
$$

- The maximal period is $2^k - 1$.
- In hardware it is literally a shift register with some XOR feedback taps, so
  it is extremely cheap.

The **Mersenne Twister** generator, vastly used in many progamming languages and scientific softwares (Python, MATLAB, R, Ruby e C++) belongs to this family.


### A quick tour of modern generators

| Generator | Year | Period | Notes |
|---|---|---|---|
| LCG | 1951 | $\le m$ | Simple and fast, poor quality in many dimensions. Still useful for understand the basics. |
| Mersenne Twister (MT19937) | 1998 | $2^{19937}-1$ | Huge period, large state (~2.5 kB). Default in Python's `random` module, in MATLAB, in legacy NumPy. Fails a few modern statistical tests. |
| Xorshift family | 2003 | $2^{64}-1$, $2^{128}-1$, ... | Uses only bit shifts and XORs: extremely fast. Variants (`xoshiro256**`) are used e.g. in Julia and in many games. |
| PCG64 | 2014 | $2^{128}$ | LCG for the state + a clever scrambling output function. **Default in NumPy** (`np.random.default_rng`). Small state, fast, excellent statistics. |
| Philox (counter-based) | 2011 | $2^{256}$ | The $n$-th number is $g(\text{key}, n)$: no sequential state update, so you can jump anywhere instantly. Ideal for GPUs and massively parallel codes. |

#### How is "quality" checked?
By running large batteries of statistical tests (like the Kolmogorov-Smirnov test or Pearson’s $\chi ^{2}$ test) on billions of numbers, looking for any detectable deviation from true randomness. A generator that passes all the relevant statistical tests is considered good for simulation purposes.

> **Warning.** None of the generators above is suitable for cryptography (passwords,
> keys, tokens). Statistical quality and unpredictability are different requirements.

## 1.5 Determinism is a feature: reproducibility

Because a PRNG is deterministic, **the same seed always gives the same sequence**,
on any machine, every time. This is enormously useful:

- **Debugging:** a bug that appears "randomly" can be reproduced exactly.
- **Verification:** a referee or a collaborator can rerun your code and get
  bit-for-bit the same numbers and plots.
- **Controlled comparisons:** you can compare two algorithms on *exactly* the same
  random input ("common random numbers").



## Summary

- A PRNG is a deterministic map on a finite state: seed → state → numbers.
- Finite state ⇒ the sequence is eventually periodic. The period depends on the
  parameters and must be enormous compared to the numbers you use.
- The LCG $x_{n+1} = (a x_n + c) \bmod m$ shows all the key ideas; its period
  is at most $m$ and depends strongly on the choice of $a$ and $c$.
- Long period is not enough: look at correlations in several dimensions (RANDU!).
- Do not implement your own generatoe for simulations, use modern generators (NumPy's default PCG64), always seed it, and record the seed for reproducibility.

## Further reading

- C. P. Robert and G. Casella, *Monte Carlo Statistical Methods*, 2nd ed.,
  Springer Texts in Statistics, Springer, New York (2004),
  [doi:10.1007/978-1-4757-4145-2](https://doi.org/10.1007/978-1-4757-4145-2).
- Tausworthe, R. C. (1965), [*Random Numbers Generated by Linear Recurrence Modulo Two*](https://www.jstor.org/stable/2003345). *Mathematics of Computation*, 19(90), 201–209.
- D. E. Knuth, *The Art of Computer Programming, Vol. 2: Seminumerical Algorithms*, ch. 3.
- G. Marsaglia, "Random numbers fall mainly in the planes", *Proc. Natl. Acad. Sci. USA* **61**(1), 25–28 (1968), [doi:10.1073/pnas.61.1.25](https://doi.org/10.1073/pnas.61.1.25).
- M. E. O'Neill, *PCG: A Family of Simple Fast Space-Efficient Statistically Good
  Algorithms for Random Number Generation* (2014), <https://www.pcg-random.org>.
- NumPy documentation, *Random sampling*: <https://numpy.org/doc/stable/reference/random/index.html>.
