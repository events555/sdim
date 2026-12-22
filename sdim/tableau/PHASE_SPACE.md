## One shot at odd dimension: a point instead of a tableau

At an odd $q$, prime or composite, we can simulate one shot of a stabilizer circuit by following one point of a classical phase space. A shot keeps $2n$ integers mod $q$ instead of a tableau of $4n^2$, and a gate changes at most two of them. The method is exact, with noise, resets and feedback included. It is known theory (Gross [1], Veitch et al. [2], Mari and Eisert [3]), and this note writes it down with sdim's phase conventions. `tests/test_phase_space.py` checks every formula below against matrices at $q = 3, 5, 7, 9$ and $15$. The plain Python version it uses is `tests/_phase_space.py`.

All integers below are mod $q$, and $1/2$ means $2^{-1} = (q+1)/2$. So the method needs an odd $q$, and nothing in sections 1 to 5 needs a prime. `MUL` needs a scalar with an inverse, as it does everywhere in sdim. Even $q$ is not covered, and section 7 shows why it can't be.

### 1. Points and operators

Let $\omega = e^{2\pi i/q}$, $X\lvert k\rangle = \lvert k+1\rangle$ and $Z\lvert k\rangle = \omega^k\lvert k\rangle$. The Weyl operators of one qudit are

$$ W(a, b) = \omega^{ab/2} X^a Z^b, \qquad W(a,b)^\dagger = W(-a,-b), \qquad W(u)W(v) = \omega^{-[u,v]/2}\, W(u+v), $$

with $[(a,b),(a',b')] = ab' - ba'$. A point is $u = (x, z)$ and has the operator

$$ A(x, z) = W(x, z)\, \Pi\, W(x, z)^\dagger, \qquad \Pi\lvert k\rangle = \lvert -k\rangle . $$

$A(u)$ is Hermitian with trace 1, and the $q^2$ of them are a basis of the $q\times q$ matrices. For $n$ qudits a point is $u = (x_1, z_1, \dots, x_n, z_n)$ and $A(u)$ is the tensor product. The value of a Weyl operator at a point is

$$ \mathrm{tr}\left[W(a, b)\, A(x, z)\right] = \omega^{bx - az} . $$

In particular $Z$ has the value $\omega^{x}$ and $X^{-1}$ has the value $\omega^{z}$.

Every stabilizer state is a uniform average of $A(u)$ over $q^n$ points. The state with stabilizers $\omega^{p_i} X^{a_i} Z^{b_i}$ is the average over the points at which every one of them has the value 1:

$$ p_i = \tfrac12\, a_i\cdot b_i - b_i\cdot x + a_i\cdot z \qquad (i = 1, \dots, n). \tag{1} $$

$p_i$ is the entry of `phase_vector` in sdim's tableau, since a column $(p, x, z)$ of it stands for $\omega^{p} X^{x} Z^{z}$.

A shot draws one of these points and moves it. The start $\lvert 0\dots0\rangle$ has $x = 0$ and a uniform $z$ on every qudit.

### 2. Gates

A Clifford gate $U$ maps points to points, $U A(u) U^\dagger = A(Su + t)$. For sdim's gates the map is as follows, where $a$ is the first qudit of the gate and $b$ the second:

| Gate | $x$ | $z$ |
|---|---|---|
| `I` | $x$ | $z$ |
| `X`, `X_INV` | $x \pm 1$ | $z$ |
| `Z`, `Z_INV` | $x$ | $z \pm 1$ |
| `H` | $-z$ | $x$ |
| `H_INV` | $z$ | $-x$ |
| `P`, `P_INV` | $x$ | $z \pm (x - 1/2)$ |
| `MUL` $c$ | $c\,x$ | $c^{-1} z$ |
| `CNOT`, `CNOT_INV` | $x_b \pm x_a$ | $z_a \mp z_b$ |
| `CZ`, `CZ_INV` | $x_a$, $x_b$ | $z_a \pm x_b$, $z_b \pm x_a$ |
| `SWAP` | $x_a \leftrightarrow x_b$ | $z_a \leftrightarrow z_b$ |

The linear part $S$ is the rule of the Pauli frame. Only the Paulis and `P` have an offset $t$. The one of `P` comes from its phase $\omega^{k(k-1)/2} = \omega^{k^2/2}\,\omega^{-k/2}$, since the first factor maps $z$ to $z + x$ and the second is $Z^{-1/2}$.

`SPP` and `SPP_INV` are `P` about a Pauli product $W(a, b)$ over several qudits. With $v = b\cdot x - a\cdot z$, the value of the product at the point, they map $(x, z)$ to $(x, z) \pm (v - 1/2)(a, b)$. Only `sdim.magic` runs these two gates.

### 3. Measurement and reset

Let $\Pi_m$ project on $\lvert m\rangle$. Then

$$ \Pi_m\, A(x, z)\, \Pi_m = \delta_{m,x}\, \lvert x\rangle\langle x\rvert = \delta_{m,x}\, \frac1q \sum_{z'} A(x, z') . \tag{2} $$

So the three measuring operations are as follows:

1. `M` records $x$, and then draws a new uniform $z$.
2. `M_X` is `H_INV`, `M` and `H` in sdim. It records $z$, and then draws a new uniform $x$.
3. `RESET` records $x$ in the raw records, sets $x = 0$, and then draws a new uniform $z$.

A measurement always draws one number. The method never learns whether an outcome was random or fixed by the state. When it is fixed, all $q^n$ points of the state give the same value.

### 4. Noise and feedback

$X^a Z^b$ moves the point to $(x + a, z + b)$, and its global phase does not matter. So a Pauli channel draws its exponents and adds them, for `N1` and `N2` with every kind of parameter. `FEEDBACK` applies the Weyl operator of $m\,(a, b)$ for the recorded value $m$, and adds $m\,(a, b)$ to its qudit. sdim has this gate at prime $q$ only.

### 5. Why the law is exact

Let $\rho = \sum_u p(u) A(u)$ with a probability distribution $p$, which holds at the start. Every step above maps $A(u)$ to an average of operators $A(u')$ with nonnegative weights, times the indicator of the recorded value. By induction, the pair (records so far, point) of the shot has the distribution $p_r(u)$ for which $\sum_u p_r(u) A(u)$ is the unnormalized state after the records $r$. Its trace $\sum_u p_r(u)$ is the probability of $r$. This is what the simulation samples, so whole records have the exact law, and not only single outcomes.

### 6. Other states, and the tableau of a shot

**A start from a tableau.** Here $q$ is prime. Let $s_i = (a_i, b_i)$ be the stabilizers and $d_i$ the destabilizers, with $[d_i, s_j] = \delta_{ij}$ and $[d_i, d_j] = [s_i, s_j] = 0$. The points of the state are

$$ u = \sum_i \left(\tfrac12\, a_i\cdot b_i - p_i\right) d_i + \sum_i r_i\, s_i, $$

and a shot draws $r_1, \dots, r_n$ uniformly. The first sum solves (1), and adding a stabilizer to a point leaves (1) as it is. The commutators of the destabilizers with each other aren't used. At composite $q$ a stabilizer group can need up to $2n$ generators, and they have no such destabilizers. We only start from $\lvert 0\dots0\rangle$ there and refuse other tableaus.

**The tableau at the end.** The $X$ and $Z$ parts of the tableau, and which measurements are random, depend on the gates and not on the outcomes, the Pauli noise or the feedback. So one noiseless tableau run gives them for every shot. The phases of the stabilizers are then (1) at the last point of the shot. This works after noise and feedback too.

It needs no prime. The expectation value of a stabilizer is the average of $\omega^{b\cdot x - a\cdot z}$ over the points a shot can have. It has absolute value 1, so all of them give the same number. So each point of a shot gives the right value for every stabilizer. The tableau of composite $q$ stores $\omega^{-p} W(a, b)$, so its phase is $p = b\cdot x - a\cdot z$. Its columns can depend on the way sdim eliminates them, but they always generate the same group up to phases, which is all we use.

### 7. Why this fails at even q

The value $\omega^{bx - az}$ needs the $1/2$ in $W(a, b)$, which doesn't exist mod 2. No other choice of values repairs it. On two qubits the nine operators of the Mermin square can't all have values $\pm 1$ that agree with their products, and Clifford circuits can measure them. At any other even $q$ the $1/2$ is missing too, so this construction does not exist there. We refuse every even $q$.

### 8. Cost

A shot costs a bounded number of additions for each gate and one draw for each qudit and each measurement. It does not depend on $q$ as long as $2q$ fits in a machine word, and nothing grows with $n^2$.

### 9. Where sdim uses it

Two options of `Program` use this method at odd $q$. The defaults do not change.

1. `sample_measurements(shots, method="phase_space")` returns the raw records of independent noisy shots. They have the law of `method="tableau"`.
2. `reference="phase_space"` in the array samplers of the frame simulator makes the noiseless reference shot with it. The detector values do not depend on the reference shot, so they stay the same under the same NumPy seed.

The tableau draws a number only for a random measurement. This method never learns which measurements those are, so it can't give the same outcomes from the same seed. This is why both are options and not the default.

`measurement_results` and `stabilizer_tableau` hold the last shot of the first option, or the reference shot of the second. They run one shot on the tableau when one of them is first read, as section 6 explains.

### References

1. D. Gross, "Hudson's theorem for finite-dimensional quantum systems", J. Math. Phys. 47, 122107 (2006), [arXiv:quant-ph/0602001](https://arxiv.org/abs/quant-ph/0602001).
2. V. Veitch, C. Ferrie, D. Gross and J. Emerson, "Negative quasi-probability as a resource for quantum computation", New J. Phys. 14, 113011 (2012), [arXiv:1201.1256](https://arxiv.org/abs/1201.1256).
3. A. Mari and J. Eisert, "Positive Wigner functions render classical simulation of quantum computation efficient", Phys. Rev. Lett. 109, 230503 (2012), [arXiv:1208.3645](https://arxiv.org/abs/1208.3645).
