## Qudit T gates: the extended detector error model for prime dimensions

This note is the theory behind `sdim.magic`. It gives the qudit version of the extended detector error model of I. H. Kim, "Extended detector error model" (arXiv 2612.09313, equations (5), (6), (9), (10), (11), Theorem 1 and appendix A) and of the model definition in xtim (`docs/xdem.md`, sections 1 to 3). It covers every prime $q$. Sections 1 to 18 take $q \ge 3$. The qutrit case $q = 3$ is included from the start, and section 9 lists every place where it differs from $q \ge 5$. Section 19 gives the qubit case $q = 2$, with xtim's T gate, and shows where it agrees with xtim's model. Sections 20 to 25 treat $q = 2$ together with the odd primes and give its formulas where they differ.

Every formula below is in integers mod $q$, with one sum mod 9 at $q = 3$. No formula needs a $q \times q$ matrix, a loop over residues or a stabilizer tableau. Section 11 gives the cost of every object. Every formula is implemented as plain reference code in `tests/_magic_sparse.py` and `tests/_magic_reference.py` and checked in `tests/test_magic_theory.py` against a dense statevector at $q = 3, 5, 7$. Section 12 maps formulas to tests.

### 1. Conventions

#### 1.1 Gates

We use the gates of sdim as they are defined in `sdim/unitary.py` and `sdim/tableau/tableau_prime.py`. Let $\omega = e^{2\pi i/q}$.

| Gate | Action |
|---|---|
| `X` | $X\lvert k\rangle = \lvert k+1\rangle$ |
| `Z` | $Z\lvert k\rangle = \omega^{k}\lvert k\rangle$ |
| `H` | $H\lvert k\rangle = q^{-1/2}\sum_m \omega^{mk}\lvert m\rangle$ |
| `P` | $P\lvert k\rangle = \omega^{k(k-1)/2}\lvert k\rangle$ |
| `CNOT` | $\lvert j,k\rangle \mapsto \lvert j, k+j\rangle$ |
| `CZ` | $\lvert j,k\rangle \mapsto \omega^{jk}\lvert j,k\rangle$ |
| `MUL` $a$ | $\lvert k\rangle \mapsto \lvert ak\rangle$ |
| `M` | measures $Z$. Outcome $k$ means $Z = \omega^{k}$ |
| `M_X` | measures $X^{-1}$. Outcome $k$ means $X^{-1} = \omega^{k}$ (sdim applies `H_INV`, `M`, `H`) |
| `RESET` | discards the qudit and prepares $\lvert 0\rangle$. It is not a measurement record |

The T gate is as follows:

- $q \ge 5$: $T = \sum_k \omega^{k^3/6}\lvert k\rangle\langle k\rvert$, with $1/6$ taken mod $q$.
- $q = 3$: $T = \mathrm{diag}(1, \xi, \xi^{-1})$ with $\xi = e^{2\pi i/9}$. Equivalently $T = \sum_k \xi^{k^3}\lvert k\rangle\langle k\rvert$, because $k^3 \bmod 9$ depends only on $k \bmod 3$ and takes the values $0, 1, 8$.

`T_INV` is $T^{\dagger}$. We write $\sigma = +1$ for `T` and $\sigma = -1$ for `T_INV`.

In both cases $T = \sum_k t(k)\lvert k\rangle\langle k\rvert$ with a cubic phase $t$. We define

$$\lambda = 1 \ \ (q \ge 5), \qquad \lambda = 2 \ \ (q = 3).$$

$\lambda$ is 6 times the cubic coefficient of $t$, which is $1/6$ for $q \ge 5$ and $1/3$ at $q = 3$. All formulas of this note hold for both cases once $\lambda$ is inserted.

Relation to the literature. Howard and Vala (Phys. Rev. A 86, 022316, equation (24)) give the diagonal third-level gates for $q \ge 5$ as $\omega^{\upsilon_k}$ with $\upsilon_k = \frac{1}{12}k(\gamma' + k(6z' + (2k-3)\gamma')) + k\epsilon'$. The cubic coefficient is $\gamma'/6$. So our $T$ is their gate with $\gamma' = 1$ up to a diagonal Clifford $Z^aP^b$ and a phase. For $q = 3$ our $T$ is their example $\upsilon = (0, 1, 8)$ of equation (28), in units of $2\pi/9$. Another form that appears for qutrits is $\mathrm{diag}(\xi, 1, \xi^{-1})$, which equals $X\,T^{\dagger}X^{\dagger}$. At $q = 3$ we have $T^3 = Z$. For $q \ge 5$ we have $T^q = 1$.

#### 1.2 Paulis, labels and the symplectic form

A Pauli on $n$ qudits is $\omega^{c}\,W(u)$ with a label $u = (x, z) \in \mathbb{Z}_q^{2n}$ and

$$W(u) = \bigotimes_{\nu} X^{x_{\nu}}Z^{z_{\nu}}.$$

The order inside a qudit is $X$ then $Z$. This is the order of sdim's tableau, where a column $(x, z, \text{phase})$ means $\omega^{\text{phase}}W(x, z)$. The symplectic form is

$$[u, v] = z_u\cdot x_v - x_u\cdot z_v \pmod q, \qquad W(u)W(v) = \omega^{[u,v]}\,W(v)W(u).$$

A product of operators acts from right to left. $AB$ means that $B$ acts first.

A Pauli fault with label $p$ at the end of the circuit shifts the measured value of a Pauli with label $o$ by $[o, p]$. With sdim's frame vector $(x, z)$ of the fault this reads as follows: `M` on qudit $\nu$ is shifted by $x_{\nu}$ and `M_X` by $z_{\nu}$. So the label of a fault is its frame of `sdim.program.simulate_frame`, and the frame rules are the conjugation rules of labels.

#### 1.3 Weyl form

For phases we use the Weyl form

$$\widehat W(x, z) = \omega^{x\cdot z/2}\,W(x, z), \qquad \omega^{c}W(x,z) = \omega^{\hat c}\,\widehat W(x,z), \quad \hat c = c - x\cdot z/2 .$$

It has $\widehat W(u)\widehat W(v) = \omega^{[u,v]/2}\,\widehat W(u+v)$. So $\widehat W(u)^e = \widehat W(eu)$, and commuting Weyl operators multiply without a phase. Conjugation by `H`, `CNOT`, `CZ`, `MUL` and `SWAP` changes no Weyl phase. Only `P` and the Pauli gates do (section 5.1).

#### 1.4 Circuits and the normal form

A circuit is a sequence of sdim Clifford gates, `T`, `T_INV`, `M`, `M_X` and `RESET`, with Pauli faults at any place. Paulis controlled by measurement records are added in section 18, where they become coherent gates of this normal form. A measured qudit can be used again, with or without a `RESET`.

A gauge event is one of the following: the start of a qudit, a `RESET`, or a measurement record. The first two prepare a fresh $\lvert 0\rangle$. For the proofs we bring the circuit to a normal form as follows:

1. Every `RESET` gives its qudit a fresh index.
2. Every `M` on a qudit $\nu$ that is used again without a `RESET` becomes a `CNOT` from $\nu$ to a fresh qudit in $\lvert 0\rangle$, which is then measured. `M_X` is `H_INV`, `M`, `H`, as sdim applies it.

Then every measurement is the last operation on its qudit and can be deferred to the end, and the circuit is a unitary $U$ on $\lvert 0\cdots 0\rangle$ followed by measurements. The fresh qudits are exactly the gauge events. This normal form is only used in the proofs. No formula of this note needs the larger qudit count: the gauge events enter as the places where backward propagation writes a gauge entry (section 5).

#### 1.5 Detectors and observables

Each detector or observable $j$ is a linear combination $\sum_i c_{ji} m_i$ of measurement records with no constant term. In the normal form its operator is $O_j = W(o_j)$, the product of $Z_{\nu}^{c}$ for an `M` record and $X_{\nu}^{-c}$ for an `M_X` record. Its outcome is the exponent of the eigenvalue of $O_j$. We write $n$ for the number of detectors and observables together, and we call all of them detectors below.

### 2. Axes and commuting rotations

We label the `T` and `T_INV` gates $g = 1, \dots, N$ in circuit order. Gate $g$ acts on qudit $\nu_g$ with sign $\sigma_g$. Let $C$ be the Clifford circuit that is left when these gates are removed.

The axis of gate $g$ is the Pauli

$$Q_g = C_{>g}\, Z_{\nu_g}\, C_{>g}^{\dagger} = \omega^{c_g} W(v_g),$$

where $C_{>g}$ is the product of the Clifford gates after gate $g$. This is the qudit version of the paper's $Q_g$. Its phase matters, because $\omega Q$ and $Q$ give different gates below.

For a Pauli $Q$ with $Q^q = 1$ let $\Pi^Q_j$ be the projector on its eigenspace $Q = \omega^j$. We define the T gate about $Q$ and the quadratic phase gate about $Q$:

$$T_Q = \sum_j t(j)\,\Pi^Q_j, \qquad S_Q(e) = \sum_j \omega^{e j^2/2}\,\Pi^Q_j, \quad e \in \mathbb{Z}_q .$$

$S_Q(e)$ is a Clifford gate and $S_Q(e)S_Q(e') = S_Q(e+e')$. For $Q = Z$ it is $S_Z(e) = P^{e}Z^{e/2}$. In the paper $T$ is a rotation about one Pauli and a fault leaves a $\pi/4$ rotation. Here $T_Q$ is a cubic phase gate, diagonal in the eigenbasis of $Q$, and a fault leaves $S_Q(e)$. We keep the word rotation for $S_Q(e)$ and call $e$ its exponent.

Moving every gate to the end gives, with no assumption,

$$U = T_{Q_N}^{\sigma_N}\cdots T_{Q_1}^{\sigma_1}\, C. \tag{2.1}$$

The rotations commute when $[v_g, v_h] = 0$ for all $g, h$. Then all $T_{Q_g}$, all $S_{Q_g}(e)$ and all $Q_g$ commute with each other. We write $R$ for the product of the $T_{Q_g}^{\sigma_g}$, so $U = RC$.

### 3. One fault

#### 3.1 The single gate identity

For all $a, b \in \mathbb{Z}_q$ and $\sigma = \pm 1$:

$$T^{\sigma} X^aZ^b\, T^{-\sigma} = \varphi_\sigma(a)\; X^a Z^{\,b + \sigma\lambda a^2/2}\; S_Z(\sigma\lambda a) \tag{3.1}$$

$$\phantom{T^{\sigma} X^aZ^b\, T^{-\sigma}} = \varphi_\sigma(a)\; X^a Z^{\,b + \sigma\lambda a(a+1)/2}\; P^{\sigma\lambda a}. \tag{3.2}$$

The scalar is $\varphi_\sigma(a) = \omega^{\sigma a^3/6}$ for $q \ge 5$ and $\varphi_\sigma(a) = \xi^{\sigma a^3}$ for $q = 3$, with $a \in \{0, 1, 2\}$. In (3.2) $a(a+1)/2$ is the integer triangular number.

Proof. $T X^a T^{\dagger}\lvert k\rangle = \frac{t(k+a)}{t(k)}\lvert k+a\rangle$, and $t(k+a)/t(k)$ is $\omega$ to the power $\lambda(a k^2 + a^2 k)/2$ times $\varphi_+(a)$. The factor $\omega^{\lambda a k^2/2}$ is $S_Z(\lambda a)$ and $\omega^{\lambda a^2 k/2}$ is $Z^{\lambda a^2/2}$. $Z^b$ commutes with $T$.

Read as a fault before the gate, (3.1) says $T^\sigma\,(X^aZ^b) = \big[\varphi\,X^aZ^{b+\sigma\lambda a^2/2}S_Z(\sigma\lambda a)\big]\,T^\sigma$. This is the qudit version of equation (5) of the paper. Three things differ from the qubit case:

1. The exponent of the rotation left behind is $\sigma\lambda a$. It is an element of $\mathbb{Z}_q$ and it is linear in the fault.
2. The Pauli left behind is $X^aZ^{b+\sigma\lambda a^2/2}$. It is quadratic in the fault.
3. At $q = 3$ the scalar is a ninth root of unity. It is a global phase and never enters a law.

#### 3.2 The shift of an axis

For a Pauli label $p$ and an axis $Q = \omega^c W(v)$ let $a = [v, p]$. Then

$$W(p)^{\dagger}\,\Pi^Q_j\,W(p) = \Pi^Q_{j-a}. \tag{3.3}$$

$W(p)$ moves the eigenspace $j$ of $Q$ to $j + a$. We call $a$ the shift of the axis by $p$.

#### 3.3 The pushed-through fault

Let a Pauli fault act just before position $t$, and let $p$ be its label pushed to the end of the circuit through the Clifford gates after $t$ (the T gates are skipped). We define, for every gate $g$,

$$\tau_g = [v_g, p]\ \text{ if gate } g \text{ comes after the fault}, \qquad \tau_g = 0 \ \text{ otherwise},$$

$$E_g = \lambda\,\sigma_g\,\tau_g .$$

When the rotations commute, the noisy circuit equals the noiseless circuit followed by the error

$$E = \Phi\; W(p)\;\prod_{g} Q_g^{\,E_g\tau_g/2}\; S_{Q_g}(E_g), \tag{3.4}$$

with the scalar $\Phi = \prod_g \varphi_{\sigma_g}(\tau_g)$ times the phase that the fault collected from the Clifford gates. The rotations act first. This is the qudit version of equation (6).

Proof. The noisy circuit is $E\,U$ with $E = A\,F\,A^{\dagger}$, where $A$ is the circuit after the fault. By (2.1) applied to $A$ we have $A = R_{>}C_{>}$, with $R_>$ the product of the $T_{Q_g}^{\sigma_g}$ of the later gates. $C_> F C_>^{\dagger}$ is the Pauli $W(p)$ up to a phase. By (3.3), $T_Q^\sigma W(p) T_Q^{-\sigma} = W(p)\sum_j \big(t(j+a)/t(j)\big)^{\sigma}\Pi^Q_j$ with $a = [v, p]$, and this is $\varphi_\sigma(a)\,W(p)\,Q^{\sigma\lambda a^2/2}S_Q(\sigma\lambda a)$ as in 3.1. The factors that appear are functions of the axes, so they commute with the remaining $T_{Q_h}$.

In frame terms $\tau_g$ is the X component of the fault's frame on qudit $\nu_g$ at the moment the frame reaches gate $g$. Only gates that the fault reaches with a nonzero X component there are listed. $\tau$ is linear in the fault: for the fault $X^aZ^b$ at one place, $\tau = a\,\tau^X + b\,\tau^Z$ with the rows of the two unit faults, as for the linear response $f = a f^X + b f^Z$, $f_j = [o_j, p]$.

### 4. The composite of a fault set

Let faults $i = 1, \dots, k$ occur, with pushed labels $p_i$, linear responses $f_i$ and shift rows $\tau_i$. We define the totals

$$F = \sum_i f_i, \qquad T_g = \sum_i \tau_{ig}.$$

The total error is

$$E_k \cdots E_1 \;\propto\; W(P)\,\prod_g S_{Q_g}(\eta_g), \tag{4.1}$$

$$\eta_g = \lambda\,\sigma_g\,T_g, \qquad M_g = \frac{\eta_g T_g}{2} = \frac{\lambda\sigma_g T_g^2}{2}, \qquad P = \sum_i p_i + \sum_g M_g\,v_g .$$

The exponents add mod $q$ and the Pauli part gains $Q_g^{M_g}$. The composite depends on the fault set only through $F$ and $T$. The order of the faults does not enter. A sampler therefore needs no time sort of the fired faults, unlike xtim, where an X part negates the later rotations and the order matters.

Proof. Take the faults in circuit order (faults at the same place in the order in which they are applied) and write $E_i \propto W(p_i)K_i$ with $K_i = \prod_g Q_g^{E_{ig}\tau_{ig}/2}S_{Q_g}(E_{ig})$, $E_{ig} = \lambda\sigma_g\tau_{ig}$. To move $K_i$ to the right of an earlier $W(p_{i'})$ we use, from (3.3) with $a = [v, p]$,

$$W(p)^{\dagger}\,S_Q(e)\,W(p) = \omega^{e a^2/2}\; S_Q(e)\; Q^{\,e a}. \tag{4.2}$$

So each earlier fault $i'$ adds the Pauli $Q_g^{E_{ig}\tau_{i'g}}$. Here the shift of axis $g$ by $p_{i'}$ is $[v_g, p_{i'}]$, and it equals $\tau_{i'g}$ because gate $g$ comes after fault $i$ and so after fault $i'$. The ordered product gives

$$M_g = \sum_i E_{ig}\Big(\sum_{i' < i}\tau_{i'g} + \frac{\tau_{ig}}{2}\Big) = \lambda\sigma_g\Big(\sum_{i'<i}\tau_{ig}\tau_{i'g} + \sum_i\frac{\tau_{ig}^2}{2}\Big) = \frac{\lambda\sigma_g}{2}\Big(\sum_i\tau_{ig}\Big)^2 .$$

The cross terms are symmetric in $i$ and $i'$, because $\tau_{ig} = 0$ for every gate before fault $i$. This is where the order drops out.

Equation (4.2) is the third difference from the qubit case. For a qubit an X part turns a later rotation into its inverse. For odd $q$ it does not change the exponent. It adds a Pauli, and the Paulis that the faults add to each other are the cross terms of $T_g^2$.

The composite needs $\tau_{ig}$ only for gates $g$ after fault $i$. This is why the fault table lists only the later gates.

### 5. The model

#### 5.1 Backward propagation

All objects of the model come from one backward sweep over the circuit, of the kind `_backward_kernel` in `sdim/dem.py` already does for detectors. Each detector $j$ and each axis $g$ is a sparse Pauli in Weyl form, $\omega^{c}\,\widehat W(x, z)$, that is conjugated backward, $O \mapsto G^{\dagger}OG$, through every Clifford gate $G$. The rules are as follows (all right-hand sides use the values before the step):

| Step backward through | Update of $(x, z)$ on its qudits | Update of $c$ |
|---|---|---|
| `H` | $(x, z) \to (z, -x)$ | none |
| `H_INV` | $(x, z) \to (-z, x)$ | none |
| `P` | $z \to z - x$ | $c \to c + x/2$ |
| `P_INV` | $z \to z + x$ | $c \to c - x/2$ |
| `X`, `X_INV` | none | $c \to c \pm z$ |
| `Z`, `Z_INV` | none | $c \to c \mp x$ |
| `MUL` $a$ | $(x, z) \to (x/a,\ a z)$ | none |
| `CNOT` $(c, t)$ | $x_t \to x_t - x_c,\ z_c \to z_c + z_t$ | none |
| `CNOT_INV` | $x_t \to x_t + x_c,\ z_c \to z_c - z_t$ | none |
| `CZ` $(c, t)$ | $z_t \to z_t - x_c,\ z_c \to z_c - x_t$ | none |
| `CZ_INV` | $z_t \to z_t + x_c,\ z_c \to z_c + x_t$ | none |
| `SWAP` | exchange | none |
| `T`, `T_INV` | none (the gate is skipped) | none |

The events of the sweep are as follows:

1. At a measurement record $i$ on qudit $\nu$, the record is a gauge event $k$. Every operator with a component $(x, z)$ on $\nu$ that does not commute with the measured Pauli writes a gauge entry and keeps its component: the entry is $x$ for `M` and $z$ for `M_X`, so $\kappa_{gk} = x_{g,\nu}$ or $z_{g,\nu}$ for an axis and $\zeta_{jk} = x_{j,\nu}$ or $z_{j,\nu}$ for a detector. Then every detector $j$ that reads the record with coefficient $c_{ji}$ gains the component $(0, c_{ji})$ for `M` and $(-c_{ji}, 0)$ for `M_X` on $\nu$. This is the `M` rule of `_backward_kernel`. In the normal form it is the backward step through the `CNOT` onto the fresh qudit.
2. At gate $g$ (a `T` or `T_INV` on qudit $\nu$), reading the components just after the gate:
   - $\mathrm{img}_{gj} = -x_{j,\nu}$ for every detector $j$ with X component $x_{j,\nu}$ on $\nu$. This is $[o_j, v_g]$, the response of detector $j$ to a unit Z fault right after the gate.
   - If a later axis $h$ has a nonzero X component on $\nu$, then $[v_g, v_h] \ne 0$ and the rotations do not commute. The circuit is refused, naming gates $g$ and $h$.
   - Axis $g$ starts as $(0, 1)$ on $\nu$ with $c = 0$.
3. At a noise place $(t, \nu)$ the unit fault rows are read from the components $(x, z)$ on $\nu$: for the unit X fault $f_j = z_{j,\nu}$ and $\tau_g = z_{g,\nu}$, for the unit Z fault $f_j = -x_{j,\nu}$ and $\tau_g = -x_{g,\nu}$. Only live axes have components, and these are the axes of later gates.
4. At a gauge event $k$ that prepares qudit $\nu$ (a `RESET`, or the start of the circuit), every operator with a component $(x, z)$ on $\nu$ writes $-x$ to its gauge row and drops the component: $\kappa_{gk} = -x_{g,\nu}$ for an axis and $\zeta_{jk} = -x_{j,\nu}$ for a detector. The Z part acts trivially on $\lvert 0\rangle$.
5. When the sweep ends, the remaining phase of axis $g$ is $b_g$ and the remaining phase of detector $j$ is $c_j$.

In the words of the existing DEM code: axis $g$ is a virtual `M` on qudit $\nu_g$ at the place of gate $g$. $\tau_g$ of a fault is the response of that virtual measurement. $\mathrm{img}_g$ is the response of the real detectors to a unit Z fault right after gate $g$. $\kappa_{g}$ and $\zeta_j$ are the responses of the virtual and the real detectors to a unit Z fault right after each preparation, and at a record their sensitivity to the randomness of that measurement. The commutation test asks that no virtual measurement responds to a unit Z fault right after an earlier gate. The only new quantities are the phases $b_g$ and $c_j$, which follow the two phase rules of the table. In a Clifford circuit $\zeta_j = 0$ is the condition for a deterministic detector and $c_j$ is then its noiseless value.

#### 5.2 The model state and the axes

The extended detector error model has

- $n$ readout qudits, one per detector and observable, prepared in $\lvert +\rangle = H\lvert 0\rangle$ and measured with `M_X`,
- one gauge qudit per gauge column (a gauge event that is kept by the compression of section 5.5), prepared in $\lvert +\rangle$ and never measured,
- one image per axis:

$$\widehat Z_g = \omega^{b_g}\; Z[\mathrm{img}_g]\; Z[\kappa_g],$$

where $Z[\mathrm{img}_g]$ is $Z^{\mathrm{img}_{gj}}$ on readout qudit $j$ and $Z[\kappa_g]$ is $Z^{\kappa_{gk}}$ on gauge qudit $k$.

If the gauge qudits are in the computational basis state $u$, then axis $g$ has the value

$$j_g(u) = b_g + \kappa_g\cdot u .$$

The gauge qudits are in $\lvert +\rangle$, so $u$ is uniform. The rows $\kappa_g$ are sparse, and a shot only needs the entries of $u$ that the rotated axes touch.

The model reproduces the stabilizer state $\lvert S\rangle = C\lvert 0\cdots0\rangle$ on the axes in the following sense. For every $e \in \mathbb{Z}_q^N$,

$$\langle S\rvert \prod_g Q_g^{e_g}\lvert S\rangle = \begin{cases}\omega^{\,b\cdot e} & \text{if } \sum_g e_g\kappa_g = 0,\\ 0 & \text{otherwise.}\end{cases} \tag{5.1}$$

Proof. $\langle S\rvert Q^e\lvert S\rangle = \langle 0\rvert \prod_g B_g^{e_g}\lvert 0\rangle$ with $B_g = C^{\dagger}Q_gC = \omega^{b_g}\widehat W(x_g, z_g)$, the backward propagated axis. The $B_g$ commute, so the product is $\omega^{b\cdot e}\,\widehat W(\sum_g e_g(x_g, z_g))$ by section 1.3. On $\lvert 0\cdots 0\rangle$ its expectation is 0 unless the X part $\sum_g e_g x_g = -\sum_g e_g\kappa_g$ vanishes, and then the operator is a product of $Z$'s with expectation 1.

No stabilizer tableau enters. The stabilizer generators of $\lvert S\rangle$ are the $Z$ of each fresh qudit of the normal form pushed forward, and $\kappa_{gk} = [v_g, \text{generator}_k]$, but the backward sweep gives the same numbers directly.

#### 5.3 Mechanisms

Each unit fault (X or Z at a noise place) has one row of the fault table, in sparse form:

- $f$: the detectors it shifts, with coefficients (as today),
- $\tau$: the axes of later gates it shifts, with coefficients. A fault lists only the axes it rotates.

Nothing else is stored per fault. For a fired fault with coefficients $c_u$ on the unit faults of one place,

$$f = \sum_u c_u f^{u}, \qquad \tau = \sum_u c_u\tau^{u}, \qquad E_g = \lambda\sigma_g\tau_g, \qquad \text{Pauli term } E_g\tau_g/2 \text{ on axis } g .$$

$f$, $\tau$ and $E$ are linear in the coefficients. The Pauli term is a quadratic form in them. This is the quadratic term that sdim's current linear mechanisms do not have. A two-qudit fault at one place is one fault with $\tau$ the sum over both qudits.

Gauge shifts. Some unit faults have a row that is not zero and still change nothing. A unit Z fault right after a preparation acts on $\lvert 0\rangle$. A unit Z fault right after an `M`, and a unit X fault right after an `M_X`, acts on an eigenstate of the measured Pauli. By events 1 and 4 of section 5.1 the row $(f, \tau)$ of such a fault is, up to a sign, the column of that gauge event: the entries $\zeta_{jk}$ on the detectors and $\kappa_{gk}$ on the axes, before the compression of section 5.5. These axes all belong to later gates, because an axis is propagated backward from its gate. The law depends on the fault set through $(F, T)$ only, so every fault whose row is a multiple of one gauge column changes no law, alone or in a composite. A Z fault right before an `M` and an X fault right before an `M_X` are of this kind, because the sweep keeps their map through the measurement. `sdim.magic.model` leaves these rows out of the fault table. The test is one hash per row against the gauge columns scaled to a leading 1. A row that is a combination of several gauge columns is also trivial, but finding it needs an elimination, and the table keeps it.

In the model the fault is the operator

$$E' = X[\chi]\; Z[f]\;\prod_g \widehat Z_g^{\,E_g\tau_g/2}\; S_{\widehat Z_g}(E_g), \tag{5.2}$$

the rotations first. $Z[f]$ acts on the readout qudits. $X[\chi]$ acts on qudits that are not read and must shift every axis image by $\tau_g$. The law of section 6 depends on the mechanisms through $f$ and $\tau$ only, so the sampler never builds $\chi$.

#### 5.4 The operator model with hidden qudits

Equation (5.2) needs an $X[\chi]$ with $\kappa_g\cdot\chi = \tau_g$ for all $g$, and with the gauge rows alone this may have no solution: a fault can flip a stabilizer of $\lvert S\rangle$ that is a product of axes. As in the paper and in xtim, hidden qudits in $\lvert 0\rangle$ record such flips. They are needed only to write each mechanism as an operator (for a file format like xdem, or for Clifford corrections). The reduced model is built as follows:

1. Go through the axes in circuit order. Axis $g$ is a pivot if $\kappa_g$ is not in the span of the earlier rows. The pivots get the $r$ gauge qudits of the reduced model, $r = \mathrm{rank}\,\kappa$, and every other axis gets the coordinates $\kappa'_g$ of its row in the pivot rows.
2. For a non-pivot axis $g$ the relation $Q_g\prod_{\pi}Q_\pi^{-\kappa'_{g\pi}}$ is $\omega^{b'_g}$ times a stabilizer of $\lvert S\rangle$. This defines $b'_g$, and $b'_\pi = 0$ on pivots. In terms of section 5.2, $b'_g = b_g - \sum_\pi\kappa'_{g\pi}b_\pi$.
3. The labels of these relations span a space of dimension $m$. Pivoting again among them gives $m$ hidden qudits and rows $\varsigma_g$.
4. $\widehat Z_g = \omega^{b'_g}Z[\mathrm{img}_g\,\vert\,\kappa'_g\,\vert\,\varsigma_g]$, and $\chi$ solves $(\kappa'_g\,\vert\,\varsigma_g)\cdot\chi = \tau_g$ for all $g$, where now $\tau_g = [v_g, p]$ is needed for every gate, also the earlier ones.

This reduced model has the same law as the model of 5.2. It is the model of the paper's equations (10) and (11) with $\mathbb{Z}_q$ exponents. It costs an elimination over the $N$ gauge rows and is not on the path of the sampler.

`sdim.magic.operator_model` builds it from the sweep of section 5.1 as follows:

1. The strict $\tau_g$ of a gate before the fault. Both $v_g$ and $p$ are pushed through the gates after the fault, so $[v_g, p]$ is the product of the fault with $Z_{\nu_g}$ pushed forward from gate $g$ to the fault. The sweep of section 5.1 run over the reversed circuit, with every Clifford gate inverted and every T gate a virtual record of its own axis, reads this product at the place of the fault. In that circuit `M` and `M_X` are the identity, because they leave the component on their qudit that a later fault sees, and a `RESET` drops the component. A record that a Pauli controlled by records reads (section 18) is a qudit $f_r$ there, as in the normal form of section 18.2. Its measurement is the inverse of $\mathrm{CNOT}(\nu, f_r)$ for `M` and of $H_\nu\,\mathrm{CNOT}(\nu, f_r)\,H_\nu^{\dagger}$ for `M_X`, the gates whose backward rules are those of event 1 of section 5.1. Each feedback is the inverse of its gate (18.1), $\mathrm{CNOT}(f_r, \nu')^x\,\mathrm{CZ}(f_r, \nu')^z$. So an axis with an X part on $\nu$ at the measurement carries it to $f_r$, and a later feedback from $f_r$ moves it onto the qudit it controls, where a later fault sees it. The diagonal $D$ of (18.1) acts on $f_r$ alone, which no fault touches, and is left out.
2. The hidden qudits. A relation $R = \sum_ge_gv_g$ that is a stabilizer label is $\sum_ka_k\,\mathrm{gen}_k$ with independent generators, so it is the identity exactly when every $a_k$ is 0. With the destabilizer $X_k$ of each fresh qudit pushed forward, $a_k = [R, X_k] = \sum_ge_g\,\tau_g(X_k)$, the response of the axes to a unit X fault right after the preparation $k$. Without feedback a record's fresh qudit gets only X components from an axis, through the `CNOT` of the normal form, so records do not enter, and the starts and `RESET`s suffice. A Pauli controlled by record $r$ gives an axis a Z component on $f_r$ (Proposition 18.2), which the sweep holds in the map of the record until its measurement, where $f_r$ is prepared in $\lvert 0\rangle$. So for each such record a unit X fault on $f_r$ right after its measurement is one more preparation. The hidden pivots are the non-pivot axes whose vector $a$ is independent of the earlier ones, and $\varsigma_g$ are the coordinates.
3. The faults. A fault whose rows $(f, \tau)$ are empty but whose strict $\tau$ is not, a fault that only an earlier axis sees, changes no law and has an X string. `operator_model` keeps it as a mechanism, as xtim keeps a line with an `x` field, and it merges two faults on one line only when their strict $\tau$ agree as well. It also keeps a fault whose X part is a stabilizer of the state where it acts, such as an X right after a preparation in $\lvert+\rangle$. Its response is a gauge shift, so `sdim.magic.model` leaves it out (section 7). It changes no law, but a decoder's hypothesis can name it, and the corrections of section 20 read its shifts, as xtim's do.

`tests/test_magic_operator.py` compares the strict $\tau$ of every unit fault, the pivots, $\kappa'$, $b'$, the hidden pivots and $\varsigma$ with the dense reference of `tests/_magic_reference.py` at $q = 3, 5, 7$, and the law of the dense reduced model with the law of section 6. With feedback, `test_operator_model_with_feedback_is_that_of_the_coherent_circuit` finds the strict $\tau$, the pivots, $\kappa'$, $b'$, the hidden qudits and $\chi$ of the coherent version (18.1), at $q = 2, 3, 5, 7$ and the three large primes, on an active reset whose first axis gives a hidden qudit and on two teleportations of $T\lvert+\rangle$, one with an `M_X` record. Leaving out the feedback, the `H` of `M_X` or the probe of the record each fails it.

#### 5.5 Compression of the gauge rows

The raw gauge row of an axis has one entry per gauge event in its backward cone, which grows with the number of rounds. After the sweep the rows are restricted to a column basis as follows:

1. Stack the rows $\kappa_g$ of all axes and $\zeta_j$ of all detectors into one sparse matrix $K$. Its columns are the gauge events.
2. Drop every column that equals an earlier column up to a scalar. This takes one hash per column, on the column scaled so that its first entry is 1.
3. Among the remaining columns keep a basis of the column space, by elimination with modular inverses. Restrict every $\kappa_g$ and $\zeta_j$ to the kept columns. These are the gauge columns of sections 5.2, 6 and 7.

This is exact, for three reasons. Write $K = K_BC$ with $K_B$ the kept columns and $C$ of full row rank.

1. The law. $Ku$ with $u$ uniform is uniform on the column space of $K$, and so is $K_Bu'$ with $u'$ uniform. This holds for every subset of rows, so the joint law of the axis values $j_g(u)$ does not change.
2. (D2) is a linear identity among rows of $K$. It holds on the kept columns if and only if it holds on all columns.
3. (D1) reads $K^{\mathsf T}DK = 0$ for a diagonal matrix $D$ of weights. Since $K = K_BC$ and $C$ has full row rank, it holds if and only if $K_B^{\mathsf T}DK_B = 0$.

On an X-basis repetition memory with a T layer in the middle, the raw rows have one entry per earlier round and the compressed rows have at most 2 entries for every number of rounds (`test_s11_repetition_memory_gauge_rows_stay_short`). A basis of original columns is not always the shortest choice. When T layers sit at several rounds, a triangular change of columns ($u' = Cu$ with $C$ triangular, which is again uniform) can shorten the rows further. It is exact by the same three arguments. The reference code does not implement it.

### 6. The law of a composite

#### 6.1 Offset and coin space

Let a set of fired faults have the totals $(F, T)$ of section 4. Let $x \in \mathbb{Z}_q^n$ be the vector of detector and observable outcomes, relative to their noiseless values. Then $x$ is uniform on $\text{offset} + \text{coins}$ with

$$\text{offset} = F + \lambda\sum_g \sigma_g\,T_g\Big(\frac{T_g}{2} + b_g\Big)\,\mathrm{img}_g, \tag{6.1}$$

$$\text{coins} = \mathrm{span}\Big\{\sum_g \sigma_g\,T_g\,\kappa_{gk}\,\mathrm{img}_g \;:\; k \text{ a gauge column}\Big\}. \tag{6.2}$$

All sums run over the rotated axes, the axes with $T_g \ne 0$. In terms of section 4 the offset is $F + \sum_g(M_g + \eta_gb_g)\mathrm{img}_g$ and the coin rows are $\sum_g\eta_g\kappa_{gk}\mathrm{img}_g$. A basis of the coin space is found by elimination with modular inverses, and the offset is defined modulo the coin space.

#### 6.2 Single faults

A single fault with rows $(f, \tau)$ has the law (6.1), (6.2) at $F = f$, $T = \tau$, and the law of any fault set is the law of one fictitious fault with the summed rows. For the fault with coefficient $c$ times a unit fault, $\tau \to c\tau$: the coin space is the same for every $c \ne 0$ and the offset is

$$c f + \lambda\sum_g\sigma_g\Big(\frac{c^2\tau_g^2}{2} + c\,\tau_g b_g\Big)\mathrm{img}_g . \tag{6.3}$$

The quadratic term matters already for single faults. `test_s6_single_fault_needs_quadratic_term` has single X faults at $q = 3, 5, 7$ whose law is a plain shift different from $f$.

#### 6.3 Plain shifts

The shot is a plain shift, with no random outcome, exactly when every coin row of (6.2) is zero. If $T = 0$, which is the same as $\eta = 0$ because $\lambda\sigma_g$ is a unit, the shot is exactly the shift $F$ of the conventional detector error model. This holds in particular when no fired fault has a $\tau$ row. A plain shift that differs from $F$ needs $T \ne 0$ with every coin row zero. It is then the offset (6.1).

#### 6.4 Sampling

Draw $u_k$ uniform in $\mathbb{Z}_q$ for the gauge columns $k$ in the rows $\kappa_g$ of the rotated axes. Then

$$x = F + \lambda\sum_g \sigma_g\,T_g\Big(\frac{T_g}{2} + j_g(u)\Big)\,\mathrm{img}_g, \qquad j_g(u) = b_g + \kappa_g\cdot u, \tag{6.4}$$

is a sample of the law. No elimination and no time sort is needed for a sample.

`sdim.magic.compile_sampler` implements (6.4). The faults of a shot come from the walk of `sdim.dem`'s compiled sampler, and a coin is drawn only for a gauge column in the row $\kappa_g$ of an axis with $T_g \ne 0$ and $\mathrm{img}_g \ne 0$. An axis with $\mathrm{img}_g = 0$ adds nothing to (6.4), so the sampler drops its entries from the rows $\tau$ when it is compiled.

#### 6.5 Proof

Let $E \propto W(P)\prod_g S_{Q_g}(\eta_g)$ as in (4.1) and $\lvert\Psi\rangle = RC\lvert 0\rangle$. The law of $x$ has the characteristic function $\mathbb{E}\,\omega^{J\cdot x} = \omega^{-J\cdot r}\langle\Psi\rvert E^{\dagger}O^{J}E\lvert\Psi\rangle$ for $J \in \mathbb{Z}_q^n$, with $O^J = \prod_j O_j^{J_j}$ of label $o_J = \sum_j J_j o_j$ and $r$ the noiseless outcomes. Let $s_g = [v_g, o_J] = -J\cdot\mathrm{img}_g$. By (4.2),

$$E^{\dagger}O^JE = \omega^{[o_J, P] - \sum_g\eta_gs_g^2/2}\; O^J\prod_g Q_g^{-\eta_gs_g}.$$

$O^J$ stabilizes $\lvert\Psi\rangle$ up to $\omega^{J\cdot r}$ and the axes commute with $R$. So with $e_g = \eta_gs_g$ and (5.1),

$$\mathbb{E}\,\omega^{J\cdot x} = \omega^{[o_J,P]-\sum_g\eta_gs_g^2/2}\,\langle S\rvert Q^{-e}\lvert S\rangle = \begin{cases}\omega^{[o_J,P]-\sum_g\eta_g s_g^2/2 - b\cdot e} & \text{if } \sum_g\eta_gs_g\kappa_g = 0,\\ 0 & \text{otherwise.}\end{cases}$$

In the first case $Q^{e}$ is a stabilizer of $\lvert S\rangle$ up to a phase and a product of axes, so it has $\lvert\Psi\rangle$ as an eigenvector. $O^J$ has it too, so the two commute: $\sum_g\eta_gs_g^2 = 0$. With $[o_J, P] = J\cdot F + \sum_g M_g\,J\cdot\mathrm{img}_g$ the exponent is $J\cdot\text{offset}$. The set of $J$ of the first case is the annihilator of the coin space. A law with this characteristic function is uniform on $\text{offset} + \text{coins}$.

#### 6.6 A first-order model for decoders

A decoder that reads independent line mechanisms needs, for each mechanism, lines whose span holds every outcome the mechanism can cause. Let a mechanism have the rows $(f_i, \tau_i)$, $i = 1, \dots, r$, and let the sums run over the axes $g$ with $\mathrm{img}_g \ne 0$. A fault with coefficients $c$ has $F = \sum_i c_if_i$ and $T = \sum_i c_i\tau_i$. Inserting these into (6.1) and (6.2) gives

$$\text{offset}(c) = \sum_i c_iA_i + \sum_{i \le i'} c_ic_{i'}\,\beta_{ii'}B_{ii'}, \qquad \text{coin row } k = \sum_i c_iw_{ik},$$

$$A_i = f_i + \lambda\sum_g\sigma_g\tau_{ig}b_g\,\mathrm{img}_g, \qquad B_{ii'} = \sum_g\sigma_g\tau_{ig}\tau_{i'g}\,\mathrm{img}_g, \qquad w_{ik} = \sum_g\sigma_g\tau_{ig}\kappa_{gk}\,\mathrm{img}_g,$$

with $\beta_{ii} = \lambda/2$ and $\beta_{ii'} = \lambda$ for $i < i'$. Let

$$S = \mathrm{span}\{A_i,\ B_{ii'},\ w_{ik}\}. \tag{6.6}$$

$S$ is the smallest subspace that holds every outcome of every fault of a subgroup mechanism. Every outcome is $\text{offset}(c)$ plus a coin vector, so it lies in $S$. Conversely, $\text{offset}(c)$ is an outcome of $c$, and so is $\text{offset}(c)$ plus any coin row. Let a linear form vanish on every outcome. It then vanishes on every coin row, so on every $w_{ik}$ (take $c$ a unit vector). It also vanishes on $\text{offset}(c)$ for all $c \in \mathbb{F}_q^r$, a polynomial of degree at most 2 in each $c_i$. For $q \ge 3$ the monomials $c_i$ and $c_ic_{i'}$ are linearly independent functions on $\mathbb{F}_q^r$, so the form vanishes on every $A_i$ and $B_{ii'}$.

`to_generator_lines` of `sdim.magic` gives one line per basis vector of $S$, each with the probability of the mechanism, by the basis rule of `DetectorErrorModel.to_generator_lines`. It reads at most $r + r(r+1)/2 + rK$ generators, $K$ the gauge columns in the rows $\kappa_g$ of the rotated axes, and no value of $c$. We call it the first-order decoder model. The lines contain the support of each mechanism and do not keep its law. For one row the exact offset is $cA + c^2B'$ with $B' = \lambda\sum_g\sigma_g\tau_g^2/2\;\mathrm{img}_g$, and the lines replace the law by independent uniform coefficients on a basis of $S$. The quadratic term $c^2B'$ is therefore not a term of the model, only a direction of $S$. At $q = 3$, $c^2 = 1$ for $c = 1, 2$, and the offset is $cA + B'$. A mechanism with every $\tau_i = 0$ has $S = \mathrm{span}\{f_i\}$ and the lines of `sdim.dem`, which are exact for a mechanism of rank 1. A mechanism whose faults change nothing has $S = 0$ and no line. Sampling always uses the exact law.

A table mechanism fires the rows of its table, not every combination of its coordinates. Row $k$ with probability $p_k$ has an exact law of its own. Its shift or offset spans one line, and its coin space a basis of lines. These lines are grouped as `sdim.dem` groups the shifts of a table, and a line gets $\pi = \min(1, t q/(q-1) + s)$, with $t$ the total of the rows whose shift or offset lies on it and $s$ the total of the rows that have it as a coin line. A line with probability $\pi$ is non-zero with probability $\pi(1 - 1/q)$, which is $t$ for the shifts and $p_k(1 - 1/q)$ for a coin line. A table whose rows rotate no axis gets the lines of `sdim.dem`.

The span of the rows $f_i$ and the rows $\mathrm{img}_g$ of the rotated axes also holds every outcome, but it can be much larger than $S$. On the surface code memory with a layer of T gadgets, which act as the identity, $S$ adds no direction to the lines of the circuit without the gadgets, while the larger span does.

### 7. The determinism test

The test is on the real circuit, not on its T-free skeleton. For detector or observable $j$ let $A_j$ be the set of axes with $\mathrm{img}_{gj} \ne 0$ and $s_g = -\mathrm{img}_{gj}$. The outcome is deterministic without noise if and only if both of the following hold:

$$\text{(D1)}\qquad \sum_{g\in A_j}\sigma_g\,s_g\,\kappa_g\kappa_g^{\mathsf T} = 0,$$

$$\text{(D2)}\qquad \zeta_j = \lambda\sum_{g\in A_j}\sigma_g\,s_g\Big(b_g + \frac{s_g}{2}\Big)\,\kappa_g .$$

(D1) is an identity of symmetric matrices indexed by gauge columns and (D2) an identity of sparse vectors. The noiseless outcome is then

$$r_j = c_j + \sum_{g\in A_j}\sigma_g\Big(\frac{s_g^3}{12} - \frac{s_g\,b_g^2}{2}\Big) \qquad (q \ge 5),$$

$$r_j = c_j - \sum_{g\in A_j}\sigma_g\,s_g\,(1 + b_g^2) - \frac{1}{3}\Big(\sum_{g\in A_j}\sigma_g\,s_g^3 \bmod 9\Big) \qquad (q = 3),$$

where at $q = 3$ the $s_g$ are taken in $\{0, 1, 2\}$ and the sum mod 9 is a multiple of 3 whenever (D1) and (D2) hold. If the test fails, the outcome is not deterministic. If no product of axes completes $O_j$ to a stabilizer of $\lvert S\rangle$, the outcome is uniform on $\mathbb{Z}_q$.

The test only reads the axes that the detector does not commute with. It does not enumerate gauge values. For a detector with $A_j$ empty it reduces to $\zeta_j = 0$ and $r_j = c_j$, the test and the value of a Clifford circuit.

Proof. By (3.3), $R^{\dagger}O_jR = O_j\prod_g\big(t(j_g)/t(j_g+s_g)\big)^{\sigma_g}$, a function of the axis values $j_g$. The ratio is $\omega$ to the power $-\sigma_g\lambda(s_gj_g^2 + s_g^2j_g)/2$ times $\varphi_{\sigma_g}(s_g)^{-1}$. The cubic terms of $t$ cancel, so the phase is a polynomial of degree at most two in the axis values, where the paper has a polynomial of degree at most two mod 4. If $O_jQ^{e}$ is, for some $e$, $\omega^{c_0}$ times a stabilizer of $\lvert S\rangle$, then by (5.1) $\langle\Psi\rvert O_j\lvert\Psi\rangle$ is the average over $u$ of $\omega^{\Phi(u)}$ with

$$\Phi(u) = c_0 - \sum_g e_g\,j_g(u) - \frac{\lambda}{2}\sum_g\sigma_g\big(s_g\,j_g(u)^2 + s_g^2\,j_g(u)\big) + \text{const}, \qquad j_g(u) = b_g + \kappa_g\cdot u.$$

If there is no such $e$, the expectation of every power of $O_j$ is 0. The outcome is deterministic if and only if $\Phi$ is constant. $\Phi$ has degree at most two and $q$ is odd, so it is constant exactly when its coefficients vanish. The quadratic coefficients give (D1). The condition on $e$ is $\sum_g e_g\kappa_g = -\zeta_j$, so the linear coefficients give (D2), and (D2) in turn provides $e_g = -\lambda\sigma_gs_g(b_g + s_g/2)$. Inserting it, with $c_0 = c_j + \sum_g e_g(b_g - s_g/2)$ from section 1.3, gives $r_j$. At $q = 3$ the constant $\prod_g\varphi_{\sigma_g}(s_g)^{-1}$ is a ninth root of unity, and it is a cube root because $r_j$ is an eigenvalue exponent of $O_j$.

### 8. The theorem and the accepted class

Theorem. Let $q$ be an odd prime and take a circuit as in section 1.4 such that

1. the rotations commute: $[v_g, v_h] = 0$ for all pairs of `T` and `T_INV` gates (event 2 of section 5.1), and
2. every detector and observable is deterministic without noise: (D1) and (D2) hold.

Then for every finite set of Pauli faults (in any order) the joint law of the detector and observable outcomes, relative to their noiseless values, is the uniform law on $\text{offset} + \text{coins}$ of (6.1) and (6.2). The model of section 5 (readout and gauge qudits in $\lvert+\rangle$, axes $\widehat Z_g$, mechanisms (5.2), hidden qudits as in 5.4) reproduces this law.

Proof. The first claim is section 6.5. For the model, replace $Q_g$ by $\widehat Z_g$, the state by the model state, $O_j$ by $X^{-1}$ on readout qudit $j$ and each fault by (5.2). The symplectic products that enter 6.5 are the same: $[\hat v_g, \hat o_j] = -\mathrm{img}_{gj}$, the fault shifts $\widehat Z_g$ by $\tau_g$ and readout $j$ by $f_j$. So the composite has the same $(F, T)$ and the characteristic function has the same form, with $\langle S\rvert Q^{-e}\lvert S\rangle$ replaced by the expectation of $\widehat Z^{-e}$ in the model state. This is $\omega^{-b\cdot e}$ if $\sum_g e_g\kappa_g = 0$ and $\sum_g e_g\,\mathrm{img}_g = 0$, and 0 otherwise. The second condition follows from the first for $e_g = \eta_gs_g$, by the commutation argument of 6.5 applied to each $O_{j'}$.

The theorem applies to the circuit that is left after the merge of section 17. When the axes of the gates as written do not commute, runs of gates about one axis whose product is a Clifford gate are replaced by that gate, and conditions 1 and 2 are tested on what is left. By Theorem 17.3 the merge changes no law of any fault set, so the law of the theorem is the law of the circuit as written. A circuit whose axes commute as written is not merged.

What is refused, by name (the code of `MagicCircuitError` in brackets):

- a `T` or `T_INV` gate pair whose axes do not commute after the merge, naming the two gates (`NONCOMMUTING_T_GATES`),
- two gates about one axis whose merge would make the axes commute, kept apart by a noise gate between them that can fire a fault that does not commute with their axis, naming the two gates and the noise gate (`FAULT_BETWEEN_MERGED_GATES`, section 17.5),
- a detector or observable for which (D1) or (D2) fails, naming it (`NONDETERMINISTIC_DETECTOR`),
- a gate that has no decomposition yet, naming it (`UNSUPPORTED_GATE`),
- composite $q$ (`UNSUPPORTED_DIMENSION`).

So `T; H; T; T_INV` on one qudit is merged at every odd $q$, and so is `T; H; T; T; T` at $q = 3$, where $T^3 = Z$. xtim accepts the qubit analog `T; H; T; T` after the same merge. `T; H; T; T` stays refused at $q \ge 5$, because $T^2$ is not a Clifford gate there.

xtim refuses circuits under the classes of its `XtimTwirlRefusal`. They map to `sdim.magic` as follows (`MagicCircuitError.twirl_class` holds the xtim class of each code):

| xtim `twirl_class` | Circuits | `sdim.magic` |
|---|---|---|
| `OUTSIDE_T_DEPTH_1` | the axes do not commute after the merge without faults | refused, `NONCOMMUTING_T_GATES` |
| `NONCOMMUTING_MAGIC` | the axes commute after the merge without faults, but not after the merge with the faults of the circuit | refused, `FAULT_BETWEEN_MERGED_GATES` |
| `LAW_LIMITATION_PROPAGATION` | the merge rule accepts the circuit, and xtim's gate-by-gate propagation table meets a fault before two gates merge | accepted with the exact law (section 17.4) |
| `LAW_LIMITATION_CARRIED_AXIS` | a carried producer state | accepted: the producer and the consumer are sampled as one circuit (section 24.8), refused with `NONCOMMUTING_T_GATES` only where its axes do not commute |
| `EXPECTATIONS_NOT_SERVED`, `RAW_RECORDS_NOT_SERVED` | expectations or raw records asked of the sampler | served: exact expectations (section 24.6) and the raw values of records declared decisions (sections 24.1 to 24.5) |

xtim's twirl sampler samples a detector that is random without noise as a gauge detector, and its detector error model refuses it (`XtimDemError`). `sdim.magic` refuses it everywhere (`NONDETERMINISTIC_DETECTOR`).

Condition 1 cannot be dropped. The control circuit of `test_s8_noncommuting_control` has deterministic detectors and an axis $X_0$ next to axes $Z_0$, and some of its fault sets give a law that is not uniform on a coset.

### 9. What differs at q = 3

| Item | $q \ge 5$ | $q = 3$ | Test |
|---|---|---|---|
| T gate | $\omega^{k^3/6}$, $T^q = 1$ | $\xi^{k^3}$, $\xi = e^{2\pi i/9}$, $T^3 = Z$ | `test_s1_t_gate_definition` |
| $\lambda$ | 1 | 2 | `test_s9_lambda_is_the_only_change_in_the_fault_table` |
| Rotation left by $X^a$ before `T` | $S_Z(a)$ | $S_Z(2a)$ | `test_s3_single_gate_identity`, `test_s9_the_four_statements_at_d3` |
| Pauli left by $X^a$ before `T` | $X^aZ^{a^2/2}$ | $X^aZ^{a^2}$ | same |
| Scalar of (3.1) | $\omega^{\sigma a^3/6}$, in $\mathbb{Z}_q$ | $\xi^{\sigma a^3}$, in $\mathbb{Z}_9$ | `test_s3_pushed_through_fault_exact` |
| Composite (4.1), model, law (6.1) to (6.4) | as written | the same formulas with $\lambda = 2$ | all `s4`, `s5`, `s6` tests at $q = 3$ |
| (D1), (D2) | as written | the same with $\lambda = 2$ | `test_s7_*` at $q = 3$ |
| Noiseless value $r_j$ | $s^3/12 - s b^2/2$ terms | $-s(1+b^2)$ terms and one sum mod 9 divided by 3 | `test_s7_qutrit_value_uses_ninth_roots` |
| Accepted class, theorem | section 8 | the same | `test_s6_law_*`, `test_s8_*` at $q = 3$ |

So $q = 3$ needs no different class of circuits and no different model. The $\mathbb{Z}_9$ phases enter the law nowhere. They enter one place only, the noiseless value $r_j$.

The following four statements hold at $q = 3$:

1. The exponent of the rotation that a fault leaves is in $\mathbb{Z}_3$ and linear in the fault: $E_g = 2\sigma_g\tau_g$.
2. The Pauli left behind is quadratic in the fault: $Q_g^{E_g\tau_g/2} = Q_g^{\sigma_g\tau_g^2}$.
3. An X part does not negate later exponents. It adds the Pauli $Q_g^{E\tau}$ of (4.2). In a composite these Paulis are the cross terms of $(\sum_i\tau_{ig})^2$, so the composite (4.1) does not depend on the order of the faults. One could expect an order dependence, as for qubits. There is none.
4. The T phases live in $\mathbb{Z}_9$. They are global in (3.1) and (3.4) and appear only in $r_j$.

### 10. A worked example at q = 3

The circuit has two qudits:

```
H 0
H 1
T 0          gate 1
T_INV 0      gate 2
CNOT 1 0
T 0          gate 3
M_X 1        record 0, detector 0
T_INV 0      gate 4
M_X 0        record 1, detector 1
```

Positions are counted from 0, and a fault at position $t$ acts just before line $t$. Here $\lambda = 2$, $1/2 = 2$ and $\sigma = (+, -, +, -)$.

Axes. $Q_1 = Q_2 = Z_0Z_1^{-1}$ (the $Z_0$ of the gate pushed through the CNOT) and $Q_3 = Q_4 = Z_0$. They commute.

Backward sweep. The detectors are $O_0 = X_1^{-1}$ and $O_1 = X_0^{-1}$. The sweep gives

$$\mathrm{img}_1 = \mathrm{img}_2 = (2, 1), \qquad \mathrm{img}_3 = \mathrm{img}_4 = (0, 1),$$

$$\kappa_1 = \kappa_2 = (2, 0), \qquad \kappa_3 = \kappa_4 = (2, 2) \quad\text{on the events (start of qudit 0, start of qudit 1)},$$

$b = (0,0,0,0)$, $\zeta_0 = \zeta_1 = 0$, $c_0 = c_1 = 0$.

Determinism. For detector 1 all four axes are seen with $s_g = -1 = 2$. (D1): $2(\kappa_1\kappa_1^{\mathsf T} - \kappa_2\kappa_2^{\mathsf T} + \kappa_3\kappa_3^{\mathsf T} - \kappa_4\kappa_4^{\mathsf T}) = 0$. (D2): the right side is $2\cdot 2\cdot(0 + 1)\,(\kappa_1 - \kappa_2 + \kappa_3 - \kappa_4) = 0 = \zeta_1$. The value is $r_1 = 0 - 2\cdot(1 - 1 + 1 - 1) - \frac13\big((8 - 8 + 8 - 8) \bmod 9\big) = 0$. Detector 0 sees gates 1 and 2 with $s = 1$ and is deterministic with $r_0 = 0$ in the same way. The circuit is accepted.

Fault A: $X$ on qudit 0 at position 3, between gates 1 and 2. Its frame keeps X component 1 on qudit 0, so $\tau = (0, 1, 1, 1)$ and $f = (0, 0)$. Then

$$E = 2\sigma\tau = (0, 1, 2, 1), \qquad M = E\tau/2 = (0, 2, 1, 2),$$

$$\text{offset} = 2\,\mathrm{img}_2 + 1\,\mathrm{img}_3 + 2\,\mathrm{img}_4 = (1, 2),$$

$$\text{coin row of start 0} = 1\cdot2\,\mathrm{img}_2 + 2\cdot2\,\mathrm{img}_3 + 1\cdot2\,\mathrm{img}_4 = (1, 2), \qquad \text{coin row of start 1} = (2\cdot2 + 1\cdot2)\,\mathrm{img}_3 = (0, 0).$$

The law is uniform on $(1,2) + \mathrm{span}\{(1,2)\} = \{(0,0), (1,2), (2,1)\}$. Detector 0 is a fair three-sided coin and detector 1 is minus detector 0.

Fault B: $X^2$ on qudit 0 at position 5, after the CNOT. $\tau = (0,0,2,2)$, $E = (0,0,1,2)$, $M = (0,0,1,2)$. The offset is $(1 + 2)\,\mathrm{img}_3 = (0,0)$ and the coin row of start 0 is $(1\cdot2 + 2\cdot2)\,\mathrm{img}_3 = (0,0)$. The fault is a plain shift by $(0, 0)$: it is invisible.

A and B together. The rows add: $T = \tau_A + \tau_B = (0, 1, 0, 0)$. So $\eta = 2\sigma T = (0, 1, 0, 0)$ and $M = \eta T/2 = (0, 2, 0, 0)$. The ordered product of section 4 gives the same: $M_3 = 1 + 1\cdot(1 + 2/2) = 0$ and $M_4 = 2 + 2\cdot(1 + 2/2) = 0$, where the $1$ in the brackets is the shift $\tau_A$ of the other fault. The offset is $2\,\mathrm{img}_2 = (1, 2)$ and the coin row is $1\cdot 2\,\mathrm{img}_2 = (1,2)$. The law is again uniform on $\{(0,0),(1,2),(2,1)\}$.

For any odd prime $q$ the same computation gives, for the fault $X^aZ^b$ at position 3: the uniform law on the line spanned by $(1, -1)$ if $a \ne 0$, and the plain shift $(-b, b)$ if $a = 0$. `test_s10_worked_example` checks all numbers above against the statevector, and `test_s11_large_d_single_fault_closed_form` checks the closed form at large $q$.

### 11. Cost

Notation: $G$ gates, $N$ `T` and `T_INV` gates, $n$ detectors and observables. A pair (operator, place) meets when the backward propagated operator has a component on the qudit of that place. $P_{\det}$ and $P_{\mathrm{ax}}$ are the numbers of pairs that meet for detectors and for axes. $\lvert\kappa_g\rvert$ and $\lvert\mathrm{img}_g\rvert$ are numbers of nonzeros, and $\lvert\kappa_g\rvert$ is the length after the compression of section 5.5 unless we say raw.

| Object | Time | Memory | Cost in $q$ |
|---|---|---|---|
| $f$ rows, $\mathrm{img}$, raw $\zeta$, $c_j$ (detector sweep) | $O(G + P_{\det})$, as `from_circuit` today | nonzeros of the rows, plus the live front | none |
| $\tau$ rows, raw $\kappa$, $b$, commutation test (axis sweep) | $O(G + P_{\mathrm{ax}})$ | $\mathrm{nnz}(\tau)$ plus the raw gauge nonzeros, plus the live front | none |
| Compression (5.5) | one hash per column, $O(\text{raw gauge nonzeros})$, then an elimination on the distinct columns: at most (distinct columns) $\times$ (rank) $\times$ (column length) | the kept columns | none |
| Determinism test of detector $j$ | (D2): $\sum_{g\in A_j}\lvert\kappa_g\rvert$. (D1): $\sum_{g\in A_j}\lvert\kappa_g\rvert^2$ | the same, for one detector at a time | none |
| Totals $(F, T)$ of $k$ fired faults | $O(\sum_i\lvert\tau_i\rvert + \sum_i\lvert f_i\rvert)$, no sort | the same | none |
| One sample (6.4) | $O(\sum_{g\ \mathrm{rotated}}(\lvert\kappa_g\rvert + \lvert\mathrm{img}_g\rvert))$ | the same | none |
| Law as offset and basis (6.1), (6.2) | the sample cost plus an elimination of at most $\min(n, a)$ pivots on rows of the rotated axes, $a$ their number | the coin rows | none |
| Exact correction of one shot (14.5) | the totals, plus $O(\sum_{g\ \mathrm{rotated}}\lvert\mathrm{img}_g\rvert(1 + \lvert\kappa_g\rvert))$, plus an elimination on the coin rows when there are any | the coin rows of the shot | none |
| Reduced operator model (5.4) | elimination over $N$ sparse rows, up to $O(N\,r\,w)$ for row width $w$ | $N \times r$ in the worst case | none |

Remarks:

1. Arithmetic. Every stored number is a residue below $q < 2^{31}$. A product of two residues needs 62 bits and is reduced at once. The constants $1/2$, $1/6$ and $1/12$ are single modular inverses. There is no table indexed by a residue and no loop over residues. At $q = 3$ one sum is taken mod 9.
2. No dense tableau is needed, and the fresh qudits of the normal form are never allocated. An operator lives from its measurement or gate back to the preparations of the qudits it reaches.
3. $P_{\mathrm{ax}}$ can exceed $G$. An axis on a data qudit meets every earlier fault place in its backward cone, so with T gates in many rounds $P_{\mathrm{ax}}$ grows like (T gates) times (rounds before them). This is the number of (axis, fault) pairs that meet, and it is inside the target "gates plus pairs that meet". Section 15 replaces the axes by their differences along each qudit, which removes this growth when consecutive T gates of a qudit have axes that differ by a short-lived Pauli, as in a qudit that is checked many times.
4. An implementation of the analysis and of the fault table must keep, per qudit, the list of operators with a component there, as `_backward_kernel` does, so that a gate touches only the operators on its qudits. It must not port the loop of `tests/_magic_sparse.py`: that reference has no cost in $q$, but every gate loops over all detectors and all live axes, which is $O(G(n + N))$, and it stores every component at every place.
5. Per shot the cost of the per-axis form is the number of rotated axes of the fired faults times their compressed row lengths $\lvert\kappa_g\rvert + \lvert\mathrm{img}_g\rvert$. It does not follow the detector count. Without the compression it would grow with the number of rounds through the raw gauge rows. A shot in which no fired fault has a $\tau$ row costs what it costs today. `sdim.magic` evaluates the law in the chain form of section 15, whose cost per shot follows the terms of section 15.3 instead of the rotated axes.
6. (D1) is a pair sum over the entries of each compressed row. With raw rows it grows faster than the gate count on a memory circuit, which is one reason for the compression.
7. The reduced model of 5.4 is the one object with two possibly large dimensions. It is isolated as one function and the sampler does not call it.
8. The reference shot of the tableau simulator is not needed. The law is on shifts, and the noiseless values $r_j$ come from section 7.
9. $P_{\det}$ counts the components of the detectors in the T-free skeleton. When a detector crosses a T layer, that count can exceed the count in the real circuit, by up to the sum over the crossing detectors of the backward cones of the axes they see. Folding the Clifford that completes a T gadget into the axes would remove the excess. It matters only for detectors that span many rounds across a T layer.

### 12. Tests

All tests are in `tests/test_magic_theory.py`. The dense oracle is the shared statevector oracle `tests/_statevector.py`, which measures in the middle of the circuit with sdim's semantics. Its gate matrices are checked against `sdim/unitary.py`. Laws are compared exactly, as sets of outcomes with equal probabilities, not by sampling.

| Formula | Test | Dimensions |
|---|---|---|
| Gate conventions, T, (1.2), conjugation rules against dense matrices and against sdim's prime tableau | `test_s1_*` | 3, 5, 7 |
| (2.1) and the commutation criterion | `test_s2_*` | 3, 5, 7 |
| (3.1), (3.2) for all $a$, $b$, $\sigma$ | `test_s3_single_gate_identity`, `test_s3_qutrit_identity_t_x_t_dag` | 3, 5, 7 |
| (3.4) for single faults, exact with its scalar | `test_s3_pushed_through_fault_exact` | 3, 5, 7 |
| (4.1) for sets of 2 to 4 faults, (4.2) | `test_s4_*` | 3, 5, 7 |
| The law depends on $(F, T)$ only. The ordered product gives $\eta_g = \lambda\sigma_gT_g$, $M_g = \eta_gT_g/2$ | `test_s11_law_depends_on_the_summed_rows_only` | 3, 5, 7 and the three large primes |
| The sparse model of 5.1 and 5.2 and the law, also through a `RESET` | `test_s5_sparse_law_matches_statevector`, `test_s5_sparse_and_tableau_formulations_agree` | 3, 5, 7 |
| Measured qudits used again without a `RESET` (event 1 of 5.1) | `test_s5_measured_qudit_is_used_again` | 3, 5, 7 |
| Compression (5.5) | `test_s5_gauge_compression_changes_nothing`, `test_s11_repetition_memory_gauge_rows_stay_short` | 3, 5, 7 and the three large primes |
| The operator model (5.2), 5.4, by a dense simulation of the model itself | `test_s5_operator_model`, `test_s5_structure_of_the_fixed_circuits` | 3, 5, 7 |
| (6.1), (6.2) on five fixed and on random circuits | `test_s6_law_fixed_circuits`, `test_s6_law_random_circuits` | 3, 5, 7 |
| Each term of (6.1) is needed, (6.3), exchanging Paulis between places, (6.4) | `test_s6_every_term_of_the_offset_is_needed`, `test_s6_single_fault_needs_quadratic_term`, `test_s6_swapping_paulis_between_places_changes_the_law`, `test_s6_sampling_formula` | 3, 5, 7 |
| (D1), (D2), $r_j$, T-induced and Clifford-induced cases | `test_s7_*` | 3, 5, 7 |
| The class and the control circuit | `test_s8_*` | 3, 5, 7 |
| Section 9 | `test_s9_*` | 3 |
| Section 10 | `test_s10_worked_example` | 3, 5, 7 |
| Section 6.6: the lines of each mechanism hold the support of its exact law, and equal the lines of `sdim.dem` when no axis is rotated | `tests/test_magic_dem.py` | 3, 5, 7 (statevector and law) and the three large primes (law) |
| Section 14: Proposition 14.1 (probability of the syndrome, support and uniformity of the observables given it, outside shots), Proposition 14.2 (the prediction and its tie rule), faults of different mechanisms that combine | `tests/test_magic_correction.py` | 3, 5, 7 (statevector, every syndrome), and the batch kernel against `MagicAnalysis.law` at the three large primes |
| Proposition 14.3 and exact correction without T gates | `test_lines_read_as_the_coefficients_of_the_fault`, `test_t_free_circuit_gives_the_first_order_prediction` | 3, 5, 7 and the three large primes |
| The same reference code with no statevector: acceptance and values, closed forms of single-fault laws, composite identities, agreement of zero-exponent faults with the unit responses of `sdim.dem`, no slowdown in $q$ | `test_s11_*` | 65537, 1000003, 2147483629 (and 3, 5, 7) |

The fixed circuits are a two-qudit magic state protocol with two checks and an observable, a circuit with `T` and `T_INV` on the axes $Z_0$, $Z_1$, $Z_0Z_1$ that share two gauge directions, a circuit with a hidden qudit, a circuit with detectors measured in the middle, the same with a `RESET` and reuse of the ancilla, circuits that use measured qudits again without a `RESET`, and a circuit whose axes carry phases $b_g \ne 0$. Random circuits are a random Clifford, a random diagonal Clifford+T circuit and their inverses.

One larger sweep was run once with the same code (it is not part of the committed tests):

| $q$ | Circuits | Single-fault sets | Multi-fault sets | Sets with a coin | Law mismatches | Determinism checks (deterministic) | Mismatches | Control sets (not uniform on a coset) |
|---|---|---|---|---|---|---|---|---|
| 3 | 59 | 10880 | 15700 | 6698 | 0 | 6000 (1371) | 0 | 1088 (45) |
| 5 | 33 | 12996 | 6800 | 4739 | 0 | 2400 (539) | 0 | 750 (33) |
| 7 | 17 | 4300 | 2400 | 1674 | 0 | 1000 (205) | 0 | 750 (30) |

### 13. Open points

1. First-order models for decoders. By (6.3) a rotating fault with coefficient $c$ has a coin space that does not depend on $c \ne 0$, but an offset that is quadratic in $c$, so a mechanism "offset plus uniform subgroup" describes one value of $c$ only. Section 6.6 writes each mechanism as the lines of the smallest span (6.6) of its outcomes. The lines keep the support and not the law. A decoder model that keeps more of the law, the weight of each line within $S$, is not worked out. Section 14 uses the exact law after decoding instead.
2. The triangular change of gauge columns of section 5.5, for circuits with T layers at several rounds, is not implemented in the reference code of section 12. Section 15.4 gives one such change, per chain, and `sdim.magic` uses it for the law.
3. Corrections that depend on measured detectors (Corollary 1 of the paper) are treated in section 20, on the operator model of 5.4.
4. Gates that multiply to a Clifford (`T; T_INV`, three `T` at $q = 3$) are merged before the commutation test by section 17, when no fault between them fails to commute with their axis. Section 15.3 shows that merging without that condition would accept circuits whose laws are not uniform on a coset.

### 14. Exact correction after decoding

A decoder compiled on the first-order model of 6.6 treats the lines of a mechanism as independent, so it ignores how the lines of a rotating fault are tied together. Correction can then be done in two steps, as in section 4.1 of [1] and section 4 of `docs/xdem.md` in [2]. The decoder names the faults it believes fired: the hypothesis. The exact law of those faults, conditioned on the syndrome, gives the prediction of the observables. This section works out the second step: the law, when the readout is determined, the best prediction, and the cost. `sdim.magic.ExactCorrector` implements it.

#### 14.1 Hypotheses

A hypothesis is a vector $C \in \mathbb{F}_q^R$ on the $R$ rows of the fault table: unit fault $r$ is taken $C_r$ times. A fault of a subgroup mechanism with coefficients $c$ is $C_r = c_i$ on its rows $r = r_i$. A row of a table is the same with the table's coefficients, and faults of several mechanisms add. By section 4 the hypothesis acts through its totals only,

$$F = \sum_r C_rf_r, \qquad T = \sum_r C_r\tau_r .$$

Only the live axes, those with $\mathrm{img}_g \ne 0$, enter below.

#### 14.2 The law given the hypothesis and the syndrome

By (6.1) and (6.2) at $(F, T)$, the outcome $x = (x_D, x_L)$ of the detectors $D$ and the observables $L$ is uniform on $o + K$ with $o$ the offset and $K$ the coin space. Written by rows, with $A$, $B$, $w$ and $\beta$ as in 6.6 but over all rows of the table,

$$o = \sum_r C_rA_r + \sum_{r \le r'}\beta_{rr'}\,C_rC_{r'}\,B_{rr'}, \qquad \text{coin row } k = \sum_r C_r\,w_{rk}. \tag{14.1}$$

The cross term $B_{rr'} = \sum_g\sigma_g\tau_{rg}\tau_{r'g}\,\mathrm{img}_g$ is non-zero for any two rows that rotate a common live axis, also when they belong to different mechanisms. The diagonal term of one row with coefficient $c$ is $c^2B'$ of 6.6. The coin space is that of the summed $T$, and it can be smaller than the sum of the coin spaces of the faults: when $T_g = 0$ on an axis that each of two faults rotates, neither the offset nor the coins of the pair have a term on $g$. So the law of a hypothesis is not made from the laws of its mechanisms; it is (6.1), (6.2) at the totals. `test_faults_of_different_mechanisms_combine` has pairs of faults that each leave the readout random and that together determine it.

Let $K^0 = \{k \in K : k_D = 0\}$ and let $\pi_D$, $\pi_L$ be the projections onto the detector and observable coordinates.

**Proposition 14.1.** Let $s \in \mathbb{F}_q^D$ be the syndrome, as a shift from the noiseless values.

1. $P(x_D = s \mid C) = q^{-\dim\pi_DK}$ if $s - o_D \in \pi_DK$, and 0 otherwise. In the second case we say that the shot is outside the hypothesis.
2. Otherwise, given $x_D = s$, $x_L$ is uniform on $\ell + \pi_LK^0$, where $\ell = o_L + k_L$ for any $k \in K$ with $k_D = s - o_D$. $\pi_L$ is injective on $K^0$, so every point has conditional probability $q^{-\rho}$ with $\rho = \dim K^0 = \dim K - \dim\pi_DK$.

*Proof.* $x = o + k$ with $k$ uniform on $K$, and $x_D = s$ exactly when $k_D = s - o_D$. The map $\pi_D : K \to \pi_DK$ is linear and onto, and its fibres are the cosets of its kernel $K^0$, so the image of the uniform law on $K$ is uniform on $\pi_DK$. This is part 1. Given $k_D = s - o_D$, $k$ is uniform on $k^* + K^0$ for any one solution $k^*$, so $x_L = o_L + k^*_L + k'_L$ with $k'$ uniform on $K^0$. A vector of $K^0$ with $k_L = 0$ is zero, since $x$ has no other coordinates, so $\pi_L$ is injective on $K^0$ and $k'_L$ is uniform on $\pi_LK^0$. $\square$

So the readout is **determined** by the hypothesis and the syndrome exactly when $K^0 = 0$, that is when every coin direction of the hypothesis reaches a detector. Otherwise it is **lossy**: observable $j$ is undetermined exactly when some vector of $K^0$ has a non-zero entry $j$, and the undetermined observables can still have determined combinations. Whether a hypothesis is lossy depends on $T$ only, not on $F$, on the syndrome or on the offset. A hypothesis that rotates no live axis has $K = 0$: its law is the plain shift $F$ (6.3), the readout is determined, and the shot is outside unless $F_D = s$. On a circuit without T gates this is the first-order prediction itself (14.4).

#### 14.3 The best prediction

**Proposition 14.2.** Given the hypothesis and a syndrome that is not outside, every point of $\ell + \pi_LK^0$ has the largest conditional probability $q^{-\rho}$, and every other value has probability 0. Among them let $p$ be the point for which $p - p_0$ is lexicographically least, observable 0 first and residues ordered $0 < 1 < \dots < q - 1$, for a reference prediction $p_0$. Let $v_1, \dots, v_\rho$ be the basis of $\pi_LK^0$ in reduced row echelon form, with pivots $j_1 < \dots < j_\rho$, and let $\mathrm{red}(u) = u - \sum_iu_{j_i}v_i$. Then

$$p = p_0 + \mathrm{red}(\ell - p_0),$$

and $p = p_0$ whenever $p_0$ is in the support.

*Proof.* The first claim is Proposition 14.1. The points minus $p_0$ form the coset $u + \pi_LK^0$, $u = \ell - p_0$. $u' = \mathrm{red}(u)$ lies in it and is zero on every pivot, because $v_i$ is 1 on $j_i$ and 0 on the other pivots. Any other point of the coset is $u' + \sum_ia_iv_i$ with $a \ne 0$. Let $i$ be the least index with $a_i \ne 0$. Every $v_{i'}$ with $i' \ge i$ is zero before $j_i$, so the point agrees with $u'$ before $j_i$, and at $j_i$ it is $a_i \ne 0$ while $u'$ is 0. So $u'$ is the least point, and it is unique. If $p_0$ is in the support then $u \in \pi_LK^0$ and $\mathrm{red}(u) = 0$. $\square$

Each point of the support is a best prediction for this hypothesis, so the choice among them is a tie, and any rule is as good on average. The rule is the one of `docs/xdem.md` in [2] for lossy observables, and $p_0$ is the decoder's own prediction when the caller gives it, otherwise the observable part $F_L$ of the hypothesis's totals (xtim's flips of the hypothesis). When the readout is determined, $p = \ell$. When the shot is outside, the law says nothing; `ExactCorrector` returns $p_0$ and flags the shot, where xtim returns 0. A decoder that explains the syndrome by faults whose law cannot produce it has found a wrong hypothesis, and its own prediction is kept.

The computation needs neither $\pi_DK$ nor $K^0$ explicitly. Bring the coin rows of (14.1) to reduced row echelon form on the targets they touch, detectors first, and let $z = (s - o_D, 0)$. Reducing $z$ by the rows whose pivot is a detector gives $z_D = 0$ exactly when the shot is not outside: the rows with a detector pivot are the reduced basis of a complement of $K^0$, and their detector parts are a reduced basis of $\pi_DK$. Then $z_L = -k_L$ for the $k$ that the reduction subtracted, so $\ell = o_L - z_L$. The rows whose pivot is an observable are zero on the detectors and are the reduced basis of $\pi_LK^0$, and $\rho$ is their number. A detector with $s_j \ne o_j$ that no coin row touches puts the shot outside at once.

#### 14.4 Reading a decoder

A decoder compiled on the lines of 6.6 returns, per shot, lines with powers. A line comes from one mechanism and is a vector of its span $S$. The lines do not say which outcome of the mechanism was seen, so they must be read back as coefficients on its rows. Choose a basis of $S$ made of the $A_i$ that are independent, in row order, completed by vectors $B_{ii'}$ and $w_{ik}$. A vector of $S$ has unique coordinates in it, and its **reading** $\alpha$ is its coordinates on the $A_i$. A line $l$ with power $a$ reads as $a\,\alpha(v_l)$, and the hypothesis of a shot is the sum of the readings of its lines. The reading is linear, so any way of writing a vector on the lines reads the same.

**Proposition 14.3.** Let a mechanism satisfy (R1) its $A_i$ are independent and (R2) $\mathrm{span}\{A_i\} \cap \mathrm{span}\{B_{ii'}, w_{ik}\} = 0$. Then every outcome $x$ of its fault $c$ reads as $\alpha(x) = c$.

*Proof.* By (14.1) for one mechanism, $x = \sum_ic_iA_i + y$ with $y \in \mathrm{span}\{B, w\}$. Write $y$ in the basis: $y = \sum_ia_iA_i + \sum_jb_ju_j$ with $u_j$ the chosen $B$ and $w$ vectors. Then $\sum_ia_iA_i = y - \sum_jb_ju_j$ lies in both spans, so it is 0 by (R2) and $a = 0$ by (R1). So the $A$ coordinates of $x$ are $c$. $\square$

So a decoder that names the right outcome of each fired mechanism gives the true hypothesis, and the prediction of 14.3 then has the largest probability given the faults that fired. The lines that the decoder fires along $B$ and $w$ directions are not read: the law fixes those parts from $c$. That is where exact correction can differ from first order. A row whose $A_i$ is 0 or depends on earlier ones gets no coefficient. Without (R1) or (R2) the reading is still linear and well defined but can name the wrong rows, and the shot may then be outside or have a wrong law. Reading $c$ from the $B$ part as well would need a square root of $c^2$, whose sign the lines do not fix, so it is not done.

Without T gates every $\tau$ is zero, $S = \mathrm{span}\{f_i\}$ and every line is in $\mathrm{span}\{A_i\}$, so $F$ is the sum of the fired lines, the decoder's correction. When that explains the syndrome, $p = F_L$, the decoder's prediction; otherwise the shot is outside and keeps $p_0$, the decoder's prediction again. So exact correction is the first-order prediction, shot for shot, on a circuit without T gates, and also on any shot whose read hypothesis rotates no live axis.

A row with $A_i = 0$ has a law that depends on $c^2$ only, and no line reads as it. On the memories of `benchmarks/bench_magic_dem.py`, a T gadget that acts as the identity on every data qudit, every rotating row is of this kind, also with noise between the T gates of the gadget. So every read hypothesis rotates no live axis, and the prediction is the first-order one unless the reading drops a part of a fired line, along $B$ or $w$, that touches an observable; that did not happen on any shot measured. A rotating row with $A_i \ne 0$, as in the magic state protocol of the tests, is read, and there a single fault already leaves the readout lossy.

Where rotating rows are read, a hypothesis that names one rotating fault has, on the magic state protocol of the tests and on the circuits of `benchmarks/bench_magic_dem.py`, an offset equal to $F$ on the detectors and observables, and its prediction is $F_L$ when determined (measured on every row and coefficient at $q = 3, 5, 7$). This is not true of every circuit. By (6.3) one row with coefficient $c$ has the offset $cA + c^2B'$, and on the random circuits `compute_uncompute` of the tests a read row has $B' \ne 0$ on the observable and no coins. The law of that one fault is then a plain shift whose observable part is not $F_L$, so exact correction of the fault changes the prediction, and the statevector agrees with it (`test_one_read_fault_can_change_the_prediction`). On the circuits where one read fault has the offset $F$, the prediction can differ from first order only through the cross term $B_{rr'}$ or the coins of two or more read faults on a common axis. A decoder that explains each syndrome with as few lines as it can rarely names such a pair: on the syndromes of the pairs of the magic state protocol at $q = 3$ whose exact prediction differs from $F_L$, union-find and matching name no rotating row and keep their first-order prediction, which the exact correction of the true pair would change on about half of them. So exact correction is only as good as the hypothesis; with a minimum-weight decoder it has not changed a prediction on any circuit measured (`benchmarks/README.md`).

#### 14.5 Cost

Per shot, with $h$ entries in the hypothesis:

1. Totals: $O(\sum_{\text{entries}}(\lvert f_r\rvert + \lvert\tau_r\rvert))$, the cost of section 11.
2. Offset and coin rows of (14.1): $O(\sum_{g\ \mathrm{rotated}}\lvert\mathrm{img}_g\rvert(1 + \lvert\kappa_g\rvert))$ over the live axes that the hypothesis rotates.
3. Only when a coin row is non-zero, an elimination on the coin rows over the targets they touch. Two coin rows that share a target are joined by a union-find, at $O(\alpha)$ per entry. Once its rows and columns are grouped by component the matrix is block diagonal, and its reduced row echelon form is that of each block, so each component $a$ is eliminated alone: $O(\sum_aR_aC_a\rho_a)$ for $R_a$ rows on $C_a$ targets of rank $\rho_a \le \min(R_a, C_a)$, and the reductions of $z$ and of $\ell - p_0$ by its rows touch its own targets. The number of rows is at most the number of gauge columns of the rotated axes and the number of targets at most $\sum\lvert\mathrm{img}_g\rvert$. Faults far apart in a circuit give separate components, so the cost grows with the number of fired faults as long as the components stay bounded.
4. The syndrome: $O(\mathrm{nnz}(s))$, after one pass over a dense syndrome to find its non-zero entries, $O(\lvert D\rvert)$ like any reading of a dense array.

A shot whose hypothesis rotates no live axis costs steps 1 and 4 only. Every number is a residue below $q < 2^{31}$, every product of two residues is reduced at once in 64 bits, and an inverse is one extended Euclid of at most $O(\log q)$ steps per pivot, as in `sdim.dem`. There is no table indexed by a residue and no loop over $\mathbb{F}_q$. At $q = 3$ the formulas are the same with $\lambda = 2$; the $\mathbb{Z}_9$ phases do not enter (section 9).

Reading: compiling builds the first-order model once and, per mechanism with a line, eliminates its $r + r(r+1)/2 + rK$ vectors of 6.6 once. Per shot, reading costs the length of the readings of the fired lines and a sort of the entries.

#### 14.6 What is not covered

1. The correction is a prediction of the observables, a Pauli frame. Corrections that apply Cliffords before the readout to undo the rotation of the hypothesis, xtim's `"optimal"` and `"r2b"`, can turn a lossy readout into a determined one. Section 20 treats them.
2. The hypothesis is the one that the decoder returns. No search over hypotheses near it is made, and the probabilities of the faults do not enter the prediction.
3. Rows that fail (R1) or (R2) are read as 14.4 says, which can name the wrong rows.

### 15. Linear cost in rounds of T gates

The model of section 5.3 lists, for each fault, its shift $\tau_g$ of every later axis, and each axis has a gauge row $\kappa_g$ over the gauge events of its backward cone. Take a qudit that is checked $R$ times, with a `T_INV` before and a `T` after each check, as in `examples/magic_state_verification.ipynb`. An $X$ fault on it early in the circuit then shifts about $2R$ axes, the gauge row of the axis of check $r$ has about $r$ entries, and a shot with such a fault reads all of them. The table grows like $R^2$ and so does the cost of such a shot. Almost all of this work cancels: the `T` that ends check $r$ and the `T_INV` that starts check $r + 1$ have equal axes and opposite signs.

This section gives a form of the same model whose rows do not grow with the number of rounds on that circuit, and computes the law of a fault set from it alone. We call it the chain form. It changes no law, no accepted circuit and no refusal. It answers open points 2 and 4 of section 13 as far as the cost goes.

#### 15.1 Chains and chain rows

A chain is the list of the `T` and `T_INV` gates of one qudit in circuit order, cut at every `RESET` of that qudit. The parent of gate $h$ is the gate before it on its chain, and the first gate of a chain has none. For a quantity $L_g$ that is linear in the label and the phase of axis $g$, we define its chain row

$$\tilde L_h = L_h - L_{\mathrm{parent}(h)}, \qquad \tilde L_h = L_h \text{ for the first gate of a chain}.$$

Then for every gate $g$

$$L_g = \sum_{h \le g \text{ on the chain of } g} \tilde L_h . \tag{15.1}$$

We apply this to the shift $\tau_g$ of a fault ($\rho_h = \tilde\tau_h$), to the gauge row $\kappa_g$ ($\tilde\kappa_h$) and to the phase $b_g$ ($\tilde b_h$). The rows $\mathrm{img}_g$ are not changed.

The backward sweep of section 5.1 gives the chain rows directly, with one change at event 2: at gate $g$ on qudit $\nu$, the axis of $g$ starts as $(0, 1)$ on $\nu$ with $c = 0$, and the axis of the child of $g$ (the next gate of the chain, if there is one) gets $(0, -1)$ added on $\nu$. In the words of 5.1, the virtual record of gate $g$ is read by axis $g$ with coefficient 1 and by its child with coefficient $-1$.

Proof. Write $c$ for the child of $g$. Between $g$ and $c$ the target of $c$ is the axis $v_c$ pulled back, as before. Right before $g$ it becomes $v_c - Z_{\nu}$, and $Z_{\nu}$ is the axis $v_g$ pulled back to that point. Every rule of the sweep before that point (towards the start) is linear in the components $(x, z)$ and the phase of a target, and so is every entry that a target writes: the response to a unit fault, a gauge entry, the phase at the end. So every entry of the target of $c$ written before $g$ is the entry of $v_c$ minus the entry of $v_g$. An entry written between $g$ and $c$ is the entry of $v_c$, and the target of $g$ writes nothing there, because it is not yet live. This is (15.1) for every place of a fault, every gauge event and the phase.

The commutation test of event 2 reads, right after gate $g'$, the targets with a component on its qudit. In chain form these are chain targets, not axes. Each later axis $v_h$ is the sum of the chain targets of the gates of its chain from $h$ back to the first one after $g'$, a unitriangular relation, so some later axis fails to commute with the axis of $g'$ exactly when some chain target has a component there. The smallest such target is itself an axis that fails, since the chain targets before it on its chain read zero there, so the test refuses the same circuits and names the same pair of gates as section 5.1.

Sizes. $\tilde L_h$ is non-zero only if $L_h$ or $L_{\mathrm{parent}(h)}$ is, so the chain rows never have more than twice the entries of the rows they replace, for every circuit. They have far fewer when the axes of two consecutive gates of a chain differ by a Pauli that lives only for a few gates. In the verification circuit the axis of the `T` that ends check $r$ and the axis of the `T_INV` that starts it differ by a $Z$ on the ancilla of check $r$, picked up at its `CNOT`, and the backward sweep drops it at the preparation of that ancilla. So every fault has at most one entry $\rho$, and every chain row $\tilde\kappa$ at most one entry, whatever $R$ is.

#### 15.2 Runs

A run is a maximal stretch of consecutive gates of a chain whose rows $\mathrm{img}_g$, $\kappa_g$ and phases $b_g$ are equal. Its net sign is $W = \sum_g \sigma_g$ over the run.

The law reads axis $g$ only through $\sigma_g$, $T_g$, $\mathrm{img}_g$, $\kappa_g$ and $b_g$, in the terms $\sigma_gT_g(T_g/2 + b_g + \kappa_g\cdot u)\,\mathrm{img}_g$ of (6.4), whose offset and coefficients of $u$ are (6.1) and (6.2). If the gates of a run all have the same total $T$, their terms add up to

$$W\,T\Big(\frac{T}{2} + b + \kappa\cdot u\Big)\,\mathrm{img}. \tag{15.2}$$

When $W = 0 \pmod q$ this is zero for every total and every $u$. $\lambda$ is a unit, so the weight $\lambda W$ of the run vanishes only then. The term can still vanish for other reasons, for example when $\mathrm{img} = 0$, and the code leaves out such runs too.

The gates of a run are found by comparing rows. One case gives long runs in practice. If every gate on qudit $\nu$ between a gate $g$ and its child maps $Z_{\nu}$ to itself with phase 0 (`P`, `P_INV`, `Z`, `Z_INV`, `CZ`, `CZ_INV`, `CNOT` and `CNOT_INV` with $\nu$ as control, `M` of $\nu$, and gates on other qudits), then the two axes are the same Pauli with the same phase, so their rows and phases are equal. The `T` that ends check $r$ and the `T_INV` that starts check $r + 1$ form such a run, with $W = 0$: they multiply to the identity.

#### 15.3 Pieces and terms

Let a set of faults fire with coefficients $c_i$, and let $\tilde R = \sum_i c_i\rho_i$ be the sum of their chain rows. Take one chain $h_1, h_2, \dots$ and let $p_1 < \dots < p_s$ be the positions where $\tilde R$ is not zero. By (15.1) the totals of the gates of the chain are

$$T_{h_k} = A_t = \sum_{t' \le t}\tilde R_{h_{p_{t'}}} \quad\text{for } p_t \le k < p_{t+1},$$

and $T_{h_k} = 0$ for $k < p_1$. We call the stretch from $p_t$ to $p_{t+1} - 1$ (to the end of the chain for $t = s$) a piece. A piece with $A_t \ne 0$ adds $\lambda A_t\sum_g\sigma_g(A_t/2 + b_g + \kappa_g\cdot u)\,\mathrm{img}_g$ over its gates. We split it into runs as follows:

1. The run that holds the first gate of the piece adds (15.2) with $W$ the sum of the signs of its gates inside the piece.
2. The run that holds the last gate of the piece does the same, if it is another run.
3. Every run that lies wholly inside the piece adds (15.2) with its net sign. Only the runs whose net sign is not 0 mod $q$ and whose row $\mathrm{img}$ is not empty need a term.

A term is a triple (representative gate of the run, weight $W$, total $A$). The law of the fault set is (6.1), (6.2) and (6.4) with the sum over the rotated axes replaced by the sum over the terms:

$$x = F + \lambda\sum_{\text{terms}} W A\Big(\frac{A}{2} + b + \kappa\cdot u\Big)\,\mathrm{img}, \tag{15.3}$$

with $b$, $\kappa$ and $\mathrm{img}$ read at the representative gate. Proof: (15.3) is the sum (6.4) over the gates of every piece, grouped by run, by (15.1) and (15.2). Its offset and its coefficients of $u$ are (6.1) and (6.2), so the offset and the coin space are those of section 6.

A piece has at most two terms plus one per run inside it with a net sign. A sign sum over part of a run is a difference of the prefix sums of $\sigma$ along the chain, and the runs with a net sign inside a piece are found by two binary searches in the sorted list of such runs of the chain.

Faults between the gates of a run (open point 4 of section 13). A fault between two gates of a run has its chain entry at the second gate. A piece then starts in the middle of the run, and items 1 and 2 cut the run there: its gates before the fault and its gates after the fault get different totals. This is the rule for faults between merged gates. Nothing is merged in the model. A run is a statement about a sum, and the pieces cut it wherever the summed chain row of the shot is not zero. So the `T` and the `T_INV` of a run cancel in a shot when the summed chain row has no non-zero entry at the second gate, in particular when no fault falls between them. A $Z$ fault on the qudit between them has a zero entry there, and so do an $X$ fault and an $X^{-1}$ fault together.

Section 17 merges the gates of a run before the commutation test only when no noise gate between them can fire a fault that fails to commute with their axis. Merging them without that condition would accept `T; H; T; T_INV` on one qudit with a fault between the last two gates. A fault $X^aZ^b$ with $a \ne 0$ between the last two gates rotates their axis, which does not commute with the axis of the first gate, and its law is not uniform on a coset. On the circuit `H; T; H; T; T_INV; H_INV; T_INV; H_INV; M` with the fault between the last two gates, exactly the Paulis with $a \ne 0$ give a law that is not uniform on a coset: 6 of the 8 non-identity Paulis at $q = 3$, 20 of 24 at $q = 5$ and 42 of 48 at $q = 7$ (`test_merging_gates_does_not_relax_the_commutation_test`). So these circuits stay refused, with the code `FAULT_BETWEEN_MERGED_GATES` of section 17.5.

#### 15.4 Gauge coordinates

By (15.1) the gauge row $\kappa_g$ is a prefix sum of chain rows, and it is long when the chain is long: in the verification circuit it has one entry per earlier check. The law depends on $\kappa$ only through the law of the values $\kappa_g\cdot u$ with $u$ uniform, so any invertible change of the coordinates $u$ may be used (section 5.5). We choose one that makes the rows short, as follows.

A gauge column $k$ is private to gate $h$ when $\tilde\kappa_h$ is the only chain row $\tilde\kappa$ with an entry in column $k$. For every gate $h$ with a private column we pick one of them, $k(h)$, and set

$$u'_{k(h)} = \kappa_h\cdot u, \qquad u'_k = u_k \text{ for every other column}.$$

Then $u'$ is uniform, and in the coordinates $u'$

$$\kappa'_g = e_{k(h^*)} + \sum_{h^* < h \le g}\tilde\kappa_h, \tag{15.4}$$

where $h^*$ is the last gate at or before $g$ on its chain that has a private column. If there is none, $\kappa'_g = \kappa_g$.

Proof. Take the gates with a private column in chain order. $u'_{k(h)}$ has the coefficient $\tilde\kappa_{h,k(h)} \ne 0$ on $u_{k(h)}$, and its other coefficients lie on columns of the chain rows of $h$ and of earlier gates of its chain. The only private columns among them are those of earlier gates. So the map $u \mapsto u'$ is triangular with a non-zero diagonal, it is invertible, and $u'$ is uniform. For (15.4), $\kappa_g\cdot u = \kappa_{h^*}\cdot u + \sum_{h^* < h \le g}\tilde\kappa_h\cdot u$ by (15.1). The first term is $u'_{k(h^*)}$. A chain row in the sum has no private column of any gate: no gate in the range has one, and a private column of another gate appears in no other row. So on the columns of the sum $u' = u$.

The proof works for any subset of the gates with a private column: a restart is made at the chosen ones only, $h^*$ in (15.4) is the last chosen gate, and the map stays triangular with a non-zero diagonal. A row (15.4) can be much longer than $\kappa_g$: when the chain row of $h^*$ is long and the later chain rows cancel most of it, $\kappa'_g$ holds $\kappa_g - \kappa_{h^*}$ (`test_gauge_rows_of_the_runs_are_never_longer_than_per_axis`). So `sdim.magic` chooses the restarts along each chain as follows:

1. The gates with a private column cut the chain into segments. Before the first one, the rows are $\kappa_g$.
2. At the start of a segment it either keeps the current restart (or none) or makes a new one. Each choice is allowed when it gives every live run of the segment a row with at most one entry more than its $\kappa_g$. A run is live when its row $\mathrm{img}$ is not empty. Of the allowed choices it takes the one with fewer entries over the live runs of the segment, the new restart on a tie.
3. When neither choice is allowed, it undoes every restart made so far on the chain. The runs up to there then have the rows $\kappa_g$, which are always allowed.

Every live run then has a row $\kappa'$ with at most one entry more than its $\kappa_g$. A run that is not live is never a term of (15.3), so it gets an empty row and does not take part in the choice. Otherwise such a run could force step 3 and undo restarts that the live runs need (`test_runs_with_an_empty_img_do_not_force_an_undo`). The rule reads three rows kept up to date along the chain (the rows $\kappa_g$, the row since the current restart, and the row since a new one) and only their sizes, so it costs the entries of the chain rows. On the verification circuit it restarts at every check, and every $\kappa'_g$ has one entry. When a run near the start of a chain would get a long row from a restart, the chain keeps $\kappa_g$ there and restarts at the checks after it (`test_restarts_are_chosen_per_segment`).

The gauge rows $\zeta_j$ of the detectors do not enter the law, so the test of privacy reads the rows $\tilde\kappa$ only. In the verification circuit the chain row of the `T` that ends check $r$ is the column of the preparation of the ancilla of check $r$, which no other row has, so every $\kappa'_g$ has one entry. This is the triangular change of columns of section 5.5 (open point 2 of section 13), found per chain. The determinism test of section 7 keeps the coordinates of section 5.5. (D1) and (D2) are sums over the axes of $\sigma_g$ times a function of $\mathrm{img}_g$, $\kappa_g$ and $b_g$, so the argument of (15.2) groups them by runs with the net signs mod $q$, and only runs with a net sign enter. Their $\kappa_g$ are read as prefix sums. The noiseless value $r_j$ is summed over every gate: at $q = 3$ it holds a sum mod 9, and a run of three `T` has $W = 3$, which is 0 mod 3 and not mod 9.

#### 15.5 What is stored, and the cost

`sdim.magic` stores the chain form: per axis $\sigma_g$, $b_g$, $\mathrm{img}_g$, its parent and its chain row $\tilde\kappa_g$, and per row of the fault table its rows $f$ and $\rho$. The exported model and its text form store the same, with the parent of each axis. A sampler, a decoder model or a corrector derives once the runs, the prefix sums of the signs, the runs with a net sign, the private columns and $\kappa'$ of each run. $\tau_g$ and $\kappa_g$ are prefix sums, computed when asked for.

Per shot the cost is as follows:

1. The totals $F$ and $\tilde R$: the entries of the fired rows.
2. The positions of $\tilde R$ sorted per chain: $O(s\log s)$ for $s$ entries.
3. The terms: two per piece, plus one per run with a net sign inside a piece.
4. Per term $\lvert\mathrm{img}\rvert + \lvert\kappa'\rvert$, and one coin per column of $\kappa'$ that the shot has not drawn. By the choice of 15.4, $\lvert\kappa'\rvert$ is at most one more than $\lvert\kappa_g\rvert$ of the run, so a term costs at most what one rotated axis of the run costs in the per-axis form, plus one.

Nothing reads a gate of a chain that no fault reaches, apart from the runs with a net sign inside a piece, and each of those is a term of the law: it rotates its own row $\mathrm{img}$. So the cost per shot follows the fired faults and the terms of their law. It is linear in the rounds when three things hold:

1. The axes of consecutive gates of a chain differ by a Pauli that lives for a bounded number of gates, so the chain rows are short.
2. The runs inside a piece have net sign 0, as for checks that undo their `T` gates.
3. The chain rows $\tilde\kappa$ have private columns often enough that (15.4) is short.

All three hold on the verification circuit, at every $q$, and the cost measured there is linear in the rounds (`benchmarks/bench_magic_rounds.py`). Where item 1 fails, the chain rows stay long. The smallest circuit we know has two qudits $A$ and $B$, with $B$ in $\lvert+\rangle$ and $A$ in $T\lvert+\rangle$, and $R$ rounds of `T_INV A; CNOT B A; T A` (a controlled $TXT^{\dagger}$ that $T\lvert+\rangle$ does not see), then `T_INV A; M_X A; M_X B`. Consecutive axes of $A$ differ by a $Z$ on $B$, which lives back to the start of $B$, and an $X$ fault on $B$ in round $t$ shifts the axes of all later rounds by different amounts. Its chain row has about $R - t$ entries, so the chain rows have about $R^2/2$ entries in all: 2209 at $R = 64$ and $q = 3$, against 15275 entries $\tau$ in the per-axis form (`test_chain_rows_stay_quadratic_for_a_long_lived_control`). The terms of such a fault cancel by item 2, so the cost of its law is small, but the fault table is not. A form that keeps this table linear would need differences of a higher order along the chain, which this note does not treat. The chain form is exact on it, as on every accepted circuit, and nothing is refused.

#### 15.6 Tests

| Formula | Test | Dimensions |
|---|---|---|
| (15.1) to (15.4), the law of the chain form against the statevector on circuits with rounds of `T` and `T_INV` on one qudit, runs of 2 and 4 gates, Z-preserving gates inside runs, every Pauli at every noise place and random sets of 2 and 3 | `test_chain_form_law_matches_the_statevector` | 3, 5, 7 |
| (15.3) with the coins in the coordinates of (15.4), over every coin value | `test_sampling_formula_in_the_new_coordinates` | 3, 5, 7 |
| The law of the chain form against the per-axis law, on every circuit of `fixed_circuits` with noise at every place | `test_chain_form_law_matches_the_per_axis_law` | 3, 5, 7 and the three large primes |
| Rows, $\kappa'$ and terms of one fault do not grow with the rounds | `test_chain_form_is_linear_in_rounds` | 3, 2147483629 |
| The choice of restarts of 15.4: no row $\kappa'$ has more than one entry beyond the $\kappa_g$ of its run, the rows stay linear in the rounds after a long chain row, and a run that is not live forces no undo | `test_gauge_rows_of_the_runs_are_never_longer_than_per_axis`, `test_each_gauge_row_is_at_most_one_entry_longer_than_per_axis`, `test_restarts_are_chosen_per_segment`, `test_runs_with_an_empty_img_do_not_force_an_undo` | 3, 5, 2147483629 |
| Merging does not relax the commutation test | `test_merging_gates_does_not_relax_the_commutation_test` | 3, 5, 7 |
| The chain rows stay quadratic, and exact, when consecutive axes differ by a long-lived Pauli (15.5) | `test_chain_rows_stay_quadratic_for_a_long_lived_control` | 3, 2147483629 |

These tests use the reference code `tests/_magic_chains.py`, which builds the chain form from the per-axis rows. The tests of `sdim.magic` itself, in the same file, compare it with a sweep without chains, where every axis has no parent and the chain rows are the per-axis rows of section 5:

| What | Test | Dimensions |
|---|---|---|
| The stored chain rows add up to the per-axis rows, the phases, noiseless values and gauge columns are equal, and so are the laws and totals of random fault sets | `test_stored_chain_rows_add_up_to_the_per_axis_rows` | 3, 5, 7 and the three large primes |
| The first-order lines, their reading and the exact corrections are those of the per-axis form | `test_lines_and_corrections_do_not_depend_on_the_form` | 3, 5, 7 and the three large primes |
| The per-shot code of the sampler is uniform on the law, over every coin value | `test_shot_law_of_the_sampler_is_the_law` | 3, 5, 7 |
| The text form with `parent=A<h>` (qxdem v2), and v1 for a model without parents | `test_text_form_with_chain_parents`, `test_text_file_header_names_the_version` | 3, 5, 2147483629 |
| The stored rows of the verification circuit grow linearly in the rounds | `test_model_and_sampler_are_linear_in_rounds` | 3, 2147483629 |
| Seeded samples of the chain form | `test_seeded_samples_of_the_chain_form_are_frozen` | 3, 5, 7 and the three large primes |

### 16. Weighted rotations and the gates CS, CS_INV and CCZ

This section extends the note from `T` and `T_INV` to rotations $T^w$ of any weight about an axis, and uses them to run the controlled phase gates `CS`, `CS_INV` and `CCZ`. Each of these gates is a product of Clifford gates and weighted T gates on single qudits, and the sweep of section 5 reads it as that product. So every formula of sections 3 to 15 applies to them once we show that it holds with the sign $\sigma_g$ replaced by a weight $w_g$. Section 16.1 proves this. Section 16.2 defines every gate that sdim adds beyond `T` and `T_INV`, at every prime $q$, $q = 2$ included, and shows that each definition reduces to xtim's at $q = 2$. Section 16.3 gives the decompositions of `CS`, `CS_INV` and `CCZ` with their proofs. Sections 16.4 to 16.6 prove the properties of `CH`, `TPP` and `SPP` that 16.2 states, give their decompositions with their proofs and the axes of each gate, and treat the faults that cross a `CH`. Section 16.7 lists the tests of 16.1 to 16.3.

#### 16.1 Weighted rotations

The T gate has finite order. We write $\mu$ for it:

$$\mu = q \ \ (q \ge 5), \qquad \mu = 9 \ \ (q = 3), \qquad \mu = 8 \ \ (q = 2),$$

where at $q = 2$ the T gate is $T = \mathrm{diag}(1, e^{i\pi/4})$ (section 16.2). For an integer $w$ the rotation of weight $w$ about an axis $Q$ is

$$T_Q^{\,w} = \sum_j t(j)^w\,\Pi^Q_j ,$$

and it depends on $w$ mod $\mu$ only. `T` is the weight $w = 1$ and `T_INV` the weight $w = -1$. sdim stores a weight as the signed residue in $(-\mu/2, \mu/2]$, so a circuit with `T` and `T_INV` only stores the signs $\pm 1$ as before. `MagicAnalysis.axis_sign` and `MagicDetectorErrorModel.axis_sign` hold this signed residue, and `axis_weight` gives the residue in $[0, \mu)$. We keep the letter $W$ for the net weight of a run, as in section 15.2.

A weight can make the rotation a Clifford gate. At odd $q$ this happens exactly when $\lambda w \equiv 0 \pmod q$. For $q \ge 5$ this is $w \equiv 0$, and then $T^w = 1$. At $q = 3$ it is $w \in \{0, 3, 6\} \pmod 9$, and then $T^w = Z^{w/3}$ because $T^3 = Z$. In the other case the rotation is not Clifford. We see both from (3.1) with the weight $w$, which we prove below: $T^wXT^{-w}$ is a Pauli times $S_Z(w\lambda)$, and $S_Z(e)$ is a Pauli only for $e = 0$. At $q = 2$ the rotation $T^w$ is Clifford exactly when $w$ is even, since $T^2 = P$. An axis of `sdim.magic` never has a Clifford weight. Every weight that a decomposition emits makes a rotation that is not Clifford (section 16.3), and `MagicDetectorErrorModel` refuses an axis whose weight is $0 \bmod q$.

**Proposition 16.1.** Let $q$ be an odd prime and let every axis $g$ carry a weight $w_g$ with $\lambda w_g \not\equiv 0 \pmod q$. Then every formula of sections 3 to 15 holds with $\sigma_g$ replaced by $w_g$, read mod $q$, except the noiseless value $r_j$ at $q = 3$, which reads $w_g$ mod 9 in its sum mod 9:

$$r_j = c_j + \sum_{g\in A_j} w_g\Big(\frac{s_g^3}{12} - \frac{s_g\,b_g^2}{2}\Big) \qquad (q \ge 5),$$

$$r_j = c_j - \sum_{g\in A_j} w_g\,s_g\,(1 + b_g^2) - \frac{1}{3}\Big(\sum_{g\in A_j} w_g\,s_g^3 \bmod 9\Big) \qquad (q = 3).$$

*Proof.* The sign enters the note in four places, and we take them in turn.

1. The single gate identity (3.1). For the weight $w$ we have $T^wX^aT^{-w}\lvert k\rangle = \big(t(k+a)/t(k)\big)^w\lvert k+a\rangle$. Section 3.1 shows that $t(k+a)/t(k) = \varphi_+(a)\,\omega^{\lambda(ak^2 + a^2k)/2}$. Its power $w$ is $\varphi_+(a)^w\,\omega^{w\lambda(ak^2+a^2k)/2}$. So (3.1) and (3.2) hold with $\sigma$ replaced by $w$, and with the scalar $\varphi_w(a) = \varphi_+(a)^w$. The scalar is a global phase. At $q = 3$ it is $\xi^{wa^3}$ and depends on $w$ mod 9, while the rest depends on $w\lambda$ mod 3 only.
2. The exponents. Every later formula takes $\sigma_g$ from (3.1) as a factor of an exponent mod $q$. These are $E_g = \lambda\sigma_g\tau_g$ in (3.4), $\eta_g$ and $M_g$ in (4.1), the offset (6.1), the coin rows (6.2), the sample (6.4), the vectors $A_i$, $B_{ii'}$ and $w_{ik}$ of (6.6), the rows of (14.1), (D1), (D2), and the net weight $W$ of a run in (15.2) and (15.3). Each of them is linear in $\sigma_g$, and its proof uses (3.1), (3.3), (4.2) and (5.1) only. The last three hold for every exponent. So each formula holds with $w_g$ in place of $\sigma_g$, and it reads $w_g$ mod $q$ because it is an exponent of $\omega$.
3. The units. Section 6.3 uses that $\lambda\sigma_g$ is a unit, so that $T_g = 0$ exactly when $\eta_g = 0$. Section 15.2 uses the same fact, so that the weight $\lambda W$ of a run vanishes exactly when $W \equiv 0 \pmod q$. With weights these steps need $\lambda w_g$ to be a unit, which is the hypothesis. The statement of 15.2 then reads: the run adds nothing when its net weight $W = \sum_g w_g$ over the run is $0 \bmod q$.
4. The noiseless value. The proof of section 7 writes $R^{\dagger}O_jR = O_j\prod_g\big(t(j_g)/t(j_g+s_g)\big)^{w_g}$, with the power $w_g$ in place of $\sigma_g$. By item 1 the factor is $\omega$ to the power $-w_g\lambda(s_gj_g^2 + s_g^2j_g)/2$ times $\varphi_+(s_g)^{-w_g}$. The polynomial $\Phi(u)$ of section 7 is therefore linear in the weights, and so are (D1), (D2), the choice of $e_g$ and the constant $c_0$. The constant $\prod_g\varphi_+(s_g)^{-w_g}$ is $\omega^{-\sum_g w_gs_g^3/6}$ for $q \ge 5$ and $\xi^{-\sum_g w_gs_g^3}$ at $q = 3$. Collecting the terms as in section 7 gives the two values above. At $q = 3$ the sum mod 9 is a multiple of 3 whenever (D1) and (D2) hold, by the argument of section 7: the total is the exponent of an eigenvalue of $O_j$, so it is a cube root of unity. $\square$

The theorem of section 8 and the model of section 5 hold with weights by the same four items, since their proofs use the formulas above only. A rotation with a Clifford weight at $q = 3$, $T^{3c} = Z^c$, shifts the detectors that do not commute with $Z$ on its qudit by $-c\,s_g$, and this is what the term $-\frac13(w_gs_g^3 \bmod 9)$ gives for $w_g = 3c$, since $s^3 \equiv s \pmod 3$. sdim never stores such an axis, but the check shows that the value formula has no special case at weights that are multiples of 3.

At $q = 2$ the weight is a residue mod 8 and the rotation is not Clifford for odd $w$. The law of the odd-$q$ sections uses $1/2$ mod $q$ and does not apply at $q = 2$. `sdim.magic` stores the weight at $q = 2$ in the same field, and the qubit law reads it there.

The text form of `MagicDetectorErrorModel` writes an axis of weight $\pm 1$ as `T` or `T_INV`, as before, and an axis of any other weight $w$ as `T^<w>`, with $w$ the residue in $[0, \mu)$. A text with such an axis is format qxdem v3. The texts of qxdem v1 and v2 read as before, and a model with weights $\pm 1$ only writes them unchanged.

#### 16.2 The gates

sdim adds the gates below. They exist at every prime $q$, $q = 2$ included, and `Circuit.add_gate` refuses them at composite $q$. The stabilizer simulators and `sdim.dem` refuse them by name and point to `sdim.magic`. Here $p(k)$ is the phase of sdim's `P` on $\lvert k\rangle$: $p(k) = \omega^{k(k-1)/2}$ at odd $q$ and $p(k) = i^k$ at $q = 2$, where `P` is the qubit $S = \mathrm{diag}(1, i)$. $t(k)$ is the phase of `T` on $\lvert k\rangle$. A Pauli product $P$ is written in Weyl form, $P = s\,\widehat W(u)$ with $\widehat W(x, z) = \omega^{xz/2}X^xZ^z$ on each qudit, $\widehat W(x, z) = i^{xz}X^xZ^z$ at $q = 2$, and a sign $s = \pm 1$ that only $q = 2$ allows. $\Pi^P_j$ is the projector on the eigenspace $\omega^j$ of $P$.

| Gate | Definition at every prime $q$ | At $q = 2$ |
|---|---|---|
| `T`, `T_INV` | $T = \sum_k t(k)\lvert k\rangle\langle k\rvert$ of section 1.1 for odd $q$, and $T = \mathrm{diag}(1, e^{i\pi/4})$ at $q = 2$ | xtim's `T`, `T_DAG`. $T^2 = P$ |
| `CS`, `CS_INV` (alias `CS_DAG`) | $\mathrm{CS}\lvert j, k\rangle = \lvert j\rangle P^j\lvert k\rangle = \omega^{jk(k-1)/2}\lvert j, k\rangle$ at odd $q$ | $\mathrm{diag}(1, 1, 1, i)$, xtim's `CS` |
| `CCZ` | $\mathrm{CCZ}\lvert a, b, c\rangle = \omega^{abc}\lvert a, b, c\rangle$ | $\mathrm{diag}(1, \dots, 1, -1)$ |
| `CH` | $T_Y\,\mathrm{CZ}\,T_Y^{-1}$ with $T_Y$ the T gate about $Y = \widehat W(1, 1)$ on the target | the controlled Hadamard, xtim's $(WTW^{\dagger})\,\mathrm{CZ}\,(WT^{\dagger}W^{\dagger})$ with $W = SH$ |
| `TPP`, `TPP_INV` (alias `TPP_DAG`) | $T_P = \sum_j t(j)\,\Pi^P_j$ | the eigenspace $-1$ of $P$ gets $e^{i\pi/4}$, xtim's `TPP` |
| `SPP`, `SPP_INV` (alias `SPP_DAG`) | $\sum_j p(j)\,\Pi^P_j$, a Clifford gate | Stim's `SPP`, and $T_P^2$ |
| `CNOT rec[k] q` and the like (`FEEDBACK`) | $X^m$ on $q$ with $m$ the recorded value in $\mathbb{Z}_q$ (`CNOT_INV`: $X^{-m}$, `CZ`: $Z^m$, `CZ_INV`: $Z^{-m}$, `CY`: $\widehat W(1,1)^m$) | Stim's feedback, `CY` applying $Y^m$ |

Each definition is the natural one for the following reasons.

1. The qubit T gate is $\mathrm{diag}(1, e^{i\pi/4})$, and its powers are $T^2 = S$, which is sdim's `P` at $q = 2$, and $T^4 = Z$. So `T` at $q = 2$ is xtim's and Stim's gate, and its weight is a residue mod 8. `sdim.gatedata.t_phase_exponent` gives $t(k) = e^{2\pi i k/8}$.
2. `CS` is the controlled `P`: the first qudit selects the power of `P` on the second. `P` is the qudit S gate, so this is the qudit controlled-S. At $q = 2$ it is the symmetric gate $\mathrm{diag}(1,1,1,i)$. At odd $q$ it is not symmetric, since $jk(k-1)/2$ is not. `CS` is in the third level of the Clifford hierarchy. At odd $q$ we have $\mathrm{CS}\,X_j\,\mathrm{CS}^{\dagger} = X_jP_k$, because $P^q = 1$, and $\mathrm{CS}\,X_k\,\mathrm{CS}^{\dagger} = X_k\,\mathrm{CZ}$, because $p(k+1)/p(k) = \omega^k$. At $q = 2$ the power of $P$ wraps at $P^2 = Z$ instead, and $\mathrm{CS}\,X_j\,\mathrm{CS}^{\dagger} = X_jP_k\,\mathrm{CZ}$. All of these are Clifford.
3. `CCZ` is the gate whose two controls $a, b$ apply $Z^{ab}$ to the third qudit. It is symmetric in its three qudits, and $\mathrm{CCZ}\,X_a\,\mathrm{CCZ}^{\dagger} = X_a\,\mathrm{CZ}_{bc}$ is Clifford.
4. `CH` is defined through the T gate about the Weyl operator $Y = \widehat W(1,1)$, as xtim defines it at $q = 2$, where $W = SH$ maps $Z$ to $Y$. It equals $\lvert j\rangle\langle j\rvert\otimes U^j$ with the Clifford $U = T_YZT_Y^{\dagger}$. $U^q = T_YZ^qT_Y^{\dagger} = 1$, so $U$ has order $q$ and $\mathrm{CH}\,X_c\,\mathrm{CH}^{\dagger} = X_c\otimes U$ is Clifford. At $q = 2$ we have $U = (X + Z)/\sqrt2 = H$. The controlled Fourier gate $\lvert j\rangle\langle j\rvert\otimes H^j$ is not used at odd $q$. There $H^2$ is the parity $\lvert k\rangle \mapsto \lvert -k\rangle$, so $H$ has order 4, which does not divide $q$. Then $C(H)\,X_c\,C(H)^{\dagger} = X_c\big(\sum_{j\ne q-1}\lvert j\rangle\langle j\rvert\otimes H + \lvert q-1\rangle\langle q-1\rvert\otimes H^{1-q}\big)$, and $H^{1-q} \ne H$ because $q$ is not a multiple of 4. This gate applies a different Clifford for one value of the control. It is not Clifford, so the controlled Fourier gate is not in the third level of the Clifford hierarchy, and its faults would not leave Clifford errors. `test_controlled_fourier_is_not_in_the_third_level` checks this at $q = 3, 5$.
5. `TPP` is the T gate about a Pauli product, so `TPP Z0` is `T 0`. The Weyl form is the natural phase convention: $\widehat W(u)^q = \widehat W(qu) = 1$, so the eigenvalues of $\widehat W(u)$ are powers $\omega^j$ and $t(j)$ is evaluated at $j \in \mathbb{Z}_q$. At $q = 2$ the Weyl form makes $Y = iXZ$, and $\widehat W(u)$ is Hermitian with eigenvalues $(-1)^j$, so `TPP` gives the eigenspace $-1$ the phase $t(1) = e^{i\pi/4}$, xtim's convention. A `!` before a factor negates the product, which swaps its two eigenspaces. This exists at $q = 2$ only, since $-1$ is not a power of $\omega$ at odd $q$.
6. `SPP` is the P gate about a Pauli product, a Clifford gate. At $q = 2$ we have $p(j) = i^j = t(j)^2$, so $T_P^2$ is `SPP P`, Stim's gate. At odd $q$, $t(j)^2 \ne p(j)$ and the two differ.
7. A Pauli controlled by a measurement record applies the recorded value $m$ as a power. At $q = 2$ this is Stim's `CX rec[-k] q`, `CZ rec[-k] q` and `CY rec[-k] q`. In the normal form of section 1.4 it is a `CNOT` or a `CZ` from the fresh qudit of the record.

The text of a Pauli product is the one of Stim's `SPP` targets: factors joined by `*`, each a letter $X$, $Y$ or $Z$, the qudit and an optional power, such as `X0*Y1*Z2` or `X0^2*Z3^-1`. A factor $X^a$ is the label $(a, 0)$, $Z^b$ is $(0, b)$ and $Y^c$ is $(c, c)$, and the product is the Weyl operator of the label. A qudit takes one factor, except that at odd $q$ it may take one $X$ and one $Z$ factor, whose labels add. `sdim.gatedata.parse_pauli_product` reads it, and `sdim.unitary.generate_pauli_rotation_matrix` gives the matrices of `TPP` and `SPP`.

#### 16.3 CS, CS_INV and CCZ as weighted T gates

`sdim/_magic_gates.py` has one function per gate. It returns the gate as a list of sdim Clifford gates and weighted T gates on single qudits, in time order. The list equals the gate as a unitary, exactly. `_Sweep` reads every op of the list at the instruction index of the gate, so a noise gate is never inside the list, and a fault before or after the gate is a fault before or after the whole product. The circuits use the following steps on a target qudit $t$ and a control $c$. `CNOT` $(c, t)$ maps $\lvert c, t\rangle$ to $\lvert c, t + c\rangle$, and `CNOT_INV` undoes it. `MUL` $a$ maps $\lvert t\rangle$ to $\lvert at\rangle$. A rotation $T^w$ on $t$ multiplies the state by $t(t)^w$, the phase of `T` at the value that $t$ holds.

**Lemma 16.2.** For all integers $a, b, c$,

$$(a+b+c)^3 - (a+b)^3 - (a+c)^3 - (b+c)^3 + a^3 + b^3 + c^3 = 6abc, \tag{16.1}$$

$$(j+k)^3 + (j-k)^3 - 2j^3 = 6jk^2. \tag{16.2}$$

For bits $a, b, c \in \{0, 1\}$, with $\oplus$ the sum mod 2,

$$(a\oplus b\oplus c) - (a\oplus b) - (a\oplus c) - (b\oplus c) + a + b + c = 4abc. \tag{16.3}$$

*Proof.* (16.1) and (16.2) follow by expanding the cubes. In (16.1) the terms $a^3$, $b^3$, $c^3$ cancel, and every term $3a^2b$ appears once in $(a+b+c)^3$ and once in $(a+b)^3$, so it cancels too. The term $6abc$ appears in $(a+b+c)^3$ only. For (16.3) we use $x\oplus y = x + y - 2xy$ and $x\oplus y\oplus z = x + y + z - 2(xy + xz + yz) + 4xyz$ on bits. The linear terms add up to $(1 - 2 + 1)(a + b + c) = 0$, and the products of two add up to $(-2 + 2)(ab + ac + bc) = 0$. What remains is $4abc$. $\square$

**Proposition 16.3 (CCZ).** Let $u = 2$ at $q = 3$ and $u = 1$ otherwise. The circuit

1. $T^u$ on $a$, on $b$ and on $c$,
2. `CNOT` $(a, b)$, then $T^{-u}$ on $b$, which holds $a + b$,
3. `CNOT` $(c, b)$, then $T^{u}$ on $b$, which holds $a + b + c$,
4. `CNOT_INV` $(a, b)$, then $T^{-u}$ on $b$, which holds $b + c$,
5. `CNOT_INV` $(c, b)$, so $b$ holds $b$ again,
6. `CNOT` $(a, c)$, then $T^{-u}$ on $c$, which holds $a + c$, and `CNOT_INV` $(a, c)$,

equals `CCZ` on $(a, b, c)$ exactly.

*Proof.* Every step permutes the computational basis and multiplies by a phase, and steps 2 to 6 return $b$ and $c$ to their values. So the circuit is diagonal, and on $\lvert a, b, c\rangle$ it multiplies by $\prod_S t(L_S)^{\epsilon_Su}$, where $S$ runs over the non-empty subsets of $\{a, b, c\}$, $L_S$ is the sum of the values in $S$ mod $q$, and $\epsilon_S = (-1)^{3 - \lvert S\rvert}$. For $q \ge 5$, $t(L) = \omega^{L^3/6}$ depends on $L$ mod $q$ only, so the product is $\omega^{\sum_S\epsilon_SL_S^3/6} = \omega^{abc}$ by (16.1). At $q = 3$, $t(L) = \xi^{L^3}$ depends on $L$ mod 3 only, since $(L+3)^3 \equiv L^3 \pmod 9$. With $u = 2$ the product is $\xi^{2\cdot 6abc} = \omega^{4abc} = \omega^{abc}$, because $\xi^3 = \omega$ and $\omega^3 = 1$. At $q = 2$, $t(L) = e^{i\pi L/4}$ with $L$ the sum mod 2, and the product is $e^{i\pi\cdot 4abc/4} = (-1)^{abc}$ by (16.3). $\square$

At $q = 3$ the weight $u = 1$ would give $\xi^{6abc} = \omega^{2abc}$, which is $\mathrm{CCZ}^2$. This is why the qutrit weights are $\pm 2$. They are not Clifford weights, since $\lambda u = 4 \equiv 1 \pmod 3$.

**Proposition 16.4 (CS).** The following circuits equal `CS` on $(j, k)$ exactly.

1. Odd $q$: `CNOT` $(j, k)$, $T^{h}$ on $k$, which holds $j + k$, `CNOT_INV` $(j, k)$, then `MUL` $-1$ on $k$, `CNOT` $(j, k)$, $T^{h}$ on $k$, which holds $j - k$, `CNOT_INV` $(j, k)$, `MUL` $-1$ on $k$, then $T^{-2h}$ on $j$ and $\mathrm{CZ}^{-1/2}$ on $(j, k)$. Here $h = 1/2 \bmod q$ for $q \ge 5$ and $h = 1$ at $q = 3$. $\mathrm{CZ}^{m}$ is `MUL` $m$ on $j$, `CZ`, `MUL` $1/m$ on $j$, and $-1/2 \bmod q$ is $(q-1)/2$.
2. $q = 2$: $T$ on $j$, $T$ on $k$, `CNOT` $(j, k)$, $T^{-1}$ on $k$, which holds $j \oplus k$, `CNOT` $(j, k)$.

*Proof.* Each circuit is diagonal, as in Proposition 16.3. The phase of $\mathrm{CS}$ at odd $q$ is $\omega^{jk(k-1)/2} = \omega^{jk^2/2}\,\omega^{-jk/2}$. The power $\mathrm{CZ}^{-1/2}$ gives $\omega^{-jk/2}$, since `MUL` $m$, `CZ` and `MUL` $1/m$ multiply $\lvert j, k\rangle$ by $\omega^{mjk}$. For $q \ge 5$ the rotations give $\omega$ to the power $h(j+k)^3/6 + h(j-k)^3/6 - 2hj^3/6 = 6hjk^2/6 = jk^2/2$ by (16.2). At $q = 3$ they give $\xi^{(j+k)^3 + (j-k)^3 - 2j^3} = \xi^{6jk^2} = \omega^{2jk^2}$, and $2 \equiv 1/2 \pmod 3$, so this is $\omega^{jk^2/2}$. At $q = 2$ the phase of `CS` is $i^{jk} = e^{i\pi\cdot 2jk/4}$, and the rotations give $e^{i\pi(j + k - j\oplus k)/4}$, with $j + k - j\oplus k = 2jk$ on bits. $\square$

`CS_INV` is the inverse list: the ops reversed, each Clifford gate inverted and each weight negated. All weights are units: $\pm 1$ and $\pm 1/2$ mod $q$ for $q \ge 5$, $\pm 1$ and $\pm 2$ at $q = 3$ with $\lambda w \in \{\pm 1\} \pmod 3$, and $\pm 1$ at $q = 2$. So every rotation of these gates is an axis in the sense of Proposition 16.1.

The rotations of one `CS`, `CS_INV` or `CCZ` act on qudits that hold sums of computational basis values, so their axes are products of $Z$'s right after the gate. Products of $Z$'s commute, so the rotations of one such gate never fail the commutation test of section 8 among themselves. With other gates the test of section 8 applies as written.

Cost. `CCZ` is 7 rotations and 6 `CNOT` or `CNOT_INV` gates. `CS` is 3 rotations, 4 `CNOT` or `CNOT_INV` gates, 2 `MUL` and at most 3 gates for $\mathrm{CZ}^{-1/2}$. The counts do not depend on $q$, and every number in the lists is a residue below $q$ or a weight below $\mu$. A power of `CZ`, of `P` or of a Pauli is written with `MUL` around one gate, so no gate is repeated $q$ times.

#### 16.4 The controlled gate CH

This subsection and the next two hold at every prime $q$, $q = 2$ included. At $q = 2$ we use the Weyl form of section 19.1, $\widehat W(x, z) = i^{\,x\cdot z}X^xZ^z$ with $x, z \in \{0, 1\}^n$ and $x\cdot z$ the integer count of qubits with $x = z = 1$, so $\widehat W(1, 1) = iXZ$ is the Pauli $Y$ and every $\widehat W(u)$ is Hermitian. At odd $q$ it is the Weyl form of section 1.3. The T gate is $T = \mathrm{diag}(1, e^{i\pi/4})$ at $q = 2$ (xtim's gate) and the gate of section 1.1 at odd $q$. In both cases $T = \sum_k t(k)\lvert k\rangle\langle k\rvert$, and for a Pauli $Q$ with $Q^q = 1$ the T gate about $Q$ is $T_Q = \sum_j t(j)\,\Pi^Q_j$ as in section 2.

##### Definition

Let $Y = \widehat W(1, 1)$, which is $\omega^{1/2}XZ$ at odd $q$ (with $1/2$ taken mod $q$) and $iXZ$ at $q = 2$. For a control qudit $c$ and a target qudit $t$ we define

$$\mathrm{CH}(c, t) = T_{Y_t}\;\mathrm{CZ}(c, t)\;T_{Y_t}^{\dagger}. \tag{16.4.1}$$

At $q = 2$ this is xtim's definition. xtim writes $\mathrm{CH}(c,t) = (W\,T\,W^{\dagger})\,\mathrm{CZ}(c,t)\,(W\,T^{\dagger}\,W^{\dagger})$ on $t$ with $W = SH$, and $W\,T\,W^{\dagger} = T_{WZW^{\dagger}} = T_Y$ because $WZW^{\dagger} = SXS^{\dagger} = Y$.

##### The controlled power of a Clifford of order q

**Proposition 16.4.1.** Let $U = T_Y\,Z\,T_Y^{\dagger}$ on one qudit and $V = S_Z(1)\,H^{\dagger}$, with $S_Z(1) = \sum_k\omega^{k^2/2}\lvert k\rangle\langle k\rvert$. Then

1. $\mathrm{CH}(c, t) = \sum_j \lvert j\rangle\langle j\rvert_c\otimes U_t^{\,j}$,
2. $U^q = 1$,
3. $VZV^{\dagger} = Y$, $T_Y = VTV^{\dagger}$ and $U = V\,(T X^{-1} T^{\dagger})\,V^{\dagger}$, where

$$T X^{-1} T^{\dagger} = \begin{cases}\omega^{-1/6}\,X^{-1}P^{-1} & (q \ge 5),\\ \xi^{-1}\,X^{-1}P^{-2} & (q = 3),\\ (X + Y)/\sqrt 2 & (q = 2).\end{cases}$$

So $U$ is a Clifford gate of order $q$, and at $q = 2$ it is $U = H$, so CH is the controlled Hadamard.

Proof. $\mathrm{CZ}(c, t) = \sum_j\lvert j\rangle\langle j\rvert_c\otimes Z_t^{\,j}$, and $T_{Y_t}$ acts on $t$ only, so conjugating by it gives item 1 with $U^j = T_YZ^jT_Y^{\dagger}$. Item 2 follows from $Z^q = 1$. For item 3, $H^{\dagger}ZH = X$ and $S_Z(1)\,X\,S_Z(1)^{\dagger}\lvert k\rangle = \omega^{(k+1)^2/2 - k^2/2}\lvert k+1\rangle = \omega^{1/2}\omega^{k}\lvert k+1\rangle = Y\lvert k\rangle$. At $q = 2$, $\omega^{1/2} = i$, $S_Z(1) = S$ and the same computation gives $SXS^{\dagger} = Y$. So $V\Pi^Z_jV^{\dagger} = \Pi^Y_j$ and $T_Y = VTV^{\dagger}$. Then $U = VT\,(V^{\dagger}ZV)\,T^{\dagger}V^{\dagger}$, and $V^{\dagger}ZV = H\,S_Z(1)^{\dagger}ZS_Z(1)\,H^{\dagger} = HZH^{\dagger} = X^{-1}$, since $S_Z(1)$ commutes with $Z$. At odd $q$ the value of $TX^{-1}T^{\dagger}$ is (3.2) at $a = -1$, $b = 0$, $\sigma = +1$, where $a(a+1)/2 = 0$. At $q = 2$, $TXT^{\dagger} = \begin{pmatrix}0 & e^{-i\pi/4}\\ e^{i\pi/4} & 0\end{pmatrix} = (X + Y)/\sqrt 2$, and with $V = SH$ we get $VXV^{\dagger} = SZS^{\dagger} = Z$ and $VYV^{\dagger} = -SYS^{\dagger} = X$, so $U = (Z + X)/\sqrt 2 = H$. $\square$

##### Why this definition

We take (16.4.1) for four reasons.

1. At $q = 2$ it is xtim's gate and the controlled Hadamard. $V = S_Z(1)H^{\dagger}$ is the qudit form of xtim's $W = SH$: at $q = 2$, $H^{\dagger} = H$ and $S_Z(1) = S$, so $V = W$.
2. It is a controlled power $\lvert j\rangle U^j$ of a single-qudit Clifford $U$ with $U^q = 1$, so the power depends only on $j \bmod q$ and the gate is well defined on $\mathbb{Z}_q$.
3. It is in the third level of the Clifford hierarchy (16.4.4 below), like `T`, `CS` and `CCZ`, and it is a product of two T gates about commuting axes and a Clifford. So it enters the accepted class of section 8 without new theory.
4. The axis $Y$ is what gives the Hadamard at $q = 2$. The T gate about $X$ in its place gives $\lvert j\rangle(T_XZT_X^{\dagger})^j$, and at $q = 2$, $T_X = e^{i\pi/8}e^{-i\pi X/8}$ and $T_XZT_X^{\dagger} = e^{-i\pi X/4}Z = (Z - Y)/\sqrt 2$, which is not the Hadamard.

The controlled Fourier gate $G = \sum_j\lvert j\rangle\langle j\rvert\otimes H^j$, with $j$ taken in $\{0, \dots, q-1\}$, is not used at odd $q$. There $H^4 = 1$ and $q$ is odd, so $H^q \ne 1$, and $G$ is not in the third level. We show this as follows. For $j < q - 1$ the term $\lvert j+1\rangle\langle j\rvert$ of $GX_cG^{\dagger}$ carries $H^{j+1}H^{-j} = H$ on $t$, and for $j = q - 1$ it carries $H^0H^{-(q-1)} = H\cdot H^{-q}$. So

$$G\,X_c\,G^{\dagger} = (X_c\otimes H)\,D, \qquad D = 1 + \lvert q{-}1\rangle\langle q{-}1\rvert_c\otimes(H^{-q} - 1).$$

If $G$ were in the third level, $GX_cG^{\dagger}$ would be a Clifford, and so would $D$. But $DZ_tD^{\dagger}$ is block diagonal in the computational basis of $c$, with the block $Z$ for $j \ne q - 1$ and the block $H^{-q}ZH^{q}$ for $j = q - 1$. Since $H^{-q}$ is $H$ or $H^{-1}$, that block is $X^{-1}$ or $X$. A Pauli that is block diagonal in the computational basis of $c$ has the blocks $\omega^{zj}$ times one fixed operator on $t$, and $Z$ and $X^{\pm1}$ are not proportional. So $DZ_tD^{\dagger}$ is not a Pauli, $D$ is not a Clifford, and $G$ is not in the third level. At $q = 2$, $H^2 = 1$, $D = 1$ and $G$ is CH.

##### The decomposition into sdim gates

**Proposition 16.4.2.** With $S_Z(1)$ and $V$ as above,

$$\mathrm{CH}(c, t) = S_Z(1)_t\,H^{\dagger}_t\,T_t\,H_t\;\mathrm{CZ}(c, t)\;H^{\dagger}_t\,T^{\dagger}_t\,H_t\,S_Z(1)^{\dagger}_t, \tag{16.4.2}$$

exactly, with no global phase, at every prime $q$. In time order the gates on $t$ are $S_Z(1)^{\dagger}$, `H`, `T_INV`, `H_INV`, then `CZ c t`, then `H`, `T`, `H_INV`, $S_Z(1)$. The diagonal Clifford $S_Z(1)$ is written with sdim gates as follows:

- $q = 2$: $S_Z(1) = S$, the gate `P`. The list is xtim's, with `H_INV` = `H`.
- $q = 3$: $S_Z(1) = P\,Z^{1/2} = P\,Z^2$, the gates `P` and `Z_INV`.
- $q \ge 5$: $S_Z(1) = P\,Z^{1/2}$, and $Z^{m} = \mathrm{MUL}_m^{\dagger}\,Z\,\mathrm{MUL}_m$, so $Z^{1/2}$ is `MUL` with $a = 1/2$, `Z`, `MUL` with $a = 2$ in time order. Its inverse has `Z_INV` in the middle.

Proof. $(16.4.1)$ with $T_Y = VTV^{\dagger}$ reads $VTV^{\dagger}\,\mathrm{CZ}\,VT^{\dagger}V^{\dagger}$, and $V^{\dagger}\,\mathrm{CZ}\,V = H\,S_Z(1)^{\dagger}\,\mathrm{CZ}\,S_Z(1)\,H^{\dagger} = H\,\mathrm{CZ}\,H^{\dagger}$ on $t$, because the diagonal $S_Z(1)_t$ commutes with CZ. This gives (16.4.2). $P\,Z^{1/2}\lvert k\rangle = \omega^{k(k-1)/2 + k/2}\lvert k\rangle = \omega^{k^2/2}\lvert k\rangle$ at odd $q$. $\mathrm{MUL}_m^{\dagger}Z\,\mathrm{MUL}_m\lvert k\rangle = \omega^{mk}\lvert k\rangle$. $\square$

The decomposition uses the gates `T` and `T_INV` of weight $\pm1$ and the Clifford gates of section 5.1, so the analysis of `sdim.magic` and the statevector oracle run it as written. Its cost is 9 gates at $q = 2$, 11 at $q = 3$ and 15 at $q \ge 5$, for every $q$.

`sdim._magic_gates.ch` emits this list, with `H` in place of `H_INV` at $q = 2$.

##### The axes of CH

The two T gates of (16.4.2) act on $t$. We call the `T_INV` rotation 1 ($\sigma = -1$) and the `T` rotation 2 ($\sigma = +1$). Their axes, read right after the CH (section 2: the $Z_t$ of each gate pushed through the Clifford gates of the CH that follow it), are

$$\text{rotation 1: } Z_cY_t, \qquad \text{rotation 2: } Y_t,$$

and read right before the CH (pulled back through the Clifford gates before each gate) they are $Y_t$ and $Z_c^{-1}Y_t$. So

$$\mathrm{CH}(c, t) = T_{Y_t}\;T^{\dagger}_{Z_cY_t}\;\mathrm{CZ}(c, t) = \mathrm{CZ}(c, t)\;T_{Z_c^{-1}Y_t}\;T^{\dagger}_{Y_t}. \tag{16.4.3}$$

Proof. After rotation 2 come $H^{\dagger}$ and $S_Z(1)$, whose product is $V$, and $VZV^{\dagger} = Y$. After rotation 1 come $H^{\dagger}$, CZ, $H$, $H^{\dagger}$, $S_Z(1)$, whose product is $S_Z(1)H^{\dagger}\,\mathrm{CZ} = \mathrm{CZ}\,V$, and $\mathrm{CZ}\,Y_t\,\mathrm{CZ}^{\dagger} = Z_cY_t$, since CZ maps $X_t$ to $Z_cX_t$, keeps $Z_t$ and changes no Weyl phase (section 1.3, and $\mathrm{CZ}\,(iX_tZ_t)\,\mathrm{CZ} = iZ_cX_tZ_t$ at $q = 2$). The axes before the CH are these pulled back through CZ. The first form of (16.4.3) is (2.1) for the CH alone, and the second follows from $\mathrm{CZ}\,T_A\,\mathrm{CZ}^{\dagger} = T_{\mathrm{CZ}A\mathrm{CZ}^{\dagger}}$. $\square$

Both axes have an X component on $t$, which is what xtim calls Y-type axes, and they commute, since $Z_c$ commutes with $Y_t$. In a circuit, each rotation of a CH is a T gate whose axis is pushed forward through the later Clifford gates as in section 2. A CH contributes two axes, and a circuit with CH gates is in the accepted class when its lowered circuit is (16.4.5 below).

**Corollary 16.4.4.** CH maps every Pauli to a Clifford gate, so it is in the third level of the Clifford hierarchy. It is not a Clifford gate: $\mathrm{CH}\,X_c\,\mathrm{CH}^{\dagger} = X_c\,U_t$.

Proof. By Proposition 16.4.1, $\mathrm{CH}\,X_c\,\mathrm{CH}^{\dagger} = \sum_j\lvert j+1\rangle\langle j\rvert\otimes U^{[j+1]}U^{-j}$, where $[j+1] \in \{0, \dots, q-1\}$. Since $U^q = 1$ every term carries $U$, so this is $X_cU_t$. $U$ is not a scalar times a Pauli: it is $H$ at $q = 2$, and at odd $q$ it is conjugate by $V$ to $X^{-1}P^{-\lambda}$ up to a scalar, with $\lambda \ne 0$. So CH is not a Clifford gate. For a Pauli $W$, (16.4.3) gives $\mathrm{CH}\,W\,\mathrm{CH}^{\dagger} = T_AT_B^{\dagger}\,W'\,T_BT_A^{\dagger}$ with $W' = \mathrm{CZ}\,W\,\mathrm{CZ}^{\dagger}$, $A = Y_t$ and $B = Z_cY_t$. By (3.3) this is $W'$ times $\sum_{j,k}r_A(j)\,r_B(k)\,\Pi^A_j\Pi^B_k$, where $r_A$ and $r_B$ are ratios of T phases $t(j + a)/t(j)$ or their inverses, with $a$ the shift of the axis by $W'$. At odd $q$ such a ratio is a scalar times $\omega$ to a polynomial of degree at most two in $j$ (section 3.1), so the sum is a product of rotations $S_A(e)$, $S_B(e')$ and powers of $A$ and $B$. At $q = 2$ the ratio is 1 when $a = 0$, and otherwise it takes the values $e^{i\pi/4}$ and $e^{-i\pi/4}$ on the eigenspaces $+1$ and $-1$, which is $e^{i\pi/4}$ times the phase gate $\Pi_0 - i\,\Pi_1$ about the axis. In both cases the product is a Clifford gate. $\square$

##### Faults that cross a CH

A noise gate never sits inside a CH, since a CH is one instruction. So a fault either acts right before a CH, and reaches both of its rotations, or right after it, and reaches neither. Let a Pauli fault $W(p)$ act right before $\mathrm{CH}(c, t)$, with components $(x_c, z_c)$ on $c$ and $(x_t, z_t)$ on $t$. By section 3.3 its shifts of the two rotations are the symplectic products with their axes read right before the CH:

$$\tau_1 = [\,Y_t,\ p\,] = x_t - z_t, \qquad \tau_2 = [\,Z_c^{-1}Y_t,\ p\,] = x_t - z_t - x_c. \tag{16.4.4}$$

In a longer circuit $\tau_g = [v_g, p]$ with both labels pushed to the end, and the symplectic product does not change under a common Clifford conjugation, so (16.4.4) holds there too. At odd $q$, (3.4) applied to the CH alone gives the error the fault leaves right after the CH:

$$\mathrm{CH}\,W(p)\,\mathrm{CH}^{\dagger} = \Phi\;W(p')\;(Z_cY_t)^{E_1\tau_1/2}\,S_{Z_cY_t}(E_1)\;Y_t^{\,E_2\tau_2/2}\,S_{Y_t}(E_2), \qquad E_1 = -\lambda\tau_1,\ E_2 = \lambda\tau_2,$$

with $p'$ the label of $\mathrm{CZ}\,W(p)\,\mathrm{CZ}^{\dagger}$ and $\Phi$ a scalar. This is the general Clifford error that xtim reports for faults across a CH. It is a Pauli exactly when $\tau_1 = \tau_2 = 0$, that is when $x_c = 0$ and $x_t = z_t$: the faults $Z_c^{z}Y_t^{k}$, which commute with both rotations. Nothing about this error is new in the model of section 5. The fault has the rows $f$ and $\tau$ of any fault of the lowered circuit, with the two entries (16.4.4) on the axes of the CH, and the law of section 6 reads it through $(F, T)$ like any other fault. At $q = 2$ the rule (19.3) to (19.5) of section 19 gives instead

$$\mathrm{CH}\,W(p)\,\mathrm{CH}^{\dagger} \propto W(p')\;S_{Z_cY_t}(\tau_1)\;S_{Y_t}(-\tau_2), \qquad S_Q(e) = \sum_j i^{\,ej}\,\Pi^Q_j,$$

with the shifts (16.4.4) taken mod 2.

**Proposition 16.4.5.** Let a circuit contain `CH`, `TPP`, `TPP_INV`, `SPP` and `SPP_INV` gates besides the gates of section 1.4, and let its lowered circuit replace each of them by its decomposition (16.4.2), (16.5.2) or (16.6.2), with every noise gate kept at its place between instructions. If the lowered circuit is in the accepted class (its T gates have pairwise commuting axes and every detector and observable is deterministic), then for every finite set of Pauli faults the law of the detectors and observables of the circuit is the law of section 6 for the lowered circuit. At $q = 2$ the same holds with the law of Theorem 19.1 in place of section 6.

Proof. Every place between two instructions of the circuit is a place between two instructions of the lowered circuit, and every block of lowered gates between two such places is the same unitary as the instruction it replaces, exactly at odd $q$ and up to a global phase at $q = 2$ (a negated Pauli product, 16.5). So for every set of faults the noisy circuit and the noisy lowered circuit apply the same operators up to a global phase, and their laws are equal. The lowered circuit has faults only at places that the theorem of section 8 allows (it allows faults at every place), so the theorem gives its law. $\square$

The lowered circuit is only a way to read the circuit. The model, the sampler and the corrector see the rows of the lowered circuit, and no fault is ever placed inside a block. The commutation test of event 2 of section 5.1 runs on the lowered gates. The two rotations of one CH always commute with each other, so the test refuses a CH exactly when one of its axes fails to commute with the axis of another rotation. The refusal `NONCOMMUTING_T_GATES` names the CH and its instruction, as xtim's `OUTSIDE_T_DEPTH_1` names the CH. The rotation of the CH that fails is rotation 1, the `T_INV` about $Z_cY_t$, or rotation 2, the `T` about $Y_t$ (as read after the CH), which xtim writes `T_DAG (CH, rotation 1/2)` and `T (CH, rotation 2/2)`. A `T` on $t$ right before a CH is refused this way: its axis $Z_t$ does not commute with $Y_t$. A state prepared as $T_Y\lvert 0\rangle = VT\,H\lvert 0\rangle$, the qudit form of the aligned prep of xtim's `ch_cultivation` example, has the axis $Y_t$ and is accepted. At $q = 2$ it is $SHTH\lvert 0\rangle$, while xtim prepares $(HSH)\,TH\lvert 0\rangle$. These are the same state up to a global phase, the eigenvector of $H$ with eigenvalue $+1$, written with different gate lists, and the axis of xtim's prep is $-Y_t$, which commutes with both rotations of the CH.

Rounds of CH checks. Take a target $t$ prepared in $T_Y\lvert 0\rangle$ and checked $R$ times by a CH from a fresh control $c_r$ in $\lvert +\rangle$, which is then measured with `M_X`, as in `ch_cultivation`. The prep `T` and rotation 1 of the first CH have the same axis $Y_t$ and opposite signs, and so do rotation 2 of the CH of round $r$ and rotation 1 of the CH of round $r + 1$. These pairs are runs with net sign 0 (section 15.2). Consecutive axes of the chain of $t$ differ by $Z_{c_r}$, which the backward sweep drops at the preparation of $c_r$. So the chain rows of section 15 stay short and the cost of the model is linear in $R$, as for the verification circuit. Noise on $t$ between the rounds is a fault between the gates of a run, which section 15.3 treats exactly, with no merging of gates.

##### A closed form

The one-round check is the following circuit: the target $t$ in $T_Y\lvert 0\rangle$, the control $c$ in $\lvert +\rangle = H\lvert 0\rangle$, $\mathrm{CH}(c, t)$, `M_X` on $c$ (detector 0), then $T_Y^{\dagger}$ and `M` on $t$ (detector 1). Let the fault $X_c^{x_c}Z_c^{z_c}X_t^{x_t}Z_t^{z_t}$ act right before the CH. Then at every prime $q$ the two detectors, relative to their noiseless values 0, are

- uniform on $\{(z_c + k,\ k) : k \in \mathbb{Z}_q\}$ if $x_t \ne z_t$,
- the plain shift $(z_c + x_t,\ x_t)$ if $x_t = z_t$.

Proof. $U$ has the eigenvectors $\lvert e_k\rangle = T_Y\lvert k\rangle$, with $U\lvert e_k\rangle = T_YZ\lvert k\rangle = \omega^k\lvert e_k\rangle$, so the target starts in $\lvert e_0\rangle$. $X_c^{x_c}$ multiplies $\lvert +\rangle$ by a scalar, and $Z_c^{z_c}\lvert +\rangle = q^{-1/2}\sum_j\omega^{z_cj}\lvert j\rangle$. Write $W\lvert e_0\rangle = \sum_k\alpha_k\lvert e_k\rangle$ for the part $W$ of the fault on $t$. By Proposition 16.4.1 the CH gives $q^{-1/2}\sum_k\alpha_k\sum_j\omega^{(z_c + k)j}\lvert j\rangle\lvert e_k\rangle$. The state $\sum_j\omega^{sj}\lvert j\rangle$ is the eigenvector of $X^{-1}$ with the eigenvalue $\omega^s$, so `M_X` reads $z_c + k$, and $T_Y^{\dagger}\lvert e_k\rangle = \lvert k\rangle$, so `M` reads $k$. This happens with the probability $\lvert\alpha_k\rvert^2 = \lvert\langle k\rvert T_Y^{\dagger}WT_Y\lvert 0\rangle\rvert^2$. Let $a = [\,Y, W\,] = x_t - z_t$. If $a = 0$, $W$ is a scalar times $Y^{x_t}$, it commutes with $T_Y$, and $Y^{x_t}\lvert 0\rangle$ is a scalar times $\lvert x_t\rangle$. If $a \ne 0$, (3.3) gives $T_Y^{\dagger}WT_Y = W\sum_jr(j)\,\Pi^Y_j$ with $r(j) = t(j)/t(j + a)$. With $\Pi^Y_j = q^{-1}\sum_m\omega^{-jm}Y^m$ and $Y^m\lvert 0\rangle$ a scalar times $\lvert m\rangle$, the amplitude of $\lvert m\rangle$ in $\sum_jr(j)\Pi^Y_j\lvert 0\rangle$ has the modulus $q^{-1}\lvert\sum_jr(j)\,\omega^{-jm}\rvert$. At odd $q$, $r(j)$ is a scalar times $\omega$ to a quadratic polynomial in $j$ with the quadratic coefficient $-\lambda a/2 \ne 0$, so this is a quadratic Gauss sum of modulus $q^{1/2}$. At $q = 2$, $r$ takes the values $e^{-i\pi/4}$ and $e^{i\pi/4}$, and $\lvert e^{-i\pi/4} \pm e^{i\pi/4}\rvert = 2^{1/2}$. So every $\lvert m\rangle$ has the probability $1/q$, and $W$ permutes the basis states up to scalars, so $\lvert\alpha_k\rvert^2 = 1/q$ for every $k$. $\square$

#### 16.5 The T gate about a Pauli product: TPP and TPP_INV

##### Definition

A Pauli product is $Q = s\,\widehat W(u)$, read by `sdim.gatedata.parse_pauli_product` from text such as `X0*Y1*Z2` or `X0^2*Z3^-1`. Each factor is $(\mu, x_\mu, z_\mu)$ with $(x_\mu, z_\mu) \ne (0, 0)$ on a distinct qudit $\mu$: `X` with power $e$ is $(e, 0)$, `Z` is $(0, e)$ and `Y` is $(e, e)$, and at odd $q$ one `X` factor and one `Z` factor on the same qudit add up to a general $(x, z)$. The sign is $s = -1$ when the text negates the product with `!`, which only $q = 2$ allows, and $s = 1$ otherwise. We define

$$\texttt{TPP}\ Q = T_Q = \sum_j t(j)\,\Pi^Q_j, \qquad \texttt{TPP\_INV}\ Q = T_Q^{\dagger}. \tag{16.5.1}$$

##### Properties

1. `TPP Z0` is `T 0`, since $\Pi^{Z}_j = \lvert j\rangle\langle j\rvert$.
2. For every unitary $G$, $G\,T_Q\,G^{\dagger} = T_{GQG^{\dagger}}$, because $G\Pi^Q_jG^{\dagger} = \Pi^{GQG^{\dagger}}_j$.
3. Powers. $\Pi^{Q^e}_j = \Pi^Q_{j/e}$, so $T_{Q^e} = \sum_k t(ek)\,\Pi^Q_k$. At $q \ge 5$, $t(ek) = \omega^{e^3k^3/6} = t(k)^{e^3}$. At $q = 3$, $(ek \bmod 3)^3 \equiv e^3k^3 \pmod 9$, so again $t(ek) = t(k)^{e^3}$. So `TPP` of a power $Q^e$ is the T gate about $Q$ with weight $e^3$. Phases: $T_{\omega^cQ} = \sum_j t(j + c)\,\Pi^Q_j$.
4. At $q = 2$ the eigenvalues of $Q$ are $\pm1$, and $\Pi^Q_1$ is the eigenspace $-1$. It gets $t(1) = e^{i\pi/4}$, which is xtim's convention. A negated product gives $T_{-Q} = t(1)\,\Pi^Q_0 + \Pi^Q_1 = e^{i\pi/4}\,T_Q^{\dagger}$, so `TPP !Q` is `TPP_INV Q` up to a global phase, as xtim parses it. Since $t(j)^2 = i^j = p(j)$, `TPP Q` twice is `SPP Q` (16.6).

##### The decomposition into sdim gates

**Proposition 16.5.1.** Let $\nu$ be the qudit of the first factor of $Q$. There is a Clifford $A$, written below as a list of sdim gates, with $AQA^{\dagger} = s\,Z_\nu$ ($s = 1$ at odd $q$), and then

$$T_Q = A^{\dagger}\,T_{\nu}\,A \ \ (s = 1), \qquad T_Q = e^{i\pi/4}\,A^{\dagger}\,T_{\nu}^{\dagger}\,A \ \ (q = 2,\ s = -1). \tag{16.5.2}$$

`TPP_INV` is the same with $T_\nu$ and $T_\nu^{\dagger}$ exchanged. In time order the gates are those of $A$, then `T` (or `T_INV`) on $\nu$, then those of $A$ inverted and in reverse order.

$A$ is built in time order as follows.

1. For each factor $(\mu, x, z)$, in the order of the text, a basis change on $\mu$ that takes $\widehat W(x, z)$ to a phase times $Z_\mu$:
   - If $x = 0$, nothing, and let $e = z$.
   - If $x \ne 0$, a shear by $m = -z/x$, which takes $\widehat W(x, z)$ to a phase times $\widehat W(x, 0)$, then `H`, which takes $\widehat W(x, 0)$ to $\widehat W(0, x)$, and let $e = x$. The shear is nothing for $m = 0$ (an `X` factor), `P_INV` for $m = -1$ (a `Y` factor, as in xtim: `S_DAG` then `H`) and `P` for $m = 1$. At $q = 2$, where $1 = -1$, it is `P_INV`. For any other $m$, which only odd $q$ has, let $s_m = (m+1)/2$ and $t_m = (m-1)/2$, so that $m = s_m^2 - t_m^2$, and the shear is `MUL` $s_m$, `P`, `MUL` $1/s_m$, `MUL` $t_m$, `P_INV`, `MUL` $1/t_m$. Here $\mathrm{MUL}_s^{\dagger}\,P\,\mathrm{MUL}_s = P^{s^2}Z^{(s^2-s)/2}$ is a shear by $s^2$ times a Pauli.
   - If $e \ne 1$, `MUL` $e$, which takes $Z^e$ to $Z$ (odd $q$ only, since $e = 1$ at $q = 2$).
2. `CNOT` from $\mu$ to $\nu$ for every factor after the first. It takes $Z_\mu Z_\nu$ to $Z_\nu$.
3. At odd $q$ the product is now $\omega^{c}Z_\nu$, with $c$ the sum of the phases that the gates of item 1 add. Then $X_\nu^{c}$, which takes $\omega^cZ_\nu$ to $Z_\nu$, as `X` ($c = 1$), `X_INV` ($c = -1$), or `MUL` $1/c$, `X`, `MUL` $c$ (since $\mathrm{MUL}_c\,X\,\mathrm{MUL}_c^{\dagger} = X^c$). At $q = 2$ the gates of item 1 add no phase, since $HXH = Z$ and $S^{\dagger}YS = X$, and item 3 is empty.

The phases follow the forward rules $G\,\omega^{c}\widehat W(x, z)\,G^{\dagger}$ at odd $q$, on the qudits of the gate:

| $G$ | label | phase $c$ |
|---|---|---|
| `H` | $(x, z) \to (-z, x)$ | unchanged |
| `P` | $z \to z + x$ | $c \to c - x/2$ |
| `P_INV` | $z \to z - x$ | $c \to c + x/2$ |
| `MUL` $a$ | $(x, z) \to (ax,\ z/a)$ | unchanged |
| `X` | unchanged | $c \to c - z$ |
| `CNOT` $(\mu, \nu)$ | $x_\nu \to x_\nu + x_\mu,\ z_\mu \to z_\mu - z_\nu$ | unchanged |

They are the rules of the table of section 5.1 read forward. For example a factor $Y^e$ gets $c_\mu = e/2$ from its `P_INV`, and factors $X^e$ and $Z^e$ get no phase.

Proof. The rules give $AQA^{\dagger} = sZ_\nu$. Property 2 gives $T_Q = T_{A^{\dagger}(sZ_\nu)A} = A^{\dagger}\,T_{sZ_\nu}\,A$, and $T_{Z_\nu} = T_\nu$. At $q = 2$, $T_{-Z} = e^{i\pi/4}\,T^{\dagger}$ by property 4. $\square$

At $q = 2$ the list is gate for gate the ladder of xtim and Tsim/Clifft: `H` for an `X` factor, `S_DAG` and `H` for a `Y` factor, `CX` from each other factor to the first, `T` (`T_DAG` for a negated product), and the ladder undone, where `sdim._magic_gates` writes the undone `H` and `CX` as `H_INV` and `CNOT_INV`, the same gates at $q = 2$. The list has at most 8 single-qudit gates per factor, one `CNOT` per factor after the first, and 3 gates for the phase, on each side. Each scalar is one modular inverse. So the cost is linear in the weight of $Q$ and does not depend on $q$.

##### The axis of TPP

The `T` of (16.5.2) has, at the place of the TPP, the axis $A^{\dagger}Z_\nu A = Q$ ($s\,Q$ at $q = 2$). So `TPP Q` contributes one axis, $Q$ pushed forward through the later Clifford gates, with $\sigma = +1$, and `TPP_INV Q` the same with $\sigma = -1$. A fault right before a TPP shifts it by $\tau = [u, p]$, and the law is that of the lowered circuit (Proposition 16.4.5). The commutation test refuses a TPP whose axis does not commute with the axis of another rotation, and names the TPP and its instruction.

##### Why this definition

1. It depends on the operator $Q$ only, not on the order of the factors or on the qudit that the decomposition uses.
2. It is the gate $T_Q$ of section 2. By (2.1) every T gate of a circuit acts as the T gate about its axis, so a TPP is a T gate whose axis at its place is $Q$, and a TPP of a single $Z$ is a T gate.
3. It reduces to xtim's and Tsim/Clifft's `TPP` at $q = 2$, with `!` and `TPP_DAG` as they define them, and `TPP Q` twice is Stim's `SPP Q` there.

##### A closed form

Take two qudits in $\lvert 00\rangle$, `TPP Q`, a fault $W(x, z)$ on qudit 0, `TPP_INV Q` and `M` on both qudits, with $Q = \widehat W(\alpha, \beta)_0\,\widehat W(\gamma, \delta)_1$ and $\alpha \ne 0$. Let $a = \beta x - \alpha z$, the shift $[u, p]$. At every prime $q$ the two outcomes, relative to their noiseless values 0, are uniform on $(x, 0) + \mathbb{F}_q\,(\alpha, \gamma)$ if $a \ne 0$, and the plain shift $(x, 0)$ if $a = 0$.

Proof. By (3.3), $T_Q^{\dagger}W\,T_Q = W\sum_jr(j)\,\Pi^Q_j$ with $r(j) = t(j)/t(j + a)$. With $\Pi^Q_j = q^{-1}\sum_m\omega^{-jm}Q^m$ and $Q^m\lvert 00\rangle$ a scalar times $\lvert m\alpha, m\gamma\rangle$, the state before $W$ is $\sum_mc_m\lvert m\alpha, m\gamma\rangle$ with $\lvert c_m\rvert = q^{-1}\lvert\sum_jr(j)\,\omega^{-jm}\rvert$. For $a = 0$, $r$ is constant and only $m = 0$ remains. For $a \ne 0$ every $\lvert c_m\rvert$ is $q^{-1/2}$, as in the closed form of 16.4, and $m \mapsto (m\alpha, m\gamma)$ is one to one since $\alpha \ne 0$. $W(x, z)$ then adds $x$ to the outcome of qudit 0. $\square$

#### 16.6 The P gate about a Pauli product: SPP and SPP_INV

##### Definition

With $Q$ as in 16.5 and $p$ the phase of sdim's `P`, $p(j) = \omega^{j(j-1)/2}$ at odd $q$ and $p(j) = i^{\,j}$ at $q = 2$,

$$\texttt{SPP}\ Q = \sum_j p(j)\,\Pi^Q_j, \qquad \texttt{SPP\_INV}\ Q = \Big(\sum_j p(j)\,\Pi^Q_j\Big)^{\dagger}. \tag{16.6.1}$$

`SPP Z0` is `P 0`. At odd $q$, $p(j) = \omega^{j^2/2}\,\omega^{-j/2}$, so `SPP Q` is $S_Q(1)\,Q^{-1/2}$, a Clifford gate (section 2). At $q = 2$ it is $\Pi^Q_0 + i\,\Pi^Q_1$, so the eigenspace $-1$ of $Q$ gets $i$, which is Stim's `SPP`. There `SPP !Q` is $i$ times `SPP_INV Q`, as in Stim, and `TPP Q` twice is `SPP Q`.

##### The decomposition

**Proposition 16.6.1.** With $A$ and $\nu$ as in Proposition 16.5.1,

$$\texttt{SPP}\ Q = A^{\dagger}\,P_\nu\,A \ \ (s = 1), \qquad \texttt{SPP}\ Q = i\,A^{\dagger}\,P_\nu^{\dagger}\,A \ \ (q = 2,\ s = -1). \tag{16.6.2}$$

Proof. As for 16.5.1, with $\sum_j p(j)\Pi^{Z}_j = P$ and, at $q = 2$, $\Pi^Q_1 + i\,\Pi^Q_0 = i\,(\Pi^Q_0 - i\,\Pi^Q_1)$. $\square$

SPP is Clifford, so it has no axis. In `sdim.magic` its lowered gates are part of the Clifford skeleton $C$, and the backward sweep of section 5.1 runs through them. A Pauli fault that crosses an SPP stays a Pauli. By (4.2) with $e = 1$, $S_Q(1)\,W(p)\,S_Q(1)^{\dagger} = \omega^{a^2/2}\,W(p)\,Q^{a}$ with $a = [u, p]$, and $Q^{-1/2}$ commutes with $W(p)$ up to a scalar. The definition is natural for the reasons of 16.5, with $p$ in place of $t$.

##### Tests of 16.4 to 16.6

The tests are in `tests/test_magic_ch_tpp.py`, with the decompositions of `sdim._magic_gates` also checked in `tests/test_magic_gates.py`. Laws are compared exactly, as probabilities or as supports of flat laws, not by sampling, except where the table says so.

| Formula | Test | Dimensions |
|---|---|---|
| (16.4.1), (16.4.2) with no global phase, both forms of (16.4.3), xtim's form at $q = 2$ | `test_ch_is_the_short_gate_list_and_both_rotation_forms` | 2, 3, 5, 7 |
| Proposition 16.4.1, $\mathrm{CH}\,X_c\,\mathrm{CH}^{\dagger} = X_cU_t$ | `test_u_of_ch_is_a_clifford_of_order_q_in_closed_form` | 2, 3, 5, 7 |
| The controlled Fourier gate is not in the third level | `test_controlled_fourier_is_not_in_the_third_level` (`tests/test_magic_gates.py`) | 3, 5 |
| The error of a fault that crosses a CH, at odd $q$ and at $q = 2$, and when it is a Pauli | `test_fault_crossing_a_ch_leaves_the_clifford_of_the_note`, `test_fault_crossing_a_ch_at_q2` | 2, 3, 5, 7 |
| The lowered ops equal the gates, CH has two T ops on its target with the weights $-1$ and $+1$, a TPP one on the first factor's qudit, an SPP none | `test_lowered_ops_have_the_rotations_of_the_note` | 2, 3, 5, 7 |
| The properties of 16.5 and the definition of 16.6, with xtim's and Stim's conventions at $q = 2$ | `test_tpp_and_spp_reduce_to_t_and_p_and_to_xtim_at_q2` | 2, 3, 5, 7 |
| (16.4.4) and $\tau = [u, p]$ for a TPP, read from the model | `test_shifts_of_the_two_rotations_of_a_ch`, `test_shift_of_a_tpp_is_the_symplectic_product` | 2, 3, 5, 7 and the three large primes |
| Proposition 16.4.5: the model's law of a noisy circuit, summed over every combination of the Paulis of its noise gates, equals the statevector's law of that circuit | `test_laws_over_every_fault_set_match_the_statevector` | 2, 3, 5, 7 |
| Three CH checks with noise before and after each CH: every single fault and random sets of 2 and 3 | `test_ch_rounds_with_noise_between_have_the_statevector_law` | 2, 3, 5, 7 |
| Rounds of CH checks are linear in the rounds | `test_ch_rounds_are_linear_in_rounds` | 2, 3, 2147483629 |
| The closed forms of 16.4 and 16.5 | `test_hadamard_test_single_faults_in_closed_form`, `test_tpp_sandwich_single_faults_in_closed_form` | 2, 3, 5, 7 and the three large primes |
| Refusals that name a CH or a TPP, and the aligned circuits that are accepted | `test_a_t_before_a_ch_on_its_target_is_refused_naming_the_ch`, `test_a_tpp_that_does_not_commute_with_a_t_is_refused_naming_the_tpp`, `test_aligned_preps_and_ch_rounds_are_accepted` | 2, 3, 5 and large primes |
| xtim's exact laws against the statevector and against `sdim.magic` on the same circuits | `test_xtim_laws_match_the_statevector_at_q2`, `test_xtim_laws_match_sdim_magic_at_q2` | 2 |
| xtim's samples against the exact law, and sdim's samples against xtim's (chi-square at $10^{-6}$) | `test_xtim_samples_follow_the_exact_law_at_q2`, `test_sdim_samples_match_xtim_samples_at_q2` | 2 |
| The same with xtim run live, when `SDIM_XTIM_PYTHON` names its python | `test_xtim_live` | 2 |

The xtim data are in `tests/testdata/xtim/ch_tpp.json`, made by `make_ch_tpp.py` in the same directory with xtim 4.4.0: three rounds of H cultivation (the protocol of xtim's example `ch_cultivation`) at two noise strengths, two CH on one target with noise between them, `TPP` and `TPP_DAG` with negated factors, and TPP pairs around SPP pairs, one of them negated. xtim's law of a circuit is the sum over every set of xdem lines of its probability times `XdemSampler.law` of that set.

#### 16.7 Tests of 16.1 to 16.3

| Formula | Test | Dimensions |
|---|---|---|
| The gate table, the forms of `add_gate`, circuit files, `str(Circuit)` | `tests/test_magic_gates.py`: `test_new_gates_come_after_t_inv_with_their_aliases`, `test_add_gate_forms`, `test_circuit_files_round_trip` | 2, 3, 5, 7 and the three large primes |
| The definitions of 16.2: `CS` is the controlled `P`, `CCZ` the cubic phase, `CH` the controlled power of a Clifford of order $q$ (the controlled Hadamard at $q = 2$, xtim's product), `TPP` and `SPP` on each eigenspace, `TPP` twice is Stim's `SPP` at $q = 2$ | `test_cs_is_the_controlled_p`, `test_ccz_is_the_cubic_phase`, `test_ch_is_the_controlled_power_of_a_clifford_of_order_q`, `test_rotations_about_a_pauli_product`, `test_qubit_rotations_follow_xtim_and_stim` | 2, 3, 5, 7 |
| The controlled Fourier gate is not in the third level (16.2, item 4) | `test_controlled_fourier_is_not_in_the_third_level` | 3, 5 |
| The matrices of `sdim.unitary` against the statevector oracle's own | the tests above and `test_cirq_export_matches_the_oracle` | 2, 3, 5, 7 |
| Propositions 16.3 and 16.4 as unitaries | `test_decompositions_are_the_gates` | 2, 3, 5, 7 |
| Propositions 16.3 and 16.4 on basis states with exact integer phases | `test_diagonal_decompositions_in_closed_form` | 2, 3, 5, 7 and the three large primes |
| Proposition 16.1: weights in the analysis, the text form qxdem v3, refused Clifford weights | `test_weights_of_the_axes_and_the_text_form`, `test_texts_without_weights_keep_their_version`, `test_a_clifford_weight_is_not_an_axis` | 3, 5, 7 and the large primes |
| Proposition 16.1 on the decomposed gates: the law of every fault against the statevector | `test_magic_laws_of_the_new_gates_match_the_statevector` | 3, 5, 7 |
| Proposition 16.1 on the decomposed gates against the sparse reference with weighted rotations: rows, gauge rows, phases, verdicts, noiseless values and laws | `test_diagonal_gates_match_the_sparse_reference` | 3, 5, 7 and the three large primes |
| The refusals of the stabilizer simulators and `sdim.dem` | `test_stabilizer_simulators_and_dems_refuse_the_new_gates` | 2, 3, 2147483629 |

### 17. Merging rotations about one axis

The theorem of section 8 needs the axes of all `T` and `T_INV` gates to commute. Some circuits fail this only because gates about one axis sit on both sides of a gate whose axis does not commute with theirs. In `T; H; T; T_INV` on one qudit the last two gates multiply to the identity, and the circuit is $T$ followed by $H$. xtim accepts such circuits after its static fixed-axis merge (point 4 of the contract in `docs/twirl_record_sampler.md`, and `TermResidual::merge_` in `cpp/src/term_residual.cpp` of [2]). This section gives the qudit version of that rule, proves that it is exact for every fault set, and says how the sweep finds it. `sdim/_magic_merge.py` implements it.

We write $w_g$ for the weight of gate $g$, which applies $T^{w_g}$. For `T` and `T_INV` the weight is $\sigma_g$. Weights are taken mod the order of $T$: mod $q$ for $q \ge 5$, mod 9 at $q = 3$ and mod 8 at $q = 2$.

#### 17.1 Folding with faults

Equation (2.1) moves every T gate to the end of the circuit. We move the faults with them. Take a circuit in the normal form of section 1.4 with a set of Pauli faults, and write its operations in time order as $O_1, \dots, O_L$, the faults among them. Let $K_t$ be the product of the Clifford gates among $O_{t+1}, \dots, O_L$ and $K = K_0$. For a T gate or a fault $O_t$ let $\hat O_t = K_tO_tK_t^\dagger$. Then

$$O_L\cdots O_1 = \Big(\prod_{t}^{\leftarrow}\hat O_t\Big)\,K, \tag{17.1}$$

where the product runs over the T gates and the faults, the latest on the left.

Proof. By induction on the number of T gates and faults. Let $O_t$ be the last of them. The operations after it are Clifford gates with product $K_t$, so $O_L\cdots O_1 = K_tO_t\,O_{t-1}\cdots O_1 = \hat O_t\,K_tO_{t-1}\cdots O_1$. The circuit $O_1, \dots, O_{t-1}$ followed by the Clifford gate $K_t$ has one T gate or fault less, and its products of later Clifford gates are the $K_s$ of the original circuit for every $s < t$.

For a gate $g$ on qudit $\nu_g$ this gives $\hat O_g = T_{Q_g}^{w_g}$ with the axis $Q_g$ of section 2, and for a fault $\hat O_t = \omega^{c}W(p)$ with its pushed label $p$ of section 3.3.

#### 17.2 Runs and their Clifford gates

Two gates $g < h$ are linked when the following hold:

1. $v_h = a\,v_g$ for some $a \ne 0$ in $\mathbb{Z}_q$: the axes are powers of one Pauli up to a phase, $Q_h = \omega^{c}Q_g^{a}$ (section 1.3: $\widehat W(av) = \widehat W(v)^a$). At $q = 2$, $a = 1$.
2. $[v_k, v_g] = 0$ for every gate $k$ with $g < k < h$.
3. $[v_g, p] = 0$ for every fault $p$ that a noise gate between $g$ and $h$ applies with a non-zero probability.

Take the gates whose labels are multiples of one label $v$, in circuit order. A run is a maximal sequence $g_1 < \dots < g_m$ of consecutive gates among them in which every pair $(g_i, g_{i+1})$ is linked. We define $a_i$ and $c_i$ by $Q_{g_i} = \omega^{c_i}Q_{g_1}^{a_i}$, so $a_1 = 1$ and $c_1 = 0$, and the diagonal of the run

$$D(k) = \prod_{i=1}^m t(a_ik + c_i)^{w_{g_i}}, \qquad k \in \mathbb{Z}_q. \tag{17.2}$$

Proposition 17.1. The rotations of a run multiply to the function $D$ of the axis of its first gate:

$$\prod_{i=1}^m T_{Q_{g_i}}^{w_{g_i}} = \sum_j D(j)\,\Pi^{Q}_j, \qquad Q = Q_{g_1}.$$

Proof. $\omega^cQ^a$ has the eigenvalue $\omega^{ak + c}$ on the range of $\Pi^Q_k$, so $T_{\omega^cQ^a} = \sum_k t(ak + c)\Pi^Q_k$. All factors are functions of $Q$, so they commute. So a gate about $Q^a$ is a rotation about $Q$ of weight $w a^3$, up to a Clifford gate about $Q$, and gates about $Q$ and $Q^{-1}$ can cancel.

Proposition 17.2. Up to a global phase, $D$ is the diagonal of the Clifford gate $P^aZ^b$ exactly in the following cases, and $a$, $b$ are as given:

1. $q \ge 5$, $W = \sum_i w_{g_i}a_i^3 = 0 \pmod q$: $a = \sum_i w_{g_i}a_i^2c_i$ and $b = \frac12\big(\sum_i w_{g_i}a_ic_i^2 + a\big)$.
2. $q = 3$, $W = \sum_i w_{g_i}a_i^3 = 0 \pmod 3$ with the weights in $\mathbb{Z}_9$ and $a_i \in \{1, 2\}$ as integers: with $s = W/3 \bmod 3$, $a = 2\sum_i w_{g_i}a_i^2c_i$ and $b = s + \sum_i w_{g_i}a_ic_i^2 + 2a$, all mod 3.
3. $q = 2$, $e = \sum_i w_{g_i}(1 - 2c_i)$ even, with the weights in $\mathbb{Z}_8$ and $c_i \in \{0, 1\}$: $a = e/2 \bmod 4$ and $b = 0$. Here $P = S = \mathrm{diag}(1, i)$.

Proof. A diagonal gate $D$ is a Clifford gate exactly when $DXD^\dagger = \mathrm{diag}\big(D(k+1)/D(k)\big)X$ is a Pauli up to a phase, that is when $D(k+1)/D(k) = e^{i\theta}\omega^{mk}$ for some $\theta$ and $m$. Then $D(k) = D(0)e^{i\theta k}\omega^{mk(k-1)/2}$. For odd $q$, $D(q) = D(0)$ gives $e^{iq\theta} = 1$, so $e^{i\theta} = \omega^n$ and $D$ is $P^mZ^n$ up to a phase. So $D$ is a Clifford gate exactly when $D(k)/D(0)$ is $\omega$ to a polynomial of degree at most 2 in $k$. For $q = 2$ the same argument gives $D$ as a power of $S$ up to a phase.

For $q \ge 5$, $t(k) = \omega^{k^3/6}$ and

$$\sum_i w_{g_i}\frac{(a_ik + c_i)^3}{6} = \frac{W}{6}k^3 + \frac{\sum_i w_{g_i}a_i^2c_i}{2}k^2 + \frac{\sum_i w_{g_i}a_ic_i^2}{2}k + \text{const}.$$

The functions $1, k, k^2, k^3$ on $\mathbb{Z}_q$ are linearly independent for $q \ge 5$, so $D$ is a Clifford gate exactly when $W = 0$. Then $P^aZ^b = \omega^{ak^2/2 + (b - a/2)k}$ matches the coefficients of $k^2$ and $k$ for the $a$ and $b$ of item 1.

For $q = 3$, $t(k) = \xi^{k^3}$ depends on $k$ mod 3 only, since $(k + 3m)^3 = k^3 \pmod 9$, and $(a_ik + c_i)^3 = a_i^3k^3 + 3a_i^2c_ik^2 + 3a_ic_i^2k + c_i^3$ holds in the integers. With $\xi^3 = \omega$,

$$D(k) = \xi^{Wk^3}\,\omega^{(\sum_i w_{g_i}a_i^2c_i)k^2 + (\sum_i w_{g_i}a_ic_i^2)k}\,\xi^{\sum_i w_{g_i}c_i^3}.$$

The first factor is the diagonal of $T^W$. $T^WXT^{-W} = \mathrm{diag}\big(\xi^{W(3k^2 + 3k + 1)}\big)X = \xi^W\mathrm{diag}\big(\omega^{W(k^2 + k)}\big)X$, which is a Pauli up to a phase exactly when $W = 0 \pmod 3$, since $k^2$ is not an affine function on $\mathbb{Z}_3$. The other factors are Clifford, so $D$ is a Clifford gate exactly when $W = 0 \pmod 3$. Then $\xi^{Wk^3} = \omega^{sk^3} = \omega^{sk}$, because $k^3 = k$ on $\mathbb{Z}_3$. With $1/2 = 2$ mod 3, $P^aZ^b = \omega^{2ak^2 + (b - 2a)k}$, which matches for the $a$ and $b$ of item 2.

For $q = 2$, $t(k) = \zeta^k$ with $\zeta = e^{i\pi/4}$ and $k \in \{0, 1\}$, and $(k + c) \bmod 2 = k + c - 2kc$. So $D(1)/D(0) = \zeta^e$, and $D$ is $\mathrm{diag}(1, \zeta^e) = S^{e/2}$ up to a phase exactly when $e$ is even.

At $q \ge 5$ with $c_i = 0$ for all $i$ the run is the identity, as $T^q = 1$. At $q = 3$ with $c_i = 0$ it is $Z^s$, as $T^3 = Z$. At $q = 2$ two gates with the same sign give $S$ and two with opposite signs give the identity, as in xtim.

The merge pass is as follows:

1. Compute the axes of the gates that are left.
2. If they commute pairwise, stop.
3. Find the runs. For every run whose diagonal is a Clifford gate (Proposition 17.2), replace its first gate by the gate $P^aZ^b$ on the qudit of that gate, and remove its other gates.
4. If step 3 replaced no run, stop. Otherwise return to step 1.

Sections 5 to 15 then run on the circuit that is left. `sdim.magic` runs the pass only when the axes of the gates as written do not commute, so every circuit that sections 5 to 15 accept as written keeps its model and its samples.

#### 17.3 Exactness

Theorem 17.3. Let $C'$ be the circuit after one execution of step 3 on a circuit $C$. For every set of faults that the noise gates of $C$ can apply, the noisy circuits $C$ and $C'$ are the same operator up to a global phase.

So the pass changes no law of any fault set. If the circuit $C^\ast$ that the pass leaves satisfies the conditions of section 8, the law of every fault set of $C$ is the law (6.1), (6.2) computed on $C^\ast$.

Proof. The noise gates of $C'$ are those of $C$, at the same places relative to the gates that are kept, so the fault sets of the two circuits are the same. Take one run $g_1 < \dots < g_m$, let $Q = Q_{g_1}$ with label $v$ and $\nu = \nu_{g_1}$, and write (17.1) for $C$. Every object $\hat O_t$ with $g_1 < t < g_m$ that does not belong to the run is a rotation $T^{w_k}_{Q_k}$ with $[v_k, v] = 0$ by condition 2 (the label of $g_i$ is $a_iv$, and $[v_k, a_iv] = a_i[v_k, v]$), or a Pauli $\omega^cW(p)$ with $[v, p] = 0$ by condition 3. Both commute with every function of $Q$: a Pauli that commutes with $Q$ commutes with its spectral projectors, and $T_{Q_k}$ is a function of $Q_k$, which commutes with $Q$. So we can move every $\hat O_{g_i}$ to the place of $\hat O_{g_1}$ without changing the product, and by Proposition 17.1 the run contributes $R = \sum_jD(j)\Pi^Q_j$ there.

Now write (17.1) for $C'$, where the gate $G = P^aZ^b$ on $\nu$ takes the place of $g_1$. For a place $t > g_1$ the Clifford gates after $t$ are those of $C$, so $\hat O'_t = \hat O_t$. For $t < g_1$ they include $G$, and $K'_t = K_{g_1}GK_{g_1}^\dagger\,K_t = \hat GK_t$ with $\hat G = K_{g_1}GK_{g_1}^\dagger$. Since $K_{g_1}Z_\nu K_{g_1}^\dagger = Q$, conjugation by $K_{g_1}$ maps the projector $\lvert k\rangle\langle k\rvert$ on qudit $\nu$ to $\Pi^Q_k$. By Proposition 17.2, $G = e^{i\phi}\sum_kD(k)\lvert k\rangle\langle k\rvert$, so $\hat G = e^{i\phi}R$. So $\hat O'_t = \hat G\hat O_t\hat G^\dagger$ for $t < g_1$, and $K' = \hat GK$. Inserting these into (17.1) gives

$$\Big(\prod_{t > g_1}^{\leftarrow}\hat O_t\Big)\Big(\prod_{t < g_1}^{\leftarrow}\hat G\hat O_t\hat G^\dagger\Big)\hat GK = \Big(\prod_{t > g_1}^{\leftarrow}\hat O_t\Big)\,\hat G\,\Big(\prod_{t < g_1}^{\leftarrow}\hat O_t\Big)K,$$

where the first product leaves out the gates of the run. Up to the phase $e^{i\phi}$ this is the product of $C$ with the run moved to the place of $g_1$.

Step 3 replaces several runs at once. We replace them one at a time, and each run stays a run of the circuit in which the earlier ones are replaced. Replacing a run $r$ conjugates the axes and the faults before its first gate by $\hat G$, a function of the axis $Q$ of $r$. A run $r'$ that lies wholly before that gate has all its axes conjugated by one Clifford gate $\hat G$. Conjugation maps $Q_{g_i} = \omega^{c_i}Q_{g_1}^{a_i}$ to the same relation between the conjugated axes, with the same $a_i$ and $c_i$, so the diagonal of $r'$ does not change, and it keeps commutation. A run $r'$ with gates on both sides of that gate has the first gate of $r$ between two of its gates, so its axis commutes with $Q$ by condition 2, and $\hat G$ changes neither its axes nor the objects between its gates that commute with it. A run that lies wholly after it is not changed. Removing gates only removes the constraints of condition 2.

#### 17.4 Faults before a run

xtim refuses some circuits that its merge rule accepts, because its gate-by-gate propagation table meets a fault before two gates merge (`twirl_class` `LAW_LIMITATION_PROPAGATION`). Theorem 17.3 covers these faults. A fault before the first gate of a run is an object $\hat O_t$ with $t < g_1$, and in $C'$ it meets the Clifford gate $G$, which maps it to another Pauli. So `sdim.magic` accepts these circuits with the exact law. `test_merged_circuits_match_the_statevector` checks every Pauli at every noise place before, between and after the runs of its circuits against the statevector at $q = 3, 5, 7$, with the noise gates that would keep two gates apart left out. One circuit of this kind that xtim refuses is a qudit in $T\lvert+\rangle$ checked in rounds, with the block `H; T; H_INV; H; T_INV; H_INV` on it at the start of each check and noise after the block (`checked_qudit` in the tests). xtim 4.4.0 refuses its qubit version as `LAW_LIMITATION_PROPAGATION` at 64 and 256 rounds. `test_a_circuit_that_xtim_refuses_as_propagation_limited_is_exact` checks its law for every Pauli at every noise place against the statevector at $q = 3, 5, 7$.

#### 17.5 Faults between the gates of a run

Condition 3 cannot be dropped. On the circuit `H; T; H; T; T_INV; H_INV; T_INV; H_INV; M` of section 15.3, a fault $X^aZ^b$ with $a \ne 0$ between the two middle gates gives a law that is not uniform on a coset. So a noise gate between two gates whose faults fail to commute with their axis keeps the two gates apart. A fault that commutes with the axis does not, for example a $Z$ fault on the qudit of two gates about a $Z$ axis.

If the pass then leaves axes that do not commute, and the same pass with condition 3 left out would leave axes that commute, the circuit is refused with `FAULT_BETWEEN_MERGED_GATES`, which names the two gates and the noise gate of the first such pair. This is xtim's `NONCOMMUTING_MAGIC`. Otherwise the refusal is `NONCOMMUTING_T_GATES`, xtim's `OUTSIDE_T_DEPTH_1`.

The faults of a noise gate are combinations of the unit faults that its channel uses (`sdim.dem._noise_probes`), and a fault fails to commute with an axis exactly when the same combination of the responses of its unit faults is not zero. A mechanism whose faults are all the elements of the group that its unit faults span is tested on its unit faults, since each unit fault is one of its faults. These are the channels `d`, `f` and `p` of `N1`, the depolarizing `N2`, and each subgroup mechanism into which a channel of class keys is split (`sdim.dem._class_split`), at every $q$. The split works per mechanism, not per class: the uniform channel $\{X^\ast, Z^\ast, X^\ast Z^\ast\}$ at $q = 2$ is one mechanism over the group of $X$ and $Z$, so it can fire $X$ and $Z$ although their product $Y$ commutes with an axis $Y$ (`test_a_class_key_mechanism_keeps_gates_apart_by_its_subgroup`, with an `N2` channel over $X_0$ and $X_1$ between two gates about $Z_0Z_1$). A table of Paulis (`pauli_probs`, `prob_dist`) is tested on each of its Paulis with a non-zero probability. A table with only $Y$ between two gates about a $Y$ axis keeps nothing apart, as in xtim's fixture `ch_pair_pc1_y_only` (`test_xtims_y_only_fixture_is_not_kept_apart`), and so does a two-qudit table whose Pauli commutes with the axis (`test_a_two_qudit_table_that_commutes_with_the_axis_keeps_nothing_apart`).

The refusal names a blocked pair that holds one of the two gates whose axes do not commute in the end, when there is one: a blocked pair of gates that commute with everything is not the reason for the refusal (`test_the_named_blocked_pair_is_the_one_that_matters`).

#### 17.6 Finding the runs in the sweep

Each round of the pass is one backward sweep of `_magic_kernel` with the axes as its only targets and no chains (section 5.1). It reads three things:

1. The label of each axis in the normal form. These are the components of its target at the start of every qudit and at every `RESET` (both components, those of an original qudit and those of the fresh qudit of the `RESET`), and at every record (the component on the fresh qudit, the gauge entry of event 1 of section 5.1, and the record read of section 18). Pulling a Pauli back to the start of the normal form is a bijection, and every qudit of the normal form starts at one of these events, so two labels are multiples of each other exactly when these rows are. The rows are scaled to a leading 1 and compared, and $a_i$ is the ratio of their leading entries. With the Weyl phases $p$ of the targets at the start, $Q_{g_i} = \omega^{p_i}\widehat W(a_iv) = \omega^{p_i - a_ip_1}Q_{g_1}^{a_i}$, so $c_i = p_i - a_ip_1$, because each step of the table of section 5.1 changes the Weyl phase by an amount that depends only on the label. `test_a_record_or_reset_between_gates_keeps_them_apart` checks that the entries at records and at `RESET`s are needed.
2. The axes that fail to commute with each gate. The probe of the $Z$ map right after gate $g$, the probe of $\mathrm{img}_g$ in section 5.1, holds the later axes with an $X$ component on $\nu_g$.
3. The faults that fail to commute with each axis, from the unit-fault probes of event 3 of section 5.1 at every noise gate with a non-zero probability.

At $q = 2$ the round is a sweep of the qubit kernel of section 19, whose labels are lifted to $\mathbb{Z}_4$. The rows read mod 2 give the labels up to sign. The sweep gives each target as $i^{p}X^xZ^z$ on the prepared qubits, with $p$ mod 4, so two axes with the same label mod 2, which are Hermitian, have phases that differ by 0 or 2, and half the difference is the sign between them. On the circuits of the tests this agrees with the phase of their product swept as one target (the query sweep of section 19) on every run. Equal rows are found by a hash of each row and a check entry by entry. For each gate $h$, the latest gate before it that fails to commute with it and the latest noise gate before it whose fault fails to commute with it give conditions 2 and 3 for the pair of $h$ and the gate before it with the same label.

Cost. A round costs one sweep without chains, $O(G + P_{\mathrm{ax}})$ as in section 11, and a sort of the entries of the axes at the gauge events. Four things keep the rounds cheap without changing what a round reads, as follows:

1. The sweep as written ends at its first clash. The kernel takes a number of check probes and a bound on the targets, and it stops right after it reads a check probe that holds a target at or above the bound. The probes of $\mathrm{img}_g$ are the checks and the first axis target is the bound, so the sweep that finds a clash costs the part of the circuit after the clash. The retry with merging starts from the op list of that sweep.
2. A round first reads the anticommuting axes of its gates alone, with the same stop. A round whose axes commute ends the pass and costs this one sweep.
3. Of the axes that fail to commute with an axis $h$ and of the faults that fail to commute with it, a round uses the latest. The probes of $\mathrm{img}_g$ form one probe class, and the unit-fault probes of the mechanisms that are tested on their unit faults form another. A probe of a class stores a target only at the $D$ largest ops at which probes of its class hold it, with every probe at such an op ($D = 32$). The output of a round is then $O(D)$ per axis for these probes, where it held every anticommuting pair before.
4. A T gate of the sweep only starts the target of its own axis (section 5.1). A round whose runs all fold to the identity removes their gates and adds no Clifford gate, so every other axis keeps its label, its phase, the axes that fail to commute with it and the faults that fail to commute with it. Only the op positions move. The next round is then this round restricted to the gates that are left, with the positions renumbered, when two conditions hold. First, an axis whose stored anticommuting axes are all removed has fewer than $D$ of them, so it has no others. Second, no two fault positions come together, since the noise gate that a round names for a tie between faults at one position depends on their order. Otherwise the next round is a sweep. `test_a_round_read_from_the_round_before_is_the_round_of_a_sweep` checks that the rounds read this way are the rounds of the sweeps.

Every round that changes the circuit removes at least two gates, so there are at most $N/2$ rounds, and the circuits of the tests need one or two sweeps. The sweep without chains is quadratic in the rounds when the axes of a long-lived qudit cross many rounds (section 11, remark 3), and so is the model of the merged circuit. On `checked_qudit` the model with the merge costs 1.5 to 2.1 times the model of the same circuit without the blocks, at 256 to 1024 rounds and at $q = 2$, $q = 3$ and $q = 2147483629$ (0.37 s, 0.45 s and 0.51 s at 1024 rounds). Before points 1 to 4 it cost 3.5 to 4 times as much. The model of the merged circuit is in the chain form of section 15. The number of rounds is the depth to which runs nest. In $(T\,H)^k(H^{-1}\,T^{-1})^k$ on one qudit each round removes the innermost pair, so there are $k$ rounds. All but about $k/(D-1)$ of them are read from the round before at a cost linear in the number of axes, so the pass is still quadratic in $k$ but with a small constant (0.02 s, 0.06 s and 0.15 s at $k = 100, 200, 400$, where a sweep per round took 0.04 s, 0.17 s and 0.77 s). The pass runs only for circuits whose axes do not commute as written. Nothing depends on $q$. Weights and phases are residues, and Proposition 17.2 is a closed form with one modular inverse of 2.

#### 17.7 The rule at q = 2 and xtim's rule

At $q = 2$ two gates with the same sign have $e = 2$ and give $S$, and two with opposite signs have $e = 0$ and cancel. This is xtim's rule: same unsigned axis, nothing between them that anticommutes with it, no fault between them that flips the later one, equal signs fold into $S$, opposite signs cancel. xtim merges pairs, folds each $S$ at the earlier gate and recomputes the axes after each fold. The pass above merges whole runs and replaces only runs whose product is a Clifford gate. Both are exact by Theorem 17.3, so they give the same law whenever both accept. They also accept the same circuits. A run whose product is not a Clifford gate leaves a rotation about its axis in both, and no later merge removes it, since every gate that could link to it belongs to the run. A gate whose axis fails to commute with that axis then keeps the circuit refused in both. The Clifford gate that xtim folds from part of such a run is a function of its axis, so it changes no other axis that commutes with it. `test_merge_verdicts_agree_with_xtim_at_q2` checks the verdicts of both rules on 200 small qubit circuits, 4 of them refused by xtim as `LAW_LIMITATION_PROPAGATION` and accepted by sdim, 5 refused as `NONCOMMUTING_MAGIC` and 33 as `OUTSIDE_T_DEPTH_1`, and they agree on every one.

#### 17.8 Tests

| What | Test | Dimensions |
|---|---|---|
| Proposition 17.2 against the dense product of the gates, every run of up to three gates and every phase | `test_fold_is_the_product_of_the_gates` | 2, 3, 5, 7 |
| The closed form of Proposition 17.2 | `test_fold_closed_form_at_large_q` | the three large primes |
| Theorem 17.3: verdicts, values and the law of every Pauli at every noise place, and random sets of 2 and 3, on accepted circuits with a random block $W W^{-1}$ inside, with the merge cascading from its middle | `test_merged_circuits_match_the_statevector` | 3, 5, 7 |
| The circuit of section 15.3 with noise everywhere but between the merged gates, with a $Z$-only channel between them, and refused with a depolarizing or $X$-only channel there | `test_the_section_15_circuit_is_accepted_without_a_fault_between` | 3, 5, 7 |
| A run whose axes differ by a phase, which leaves $P^aZ^b$ with $a \ne 0$ | `test_a_run_with_a_phase_leaves_a_diagonal_clifford` | 3, 5, 7 and the three large primes |
| $T^3 = Z$ at $q = 3$, refused at $q = 5$ | `test_three_t_gates_merge_into_z_at_q3` | 3, 5 |
| Gates about one axis on two qudits | `test_equal_axes_on_different_qudits_merge` | 3, 5, 7 |
| Gates about $Q$ and $Q^{-1}$ | `test_gates_about_q_and_its_inverse_merge` | 3, 5, 7 and the three large primes |
| Entries at records and `RESET`s in the labels | `test_a_record_or_reset_between_gates_keeps_them_apart` | 2, 3, 5, 7 |
| A table channel between two gates, both ways, against the statevector | `test_a_table_channel_is_tested_by_its_paulis` | 2, 3, 5, 7 |
| The blocked pair named in the refusal | `test_the_named_blocked_pair_is_the_one_that_matters` | 3, 5 |
| Mechanisms of class keys and two-qudit tables between two gates | `test_a_class_key_mechanism_keeps_gates_apart_by_its_subgroup`, `test_a_two_qudit_table_that_commutes_with_the_axis_keeps_nothing_apart` | 2, 3, 5, 7 |
| A circuit that xtim refuses as `LAW_LIMITATION_PROPAGATION`, and the size of its merged model | `test_a_circuit_that_xtim_refuses_as_propagation_limited_is_exact`, `test_merging_keeps_the_model_size_of_the_circuit_without_the_blocks` | 3, 5, 7, and 3 and 2147483629 |
| xtim's verdicts at $q = 2$ on 200 small circuits, by class, and live against xtim | `test_merge_verdicts_agree_with_xtim_at_q2`, `test_merge_verdicts_agree_with_live_xtim_at_q2` | 2 |
| The names of the rotations of a decomposed gate in refusals | `test_refusals_name_the_rotation_of_a_decomposed_gate` | 3, 5, 7 |
| Refusals after the merge, and circuits that commute as written are not merged | `test_noncommuting_after_merging_is_refused_by_name`, `test_accepted_circuits_are_not_merged` | 3, 5, 7 and the three large primes |

All tests are in `tests/test_magic_merge.py`.

### 18. Paulis controlled by measurement records

xtim reads Stim's feedback, `CX rec[-k] q`, `CY rec[-k] q` and `CZ rec[-k] q`, which apply a Pauli to qubit `q` when record `rec[-k]` is 1. This section gives the qudit version, shows that the sweep of section 5 follows it with one change, and shows that every result of sections 2 to 17 holds for circuits with feedback, also when the Pauli of a feedback reaches a T gate. `sdim/_magic_feedback.py` reads the gates, and `_magic_kernel` follows them.

#### 18.1 Definition

A record-controlled Pauli (the gate `FEEDBACK`, written `CNOT rec[k] q`, `CNOT_INV`, `CZ`, `CZ_INV` or `CY`) has a label $u = (x, z) \in \mathbb{Z}_q^2$ on one qudit $\nu$: $(1, 0)$ for `CNOT`, $(-1, 0)$ for `CNOT_INV`, $(0, 1)$ for `CZ`, $(0, -1)$ for `CZ_INV` and $(1, 1)$ for `CY` (`sdim.gatedata.feedback_label`). When record $r$ has the value $m \in \mathbb{Z}_q$, it applies $\widehat W(m u)$ to $\nu$, the Weyl operator of section 1.3: $X^m$, $X^{-m}$, $Z^m$, $Z^{-m}$, and $\widehat W(m, m)$, which is $X^mZ^m$ up to a phase that depends on $m$ only.

At $q = 2$, $m \in \{0, 1\}$, and the gates apply $X$, $Z$ and $iXZ = Y$ when the record is 1. These are Stim's `CX`, `CZ` and `CY` with a record as control, as xtim reads them. At odd $q$ the definition is the natural one for two reasons. A record is an element of $\mathbb{Z}_q$, and $m \mapsto \widehat W(mu)$ is a group homomorphism of $\mathbb{Z}_q$, $\widehat W(mu)\widehat W(m'u) = \widehat W((m + m')u)$ (section 1.3), so two feedbacks from records $m$ and $m'$ apply the feedback of $m + m'$, with no phase that depends on the records. And `CNOT rec[k] q` is the classical control of sdim's `CNOT`, whose coherent form takes $\lvert m\rangle\lvert j\rangle$ to $\lvert m\rangle\lvert j + m\rangle$.

#### 18.2 The normal form

In the normal form of section 1.4 record $r$ is a fresh qudit $f_r$, created in $\lvert 0\rangle$, set by a `CNOT` from the measured qudit at the measurement, and measured in its computational basis at the end. We replace each feedback by the coherent gate

$$C_u(f_r, \nu) = \sum_{m}\lvert m\rangle\langle m\rvert_{f_r}\otimes\widehat W(mu)_\nu. \tag{18.1}$$

Proposition 18.1. For every set of Pauli faults, the circuit with feedback and the circuit with the gates (18.1) give the same joint law of all records.

Proof. The qudit $f_r$ is acted on only by the `CNOT` that creates its value, by gates (18.1), which are diagonal on $f_r$, and by its final measurement. Faults act on the qudits of the circuit, never on $f_r$. So the measurement of $f_r$ commutes with every operation after the `CNOT`, and we can move it to right after the `CNOT`. Then $f_r$ is in the state $\lvert m\rangle$ with $m$ the record, and (18.1) applies $\widehat W(mu)$ to $\nu$. This is the feedback.

$C_u$ is a Clifford gate. With $\widehat W(mu) = \omega^{m^2xz/2}X^{mx}Z^{mz}$,

$$C_u(f_r, \nu) = D_{f_r}\;\mathrm{CNOT}(f_r, \nu)^x\;\mathrm{CZ}(f_r, \nu)^z, \qquad D = \sum_m\omega^{m^2xz/2}\lvert m\rangle\langle m\rvert,$$

and $D$ is the Clifford gate $S_Z(xz)$ of section 2 on $f_r$. At $q = 2$, $D = \mathrm{diag}(1, i)$ for `CY` and the identity otherwise.

#### 18.3 The sweep

The sweep follows the targets backward through (18.1) as follows.

Proposition 18.2. Let a target have the components $(x_\nu, z_\nu)$ on $\nu$ and no $X$ component on $f_r$ right after a gate (18.1). Right before it the target has the same components on every qudit but $f_r$, the same phase, no $X$ component on $f_r$, and its $Z$ component on $f_r$ has grown by $x z_\nu - z x_\nu$.

Proof. By the table of section 5.1, backward through $\mathrm{CNOT}(f_r, \nu)$ the component $z_{f_r}$ gains $z_\nu$ and $x_\nu$ loses $x_{f_r} = 0$, and backward through $\mathrm{CZ}(f_r, \nu)$ the component $z_{f_r}$ loses $x_\nu$ and $z_\nu$ loses $x_{f_r} = 0$. Neither changes a Weyl phase (section 1.3). $D$ is diagonal on $f_r$, and conjugation by it changes a Pauli with no $X$ component on $f_r$ not at all. Targets start with no $X$ component on any $f_r$, since a detector is a product of $Z$ on records and an axis is a $Z$ on a qudit of the circuit, and the only gates on $f_r$ after its creation are diagonal, so this holds at every gate (18.1).

In the maps of `_magic_kernel` the $X$ map of $\nu$ holds $z_\nu$ and the $Z$ map holds $-x_\nu$, so the growth is $x$ times the $X$ map plus $z$ times the $Z$ map. The kernel keeps one map per record that some feedback reads, and adds these two terms to it at each feedback (ops `FEEDBACK_X` and `FEEDBACK_Z`, with powers $x$ and $z$). At the measurement of the record, the step backward through the `CNOT` that creates $f_r$ adds $z_{f_r}$ to the component $z$ of the measured qudit (event 1 of section 5.1, the `M` rule). This is how a detector that reads the record with coefficient $c$ gains $(0, c)$. So the sweep adds the map of the record to the targets that read the record, with the rule of `M` or `M_X`. Before the creation of $f_r$ the component $z_{f_r}$ acts on $\lvert 0\rangle$, and the sweep drops it, as it drops the $Z$ part of every target at a preparation (event 4).

So a feedback is a record relabel: it changes the coefficient with which each target reads the record, by the symplectic product of the target's component on $\nu$ with the label of the feedback. This holds for detectors and observables and for the axes of T gates alike.

#### 18.4 Feedback that reaches a T gate

xtim rewrites a feedback into a coherent gate before deferral when its Pauli reaches a non-Clifford gate (`cpp/src/coherentize_feedback.cpp` of [2]). In the normal form of 18.2 every feedback is coherent, so nothing more is needed. The axis of a T gate after a feedback on its qudit has a $Z$ component on $f_r$ and reads the record, by Proposition 18.2. Every result of sections 2 to 17 is stated for a circuit of Clifford gates, T gates, measurements and resets in normal form, and the circuit with the gates (18.1) is such a circuit, with the records as fresh qudits measured at the end. The components on $f_r$ are $Z$ components, which commute with the $Z$ components of every other target and with every measurement of a record, so the commutation test, the determinism test and the law are those of sections 5 to 8 with the reads of Proposition 18.2. The merge of section 17 reads the components on $f_r$ as part of the label of an axis, at the measurement of the record.

At $q = 2$ the rules of 18.3 are the same, with $u \in \{(1, 0), (0, 1), (1, 1)\}$ and the labels lifted to $\mathbb{Z}_4$ (section 19). The map of a record collects the growth of Proposition 18.2 mod 4. At the `M` op of the record, a target whose read of the record is $c$ and whose value in the map is $z_{f_r}$ has the total read $c' = c + z_{f_r}$, adds $-c'x_\nu$ to its phase ($-c'z_\nu$ at `M_X`), with $x_\nu$ or $z_\nu$ its lifted component on the measured qubit before the step, and then gains $(0, c')$ ($(-c', 0)$ at `M_X`), and the map is cleared (section 19.13). This is the record rule of the qubit sweep with the total read in place of $c$: the phase $i^{-c'x_\nu}$ comes from the fresh qubit of the record in the normal form, as for a read by a detector. The diagonal $D$ on $f_r$ is again invisible, since targets have no $X$ component there.

#### 18.5 Cost

A feedback costs what a two-qudit gate costs: the entries of the maps of its qudit, merged into the map of its record. The map of a record lives from its last feedback back to its measurement. Nothing depends on $q$: the powers are residues, and no table is indexed by a record value.

`Program` and `sdim.dem` refuse `FEEDBACK` with a message that points to `sdim.magic`, which accepts a circuit with feedback and without T gates on the terms of section 8, with a model of plain shifts.

#### 18.6 Tests

| What | Test | Dimensions |
|---|---|---|
| The ops of each label, records by offset and by index, refused records | `test_read_and_splice` | 5 |
| Proposition 18.1 and 18.2: verdicts, noiseless values and the law of every Pauli at every noise place and of random pairs, against the statevector of the circuit, which runs the feedback, and of its coherent version (18.1), on an active reset by feedback whose Pauli reaches a T gate and a feedback between two merged gates, and on the teleportation of $T\lvert+\rangle$ with $X$ and $Z$ feedback that reaches a `T_INV` | `test_feedback_laws_match_the_coherent_circuit` | 2, 3, 5, 7 |
| The analysis and the fault table of a circuit with feedback equal those of its coherent version | `test_feedback_equals_the_coherent_circuit_in_the_sweep` | 2, 3, 5, 7 and the three large primes |
| The corrections of the teleportation | `test_teleport_corrections` | 2, 3, 5, 7 |

All tests are in `tests/test_magic_feedback.py`.

### 19. q = 2

This section gives the qubit version of sections 3 to 7, 14 and 15, with proofs, and shows where it agrees with the qubit model of I. H. Kim as xtim implements it (`docs/xdem.md`, sections 1 to 4, of [2]). The T gate is xtim's gate. Three things change at $q = 2$:

1. $1/2$ does not exist mod 2, so the Weyl form of section 1.3 is not available. We lift labels to $\mathbb{Z}_4$ and count phases in units of $i$ (section 19.1).
2. An X part of a fault negates the later rotations about the axes it does not commute with, as in the paper. The exponents of the rotations live in $\mathbb{Z}_4$ (section 19.3).
3. Commuting Paulis multiply with a sign that depends on the pair. So a sign for each axis that makes every product of axes come out right is a global choice, not a phase that each axis carries (section 19.4).

The law of a fault set is still uniform on a coset. Its offset is no longer a closed form: it needs a small elimination over the odd rotations of the fault set (section 19.5). Everything in this section is checked against a dense statevector at $q = 2$ by the reference code `tests/_magic_qubit.py` (section 19.12).

#### 19.1 Gates and labels

At $q = 2$ sdim's gates are the usual qubit gates: $X$, $Z$, $H$, $P = S = \mathrm{diag}(1, i)$, CNOT and CZ. `M` measures $Z$ and `M_X` measures $X^{-1} = X$. Let $\zeta = e^{i\pi/4}$. The T gate with weight $w \in \mathbb{Z}_8$ is

$$T^w = \mathrm{diag}(1, \zeta^w).$$

`T` has weight 1 and `T_INV` has weight $-1 = 7$. A gate of even weight is a Clifford gate ($T^2 = S$, $T^4 = Z$), and we allow every weight, because gates built from several T rotations about one axis add their weights. The axis $Q_g$ of gate $g$ is defined as in section 2.

For $x, z \in \mathbb{Z}_4^n$ we define

$$W(x, z) = i^{x\cdot z}\,X^{x}Z^{z},$$

where $x \cdot z$ is taken over the integers and $X^x$ means $X^{x \bmod 2}$. With the integer symplectic form $[u, v] = z_u\cdot x_v - x_u\cdot z_v$ the following hold:

$$W(u)\,W(v) = i^{[u, v]}\,W(u + v), \qquad W(u + 4w) = W(u), \qquad W(u + 2w) = (-1)^{[w, u]}\,W(u). \tag{19.1}$$

Every $W(u)$ is Hermitian with $W(u)^2 = 1$, and $W(u)^e = W(eu)$.

Proof. $X^aZ^b\,X^cZ^d = (-1)^{bc}X^{a+c}Z^{b+d}$ for integers $a, b, c, d$. So $W(u)W(v) = i^{\,x_u\cdot z_u + x_v\cdot z_v + 2z_u\cdot x_v - (x_u + x_v)\cdot(z_u + z_v)}\,W(u + v) = i^{\,z_u\cdot x_v - x_u\cdot z_v}\,W(u+v)$. The other two identities follow from $i^{(x + 2a)\cdot(z + 2b)} = i^{x\cdot z}(-1)^{b\cdot x + a\cdot z}$. Hermiticity follows from $W(u)^{\dagger} = i^{-x\cdot z}Z^{z}X^{x} = i^{-x\cdot z}(-1)^{x\cdot z}X^xZ^z = W(u)$.

Two Paulis $W(u)$ and $W(v)$ commute exactly when $[u, v]$ is even, and then $W(u)W(v) = (-1)^{[u, v]/2}\,W(u + v)$. At odd $q$ commuting Weyl operators multiply without a phase (section 1.3). At $q = 2$ they multiply with the sign $(-1)^{[u,v]/2}$, and this sign is the source of the third difference above.

#### 19.2 The backward sweep

The sweep of section 5.1 runs on labels in $\mathbb{Z}_4$ and phases $c \in \mathbb{Z}_4$, an operator being $i^{c}\,W(x, z)$. The rules are as follows (right-hand sides use the values before the step):

| Step backward through | Update of $(x, z)$ on its qubits | Update of $c$ |
|---|---|---|
| `H`, `H_INV` | $(x, z) \to (z, -x)$ | none |
| `P` | $z \to z - x$ | none |
| `P_INV` | $z \to z + x$ | none |
| `X`, `X_INV` | none | $c \to c + 2z$ |
| `Z`, `Z_INV` | none | $c \to c + 2x$ |
| `CNOT` $(c, t)$, `CNOT_INV` | $x_t \to x_t - x_c,\ z_c \to z_c + z_t$ | none |
| `CZ` $(c, t)$, `CZ_INV` | $z_t \to z_t - x_c,\ z_c \to z_c - x_t$ | none |
| `SWAP` | exchange | none |

Each rule gives $U^{\dagger}\,i^{c}W(u)\,U$ exactly, not only up to a sign. Proof. $H^{\dagger}W(x, z)H = i^{xz}Z^xX^z = i^{-xz}X^zZ^{-x} = W(z, -x)$. $S^{\dagger}XS = -iXZ = W(1, -1)$, so $S^{\dagger}W(x, z)S = i^{xz}W(1,-1)^xW(0, z) = i^{xz}\,i^{-xz}\,W(x, z - x)$ by (19.1). $X^{\dagger}W(u)X = (-1)^{z}W(u)$ and $Z^{\dagger}W(u)Z = (-1)^xW(u)$. For CNOT, $X_c \to X_cX_t^{-1}$ and $Z_t \to Z_cZ_t$, and reordering $X_c^{x_c}X_t^{-x_c}Z_c^{z_c}X_t^{x_t}Z_c^{z_t}Z_t^{z_t}$ needs no exchange of an $X$ and a $Z$ on one qubit, so the phase $i^{x\cdot z}$ of the old label equals the phase of the new label, $i^{x_c(z_c + z_t) + (x_t - x_c)z_t}$. For CZ, $X_c \to X_cZ_t^{-1}$ and $X_t \to Z_c^{-1}X_t$, the reordering gives $(-1)^{x_cx_t}$, and the new label has the phase $i^{x\cdot z - 2x_cx_t}$, so the two signs cancel. The inverse gates are the same operators at $q = 2$. Their labels from the odd-$q$ rules differ from these by $2w$ with $[w, u]$ even, so by (19.1) they give the same operator. $\square$

The rules for the gate updates of $(x, z)$ are those of section 5.1, read mod 4. Only the phase rules change: `P` changes no phase, and a Pauli gate changes it by twice its symplectic product. The events of the sweep change as follows.

1. Record. In the normal form an `M` of qubit $\nu$ is a CNOT from $\nu$ to a fresh qubit $f$, measured at the end. A target that reads the record holds $Z_f$ there. Going backward through the CNOT, it gains $(0, 1)$ on $\nu$ and holds $(-x_\nu, 1)$ on $f$, and at the preparation of $f$ (item 4) it adds $-x_\nu$ to its phase. So: every operator whose X part on $\nu$ is odd writes the gauge entry 1, and a target that reads the record adds $-x_\nu$ to its phase and $(0, 1)$ to its component on $\nu$. For `M_X` the entry is read from $z_\nu$, the phase change is $-z_\nu$ and the component gains $(-1, 0)$. Here $(x_\nu, z_\nu)$ is the component before the update, lifted to $\mathbb{Z}_4$.
2. Gate $g$ on qubit $\nu$. $\mathrm{img}_{gj}$ is the X part of target $j$ on $\nu$, mod 2. Rotations commute unless a later axis has an odd X part on $\nu$. Axis $g$ starts as $(0, 1)$ on $\nu$ with phase 0.
3. Noise. The unit X fault reads the Z parts mod 2 and the unit Z fault the X parts mod 2, as in section 5.1.
4. Preparation of $\nu$ (a `RESET` or the start of the circuit). The operator is $i^{c}\,W_\nu(x, z) \otimes W(\text{rest})$, and $W_\nu(x, z) = i^{xz}X^xZ^z$. So the operator writes $x \bmod 2$ to its gauge row and $z \bmod 2$ to its Z row, adds $xz$ to its phase, and drops the component.

At the end of the sweep every target $t$ is

$$B_t = C^{\dagger}O_tC = i^{\mu_t}\,X^{\kappa_t}Z^{\hat z_t} \tag{19.2}$$

on the prepared qubits of the normal form, with bits $\kappa_t$ (the gauge row of section 5) and $\hat z_t$ (the Z row), and a phase $\mu_t \in \mathbb{Z}_4$. For a detector of a Clifford circuit with $\zeta_j = 0$, the noiseless value is $\mu_j/2$: $B_j$ acts on $\lvert 0\rangle$ as $i^{\mu_j}$. The compression of section 5.5 is the same over $\mathbb{F}_2$, and it is exact for the same three reasons, where reason 2 needs (D1), as section 19.6 says. On a column that is the sum of kept columns $l$, the half sum $\frac12\sum_g w_g\kappa_g$ of (D2) differs from the sum of its values on those columns by the cross terms $\sum_g\kappa_{gl}\kappa_{gl'}$ for $l < l'$, the sums running over the odd axes of the detector, and these are off-diagonal entries of (D1).

#### 19.3 One fault and the composite

For a Pauli $Q$ and $e \in \mathbb{Z}_4$ we define $S_Q(e) = \sum_j i^{ej}\,\Pi^Q_j$, with $j \in \{0, 1\}$ and $Q = (-1)^j$ on $\Pi^Q_j$. Then $S_Q(e)S_Q(e') = S_Q(e + e')$, $S_Q(2) = Q$ and $S_Z(e) = S^e$. The single gate identity is

$$T^{w}XT^{-w} = \zeta^{w}\,X\,S_Z(-w). \tag{19.3}$$

Proof. $T^wXT^{-w}$ maps $\lvert 0\rangle$ to $\zeta^w\lvert 1\rangle$ and $\lvert 1\rangle$ to $\zeta^{-w}\lvert 0\rangle$, so it is $X\,\mathrm{diag}(\zeta^w, \zeta^{-w}) = \zeta^wX\,\mathrm{diag}(1, i^{-w})$. $\square$

The rotation that a fault leaves has the exponent $-w$, an element of $\mathbb{Z}_4$, and no Pauli is left beside it: the role of the Pauli $Q^{E\tau/2}$ of section 3 is played by the odd exponents of $S_Q$. For $a = [v, p] \bmod 2$, the shift of the axis $Q = \pm W(v)$ by $p$,

$$W(p)^{\dagger}\,S_Q(e)\,W(p) = i^{ea}\,S_Q\big((-1)^a e\big). \tag{19.4}$$

Proof. $W(p)^{\dagger}\Pi^Q_jW(p) = \Pi^Q_{j+a}$, and $\sum_j i^{ej}\Pi_{j+1} = i^{e}\sum_k i^{-ek}\Pi_k$. $\square$

So, as in section 3.3, a fault with pushed label $p$ and shift row $\tau$ (over the gates after it, each $\tau_g \in \{0, 1\}$) leaves the error $W(p)\prod_g S_{Q_g}(-w_g\tau_g)$, the rotations first.

Composite. Let faults $i = 1, \dots, k$ fire, with totals $F = \sum_i f_i$ and $T_g = \sum_i\tau_{ig}$ (mod 2). Then

$$E_k\cdots E_1 \;\propto\; W(P)\prod_g S_{Q_g}(\eta_g), \qquad \eta_g = -w_g\,(T_g \bmod 2) \bmod 4, \qquad P = \sum_ip_i. \tag{19.5}$$

Proof. Take the faults in circuit order and move the rotation of fault $i$ to the right past $W(p_{i'})$ for $i' < i$. By (19.4) every earlier fault whose shift of axis $g$ is 1 negates the exponent of $g$, and the factors $i^{ea}$ are scalars. The shift of axis $g$ by $p_{i'}$ is $\tau_{i'g}$, because gate $g$ comes after fault $i$ and so after fault $i'$. So $\eta_g = \sum_i(-1)^{\sum_{i' < i}\tau_{i'g}}(-w_g\tau_{ig})$. Each $\tau_{ig}$ is 0 or 1, so the non-zero terms are $-w_g, +w_g, -w_g, \dots$ in turn, and their sum is $-w_g$ if their number is odd and 0 if it is even. $\square$

The composite depends on $(F, T \bmod 2)$ only, and the order of the faults drops out again. The reason differs from section 4. At odd $q$ an X part adds a Pauli and the cross terms are symmetric. At $q = 2$ an X part negates the later exponents, as in the paper, but all faults rotate axis $g$ by the same exponent $-w_g$, so the alternating sum depends only on how many there are. xtim composes $\eta_a = \sum_j(-1)^{\tau_{<j}(a)}E_{i_j,a}$ after it sorts the fired lines by time (`docs/xdem.md`, section 3). Where every line on an axis carries the same exponent up to its shift, as for the lines of a circuit, this is (19.5), and the sort is not needed. xtim writes a rotation as $e^{i\pi E\widehat Z/4} = \zeta^{E}S_{\widehat Z}(-E)$, so its exponent $E$ is our $-e$, and $E = w\tau$ for the lines of a circuit.

#### 19.4 Signs of the axes and Clifford values

Let $\lvert S\rangle = C\lvert 0\rangle$ be the state of the Clifford skeleton in the normal form. For a set $B$ of axes we write $Q^B = \prod_{g\in B}Q_g$ (the axes commute) and $\kappa_B = \sum_{g\in B}\kappa_g$. $Q^B$ commutes with every stabilizer generator of $\lvert S\rangle$ exactly when $\kappa_B = 0$, and then $Q^B = (-1)^{\sigma(B)}$ times a stabilizer. We call $\sigma(B) \in \mathbb{F}_2$ the sign of $B$. Let $N_\kappa = \{B : \kappa_B = 0\}$, a subspace of $\mathbb{F}_2^N$.

Proof of the first claim. By (19.2), $C^{\dagger}Q^BC$ is a product of the operators $B_g$ for $g \in B$, so it is $i^{s}X^{\kappa_B}Z^{y}$ for some phase $s$ and bits $y$. The stabilizer group of $\lvert 0\rangle$ is generated by the $Z_k$, and $X^{\kappa_B}Z^{y}$ commutes with every $Z_k$ exactly when $\kappa_B = 0$. Then $C^{\dagger}Q^BC = i^{s}Z^{y}$, and $s$ is even because $Q^B$ is Hermitian. So $C^{\dagger}Q^BC = \pm Z^{y}$, which is $\pm$ a stabilizer of $\lvert 0\rangle$, and conjugating by $C$ gives the claim. $\square$

$\sigma$ is linear on $N_\kappa$. Proof: $Q^BQ^{B'} = Q^{B + B'}$, since the axes commute and $Q_g^2 = 1$, and the product of two stabilizers is a stabilizer. $\square$

A sign function is a vector $b \in \mathbb{F}_2^N$ with $b\cdot B = \sigma(B)$ for every $B \in N_\kappa$. It exists, since a linear functional on a subspace extends. With a sign function, the gauge model of section 5.2 holds at $q = 2$: the joint law of the values of the axes, measured on $\lvert S\rangle$, is that of

$$j_g(u) = b_g + \kappa_g\cdot u, \qquad u \text{ uniform on } \mathbb{F}_2^{K}. \tag{19.6}$$

Proof. Both laws have the characteristic function $e \mapsto (-1)^{b\cdot e}\,[\kappa_e = 0]$: on the left it is $\langle S\rvert Q^e\lvert S\rangle$, on the right $(-1)^{b\cdot e}\,\mathbb{E}(-1)^{\kappa_e\cdot u}$. $\square$

Why the axes do not carry their signs. By (19.2) each axis is $B_g = i^{\mu_g}X^{\kappa_g}Z^{\hat z_g}$ at the start, and $B_g\lvert y\rangle = i^{\mu_g}(-1)^{\hat z_g\cdot y}\lvert y + \kappa_g\rangle$. So for $B = \{g_1, \dots, g_m\} \in N_\kappa$,

$$2\sigma(B) = \sum_{t}\mu_{g_t} + 2\sum_{s < t}\hat z_{g_t}\cdot\kappa_{g_s} \pmod 4. \tag{19.7}$$

The first sum is linear in $B$ only mod 4, $\mu_g$ is odd for an axis with an odd number of $Y$ components on the prepared qubits, and the second sum is quadratic in $B$. At odd $q$ the Weyl form makes both disappear and $b_g$ is the phase of one axis. At $q = 2$ a sign function needs global information, and section 19.10 shows that xtim builds it from the noiseless state.

The sign function of sdim. Take the axes in circuit order and eliminate their gauge rows. Axis $g$ is a pivot if $\kappa_g$ is not in the span of the earlier rows. Otherwise $\kappa_g = \kappa_{P_g}$ for a set $P_g$ of earlier pivots. We set

$$b_g = 0 \ \text{ on pivots}, \qquad b_g = \sigma(\{g\} \cup P_g) \ \text{ otherwise}. \tag{19.8}$$

This is a sign function. Proof: the sets $\{g\} \cup P_g$ of the non-pivots form a basis of $N_\kappa$, since each holds one non-pivot and the pivot rows are independent. $b$ agrees with $\sigma$ on this basis, and both are linear on $N_\kappa$. $\square$ This is xtim's rule for $\hat b$ ("0 on pivot axes and the stabilizer sign on non-pivot ones"). In chain form the rule is applied to the chain targets (section 19.8).

The query sweep. The sign $\sigma(\{g\}\cup P_g)$ is read by a second backward sweep with one target per non-pivot, the product $T = Q_gQ^{P_g}$. More generally, let $T = O_jQ^{E}$ for a detector $j$ (or none) and a set $E$ of axes. Going backward, at each record of $O_j$ and at each gate of $E$ the sweep multiplies $T$ on the right by the Pauli of that factor at that time: by (19.1), $i^{c}W(u)\,W(0, 1)_\nu = i^{c - x_\nu}W(u + (0, 1)_\nu)$, which is the phase rule of the record event. If $\kappa_T = \zeta_j + \kappa_E = 0$, the sweep ends with $i^{t}Z^{\hat z}$ on $\lvert 0\rangle$, and

$$O_jQ^E = i^{t}\times\text{a stabilizer of } \lvert S\rangle. \tag{19.9}$$

Proof. The factors are multiplied in decreasing order of the time at which they start, so the sweep builds the product of the factors in that order. A record that starts before gate $h$ commutes with $Q_h$, since the fresh qubit of the record is touched by nothing after its CNOT, so the axis of a later gate has no component on it. The records commute among themselves and so do the axes. So the product equals $O_jQ^E$. Every rule of the sweep is exact (section 19.2), and at each preparation the X part of $T$ is even because $T$ commutes with the generator there. $\square$

The query sweep costs what the first sweep costs, per (query, gate) pair that meets, and it needs no tableau. A noiseless reference shot of the skeleton with every T gate replaced by a virtual $Z$ measurement would also give a sign function, but it costs a tableau run (quadratic in the qubits per measurement), and it does not give the values $c'_j$ below: a detector that does not commute with a measured axis becomes random in that shot.

Clifford values. For a detector $j$ with $\zeta_j$ in the span of the gauge rows, take any set $E$ of axes with $\kappa_E = \zeta_j$ and write $O_jQ^E = i^{t_E}\times$ a stabilizer. We define

$$c'_j = t_E + 2\,b\cdot E \pmod 4. \tag{19.10}$$

$c'_j$ does not depend on $E$. Proof: another choice is $E + s$ with $s \in N_\kappa$, which multiplies $O_jQ^E$ by $Q^s = (-1)^{\sigma(s)}\times$ a stabilizer. So $t$ changes by $2\sigma(s)$ and $2\,b\cdot E$ by $2\,b\cdot s = 2\sigma(s)$. $\square$ $c'_j$ is a residue mod 4, not mod 2: $O_j$ can anticommute with $Q^E$, and then $O_jQ^E$ is $\pm i$ times a Hermitian stabilizer. sdim reduces $\zeta_j$ by the same pivots, so $b\cdot E = 0$ and $c'_j = t_E$ is read by the query sweep. When $\zeta_j = 0$, $E = \emptyset$ and $c'_j = \mu_j$ from the first sweep.

#### 19.5 The law

Let a fault set have the totals $(F, T)$ and the exponents $\eta$ of (19.5). Let

$$\mathrm{Od} = \{g : \eta_g \text{ odd},\ \mathrm{img}_g \ne 0\}, \qquad \eta_g = 1 + 2h_g \ (g \in \mathrm{Od}), \qquad L = \{s \subseteq \mathrm{Od} : \kappa_s = 0\}.$$

**Theorem 19.1.** For a circuit whose rotations commute and whose detectors are deterministic, the outcome $x$ (relative to the noiseless values) is uniform on $\text{offset} + \text{coins}$ with

$$\text{coins} = \mathrm{span}\Big\{\sum_{g\in\mathrm{Od}}\kappa_{gk}\,\mathrm{img}_g : k\Big\}, \tag{19.11}$$

$$\text{offset} = F + \sum_{\eta_g = 2}\mathrm{img}_g + \sum_{g\in\mathrm{Od}}(h_g + b_g + y_g)\,\mathrm{img}_g, \tag{19.12}$$

where $b$ is a sign function and $y \in \mathbb{F}_2^{\mathrm{Od}}$ is any vector with $y\cdot s = \lvert s\rvert/2 \bmod 2$ for every $s$ in the radical $\mathrm{rad}\,L = L \cap L^{\perp}$. Such a $y$ exists, and a sample is

$$x = \text{offset} + \sum_{g\in\mathrm{Od}}(\kappa_g\cdot u)\,\mathrm{img}_g, \qquad u \text{ uniform}. \tag{19.13}$$

Proof. As in section 6.5, $\mathbb{E}(-1)^{J\cdot x} = (-1)^{J\cdot r}\langle\Psi\rvert E^{\dagger}O^JE\lvert\Psi\rangle$ with $O^J = \prod_jO_j^{J_j}$. Let $A_J = \{g : J\cdot\mathrm{img}_g = 1\}$, the axes that $O^J$ does not commute with. By (19.4), $S_{Q}(-\eta)\,O^J = O^J\,i^{-\eta}S_Q(\eta)$ for $g \in A_J$, so

$$E^{\dagger}O^JE = (-1)^{[o_J, P]}\;O^J\prod_{g\in A_J}i^{-\eta_g}\,Q_g^{\eta_g}.$$

$O^J$ stabilizes $\lvert\Psi\rangle$ with the value $(-1)^{J\cdot r}$, and the axes commute with $R$, so with $B_J = A_J \cap \mathrm{Od}$ (axes with $\mathrm{img}_g = 0$ are never in $A_J$),

$$\mathbb{E}(-1)^{J\cdot x} = (-1)^{J\cdot F}\;i^{-\sum_{g\in A_J}\eta_g}\;\langle S\rvert Q^{B_J}\lvert S\rangle = \begin{cases}(-1)^{J\cdot F}\,i^{-\sum_{A_J}\eta_g}\,(-1)^{b\cdot B_J} & \text{if } \kappa_{B_J} = 0,\\ 0 & \text{otherwise.}\end{cases}$$

The set of $J$ of the first case is the annihilator of the span (19.11), since $\kappa_{B_J} = \sum_{g\in\mathrm{Od}}(J\cdot\mathrm{img}_g)\,\kappa_g$. It remains to show that on this set the exponent is $J\cdot\text{offset}$. Write $s(J) \in \mathbb{F}_2^{\mathrm{Od}}$ for the indicator of $B_J$.

1. Every $s \in L$ has $\sum_{g\in s}\mathrm{img}_g = 0$. Proof: $Q^s$ is $\pm$ a stabilizer of $\lvert S\rangle$ and a product of axes, so it commutes with $R$ and is $\pm$ a stabilizer of $\lvert\Psi\rangle$. So it commutes with every $O_j$.
2. $s(J) \in \mathrm{rad}\,L$ for every $J$ of the first case. Proof: $s(J) \in L$ by definition. For $s \in L$, $s\cdot s(J) = J\cdot\sum_{g\in s}\mathrm{img}_g = 0$ by item 1.
3. $\mathrm{rad}\,L$ is self-orthogonal and each of its vectors has even weight ($\lvert s\rvert \equiv s\cdot s = 0$). So $s \mapsto \lvert s\rvert/2 \bmod 2$ is linear on it: $\lvert s + s'\rvert/2 = \lvert s\rvert/2 + \lvert s'\rvert/2 - \lvert s\cap s'\rvert$. Hence a $y$ with $y\cdot s = \lvert s\rvert/2$ on $\mathrm{rad}\,L$ exists.
4. The terms with $\eta_g = 2$ give $i^{-2} = -1$ for each $g \in A_J$, which is $J\cdot\mathrm{img}_g$. On $B_J$, $\sum\eta_g = \lvert B_J\rvert + 2h\cdot s(J)$ with $\lvert B_J\rvert$ even by item 2, so $i^{-\sum_{B_J}\eta_g} = (-1)^{\lvert B_J\rvert/2 + h\cdot s(J)} = (-1)^{(y + h)\cdot s(J)}$.

Together the exponent is $J\cdot F + \sum_{\eta_g = 2}J\cdot\mathrm{img}_g + (h + b + y)\cdot s(J) = J\cdot\text{offset}$. A law with this characteristic function is uniform on $\text{offset} + \text{coins}$, and (19.13) is uniform there because $u \mapsto \sum_g(\kappa_g\cdot u)\mathrm{img}_g$ is linear onto the coins. $\square$

The vector $y$ comes from three small eliminations over $\mathrm{Od}$: a basis of $L$ from the rows $\kappa_g$, $g \in \mathrm{Od}$, tracking the combinations, then the radical of the Gram matrix of that basis, then a reduced basis of the radical. Each vector $s$ of the reduced basis with $\lvert s\rvert/2$ odd puts its pivot in $y$. A row $\kappa_g$ with a column that no other row of $\mathrm{Od}$ has is in no vector of $L$. Removing such rows until none is left decides most shots without an elimination: when all are removed, $L = 0$ and $y = 0$. Theorem 19.1 holds for any list of commuting rotations, so two odd rotations about one axis need not be merged first. Their pair $s$ lies in $L$ but not always in $\mathrm{rad}\,L$, and $y$ need not flip either of them.

Agreement with xtim. `docs/xdem.md`, section 3, states: $J$ is deterministic iff $\kappa_{B_J} = 0$, its value is $f\cdot J + (\sum_{a\in A_J}\eta_a)/2 + \hat b_{B_J}$, and the coins are the row space of $\sum_{a\in\mathrm{Od}}\kappa_a\mathrm{img}_a^{\mathsf T}$. These are the characteristic function above and (19.11). The value agrees with ours although xtim's $\eta$ is our $-\eta$, because $-N/2 \equiv N/2 \bmod 2$ for an even integer $N$. xtim computes the offset in graph-state form, by an elimination on the odd axes. We compute it from $y$.

#### 19.6 Determinism and noiseless values

For detector $j$ let $A_j$ be the axes with $\mathrm{img}_{gj} = 1$, $A_{\mathrm{odd}}$ those of odd weight and $A_2$ those with $w_g \equiv 2 \bmod 4$.

**Theorem 19.2.** Detector $j$ is deterministic without noise if and only if

$$\text{(D1)}\qquad \sum_{g\in A_{\mathrm{odd}}}\kappa_g\kappa_g^{\mathsf T} = 0 \quad\text{over } \mathbb{F}_2,$$

$$\text{(D2)}\qquad \zeta_j = \sum_{g\in A_2}\kappa_g + \sum_{g\in A_{\mathrm{odd}}}b_g\,\kappa_g + \frac12\sum_{g\in A_{\mathrm{odd}}}w_g\,\kappa_g \quad\text{over } \mathbb{F}_2,$$

where the last sum is taken over the integers, with $w_g = \pm 1$ for $w_g \equiv \pm1 \bmod 4$, and is even by (D1). So (D2) is linear in the rows $\kappa_g$ only once (D1) holds: the half of a sum over a part of $A_{\mathrm{odd}}$ need not be defined. sdim sums $w_g\kappa_g$ over the integers per (detector, gauge column) over all of $A_{\mathrm{odd}}$, checks that the sum is even, and halves it. Its noiseless value is then

$$r_j = \frac14\Big(2c'_j + \sum_{g\in A_j}w_g\,(2b_g - 1)\Big) \bmod 2, \tag{19.14}$$

with the sum taken mod 8. It is a multiple of 4 whenever (D1) and (D2) hold.

Proof. As in section 7, $R^{\dagger}O_jR = O_j\prod_{g\in A_j}\big(O_j^{\dagger}T_{Q_g}^{-w_g}O_jT_{Q_g}^{w_g}\big)$, and $O_j$ exchanges the eigenspaces of $Q_g$, so the factor is $(\Pi_1 + \zeta^{-w}\Pi_0)(\Pi_0 + \zeta^{w}\Pi_1) = \zeta^{-w_g}S_{Q_g}(w_g)$. If no set of axes completes $O_j$ to a stabilizer, then $\langle\Psi\rvert O_j\lvert\Psi\rangle = 0$, the outcome is random, and (D2) fails since its right side is in the span of the gauge rows. Otherwise take $E$ with $\kappa_E = \zeta_j$, so $O_j = i^{t_E}\,\text{stab}\;Q^E$. By (19.6), with $f$ the function of the axis values above,

$$\langle\Psi\rvert O_j\lvert\Psi\rangle = i^{t_E}\langle S\rvert Q^Ef(Q)\lvert S\rangle = \zeta^{-\sum_{A_j}w_g}\;\mathbb{E}_u\, i^{\,t_E + 2E\cdot j(u) + \sum_{A_j}w_gj_g(u)}.$$

Here $j_g(u) \in \{0, 1\}$ is the bit $b_g + \kappa_g\cdot u$. The outcome is deterministic exactly when the exponent $\Phi(u)$ is constant mod 4. For bits, $[a_0 \oplus \cdots \oplus a_m] \equiv \sum a_i + 2\sum_{i<i'}a_ia_{i'} \pmod 4$, so for odd $w_g$

$$w_g\,j_g(u) \equiv w_gb_g + \sum_k(w_g + 2b_g)\kappa_{gk}u_k + 2\sum_{k<l}\kappa_{gk}\kappa_{gl}u_ku_l \pmod 4,$$

for $w_g \equiv 2$ it is $2b_g + 2\kappa_g\cdot u$, and $2E\cdot j(u) \equiv 2b\cdot E + 2\zeta_j\cdot u$. A function $\sum_ka_ku_k + 2\sum_{k<l}B_{kl}u_ku_l$ on $\mathbb{F}_2^K$ is constant mod 4 exactly when every $a_k \equiv 0 \bmod 4$ and every $B_{kl} \equiv 0 \bmod 2$ (evaluate at $e_k$ and $e_k + e_l$). The coefficients $B_{kl}$ and $a_k \bmod 2$ give (D1), and $a_k/2 \bmod 2$ gives (D2). The constant is $\Phi(0) = t_E + 2b\cdot E + \sum_{A_j}w_gb_g = c'_j + \sum_{A_j}w_gb_g$, so $(-1)^{r_j} = \zeta^{2c'_j + \sum_{A_j}w_g(2b_g - 1)}$, which is (19.14). $\square$

Compared with section 7, (D1) and (D2) are the odd-$q$ conditions with $\lambda\sigma_gs_g$ replaced by $w_g$ and $s_g = 1$, the term $s_g/2$ becoming $\frac12\sum w_g\kappa_g$ over the integers. The value needs the weights mod 8 and $c'_j$ mod 4, which is where the phases mod 8 of $q = 2$ enter, as the phases mod 9 do at $q = 3$.

#### 19.7 A worked example

The circuit of section 10 at $q = 2$: `H 0`, `H 1`, `T 0` (gate 1), `T_INV 0` (gate 2), `CNOT 1 0`, `T 0` (gate 3), `M_X 1`, `T_INV 0` (gate 4), `M_X 0`, with the detectors $O_0 = X_1$ and $O_1 = X_0$. The axes are $Q_1 = Q_2 = Z_0Z_1$ and $Q_3 = Q_4 = Z_0$, with

$$\mathrm{img}_1 = \mathrm{img}_2 = (1, 1),\quad \mathrm{img}_3 = \mathrm{img}_4 = (0, 1),\quad \kappa_1 = \kappa_2 = (1, 0),\quad \kappa_3 = \kappa_4 = (1, 1)$$

on the gauge events (start of qubit 0, start of qubit 1). The pivots are gates 1 and 3, $b = 0$, $\zeta = 0$ and $c' = 0$. Both detectors are deterministic with $r = (0, 0)$.

Fault A, $X$ on qubit 0 before gate 2: $\tau = (0, 1, 1, 1)$ and $\eta = -w\tau = (0, 1, 3, 1)$. All three rotated axes are odd. $L = \{\emptyset, \{3, 4\}\}$ is its own radical, $\lvert\{3,4\}\rvert/2 = 1$, so $y = \{3\}$. The offset is $(0 + 0)\mathrm{img}_2 + (1 + 0 + 1)\mathrm{img}_3 + (0 + 0)\mathrm{img}_4 = 0$, and the coin rows are $\mathrm{img}_2 + \mathrm{img}_3 + \mathrm{img}_4 = (1, 1)$ (start of qubit 0) and $\mathrm{img}_3 + \mathrm{img}_4 = 0$ (start of qubit 1). The law is uniform on $\{(0, 0), (1, 1)\}$.

Fault B, $X$ on qubit 0 after the CNOT: $\tau = (0, 0, 1, 1)$ and $\eta = (0, 0, 3, 1)$. Again $y = \{3\}$, the offset is $(1 + 1)\mathrm{img}_3 = 0$ and both coin rows are 0. The fault is invisible: the rotations $S_{Z_0}(-1)$ and $S_{Z_0}(1)$ cancel. Without $y$ the offset would be $\mathrm{img}_3 = (0, 1)$, which is wrong. A and B together have $T = (0, 1, 0, 0)$, one odd axis, and the law of A. All numbers are checked against the statevector in `tests/test_magic_qubit_theory.py`.

#### 19.8 The chain form at q = 2

Section 15 carries over with three changes.

1. Chain targets. The target of gate $h$ holds $\widetilde Q_h = Q_hQ_{\mathrm{parent}(h)}$ (and $Q_h$ for the first gate of a chain), a product of commuting axes, so $Q_g = \prod_{h \le g}\widetilde Q_h$ along the chain. The sweep builds it as at odd $q$: at gate $g$ the target of the child of $g$ is multiplied by $Z_\nu$ on the right, with the phase $-x_\nu$ of (19.1). The chain rows $\tilde\tau$, $\tilde\kappa$ are differences mod 2, as in (15.1).
2. Signs. The rule (19.8) is applied to the chain targets in circuit order: $\tilde b_h = 0$ on the pivots of their rows $\tilde\kappa_h$, and the sign of the product with its pivots, read by the query sweep, on the others. $b_g = \sum_{h\le g}\tilde b_h$ along the chain is then a sign function for the axes, because a product of axes is the product of the chain targets with the summed multiplicities, and the map between the two is unitriangular. The values $c'_j$ are read with the same pivots.
3. Weights. The total of a chain is a prefix sum mod 2, and a run (equal $\mathrm{img}$, $\kappa$ and $b$) with the weight $W$ of its gates inside a piece of odd total adds $S_Q(-W)$. So a term is (run, $\eta = -W \bmod 4$): runs with $W \equiv 0 \bmod 4$ drop out of the law, $W \equiv 2$ is a Pauli flip of $\mathrm{img}$, and odd $W$ is an odd term of Theorem 19.1. The runs with a net weight inside a piece are those with $W \not\equiv 0 \bmod 4$. (D1) and (D2) group the axes by runs with $n_{\mathrm{odd}}$, $n_2$ and the integer weight of their odd gates, and (19.14) reads $W \bmod 8$ per run, so a `T` and the `T_INV` that undoes it cost nothing there either.

The gauge coordinates of section 15.4 are the same over $\mathbb{F}_2$. Theorem 19.1 holds in any gauge coordinates: (19.11) and (19.13) change by an invertible map of $u$, and $L$ is the same set of combinations.

#### 19.9 First-order lines and exact correction

A mechanism with rows $(f_i, \tau_i)$, $i = 1, \dots, r$, has $2^r$ faults $c \in \mathbb{F}_2^r$, and the smallest span (6.6) that holds all their outcomes is

$$S = \mathrm{span}\{\text{offset}(c),\ \text{coin rows}(c) : c \in \mathbb{F}_2^r\}.$$

The proof of section 6.6 needs no polynomial here: every offset and every offset plus a coin row is an outcome. Here $\text{offset}(c)$ is the canonical offset of the law of $c$, the point of its coset that the reduced row echelon basis of its coin rows reduces to. It depends on the law alone. The point (19.12) depends on the sign function $b$, which differs between the chain form and the per-axis form, so without the reduction the two forms would read a line as different rows. We expand $\text{offset}(c) = \sum_ic_iA_i + \sum_{\lvert M\rvert\ge2}\big(\prod_{i\in M}c_i\big)D_M$ in monomials, with $A_i = \text{offset}(e_i)$ and $D_M$ the sum of $\text{offset}$ over the subsets of $M$. Let $W$ be the span of the coin rows of the faults $e_1, \dots, e_r$.

**Proposition 19.3.** $S = \mathrm{span}\{A_i,\ D_{ii'}\ (i < i'),\ W\}$.

Proof. Let $t_g(c) \in \{0, 1\}$ be the total of axis $g$ mod 2. It is linear in $c$ over $\mathbb{F}_2$. The coin rows (19.11) of $c$ are $\sum_g t_g(c)\,[w_g \text{ odd}]\,\kappa_{gk}\,\mathrm{img}_g$, so they are sums of coin rows of the $e_i$, and the coins of every fault lie in $W$. Now take $J \in W^{\perp}$. Then $J$ is orthogonal to the coins of every fault, and the proof of Theorem 19.1 gives

$$(-1)^{J\cdot\text{offset}(c)} = (-1)^{J\cdot F(c) + b\cdot B_J(c)}\;i^{-\sum_{g\in A_J}\eta_g(c)}.$$

$F(c)$ is linear in $c$, and so is $B_J(c) = \{g \in A_J : w_g \text{ odd},\ t_g(c) = 1\}$. We have $-\eta_g(c) \equiv w_g\,t_g(c) \pmod 4$, and for bits $t_g(c) \equiv \sum_ic_i\,t_g(e_i) + 2\sum_{i<i'}c_ic_{i'}\,t_g(e_i)\,t_g(e_{i'}) \pmod 4$. So the exponent of $i$ is $\sum_ic_i\alpha_i + 2\sum_{i<i'}c_ic_{i'}\beta_{ii'} \bmod 4$ with integers $\alpha_i$ and $\beta_{ii'}$ that do not depend on $c$. At $c = e_i$ the power of $i$ is $\pm 1$, so every $\alpha_i$ is even. Hence

$$J\cdot\text{offset}(c) = J\cdot F(c) + b\cdot B_J(c) + \sum_ic_i\frac{\alpha_i}{2} + \sum_{i<i'}c_ic_{i'}\beta_{ii'} \pmod 2$$

is a polynomial of degree at most 2 in $c$. Its coefficient on a monomial $\prod_{i\in M}c_i$ is $J\cdot D_M$, so $J\cdot D_M = 0$ for $\lvert M\rvert \ge 3$. This holds for every $J \in W^{\perp}$, so $D_M \in W$ for $\lvert M\rvert \ge 3$. Every $\text{offset}(c) = \sum_{\emptyset \ne M \subseteq \mathrm{supp}\,c}D_M$ then lies in the span on the right, and so does every coin row. Conversely $A_i$ and $D_{ii'}$ are sums of offsets, and $W$ is spanned by differences of outcomes. $\square$

So sdim reads $r + r(r-1)/2$ laws per mechanism, those of the faults with one or two rows, and the cost is polynomial in $r$ as at odd $q$. The $c_i^2$ terms of section 6.6 fold into $A_i$, and the $D_{ii'}$ take the place of the $B_{ii'}$. Proposition 14.3 holds with $B_{ii'}$ replaced by $D_{ii'}$, with the same proof. Sections 14.1 to 14.3 hold over $\mathbb{F}_2$ with the law of Theorem 19.1 at the totals of the hypothesis, and the tie rule orders residues $0 < 1$. The cost per shot adds the solve for $y$ over the odd axes of the hypothesis.

#### 19.10 The model of the paper and of xtim at q = 2

`docs/xdem.md`, section 1, defines the model at $q = 2$: readout and gauge qubits in $\lvert +\rangle$, hidden-syndrome qubits in $\lvert 0\rangle$, axes $\widehat Z_a = (-1)^{\hat b_a}Z[\mathrm{img}_a \mid \kappa_a \mid \sigma_a]$, and lines $Z[f]X[\chi]\prod_ae^{i\pi E_a\widehat Z_a/4}$ applied in time order. Its theorem is the qubit case of Theorem 19.1 and of section 8, and the objects match as follows:

| xtim | this note |
|---|---|
| $\mathrm{img}_a$, $\kappa_a$ (one gauge qubit per pivot) | $\mathrm{img}_g$, $\kappa_g$ (compressed, section 5.5) |
| $\hat b_a$: 0 on pivots, the stabilizer sign on the others | $b$ of (19.8), the same rule, in chain form on chain targets |
| $E_a \in \mathbb{Z}_4$ per line, $\pm 1$ written and 2 folded into the flips | $-w_g\tau_g$ per fault, $\eta_g = 2$ folded into (19.12) |
| strict $\tau$ (every axis the end Pauli does not commute with) | $\tau$ over the later gates only. The law reads $\tau_{<j}(a)$ only for lines before gate $a$, where both agree |
| lines sorted by time before composing | no sort: (19.5) depends on $T \bmod 2$ |
| hidden-syndrome qubits $\sigma_a$ | not stored. They are needed for an operator model (section 5.4), not for the law |
| reference values from the noiseless circuit | $r_j$ of (19.14) |
| `T; H; T; T` merged and accepted | refused, as at odd $q$ (sections 8 and 15.3) |

Two sign functions can differ, but the laws do not: Theorem 19.1 holds for every sign function. So sdim's laws equal xtim's `XdemSampler.law` on the same fault sets, which the tests check (section 19.12).

#### 19.11 What differs at q = 2

| Item | odd $q$ | $q = 2$ |
|---|---|---|
| Labels and phases | $\mathbb{Z}_q$, Weyl form | $\mathbb{Z}_4$, phases in units of $i$ (19.1) |
| Rotation left by $X$ before $T^w$ | $S_Z(\lambda\sigma)$ and a Pauli | $S_Z(-w)$, $e \in \mathbb{Z}_4$, no Pauli (19.3) |
| Effect of an earlier X part | adds a Pauli | negates the exponent (19.4) |
| Composite | $\eta_g = \lambda\sigma_gT_g$, $T_g \in \mathbb{Z}_q$ | $\eta_g = -w_g(T_g \bmod 2)$ in $\mathbb{Z}_4$ (19.5) |
| Signs $b_g$ | Weyl phase of the axis | a sign function, from pivots and a query sweep (19.8), (19.9) |
| Offset | closed form (6.1) | (19.12), with a solve for $y$ over the odd axes |
| Determinism | (D1), (D2) of section 7 | Theorem 19.2 |
| Noiseless value | phases mod $q$ (mod 9 at $q = 3$) | $c'_j \in \mathbb{Z}_4$, weights mod 8 (19.14) |
| Runs in chain form | net sign mod $q$ | net weight mod 4 (mod 8 for values) |
| First-order lines | $r + r(r+1)/2 + rK$ generators | $r + r(r-1)/2 + rK$ generators, from the laws of the faults with one or two rows (Proposition 19.3) |

#### 19.12 Tests

The theory is checked by reference code with no sdim code in it, and sdim is checked against that code, against the statevector and against xtim.

| Formula | Test |
|---|---|
| (19.1) and the lifted rules of section 19.2, against dense matrices | `test_s19_lifted_rules_are_exact` |
| (19.3) for every weight | `test_s19_single_gate_identity` |
| (19.5) against the reference code's emulation of xtim's ordered product, and Theorem 19.1 on the fixed circuits of `tests/_magic_circuits.py` with every single fault and random sets of 2 and 3 | `test_s19_fixed_circuits_law` |
| Theorems 19.1 and 19.2 on random circuits with mid-circuit measurements, `RESET` and every weight, the detectors chosen among the parities that the statevector finds deterministic | `test_s19_random_circuits` |
| (19.7) against the query sweep (19.9), and the chain form of section 19.8 with its own signs | `test_s19_chain_form_and_query_signs` |
| sdim's values, acceptance and laws against the reference code and the statevector, in chain form and per axis | `test_analysis_matches_the_reference_code`, `test_unit_faults_and_fault_sets_have_the_statevector_law` |
| The sampler: every coin value of a shot against the law, and samples against the exact noisy law | `test_sampler_shot_is_uniform_on_the_law`, `test_samples_follow_the_exact_noisy_law` |
| Proposition 19.3, the reading of section 14.4 and exact correction | `test_lines_hold_every_outcome_and_correction_is_the_best_prediction` |
| The text form, verification rounds in chain form, and section 19.13 | `test_text_form_and_sampling_of_the_export`, `test_verification_rounds_stay_linear`, `test_diag_ops_are_the_gates_they_lift`, `test_record_controlled_paulis_have_the_statevector_law` |
| Laws equal to xtim's `XdemSampler.law` on stored circuits (and on random circuits when xtim is installed), the same refusals, and samples against xtim's two samplers | `test_laws_equal_xtims`, `test_xtim_refuses_what_sdim_refuses`, `test_samples_agree_with_xtims_samplers` |
| The cases of the review of this section: readings that do not depend on the form, Proposition 19.3 for a mechanism of 18 rows, and values, signs and phases that the tests above let through | `tests/test_review_qubit_t.py` |
| Shepherd's tasks with T gates at $q = 2$: `Task.dem()`, `collect` and `correction="exact"` | `shepherd/tests/test_magic_qubit_tasks.py` |

The `test_s19_*` tests are in `tests/test_magic_qubit_theory.py`, and their dense oracle (`tests/_magic_qubit.py`) has its own T matrix. The tests of sdim are in `tests/test_magic_qubit.py` and `tests/test_magic_qubit_xtim.py`, whose xtim results are stored under `tests/testdata/xtim/` with the scripts that made them. One larger sweep was run once with the reference code: 600 random circuits (weights $\pm1$, and weights 1 to 7), 78 080 fault sets with no law mismatch, and 1 772 determinism verdicts (870 deterministic) with no mismatch.

#### 19.13 The op $P^aZ^b$ and Paulis controlled by records

The sweep has two kinds of ops that no instruction of this section has: the op $P^aZ^b$ that a merged run of T gates leaves (section 17), and a Pauli $X^{cm}$ or $Z^{cm}$ on one qubit controlled by the value $m$ of a record (section 18). We give their rules at $q = 2$.

The op $P^aZ^b$. At $q = 2$ we have $P^2 = Z$ and $P^4 = 1$, so the op depends only on $a \bmod 4$ and $b \bmod 2$. Going backward, it updates $z \to z - a\,x$ and $c \to c + 2b\,x$ on its qubit. Proof. $P^aZ^b$ is $a$ steps of the `P` rule of section 19.2 and $b$ steps of the `Z` rule. Each rule is exact, so their composition is exact. Two lifts of the same op give the same operator. For example $P^2$ gives $W(x, z - 2x)$ with no phase and $Z$ gives $i^{2x}W(x, z)$, and by (19.1) $W(x, z - 2x) = (-1)^{[w, u]}W(x, z)$ with $w = (0, x)$ and $[w, u] = x^2 \equiv x \pmod 2$. $\square$

Paulis controlled by records. In the normal form the record of an `M` of qubit $\nu$ is held by a fresh qubit $f$ (item 1 of section 19.2). So $X^{cm}$ on qubit $t$ is $c$ CNOTs from $f$ to $t$, and $Z^{cm}$ is $c$ CZs between $f$ and $t$. Going backward, the CNOT rule adds $c\,z_t$ to $z_f$ and the CZ rule adds $-c\,x_t$ to $z_f$. Neither changes a phase or any other component. Every target has $x_f = 0$ there, since $f$ is touched only as a control after the CNOT of its record. We call $z_f \in \mathbb{Z}_4$, for all targets together, the slot of the record. At the record, a target with slot value $z_f$ and record coefficient $r$ holds $(0, r + z_f)$ on $f$. So item 1 of section 19.2 applies with $r + z_f$ in place of 1: the target gains $(0, r + z_f)$ on $\nu$ and adds $-(r + z_f)\,x_\nu$ to its phase. Proof. Going backward through the CNOT from $\nu$ to $f$, the target gains $(0, r + z_f)$ on $\nu$ and holds $(-x_\nu, r + z_f)$ on $f$. The preparation of $f$ (item 4) then adds $-x_\nu(r + z_f)$ to the phase and drops $f$. $\square$ The phase is linear in the read, so sdim adds the record's reads and the slot's reads in two steps with the same $x_\nu$. The lift of $z_f$ does not matter: labels that differ by $2w$ with $w$ supported on $z_f$ have $[w, u] = 2\,w\cdot x_f = 0$, and by (19.1) they give the same operator. Before its record $f$ does not exist, so sdim clears the slot after reading it, and an earlier record can use the same slot.

A Pauli controlled by a record is a CNOT or a CZ from $f$ in the normal form, so the axes of earlier T gates are pushed through that gate. An `M` of $a$ followed by a CNOT from $a$ to $b$ makes the same state as the same `M` followed by $X^m$ on $b$, but the two circuits can have different axes. In the first circuit the axis of an earlier T gate can hold $Z_a$ where the second holds $Z_f$, and a later CNOT from $b$ to $a$ turns $Z_a$ into $Z_aZ_b$ and leaves $Z_f$ as it is. The commutation test of section 8 is on the axes of the circuit as written, so it can accept the first circuit and refuse the second.

Tests. The tests write these ops into the sweep directly. In `test_record_controlled_paulis_have_the_statevector_law` a CNOT or CZ right after an `M` of its control, or between two `H` of its control right after an `M_X` of it, becomes the record-controlled Pauli, and all records share one slot. sdim must give the statevector law of the circuit for every unit fault and for random sets of faults, except the faults on the control between the record and the gate that tell the two forms apart. The circuit is refused exactly when the axes clash with each record written as a qubit $f$, and some of the cases need the phase of the slot at an `M` record or at an `M_X` record. In `test_diag_ops_are_the_gates_they_lift` every `P`, `P_INV` and `Z` becomes $P^aZ^b$ with $a$ and $b$ drawn among its lifts, and the laws do not change. Both tests are in `tests/test_magic_qubit.py`.

### 20. Clifford corrections and the decoder in the loop

Section 14 turns a decoder's hypothesis into a Pauli frame: a prediction of the observables. xtim offers two more corrections (`docs/xdem.md` of [2], section 4). They act on the state before the observables are read. `"r2b"` applies one Pauli at the point after the last detector record, and `"optimal"` applies a diagonal Clifford built from the hypothesis' rotation. This section defines both for qudits on the operator model of section 5.4, proves what they do, and defines the per-shot score of a decoder. `sdim.magic.compile_corrector(..., correction=...)` and `sdim.magic.compile_loop` implement it, in `sdim/_magic_correct.py` and `sdim/_magic_loop.py`.

#### 20.1 The model with a correction

We number the model qudits as follows: readout $j$ (detector $j$, or observable $j - D$) is $j$, gauge qudit $t$ is $n + t$ and hidden qudit $t$ is $n + r + t$. Axis $g$ is $\widehat Z_g = \omega^{b'_g}Z[\phi_g]$ with $\phi_g = (\mathrm{img}_g\,\vert\,\kappa'_g\,\vert\,\varsigma_g)$. A fault set with the totals $F$, $T$ and $\chi = \sum_i\chi_i$ acts as

$$E = X[\chi]\,Z[F]\prod_g\widehat Z_g^{M_g}S_{\widehat Z_g}(\eta_g), \qquad \eta_g = \lambda\sigma_gT_g, \quad M_g = \eta_gT_g/2, \tag{20.1}$$

up to a phase. The proof of section 4 carries over to the model: the X string of fault $i'$ shifts $\widehat Z_g$ by $\phi_g\cdot\chi_{i'} = \tau^{\mathrm{strict}}_{i'g}$, and only gates $g$ after fault $i$ carry a rotation $E_{ig}$, so only the shifts of gates after both faults enter the cross terms. There the strict and the plain $\tau$ agree. So the composite has the same $(F, T)$ as in section 4 and the X string $\chi$.

A correction is a Clifford $K = Z[\nu]\,D_\Gamma$ that acts after every fault, with

$$D_\Gamma\lvert y\rangle = \omega^{y^{\mathsf T}\Gamma y/2}\lvert y\rangle$$

on the computational basis of the model qudits, $\Gamma$ symmetric over $\mathbb{F}_q$ with no entry on a detector readout, and $\nu$ on the readouts. $K$ commutes with every detector readout, so it can act after the detectors are read, which is how it is applied.

**Proposition 20.1.** The readouts of $K E$ on the model state are uniform on $L_R + \mathrm{colspan}\,A_{R, R\cup G}$, where $A$ and $L$ are the quadratic and the linear part of the phase of the state on the readout and gauge qudits:

$$A = \sum_g\eta_g\,\bar\phi_g\bar\phi_g^{\mathsf T} + \Gamma_{RG,RG}, \qquad L = (F, 0) + \sum_g(M_g + \eta_gb'_g)\,\bar\phi_g + \Gamma_{RG,GH}\,\chi + (\nu, 0),$$

with $\bar\phi_g = (\mathrm{img}_g\,\vert\,\kappa'_g)$ and $R$, $G$, $H$ the readout, gauge and hidden qudits.

*Proof.* The model state is $q^{-(n+r)/2}\sum_{y_R, y_G}\lvert y_R, y_G, 0_H\rangle$. The rotations of (20.1) act on it first, and $\widehat Z_g$ has the value $b'_g + \bar\phi_g\cdot y$ there, since $y_H = 0$. So $D_E$, $Z[F]$ and then $X[\chi]$ give $\sum_y\omega^{\Phi_E(y)}\lvert y_R, y_G + \chi_G, \chi_H\rangle$ with $\Phi_E$ quadratic. $K$ evaluates its phase at the shifted state, $y + \chi$, which adds $y^{\mathsf T}\Gamma\chi$ to the linear part, $\nu\cdot y_R$, and terms without $y_R$. The gauge and hidden qudits end in computational basis states, so tracing them out gives the mixture over $y_G$ of the readout states $\sum_{y_R}\omega^{\Phi(y_R, y_G)}\lvert y_R\rangle$. Measuring $X^{-1}$ on the readouts gives $x$ with the amplitude $q^{-n}\sum_{y_R}\omega^{\Phi(y_R, y_G) - x\cdot y_R}$. For odd $q$ and symmetric $A_{RR}$, $\lvert\sum_y\omega^{y^{\mathsf T}A_{RR}y/2 + c\cdot y}\rvert^2$ is $q^{n + \dim\ker A_{RR}}$ when $c$ lies in the image of $A_{RR}$ and 0 otherwise. Here $c = A_{RG}y_G + L_R - x$. So $\Pr(x)$ is proportional to the number of $y_G$ with $x \in L_R + A_{RG}y_G + \mathrm{im}\,A_{RR}$, which is the same for every $x$ of the coset. $\square$

With $K = 1$ this is the law of section 6: the coin rows of (6.2) are the columns of $A_{RG}$, and the columns of $A_{RR}$ lie in their span by the theorem of section 8. With $K \ne 1$ the readout columns can add directions, and the code reads them. Every term of (20.1) and of $K$ is a residue below $q$, and the column space is found by elimination over $\mathbb{F}_q$, as for the law of section 6.

#### 20.2 Scores

Let a shot have the detectors $s$, the faults $E$ that fired and the correction $K$ of the decoder's hypothesis $\widehat E$, with the prediction $c$ of the observables. Its **pass** is

$$\mathrm{pass} = \Pr(x_L = c \mid x_D = s, E, K).$$

By Proposition 14.1 applied to the law of Proposition 20.1, the observables given $s$ are uniform on a coset of dimension $k$, so the pass is $q^{-k}$ when $c$ lies in it and 0 otherwise. The infidelity of a decoder is one minus the mean pass over the kept shots. A score is exact per shot, so its mean has the variance of the pass and not of a 0 or 1 outcome.

The status of a shot keeps what a decoder's flips need: the sampled observables and the reduced basis of their coset given $s$ under $E$ (`MagicStatus`). For flips $c$ the pass is $q^{-k}$ when $c$ minus the sampled observables lies in the span of that basis.

#### 20.3 The frame rule

The rule `"frame"` is the correction of section 14: $K = 1$ and $c$ is the prediction of `ExactCorrector`. It is xtim's `"none"`, with one difference. When the hypothesis leaves an observable open, xtim predicts the hypothesis' observable flips $\widehat F_L$, and sdim predicts the point of the support whose difference from $\widehat F_L$ is lexicographically least. The two agree whenever $\widehat F_L$ is in the support. Otherwise, with the true hypothesis, xtim's pass is 0 and sdim's is $q^{-k}$. With another hypothesis the support of the hypothesis' law is not the true one, and either prediction can be the one that passes.

#### 20.4 The rule "optimal"

Let the hypothesis have the exponents $\hat\eta_g$ and let $\iota_g$ be the detector part of $\mathrm{img}_g$. We define

$$\Omega = \sum_g\hat\eta_g\,\iota_g\iota_g^{\mathsf T}, \qquad \beta_k = \sum_g\hat\eta_g\,\mathrm{img}_g(L_k)\,\iota_g,$$

over the detectors. The pivot columns of $\Omega$ are taken greedily in detector order. Observable $k$ is **lossy** when $-\beta_k$ is not in their span. Otherwise $P_k$, supported on the pivots, solves $\Omega P_k = -\beta_k$, and $J_k = e_{L_k} + P_k$. With $w_{kg} = \mathrm{img}_g\cdot J_k$ we set, for every model qudit $c$ that is not a detector,

$$\Gamma_{L_k, c} = \Gamma_{c, L_k} = -\sum_g\hat\eta_g\,w_{kg}\,\phi_g(c). \tag{20.2}$$

A lossy observable gets no row of its own, only the entries that (20.2) gives it from the other observables. The frame of observable $k$ that is not lossy is $\nu_{L_k} = P_k\cdot s - J_k\cdot\widehat L_R$, with $\widehat L$ the linear part of Proposition 20.1 for the hypothesis and $K = D_\Gamma$. The frame of a lossy observable is minus the point that the rule of section 14.3 picks in the support of the law of $[\widehat E, D_\Gamma, \nu]$ given $s$, on the lossy observables, with the reference $\widehat F_L$ (xtim's rule, spec erratum E4 of [2]). When $s$ is outside that law the frame there is 0. The prediction is $c = 0$ on every observable.

**Proposition 20.2.**

1. $\Gamma$ is symmetric and has no entry on a detector readout, so $K$ commutes with the detector readouts.
2. Under the hypothesis' own law, $J_k\cdot x$ is fixed for every observable $k$ that is not lossy, for every syndrome.
3. With the true hypothesis, $\widehat E = E$, every observable that is not lossy has pass 1. With no lossy observable every shot passes with probability 1.
4. With the true hypothesis, the pass of `"optimal"` is at least the pass of the frame rule on every shot.

*Proof.* 1. The entries on a detector $j$ are $-\sum_g\hat\eta_gw_{kg}\iota_g(j) = -(\beta_k + \Omega P_k)_j = 0$. The entries between two observables $k$, $k'$ that are not lossy differ by $\sum_g\hat\eta_g\big((\iota_g\cdot P_k)\,\mathrm{img}_g(L_{k'}) - (\iota_g\cdot P_{k'})\,\mathrm{img}_g(L_k)\big) = P_k^{\mathsf T}\beta_{k'} - P_{k'}^{\mathsf T}\beta_k = -P_k^{\mathsf T}\Omega P_{k'} + P_{k'}^{\mathsf T}\Omega P_k = 0$, since $\Omega$ is symmetric. An entry between an observable and a lossy one is written to both places.

2. A coin column $c$ of Proposition 20.1 for the hypothesis is $A_{R,c} = \sum_g\hat\eta_g\,\mathrm{img}_g\,\bar\phi_g(c) + \Gamma_{R,c}$. Its product with $J_k$ is $\sum_g\hat\eta_gw_{kg}\bar\phi_g(c) + \Gamma_{L_k,c}$, because $\Gamma$ has no detector row. By (20.2) this is 0. So $J_k\cdot x = J_k\cdot\widehat L_R$ on the whole support.

3. With $\widehat E = E$ the law is the hypothesis' law. By part 2 the observable $x_{L_k} = J_k\cdot x - P_k\cdot s$ is fixed given $s$, and with the frame its value is $J_k\cdot\widehat L_R + \nu_{L_k} - P_k\cdot s = 0$.

4. With $\widehat E = E$ both laws contain $s$. The frame rule predicts a point of the support, so its pass is $q^{-k_0}$, with $k_0$ the dimension of the open observables given $s$ under $E$. The prediction 0 of `"optimal"` is in the support of $[E, K]$ by part 3 on the observables that are not lossy, and by the frame of the lossy ones, which moves a point of the support to 0. So its pass is $q^{-k_1}$, and we show $k_1 \le k_0$. For a law let $U$ be the space of the parts $J_L$ of the parities $J$ of the readouts that it fixes, so that $k = \lvert L\rvert - \dim U$. Let $N$ be the set of the observables that are not lossy. By part 2, $U_K$ contains $e_{L_k}$ for every $k \in N$. Now let $J$ be fixed under $E$ with $J_{L_k} = 0$ for every $k \in N$. Its product with a coin column $c$ of $[E, K]$ is its product with the column under $E$, which is 0, plus $\sum_tJ_t\Gamma_{t,c}$. $\Gamma$ has no detector row, and a lossy observable $t$ has entries only in the columns $L_k$ with $k \in N$. There

$$\sum_tJ_t\Gamma_{t,L_k} = -\sum_g\hat\eta_g\,w_{kg}\,(J\cdot\mathrm{img}_g - J_D\cdot\iota_g).$$

The first part is the product of the row $J\cdot A$ under $E$ with $J_k$, since $w_{kg} = \bar\phi_g\cdot J_k$, and that row is 0. The second part is $J_D\cdot(\beta_k + \Omega P_k) = 0$. So $J$ is fixed under $[E, K]$ as well, and $U_K$ contains the space $W$ of the $J_L$ in $U_0$ that vanish on $N$. $W$ is the kernel of the projection of $U_0$ to the coordinates $N$, so $\dim U_0 \le \dim W + \lvert N\rvert \le \dim U_K$, and $k_1 \le k_0$. $\square$

The proof reads only which parities a law fixes, so at $q = 2$ it holds with the matrix $M$ of Proposition 20.3 in place of $A$. With another hypothesis the two rules can order either way.

What the correction does physically. By the formula $D_\Gamma^{\dagger}X_tD_\Gamma = \omega^{-\Gamma_{tt}/2}X_tZ[-\Gamma_t]$, reading $X^{-1}$ on observable $k$ after $K$ is reading $X^{-1}_{L_k}Z[\Gamma_{L_k}]$ before it, up to its phase and frame. By (20.2) this is $X^{-1}_{L_k}\prod_g\widehat Z_g^{-\hat\eta_gw_{kg}}$ up to a phase. In the circuit $X^{-1}_{L_k}$ is the observable $O_{L_k}$ and $\widehat Z_g$ the axis $Q_g$, so the correction measures

$$O_{L_k}\prod_gQ_g^{-e_{kg}}, \qquad e_{kg} = \hat\eta_g\,w_{kg}, \tag{20.3}$$

in place of $O_{L_k}$. These commute with the detectors by part 1. The phase is as follows. Inverting the formula above gives $D_\Gamma^{\dagger}X^{-1}_tD_\Gamma = \omega^{-\Gamma_{tt}/2}X^{-1}_tZ[\Gamma_t]$, since $Z_t^aX^{-1}_t = \omega^{-a}X^{-1}_tZ_t^a$. With $Z[\phi_g] = \omega^{-b'_g}\widehat Z_g$ the readout that $K = D_\Gamma$ reads is

$$\omega^{c_k}\,X^{-1}_{L_k}\prod_g\widehat Z_g^{-e_{kg}}, \qquad c_k = \sum_gb'_g\,e_{kg} - \Gamma_{L_kL_k}/2,$$

and the frame $Z[\nu]$ adds $\nu_{L_k}$ to its value. In the circuit the readout $X^{-1}_{L_k}$ is $\omega^{-r_{L_k}}O_{L_k}$, with $r_{L_k}$ the noiseless value of the observable (`MagicAnalysis.reference`), and $\widehat Z_g$ is the axis $Q_g$. The prediction 0 then says that measuring the Pauli $O_{L_k}\prod_gQ_g^{-e_{kg}}$ gives $\omega^a$ with

$$a = r_{L_k} - c_k - \nu_{L_k}. \tag{20.4}$$

At $q = 2$ we count the phase in units of $i$, with the labels of section 19, and $e_{kg} \in \{0, 1\}$. $D_\Gamma$ is $S^{\Gamma_{tt}}$ on each qubit $t$ and $CZ^{\Gamma_{tc}}$ on each pair. With $S^{\dagger}XS = -iXZ$ (section 19.2) and $CZ^{\dagger}X_tCZ = X_tZ_c$ we get $D_\Gamma^{\dagger}X_tD_\Gamma = (-i)^{\Gamma_{tt}}X_tZ[\Gamma_t]$. Z strings multiply without a sign, so $Z[\Gamma_{L_k}] = \prod_gZ[\phi_g]^{e_{kg}}$ by (20.2) and part 1, and $Z[\phi_g] = (-1)^{b'_g}\widehat Z_g$. So the readout that $K$ reads at $q = 2$ is

$$i^{c_k}\,X_{L_k}\prod_g\widehat Z_g^{e_{kg}}, \qquad c_k = 2\sum_gb'_g\,e_{kg} - \Gamma_{L_kL_k} \pmod 4,$$

and the frame $Z[\nu]$ multiplies its value by $(-1)^{\nu_{L_k}}$. The axes in the product commute, and $X_{L_k}$ anticommutes with their product exactly when $\Gamma_{L_kL_k} = 1$, so this readout is Hermitian. In the circuit $X_{L_k} = (-1)^{r_{L_k}}O_{L_k}$ and $\widehat Z_g = Q_g$. The prediction 0 then says that measuring $O_{L_k}\prod_gQ_g^{e_{kg}}$ gives $i^a$ with

$$a = 2r_{L_k} - c_k - 2\nu_{L_k} \pmod 4,$$

which is (20.4) with $\omega = i^2$ and $c_k$ counted in units of $i$.

`CliffordCorrection` exports $e_{kg}$ (the field `axes`), $c_k$ (the field `phase`, in units of $\omega$ at odd $q$ and of $i$ at $q = 2$), $P_k$, the pivots, $\Gamma$ and the frame. The test `test_optimal_correction_is_the_measurement_of_the_corrected_observable` measures (20.3) on the statevector of circuits in normal form at $q = 3$, one of them with a non-zero $r_{L}$, and finds the law of Proposition 20.1 with the observable moved by $c_k - r_{L_k}$. At $q = 2$ the test `test_optimal_phase_at_q2_is_the_measurement_of_the_corrected_observable` does the same on five circuits, one with $r_L = 1$ and one with $b'_g = 1$ on three axes. It finds the joint law of the detectors and $a$ to be the law of $[\widehat E, D_\Gamma]$ with $a = 2(x_{L_k} + r_{L_k}) - c_k$, and with $\widehat E = E$ it finds $a = 2r_{L_k} - c_k - 2\nu_{L_k}$ on every syndrome. Changing the sign of $\Gamma_{L_kL_k}$ in $c_k$, or dropping the $b'_g$, fails it. A product $\prod_gQ_g^{-e_{kg}}$ that does not commute with a record that no detector reads is not a measurement of the circuit as it runs, only of its normal form. The score is defined on the model, as xtim defines it.

Why this definition. The hypothesis rotates the readout $X^{-1}_{L_k}$ into $X^{-1}_{L_k}\prod_g\widehat Z_g^{\hat\eta_g\,\mathrm{img}_g(L_k)}$, and the gauge and hidden parts of that Z string make it random. Multiplying by detector readouts $J_k$ moves the string to $\sum_g\hat\eta_gw_{kg}\phi_g$, and $\Omega P_k = -\beta_k$ asks exactly that this string has no detector part, so that a diagonal Clifford that does not touch the detectors can remove it. The greedy pivots make $P_k$ unique and give xtim's choice at $q = 2$.

#### 20.5 The rule "r2b"

Let $t_c$ be the point right after the instruction that measures the last record a detector reads (the start of the circuit when no detector reads one). The late axes are those of the T gates after $t_c$. We group the late axes by their operator: two late axes are in one group when they have the same row $\phi_g$ and the same $b'_g$. A fault rotates the late axes when for some group the sum of its exponents $\eta_g = \lambda w_g\tau_g$ is not 0 mod $q$. At $q = 2$ the exponents are $-w_g(\tau_g \bmod 2) \bmod 4$, and a group counts when its sum is odd, since an even sum is a Clifford rotation. The rule is defined when no mechanism after $t_c$ shifts a detector or rotates the late axes, and no late axis has a detector in its row $\mathrm{img}$ (`MagicOperatorModel.r2b_available`, xtim's `r2b_available`). A late fault can still shift late axes whose rotations cancel, such as a `T` and a `T_INV` with nothing between them on the qudit. We define $K$ as a Pauli at $t_c$ with the shifts $\tau_{K,g} = -\widehat T_g$ on the late axes and no shift of a readout. It is a fault of section 4: it acts after every fault before $t_c$ and before every late gate, so the law of $[E, K]$ is the law of section 6 at the totals $(F_E, T_E + \tau_K)$. With $E = \widehat E$ the late totals vanish, and so do the late rotations.

$K$ acts when the hypothesis rotates the late axes: for some group the sum of its exponents $\hat\eta_g$ is not 0 (mod 4 at $q = 2$), as in xtim, where such a group is one axis and the sum is its late exponent $\eta^>$. It is then applied when the dimension $k_1$ of the open observables given $s$ under $[\widehat E, K]$ is at most the dimension $k_0$ under $\widehat E$ (xtim's guard), and withheld otherwise. A shot whose hypothesis has no late rotation is neither applied nor withheld (xtim's action "none"), and its correction is the frame of $\widehat E$. The prediction is xtim's: the value of the observables that the chosen law fixes given $s$, and the hypothesis' observable flips $\widehat F_L$ when it fixes none or when $s$ is outside it. The guard reads $k_0$ and $k_1$ only, which depend on the coin spaces and not on $s$. A physical Pauli at $t_c$ with the exported late shifts also has a Z part, which can shift an observable. The model's $K$ shifts no readout, so a physical implementation must add that shift to the prediction.

`canonical_report` of [2] (sdim: `sdim.magic.canonical_report`, which `MagicOperatorModel.canonical` holds) checks (C1') every observable reads a record after $t_c$ and (C2') no noise gate with a non-zero probability sits between $t_c$ and the last T gate after $t_c$. On a canonical circuit `"r2b"` is defined.

#### 20.6 Reduction to xtim at q = 2

At $q = 2$ a rotation is $e^{i\pi\eta\widehat Z/4}$ with $\eta \in \mathbb{Z}_4$, and conjugating a readout $X_t$ that anticommutes with $\widehat Z$ multiplies it by $\widehat Z$ exactly when $\eta$ is odd. So the linear coefficient $\hat\eta_g$ of the formulas above is $\hat\eta_g \bmod 2$, the set $O_d$ of the odd axes, and $\Omega = \sum_{g\in O_d}\iota_g\iota_g^{\mathsf T}$ over GF(2) with greedy pivots in detector order. This is xtim's `k_optimal`: $P_k$ is the set of pivots that solves $\Omega P_k = \beta_k$ (signs do not matter mod 2), $S_k = \{g \in O_d : w_{kg} = 1\}$ is the field `S` (xtim's `axes`), the entries of (20.2) mod 2 are the edges of its CZ gates to the gauge, hidden and other observable qubits, and the diagonal entry is its S gate on the readout (the field `y`). The frame is the readout bit that makes the corrected readout predict 0, and the lossy rule is the same. For `"r2b"` the Pauli at $t_c$ with the late shifts $\widehat T_g \bmod 2$ is xtim's $K_{\mathrm{R2b}} = X[\chi_K]\prod_ae^{i\pi\eta^>_a\widehat Z_a/4}$, and the guard and the prediction are the same.

xtim multiplies the diagonal gates that follow each other on a qubit before it makes its axes, also across gates and noise on other qubits, so a product such as `T T_DAG` or `T S_DAG T` gives it no axis. sdim keeps one axis per `T` gate, and the groups of section 20.5 play the part of xtim's axes: the rotations of such a product cancel within its group, so a fault in front of it rotates nothing in either. So the availability of `"r2b"`, whether $K$ acts, the scores and the counters `lines_applied` and `lines_withheld` agree. `tests/test_magic_corrections_xtim.py` compares the infidelity of the zero decoder, the pass of the genie under each rule and its counters with xtim's on five qubit circuits, from Stim text that both read, and `tests/test_review_section20.py` compares the three rules shot by shot with xtim for the genie and for hypotheses with a line added or dropped.

An xdem file of xtim is an operator model, and `operator_model(read_xdem(text))` lays it out as one, so the loop runs on a file as on a circuit. The fault table is `XdemModel.to_model()`: one rank-1 mechanism per line, in file order, and one axis per gate of `virtual_gates`, which carries the row img, the gauge row and the sign of its file axis. The strict $\tau$ of a line is 1 on the gates of the axes in its field `x`. The file's gauge and hidden rows are already the rows $\kappa'_g$ and $\varsigma_g$ of section 5.4, and its signs the $b'_g$. The X string $\chi$ of a line solves $(\kappa'_a\,\vert\,\varsigma_a)\cdot\chi = [a \in x]$ over every file axis $a$, by one elimination over GF(2), and the reader of the file has checked that a solution exists. $t_c$ is the file's `tc`, so the late mechanisms are the lines from `tc` on, and the late axes are the gates that `virtual_gates` puts on the late side. A file holds no circuit, so `canonical` is `(None, reason)`. A line that rotates an axis it does not shift (a CZ residue between two CCZ gates) has no such form, as for `to_model`.

xtim exports the correction of `"optimal"` per shot with `XdemSampler.correction`: per observable the axes $S_k$, the bit $y$ of the S gate, a frame bit and the lossy flag. On the files `toy2obs`, `rm15rep` and `ex422_obs`, 1000 shots each with the fired lines as the hypothesis, sdim's lossy flags, its odd axes (taken to their file axes), $\Gamma_{L_kL_k}$ and $\nu_{L_k}$ equal xtim's lossy flags, $S_k$, $y$ and frame on every shot and observable, and $c_k = 2\sum_{a\in S_k}\hat b_a - y$ (`test_optimal_export_at_q2_is_xtims_on_its_files`, 231 of them with $y = 1$). xtim's `docs/xdem.md` reads this export as the Hermitian Pauli $(-1)^{\mathrm{frame}}\,\iota\,X_{L_k}\prod_{a\in S_k}Q_a$ with $\iota = i$ when $y = 1$. By 20.4 the readout is $(-1)^{\nu_{L_k}}(-i)^{y}X_{L_k}\prod_{a\in S_k}Q_a$, with the signed axes $Q_a = \widehat Z_a$, so the two differ by $(-1)^y$. One qubit shows which sign is right. We prepare $\lvert +\rangle$ and apply `T`, an X fault and `T_DAG`. The output state is $T^{\dagger}XT\lvert +\rangle$, the eigenstate of $Y = iXZ$ with eigenvalue $-1$. xtim and sdim both export the axis of `T_DAG`, $y = 1$ and frame 0, and the pass is 1. The readout $-iXZ$ of sdim's $c = 3$ gives $+1$ on that state, as predicted, and $iXZ$ gives $-1$. With `T_DAG` first the state is the other eigenstate and the frame is 1, and again sdim's readout gives $+1$ and xtim's gives $-1$. `test_the_phase_of_the_corrected_readout_on_one_qubit` checks both circuits from xtim's export of the same Stim text. So the data agree and only xtim's sentence carries the wrong sign of $\iota$. xtim's scores do not depend on it, since the score reads the law of the model, not the Pauli.

The law of Proposition 20.1 at $q = 2$. There is no $1/2$, so the proof by Gauss sums does not apply. The state is $\sum_y i^{\Phi(y)}\lvert y\rangle$ on the readout and gauge qubits (the hidden qubits and the gauge shift $\chi$ enter $\Phi$ as constants), with $S_{\widehat Z_g}(\eta_g)$ contributing $\eta_g\,j_g(y)$, $j_g(y) = b'_g \oplus \bar\phi_g\cdot y$ the bit of the axis, $Z[F]$ and the frame contributing $2F\cdot y$, an S gate of $K$ contributing $y_t$ and a CZ $2y'_ay'_b$ at the shifted bits $y' = y \oplus \chi$. For bits, $[a_0 \oplus \cdots \oplus a_m] \equiv \sum a_i + 2\sum_{i<i'}a_ia_{i'} \pmod 4$, so $\Phi(y) = \sum_k\alpha_ky_k + 2\sum_{k<l}M_{kl}y_ky_l + \text{const} \pmod 4$ with $M_{kk} = \alpha_k \bmod 2$, and $M = \sum_g(\eta_g \bmod 2)\,\bar\phi_g\bar\phi_g^{\mathsf T}$ plus the S and CZ gates of $K$.

**Proposition 20.3.** At $q = 2$ a parity $J$ of the readouts is fixed exactly when $M(J, 0) = 0$, and then its value is $(\Phi(J, 0) - \Phi(0))/2$. So the readouts are uniform on a coset whose coins are the column space of $M$ on the readouts, as at odd $q$.

*Proof.* With $D\lvert y\rangle = i^{\Phi(y)}\lvert y\rangle$ the state is $D\lvert +\rangle^{\otimes}$ on the readout and gauge qubits, and $DX[c]D^{\dagger}$ maps $\lvert y\rangle$ to $i^{\Phi(y \oplus c) - \Phi(y)}\lvert y \oplus c\rangle$. With $(y \oplus c)_k = y_k + c_k - 2y_kc_k$, the difference is a constant plus $2\sum_ky_k(Mc)_k \bmod 4$. It is constant in $y$ exactly when $Mc = 0$, and then $DX[c]D^{\dagger} = i^{\Phi(c) - \Phi(0)}X[c]$ is a stabilizer of the state. A parity $J$ of the X readouts, with the gauge qubits traced out, is fixed exactly when $X[(J, 0)]$ is $\pm$ a stabilizer, and its value is the sign. $\square$

`sdim._magic_correct` evaluates $\Phi(J, 0) - \Phi(0)$ term by term, without expanding the products of the axes. Without $K$ it agrees with Theorem 19.1 on every fault set of the test circuits at $q = 2$, and with $K$ it agrees with a dense simulation of the qubit model.

#### 20.7 The decoder in the loop

`compile_loop(circuit, seed)` builds the operator model of section 5.4 and samples it with the fired faults of each shot (`MagicSampler.sample(return_fired=True)`). A fault whose rows change no outcome but whose X part an earlier axis sees still fires, through one more chain position whose run has no row $\mathrm{img}$: its X string enters the score of `"optimal"` through $\Gamma\chi$ in Proposition 20.1. The fired faults of a shot are its genie hypothesis. `score` takes a decoder's flips, its hypothesis or the lines it fired, and a rule. `infidelity(shots, decoder, seed, postselect, correction)` samples, decodes and scores in batches and returns the mean, its standard error, the accepted shots, the fraction of shots the decoder gave up on, and xtim's counters: `lines_applied` and `lines_withheld` (`"r2b"`), `lines_coin_after` (an observable left open after the correction), `lines_lossy` (`"optimal"`) and `lines_outside` (a syndrome with probability 0 under the hypothesis). shepherd's `Task(correction="r2b" or "optimal")` runs the same loop in its workers and draws each kept shot's failure from its pass.

A shot in which neither the fired faults nor the hypothesis rotate an axis with a non-empty row $\mathrm{img}$ has the plain law $F_E$. Its pass under every rule is read off the arrays: the corrections reduce to the frame $-\widehat F_L$ there. Only the other shots run the per-shot code.

#### 20.8 Cost

Building the operator model costs the sweep of `model`, one sweep over the reversed circuit (the pairs of faults and earlier axes that meet), and the elimination over the $N$ gauge rows of section 5.4. A plain shot costs its share of the array operations. A shot with a rotation costs, for the hypothesis and the fired faults, their per-axis totals, the rows $\phi_g$ of the rotated axes, the column space of Proposition 20.1 (an elimination of the columns of the rotated axes over the readouts they touch) and, for `"optimal"`, the pivots of $\Omega$ over the detectors the rotated axes touch. Nothing depends on $q$: every number is a residue below $q < 2^{31}$, products are reduced at once, and inverses are modular powers. Shots that share their hypothesis, their fired faults and their syndrome get the same score, so `MagicLoop` keeps each result under these inputs, as xtim keeps its laws, and computes it once.

#### 20.9 Tests

| What | Test | Dimensions |
|---|---|---|
| The strict $\tau$, the pivots, $\kappa'$, $b'$ and the hidden qudits of 5.4 against the dense reference | `test_strict_tau_and_reduced_model_match_the_dense_reference` | 3, 5, 7 |
| The operator model of the decomposed gates (`CH`, `CS`, `CCZ`, `TPP`, `SPP`): the law of its rows is the law of the model, and the annotations `OUTPUT_QUBITS` and `DECISION` change nothing | `test_decomposed_gates_in_the_operator_model`, `test_annotations_change_nothing` | 2, 3, 5, 2147483629 |
| The dense reduced model, fault by fault in time order, has the law of the model | `test_dense_reduced_model_has_the_law_of_the_model` | 3, 5 |
| Proposition 20.1 for the correction of `"optimal"`, every syndrome, against the dense model | `test_optimal_correction_law_matches_the_dense_model` | 3, 5 |
| (20.3): the corrected readout measured on the statevector | `test_optimal_correction_is_the_measurement_of_the_corrected_observable` | 3 |
| Proposition 20.2, part 3, and the genie | `test_scores_agree_with_the_reference_shot_by_shot` | 3, 5, 7, 2147483629 |
| Proposition 20.2, part 4, on circuits with lossy readouts | `test_optimal_never_scores_below_the_frame_rule_with_the_true_hypothesis` | 2, 3, 5 |
| (20.3) with hidden qudits: the corrected readout measured on the statevector, which fails if the hidden columns of $\Gamma$ are dropped | `test_optimal_reads_the_hidden_qudits` | 3, 5 |
| The scores of `MagicLoop` against the definitions shot by shot, every rule | `test_scores_agree_with_the_reference_shot_by_shot`, `test_r2b_scores_agree_with_the_reference` | 3, 5, 7, 2147483629 |
| The frame rule is `ExactCorrector` | `test_frame_rule_is_the_exact_corrector` | 5 |
| `infidelity`, its batches, post-selection and give-up flags | `test_infidelity_*`, `test_postselected_infidelity_counts_only_accepted_shots` | 3, 5 |
| shepherd's tasks with `"r2b"` and `"optimal"`: the drawn failures follow the exact pass (z-test) | `shepherd/tests/test_magic_loop_tasks.py` | 3, 5 |
| The fired faults and the coins of a shot give its values | `test_fired_faults_and_coins_give_each_shot`, `test_the_status_gives_each_shot_from_its_faults_and_coins` | 3, 5, 7, 2147483629 |
| Late gates that undo each other do not count for `"r2b"` | `test_late_gates_that_undo_each_other_do_not_count_for_r2b` | 3, 5 |
| Proposition 20.3: the law at $q = 2$ without a correction is the law of section 19, and with a correction $K$ the law of a dense simulation of the reduced model | `tests/test_magic_corrections_q2.py` | 2 |
| Section 20.6, lossy readouts (xtim's errata E2 and E4): the three rules shot by shot against xtim's stored scores, for the genie and for hypotheses with a line added or dropped | `test_lossy_optimal_matches_xtim_shot_by_shot` with `tests/testdata/xtim/lossy_scores.json` | 2 |
| Section 20.6, shot by shot against live xtim on the magic protocol, the stabilizer faults included | `test_q2_scores_match_xtim_shot_by_shot` | 2 |
| Section 20.6, the operator model of an xdem file: its properties, and per shot the status, the scores of the three rules and the counters of every call against xtim on six stored files, and against the operator model of the file's circuit on the same shots, the circuits with Paulis controlled by records (`rm15rep`, `miniature_oracle`) included | `tests/test_magic_xdem_loop.py` with `tests/testdata/xtim/xdem_loop.json` | 2 |
| Section 20.4 at $q = 2$: the corrected readout measured on the statevector gives the exported phase $c_k$, with $r_L = 1$ and with $b'_g = 1$ | `test_optimal_phase_at_q2_is_the_measurement_of_the_corrected_observable` | 2 |
| Section 20.6: the export of `"optimal"` against xtim's `XdemSampler.correction` per shot on three stored files, and the sign of $\iota$ on one qubit | `test_optimal_export_at_q2_is_xtims_on_its_files`, `test_the_phase_of_the_corrected_readout_on_one_qubit` with `tests/testdata/xtim/correction_export.json` | 2 |
| Section 20.6: the zero decoder (with and without post-selection) and the genie under each rule against xtim's `XdemSampler`, within 5 standard errors, and the availability of `"r2b"` | `tests/test_magic_corrections_xtim.py` with `tests/testdata/xtim/corrections.json` | 2 |

### 21. Line forms for decoders

A decoder that reads independent lines needs each mechanism as lines. Section 6.6 gives the first-order generator lines, which hold the support of each mechanism but not its law. This section gives the two forms of xtim for faults with a Clifford residue (`docs/usage.md` of [2], "Clifford faults in the DEM" and "Erasure output"), at every prime $q$: the pattern lines, independent lines that hold the law of a fault exactly when it has no offset and hold a spread form of it to first order when it has one, and the erasure lines, which write the law itself. It also gives the exact split of the Pauli part of a channel, and the cost of each form. `sdim._magic_lines` implements it.

#### 21.1 Lines, alternatives and records

A line is a pair $(u, \pi)$ of a vector $u \in \mathbb{F}_q^n$ over the detectors and observables and a probability $\pi$. It fires with probability $\pi$ and then adds $a u$ with $a$ uniform on $\mathbb{F}_q$, zero included. This is a rank-1 mechanism of `sdim.dem`. Its characteristic function is

$$\mathbb{E}\,\omega^{J\cdot x} = 1 - \pi\,[J\cdot u \ne 0], \qquad J \in \mathbb{F}_q^n, \tag{21.1}$$

because $\frac{1}{q}\sum_a\omega^{aJ\cdot u}$ is 1 when $J\cdot u = 0$ and 0 otherwise. The law of a line only depends on the line $\mathbb{F}_qu$, so we scale $u$ to a leading 1. At $q = 2$ a line flips $u$ with probability $\pi/2$, which is Stim's `error(\pi/2)`.

The alternatives of a mechanism are the faults it can fire. A subgroup mechanism of rank $r$ and probability $\pi$ fires the coefficients $c \in \mathbb{F}_q^r$ with probability $\pi/q^r$ each. Its alternatives are the $q^r - 1$ vectors $c \ne 0$. A table mechanism has one alternative per row of its table, with the row's probability. By section 6.2 the law of the detectors and observables when alternative $c$ fires alone is uniform on a coset $o(c) + W(c)$. We write $v = \dim W(c)$.

An alternative with $W(c) = 0$ is a plain shift. We call it a Pauli alternative. An alternative with $W(c) \ne 0$ has a Clifford residue that randomizes outcomes. Alternatives of one mechanism with the same coset form one Clifford record, whose probability $p$ is the sum of theirs. This is exact: the alternatives are disjoint, and a mixture of equal laws is that law. A record has the law

$$(1 - p)\,\delta_0 + p\,U(c + W),$$

with $c = o$ reduced modulo $W$, so $c = 0$ when $o \in W$. We list the alternatives of a gate in the order I, then $X^xZ^z$ with $x \ne 0$ by $(x, z)$, then $Z^z$, qudit by qudit. At $q = 2$ this is Stim's order X, Y, Z, and xtim names a record by the same Paulis. A mechanism that rotates no live axis has only Pauli alternatives and keeps its lines from `sdim.dem`. Records are never merged with each other or with Pauli lines, as in xtim.

#### 21.2 The exact split without an offset

**Proposition 21.1.** Let $c \in W$. The $(q^v - 1)/(q - 1)$ lines of $W$, each with probability

$$\pi = 1 - (1 - p)^{q^{1 - v}}, \tag{21.2}$$

have the law $(1-p)\,\delta_0 + p\,U(W)$ together.

*Proof.* The target has the characteristic function $1 - p + p\,[J \perp W]$. For $J \perp W$ every line has $J\cdot u = 0$, so the product of (21.1) over the lines is 1. For $J$ not orthogonal to $W$, $\ker J \cap W$ has dimension $v - 1$ and holds $(q^{v-1} - 1)/(q - 1)$ lines. So $J\cdot u \ne 0$ on $(q^v - q^{v-1})/(q-1) = q^{v-1}$ lines, and the product is $(1 - \pi)^{q^{v-1}} = 1 - p$. Equal characteristic functions give equal laws. $\square$

The law is a subgroup mechanism of rank $v$ and probability $p$, so (21.2) is `sdim.dem.line_probability(p, q, v)`, which gives the same bits on every platform and lies within a few ulps of the real number. At $q = 2$ half of it is xtim's $(1 - 2x)^{2^{v-1}} = 1 - p$.

#### 21.3 The split with an offset

A product of lines has a law that is invariant under $x \mapsto ax$ for every unit $a$, since each line's law is. $U(c + W)$ with $c \notin W$ is not, for $q > 2$. So no set of lines has the law of a record with an offset when $q > 2$. The average of the record's law over the units $a$ is the law with the offset spread over its non-zero multiples,

$$U(\mathbb{F}_q^{*}c + W) = U(V \setminus W), \qquad V = \mathbb{F}_qc + W, \tag{21.3}$$

which is $U(c + W)$ at $q = 2$. It puts mass $p/(q^v(q-1))$ on each point $ac + w$, $a \ne 0$, where the record puts $p/q^v$ on $c + w$ only. Both give the line $\mathbb{F}_q(c + w)$ the mass $p/q^v$, so they agree on which lines carry the fault, and they differ only in which multiple of a line occurs. Every line form is invariant under the units, so it can at best match the spread law, and the kept lines of the pattern form match it to $O(p^2)$ (Proposition 21.2). At $q > 2$ the spread law and the record's law differ already at first order: their total variation distance is $p(q - 2)/(q - 1)$, for example $0.042$ at $q = 7$ and $p = 0.05$. Two alternatives of one channel with the same $W$ whose offsets span the same line modulo $W$, such as $X$ and $X^2$ before a T gate, have the same spread law. They are disjoint, so the pattern form joins them into one record whose probability is the sum of theirs. The erasure form keeps them apart, because their laws differ.

**Proposition 21.2.** Let $c \notin W$ and $p\,q/(q-1) < 1$. The $q^v$ lines $\mathbb{F}_q(c + w)$, $w \in W$, each with probability

$$\pi_c = 1 - \Big(1 - \frac{pq}{q-1}\Big)^{q^{-v}}, \tag{21.4}$$

together with the $(q^v - 1)/(q - 1)$ lines of $W$, each with probability

$$\pi_W = 1 - \bigg(\frac{1 - p}{(1 - pq/(q-1))^{(q-1)/q}}\bigg)^{q^{1 - v}} \le 0, \tag{21.5}$$

have the law $(1 - p)\,\delta_0 + p\,U(V \setminus W)$ of (21.3) exactly, as a product of signed measures. The pattern form keeps the lines (21.4) and omits the lines of $W$. Its law differs from the spread law by $O(p^2)$, and $\lvert\pi_W\rvert$ is $p^2/(2(q-1)q^{v-1})$ to leading order. Note that the lines (21.4) and (21.5) are a product of signed measures: no set of lines with $\pi \ge 0$ holds the spread law exactly either, since $\pi_W < 0$ when $p > 0$.

*Proof.* The lines $\mathbb{F}_q(c + w)$ are the $q^v$ lines of $V$ that are not in $W$: $V$ has $(q^{v+1} - 1)/(q - 1)$ lines and $W$ has $(q^v - 1)/(q-1)$. The spread law has the characteristic function $1 - p + p\,\frac{1}{q^v(q-1)}\sum_{a \ne 0}\sum_{w}\omega^{J\cdot(ac + w)}$. This is 1 for $J \perp V$, it is $1 - pq/(q-1)$ for $J \perp W$ with $J\cdot c \ne 0$ (the sum over $a$ of $\omega^{aJ\cdot c}$ is $-1$), and it is $1 - p$ for $J$ not orthogonal to $W$ (the sum over $w$ vanishes). For $J \perp W$ with $J\cdot c \ne 0$ every line through $c + w$ has $J\cdot(c + w) = J\cdot c \ne 0$ and no line of $W$ is seen, so the product of (21.1) is $(1 - \pi_c)^{q^v}$, and (21.4) makes it $1 - pq/(q-1)$. For $J$ not orthogonal to $W$, $J\cdot w$ takes each value of $\mathbb{F}_q$ on $q^{v-1}$ points of $W$, so $J\cdot(c+w) = 0$ on $q^{v-1}$ of the $q^v$ lines through $c + w$. The lines of $W$ with $J\cdot u \ne 0$ are $q^{v-1}$ in number (21.2). The product is $(1 - \pi_c)^{q^v - q^{v-1}}(1 - \pi_W)^{q^{v-1}}$, and (21.4) with (21.5) make it $1 - p$. For $J \perp V$ the product is 1. So the characteristic functions agree everywhere.

$\pi_W \le 0$ is $(1 - p)^{q/(q-1)} \ge 1 - pq/(q-1)$, Bernoulli's inequality with the exponent $q/(q - 1) \ge 1$. Expanding the logarithms, $\log(1 - \pi_W) = q^{1-v}\big(\log(1-p) - \frac{q-1}{q}\log(1 - \frac{pq}{q-1})\big) = q^{1-v}\,\frac{p^2}{2(q-1)} + O(p^3)$, so $\lvert\pi_W\rvert = \frac{p^2}{2(q-1)q^{v-1}} + O(p^3)$. Leaving out lines of total probability $O(p^2)$ changes the law by $O(p^2)$ in total variation. $\square$

At $q = 2$, (21.4) is $1 - (1 - 2p)^{2^{-v}}$ and half of it is xtim's $x$ with $(1 - 2x)^{2^v} = 1 - 2p$. Half of (21.5) is xtim's $q_W = -\mathrm{expm1}\big((2\log(1-p) - \log(1-2p))\,2^{-v}\big)/2$, which xtim reports as `qW` and omits for the same reason (`erasure_q` in `cpp/src/dem_solve_channel.cpp` of [2]). The pattern form reports $\pi_W$ per record (half of it, `qW`, at $q = 2$).

#### 21.4 The cutoff and the dropped mass

The weight of a line is the number of detectors on which $u$ is not zero. Observables do not count. All multiples of $u$ have the same weight. A cutoff $t \ge 0$ keeps the lines of weight at most $t$, and $t = \infty$ keeps every line. Observable-only lines have weight 0 and are always kept.

The enumeration only visits lines that can pass. Write the basis of $W$ in reduced row echelon form with the smallest target as pivot, the targets ordered detectors first. The rows whose pivot is a detector are $g_1, \dots, g_s$ and the others $h_1, \dots, h_{v-s}$, which are zero on every detector. Every vector of $c + W$ is $c + \sum_ia_ig_i + \sum_jb_jh_j$ with $c$ reduced, so it has the entry $a_i$ on the pivot of $g_i$ and its weight is at least $\lvert\{i : a_i \ne 0\}\rvert$. A line of weight at most $t$ therefore has at most $t$ non-zero $a_i$. The candidates are

$$N_t = \sum_{k \le \min(t, s)}\binom{s}{k}(q-1)^kq^{v-s} \quad (c \notin W), \qquad \frac{N_t - 1}{q - 1} \quad (c \in W),$$

and each candidate is kept when its weight is at most $t$.

The dropped mass is the first-order probability of the dropped lines: the mass that the record's law puts on them. A line of $W$ holds $q - 1$ points of $U(W)$, each with mass $p/q^v$, and a line through $c + w$ holds one point of $c + W$. So a record drops $p(q-1)/q^v$ per dropped line without an offset and $p/q^v$ with one. At $q = 2$ both are xtim's $p/2^v$ per dropped pattern. The form reports the dropped mass per record and in total, and the number of kept lines per record.

A cutoff can lower the order of suppression. When a dropped line of weight $w$ lies in the span of the kept lines, it is the sum of at least $\lceil w/t\rceil$ of them, and the decoder sees it as a fault of that weight, as xtim states. This needs the span. A record whose every line has weight above $t$ keeps no line, and the decoder does not see it at all: at $q = 3$, in the circuit `H 1`, `T 1`, an X fault on qudit 0, `CNOT 0 1`, `T_INV 1`, `M_X 1` with three detectors on that one record (coefficients 1, 1 and 2), the fault has one line, of weight 3, and nothing is kept at $t = 2$.

#### 21.5 The erasure lines

The erasure line of a record is its law: with probability $p$, the offset $c$ plus a uniform element of the span of the reduced basis $g_1, \dots, h_{v-s}$ of $W$. It is exact by definition, and it costs the $v$ basis vectors whatever $q$ is. At $q = 2$ it is xtim's `erasure[clifford:f<id>](p) c | g_1 | ... | g_v`, with the same canonical basis (xtim's `canonical_rref`) and the same reduced offset, empty when $c \in W$. Stim and decoders do not read erasure lines. The text at $q > 2$ writes them as `ERASURE(p) c | g_1 | ...`, and `sdim.dem`'s reader refuses that line, as every DEM reader refuses xtim's erasure lines.

#### 21.6 The Pauli part of a channel

The Pauli alternatives of a mechanism are disjoint shifts $s$ with probabilities $P(s)$, and $P(0)$ is the rest. We split them into lines exactly when we can, as Stim and xtim do.

**Proposition 21.3.** Let $G$ be the span of the shifts, with coordinates in $\mathbb{F}_q^k$, and let $\chi(J) = \sum_sP(s)\,\omega^{J\cdot s}$ for $J \in \mathbb{F}_q^k$. There are lines $(u, \pi_u)$ with $0 \le \pi_u < 1$ on the lines $u$ of $G$ whose product has the law $P$ if and only if $\chi$ is real and positive, the function

$$Y(x) = -q^{1-k}\sum_J\omega^{-J\cdot x}\log\chi(J), \qquad x \ne 0, \tag{21.6}$$

is constant on each line, $Y(ax) = Y(x)$ for $a \ne 0$, and $Y \le 0$. Then $\pi_u = 1 - e^{Y(u)}$, and these are the only such lines.

*Proof.* Let lines with probabilities $\pi_u$ have the law $P$. By (21.1), $\log\chi(J) = \sum_u[J\cdot u \ne 0]\,y_u$ with $y_u = \log(1 - \pi_u)$. Let $Y(x) = y_{\mathbb{F}_qx}$ for $x \ne 0$ and $Y(0) = 0$, and $\hat Y(J) = \sum_x\omega^{J\cdot x}Y(x)$. Since $Y$ is constant on lines, $\hat Y(aJ) = \hat Y(J)$ for $a \ne 0$, and $\sum_{x\cdot J = 0}Y(x) = \frac{1}{q}\big(\hat Y(0) + (q - 1)\hat Y(J)\big)$. Each line holds $q - 1$ points $x \ne 0$, so

$$(q-1)\log\chi(J) = \sum_{x}[J\cdot x \ne 0]\,Y(x) = \frac{q-1}{q}\big(\hat Y(0) - \hat Y(J)\big).$$

So $\hat Y(J) = \hat Y(0) - q\log\chi(J)$, and the inverse transform gives (21.6) for $x \ne 0$. The lines are unique, and they exist only if $\chi$ is a positive real ($\pi_u < 1$ makes every factor of (21.1) positive) and (21.6) is constant on lines and not positive. Conversely, if these hold, define $y_u$ by (21.6), so that $0 \le \pi_u < 1$. The computation runs backwards: $\hat Y(J) - \hat Y(0) = -q\log\chi(J)$ holds because $\log\chi(0) = 0$ and $Y(0) = 0$ fix the constant, so the product of the lines has the characteristic function $\chi$. $\square$

As in xtim we allow $-10^{-12} \le \pi_u \le 0$ and drop such lines, keep every $\pi_u > 0$, and call $\chi(J) \le 10^{-12}$ over-mixing. At $q = 2$ the transform is the Walsh-Hadamard transform, $\omega^{J\cdot x} = (-1)^{J\cdot x}$, and (21.6) is the solve of Stim and xtim. When $P(s) = P_0$ is the same for every $s \in G\setminus\{0\}$, the lines are those of Proposition 21.1 for the subspace $G$ with the probability $q^kP_0$ (the law is $q^kP_0$ times the uniform law on $G$, zero included), and we take their probability from `line_probability`.

The transform cancels. A line far smaller than the others is a small difference of logarithms of the size of the large ones, so its relative error is the rounding error times the ratio of the largest line to it, which no evaluation in double precision avoids once the probabilities are rounded. Two things keep the rest accurate. $1 - \chi(J) = \sum_sP(s)(1 - \omega^{J\cdot s})$ is formed from the masses of the shifts with $J\cdot s = r$, sums of non-negative numbers, and its logarithm is taken by `log1p`, so a channel of probabilities near $10^{-9}$ keeps every digit. At $q = 2$ the solve runs in 50-digit decimal arithmetic, where these masses are exact, so the lines are right to the last bit of the rounded probabilities.

Without an exact split we write first-order lines, the rule of `sdim.dem` for a table: the shifts are grouped by line, and a group of total $t$ becomes the line with $\pi = \min(1, tq/(q - 1))$, which moves along its line with probability $t$. At $q = 2$ this writes each shift as an independent `error(t)`, the disjoint law that xtim writes for a Pauli part that does not factor. A channel with no Clifford alternative is a Pauli channel, whether or not it rotates an axis whose law it then leaves as a plain shift, and in that case it is refused unless `approximate_disjoint_errors=True`, as in Stim. The Pauli part of a channel that also has Clifford alternatives gets its first-order lines without a refusal, as in xtim, and the result is marked approximate.

The Pauli part and the records of one channel are disjoint in the circuit and independent in the model. Two faults of one channel fire together with probability $O(p^2)$, so this changes the law by $O(p^2)$, as in xtim.

#### 21.7 Stim text at q = 2

At $q = 2$ the text is Stim's DEM with xtim's records. The Pauli lines of all mechanisms are merged by vector with $1 - \prod(1 - \pi)$, which is the XOR rule of Stim for the flip probabilities $\pi/2$. They are written as `error(\pi/2)` with %.17g and sorted by their targets, detectors before observables. Then come the records, each with its header line and its kept lines `error[clifford:f<id>](\pi/2)`, sorted the same way. Last, every detector with coordinates (when the caller gives them, as `sdim.stim_io.from_stim` returns them) is declared with them, and every other detector and observable that no line touches is declared, as Stim does. On Clifford circuits this is Stim's own flattened DEM line for line, with the same declarations. The probabilities differ from Stim's in the last digits: Stim's value for `DEPOLARIZE2(0.001)` is off by a relative $3.5\cdot10^{-13}$ (it forms $\frac12 - \frac12(1 - \frac{16p}{15})^{1/8}$ in doubles) and ours by $10^{-17}$. Against xtim's text the lines, their order and the headers are the same, the names after `loc=` and `alt=` follow sdim's circuit, and the probabilities agree to a few ulps, except `qW`, which xtim forms with a cancellation and we sum as a positive series, so that xtim's last three digits can differ.

#### 21.8 The reject list

xtim's `detector_error_model_with_reject` pairs a line model with the faults it flags for post-selection: those whose action on a declared `PAULI_EXPECTATION` column is not a Pauli. A circuit without such columns has no flagged fault, and its model is the pattern-line model. `detector_error_model_with_reject` of `sdim.magic` gives the same by default. With `flag_unmodelled=True` it also flags the records that the line model does not hold, at the level of the observables:

1. A record whose every line the cutoff dropped. The decoder never sees it.
2. A lossy record: its coin space holds a vector that is zero on every detector. Given the syndrome, the observables are then uniform on a coset of that direction (Proposition 14.1 with $K^0 \ne 0$), so no Pauli correction read from the syndrome is right with certainty. In the reduced basis of 21.4 this is a basis vector whose pivot is an observable.

A flagged fault carries the detectors its law can change, the detectors of the support of $c + W$, and its probability. `keep_mask` keeps the shots in which no flagged detector is non-zero. This is xtim's rule. It is sound for a fault whose every outcome changes a flagged detector. A lossy record can still produce a zero syndrome, so its post-selection is partial, and a lossy record whose law changes no detector at all is refused: neither post-selection nor a decoder removes it.

#### 21.9 The canonical form

xtim's canonical single-stage form (`docs/xdem.md` of [2], section 7) does not depend on $q$, and we use it as it is. Let $t_c$ be the point right after the instruction that measures the last record that a detector reads, with a non-zero coefficient, or the start of the circuit if no detector reads a record. The circuit is canonical when

1. (C1') every observable reads, with a non-zero coefficient, at least one record measured after $t_c$. A record of the instruction that measures the last detector record is not after it.
2. (C2') no noise with a non-zero probability acts between $t_c$ and the last non-Clifford gate after $t_c$. This includes noisy measurements. Noise after that gate is allowed.

Then the detectors are complete at $t_c$, and the observables are read by a fixed map of the state at $t_c$ whose only noise is readout flips after the last non-Clifford gate. `canonical_report` takes an sdim circuit, whose operations are its instructions, or Stim text at $q = 2$, whose instructions are xtim's. A Stim instruction on several qubits is several sdim operations, so the two can differ only on records measured by one Stim instruction. On Stim text the verdicts and the reasons are xtim's.

#### 21.10 Absorbed faults

Section 5.3 leaves out of the model every unit fault whose row is a gauge shift, and a mechanism with no other row. More generally, an alternative of a channel whose combination of the rows of its gate is zero on every detector, observable and axis changes no law, alone or with other faults, because the law of a fault set depends on its totals $(F, T)$ only (section 4). We call it absorbed. For a gate of probability $\pi$ on $P$ unit faults whose rows, with the gauge shifts set to zero, have rank $k$ over $\mathbb{F}_q$, the absorbed alternatives are the $q^{P-k} - 1$ non-zero vectors of the kernel, each with probability $\pi/q^P$. A table gate absorbs the rows of its table whose coefficients combine the rows to zero. `absorbed_faults` reports their number $N$ and their total probability, xtim's `# xdem absorbed faults=N mass=p`. The count needs one rank per gate and enumerates nothing. To first order, the probability that no line of the model fires is the probability that no fault of the circuit fires times $e^{\mathrm{mass}}$, which is what the report is for.

#### 21.11 Cost

| Form | Lines per record | Cost in $q$ |
|---|---|---|
| First-order generator lines (6.6) | at most $r + r(r+1)/2 + rK$ per mechanism | none |
| Erasure lines (21.5) | 1, with $v$ generators | the number of records, at most $q^r - 1$ per mechanism of rank $r$ |
| Pattern lines (21.2 to 21.4), $t = \infty$ | $(q^v - 1)/(q - 1)$, or $q^v$ with an offset | $q^{v-1}$ per record, or $q^v$ with an offset, times the records |
| Pattern lines with a cutoff $t$ | at most $N_t$ | $q^{v-s+\min(t,s)}$ per record |
| Exact split of a Pauli part (21.6) | the lines of $G$ | $q^k\log q^k$ for a span of dimension $k$ |

The pattern form and the erasure form both read every alternative of a rotating mechanism, $q^r - 1$ of them, and the pattern form enumerates $W$ and the lines of the Pauli mechanisms, $(q^k - 1)/(q - 1)$ for a span of dimension $k$. They cannot be flat in $q$. Both forms count what they would read before they read it, in closed form: the alternatives first, then the Pauli lines (bounded by the number of generators, and by their rank when that bound is over the budget) and the candidate lines of the records. They refuse above one budget for the whole form (`max_lines`, $10^6$ by default), with an error that names the counts and points to the two forms whose size does not depend on $q$: the first-order generator lines of section 6.6 and the exact model itself (`MagicDetectorErrorModel` and its qxdem text). xtim has two caps instead, $v \le 12$ for the full split and $2^{12}$ candidates per fault. The enumerations visit only the candidates they count: the alternatives as the vectors $c \in \mathbb{F}_q^r$, named by the first Pauli of each in closed form, and the candidate lines of a record as the vectors with a leading 1. A record whose offset law mixes fully ($pq/(q-1) \ge 1$) is refused whatever `approximate_disjoint_errors` says, where xtim writes it as its disjoint law. A record costs its own law (section 6.2) and its lines. Every residue is below $q$ and every product is reduced at once, as everywhere in `sdim.magic`.

#### 21.12 Tests

| Formula | Test | Dimensions |
|---|---|---|
| The record laws against the statevector | `test_record_laws_are_the_statevector_laws` | 3, 5, 7 |
| The record laws of CCZ, CS, CH and TPP circuits (weighted axes, section 16) against the statevector | `test_records_of_the_weighted_gates_are_the_statevector_laws` | 3, 5 |
| Proposition 21.1, on random subspaces and on the records of circuits | `test_split_without_offset_is_exact`, `test_pattern_lines_of_circuits_are_exact_per_record` | 2, 3, 5, 7 |
| Proposition 21.2 with and without the omitted lines | `test_split_with_offset_and_its_omitted_lines`, `test_pattern_lines_of_circuits_are_exact_per_record` | 2, 3, 5, 7 |
| (21.4), (21.5) reduce to xtim's `erasure_q` | `test_offset_probability_reduces_to_xtim_at_q2` | 2 |
| Closed forms of (21.2), (21.4), (21.5) | `test_closed_forms_at_large_q` | the three large primes |
| Section 21.4: the kept lines and the dropped mass | `test_cutoff_keeps_the_light_lines_and_reports_the_rest` | 2, 3, 5 |
| The budget and its refusal, the weights of the alternatives and the mass of each gate | `test_budget_refuses_by_count_at_large_q`, `test_budget_on_candidate_lines_names_the_count`, `test_line_forms_at_large_q_with_a_table_and_a_left_out_row`, `test_left_out_row_names_the_first_pauli`, `test_each_alternative_has_its_weight_and_the_mass_adds_up` | 3, 5, 7 and the three large primes |
| Section 21.5 | `test_erasure_lines_are_the_records` | 3, 5, 7 |
| Proposition 21.3, its accuracy, and the refusal of a rotating channel of plain shifts | `test_solve_channel_recovers_independent_lines`, `test_solve_channel_keeps_small_lines_accurately`, `test_rotating_channel_of_plain_shifts_follows_stims_rule` | 2, 3, 5 |
| (21.5) without cancellation | `test_omitted_probability_has_no_cancellation` | 2, 3, 7 and the three large primes |
| Section 21.7 against Stim and xtim, from records and from circuits | `test_stim_text_of_clifford_circuits_is_stims_dem`, `test_colliding_lines_of_a_table_and_a_subgroup_are_merged_as_stim_does`, `test_detector_coordinates_are_stims`, `test_record_text_is_xtims_at_q2`, `test_circuit_text_is_xtims_at_q2` | 2 |
| Section 21.8 | `test_reject_list` | 3, 5 |
| Section 21.9 against xtim, verdicts and reasons | `test_canonical_report_is_xtims`, `test_canonical_report_of_an_sdim_circuit_counts_its_operations` | 2, 3 |
| Section 21.10 by hand, by the statevector, and in closed form | `test_absorbed_faults_by_hand`, `test_absorbed_alternatives_change_no_law`, `test_absorbed_faults_closed_form_at_large_q` | 3, 5, 7 and the three large primes |

All tests are in `tests/test_magic_dem_lines.py`. Laws are compared as exact arrays over the span of the record, not by sampling. The tests from circuits at $q = 2$ (`test_circuit_text_is_xtims_at_q2`, 26 cases) need the $q = 2$ model of section 19, which came from the branch `parity-qubit-t`. The xdem writer of section 23.2 also needs the operator model of section 5.4 (`magic.operator_model`, from the branch `parity-corrections`). The tests against a live xtim run when `SDIM_XTIM_PYTHON` names xtim's Python, and they compare with the stored files otherwise.

### 22. The output register and exact output fidelity

This section defines the output register of a circuit and the exact fidelity of its state with the noiseless output, shot by shot. It is the qudit version of xtim's `OUTPUT_QUBITS`, `RecordFidelity` and output-state helpers (`docs/usage.md`, sections "Post-selection and output fidelity", "Output state" and "Decoded fidelity", of [2]). The main result is that a noisy shot of an accepted circuit leaves an output whose fidelity with the noiseless output is $q^{-\rho}$ or 0, and that the extended model of a slightly larger circuit computes $\rho$ and the case by Proposition 14.1. No dense register enters, and no sum over residues.

We treat odd $q$ first. Section 22.9 gives $q = 2$.

#### 22.1 The output register

The output register is a list $O$ of distinct qudits, declared with `OUTPUT_QUBITS` (an annotation that every simulator skips) or passed by hand. We write $n_O$ for its size and $R$ for every other qudit of the normal form of section 1.4, the fresh qudits of the records and resets included. An output qudit is never measured. It may be reset, and then the output holds the last fresh qudit of its index. Let

$$\lvert\Psi\rangle = U\lvert 0\cdots 0\rangle$$

be the noiseless state at the end of the normal form, before the deferred measurements. The records are Paulis on $R$.

**Definition 22.1.** The noiseless output is pure and fixed when $\lvert\Psi\rangle = \lvert\varphi\rangle_O\otimes\lvert\chi\rangle_R$. Then the output is $\lvert\varphi\rangle$ for every record outcome of non-zero probability, because the records act on $R$.

**Definition 22.2.** A shot is a set of fired faults together with the values $x_D$ of the detectors and observables that it gave. Let $\rho_O$ be the state of the output given the faults and $x_D$, and let $P_c = \prod_{\nu\in O}X_\nu^{x_\nu}Z_\nu^{z_\nu}$ be a Pauli correction on the output, applied after the circuit. The fidelity of the shot is

$$F = \langle\varphi\rvert\,P_c\,\rho_O\,P_c^{\dagger}\,\lvert\varphi\rangle .$$

At $q = 2$ this is xtim's register fidelity, with one difference. xtim conditions on every measurement record, and we condition on the faults, the detectors and the observables. Section 22.6 gives the version that conditions on every record, and Proposition 22.5 shows that the two have the same mean under any post-selection on the detectors and observables.

#### 22.2 The Pauli stabilizers of the output

An output Pauli is $\widehat W(\mu)$ with a label $\mu$ supported on $O$ at the end. The backward sweep of section 5.1 reads it as a target: its shift $s_g(\mu) = [v_g, \mu]$ of each axis, its gauge row $\zeta_\mu$ and its phase $c_\mu$. All three are linear in $\mu$, so the sweep needs the $2n_O$ targets $Z_\nu$ and $X_\nu^{-1}$, $\nu\in O$, only. We read them as the records of an `M` and of an `M_X` of each output qudit appended after the last instruction, in two copies of the circuit. The columns of the two sweeps are matched by their gauge events.

**Proposition 22.1.** The labels $\mu$ on $O$ such that $\widehat W(\mu)$ has $\lvert\Psi\rangle$ as an eigenvector form the kernel of the linear map

$$\mu \mapsto \Big(\sum_g w_g\,s_g(\mu)\,\kappa_g\kappa_g^{\mathsf T},\ \ \zeta_\mu - \lambda\sum_g w_g\,s_g(\mu)\,b_g\,\kappa_g\Big). \tag{22.1}$$

On this kernel the eigenvalue of $\widehat W(\mu)$ is $\omega^{r(\mu)}$ with $r$ linear, and for $q \ge 5$ it is $r(\mu) = c_\mu - \sum_g w_g\,s_g(\mu)\,b_g^2/2$.

*Proof.* By section 7 with the weights of section 16, $\widehat W(\mu)$ has $\lvert\Psi\rangle$ as an eigenvector exactly when (D1) and (D2) hold. (D1) is the first component of (22.1). (D2) reads $\zeta_\mu = \lambda\sum_gw_gs_g(b_g + s_g/2)\kappa_g$, which is the second component plus the quadratic term $\frac{\lambda}{2}\sum_gw_gs_g^2\kappa_g$. Suppose (D1) holds and either form of (D2) holds. Then $\zeta_\mu$ is a combination of the rows $\kappa_g$, so $\widehat W(\mu)$ times a product of axes commutes with every stabilizer of $\lvert S\rangle$ and is a stabilizer up to a phase. Write that stabilizer as a product of the gauge generators of section 5.2 with exponents $\delta$. The axes commute with each other, so $s_g(\mu) = \kappa_g\cdot\delta$, and the quadratic term is $\frac{\lambda}{2}\big(\sum_gw_gs_g\kappa_g\kappa_g^{\mathsf T}\big)\delta$, which vanishes by (D1). So under (D1) the two forms of (D2) are equivalent, and the set is the kernel of (22.1). For two labels of the kernel the Paulis commute, since both have $\lvert\Psi\rangle$ as an eigenvector, so their Weyl operators multiply without a phase (section 1.3) and the eigenvalue exponents add. The value is the one of section 7, and its cubic term is $\sum_gw_gs_g^3/12 = \delta^{\mathsf T}\big(\sum_gw_gs_g\kappa_g\kappa_g^{\mathsf T}\big)\delta/12 = 0$. $\square$

The kernel is the Pauli stabilizer group of the output when the output is pure and fixed, since then $\widehat W(\mu)\otimes 1$ has $\lvert\varphi\rangle\otimes\lvert\chi\rangle$ as an eigenvector exactly when $\widehat W(\mu)$ has $\lvert\varphi\rangle$ as one. We write $s_O$ for its dimension. When $s_O = n_O$ the output is a stabilizer state.

#### 22.3 Undoing the rotations of the output

**Definition 22.3.** An undo is a list of output labels $v'_k$ with weights $w'_k$ such that every $\widehat W(v'_k)$ commutes with every axis and with every other $\widehat W(v'_l)$. The extended circuit appends, after the last instruction, the rotations $T_{\widehat W(v'_k)}^{-w'_k}$. They commute, so their order does not matter.

The extended circuit is in the commuting class whenever the circuit is. Its new axes are at the end, so the sweep reads them from the output targets of section 22.2: the axis of $\widehat W(v'_k)$ has the gauge row $\zeta_{v'_k}$, the phase $b = c_{v'_k}$, the row $\mathrm{img}$ given by $[o_j, v'_k]$ on each target $j$, and a fault $p$ shifts it by $[v'_k, p]$, which is the response of the target $\widehat W(v'_k)$ to the fault. A detector or an observable is an operator on $R$, so it does not see a new axis, and its determinism test and its value do not change.

**Proposition 22.2.** If the extended circuit has $n_O$ independent output labels $\mu_1, \dots, \mu_{n_O}$ in the kernel (22.1), with the axes of the circuit and of the undo, then the noiseless output is pure and fixed, and

$$\lvert\varphi\rangle = \prod_k T_{\widehat W(v'_k)}^{\,w'_k}\,\lvert S_O\rangle,$$

where $\lvert S_O\rangle$ is the stabilizer state on $O$ of the Paulis $V_k = \widehat W(\mu_k)$ with their noiseless values $r_k$.

*Proof.* Let $R_O = \prod_kT_{\widehat W(v'_k)}^{w'_k}$, an operator on $O$. The extended circuit ends in $\lvert\Psi'\rangle = R_O^{-1}\lvert\Psi\rangle$. Its rotations commute, so Proposition 22.1 applies to it, and every $V_k$ has $\lvert\Psi'\rangle$ as an eigenvector with eigenvalue $\omega^{r_k}$. The projector on that joint eigenspace is $\lvert S_O\rangle\langle S_O\rvert\otimes 1_R$, since $n_O$ independent commuting Paulis on $n_O$ qudits fix one state. So $\lvert\Psi'\rangle = \lvert S_O\rangle\otimes\lvert\chi\rangle$ for some $\lvert\chi\rangle$, and $\lvert\Psi\rangle = R_O\lvert S_O\rangle\otimes\lvert\chi\rangle$. $\square$

The proposition holds for any undo, however it was found. `sdim.magic` builds one as follows, and checks the hypothesis of the proposition afterwards.

1. If the circuit alone has $s_O = n_O$, the undo is empty.
2. Otherwise we take the rotations through their action on $\lvert S\rangle$. By section 5.2 they multiply the component of $\lvert S\rangle$ with gauge values $u$ by $\prod_gt(b_g + \kappa_g\cdot u)^{w_g}$, whose cubic part is $C(u) = \frac{\lambda}{6}\sum_gw_g(\kappa_g\cdot u)^3$. The difference $C(u + n) - C(u)$ is affine in $u$ exactly when $\sum_gw_g(\kappa_g\cdot n)\kappa_g\kappa_g^{\mathsf T} = 0$, and we call the space of these translations $N_C$. We project every row $\kappa_g$ along $N_C$, with pivots first on the columns that no output target reads, group the axes by their projected rows and add up their weights within each group.
3. A group whose weight $w$ has $\lambda w \equiv 0 \pmod q$ adds no cubic phase and needs no undo. For each other group we look for an output label that commutes with every axis and whose projected gauge row is the projected row of the group. It becomes an undo axis with the weight of the group. A group without such a label is left alone: its rotation may act on the rest only.
4. We check that the undo axes commute with each other and that the extended circuit has $s_O = n_O$.

The projection of item 2 is where an undo can differ from the rotations as the circuit writes them. In a cultivation circuit the `T_INV` layer before a check and the `T` layer after it have different gauge rows in the normal form, which differ in the gauge columns of the check. When these columns lie in $N_C$, the two layers project to the same rows with opposite weights, and the undo keeps only the rotation that the injection left on the output. This is the T-count reduction that xtim performs before it localizes its axes. The construction is a search, and only the check of item 4 decides whether an undo is accepted.

When the undo of items 2 and 3 fails the check of item 4, we search again, first with the axes that do not act on the output added to the cubic form of item 2, and then with the rows grouped as they are, without the projection along $N_C$. The first search finds the undo of a code switch, where some axes of a transversal T have no image on the output and still enter the cubic form. The second finds the undo of a transversal CCZ on the $[[8,3,2]]$ cube code. There every gauge column is read by the output, $N_C$ holds a translation that the output tells apart, and the projection sends the row of one of the eight T gates to zero. Each undo is checked by item 4, so the order of the searches changes only which undo is returned, never whether the output is accepted wrongly.

#### 22.4 The strict contract

A circuit and an output register are accepted for fidelity when the following hold:

1. no `M` and no `M_X` acts on an output qudit (refused as `RF_RECORD_ON_OUTPUT`),
2. the circuit is accepted by `sdim.magic` (section 8),
3. the construction of section 22.3 finds an undo for which the extended circuit has $s_O = n_O$ (refused as `RF_OUTPUT_NOT_STRICT`, with the directions on the output that stay open).

By Proposition 22.2 the noiseless output of an accepted circuit is pure and fixed. A circuit without an output register is refused as `RF_NO_OUTPUT`. The contract asks nothing of the rest. Magic on the rest is allowed, because the fidelity of section 22.5 conditions on detectors and observables, which are deterministic. xtim's strict contract asks that one side be a stabilizer state ($s_O = n_O$ or $s_R = n_R$ in its Theorem 1), and its fidelity conditions on every record (section 22.6).

#### 22.5 The exact fidelity of a shot

**Theorem 22.3.** Take an accepted circuit with its undo and the Paulis $V_k$ of Proposition 22.2. In the extended circuit, let the detectors of section 14 be the detectors and observables of the circuit, and let its observables be the $V_k$, read as shifts from their noiseless values $r_k$. Let a shot have the fault set $\mathcal F$, the values $x_D$ and the correction $P_c$. Let $\mathcal F_c$ be $\mathcal F$ together with the fault $P_c$ after the last instruction of the circuit, before the undo. By Proposition 14.1, given $\mathcal F_c$ and $x_D$ the shifts of the $V_k$ are uniform on a coset $\ell + \pi_LK^0$ of dimension $\rho$. Then

$$F = q^{-\rho}\ \ \text{if } 0 \in \ell + \pi_LK^0, \qquad F = 0 \ \ \text{otherwise}.$$

*Proof.* The correction is a Pauli on the output applied after the circuit, so the state $P_c\rho_OP_c^{\dagger}$ is the output of the circuit with the fault $P_c$ after its last instruction, given the same $x_D$: that fault commutes with the records, which act on $R$, and changes no detector or observable. The undo rotations come after every fault, and they act on $O$ alone. So the output of the extended circuit with the faults $\mathcal F_c$, given $x_D$, is $R_O^{-1}P_c\rho_OP_c^{\dagger}R_O$, and by Proposition 22.2

$$F = \langle S_O\rvert R_O^{-1}P_c\rho_OP_c^{\dagger}R_O\lvert S_O\rangle = \mathrm{Tr}\Big(\prod_k\Pi^{V_k}_{r_k}\;R_O^{-1}P_c\rho_OP_c^{\dagger}R_O\Big),$$

the probability that every $V_k$ reads its noiseless value. The extended circuit is accepted: its axes commute, its detectors and observables are deterministic as in the circuit, and the $V_k$ are deterministic by construction. So the theorem of section 8 gives the joint law of the detectors, the observables and the $V_k$ under $\mathcal F_c$, and Proposition 14.1 its conditional law given $x_D$: every point of $\ell + \pi_LK^0$ has probability $q^{-\rho}$ and every other point probability 0. The shift 0 is the event that every $V_k$ reads $r_k$. $\square$

The fidelity is therefore $q^{-\rho}$ or 0, as for a stabilizer state, even when the output carries magic: after the undo the noisy output is a Clifford error on a stabilizer state. The hypothesis of Proposition 14.1 is the fault set itself, not a decoder's guess, and the correction enters as one more fault. `sdim.magic` evaluates the theorem with `ExactCorrector` on the extended model, with the reference prediction $p_0 = 0$: the prediction is $p_0$ exactly when $0$ lies in the support, and its rank is $\rho$.

The rows of the extended model are rows of the sweep of section 22.2. The axis of an undo rotation has the rows of the target $\widehat W(v'_k)$, and its entries $\tau$ are the responses of that target to the unit faults. The fault $P_c$ is a combination of the unit faults $X_\nu$ and $Z_\nu$ after the last instruction, whose rows are the responses of the output targets: $[o_j, p]$ for the $V_k$ and $[v'_k, p]$ for the undo axes, and nothing else.

#### 22.6 Conditioning on every record

xtim's `RecordFidelity` conditions on the outcome of every record, not only on the detectors and observables. The records that are not combinations of detectors and observables are random without noise. Their law needs the following extension of section 6.

**Proposition 22.4.** Let some targets be commuting Paulis at the end, deterministic or not, and suppose that (D1) holds for every combination $J$ of them whose gauge row $\zeta_J$ is a combination of the rows $\kappa_g$. Then for every fault set with totals $(F, T)$ their joint law is the image of the uniform law of the gauge values $u$ under

$$x_j(u) = x^0_j + \zeta'_j\cdot u + \lambda\sum_gw_gT_g\,\mathrm{img}_{gj}\,(\kappa_g\cdot u), \qquad \zeta'_j = \zeta_j + \lambda\sum_gw_g\,b_g\,\mathrm{img}_{gj}\,\kappa_g, \tag{22.2}$$

with $x^0_j = r_j + F_j + \lambda\sum_gw_gT_g(T_g/2 + b_g)\,\mathrm{img}_{gj}$ and constants $r_j$ that do not depend on the faults. For a deterministic target $\zeta'_j = 0$ and (22.2) is (6.4).

*Proof.* We follow section 6.5. The characteristic function at $J$ is $\omega^{[o_J,P] - \sum_g\eta_gs_g^2/2}\langle\Psi\rvert O^JQ^{-e}\lvert\Psi\rangle$ with $s_g = [v_g, o_J]$ and $e_g = \eta_gs_g$. If $o_J$ is not a stabilizer of $\lvert S\rangle$ times axes, which is $\zeta_J \notin \mathrm{span}\{\kappa_g\}$, the expectation is 0, and so is the average of $\omega^{J\cdot x(u)}$, whose coefficient of $u$ is $\zeta_J$ plus a combination of the $\kappa_g$. Otherwise the proof of section 7 writes the expectation as an average over $u$ of $\omega^{\Phi_J(u)}$ with $\Phi_J$ of degree at most two. Its quadratic part is the matrix of (D1) for $J$, which vanishes. Its coefficient of $u$ is $\zeta_J - \lambda\sum_gw_gs_g(T_g + b_g + s_g/2)\kappa_g$, where $\sum_gw_gs_g^2\kappa_g$ vanishes by (D1) as in the proof of Proposition 22.1. With $s_g = -\sum_jJ_j\mathrm{img}_{gj}$ this is $\sum_jJ_j$ times the coefficient of $u$ in (22.2). A law whose characteristic function is $\omega^{\text{linear}}$ times the average of $\omega^{\text{linear}(u)}$ is the image of the uniform law under an affine map, and its constant is fixed on the support. For the deterministic targets it is the offset (6.1). $\square$

At $q = 2$ the law of section 19 takes the place of section 6.

**Proposition 22.7.** At $q = 2$ let some targets be commuting Paulis at the end, deterministic or not, and suppose that (D1) of Theorem 19.2 holds for every combination $J$ of them whose gauge row $\zeta_J$ is a combination of the rows $\kappa_g$. Then for every fault set with totals $(F, T)$ their joint law is uniform on an affine space, the coset of the annihilator of

$$\Lambda_F = \Big\{J : \zeta_J \in \mathrm{span}\{\kappa_g\},\ \ \ell_F(J) = 0\Big\}, \qquad \ell_F(J) = D_2(J) + \sum_{g:\ w_g,\ T_g\ \text{odd}}(J\cdot\mathrm{img}_g)\,\kappa_g, \tag{22.3}$$

where $D_2(J) = \zeta_J + \sum_{g\in A_J,\ w_g\equiv 2}\kappa_g + \sum_{g\in A_J\ \text{odd}}b_g\kappa_g + \frac12\sum_{g\in A_J\ \text{odd}}w_g\kappa_g$ is the vector of (D2) for $J$, with $A_J = \{g : J\cdot\mathrm{img}_g = 1\}$.

*Proof.* As in the proof of Theorem 19.1, $\mathbb{E}(-1)^{J\cdot x}$ is a phase times $\langle\Psi\rvert O^JQ^{B_J}\lvert\Psi\rangle$, where $B_J$ holds the axes of $A_J$ with odd $\eta_g$, that is with $w_g$ and $T_g$ odd. If $\zeta_J$ is not a combination of the rows $\kappa_g$, this is 0. Otherwise the proof of Theorem 19.2, with $O^JQ^{B_J}$ in place of $O_j$, writes it as a phase times $\mathbb{E}_u\,i^{\Phi(u)}$, where $\Phi$ is the exponent of that proof plus $2\sum_{g\in B_J}(b_g + \kappa_g\cdot u)$. By (D1) its quadratic part vanishes and its coefficients of $u$ are even, and the halved coefficients are the entries of $\ell_F(J)$. So the characteristic function has modulus 1 on $\Lambda_F$ and vanishes elsewhere. $\Lambda_F$ is a subspace: the combinations with $\zeta_J$ in the span form a subspace on which (D1) holds, $D_2$ is linear there by the proof of Proposition 22.6, and the second term of $\ell_F$ is linear. On $\Lambda_F$ each variable $(-1)^{J\cdot x}$ is constant almost surely, so the characteristic function is a character there, and the law with it is uniform on a coset of $\Lambda_F^{\perp}$. $\square$

At odd $q$, (22.2) says the same with $\Lambda_F$ the kernel of $J \mapsto \sum_jJ_j\big(\zeta_j + \lambda\sum_gw_g(b_g + T_g)\,\mathrm{img}_{gj}\,\kappa_g\big)$, the coefficient of $u$ in $J\cdot x(u)$. In both cases $\Lambda_F$ is the space of combinations whose value the faults fix, and it depends on the faults only through the rotation totals $T_g$.

**Theorem 22.8.** Suppose that the records and the $V_k$ of the extended circuit satisfy the hypothesis of Proposition 22.4 (Proposition 22.7 at $q = 2$). Let a shot have the faults $\mathcal F$, the records $m$, and the shifts $x_V$ of the $V_k$ from their noiseless values, drawn together. Then its fidelity given $\mathcal F$ and $m$ is

$$F = q^{-(n_O - \mathrm{rank}\,\pi_V\Lambda_F)}\ \ \text{if } J_V\cdot x_V = 0 \text{ for every } J \in \Lambda_F, \qquad F = 0 \ \ \text{otherwise},$$

where $J_V$ is the part of $J$ on the $V_k$ and $\pi_V$ takes it.

*Proof.* Given $\mathcal F$, the pair $(x_R, x_V)$ is uniform on $a + \Lambda_F^{\perp}$ for some point $a$. Given $x_R = m$, the shifts are uniform on $x_V + W$, where $x_V$ is the drawn point and $W = \{w : (0, w) \in \Lambda_F^{\perp}\} = (\pi_V\Lambda_F)^{\perp}$, of dimension $n_O - \mathrm{rank}\,\pi_V\Lambda_F$. By the proof of Theorem 22.3, $F$ is the probability that every $V_k$ reads its noiseless value, the shift 0. It lies in $x_V + W$ exactly when $x_V \in W$, that is when $J_V\cdot x_V = 0$ for every $J \in \Lambda_F$, and then it has probability $q^{-\dim W}$. $\square$

The drawn shifts $x_V$ suffice for the uncorrected fidelity. `RecordFidelity` computes $\Lambda_F$ once per pattern of rotation totals. At $q = 2$ it reads the records from the circuit with the correction channels of the extended circuit before the undo, so that section 17 merges the same gates in both. A correction that rotates no axis of the undo adds its row $f$ to $x_V$. For a rotating correction at odd $q$, replay uses the shot's coins and draws fresh coins for the missing gauge columns. At $q=2$ it uses the signed record law below. Both require shots with coins (`RF_CORRECTION_ROTATES_OUTPUT` otherwise). The hypothesis needs (D1) for the record combinations in the span of the rows $\kappa_g$. A record whose law is not uniform on a coset, such as an `M_X` of a qudit in the state $T\lvert+\rangle$, fails it and is refused as `RF_BORN_RECORD`. Conditioning on such a record needs sums of cubic phases, which xtim evaluates and sdim does not.

Decisions. A `DECISION` record is a combination of records that may be random without noise. `OutputFidelity.sample` draws the decisions of a circuit with the rest of each shot: the decision model of section 24 runs on the extended circuit without its correction channels, with the circuit's detectors and observables as detectors and the $V_k$ as observables, so one draw gives the detectors, the shifts $x_V$ and the decisions from their joint law, with the fired faults. The faults are mapped onto the rows of the model of section 22.5 by their unit fault (noise gate, qudit, kind), and a fault that changes only decisions has no row there. Both models are built unmerged for this, so that each row is one unit fault. Theorem 22.8 then reads the drawn $x_V$, and on a circuit whose only random record is a decision, the fidelity given every record is a function of the faults and the decision value, which the tests check against the statevector. A decision whose law is not uniform on a coset is refused by the decision model (`BORN_DECISION`, and `QUBIT_ROTATED_DECISION` at $q = 2$ for a random decision that reads a T axis).

The extended circuit keeps the correction probes separate from physical
noise, even for equal rank-one effects. Only the physical mechanisms may
merge. The probes follow them in circuit order, so setting their sampling
probabilities to zero cannot change a physical error rate.

**Qubit replay.** The choice of offset in (19.12) can change when a
correction rotates the undo. Preserving the syndrome alone fixes the
distribution for one correction, but need not give compatible answers to
several queries on the same records. Instead condition on the original
syndrome $D$ (including deterministic logical shifts) and $x_V$ first.

Use independent rows of $\kappa$ as coordinates for the axis label $t$.
For a parity in $K'$ of Proposition 22.7, let $a$ be its anticommutations
with the axes, restricted to those pivots. This determines the action on
all axes: a dependency of the rows is a stabilizer up to sign and commutes
with the parity by (19.9). In these coordinates the parity translates $t$
by $a$ and multiplies by $i^p(-1)^{h\cdot t}$, where $h=\ell_F$ and $p$
includes twice the observed bit. Following it by $(k,b,r)$ gives
$(h+k,a+b,p+r+2a\cdot k)$, with phase modulo four. The cross term is
essential. Squaring gives $p\bmod 2=a\cdot h$. For a target deterministic
without noise, $h$ starts at zero and $p$ at twice the XOR of its direct
flip and observed shift. Each hit axis with $T_g=1$ adds
$w_g(1-2b_g)$ to $p$ and, for odd weight, $\kappa_g$ to $h$, by (19.5).

Eliminate the signed rows of $D,x_V$ by $h$, then insert the record-only
basis of $K'$. A dependent row must reduce to phase zero. An independent
row has a fair sign since its character vanishes, even after conditioning
on the previous rows. The unknown constant phase and direct record flip
are absorbed into that sign: neither changes under a later output Pauli.
Keep only the resulting record rows when inserting corrected $V$.
The old and corrected output measurements need not commute. Any compatible
representative of the new shifts suffices by Theorem 22.8; it is not a
sample of the corrected measurements. Reusing an integer evaluation seed
on the original shot array selects the same conditional record completion
by shot index regardless of order, duplicates or correction. With no seed
each call can draw a different completion.

Independent logical bits. With `allow_independent_observables=True`, a
qubit circuit without decisions may have random logical readouts $R$.
On the full extended circuit, let $B$ be all other targets, including the
undone output. Require their noiseless determinism. Let $W$ be the span
of the gauge rows of $B$ and the true $\kappa_g$ of all axes with a
nonempty image on any target. Require the gauge rows of $R$ to increase
the rank of $W$ by $|R|$. For any parity involving a nonempty subset
of $R$, every Pauli term obtained by conjugation through the rotations
has a nonzero gauge flip: the contributing axes have nonempty image
and cannot cancel the gauge row of the parity. Pauli faults change the
signs, not the possible labels. Hence all these Walsh coefficients vanish
for each fault set and output correction. The joint law factors into
independent uniform bits on $R$ and the marginal on $B$.

Only $B$ enters the deterministic error model. The returned shots retain
the raw bits of $R$ in their original order. This does not relax the
record-law test for `RecordFidelity` or permit a random detector.

**Proposition 22.5.** Let the correction $P_c$ be a function of $x_D$, and let $A$ be an event that reads only $x_D$. Then the fidelity of Definition 22.2 and the fidelity given every record have the same mean given $A$.

*Proof.* Write $m$ for the values of all records and $F_{\text{records}}(\mathcal F, m)$ for the fidelity of the output state given the faults and $m$, with the same $P_c$. Given $\mathcal F$, the records determine $x_D$, so the state of the output given $\mathcal F$ and $x_D$ is the mixture

$$\rho_O = \sum_m p(m\mid\mathcal F, x_D)\,\rho_O(\mathcal F, m)$$

over the record values compatible with $x_D$. The fidelity $\langle\varphi\rvert P_c\,\rho\,P_c^{\dagger}\lvert\varphi\rangle$ is linear in $\rho$ and $P_c$ is the same for every term, so $F = \sum_mp(m\mid\mathcal F, x_D)\,F_{\text{records}}(\mathcal F, m) = \mathbb{E}[F_{\text{records}}\mid\mathcal F, x_D]$. The event $A$ is a function of $x_D$, so the tower property gives

$$\mathbb{E}[F_{\text{records}}\mid A] = \mathbb{E}\big[\mathbb{E}[F_{\text{records}}\mid\mathcal F, x_D]\mid A\big] = \mathbb{E}[F\mid A]. \qquad\square$$

The proof uses only that both fidelities are evaluated on shots drawn from the same joint law of faults and records, with the same correction. A correction that reads a record outside the detectors and observables breaks it, because then $P_c$ differs between the terms of the mixture. The two fidelities differ shot by shot when a random record carries information about the gauge value of a rotated axis that the output sees. The reference code `tests/_magic_output_reference.py` evaluates Proposition 22.4 separately, and the tests check Theorem 22.8 against the statevector per record outcome at $q = 2, 3$ and 5.

#### 22.7 The output state

The helpers describe the noiseless output on qudits that the caller names, as xtim's do.

1. `output_candidates(circuit)` lists the qudits that some gate acts on and that no `M`, `M_X` or `RESET` acts on after their last gate, in increasing order.
2. `output_state(circuit, qudits)` returns `rotations`, the undo of section 22.3 as pairs (Pauli product, weight) with $\lvert\varphi\rangle = \prod_kT_{\widehat W(v'_k)}^{w'_k}\lvert S_O\rangle$, `pauli_stabilizers`, a basis of the kernel (22.1) of the circuit, which is the Pauli stabilizer group of $\lvert\varphi\rangle$, and `clifford_paulis`, output Paulis that complete it to the stabilizer group of $\lvert S_O\rangle$. Every Pauli comes with the exponent $r$ of its eigenvalue $\omega^r$. The stabilizers are in reduced row echelon form on the matrix of their labels, X parts before Z parts and qudits in increasing order.
3. `output_is_deterministic(circuit, qudits)` answers True when the construction of section 22.3 succeeds. It answers False when an output Pauli is fixed by the records but not by the state alone: its value then depends on the record outcomes, so the output is not fixed. Otherwise it refuses with `RF_OUTPUT_UNDECIDED`.

The split of $\lvert\varphi\rangle$ into rotations and a stabilizer state is not unique, as in xtim: $T^{-1}\lvert+\rangle$ is also a rotation about another axis of another stabilizer state.

#### 22.8 Frames

The frame of a Pauli $\widehat W(\mu)$ at the end is a combination $\sum_i\alpha_im_i$ of records such that $\widehat W(\mu)$ times the product of the records with exponents $-\alpha_i$ is deterministic. Its value is then a known function of the records. `extract_frame(circuit, operator)` returns $\alpha$. The frame exists exactly when the linear map (22.1), extended by the record targets with unknown coefficients $\alpha$, has a solution with coefficient 1 on $\widehat W(\mu)$, and it is unique up to deterministic record combinations. We return the solution reduced by these, so that it reads the earliest records. An output Pauli with a frame and without a deterministic value is the certificate of item 3 of section 22.7. Adding the Pauli feedback $X^{-\alpha}$ or $Z^{-\alpha}$ that undoes it closes the frame, as in xtim.

xtim's `extract_frame` is defined on its bare-state model and differs from this in three ways. It returns an empty frame for a Pauli whose expectation no record controls, a magic direction included, such as $Z$, $X$ or $Y$ on $T\lvert+\rangle$, where we refuse because no records fix the value. On `H 0; T 0; CX 0 1; M 1` it returns an empty frame for $Z_0$, although $Z_0$ equals $(-1)^m$ for the record $m$ on every branch, which our frame says. Its minimal frame is the reduction in its own echelon basis of records, and ours reduces toward the earliest records. Neither has the fewest records in general.

#### 22.9 The qubit case

At $q = 2$ the definitions are xtim's. Definition 22.2 is the register fidelity of `RecordFidelity` with the conditioning of section 22.6 replaced by the faults, detectors and observables. The rotations $T_P$ of `output_state` are xtim's $\exp(-i\pi/8\,P)$ up to a global phase, with the eigenspace $-1$ of the Hermitian Weyl operator $P$ receiving $e^{i\pi/4}$ (section 16.2). Propositions 22.2 and Theorem 22.3 use only that the extended circuit is accepted, that its law is uniform on a coset and Proposition 14.1, so they hold at $q = 2$ with the determinism test and the law of section 19 in place of sections 7 and 6.

The kernel (22.1) changes. At $q = 2$ a label $\mu$ is read mod 2, and we write $A_\mu = \{g : \mathrm{img}_g(\mu) = 1\}$ for the axes that $\widehat W(\mu)$ does not commute with. By Theorem 19.2, $\widehat W(\mu)$ has $\lvert\Psi\rangle$ as an eigenvector exactly when (D1) and (D2) of that theorem hold for $\mu$. (D1) is linear in $\mu$, because $A_{\mu + \mu'}$ is the symmetric difference of $A_\mu$ and $A_{\mu'}$ and the matrix is counted mod 2. (D2) is not linear on all labels. Its term $\frac12\sum_{g\in A_\mu\ \text{odd}}w_g\kappa_g$ is taken over the integers, and under the symmetric difference it changes by the cross term $\sum_{g\in A_\mu\cap A_{\mu'},\ w_g\ \text{odd}}\kappa_g$ mod 2.

**Proposition 22.6.** At $q = 2$ let $K'$ be the labels $\mu$ on $O$ for which (D1) holds and $\zeta_\mu$ is a combination of the rows $\kappa_g$. $K'$ is a subspace, (D2) is linear on it, and the Pauli stabilizers of $\lvert\Psi\rangle$ on $O$ are the kernel of (D2) on $K'$.

*Proof.* $K'$ is the intersection of the kernel of (D1) with the preimage of a subspace under the linear map $\mu \mapsto \zeta_\mu$. Take $\mu, \mu' \in K'$. As in the proof of Proposition 22.1, $\widehat W(\mu')$ times a product of axes is a stabilizer of $\lvert S\rangle$ up to a phase, with exponents $\delta'$ over the gauge generators, and the axes commute, so $\mathrm{img}_g(\mu') = \kappa_g\cdot\delta'$. The cross term is then

$$\sum_{g\ \text{odd}}\mathrm{img}_g(\mu)\,\mathrm{img}_g(\mu')\,\kappa_g = \Big(\sum_{g\in A_\mu\ \text{odd}}\kappa_g\kappa_g^{\mathsf T}\Big)\delta' = 0$$

by (D1) for $\mu$. The other terms of (D2) are linear in $\mu$. Every label with $\lvert\Psi\rangle$ as an eigenvector satisfies (D1) and (D2), and (D2) puts $\zeta_\mu$ in the span of the rows, so it lies in $K'$. $\square$

So we compute a basis of $K'$ by elimination, evaluate (D2) on each basis vector and take the kernel of the resulting matrix. The values (19.14) are not linear in the label, since $c'_\mu$ is a residue mod 4 and products of commuting qubit Paulis carry signs (19.1). We read the value of each generator as the noiseless value of an observable that measures it at the end of the extended circuit. At $q = 2$ the signs of the axes form one sign function over all of them (section 19.4), so we do not write the rows of the undo axes by hand as in section 22.5. We append the undo to the circuit as `TPP` and `SPP` gates, measure each $V_k$ with a fresh ancilla, add a depolarizing channel on each output qubit before the undo for the correction (its probability is set to 0 in the model), and let the sweep of section 19 build the extended model. A correction fault that commutes with every $V_k$ and every undo axis changes nothing, and the model keeps no row for it.

The undo of section 22.3 groups the axes by their rows modulo $N_C$, the translations of the gauge values that change the phases of the rotations by the phase of a Pauli only. At odd $q$ this is the condition of item 2, since the derivative of the quadratic part of the phases is affine. At $q = 2$ the rotations multiply the component of $\lvert S\rangle$ with gauge values $u$ by $\zeta^{f(u)}$ with $f(u) = \sum_gw_g[b_g\oplus\kappa_g\cdot u] \bmod 8$, and every degree of $f$ can be non-Clifford ($T\lvert+\rangle$ has $f(u) = u$). Translating by $n$ gives

$$f(u\oplus n) - f(u) = \sum_{g:\ \kappa_g\cdot n = 1}w_g\big(1 - 2[b_g\oplus\kappa_g\cdot u]\big).$$

With $[a_1\oplus\cdots\oplus a_m] = \sum_ia_i - 2\sum_{i<i'}a_ia_{i'} + 4\sum_{i<i'<i''}a_ia_{i'}a_{i''} \bmod 8$ for bits, its coefficient of $u_k$ is $-2\sum w_g(1 - 2b_g)\kappa_{gk}$, its coefficient of $u_ku_l$ is $4\sum w_g(1 - 2b_g)\kappa_{gk}\kappa_{gl}$, both over the axes with $\kappa_g\cdot n = 1$, and its cubic terms vanish mod 8. It is a constant plus $4$ times a linear form, the phase of a Pauli, exactly when the first coefficients are multiples of 4 and the second multiples of 8, that is when

$$\sum_{g:\ w_g\ \text{odd}}(\kappa_g\cdot n)\,\kappa_g\kappa_g^{\mathsf T} = 0 \quad\text{over } \mathbb{F}_2,$$

diagonal included. This is the condition of item 2 with the weights read mod 2. The groups add their weights mod 8, and a group of even weight is a Clifford rotation and needs no undo. The check of item 4 decides as before.

#### 22.10 Cost

1. Rows. Two sweeps of section 5.1 with the $2n_O$ output targets added. An output target lives from the end back to the preparations it reaches, so it costs the pairs it meets, as a detector does.
2. Stabilizers and undo. The kernel (22.1) is an elimination on $2n_O$ columns over the gauge columns of the axes that the output sees, with (D1) written on pairs of columns as in section 11. $N_C$ is a null space over the gauge columns of the runs with a net weight. Nothing depends on $q$.
3. Per shot. The cost of section 14.5 for the extended model, with the faults of the shot as the hypothesis and at most $2n_O$ more entries for the correction. A shot without faults, without a correction and with the noiseless detector values has $F = 1$ and costs nothing.
4. At $q = 2$. Two more sweeps: one of the circuit with the undo appended, for the check of item 4 of section 22.3, and one of the extended circuit, which has $n_O$ more ancillas, one per $V_k$.

Every number is a residue below $q < 2^{31}$, and every inverse is a modular inverse.

#### 22.11 Tests

The tests are in `tests/test_magic_output.py`. The statevector is `tests/_statevector.py`, and `tests/_magic_output_reference.py` is a second implementation of sections 22.3 and 22.6 written with dictionaries, which the tests read only.

| Formula | Test | Dimensions |
|---|---|---|
| Theorem 22.3 for every single fault of random strict circuits, each Pauli of each noise gate, against the statevector per detector and observable outcome, with a random Pauli correction on half of them | `test_fidelity_matches_the_statevector_for_every_single_fault` | 2, 3, 5, 7 |
| Theorem 22.3 for pairs of faults | `test_fidelity_matches_the_statevector_for_pairs_of_faults` | 2, 3, 5 |
| Theorem 22.3 with a Pauli correction, which undoes a Pauli fault after a T gate | `test_a_correction_undoes_a_pauli_on_a_magic_output` | 5 |
| Proposition 22.4 and the fidelity given every record, by the reference code, for a fault before and after a T gate | `test_reference_t_state_with_faults_before_and_after_the_gate` | 5 |
| Proposition 22.4 per record outcome against the statevector | `test_reference_conditioned_on_every_record_matches_the_statevector` | 3, 5, 7 |
| Proposition 22.1, Proposition 22.2 and section 22.7: the state built from `output_state` equals the noiseless output, and `output_is_deterministic` agrees with the statevector, and Proposition 22.6 at $q = 2$ | `test_helpers_match_the_statevector` | 2, 3, 5, 7 |
| Section 22.8: the frame of `extract_frame` fixes the Pauli on every branch | `test_extract_frame_matches_the_statevector` | 2, 3, 5 |
| Every refusal of section 22.4 and of the helpers | `test_every_named_refusal` | 5 |
| The closed forms of a T state: $F = 1/q$ for $X$ after the gate, 0 for $Z$, 1 for $X$ before it | `test_closed_forms_at_large_q` | 65537, 1000003, 2147483629 |
| A checked T state: $F = 1$ exactly when the check reads 0 | `test_a_checked_magic_state_at_large_q` | 65537, 1000003, 2147483629 |
| The correction from observables and xtim's names | `test_correction_from_observables_and_the_xtim_names` | 5 |
| `output_state` against xtim's on its ten examples with an output register, seven of them with Pauli feedback: the same Pauli stabilizers with the same signs, and the same state $R\lvert S\rangle$, built from Paulis on up to 19 qubits | `test_output_state_matches_xtim_on_its_examples` | 2 |
| Theorem 22.8 per record outcome and per drawn shift of the $V_k$, against the statevector, with Born records refused | `test_record_fidelity_matches_the_statevector_given_every_record` | 2, 3, 5 |
| Theorem 22.8 where a record tells about the output (a rotation about $Z_0Z_1$ left by a fault and a random `M_X 1`): $F$ is $1/q$ given the detectors and 0 or 1 given the record, per record outcome against the statevector | `test_a_record_that_tells_about_the_output` | 2, 3, 5 |
| Decisions drawn with the output by the decision model: the fidelity given every record is a function of the faults and the decision, and the statevector's for one unit fault | `test_decisions_are_drawn_with_the_output` | 2, 3, 5 |
| The replay of a correction that rotates the undo with the shot's coins, and Proposition 22.5 under a fixed correction | `test_a_correction_that_rotates_the_undo_is_replayed_with_the_coins`, `test_the_two_fidelities_have_one_mean_under_a_fixed_correction` | 2, 3, 5 |
| Proposition 22.5 and Theorem 22.8: the mean of $1 - F$, the acceptance and the fraction of shots with each value of $F$ given every record against xtim's `RecordFidelity` on `cultivation_d3_faithful`, `miniature_oracle`, `distillation_15_1_3` and the two code switching examples without `OBSERVABLE_INCLUDE` at noise 0.01, and on the two cultivations at $d = 5$ at noise 0.001, within 5 standard errors | `test_mean_output_infidelity_matches_xtim` | 2 |
| A random observable is refused by default (`NONDETERMINISTIC_DETECTOR`). With `allow_independent_observables=True`, both original code switching circuits retain L0. The noiseless CCZ state has $F = 1$ | `test_a_random_observable_is_refused_by_name`, `test_full_switching_fidelity_with_an_independent_logical_bit`, `test_a_noiseless_ccz_state_has_fidelity_one` | 2 |
| The vector of $R\lvert S\rangle$ built from Paulis is the dense one | `test_the_qubit_state_builder_matches_the_dense_one` | 2 |
| The same against xtim itself, where `SDIM_XTIM_PYTHON` is set | `test_output_state_matches_live_xtim` | 2 |

### 23. xtim's xdem files at q = 2

xtim writes its extended detector error model as an xdem file (`docs/xdem.md` of [2], sections 1 and 2), and its `XdemSampler` samples, decodes and scores from the file alone. This section maps the file to sdim's model at $q = 2$ (section 19) and its operator form (section 5.4), and back, and proves that the two have the same law. `sdim._magic_xdem` implements it: `read_xdem` and `XdemModel.from_file` read a file, and `detector_error_model_text(circuit, format="xdem")` writes one. At odd $q$ sdim writes its own text (`MagicDetectorErrorModel`, qxdem), which holds the same objects with residues mod $q$.

#### 23.1 The file

An xdem file is a Stim DEM with three additions when some fault rotates:

```
xdem 1 detectors <D> observables <O> gauge <r> hidden <m> tc <t>
# xdem absorbed faults=<N> mass=<p>
axis Q<a> [sign -] [img <D.. L..>] [gauge <g..>] [hidden <h..>]
error(<p>) <targets> [x <Q..>] [rot <±Q..>] [late <±Q..>]
```

It describes $n = D + O$ readout qubits and $r$ gauge qubits in $\lvert+\rangle$, $m$ hidden qubits in $\lvert 0\rangle$, and axes

$$\widehat Z_a = (-1)^{\hat b_a}\,Z[\mathrm{img}_a \mid \kappa_a \mid \varsigma_a]. \tag{23.1}$$

Error line $i$ fires with probability $p_i$, independently of the others, and applies

$$M_i = Z[f_i]\,X[\chi_i]\prod_a e^{i\pi E_{ia}\widehat Z_a/4}, \qquad (\kappa_a \mid \varsigma_a)\cdot\chi_i = \tau_{ia}, \tag{23.2}$$

the rotation first, where $f_i$ are the targets, $\tau_i$ the axes of the field `x`, and $E_{ia} \in \{\pm 1\}$ the signs of the fields `rot` and `late`. The fired lines act in file order, and then X is read on the readout qubits. A composite of lines $i_1 < \dots < i_k$ has

$$f = \sum_jf_{i_j}, \qquad \tau = \sum_j\tau_{i_j}, \qquad \eta_a = \sum_j(-1)^{\tau_{<j}(a)}E_{i_ja} \bmod 4, \tag{23.3}$$

with $\tau_{<j}$ the sum over the lines before $i_j$ (`docs/xdem.md`, section 3). The field `tc` counts the lines before $t_c$, the point after the instruction that measures the last detector record (section 21.9). `rot` holds the rotations of the axes of gates before $t_c$ and `late` those after it. The law reads their sum only. A file of a circuit with no rotating fault is the plain DEM of section 21.7.

#### 23.2 From sdim's model to a file

The writer is `detector_error_model_text(circuit, format="xdem")`, or `xdem_from_circuit(circuit)` for the model and its provenance. It reads the operator model of section 5.4 (`magic.operator_model`). Let a circuit at $q = 2$ be accepted by section 19, with axes $g = 1, \dots, N$ in circuit order and weights $w_g \in \mathbb{Z}_8$. The writer builds the file as follows.

1. Readout qubits: the detectors, then the observables.
2. Axes: one per gate $g$, $Q_{g-1}$, in circuit order. Its `img` is $\mathrm{img}_g$. Its `gauge` and `hidden` entries are the rows $\kappa'_g$ and $\varsigma_g$ of the operator model of section 5.4 at $q = 2$: the $t$-th pivot axis owns gauge qubit $g_t$, a non-pivot axis lists the pivots its row depends on, and the hidden qubits are a basis of the relations among the axes whose products are stabilizers but not $\pm 1$. Its sign is $\hat b_g = b'_g$, 0 on the pivots and the sign of the stabilizer $Q_g\prod_\pi Q_\pi^{\kappa'_{g\pi}}$ on the others, the sign function (19.8).
3. Lines: every mechanism is first split into its exact independent lines, on the vectors $(f, \tau^s)$ that hold its whole operator. At $q = 2$ a subgroup mechanism of rank $k$ and probability $\pi$ has the $2^k - 1$ lines $c \ne 0$, each flipping with probability $\pi_\ell/2$, $\pi_\ell$ of (21.2), by Proposition 21.1 on these vectors. A table mechanism is solved by Proposition 21.3 on the same vectors, and written as first-order lines when it has no split. Line $c$ has the targets $f = \sum_ic_if_i$, the field `x` from the strict shift $\tau^{s} = \sum_ic_i\tau^s_i$ over every axis (section 5.4), and

$$E_g = w_g\,\big(\tau_g \bmod 2\big) \bmod 4 \tag{23.4}$$

on the axes of the later gates. An exponent $E_g = 2$ is folded into the targets as $\mathrm{img}_g$, and $E_g = \pm1$ goes to `rot` or `late` by the side of $t_c$ of gate $g$.
4. Order and merging: lines are listed in the time order of their faults. A line joins the open line of the same key $(f, \tau^s, E^<, E^>)$ on the same side of $t_c$, with $p \leftarrow p(1 - p') + p'(1 - p)$, and every new line closes each open line whose swap with it is visible: with $\mathrm{odd}_i$ the axes of odd $E_i$ and $Z$ the axes with $\mathrm{img} \ne 0$,

$$\text{visible}(i, j) \iff \sum_{a \in S}\mathrm{img}_a \ne 0, \qquad S = \big(\tau^s_i \wedge \mathrm{odd}_j\big) \oplus \big(\tau^s_j \wedge \mathrm{odd}_i\big). \tag{23.5}$$

This is xtim's rule (its `LineAccumulator::merge`).
5. Silent lines: a line with no target and no rotation, whose axes of the field `x` no later line rotates, is left out. Its `x` could only change the sign of a later rotation of those axes, and there is none.
6. `tc` is the number of lines whose faults lie before $t_c$. The comment `# xdem absorbed faults=N mass=p` counts the channel alternatives that the file leaves out and sums their probabilities: each Pauli of a channel whose vector $(f, \tau^s)$ is zero, each Pauli of a noise gate that the model has no mechanism for (section 5.3), and each Pauli of a silent line.

**Proposition 23.1.** For every set of fired lines, the law of the file (23.3) equals the law of section 19 for the faults of those lines.

*Proof.* We prove three things.

(a) Each line is the operator of its fault. By section 5.4 the fault with label $p$ is, in the reduced model, $X[\chi]Z[f]\prod_gS_{\widehat Z_g}(-w_g\tau_g)$ with $(\kappa' \mid \varsigma)\cdot\chi = \tau^s$. By (19.3), $e^{i\pi E\widehat Z/4} = \zeta^E S_{\widehat Z}(-E)$, so with (23.4) the line is that operator up to a phase. A phase and the order of $Z[f]$ and $X[\chi]$ change no law. Folding $E_g = 2$: $e^{i\pi\widehat Z_g/2} = i\widehat Z_g$, whose readout part is $Z[\mathrm{img}_g]$. Its gauge and hidden part commutes with every rotation and with the readout, and anticommutes with some $X[\chi]$ only up to a sign, so it changes no law.

(b) In time order, (23.3) is (19.5). Fix an axis $a$ of gate $g$. A fault before gate $g$ has $E_a = w_g\tau_a$ and a fault after it has $E_a = 0$. In time order the faults with $E_a \ne 0$ come first, so $\tau_{<j}(a)$ counts faults before gate $g$ only, where the strict and the later shifts agree. The non-zero terms of (23.3) alternate in sign and sum to $w_g(T_g \bmod 2)$, which is $-\eta_g$ of (19.5). The law does not change when every $\eta$ changes sign: in the proof of Theorem 19.1 it enters through $i^{-\sum_{A_J}\eta_g}$ on the $J$ of the annihilator of the coins, where this number is real and so equal to $i^{\sum_{A_J}\eta_g}$. This is the remark of section 19.5 on xtim's sign.

(c) Merging keeps the law, for lines that rotate only the axes they shift. The lines of this writer do: by (23.4) $E_g \ne 0$ needs $\tau_g$ odd, and for a fault before gate $g$ the strict shift agrees with $\tau_g$ (part (b)). Joining a fault to an open line moves it, in the file, before the lines that were created after that line. Moving line $j$ before line $i$ changes (23.3) only on the axes of $S$ of (23.5): there one of the two exponents changes sign, so $\eta_a$ changes by 2, which adds $\mathrm{img}_a$ to the offset of (19.12) and changes nothing else. The total change is $\sum_{a\in S}\mathrm{img}_a$, which is 0 when the swap is invisible. A line is closed before any visible swap could be needed, so every move made by a join is through invisible swaps. Two faults that fire together on one line cancel. Their product on the line is the identity, and the XOR rule is the law of two independent faults on one line.

(d) Leaving out a silent line keeps the law. Its $f$ and its exponents are zero, so in (23.3) it only flips the sign $(-1)^{\tau_{<j}(a)}$ of the lines $j$ after it on the axes $a$ of its field `x`, and none of these lines has $E_{ja} \ne 0$.

Together, the composite of the fired lines in file order has the totals $(F, T)$ of their faults and the same law. $\square$

At $q = 2$ the file has every quantity of section 19.10. Two writers can choose different sign functions, different pivots, and different orders of the lines of one instant, and give files with the same law (section 19.10). So we compare files by their laws, not by their bytes.

The absorbed count of step 6 is that of the file, and it can differ from `absorbed_faults(circuit)` of section 21.10, which counts the alternatives with zero $(F, T)$. An alternative with $F = 0$ and $T = 0$ and a non-zero strict shift goes on a line with a field `x`, unless that line is silent. On some circuits xtim keeps a line that is silent in its own file, and its axes are one per Pauli where sdim's are one per gate, so the two files can place a few such alternatives differently. On xtim's example `cultivation_d3_faithful`, xtim writes 471 lines and 465 absorbed alternatives, and sdim writes 470 lines and 468, the 3 extra ones from one more silent line. The six other stored examples and the circuit `mixed_channels` give xtim's lines and absorbed alternatives, which the tests check. The two files have the same law in every case the tests hold: over every subset of lines for the small files, and by sampling for the large one.

#### 23.3 From a file to sdim's model

The reader takes a file and returns sdim's model at $q = 2$. Two things differ between the file and the model. xtim writes one axis per Pauli, so gates about one Pauli share an axis and a line rotates it by the net weight of the gates after the line, while sdim has one axis per gate. And a line may carry a folded exponent 2 in its targets. We recover gates from the lines as follows.

For an axis $a$ of the file and one side of $t_c$, let $l_1 < \dots < l_k$ be the lines whose field `x` holds $a$, with exponents $E_1, \dots, E_k$ on that side, and set $E_{k+1} = 0$. We place, right after line $l_i$, a gate of weight $w_i = E_i - E_{i+1} \bmod 4$: one gate of weight $1$ or $-1$ for $w_i = \pm 1$, two gates of weight $1$ for $w_i = 2$, none for $0$. Each gate is an axis of sdim with the row $\mathrm{img}_a$, the gauge row $\kappa_a$ over the gauge qubits of the file and the sign $\hat b_a$ as its phase $b$. A line's row $f$ is its targets, its shift $\tau$ is the set of gates after it, and it is a rank-1 mechanism with $\pi = 2p$.

**Proposition 23.2.** For every set of fired lines, sdim's model built this way has the composite $(F, \eta)$ of the file, and so its law.

*Proof.* $F$ is the sum of the targets in both. Fix an axis $a$ and a side, and let the fired lines among $l_1, \dots, l_k$ be $l_{i_1} < \dots < l_{i_m}$. In the file, by (23.3), $\eta_a = \sum_t(-1)^{t-1}E_{i_t}$, since each earlier fired line that shifts $a$ flips the sign. By the choice of the weights, $E_{i_t}$ is the sum of the weights of the gates after $l_{i_t}$. So

$$\eta_a = \sum_t(-1)^{t-1}\sum_{g \text{ after } l_{i_t}}w_g = \sum_gw_g\sum_{t : l_{i_t} \text{ before } g}(-1)^{t-1} = \sum_gw_g\,[c_g \text{ odd}],$$

where $c_g$ is the number of fired lines before gate $g$. In sdim's model gate $g$ has $T_g = c_g$ and contributes $-w_g(c_g \bmod 2)$ by (19.5), which is the same up to the global sign of $\eta$ that section 19.5 shows the law ignores. The gates of $a$ are the same Pauli, so they commute, the product of two of them is $+1$, and a copy of $\hat b_a$ on each is a sign function (19.8) for the gates. $\square$

The proof uses only the exponents written in the file, so a folded exponent 2 is handled: it moves $\mathrm{img}_a$ into the targets and 2 out of the exponent, and the gates reproduce the file's composite as written. The construction needs no circuit and no choice. It fails only for a line that rotates an axis its field `x` does not hold, which xtim writes for a fault between two CCZ gates, whose residue is a CZ: a rotation of sdim's model always comes with a shift (section 19.3), so such a file has no form in it. The reader then keeps the file as it is: the law of every set of lines is computed from the file by Theorem 19.1 (`XdemModel.law`), and the file is sampled exactly from that law (`XdemModel.sample`). Both agree with xtim's `XdemSampler.law` on every file the tests hold, the CCZ files included. A plain Stim DEM (no `xdem` header) is read as the rank-1 mechanisms of its lines.

#### 23.4 Provenance

With `provenance=True` the writer (`detector_error_model_text(circuit, format="xdem", provenance=True)`) appends xtim's comments

```
# provenance line <i>: <loc> | <loc> | ...
# provenance none: <loc> | ...
```

that name, per line, the channel alternatives whose own line key it carries, and the alternatives that no single line carries (the absorbed ones of step 6 of section 23.2, and those whose effect is a product of several lines). Each Pauli of each channel is listed once with its own probability, as xtim lists them: two Paulis that differ only on a row left out as a gauge shift are listed apart. A location is `<gate> <qubits> <pauli> @<instruction>#<step> p=<p>`. The gate is sdim's op: `N1[d]`, `N1[f]` and `N1[p]` for the depolarizing, flip and phase channels on one qudit, `N1` for a Pauli table on one qudit, and `N2` for a channel on two qudits. The qubits are sdim's, the Pauli is xtim's word over the gate's qubits (`ZI`, `XZ`), the instruction is the index of the op in sdim's circuit, and the step is 0. The flip of a noisy measurement is xtim's `M rec<k> flip`, with k the record, when the writer is given Stim text or the `StimInfo` of `from_stim` (`stim_info=`). `from_stim` writes a `Y_ERROR` as an X flip between `P_INV` and `P`, which acts as $PXP^{-1} \propto Y$. With the Stim text or the `StimInfo`, its location reads `Y` as in xtim, and otherwise `X`. Readers skip comments, so the law does not change. `read_provenance(text)` parses the block into `{line id: [location], None: [location]}` with xtim's keys: `kind`, `instruction`, `qubits`, `pauli`, `record`, `source_line`, `step` and `p`. On xtim's own files it gives xtim's dicts (`test_read_provenance_is_xtims`). The tests compare sdim's provenance with xtim's on 9 circuits, location by location (`test_provenance_is_xtims`), and the none list with the header (`test_none_list_is_the_absorbed_header`).

#### 23.5 Loading a file and sampling it

`read_xdem(text)` reads an xdem file or a plain Stim DEM, given as text or as a `stim.DetectorErrorModel`, and refuses sdim's own model text with the name of `MagicDetectorErrorModel.from_text`. It follows xtim's reader (`Reader` in `cpp/src/xdem_file.cpp`) rule for rule and refuses with xtim's texts. It refuses non-canonical spellings (fields out of order, unsorted or repeated axes and qubits, a tab, a double space or a trailing space in a line with fields, an integer with a leading zero), and it takes Stim's `detector`, `logical_observable`, `shift_detectors` and `repeat` lines after the header (`docs/xdem.md`, section 2). It makes xtim's two checks of the whole file. The first is $\operatorname{rank}[\mathrm{img} \mid \kappa] = \operatorname{rank}\kappa$: every relation among the gauge rows of the axes must cancel their readout images, which step 1 of the proof of Theorem 19.1 needs, and without which the law of (19.11) and (19.12) is not the law of the file's operators. The second is that every field `x` is an operator: some $\chi$ solves $(\kappa \mid \varsigma)\cdot\chi = \tau$, so $\tau$ is even on every relation among the rows $(\kappa_a \mid \varsigma_a)$. Both name the axes of the relation they find. The tests hold xtim's verdict on 41 texts, 36 refusals and 5 files with the lines of section 2 (`test_reader_is_xtims`). A file that xtim wrote is written back byte for byte by `to_text`. Any other file is written back in xtim's spelling. `XdemModel.from_file(path, sampler_only=False)` reads a file from disk, as xtim's `XdemSampler.from_file` does. With `sampler_only=True` the loader reads an `xdem 1` file in one pass, line by line. It keeps the probabilities and targets of the lines as flat arrays, and objects only for the lines with a field `x`, `rot` or `late`. Nothing is dropped, unlike xtim's `sampler_only`, which drops its scorer's tables. Every method gives the bytes of the full load, and `lines` is a read-only sequence whose items equal those of the full load. A plain Stim DEM is read in full, and `sampler_only` is then False, as in xtim.

For `sampler_only=True`, the optional native reader handles batches of plain `error` lines
immediately after an `xdem 1` header. It accepts strictly increasing target columns only.
At the first unsupported batch, the Python reader resumes at that batch's first line. It
handles shifts, repeated targets, axes, comments and diagnostics with the original line numbers.
Both readers keep the last `# xdem absorbed` comment on a line of its own, including
before the header, and check the mass of each such comment in file order.
The full reader also uses the native parser when every instruction after the header is a
plain error of this form. For canonical, comment-free input it first tries the raw lines,
numbering them only if the native parser declines. It still builds a separate mutable
`XdemLine` for every error, looking up the constructor again for each row.
For headerless Stim DEMs consisting of canonical errors
followed by optional detector and observable declarations, the reader counts columns
from both sources before numbering the observables. Both load modes still return
the full model, including detector coordinates.
When reading a file descriptor, both modes start at its current position and
close it after reading. A fallback or diagnostic replay starts at that same
position, so earlier records in the file do not enter the model.

With axes and no detector shift, both loaders can read up to 4,096 canonical error
lines together. After all constructors return, the reader checks distinct
`x` fields in order of first use, including additions and edits to earlier
rows by later constructors. An invalid operator is reported at its original
file line, even in a repeat. The final `x`, `rot` and `late` fields may name
only declared axes, including when the header declares none. If a batch includes a shift, a repeat or
another unsupported spelling, the reader replays it from its first line. Both
loaders validate the batch before constructing its lines, so a declined batch
does not construct the valid prefix twice. They resolve the constructor for
each stored row and check the constructed operator. Compact sampling uses the
probabilities and targets of the stored lines after construction, including
changes made by a later constructor. The reader resolves explicit integer
indices once, so two objects naming one axis count as one member of `x`.
It does not inspect a partially constructed operator before later rows
can repair it. Standalone native batches still report the first occurrence
of each constructed operator; only model loads defer this read. Compact
loading validates the original fields first, then
checks the detached values again because converting a probability or
copying a rotation mapping can change them. It snapshots the values without
calling the constructor or its assignment hooks again.
Rotation signs are stored as integers (+1 or -1). Conflicting signs for
the same normalized axis in one rotation field are rejected. Later edits through a
retained line, probability, rotation dictionary or sign cannot change the
stored model. A compact read that raises
`XdemError` checks metadata and repeat syntax without reconstructing the rows.
Invalid UTF-8 takes precedence over malformed absorbed metadata, including
when the invalid byte is in a later block.
Reusing a validated suffix never shares
mutable `rot` or `late` dictionaries between lines.

NumPy integer indices in edited lines have the same bit positions as Python
integers, even above bit 63. This applies both to readout targets in the
exact law and to axes in the operator check. Readout and gauge sizes are also
computed at Python integer precision. With no readout columns the law has an
empty offset, a $0 \times 0$ coin matrix and unit acceptance.

On a full load, `law` and `sample` use the current targets and rotation
fields, including edits to a line's `rot` or `late` dictionary between
calls. Changes to an axis image, gauge or sign invalidate the derived
laws even if the number of axes stays the same. Keep edited models valid.
The line sequence of a compact `sampler_only` load is read-only. Indexing,
slicing, iteration and the `special` mapping return detached lines,
including their `rot` and `late` dictionaries. The `p`, `ptr` and `idx`
arrays are also copies. Use a full load to edit lines.

The sampler draws the fired lines of all $N$ shots at once, as follows.

1. Each line $i$ gets a count $k_i \sim \mathrm{Binomial}(N, p_i)$.
2. Each line draws $k_i$ shots uniformly with repeats, all lines in one call.
3. A line whose draw repeats a shot draws its $k_i$ shots again, without repeats.

The draws are already grouped by line. When a shot index fits the scratch budget, the sampler
records the last line seen at each shot to find repeats in one pass. Very sparse draws use
sorted pairs instead. Both redraw each affected line once in file order. A worker may evaluate
several blocks of short readouts together, but draws their coins from separate block streams.

For a plain file with at most 64 readout bits, the native sampler can form one target
mask per line from its current `frozenset`. It splits the mask at the detector count
before XORing packed bytes, so observable bits never enter detector padding.
The masks are rebuilt on each call; changing a line between calls changes the next draw.
The native extension can check the ranges for duplicate shots and apply these masks
without compiling either kernel on the first draw. For a compact plain file it can
instead apply the target columns directly to packed rows, including rows wider than
64 bits. NumPy still draws every count, initial shot index and replacement subset
in the same order.

For a plain file, both packed and unpacked output can use one contiguous range of shot
indices per line instead of expanding a line index for every firing. The sampler checks
the same draws for repeats and redraws affected lines in file order before applying flips.

For a file with up to 64 lines, 64 readout bits and 16 gauge bits, a large batch can
represent the lines fired in a shot by one bit mask. This works even when plain and
rotating lines occur together: each line fires at most once per shot, and visiting
set bits from low to high preserves file order. Up to 2,048 distinct nonempty masks
share their computed laws, never their random draws. If another distinct mask appears,
the sampler groups the original firings instead, without redrawing them.

For 65 to 1,023 lines at a mean of at most one firing per shot, the sampler can
instead store up to six one-based line numbers in a word. It visits lines in reverse
order to leave the earliest in the low ten bits. A seventh firing in any shot or
more than 8,192 distinct nonempty sets sends the same draws to the general grouping.

A shot whose fired lines carry no field `x`, `rot` or `late` is the sum of their targets. Every other shot draws from the law of its fired lines (Theorem 19.1), and the sampler computes each law once. The fired lines come from the first child of the seed's `SeedSequence`, and the coins of the shots $256b, \dots, 256b + 255$ from a generator of the seed and $b$ alone. The blocks run on `threads` threads, so the rows do not depend on the thread count. The law of each such shot is computed by a numba kernel (`sdim._magic_xdem_kernel`) on bit sets of 64-bit words, which releases the interpreter lock. It returns the coin space in reduced row echelon form and the offset reduced by it, which are unique, so it gives the law of `law` word for word (`test_compiled_laws_are_the_python_laws`, and a model whose shots rotate more than 64 axes). It keeps the coin space (19.11) and the vector $y$ of (19.12) for each set of odd axes, since both depend on that set only.

On 64-bit platforms with native 128-bit arithmetic, the sampler can draw these block coins
without creating a Python generator per block. For PCG64 with an unspawned integer root of at
most 128 bits, it extends the four-word pool of child `(1,)` by the block ID. Each block starts
its own PCG64 stream and takes the high bit of each byte, low byte first, as NumPy does for
`integers(0, 2, dtype=uint8)`. Other seeds, larger block IDs and the fallback use NumPy directly.

Grouped subsets normally use the ordinary ordered law solver. For sparse compact
files of 65 to 1,023 lines, at most six hits per shot, 9 to 128 axes, 1 to 64
readouts and 1 to 16 gauge bits, the sampler can instead use the line masks and
odd-axis cache below. It does so for 512 to 8,192 distinct nonempty subsets
whose combined line count covers at least the cost of one file scan. It composes
each subset in file order before sharing the solve. Both coin sources use the
same shot order and scatter each draw independently.

For large batches outside that path, shots with different fired lines can have the same set of odd axes.
The compiled solver can reuse the half-weight correction and ordered coin basis after
comparing both words of that set exactly. Each worker keeps at most 1,344 KiB for this
table during a call: 8,192 entries of 21 words each. One word holds the rank and up
to eight 7-bit pivots, including column 127. The solver recomputes line-dependent
shifts and signs and draws fresh coins for each shot. A collision, a larger rank or an
unsupported width falls back to the full solve.

For at most 128 axes and 128 readouts, a large batch can also share three
two-word masks per line: its own output shift, its odd axes $o$, and $x \oplus o$.
Adding an odd exponent to an odd exponent carries into the high bit modulo four.
Negating an odd exponent because of an earlier $x$ toggles that same bit.
Thus the extra image to add for a line is the image of $o$ intersected with the
running XOR of **earlier** $x \oplus o$ masks. This includes the effect of
lines with $x$ but no rotation. The sampler limits the masks to 16,384 lines
and at least as many rotating shots as lines, at most 768 KiB shared per call.

For 65 to 128 readouts and at most 32 gauge columns, a single worker can
instead index distinct odd-axis sets across the batch. This path keeps
each shot's signed shift and solves once per set with zero initial shift.
Each pivot occurs in exactly one row of the reduced basis. XORing the
corresponding shift bit with that row's fresh coin therefore reduces the
shift and applies the coin in one step. The generator for each block of
256 attempted shots still draws its own coins in shot and pivot order.
The index holds at most 32,768 sets. A full table or 64 unsuccessful
probes returns to the per-block solver before drawing any coins.

For two-word readouts the solver can reduce the number of gauge columns
before processing the sets. On their union, let $A$ hold the gauge rows
and $I$ the nonzero readout columns in bit order. Require
$\mathrm{rank}[I\ A]=\mathrm{rank}(A)$. Append the trailing pivot columns
of $[I\ A]$ to $I$ to obtain $K$. Its columns span exactly the column
space of $A$, also after restricting to each odd set. This path uses
at most 16 columns in $K$ and 32 original gauge bits.

For the restricted matrix, the row space of $G=K^T K$ projected to the
readout prefix is the coin space. Pivots in the trailing columns vanish
under projection. For every dependency $Gz=0$, the vector $Kz$ lies in
the radical of the column space and these vectors span it. The correction
therefore satisfies $d\cdot z=|Kz|/2\bmod 2$. Eliminate the rows of $G$
in order. Since $G$ is symmetric, the first independent inputs are the
pivot columns. Set those coordinates of $d$ to zero. Each dependent
input now fixes its own coordinate by the half-weight rule. Dropping the
trailing coordinates gives the reduced readout offset in the original
pivot order.

**Proposition 23.3.** The lines fire independently, each in each shot with its own probability.

*Proof.* Fix a line with count $k$ and a $k$-subset $A$ of the shots. Given that the draw of step 2 has no repeat, it is uniform over the ordered $k$-tuples of distinct shots, so its set is $A$ with probability $1/\binom{N}{k}$. Given a repeat, step 3 gives $A$ with the same probability. So the set of the line's shots is a uniform $k$-subset, and with $k \sim \mathrm{Binomial}(N, p)$ this is $N$ independent trials of probability $p$. Each line's count, draws and redraw use only its own random values, so the lines are independent. $\square$

We timed both loaders and samplers against xtim 4.4.0 on one core of an otherwise idle 4-core test machine, and the row with 4 threads on all four cores. The file `surf` is Stim's DEM of a rotated surface code memory at distance 11 with 100 rounds and $p = 10^{-3}$ under an `xdem 1` header, 260,772 lines and 12,000 detectors, none of them rotating. The file `cultivation_d5` is xtim's example, with 3,243 lines, 72 axes and 2,736 lines with a field `x`, `rot` or `late`. Memory is the peak resident size after the load, with 29 MB for Python with numpy and 34 MB for Python with xtim.

| File | | sdim | xtim |
|---|---|---|---|
| `surf` | load, full | 1.8 to 2.1 s, 244 MB | 0.07 s, 95 MB |
| `surf` | load, `sampler_only` | 1.1 s, 42 MB | 0.07 s, 61 MB |
| `surf` | 10,000 shots, one thread | 0.35 s | 0.03 s |
| `cultivation_d5` | load | 0.07 to 0.17 s | below 0.01 s |
| `cultivation_d5` | 100,000 shots, one thread | 0.76 s | 0.02 s |
| `cultivation_d5` | 100,000 shots, 4 threads | 0.31 s | |
| `cultivation_d5` | `law` of 5 random lines | 137 to 161 µs | 13 µs |

`benchmarks/xdem_speed.py` times the reader and the sampler against xtim's file by file. xtim is still faster on most files. `law` computes one law in Python, 10 to 12 times slower than xtim's. The tests `test_sampler_only_load_gives_the_full_loads_bytes`, `test_loader_conveniences`, `test_plain_lines_sample_the_exact_law` and `test_sampler_draws_the_exact_law` check the loader and the sampler.

### 24. Decisions, expectation columns and partitioned circuits

This section treats the records that a circuit reports without asking them to be deterministic. xtim has four such features: `DECISION` records, `PAULI_EXPECTATION` columns, `IF` blocks driven by input bits, and `INPUT_QUBITS` ports that carry a state from another circuit. We give the qudit definition of each one, the exact law it needs, and what sdim offers. `sdim/_magic_decisions.py` implements 24.1 to 24.4. Here q is an odd prime unless we say otherwise, and section 24.9 lists what holds at $q = 2$. The formulas are written with the sign $\sigma_g$ of a `T` or `T_INV`. An axis of another weight, such as those of `CS` and `CCZ`, enters with its weight $w_g$ in place of $\sigma_g$, read mod q, and mod 9 in the ninth-root sums at $q = 3$. This is Proposition 16.1, since every formula below is linear in $\sigma_g$.

#### 24.1 Decision records

A decision is a linear combination $\sum_i c_{ki}m_i$ of measurement records with no constant term, like a detector. Unlike a detector it may be random without noise. Its operator $O_k$ in the normal form of section 1.4 is defined as for a detector in section 1.5, and the backward sweep of section 5.1 gives its rows $\mathrm{img}_{gk}$, $\zeta_k$ and its phase $c_k$ in the same way. We write $s_{gk} = [v_g, o_k] = -\mathrm{img}_{gk}$ as in section 7.

A decision reports its raw value, the value of its record expression mod q. Detectors and observables report shifts from their noiseless values, as everywhere in sdim. This is xtim's convention: `compile_twirl_sampler_from_ideal_state` calls the decision columns raw. At $q = 2$ the raw value of `DECISION(k) rec[-j]` is xtim's decision bit.

We call decision $k$ a coin decision when it satisfies (D1) of section 7:

$$\sum_g\sigma_g\,s_{gk}\,\kappa_g\kappa_g^{\mathsf T} = 0, \tag{24.1}$$

and we define its coin row and its reference value as follows:

$$\zeta'_k = \zeta_k - \lambda\sum_g\sigma_g\,s_{gk}\,b_g\,\kappa_g, \qquad r_k = c_k - \frac{\lambda}{2}\sum_g\sigma_g\,s_{gk}\,b_g^2 \quad (q \ge 5). \tag{24.2}$$

The sums run over all axes. The terms are linear in $\sigma_g$, so they can be read per run with the net sign of the run (section 15.2), as the determinism test reads them. A coin decision with $\zeta'_k = 0$ is deterministic without noise and $r_k$ is its value. For a detector, (D2) together with (D1) gives $\zeta'_j = 0$ (Lemma 24.3), and $r_j$ is then the value of section 7.

#### 24.2 The start frame

Lemma 24.1. Let $O^J = \prod_jO_j^{J_j}$ be a product of targets (detectors, observables and decisions) with Weyl phase $c_J = \sum_jJ_jc_j$ and gauge row $\zeta_J = \sum_jJ_j\zeta_j$, and let $s_{J,g} = [v_g, o_J]$. For every function $f$ of the axis values,

$$\langle S\rvert\, O^J f(Q)\,\lvert S\rangle = \omega^{c_J}\;\mathbb{E}_u\Big[\omega^{\zeta_J\cdot u}\, f\big(j(u) - s_J/2\big)\Big], \qquad j_g(u) = b_g + \kappa_g\cdot u, \tag{24.3}$$

with $u$ uniform over the gauge events. For $O^J = 1$ this is (5.1).

Proof. Pull everything back to the start of the normal form, where the state is $\lvert 0\cdots0\rangle$. There the axis $g$ is $B_g = \omega^{b_g}\widehat W(\beta_g)$ with X part $-\kappa_g$, and $O^J$ is $\omega^{c_J}\widehat W(\delta_J)$ with X part $-\zeta_J$ (events 1 and 4 of section 5.1). Write $f(Q) = \sum_e\hat f(e)\,Q^e$ with $f(j) = \sum_e\hat f(e)\,\omega^{e\cdot j}$. The $B_g$ commute, so $B^e = \omega^{b\cdot e}\,\widehat W(\sum_ge_g\beta_g)$, and

$$\langle 0\rvert\,\widehat W(\delta_J)\,\widehat W\Big(\sum_ge_g\beta_g\Big)\lvert 0\rangle = \omega^{\frac12\sum_ge_g[\delta_J, \beta_g]}\;\Big[\zeta_J + \sum_ge_g\kappa_g = 0\Big],$$

since $\langle 0\rvert\widehat W(x, z)\lvert 0\rangle$ is 1 for $x = 0$ and 0 otherwise. Here $[\delta_J, \beta_g] = [o_J, v_g] = -s_{J,g}$. We write the indicator as $\mathbb{E}_u\,\omega^{u\cdot(\zeta_J + \sum_ge_g\kappa_g)}$ and sum over $e$, which gives $f$ at $b + \kappa u - s_J/2$.

Lemma 24.1 needs no assumption on the targets. Section 5.5 shows that the compressed gauge columns give the same law of the values $\kappa_g\cdot u$, and the same argument holds with the rows $\zeta_J$ added to the matrix $K$, which is how `sdim.magic` compresses them.

#### 24.3 The joint law

Theorem 24.1. Let $q \ge 5$ be prime. Take a circuit that satisfies the theorem of section 8 for its detectors and observables, and decisions that all satisfy (24.1). Then for every finite set of Pauli faults with totals $(F, T)$ the joint law of the detector and observable shifts and the raw decision values is uniform on $\text{offset} + \text{coins}$, with

$$\text{offset} = F + \lambda\sum_g\sigma_gT_g\Big(\frac{T_g}{2} + b_g\Big)\mathrm{img}_g + \sum_k r_k\,e_k, \tag{24.4}$$

$$\text{coins} = \mathrm{span}\Big\{\lambda\sum_g\sigma_gT_g\,\kappa_{gc}\,\mathrm{img}_g + \sum_k\zeta'_{kc}\,e_k \;:\; c \text{ a gauge column}\Big\}. \tag{24.5}$$

Here $e_k$ is the unit vector of decision $k$, and the rows $\mathrm{img}_g$ and $F$ include the decisions as targets. A sample is

$$x = F + \lambda\sum_g\sigma_gT_g\Big(\frac{T_g}{2} + j_g(u)\Big)\mathrm{img}_g + \sum_k\big(r_k + \zeta'_k\cdot u\big)\,e_k, \tag{24.6}$$

with one uniform $u$ shared by the axes and the decisions. Without decisions this is (6.4). Without T gates it is the Clifford law: each decision is $c_k + \zeta_k\cdot u$, a coin from the gauge columns, as a stabilizer simulator gives it.

Proof. Let $x$ be the raw values of all targets. As in section 6.5, $\mathbb{E}\,\omega^{J\cdot x} = \omega^{[o_J, P] - \sum_g\eta_gs_g^2/2}\,\langle\Psi\rvert O^J\prod_gQ_g^{-\eta_gs_g}\lvert\Psi\rangle$ with $s = s_J$, $\eta_g = \lambda\sigma_gT_g$ and $\lvert\Psi\rangle = R\lvert S\rangle$. By (3.3), $R^{\dagger}O^JR = O^J\,\Theta_J(Q)$ with $\Theta_J(j) = \prod_g\big(t(j_g)/t(j_g + s_g)\big)^{\sigma_g}$. We apply Lemma 24.1 to $f = \Theta_J(j)\,\omega^{-\sum_g\eta_gs_gj_g}$. At the midpoint $m = \mu - s/2$ the ratio of the cubic phases is $t(\mu - s/2)/t(\mu + s/2) = \omega^{-\lambda(\mu^2s/2 + s^3/24)}$, and its linear term in $\mu$ drops out. With $\mu_g = j_g(u)$ we get

$$\mathbb{E}\,\omega^{J\cdot x} = \omega^{\rho(J) + J\cdot o_T}\;\mathbb{E}_u\,\omega^{-\frac{\lambda}{2}\sum_g\sigma_gs_g(\kappa_g\cdot u)^2 + \ell_J\cdot u}, \tag{24.7}$$

$$\rho(J) = c_J - \lambda\sum_g\sigma_g\Big(\frac{s_g^3}{24} + \frac{s_gb_g^2}{2}\Big), \qquad \ell_J = \zeta_J - \lambda\sum_g\sigma_gs_g(b_g + T_g)\kappa_g,$$

where $o_T = F + \lambda\sum_g\sigma_gT_g(T_g/2 + b_g)\mathrm{img}_g$ is the offset (6.1). The terms $\pm\sum_g\eta_gs_g^2/2$ cancel, and $[o_J, P] = J\cdot F - \lambda\sum_g\sigma_gT_g^2s_g/2$.

The quadratic form in (24.7) has the matrix $\sum_g\sigma_gs_g\kappa_g\kappa_g^{\mathsf T}$, which is linear in $J$ and zero on every target by (D1) and (24.1). So $\mathbb{E}_u$ is 1 when $\ell_J = 0$ and 0 otherwise. $\ell_J$ is linear in $J$: $\ell_J = \sum_jJ_j\zeta'_j - \lambda\sum_g\sigma_gs_gT_g\kappa_g$, and $\zeta'_j = 0$ for the detectors and observables (Lemma 24.3). Its value on column $c$ is $J$ times the coin row of $c$ in (24.5), because $J\cdot\mathrm{img}_g = -s_g$. So $\ell_J = 0$ exactly when $J$ annihilates the coin space $W_T$ of (24.5).

It remains to show $\rho(J) = J\cdot r$ on $W_T^{\perp}$, with $r_j$ the reference values of section 7 for the detectors and observables and (24.2) for the decisions. Then $\mathbb{E}\,\omega^{J\cdot x} = \omega^{J\cdot(r + o_T)}$ on $W_T^{\perp}$ and 0 elsewhere, which is the characteristic function of the uniform law on $r + o_T + W_T$. The shifts of the detectors and observables subtract their $r_j$. By Lemma 24.2 the cubic sum vanishes on $W_T^{\perp}$, so $\rho(J) = c_J - \frac{\lambda}{2}\sum_g\sigma_gs_gb_g^2$, which is linear in $J$ and equal to $J\cdot r$. $\square$

Lemma 24.2. Under the assumptions of Theorem 24.1, every $J$ with $\ell_J = 0$ has $\sum_g\sigma_gs_g^2\kappa_g = 0$ and $\sum_g\sigma_gs_g^3 = 0$.

Proof. Let $z_J$ and $z_g$ be the Z parts of $\widehat W(\delta_J)$ and $\widehat W(\beta_g)$ in the start frame of Lemma 24.1. Then $s_g = [\beta_g, \delta_J] = \kappa_g\cdot z_J - \zeta_J\cdot z_g$, and the axes commute, which reads $\kappa_h\cdot z_g = \kappa_g\cdot z_h$. Let $A = \sum_g\sigma_gs_g\kappa_g\kappa_g^{\mathsf T}$, which is 0. From $\ell_J = 0$ we get $\zeta_J = \lambda\sum_h\sigma_hs_h(b_h + T_h)\kappa_h$, so

$$\zeta_J\cdot z_g = \lambda\sum_h\sigma_hs_h(b_h + T_h)\,\kappa_g\cdot z_h, \qquad \sum_g\sigma_gs_g(\zeta_J\cdot z_g)\,\kappa_g = \lambda\sum_h\sigma_hs_h(b_h + T_h)\,A z_h = 0.$$

Hence $\sum_g\sigma_gs_g^2\kappa_g = Az_J - \sum_g\sigma_gs_g(\zeta_J\cdot z_g)\kappa_g = 0$. In the same way $\sum_g\sigma_gs_g^3 = \big(\sum_g\sigma_gs_g^2\kappa_g\big)\cdot z_J - \lambda\sum_h\sigma_hs_h(b_h + T_h)\big(\sum_g\sigma_gs_g^2\kappa_g\big)\cdot z_h = 0$. $\square$

Lemma 24.3. A detector or observable $j$ that satisfies (D1) and (D2) has $\zeta'_j = 0$.

Proof. Take $J = e_j$ and $T = 0$. The steps of Lemma 24.2 with (D2) in place of $\ell_J = 0$ give $\sum_g\sigma_gs_g^2\kappa_g = 0$, and (D2) then reads $\zeta_j = \lambda\sum_g\sigma_gs_gb_g\kappa_g$, which is $\zeta'_j = 0$. $\square$

So (D2) and the condition $\zeta'_j = 0$ are the same under (D1), and (D2) is the statement that the coin row of a target is zero. For the same reason the noiseless value $r_j$ of section 7, with its term $s^3/12$, equals (24.2) on every deterministic target.

The qutrit case. At $q = 3$ the cubic phase is a ninth root and $1/24$ is not defined mod 3. Everything above except the reference holds with $\lambda = 2$: the quadratic form vanishes by (D1) and (24.1), so the law is uniform on $o_T + W_T$ up to its offset, and $\ell_J$, the coin space and the offset (6.1) do not involve the cubic constant. What changes is $\rho$. The cubic constant of (24.7) is $\xi^{-2\sum_g\sigma_gh_g^3}$ with $h_g \in \{0, 1, 2\}$, $h_g \equiv 2s_g \pmod 3$, and Lemma 24.2 works mod 3, so it does not show that this ninth root is a cube root that is linear in $J$ on $W_T^{\perp}$. The review of this section found a circuit where it is not linear on $W_T^{\perp} \cup W_0^{\perp}$: on the pair $\sum_k\lvert k, k+a\rangle$ with `T` on one qudit and `T_INV` on the other, the decision $X_0X_1$ is a coin through the $b_g$ terms of (24.2), and the fault $X_0^a$ before the T gates makes it deterministic with a value that no fixed reference gives (`tests/test_review_columns.py`). So `sdim.magic` does not use a fixed reference at $q = 3$. It solves the offset of each fault set from the exact phase. The law is uniform on a coset, so its characteristic function is $\omega^{J\cdot x}$ on $W_T^{\perp}$ for any point $x$ of the coset, and (24.9) gives it exactly: $\phi(J) = J\cdot F + c_J - \frac{\lambda}{2}\sum_g\sigma_gs_g(b_g + T_g)^2$ plus the ninth-root part divided by 3, which is an integer on $W_T^{\perp}$ because the value is a cube root of unity there. With the coin rows in reduced echelon form, $W_T^{\perp}$ has the basis $J_j = e_j - \sum_pv_p[j]\,e_p$ over the targets $j$ that are not pivots, and $J_j$ has the entry 1 on $j$ and no other non-pivot entry. So the offset is the formula (24.4), with a fixed $r$ that is exact without noise (below), moved on each non-pivot decision $j$ by $\phi(J_j) - J_j\cdot x$. A non-pivot detector or observable needs nothing: its $J_j$ holds no decision, since the pivot of a row is its smallest target, and section 8 gives its offset. The noiseless reference $r$ is solved the same way at $T = 0$: the combinations $J$ of decisions with $\sum_kJ_k\zeta'_k = 0$ are deterministic without noise, section 7 gives the value $r_J$ of $O^J$, we take a basis of them in which each pivots on its last decision, and solve $J\cdot r = r_J$ with $r_k = 0$ on the free decisions. The sampler adds the correction $\phi(J_j) - J_j\cdot x$ to each shot with a term of section 15.3. It depends on the chain totals only, not on $F$ or the coins, so it is computed once per distinct set of totals and kept. A shot without a term has $T = 0$ on every axis that a target sees and needs no correction.

#### 24.4 Born decisions

A decision that fails (24.1) is refused by `sdim.magic` with `BORN_DECISION`. The quadratic form of (24.7) does not vanish on it, so the characteristic function can have modulus $q^{-\mathrm{rank}/2}$, a quadratic Gauss sum, and the law is then not uniform on a coset. The law itself is the Fourier transform of these sums, and that transform brings back the cubic phase. The smallest example is `H 0; T 0; H_INV 0; M 0`, whose record has

$$P(m) = \Big\lvert\frac1q\sum_k t(k)\,\omega^{-mk}\Big\rvert^2,$$

the squared modulus of a cubic exponential sum. Such sums have no closed form over $\mathbb{F}_q$. Weil's bound $\lvert\sum_k\omega^{ak^3 + bk}\rvert \le 2\sqrt q$ bounds them, and computing them takes a sum over the $q$ residues, which sdim does not do at $q$ up to $2^{31}$. So sdim refuses the record by name instead of sampling it approximately. xtim's `BORN` columns are the $q = 2$ case of this, where the law is a finite sum of eighth roots of unity and has a closed form (section 24.9). A user who needs the record can measure a Pauli that commutes with the axes, or undo the rotation before the measurement, as the magic state protocols of the tests do.

A decision that fails (24.1) can still have a law that is uniform on a coset for some fault sets. The refusal is by (24.1) alone, so it does not depend on the noise, and no accepted circuit ever gets a wrong law.

#### 24.5 Sampling and the noiseless prefix contract

`DecisionSampler` draws a shot by (24.6). The faults come from the walk of `sdim.dem` on a model with the mechanisms of the fault table, which also returns the rows that fired. Their chain totals give the terms of section 15.3. The coin of gauge column $c$ is a pure function of the seed, the global shot index and the gauge event of the column (its instruction, its qudit and its kind), and a term and a decision that read the same column read the same coin. The decisions read their coin rows in the coordinates of section 15.4, $w_k$ with $w_k\cdot u' = \zeta'_k\cdot u$ for $u' = Lu$. The private column $k(h)$ of a restart $h$ lies in $\kappa_h$ and in the rows of the later restarts of its chain only, so $L^{\mathsf T}w = \zeta'$ is triangular and is solved from the last restart to the first. A circuit with no fault that can fire draws no term, and its decisions read $\zeta'_k$ in the columns of section 5.5 directly. When no column of a coin row $w_k$ lies in the row $\kappa'$ of a run that can be a term, the decisions' coins are independent of the terms' coins, since distinct columns are independent uniform variables. The sampler then draws the detectors, observables and the terms on the decisions with `MagicSampler` and adds $r_k + w_k\cdot u'$ after, which is the same law.

xtim states a contract for noiseless circuits that share a prefix (`NOISELESS_PREFIX_CONTRACT`, its `docs/twirl_record_sampler.md`). Its decision columns take coin and Born slots in the order of all records, so the contract holds only under conditions on the classes of the earlier columns. sdim gives a contract without such conditions.

Proposition 24.4. Let A and B be noiseless circuits at the same q whose instructions agree up to and including the last record that decision $k$ reads, and sample both with `compile_decision_sampler(..., compress=False)` and the same seed. Then decision $k$ has the same value at every shot index in A and B, whatever the shot counts of the calls.

Proof. Without compression the gauge columns are the gauge events, each named by its instruction, qudit and kind, which are the same in A and B for the events of the common prefix. The value is $r_k + \zeta'_k\cdot u$. The backward sweep reaches decision $k$ only from its own records, so $\zeta_k$, $c_k$ and the rows $\mathrm{img}_{gk}$ come from the prefix, and so do the axes it sees, their phases $b_g$ and their rows $\kappa_g$, which the sweep starts at their own gates. So $\zeta'_k$ and $r_k$ for $q \ge 5$ are equal in A and B. At $q = 3$ the reference is solved with each deterministic combination pivoting on its last decision, so $r_k$ depends on the decisions up to $k$ only. The coins are equal because their events are. $\square$

A record keeps its law and its bits when a suffix rotates a qudit that it measured, since sdim reads every record through the fresh qudit of the normal form (section 1.4). Where xtim's boundary 2 moves a slot, sdim moves nothing. The contract does not extend to noisy circuits: the walk draws the faults of a block of shots over all mechanisms, so a suffix with noise changes the stream. It does not extend to `compress=True` either, since the kept column basis of section 5.5 depends on the whole circuit. `test_noiseless_prefix_contract` checks it on suffixes that add records, a T gate on a measured qudit, detectors and decisions, at $q = 3, 5$ and $2147483629$.

#### 24.6 Pauli expectation columns

xtim's `PAULI_EXPECTATION(k) P rec[...]` declares a Pauli product $P$ read on the state at the end of the circuit, with the frame of the listed records. Its detector error model gets one column per declaration, the sign that each fault puts on $\langle P\rangle$, and a marker when the fault changes its magnitude.

Definition. For a Pauli product with label $p = (x, z)$ and frame records $m_i$ with coefficients $a_i$, the expectation of a fault set is

$$\mathcal E = \mathbb{E}\Big[\omega^{\,y + \sum_ia_im_i}\Big], \tag{24.8}$$

where $\omega^y$ is the outcome of measuring the Weyl operator $\widehat W(p)$ at the end of the circuit and the average runs over all measurement outcomes. At $q = 2$ and for a declaration that is deterministic with its frame, $\mathcal E$ is xtim's $\pm 1$ and its column is the bit $y + \sum_ia_im_i$ relative to its noiseless value. At odd q a fault multiplies $\mathcal E$ by a power of $\omega$, and the column holds that power.

Measurement by a gadget. `sdim._magic_expectations` appends to a copy of the circuit a fresh ancilla per declaration with `H`, controlled $Z^{z_\nu}$ on each qudit, then controlled $X^{x_\nu}$, then the diagonal gate $\lvert k\rangle \mapsto \omega^{ck^2/2}\lvert k\rangle$ with $c = x\cdot z$, and `M_X`. The controlled gates give $\sum_k\lvert k\rangle\,X^{kx}Z^{kz} = \sum_k\omega^{-ck^2/2}\lvert k\rangle\,\widehat W(p)^k$ (section 1.3), so after the phase the ancilla holds $\sum_k\lvert k\rangle\widehat W(p)^k$, and `M_X` reads $y$. A controlled power is `MUL` by the power on the ancilla, the gate, and `MUL` back. The phase is two blocks `MUL a`, `P`, `MUL 1/a` with $a^2 + b^2 = c$ and one $Z^{(a+b)/2}$ made the same way, since every residue is a sum of two squares mod an odd prime. It takes at most 9 gates at every q. The gadget has no noise and comes after every other record, so it changes the law of nothing else. Two declarations that do not commute disturb each other's measurement, so they go to separate copies.

The target $y + \sum_ia_im_i$ of the copy has rows $\mathrm{img}$, $\zeta$ and $c$ like any target, and (24.7) holds for it without (D1). So the expectation of a fault set with totals $(F, T)$ is

$$\mathcal E = \omega^{F_P + c_P}\,C(s)\;\mathbb{E}_u\,\omega^{\,\zeta_P\cdot u - \frac{\lambda}{2}\sum_g\sigma_gs_g(b_g + T_g + \kappa_g\cdot u)^2}, \tag{24.9}$$

with $s_g = -\mathrm{img}_{gP}$, the cubic constant $C(s) = \omega^{-\frac{\lambda}{24}\sum_g\sigma_gs_g^3}$ for $q \ge 5$, and $C(s) = \xi^{-2\sum_g\sigma_gh_g^3}$ with $h_g \in \{0, 1, 2\}$, $h_g \equiv 2s_g \pmod 3$, at $q = 3$. In (24.7) the terms in $T_g$ were collected into the offset. Here they stay inside the square, which is the same sum. The average is a quadratic Gauss sum over the gauge columns that the declaration and its rotated axes touch. `ExpectationModel.value` evaluates it by a symmetric elimination over $\mathbb{F}_q$. A variable with a non-zero diagonal coefficient $a$ is completed to a square and summed by

$$\frac1q\sum_{v\in\mathbb{F}_q}\omega^{av^2 + bv} = \omega^{-b^2/(4a)}\Big(\frac aq\Big)\frac{\varepsilon_q}{\sqrt q}, \qquad \varepsilon_q = 1 \ (q \equiv 1 \bmod 4), \quad \varepsilon_q = i \ (q \equiv 3 \bmod 4),$$

and a form with only cross terms first gets $u_j \to u_j + u_i$, which puts the coefficient of $u_iu_j$ on the diagonal. A variable left with a linear term and no square gives 0. The Legendre symbol comes from Euler's criterion, one modular power. So the result is exact, of the form $\omega^e\,\xi^f\,(\pm 1)\,i^t\,q^{-r/2}$ or 0, at a cost of an elimination on the touched columns, with no loop over residues.

Three classes follow, as `ExpectationModel.classes` names them.

1. Deterministic: (D1) and (D2) hold for the target. Then $\lvert\mathcal E\rvert = 1$ without noise, and by Theorem 24.1 a fault set multiplies it by $\omega^{\text{offset}_P}$ when no coin row touches $P$. When a coin row touches $P$, the average (24.8) over the outcomes is 0, although in each branch the value can still be a power of $\omega$ that the coins of the detectors fix. This is a column of the extended detector error model. `ExpectationModel.to_dem` exports it as an observable after the circuit's own, and its law is section 6.
2. Gauge: (D1) holds and (D2) fails. Then $\mathcal E = 0$ without noise, since its coin row is not zero. xtim's `drop_gauge_observables` drops such columns, and so does `to_dem` by default. With `drop_gauge=False` it refuses them (`GAUGE_EXPECTATION`), since a column whose noiseless value is a coin is not part of a coset model of detectors.
3. Born: (D1) fails. Then $\lvert\mathcal E\rvert$ is $q^{-r/2}$ or 0 with $r$ the rank of the form, for instance $q^{-1/2}$ for $\langle X\rangle$ on $T\lvert+\rangle$. `value` gives it exactly, and `to_dem` refuses the column (`BORN_EXPECTATION`): a fault changes the magnitude or the phase in a way that is not a shift of a coset. xtim's column marks this as a magnitude change.

The expectation of (24.8) averages over the outcomes of the shot. xtim's expectations are conditioned on the outcomes of the shot's detectors, observables and decisions. The two agree on a deterministic declaration without noise, where the value is the same in every branch. With noise they agree when no coin row of the fault set touches the declaration. When a coin is shared by the declaration and a detector, xtim reports $\pm\omega^k$ per shot, the value given the detector, while (24.8) gives the average 0. The column that `to_dem` exports is the shift of the exponent of a deterministic declaration, which is the same in both: a coin row that touches it makes its column random, as a coin makes an observable random. The value of a gauge or Born declaration given the outcomes is a conditional law that this section does not treat (section 24.11).

#### 24.7 IF blocks

xtim's `IF b[i] { ... }` runs a block when bit $i$ of an `INPUT_BITS` port is 1. The bits are caller data per shot, never the circuit's own records. The qudit version reads digits of $\mathbb{Z}_q$. A `BranchedCircuit` is a list of segments, each an sdim `Circuit` on the same qudits, and `add_if(i, segment, value=v)` guards a segment by the condition that input digit $i$ equals $v$. At $q = 2$ and $v = 1$ this is xtim's block. Equality is the natural condition at every q: a block is a list of arbitrary gates, so it runs or it does not, and comparing a digit with a value is what `IF` does for a bit. A block of Pauli gates that should act $b$ times is a record-free form of the record-controlled Paulis of `parity-gates` and is better written as such.

For a pattern of input digits the branched circuit resolves to an ordinary circuit, the unguarded segments and the taken blocks in order, and its law is Theorem 24.1. `PartitionedSampler` groups the shots of a call by the digits of the inputs that some condition reads, samples each group with the exact sampler of its resolved circuit (compiled on first use and kept), and puts the rows back in shot order. The detectors and observables are laid out over all segments (xtim's superset layout), with zeros and a false live mask where a shot did not take the block that declares them. Each group is seeded from the seed and its pattern, and as in xtim (its contract X3) a shot's row depends on the other shots of its group in the call. `sampler_for_pattern` gives the stream of one pattern. Record references inside a segment count back (`rec[-k]`), since the records before a segment depend on the blocks taken.

The cost is that of one sampler per pattern that occurs, and each is the sampler of section 24.5. Nothing is enumerated over patterns that do not occur, so sdim needs no cap on the number of driving inputs. xtim caps it at 20.

#### 24.8 Input ports and carried states

xtim's `INPUT_QUBITS` declares qubits that start in a state carried from another circuit, its producer. `compile_twirl_sampler_from_ideal_state` puts the producer's ideal state on the port, and a per-shot `input_pauli` frame adds a Pauli there.

The qudit definition is a composition. `input_state_of(producer, output_qudits)` keeps the producer without its noise (`without_noise`, the ideal state) and the output qudits in port order. `compile_sampler_from_carried_state(consumer, state, input_qudits)` builds one circuit: the producer without detectors or observables, then an `N1` of probability 0 on each port qudit, then the consumer with its input qudit $i$ renamed to output qudit $i$ and its other qudits fresh. The detectors, observables and decisions are the consumer's. The producer's measurements stay in the composite as records that no target reads, so the carried state is the mixture over their outcomes, as xtim's branches give it. The composite is an ordinary circuit, so Theorem 24.1 gives its law, relative to its noiseless values on the carried state.

A frame is a Pauli at the port. The zero-probability gates give the unit rows $(f, \tau)$ of an X and a Z fault on each port qudit, read once by the sweep. A shot with frame coefficients $e$ adds $\sum e\,(f, \tau)$ to its totals. By section 4 the law depends on the totals only, so the law of a shot with a frame is (24.4) at the summed totals, and the sampler adds the frame's rows to the rows that fired. `DecisionModel.law(faults, frame=...)` gives it. A frame row of zeros is the shot without a frame. Its layout is xtim's `input_pauli`: the X powers of the port qudits in port order, then their Z powers.

A frame sits between the gates of the producer and those of the consumer, so section 17 must not merge two gates across a port when the frame does not commute with their axis. We count the port gates as noise gates that can fire when we look for merges. If the axes of the composite commute without a merge across a port, the model serves every frame. If they commute only with such merges, we first do every merge that no port blocks, then merge across the ports, and only runs with an axis that fails to commute with another one. We keep one condition per pair of neighbouring gates in a run merged across a port. Let $W$ be the axis of the later gate, pushed back to the ports between the two gates. A frame with X powers $x_i$ and Z powers $z_i$ commutes with $W$ when

$$\sum_i (x_i s_i + z_i t_i) = 0 \pmod q,$$

where $s_i$ and $t_i$ are the commutators of $W$ with an X and a Z on port $i$, which the sweep of section 17.6 reads for the X and Z fault of every port. A frame that meets every condition commutes with the axis of each merged pair, so it moves past the pair as a fault does in section 17, and the law with this frame is the merged model's at the frame's totals. The test is on the whole frame: two entries that do not commute with $W$ alone can commute with it together. A frame that fails a condition is refused with `FAULT_BETWEEN_MERGED_GATES`, by `law` and by the sampler. A noise gate at the port that can only fire the frame's Pauli is refused in the same way. The two rules differ in one case. When either of two merges across ports is enough, the model does one of them for every frame, and a frame that commutes only with the other one is refused.

Two gates that stay apart keep their axis, and a random decision can then read an axis that the composite without ports does not have. At $q = 2$ such a decision is refused (section 24.9). An example is a $T$ in the producer and $T$; $H^\dagger$; $T$; $T$; $M$ in the consumer, with the record as a decision. When a decision is refused for this reason, we build the model again and also merge across the ports the gates whose axes it reads, and at last every gate, each merge with its condition. So a carried state is accepted without a frame whenever the composite without ports is.

Refused by name, as xtim does: an output qudit that is measured after its last gate (xtim's `RF_OUTPUT_MEASURED`), and an input qudit that the consumer resets before any other use. A producer and consumer whose axes do not commute in the composite are refused as section 8 refuses any circuit, with `NONCOMMUTING_T_GATES` naming the two gates. This is the qudit form of xtim's `LAW_LIMITATION_CARRIED_AXIS`. `bare_state_of` is `input_state_of` on every qudit that is not measured last.

#### 24.9 What holds at q = 2

The definitions of 24.1, 24.6, 24.7 and 24.8 are stated for every prime and reduce to xtim's at $q = 2$: raw decision bits, the $\pm 1$ expectation with its frame sign, `IF b[i]` as the condition digit $= 1$, and `input_pauli` as the X powers of the port qudits followed by their Z powers. With section 19 in place, `sdim.magic` serves the following at $q = 2$.

1. Decisions that are deterministic without noise by the test of section 19.6, whatever axes they read. Such a decision is a target of the law of section 19.5 like an observable, and its reference is its noiseless value.
2. Random decisions that see no T axis ($\mathrm{img}_{gk} = 0$ for every axis) and whose gauge columns are not in the row $\kappa'$ of a run that can be a term. No rotation term reaches such a decision, so its raw value is $r_k + \zeta_k\cdot u + F_k$ with $\zeta_k$ its gauge row mod 2, and its coins are independent of the coins of the terms. The joint law is the law of section 19.5 on the other targets, with the decisions' coin rows added to the coin space and their references to the offset. The references are solved as at $q = 3$: each combination of these decisions with no coin, pivoting on its last decision, is one more observable of a second sweep, and section 19.6 gives its value.
3. IF-partitioned circuits and carried states whose decisions are of these kinds, since they go through the same model.
4. Pauli expectations that are deterministic, or random and read no T axis (below).

The sampler is `MagicSampler` at $q = 2$ with the decisions' coins added. A sampler with input ports reads the terms of its faults and its frame by Theorem 19.1 itself: a term with $W = 2$ flips $\mathrm{img}$ and draws no coin, and the solve of the odd terms adds its flips. `tests/test_magic_decisions.py::test_qubit_decisions_against_the_statevector` and `test_qubit_deterministic_decision_on_t_axes` check the law against the statevector, and `tests/test_magic_columns_xtim.py` checks the samples of three circuits against xtim's (two-sample chi-square, false alarm $10^{-6}$).

A random decision that reads a T axis, or shares a gauge column with one, is refused at $q = 2$ with `QUBIT_ROTATED_DECISION`. This is a choice of scope and of cost, not a limit of the theory. At $q = 2$ the ratio of the T phases is $t(j)/t(j \oplus 1) = e^{-i\pi/4}\,i^{j}$ (up to the sign of the weight), so each value of the characteristic function is a quadratic Gauss sum with values in $\mathbb{Z}_4$, which is 0 or $2^{-r/2}e^{i\pi m/4}$ and has a closed form. A coin decision needs the signs and the odd-rotation solve of section 19.5 applied to its coin rows. A Born decision, whose characteristic function has modulus strictly between 0 and 1 somewhere, has a law that is the Fourier transform of these values over its Born directions, which costs $2^k$ for $k$ Born decisions, as in xtim, and its columns would be drawn from floating-point probabilities. sdim does neither yet.

Pauli expectations at $q = 2$ use a qubit gadget: `H` on the ancilla, `CZ` and `CNOT` for the Z and X factors, then $S^c$ on the ancilla with $c$ the number of qubits where the Pauli has a Y factor, since $W(x, z) = i^{x\cdot z}X^xZ^z$ (section 19.1) and the controlled gates give $i^{-kc}W(x, z)^k$ for $k \in \{0, 1\}$. A deterministic declaration (section 19.6) has the value $(-1)^{r_j + \text{offset}_j}$ when no coin row of the law of section 19.5 touches it, and 0 otherwise, and `to_dem` exports its column. A gauge declaration that reads no axis keeps its gauge coin under every fault set, since no rotation term reaches it, so its value is 0 and `to_dem` drops it. A random declaration that reads an axis is refused with `QUBIT_ROTATED_EXPECTATION`. Its value is one $\mathbb{Z}_4$ Gauss sum, as above, so a polynomial evaluation exists. It needs the $q = 2$ form of Lemma 24.1 with the signs of section 19.4, which this section does not write out. `tests/test_magic_expectations.py::test_qubit_values_match_the_statevector` checks the values at $q = 2$, and `test_qubit_dem_column_against_xtim` checks the column against xtim's stored detector error model. Here `parse_pauli` reads `Y` as xtim's Hermitian $Y = iXZ$ and a product such as `X0*Z0` as the same $W(1, 1) = Y$, while the operator product $XZ$ is $-iY$ at $q = 2$.

#### 24.10 Tests

| Formula | Test | Dimensions |
|---|---|---|
| Theorem 24.1 on four fixed circuits (coins tied to an axis, a check with coin decisions, rounds with restarts, a qudit measured and used again), every Pauli at every noise place and random pairs | `test_joint_law_matches_the_statevector` | 3, 5, 7 |
| Theorem 24.1 on random circuits, and every `BORN_DECISION` refusal on them | `test_random_circuits_match_the_statevector`, `test_born_decision_is_refused_and_not_uniform` | 3, 5, 7 |
| The coin rows in the coordinates of section 15.4 give the per-axis law | `test_chain_coordinates_give_the_per_axis_law` | 3, 5, 7 and the three large primes |
| The detector part of the joint law is the law of `sdim.magic` | `test_detector_part_is_the_law_of_sdim_magic` | 3, 5, 7 and the three large primes |
| Closed forms of coins and copies | `test_closed_forms_at_large_q` | the three large primes |
| The sampler against the statevector law (chi-square, false alarm $10^{-6}$), rows independent of the split | `test_sampler_matches_the_exact_law`, `test_seeded_rows_do_not_depend_on_the_split` | 3, 5 |
| Proposition 24.4 | `test_noiseless_prefix_contract` | 3, 5, 2147483629 |
| The $b_g$ terms of (24.2), faults that make a coin deterministic, and the solved offset at $q = 3$ | `test_joint_law_matches_the_statevector[phased_coins-*]`, `tests/test_review_columns.py` | 3, 5, 7 |
| A noiseless reference with a ninth-root part ($T^3 = Z$ at $q = 3$) | `test_ninth_root_reference_at_q3` | 3 |
| The law and the samples of raw decisions with axes of weight other than $\pm 1$ (`CS`, `CCZ`, repeated `T`) | `tests/test_magic_decisions.py::test_weighted_axes_match_the_statevector`, `test_decision_samples_equal_the_detector_on_the_same_record` | 3, 5, 7 |
| (24.9) for deterministic, gauge and Born declarations with frames and Y parts | `tests/test_magic_expectations.py::test_values_match_the_statevector` | 3, 5, 7 |
| (24.9) and the classes with axes of weight other than $\pm 1$ | `tests/test_magic_expectations.py::test_weighted_axes_match_the_statevector` | 3, 5, 7 |
| The Gauss sum: brute force, and invariance under a change of variables | `test_gauss_average_against_brute_force`, `test_gauss_average_is_invariant_under_a_change_of_variables` | 3, 5, 7 and the three large primes |
| The gadget's phase and its size | `test_square_phase_gadget`, `test_gadget_size_does_not_grow_with_q` | 3, 5, 7 and the three large primes |
| Columns of the detector error model and the refusals | `test_dem_columns` | 3, 5 and the three large primes |
| Carried states with frames, every Pauli at every noise place | `tests/test_magic_branches.py::test_carried_state_law_matches_the_statevector` | 3, 5, 7 |
| Random carried states with frames: the law, and every point of it from the sampler | `tests/test_magic_branches.py::test_random_carried_states_match_the_statevector` | 2, 3, 5 |
| A frame between two gates that merge across the port is refused when it does not commute with their axis | `tests/test_magic_branches.py::test_a_frame_between_merged_gates_is_refused`, `test_only_frames_that_do_not_commute_with_the_merge_are_refused` | 2, 3, 5, 7 and the three large primes |
| Decisions of a carried state are accepted when those of the composite are, with the statevector's laws | `tests/test_magic_branches.py::test_carried_decisions_are_accepted_when_the_composite_is` | 2, 3 |
| Frames in the sampler, IF partitions and their laws | `test_frames_in_the_sampler_follow_the_law`, `test_partitioned_sampler`, `test_partitioned_law_at_large_q` | 3, 5 and the three large primes |

#### 24.11 Open points

1. At $q = 3$ the offset of a fault set is solved from the exact phase (24.9), one evaluation per non-pivot decision, in Python. The sampler does it once per distinct set of chain totals of the shots with a term. A closed form, linear in $J$ as at $q \ge 5$, would remove that step. It does not exist on $W_T^{\perp} \cup W_0^{\perp}$ in general (section 24.3), and whether a fixed reference per set of totals has a short formula is not worked out.
2. Born decisions are refused at odd q. A sampler of their law would need the cubic sums of 24.4 or an approximation, and sdim does not offer an approximate law.
3. The expectation of 24.6 averages over the outcomes. The value in one branch, given the detector outcomes, is a conditional law that is not worked out for gauge and Born declarations.
4. At $q = 2$, random decisions on a T axis and random Pauli expectations that read a T axis are refused by name (section 24.9). Their characteristic values are $\mathbb{Z}_4$ Gauss sums with a closed form. The work left is the $q = 2$ form of Lemma 24.1 with the signs of section 19.4, and for Born decisions a law over their Born directions at a cost of $2^k$, as in xtim.

### 25. Sampling until accept, and the segment port

A protocol that prepares a magic state is run again and again until one run passes all its checks. xtim samples this with `xtim.attempts.sample_until_accept`, and serves one downstream consumer through `xtim.port`, which computes only the outputs that the consumer declares. This section gives the qudit definitions behind `sdim.attempts` and `sdim.port`, the proof that a run passes with positive probability, and the statistics of the sampler. It holds at every prime $q$. At $q = 2$ it is the rule of xtim.

#### 25.1 Attempts and stages

An attempt is one shot of a noisy circuit. We write $x_j \in \mathbb{Z}_q$ for the value of detector $j$ in the shot, relative to its noiseless value, as every sdim sampler reports it. A stage map gives every detector a stage $s(j) \in \{0, \dots, S - 1\}$ or $s(j) = -1$. A detector with $s(j) \ge 0$ is checked. We define the following:

1. Stage $k$ rejects the attempt when $x_j \ne 0$ for some checked detector $j$ with $s(j) = k$.
2. The attempt aborts at the smallest stage that rejects it.
3. The attempt is accepted when no stage rejects it, that is when $x_j = 0$ for every checked detector.

At $q = 2$ the value $x_j$ is xtim's detection event and $x_j \ne 0$ means that detector $j$ fired, so the rule is xtim's. It is the natural rule at odd $q$ for two reasons. First, $x_j = 0$ is exactly the event that detector $j$ reads its noiseless value, so an accepted attempt is one in which no check saw an error. Second, the rule does not depend on how the residues are labelled: the gates `MUL` $a$ and the inverse gates change a non-zero value of a detector into another non-zero value, and a rule that rejected only some non-zero residues would change with them.

#### 25.2 The acceptance proof

The theorem of section 8 makes every detector deterministic without noise, and the samplers refuse any other circuit. So with no fault every $x_j$ is 0, and the attempt is accepted. A mechanism that fires with probability 1 can still leave the checks alone. We use the following notion.

We say that axis $g$ sees a checked detector when $\mathrm{img}_{gj} \ne 0$ for some checked detector $j$. A fault with rows $(f, \tau)$ is harmless when $f_j = 0$ for every checked detector $j$ and $\tau_g = 0$ for every axis $g$ that sees a checked detector. For a model without T gates there are no axes, and a fault is harmless when its shift is zero on the checked detectors. Let $h_m$ be the probability that mechanism $m$ gives a harmless fault, the case that it does not fire included.

**Proposition 25.1.** $P(\text{accept}) \ge \prod_m h_m$.

*Proof.* The mechanisms fire independently, so the event $H$ that every mechanism gives a harmless fault has probability $\prod_m h_m$. On $H$ the totals of section 4 are sums of harmless rows, so $F_j = 0$ on every checked detector, and $T_g = 0$ on every axis that sees a checked detector. The offset (6.1) and the coin rows (6.2) are $F$ plus sums over the axes with $T_g \ne 0$ of multiples of $\mathrm{img}_g$. Every such axis has $\mathrm{img}_{gj} = 0$ on the checked detectors. So on the checked detectors the offset is $F$, which is zero there, and every coin row is zero there. Every checked detector reads 0. $\square$

The probabilities $h_m$ have closed forms:

1. A subgroup mechanism with probability $p$ and rows $r_1, \dots, r_n$ adds $\sum_i c_ir_i$ with $c$ uniform on $\mathbb{Z}_q^n$ when it fires. Let $L$ be the linear map $c \mapsto \sum_ic_ir_i$ restricted to the checked detectors and the axes that see them, and $k$ its rank. The harmless coefficients are the kernel of $L$, which has $q^{n-k}$ elements. So
$$h = 1 - p + p\,q^{-k} .$$
Since $q^{-k} > 0$, we get $h > 0$ for every $p \le 1$. A subgroup mechanism adds the zero vector with probability at least $p\,q^{-n}$.
2. A table mechanism fires with probability $p$ and then draws row $k$ of its table with probability $p_k/P$, where $P = \sum_kp_k$. Row $k$ is harmless when $\sum_jc_{kj}r_j$ is. So
$$h = 1 - p + p\sum_{k\ \text{harmless}}\frac{p_k}{P}.$$
This is 0 only for a table with $p = 1$ whose every row of positive probability is harmful.

`sdim.attempts.compile_attempts` computes every $h_m$ as an exact fraction from the floats that the sampler reads, with $P$ the exact sum of those floats, and refuses with `ATTEMPT_ACCEPT_NOT_PROVABLE`, naming the mechanism, when one is 0. Otherwise the product is a proof that $P(\text{accept}) > 0$, and the program keeps it, rounded down to a float so that the float is never above the exact bound. The rank $k$ is an elimination with modular inverses on the $n$ rows over the coordinates they touch. Its cost does not depend on $q$, and nothing loops over residues. The tests on the axes read $\tau$ per axis, the prefix sums of the chain rows of section 15.1.

The refusal is not a proof that $P(\text{accept}) = 0$. A forced mechanism can still have a harmful fault that another mechanism cancels. We refuse such circuits because deciding whether faults of several mechanisms cancel on the checked detectors is a search over their outcomes, and the proof would then cost more than the sampler.

At $q = 2$ xtim proves $P(\text{accept}) > 0$ with $h_m$ replaced by the probability $1 - p_m$ that mechanism $m$ does not fire, and refuses when some $p_m$ is 1. Since $h_m \ge 1 - p_m$, our bound is at least xtim's, and every circuit that xtim accepts is accepted here. The argument of Proposition 25.1 needs only one fact of the law: a fault set that rotates no axis that sees a checked detector leaves every checked detector at its shift $F_j$. This holds at $q = 2$ for a circuit without T gates, where `sdim.dem` samples it. It also holds at $q = 2$ with T gates, because a harmless fault commutes with every axis that sees a checked detector and so passes the T gates of those axes unchanged, while a rotation about an axis that commutes with every checked detector operator does not change the law of the checked detectors.

#### 25.3 The round rule and its law

`sample_until_accept(program, rows, seed, min_round)` returns, for every row, the attempts up to its first accept and its aborts by stage. The rule is xtim's. The pending rows $L_0$ are all rows in increasing order. Round $j$ proceeds as follows:

1. With `min_round` an integer, $m_j$ is that integer. With `"auto"`, $m_j = \min(4096, \lceil 24(D_j + 2)/(A_j + 1)\rceil)$ in integer arithmetic, where $D_j$ is the number of shots drawn before round $j$ and $A_j$ the number of rows that accepted before round $j$.
2. Let $n_j = \max(1, \lceil m_j/\lvert L_j\rvert\rceil)$. The round draws the next $\lvert L_j\rvert\,n_j$ shots of the stream. Row $L_j[i]$ owns the shots $D_j + i\,n_j$ to $D_j + (i+1)\,n_j - 1$.
3. Each row reads its shots in order up to and including its first accept. Its later shots are discarded. A row with an accept leaves $L$. The call ends when $L$ is empty.

**Proposition 25.2.** Let $a = P(\text{accept})$ and let $\pi_k$ be the probability that an attempt aborts at stage $k$. For every seed rule that makes the shots of the stream independent with the law of one attempt, the rows are independent, the attempts of each row are geometric, $P(\text{attempts} = t) = (1 - a)^{t-1}a$, and given its attempts the aborts of a row are multinomial with $t - 1$ trials and the probabilities $\pi_k/(1 - a)$.

*Proof.* The shots that a row owns in round $j$ are fixed by $L_j$, $n_j$ and $D_j$, and these depend only on the shots read in earlier rounds. Within a round the rows own disjoint shots. So, given the history up to round $j$, each pending row reads fresh independent attempts, and it stops at its first accept, a stopping time. The shots it discards are never read by any row. Joining the rounds, each row reads one sequence of independent attempts and stops at its first accept, and two rows never read the same shot. The law of the attempts and of the aborts given the attempts is that of independent trials stopped at the first success. $\square$

The rule does not change the law, only the number of shots drawn and discarded. `min_round=1` draws no shot that is not read.

#### 25.4 The stream

A call opens one stream: the exact sampler of the program compiled with the seed (`MagicSampler` for a circuit with a non-Clifford gate, `CompiledDemSampler` otherwise). Shot $x$ of the call is shot $x$ of that sampler. Both samplers draw blocks of 256 shots from a state that depends on the seed and the block index alone, so the values of a sampler do not depend on how its shots are split into calls, nor on the number of threads. A round is drawn in calls of at most 65536 shots. So the result of a call is a function of (program, seed, rows, `min_round`) alone. The constants 24 and 4096, the two formulas of 25.3, the order of ownership and the stream are frozen. A different rule gets a new value of `min_round`.

xtim splits its stream into segments of $2^{40}$ shots with derived seeds, because its engine allows $2^{44}$ shots per seed. sdim's stream has no such limit: the first $2^{62}$ blocks of a seed have distinct states. So sdim uses one stream per call and has no segment seeds.

#### 25.5 The segment port

`sdim.port.compile_segment(circuit, consume)` compiles a circuit for the outputs that a `Consume` declares, and `Segment.run(shots, seed)` returns a `Result` with those outputs and no others. This is `xtim.port`. The declarations are as follows:

| Declaration | Output | Route |
|---|---|---|
| `detectors`, `observables` | the values per shot | the exact sampler of the circuit, as in 25.4 |
| `groups` | per shot its group, per group its key, first shot, totals and law | the record route below |
| `model` | the model of the circuit on the segment: axes, rows, gauge columns | none, it is read once at compile |

The record route draws the fired mechanisms of each shot with the walk of `sdim.dem` (`return_fired`), adds their rows into the totals $(F, \tilde R)$ of the shot, with $\tilde R$ the chain totals of section 15.3, and groups the shots by their totals. By section 4 the law of a shot depends on its fault set only through its totals. So all shots of a group have one law, the coset law of section 6, and the route computes it once per group. It then draws each shot of the group uniformly on offset plus coins, with its coins from the same seed. This is a second exact stream of the same law, as in xtim, where the bare and the record surface are different byte streams of one distribution. The group key is the canonical byte string of the totals: the entries of $F$ and of $\tilde R$ in increasing index order, each an index and a residue as little-endian 64-bit integers.

xtim's group-indexed record surface has parts that belong to its engine and have no sdim meaning:

1. Plan contents (kind 0, a diagonal plan $S^a\cdot CZ$, and kind 2, a term-route plan) and their 128-bit digests describe the Clifford that xtim's engine applies to its stored output state for the shot. sdim keeps no output state on this route. The sdim equivalent is the law of the group, given by its totals: the rotation exponents $\eta_g = \lambda\sigma_gT_g$ of (4.1), the offset (6.1) and the coin space (6.2).
2. Layout-3 record keys (kind, length, content, $P_{\mathrm{rec}}$ words, $y$ words) are a byte layout of the engine, versioned by `RECORD_KEY_LAYOUT`. The sdim key is the totals as above. Two shots have equal keys exactly when they have equal totals, and then equal laws.
3. `group_prefix` ($P_{\mathrm{rec}}$, the Pauli frame of the record in X and Z words) is the Pauli part of xtim's residual. sdim reports its readout part, the shift $F$, which is what the law reads. The Pauli $P$ of (4.1) on the qudits is not formed.
4. `group_outcomes` ($u \Vert z$) are the coin and Born outcomes of the engine. The sdim equivalent is the coin draw of the shot on the basis of the group's coin space.
5. `signs(paulis)`, `born_dec`, `plan_structure`, `record_layout` and `output_wires` read xtim's output state and its `DECISION` and `OUTPUT_QUBITS` declarations. They need the output state of section 4 of the inventory and are not offered by the port.

#### 25.6 Cost

Compiling attempts costs the model, plus per mechanism with $n$ rows an elimination of $n$ vectors over the checked detectors and the axes that see them. A call of `sample_until_accept` costs about $\text{rows}/P(\text{accept})$ shots of the sampler, plus per shot a scan of its checked detectors in stage order. The record route of the port costs per shot the walk, the entries of the fired rows and a sort of them, and per group one law (section 11). Nothing depends on $q$: every value is a residue below $q < 2^{31}$, products are reduced at once, inverses come from `pow`, and the bound of 25.2 is a product of fractions whose denominators are powers of $q$ and of 2.

#### 25.7 Tests

| What | Test | Dimensions |
|---|---|---|
| The stage rule and `classify` against a direct scan | `test_classify_is_the_first_rejecting_stage` | 2, 3, 5, 7 |
| Proposition 25.1: $h_m$ in closed form against an enumeration of every outcome of the mechanism | `test_harmless_probability_matches_enumeration` | 2, 3, 5, 7 |
| The bound is at most the exact $P(\text{accept})$ of the statevector law, and positive | `test_bound_is_below_the_exact_acceptance` | 2, 3, 5, 7 |
| Refusal of a forced harmful table, and no refusal of a forced subgroup mechanism | `test_forced_table_is_refused`, `test_forced_subgroup_is_accepted` | 2, 3, 5 |
| Proposition 25.2: attempts and aborts against the exact law, z-tests | `test_attempts_follow_the_exact_law` | 2, 3, 5, 7 |
| The result does not depend on the round split, and min_round=1 reads every shot | `test_round_rule_contract`, `test_rows_read_the_stream_in_order` | 3, 2147483629 |
| Agreement with xtim's `sample_until_accept` at $q = 2$ (stored data, and a live run with `SDIM_XTIM_PYTHON`) | `test_agrees_with_xtim_statistics` | 2 |
| The record route of the port: equal keys give equal laws, the shots follow the exact law | `tests/test_port.py` | 2, 3, 5, 7 and the three large primes |

### 26. Rejected shots

A call with `postselect` keeps the shots in which every masked detector is 0. Its kept rows are those of the full call for the same seed, filtered on the mask. Most of the work of a rejected shot can still be left out.

Let $M$ be the masked detectors and $Y \subseteq M$ those that no row $\mathrm{img}_g$ of an axis touches. The rotation term of a shot (equation (15.3), and section 19.8 at $q = 2$) is a sum of rows img. So on $Y$ a shot equals the sum of the rows $f$ of its faults, for every value of the gauge coins. If that sum is not 0 somewhere on $Y$, the shot is rejected whatever the coins are. $Y$ depends on the program and the mask alone, and `MagicSampler._kept_plan` computes it once per mask. On xtim's `cultivation_d5` and `color5_cultivation` it holds 93 of the 107 detectors.

We draw a post-selected call as follows:

1. Add up the faults of a shot, as in a full call.
2. If the sum on $Y$ is not 0, take the shot's coins from the random stream without using their values, and go on to the next shot.
3. Otherwise rotate the shot in full and test all of $M$.

Step 2 is there for the stream. The coins of a shot come before the candidates of the next one, so a rejected shot that took no coins would change every later row of its block. Two calls with the same seed, with and without a mask, would then no longer agree. At odd $q$ we draw the coins and drop them, since a draw can be repeated. At $q = 2$ each coin is one number of the stream, so their count is enough. It is the number of gauge columns in the union of the rows $\kappa'$ of the shot's odd terms. The union over two faults is the union of the two when no chain holds a position of both. The extension (`native/src/magic_kept.hpp`) keeps that union for every fault and works it out again only for the shots in which two faults share a chain.

The test of this section is `tests/test_magic_postselect.py`. It compares the kept rows with the filtered full call at $q = 2, 3, 5, 7, 65537$ and $2147483629$, for several masks, split calls, thread counts and instruction sets, and the law of the kept shots with the state vector at $q = 2, 3, 5, 7$.

### 27. Many blocks at a time

At $q = 2$ a sampler with the C++ extension draws eight or sixteen blocks of 256 shots at the same time, for calls with and without a mask (`native/src/magic_kept.hpp`). Each block reads its own random stream in the order of section 26, so the rows of a seed do not change. A sampler makes the plan for this once it has drawn 100 shots per mechanism, since a shorter run does not earn it back.

Most of the time of a large circuit goes to the rotation of its shots. Two facts make it cheaper.

**The image is affine in the coins.** Fix the positions that the faults of a shot touch and the values there. This fixes the odd terms $g_1, \dots, g_n$ of the shot. Term $i$ adds $\mathrm{img}_{g_i}$ when $c_i + \kappa_{g_i} \cdot r$ is odd, with $r$ the coins of the gauge columns and $c_i$ a constant. The correction term of section 19.8 depends on the terms alone. So the image is $b + \sum_j r_j F_j$, where $F_j$ is the sum of $\mathrm{img}_{g_i}$ over the terms with $\kappa_{g_i, j} = 1$. One rotation with every coin at 0 gives $b$ and all $F_j$. The plan holds this map for every single fault, and each thread keeps the maps of 4096 combinations of faults that came up lately. The number of coins and their order are those of the rotation, so a stored map changes the time of a shot and nothing else.

**The correction needs few of the terms.** Let $K$ be the matrix with the rows $\kappa_{g_i}$. The correction reads a basis of $\mathrm{im}\,K \cap \ker K^T$ in reduced form. A term with a gauge column that no other term has is 0 in every vector of $\ker K^T$, and a term without a gauge column is 0 in every vector of $\mathrm{im}\,K$. We leave both kinds out until none is left. The reduced basis has a 0 at each of them, so its other entries stay as they are. We then eliminate the rows of $K$ for a basis of $\ker K^T$. Its vectors that are orthogonal to all of $\ker K^T$ are the ones we want, since $(\ker K^T)^\perp = \mathrm{im}\,K$.

The test of this section is `tests/test_magic_blocks.py`. It compares the rows with those of the compiled Python walk for three instruction sets, dense and bit-packed, with one and three threads, on circuits with one, two and four words of chain positions and with rows of one and two words.

### References

1. I. H. Kim, "Extended detector error model", arXiv 2612.09313.
2. xtim, https://github.com/ikim-quantum/xtim, `docs/xdem.md` and `docs/xtim_simulable_class.md`.
3. M. Howard and J. Vala, "Qudit versions of the qubit $\pi/8$ gate", Phys. Rev. A 86, 022316 (2012).
