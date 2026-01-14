# Original Merge Algorithms: CEM and LMR (MergeKit Extension)

**Scope:** This document specifies two fully original, data-free merge operators implemented in this repository:

- **CEM** — Coherent Energy Merge (`merge_method: cem`)
- **LMR** — Log-Mass-Ratio Merge (`merge_method: lmr`)

Both operators work in **task-vector space** (relative to a `base_model`) and require no calibration data.

---

## 1. Notation and Assumptions

### 1.1 Notation

Let:

- Base model parameters (per-tensor): \(\theta_0\)
- Source model parameters (same architecture): \(\theta_i\), for \(i=1,\dots,M\)
- **Task vector** (delta from base):  
  \[
  \Delta_i \;:=\; \theta_i - \theta_0
  \]
- User-specified per-model scalar merge weights: \(w_i\in\mathbb{R}\) (provided via per-model `weight`)

We define a **weighted task vector**:
\[
v_i \;:=\; w_i\,\Delta_i
\]

All operators below are applied **elementwise** over parameter coordinates. For a given scalar coordinate \(k\) within a tensor, we write \(v_{i,k}\), \(\Delta_{i,k}\), etc.

### 1.2 Assumptions

1. **Homologous checkpoints:** All \(\theta_i\) share identical tensor shapes and semantics (same base architecture and parameter naming).
2. **Base model availability:** A `base_model` exists such that task vectors \(\Delta_i\) are well-defined.
3. **Data-free setting:** No gradients, activations, or training data are used; only parameter tensors are available.
4. **Numeric stability:** A small \(\varepsilon>0\) is used to avoid division-by-zero and log singularities.

### 1.3 Design constraints (stated as requirements)

The operators are designed to satisfy:

- **(R1) Sign-conflict suppression:** If two or more source deltas strongly disagree in sign for a coordinate, the merged delta should shrink toward zero for that coordinate.
- **(R2) Scale homogeneity:** If all \(v_i\) are scaled by a constant \(c\), the merged delta scales by the same \(c\).
- **(R3) Permutation symmetry:** The merge result should be invariant to reordering of the input models.
- **(R4) GPU/CPU efficiency:** Per-coordinate computation should be expressible using fused tensor ops (no Python loops over coordinates).

---

## 2. CEM: Coherent Energy Merge (`cem`)

### 2.1 Core definitions

Fix exponent \(p>0\). Define **energy** per model and coordinate:
\[
e_{i,k} \;:=\; \lvert v_{i,k}\rvert^{p}
\]

Define an **elementwise energy distribution** (a simplex over models for each coordinate):
\[
r_{i,k} \;:=\; \frac{e_{i,k}}{\sum_{j=1}^{M} e_{j,k} + \varepsilon}
\qquad\Rightarrow\qquad
\sum_{i=1}^{M} r_{i,k} \approx 1
\]

Define the **energy-weighted signed mean**:
\[
\bar\delta_k \;:=\; \sum_{i=1}^{M} r_{i,k}\, v_{i,k}
\]

Define **sign coherence** as the absolute expected sign under \(r_{\cdot,k}\):
\[
c_k \;:=\; \left\lvert \sum_{i=1}^{M} r_{i,k}\,\operatorname{sign}(v_{i,k}) \right\rvert
\qquad\text{so } c_k\in[0,1]
\]

Define an **effective contributor count** via inverse Simpson concentration:
\[
n_{\text{eff},k} \;:=\; \frac{1}{\sum_{i=1}^{M} r_{i,k}^{2} + \varepsilon}
\qquad\text{so } n_{\text{eff},k}\in[1,M]
\]

Normalize this to a dispersion score \(d_k\in[0,1]\) (for \(M>1\)):
\[
d_k \;:=\; \frac{n_{\text{eff},k}-1}{M-1}
\]

Define an **adaptive coherence exponent**:
\[
\gamma_{\text{eff},k} \;:=\; \gamma_0 + \gamma_1\, d_k
\]
with \(\gamma_0\ge 0\), \(\gamma_1\ge 0\).

Finally define CEM’s merged coordinate:
\[
\delta^{\star}_k \;:=\; c_k^{\,\gamma_{\text{eff},k}}\;\bar\delta_k
\]
and the merged parameters:
\[
\theta_{\text{cem}} \;:=\; \theta_0 + \delta^{\star}
\]

### 2.2 Intuition (formal)

- \(r_{i,k}\) concentrates on models whose updates have large magnitude at coordinate \(k\).
- \(c_k\) measures whether those large-magnitude updates **agree in direction** (sign).
- \(n_{\text{eff},k}\) measures whether the coordinate is dominated by a single model (\(\approx 1\)) or is shared among many (\(\approx M\)).
- The exponent \(\gamma_{\text{eff},k}\) increases with dispersion so that **multi-model** conflicts are penalized more strongly than single-dominant coordinates.

### 2.3 Properties

**P1. Scale homogeneity.** For any scalar \(c\), replacing \(v_{i,k}\leftarrow c v_{i,k}\) yields:

- \(e_{i,k}\leftarrow |c|^p e_{i,k}\) and thus \(r_{i,k}\) unchanged.
- \(\bar\delta_k\leftarrow c\bar\delta_k\).
- \(c_k\) unchanged (depends on signs and \(r\)).
- Therefore \(\delta_k^{\star}\leftarrow c\delta_k^{\star}\).

**P2. Exact cancellation under perfect two-way conflict.** For two models with equal energy and opposite signs at coordinate \(k\):
\[
v_{1,k}=a,\quad v_{2,k}=-a\quad (a\ne 0)
\]
then \(r_{1,k}=r_{2,k}=1/2\) and \(c_k=|\tfrac12 - \tfrac12|=0\), so \(\delta_k^{\star}=0\).

**P3. Single-model reduction.** If \(M=1\), then \(r_{1,k}=1\), \(c_k=|\operatorname{sign}(v_{1,k})|\in\{0,1\}\), and dispersion term is disabled in implementation (treated as \(d_k=0\)). The output reduces to \(\theta_0+v_1\) (except where \(v_{1,k}=0\), in which case the update is 0).

### 2.4 Why CEM is not equivalent to existing MergeKit methods

CEM differs structurally from the following widely used families:

- **Linear / Task Arithmetic:** produce \(\delta_k = \sum_i \alpha_i v_{i,k}\) with \(\alpha_i\) not depending on coordinate \(k\). CEM uses \(r_{i,k}\) that **depends on \(|v_{i,k}|\)**, so it cannot be represented as a fixed linear combination unless all \(|v_{i,k}|\) share a specific degenerate pattern across \(k\).

- **TIES / sign-election masking:** TIES-style methods apply a **hard boolean mask** based on a majority sign criterion (or a sign-weighted variant), then aggregate only masked deltas. CEM instead uses a **continuous** coherence scalar \(c_k\in[0,1]\) and never performs sign-based hard selection.

- **DARE / DELLA / Breadcrumbs:** these rely on explicit sparsification (random or magnitude-based) of task vectors prior to merging, plus optional rescaling. CEM’s core operator is deterministic, per-coordinate, and does not require random dropping. (CEM includes an optional final top-|δ| pruning knob, but the merge operator itself does not depend on that sparsification step.)

---

## 3. LMR: Log-Mass-Ratio Merge (`lmr`)

### 3.1 Core definitions

Fix exponent \(p>0\). Define energy:
\[
m_{i,k} := |v_{i,k}|^p
\]

Split energy into positive vs. negative sign mass:
\[
P_k := \sum_{i=1}^{M} m_{i,k} \;\mathbf{1}[v_{i,k}\ge 0],
\qquad
N_k := \sum_{i=1}^{M} m_{i,k} \;\mathbf{1}[v_{i,k}< 0]
\]

Define the **log-mass-ratio**:
\[
\ell_k := \log(P_k+\varepsilon) - \log(N_k+\varepsilon)
\]

Define a **soft direction** via a bounded odd nonlinearity (tanh):
\[
s_k := \tanh(\kappa\,\ell_k)
\qquad\text{where } \kappa>0
\]

Define a **magnitude** via a coordinatewise power mean:
\[
a_k := \left( \frac{1}{M}\sum_{i=1}^{M} m_{i,k} + \varepsilon \right)^{1/p}
\]

Finally define the merged coordinate:
\[
\delta_k^{\star} := s_k\,a_k
\]
and merged parameters:
\[
\theta_{\text{lmr}} := \theta_0 + \delta^{\star}
\]

### 3.2 Interpretation

- \(\ell_k\) is a continuous signed measure of whether *positive* or *negative* energy dominates at coordinate \(k\).
- \(s_k\) is a smooth proxy for “which sign wins”, with soft saturation controlled by \(\kappa\).
- \(a_k\) captures how strong the coordinate update is in magnitude, independent of direction selection.

### 3.3 Properties

**P1. Scale homogeneity.** Scaling \(v_{i,k}\leftarrow c v_{i,k}\) yields:

- \(P_k, N_k\leftarrow |c|^p P_k, |c|^p N_k\) so \(\ell_k\) unchanged.
- \(a_k\leftarrow |c| a_k\).
- Thus \(\delta_k^{\star}\leftarrow c\delta_k^{\star}\).

**P2. Perfect cancellation when positive and negative energy balance.** If \(P_k=N_k\), then \(\ell_k=0\) and \(s_k=0\), hence \(\delta_k^{\star}=0\).

**P3. Two-model equal magnitude opposite sign.** Same as P2, with \(P_k=N_k\Rightarrow\delta_k^{\star}=0\).

### 3.4 Why LMR is not equivalent to existing MergeKit methods

LMR differs structurally from:

- **Linear / Task Arithmetic:** LMR’s direction uses \(\log(P_k) - \log(N_k)\), which is nonlinear in \(v_{i,k}\). Therefore LMR cannot be expressed as a coordinate-independent weighted sum.

- **TIES / sign-election:** LMR does not compute a majority sign over raw deltas; it computes a log ratio of **energy mass**, then passes through \(\tanh\). This is continuous and magnitude-aware by construction.

- **Pruning-based methods (DARE/DELLA/Breadcrumbs):** LMR does not require explicit sparsification of deltas; it is defined for dense task vectors. (Optional final pruning is available as an engineering knob, not as a definition prerequisite.)

---

## 4. Implementation Notes (Repository)

### 4.1 MergeKit integration points

- `mergekit/merge_methods/cem.py` registers `cem` via the `@merge_method` decorator.
- `mergekit/merge_methods/lmr.py` registers `lmr` similarly.
- `mergekit/merge_methods/__init__.py` imports both modules to ensure registration.
- `docs/merge_methods.md` documents both methods.

### 4.2 Parameter mapping (YAML)

Both methods require:

- `base_model: ...`
- per-model `weight` inside `models: ... parameters: ...`

Example:

```yaml
merge_method: cem   # or lmr
base_model: path/to/base
models:
  - model: path/to/model_a
    parameters: { weight: 0.6 }
  - model: path/to/model_b
    parameters: { weight: 0.4 }
parameters:
  # method-specific
  p: 2.0
  gamma0: 1.0
  gamma1: 1.0
  # or (for lmr) kappa: 0.5
```

### 4.3 Optional pruning

Both implementations provide a final optional `density < 1` pruning on the produced update \(\delta^{\star}\). This is intentionally placed **after** the core operator so that the core merge definition remains independent of any sparsification scheme.

---

## 5. Minimal Sanity Checks (Analytic)

For two scalars \(v_1=+1\), \(v_2=-1\) with equal weights:

- **CEM:** \(r_1=r_2=1/2\), \(\bar\delta=0\), \(c=0\Rightarrow\delta^{\star}=0\).
- **LMR:** \(P=N\Rightarrow\ell=0\Rightarrow s=0\Rightarrow\delta^{\star}=0\).

For \(v_1=+2\), \(v_2=+1\), \(p=2\):

- **CEM:** \(r_1=4/5\), \(r_2=1/5\), \(\bar\delta= (4/5)2 + (1/5)1 = 9/5\), \(c=1\Rightarrow\delta^{\star}=9/5\) (if \(\gamma\) exponents nonnegative).
- **LMR:** \(P>0, N=0\Rightarrow\ell>0\Rightarrow s\approx 1\), \(a=\sqrt{(4+1)/2}=\sqrt{2.5}\), so \(\delta^{\star}\approx\sqrt{2.5}\).

These methods are intentionally **not** identical: CEM behaves like an energy-weighted signed mean (with coherence gating), while LMR decouples direction and magnitude.

---

## 6. Notes on Originality Checks

These methods are defined by the exact equations in Sections 2 and 3 and implemented directly in code. In addition to internal code review, web-based checks were performed against publicly described merge families (Task Arithmetic, TIES, DARE, Model Breadcrumbs, DELLA) and broader surveys of model merging methods to ensure the defining equations are not reproduced verbatim.

References used for baseline comparisons (non-exhaustive):

- Task Arithmetic / task vectors: Ilharco et al. (2022/2023 lineage) and subsequent surveys.
- TIES, DARE, Breadcrumbs, DELLA: see MergeKit’s existing method references and the associated papers.

(Originality cannot be proven universally; it is supported here by structural non-equivalence arguments and a targeted literature search.)
