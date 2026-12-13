# Method Design Rationale & Mathematical Derivations: Standalone Fixed-Scale Score vs. Pretrained Diffusion Score, and Ego Marginal vs. Joint Density

- **Created**: 2026-12-13 (v2 revised after peer audit)
- **Status**: Preserved design & mathematical reference for the upcoming `sec/3_method.tex` rewrite and `sec/4_experiments.tex` (Section 4.3 ablation) once final main-table results are locked. (`sec/3_method.tex` intentionally left unchanged for now per user instruction.)
- **Scope**: Pure data-driven Maximum-Density Inference (MDI), fixed-scale DSM, generator-decoupled ego trajectory optimization.

---

## 1. Question 1: Why Train a Standalone Fixed-Scale Score Network Instead of Reusing a Pretrained Diffusion Planner's Own Score?

### 1.1 Exact Mathematical Definitions of the Two Scores

#### (A) Time-Dependent Score of a Pretrained Diffusion Planner
In continuous-time VP-SDE / DDPM diffusion planners (such as Diffusion Planner), the forward process corrupts a clean **joint** future trajectory $X_0 = (z_0^e, z_0^n)$ (ego plus $M$ surrounding agents) across diffusion time $t \in [0, 1]$:
$$
X_t = \alpha_t X_0 + \sigma_t \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I),
$$
where $\alpha_t \to 1, \sigma_t \to 0$ as $t \to 0$ (clean data) and $\alpha_t \to 0$ as $t \to 1$ (prior noise). This defines a **time-indexed family** of joint densities
$$
p_t(x \mid c) = \int \mathcal{N}(x;\, \alpha_t x_0, \sigma_t^2 I)\, dP_0(x_0 \mid c).
$$
By Tweedie's formula, the exact score at diffusion time $t$ satisfies:
$$
s_{\text{diff}}(x, t, c)
:= \nabla_x \log p_t(x \mid c)
= -\frac{1}{\sigma_t}\,\mathbb{E}[\epsilon \mid X_t = x, c]
= \frac{\alpha_t\,\mathbb{E}[X_0 \mid X_t = x, c] - x}{\sigma_t^2}.
$$
Diffusion Planner's default parameterization predicts clean trajectories ($x_0$-prediction / `x_start`), $D_\theta(x, t, c) \approx D^*(x, t, c) := \mathbb{E}[X_0 \mid X_t = x, c]$, trained across the entire schedule $t \in (0, 1]$:
$$
\mathcal{L}_{x_0}(\theta)
= \mathbb{E}_{t,\, X_0, c,\, \epsilon}\!\left[\lambda(t)\,\big\|D_\theta(\alpha_t X_0 + \sigma_t \epsilon, t, c) - X_0\big\|_2^2\right].
$$
Converting $D_\theta$ into a score yields
$$
\hat{s}_{\text{diff}}(x, t, c) = \frac{\alpha_t D_\theta(x, t, c) - x}{\sigma_t^2}.
$$

#### (B) Standalone Fixed-Scale Conditional Ego Score (Ours)
We fix a single smoothing scale $\sigma > 0$ (e.g., $\sigma = 0.1$, with $\alpha \equiv 1$ and no diffusion timestep $t$) over the **ego trajectory alone** $z \in \mathbb{R}^{T\times 4}$:
$$
p_\sigma(z \mid c) = \int \mathcal{N}(z;\, z_0, \sigma^2 I)\, dP_0^{\text{ego}}(z_0 \mid c).
$$
A lightweight time-independent network $s_\phi(z, c)$ minimizes fixed-scale DSM:
$$
\mathcal{L}_{\mathrm{DSM}}(\phi) = \mathbb{E}_{(z_0, c),\, \epsilon}\!\left[\frac{1}{4T}\big\|\sigma s_\phi(z_0 + \sigma\epsilon, c) + \epsilon\big\|_2^2\right],
$$
whose population minimizer is the static gradient field of the single smoothed density:
$$
s^*(z, c)
= \nabla_z \log p_\sigma(z \mid c)
= -\frac{1}{\sigma}\,\mathbb{E}[\epsilon \mid Z = z, c]
= \frac{\mathbb{E}[Z_0 \mid Z = z, c] - z}{\sigma^2}.
$$

---

### 1.2 Why Fixing a Pretrained Diffusion Model at Small $t_0$ Is Insufficient (Exact Math)

A natural question is: *If we pick $t_0$ such that the effective additive noise scale $\tilde{\sigma}_{t_0} := \sigma_{t_0}/\alpha_{t_0} = \sigma$ (e.g., $0.1$), isn't the rescaled diffusion score theoretically equivalent?*

Indeed, in the rescaled additive-noise coordinate $Z = X_{t_0}/\alpha_{t_0} = X_0 + \tilde{\sigma}_{t_0}\epsilon$, we have $p_{\tilde{\sigma}_{t_0}}(z \mid c) = \alpha_{t_0}^{D} p_{t_0}(\alpha_{t_0} z \mid c)$, so **at the population optimum (for a single-agent variable)**,
$$
s_z^*(z, t_0, c) := \nabla_z \log p_{\tilde{\sigma}_{t_0}}(z \mid c) = \alpha_{t_0}\, s_{\text{diff}}(\alpha_{t_0} z, t_0, c).
$$
*(Note: evaluating $\hat{s}_{\text{diff}}(z, t_0, c)$ directly on unscaled clean $z$ without $z \mapsto \alpha_{t_0} z$ introduces a systematic contraction bias toward the origin because its fixed point satisfies $z = \alpha_{t_0}\mathbb{E}[X_0 \mid \dots]$ with $\alpha_{t_0} < 1$.)*

Even with proper $\alpha_{t_0}$ rescaling, four rigorous statistical and architectural gaps separate reusing a multi-scale $x_0$-predictor from training a dedicated fixed-scale score network:

#### 1.2.1 Exact $\sigma^4$ Excess-Risk Identity, Score Error Amplification, and Relative Error Near Modes
Write $D^*(z, t_0, c) := \mathbb{E}[X_0 \mid Z = z, c]$ and $\tilde{D}_\theta(z, t_0, c) := D_\theta(\alpha_{t_0} z, t_0, c)$ in the matched additive-noise coordinate $Z = X_0 + \tilde{\sigma}_{t_0}\epsilon$ (dropping the uniform dimension-averaging constant $1/D$ for clarity).

1. **Exact Excess-Risk Identity ($\tilde{\sigma}_{t_0}^4$ vs. $\sigma^2$):**
   By the orthogonal decomposition of conditional expectation ($\mathbb{E}[\langle \tilde{D}_\theta - D^*, D^* - X_0\rangle] = 0$), the excess $x_0$-prediction risk at timestep $t_0$ equals:
   $$
   \mathcal{L}_{x_0}(\theta; t_0) - \mathcal{L}_{x_0}^*(t_0) = \mathbb{E}\big[\|\tilde{D}_\theta(Z, t_0, c) - D^*(Z, t_0, c)\|_2^2\big].
   $$
   In the matched additive-noise coordinate, Tweedie's relation gives
   $$
   D^* = Z + \tilde{\sigma}_{t_0}^2 s_z^*, \qquad \tilde{D}_\theta = Z + \tilde{\sigma}_{t_0}^2 \hat{s}_z,
   $$
   where $\hat{s}_z(z, t_0, c) := \alpha_{t_0}\hat{s}_{\text{diff}}(\alpha_{t_0} z, t_0, c) = (\tilde{D}_\theta(z, t_0, c) - z)/\tilde{\sigma}_{t_0}^2$. Substituting directly yields the exact excess-risk identity:
   $$
   \boxed{\mathcal{L}_{x_0}(\theta; t_0) - \mathcal{L}_{x_0}^*(t_0) = \tilde{\sigma}_{t_0}^4\,\mathbb{E}\big[\|\hat{s}_z(Z, t_0, c) - s_z^*(Z, t_0, c)\|_2^2\big].}
   $$
   Correspondingly, by orthogonal decomposition around $s^*(Z, c) = -\frac{1}{\sigma}\mathbb{E}[\epsilon \mid Z, c]$ (since $\mathbb{E}[\sigma s^* + \epsilon \mid Z, c] = 0$), our fixed-scale DSM objective satisfies:
   $$
   \boxed{\mathcal{L}_{\mathrm{DSM}}(\phi) - \mathcal{L}_{\mathrm{DSM}}^* = \sigma^2\,\mathbb{E}\big[\|s_\phi(Z, c) - s^*(Z, c)\|_2^2\big].}
   $$
   - **What this rigorously proves:** In multi-scale $x_0$-training over $t \in (0, 1]$, the implicit weight placed on score accuracy $\mathbb{E}[\|\hat{s}_z - s_z^*\|_2^2]$ scales as $\lambda(t)\tilde{\sigma}_t^4$—collapsing by the **fourth power** of $\tilde{\sigma}_t$ near the clean end (e.g., $10^{-4}$ at $\tilde{\sigma}_{t_0}=0.1$ vs. $1$ at $\tilde{\sigma}_t=1$ when $\lambda(t)\equiv 1$). Thus, **a very small trajectory-reconstruction error in the low-noise regime does not guarantee a small score estimation error**.
   - **Precision caveat:** At a *single fixed* $\sigma$, $\sigma^4$ and $\sigma^2$ differ only by a constant factor $\sigma^2$, so changing loss form at fixed $\sigma$ is algebraically equivalent (as noted in `sec/3_method.tex`); the practical accuracy advantage comes from **concentrating 100% of training updates and capacity at the single target scale $\sigma$** together with **direct score parameterization** (avoiding numerical division by $\sigma^2$).

2. **Absolute Error Amplification & Explicit Relative Error Near Local Peaks:**
   Let $\delta_{x_0} := \tilde{D}_\theta(z, t_0, c) - D^*(z, t_0, c)$. Then the induced score error is
   $$
   e(z) = \hat{s}_z(z) - s_z^*(z) = \frac{\delta_{x_0}}{\tilde{\sigma}_{t_0}^2},
   $$
   and the **relative score error** satisfies:
   $$
   \boxed{\frac{\|\hat{s}_z(z) - s_z^*(z)\|_2}{\|s_z^*(z)\|_2}
   = \frac{\|\delta_{x_0}\|_2}{\tilde{\sigma}_{t_0}^2\,\|s_z^*(z)\|_2}
   = \frac{\|\tilde{D}_\theta(z, t_0, c) - D^*(z, t_0, c)\|_2}{\|D^*(z, t_0, c) - z\|_2}.}
   $$
   This formula directly exposes why local MDI operates in the exact regime most sensitive to denoiser approximation error:
   - The smoothing scale $\tilde{\sigma}_{t_0}^2$ is small (low-noise regime);
   - As iterates approach a local density maximum—or when refining already strong base proposals—the true gradient $\|s_z^*(z)\|_2 \to 0$ (equivalently $\|D^* - z\|_2 \to 0$), so any residual denoiser error $\|\delta_{x_0}\|_2$ produces a large relative gradient error.

3. **Connection to Proposition 3.1(b) (Sufficient Condition for Guaranteed Ascent Bound):**
   Recall Proposition 3.1(b): for $0 < \gamma \le 1$, the unprojected update satisfies
   $$
   f(z') - f(z) \ge \frac{\gamma\sigma^2}{2}\big(\|g(z)\|_2^2 - \|e(z)\|_2^2\big).
   $$
   Requiring $\|g(z)\|_2 > \|e(z)\|_2$—equivalently $\|D^* - z\|_2 > \|\delta_{x_0}\|_2$, i.e., relative score error $< 1$—is a **sufficient condition** guaranteeing that this lower bound is strictly positive (not a necessary-and-sufficient condition for $f(z') > f(z)$ itself). Because multi-scale $x_0$-training places $\tilde{\sigma}_{t_0}^4$ excess-risk weight on score accuracy at small $t_0$, keeping $\|\delta_{x_0}\|_2 < \|D^* - z\|_2$ near high-density proposals is substantially harder than with a dedicated fixed-scale score model.

#### 1.2.2 Capacity Concentration & Computational Efficiency
- A multi-scale diffusion planner (e.g., full joint DiT over ego + $M$ neighbors across all $t \in [0,1]$) splits capacity across global coarse generation, mid-scale interaction structuring, and fine denoising, and carries heavy per-step compute.
- A standalone fixed-scale score network focuses 100% of parameters and training budget on estimating one static gradient field $\nabla_z \log p_\sigma(z \mid c)$ and executes $K=20$ steps with a single frozen scene encoding.

#### 1.2.3 Cross-Planner Interface & Extra Dependencies
- Technically, one *could* freeze a pretrained Diffusion Planner and wrap it as an external score oracle to refine trajectories from non-diffusion planners (e.g., Flow Planner, TransFuser, PDM-Open, VLA models).
- However, doing so still inherits all drawbacks of multi-scale $x_0$-conversion above **plus** an awkward extra dependency: DP's score network requires **joint neighbor future trajectories** $z^n$ as co-inputs, creating the cross-planner compatibility and error-propagation issues analyzed in Section 2.2 below.
- Meanwhile, non-diffusion planners themselves (regression, imitation-scored selection, Mamba, auto-regressive, VLA) do not expose a native continuous trajectory score, and flow-matching velocity fields $v_t(x_t, t)$ only convert to scores under specific Gaussian paths with $1/(1-t)$ singularity near the clean end. Training a standalone ego-only fixed-scale score cleanly decouples the **density-maximization objective** from every upstream proposal generator.

*(Historical provenance note: `Score_Function/docs/research_plan_original.md` §0 line 12 also records early project observations that converting Diffusion Planner's `x_start` prediction to a score near the clean endpoint was numerically unstable and did not yield a reliable optimization direction.)*

---

## 2. Question 2: Why Learn the Ego Marginal Conditional Density Rather Than a Joint Ego–Neighbor Density?

### 2.1 Setup & Exact Commutation Identity
Let $z^e \in \mathbb{R}^{4T}$ denote the ego future trajectory (the decision variable handed to the ego controller) and $z^n \in \mathbb{R}^{4MT}$ denote the uncontrollable future trajectories of $M$ surrounding agents, given observed scene context $c$. *(Implementation precision: in our nuPlan instantiation, the frozen Diffusion Planner scene encoder encodes **neighboring-agent histories**, current ego state, static objects, and map/route features—not ego history.)*

Define the joint Gaussian-smoothed density:
$$
p_\sigma^{\text{joint}}(z^e, z^n \mid c)
= \iint \mathcal{N}(z^e;\, z_0^e, \sigma^2 I)\,\mathcal{N}(z^n;\, z_0^n, \sigma^2 I)\, dP_0(z_0^e, z_0^n \mid c).
$$
Integrating out $z^n$ commutes exactly with Gaussian smoothing (since $\int \mathcal{N}(z^n; z_0^n, \sigma^2 I)\, dz^n = 1$):
$$
p_\sigma^{\text{marg}}(z^e \mid c)
:= \int p_\sigma^{\text{joint}}(z^e, z^n \mid c)\, dz^n
= \int \mathcal{N}(z^e;\, z_0^e, \sigma^2 I)\, dP_0^{\text{ego}}(z_0^e \mid c).
$$

### 2.2 Core Mathematical Asymmetry: Sampling vs. Density Maximization

Joint ego–neighbor modeling is **not** inferior for representation learning or generative sampling—on the contrary, it is well-suited for modeling multi-agent interaction. The divergence appears specifically when switching from **sampling** to **density maximization** under ego-only closed-loop execution:

- **Under Sampling (Joint $\implies$ Exact Marginal):**
  $$
  (z^e, z^n) \sim p_\sigma^{\text{joint}}(\cdot, \cdot \mid c)
  \;\Longrightarrow\;
  z^e \sim p_\sigma^{\text{marg}}(\cdot \mid c).
  $$
  Sampling jointly and discarding $z^n$ preserves exact ego-marginal consistency; joint denoising is therefore completely sound for generative planners like Diffusion Planner.

- **Under Density Maximization / MDI (Generally Not Equivalent):**
  In general (except for special cases such as independent or symmetric unimodal distributions),
  $$
  \underbrace{\arg\max_{z^e}\max_{z^n}\log p_\sigma^{\text{joint}}(z^e, z^n \mid c)}_{\text{Joint density maximization}}
  \;\not\equiv\;
  \underbrace{\arg\max_{z^e}\log \int p_\sigma^{\text{joint}}(z^e, z^n \mid c)\, dz^n}_{\text{Marginal density maximization}}.
  $$

Attempting to use a joint score at inference therefore faces two structural problems:

#### Option A — Joint Density Ascent over $(z^e, z^n)$: Control-Authority Mismatch
- Ascending $\nabla_{(z^e, z^n)} \log p_\sigma^{\text{joint}}(z^e, z^n \mid c)$ updates both $z^e$ and $z^n$.
- In closed-loop evaluation (nuPlan NR/R and real driving), surrounding agents are **uncontrollable**—only $z^e$ is passed to the ego controller, and the optimized $z^n$ is discarded.
- The joint optimizer can increase $\log p_\sigma^{\text{joint}}$ by **shifting the uncontrollable neighbor trajectories $z^n$** (e.g., hallucinating cooperative yielding) rather than correcting $z^e$, producing updates that have no execution effect—or even degrade safety—once $z^n$ is discarded.
- **Normalized minimal counterexample (showing the two objectives can pick different ego plans):**

| Ego Plan | Neighbor $n_1$ | Neighbor $n_2$ | Ego Marginal $P(e \mid c)$ | $\max_n P(e, n \mid c)$ |
|---|---:|---:|---:|---:|
| Plan $A$ | 0.30 | 0.30 | **0.60** | 0.30 |
| Plan $B$ | 0.40 | 0.00 | 0.40 | **0.40** |

  Total probability sums to $0.30 + 0.30 + 0.40 + 0.00 = 1.00$. **Joint MAP** selects $(B, n_1)$ ($0.40 > 0.30$), whereas **Marginal MAP** selects $A$ ($0.60 > 0.40$). *(Scope note: this counterexample strictly proves the two optimization objectives are generally distinct; it does not by itself prove that marginal maximization is universally safer in every scenario.)*

#### Option B — Freezing Neighbor Predictions $\hat{z}^n$ and Ascending $\nabla_{z^e}\log p_\sigma^{\text{joint}}(z^e, \hat{z}^n \mid c)$
Holding $\hat{z}^n$ fixed avoids modifying neighbors (effectively maximizing the conditional density $p_\sigma(z^e \mid \hat{z}^n, c)$), but introduces **three distinct failure modes**:

1. **Over-Conditioning on One Realization:** Committing ego updates to a single sampled neighbor rollout $\hat{z}^n$ ignores multimodal uncertainty in surrounding agents' intent.
2. **Neighbor Forecast Error Propagation (Cross-Hessian Amplification):**
   Let $s_e(e, n, c) := \nabla_e \log p_\sigma^{\text{joint}}(e, n \mid c)$. If the supplied neighbor forecast contains error $\hat{n} = n + \delta_n$, a first-order Taylor expansion gives
   $$
   s_e(e, \hat{n}, c) \approx s_e(e, n, c) + \frac{\partial s_e}{\partial n}(e, n, c)\,\delta_n,
   $$
   i.e.,
   $$
   \boxed{\Delta s_e \approx \nabla_{en}^2 \log p_\sigma^{\text{joint}}(e, n \mid c)\,\delta_n.}
   $$
   Even if the joint score network were **exact**, upstream neighbor forecast errors $\delta_n$ directly corrupt the ego ascent direction in proportion to the ego–neighbor cross-Hessian $\nabla_{en}^2 \log p_\sigma^{\text{joint}}$—which is **largest precisely in tightly coupled interactive scenarios**.
3. **Cross-Planner & Iterative Compatibility Breakdown (and Added System Complexity):**
   - Many upstream planners do not produce DP-style joint ego–neighbor generative rollouts (e.g., Flow Planner with `predicted_neighbor_num=0`, PDM-Open, TransFuser, ego-only VLA models; even planners with an auxiliary agent prediction head such as PlanTF do not sample from a unified joint ego–neighbor generative model).
   - If one tries to patch this by running DP to sample $(e_{\mathrm{DP}}, n_{\mathrm{DP}}) \sim p(e, n \mid c)$ and feeding $(e_{\mathrm{Flow}}, n_{\mathrm{DP}})$ into a joint score, $n_{\mathrm{DP}}$ may be **behaviorally incompatible** with $e_{\mathrm{Flow}}$ even when $n_{\mathrm{DP}}$ is plausible for $e_{\mathrm{DP}}$.
   - Furthermore, as ego iterates $e^{(0)} \to e^{(1)} \to \dots \to e^{(K)}$ during score ascent, an initially compatible neighbor forecast $n^{(0)}$ can progressively lose compatibility with $e^{(k)}$. Preserving consistency would require maintaining and re-evaluating an ego-conditioned neighbor predictor $p(n \mid e^{(k)}, c)$ at every iteration, substantially increasing both training/inference complexity and compute overhead.

### 2.3 Exact Posterior-Expectation Identity for Ego Marginal Score (Implicit Marginalization via DSM)

Differentiating $p_\sigma^{\text{marg}}(z^e \mid c) = \int p_\sigma^{\text{joint}}(z^e, z^n \mid c)\, dz^n$ under the integral sign (justified by the smooth, exponentially decaying Gaussian kernel) yields an exact identity linking the ego marginal score to the joint score:
$$
\begin{aligned}
\nabla_{z^e}\log p_\sigma^{\text{marg}}(z^e \mid c)
&= \frac{\int \nabla_{z^e} p_\sigma^{\text{joint}}(z^e, z^n \mid c)\, dz^n}{p_\sigma^{\text{marg}}(z^e \mid c)} \\
&= \int \frac{p_\sigma^{\text{joint}}(z^e, z^n \mid c)}{p_\sigma^{\text{marg}}(z^e \mid c)}\,
        \nabla_{z^e}\log p_\sigma^{\text{joint}}(z^e, z^n \mid c)\, dz^n \\
&= \boxed{\mathbb{E}_{Z^n \mid Z^e = z^e,\, c}\!\left[\nabla_{z^e}\log p_\sigma^{\text{joint}}(z^e, Z^n \mid c)\right].}
\end{aligned}
$$

**Why direct ego DSM resolves all three issues cleanly:**
1. **Interaction is preserved via implicit marginalization:** Training fixed-scale DSM directly on ego demonstrations $(z_0^e, c)$ implicitly learns the exact posterior expectation of the joint ego-score averaged over plausible neighbor futures $p_\sigma(Z^n \mid Z^e = z^e, c)$ at **every** iterate $z^{e,(k)}$—without explicitly predicting, sampling, or re-inferring $p(n \mid e^{(k)}, c)$.
2. **Optimization variables match ego decision scope:** Every optimization variable is restricted strictly to the ego trajectory space handed to the ego controller (noting that actual downstream controllers/trackers may still incur tracking error relative to the planned trajectory), avoiding wasted updates on uncontrollable neighbor trajectories.
3. **True planner-agnostic compatibility & lower cost:** No explicit neighbor-future interface is required from upstream planners, avoiding $(e_{\text{upstream}}, n_{\text{DP}})$ incompatibility, cross-Hessian error propagation from $\delta_n$, and joint-agent training/inference overhead.

---

## 3. Ready-to-Adapt Manuscript Prose (for Future `sec/3_method.tex` Rewrite)

### Compact Main-Text Paragraph (Target: End of Section 3.2, ~130 words)
> Unlike multi-scale diffusion planners~\citep{zheng2025diffusionplanner}, $s_\phi$ takes \emph{no} diffusion timestep conditioning and directly models the marginal conditional ego density $p_\sigma(z \mid c)$.
> In multi-scale $x_0$-prediction, the excess reconstruction risk at effective noise scale $\tilde{\sigma}_{t_0} = \sigma_{t_0}/\alpha_{t_0}$ equals $\tilde{\sigma}_{t_0}^4 \mathbb{E}[\|\hat{s}_z - s_z^*\|_2^2]$, so small trajectory-reconstruction error at low noise does not ensure low score error; moreover, the relative score error $\|\delta_{x_0}\|_2 / \|D^* - z\|_2$ grows both at small $\tilde{\sigma}_{t_0}$ and near density peaks ($\|s_z^*\|_2 \to 0$).
> Similarly, although joint ego--neighbor modeling is natural for sampling---where discarding sampled neighbors preserves the ego marginal---joint density maximization generally differs from ego-marginal maximization and can allocate updates to uncontrollable neighbor trajectories, whereas conditioning on fixed neighbor predictions propagates forecast error through $\nabla_{en}^2 \log p_\sigma^{\text{joint}}$ and breaks compatibility with diverse upstream proposals.
> Directly learning $\nabla_z \log p_\sigma(z \mid c) = \mathbb{E}_{Z^n \mid Z^e=z, c}[\nabla_z \log p_\sigma^{\text{joint}}(z, Z^n \mid c)]$ concentrates model capacity at the target scale $\sigma$, restricts optimization variables to the ego trajectory space, and implicitly marginalizes over ego-conditioned neighbor futures across all compatible planners.

*(Full derivations of the $\tilde{\sigma}_{t_0}^4$ excess-risk identity, relative score error, cross-Hessian propagation, and marginal-score posterior expectation identity can be placed cleanly in Appendix Section A if main-text space is tight.)*

---

## 4. Planned Zero-Training Controlled Ablation Spec (for Future Section 4.3)

Evaluate on `DP test14-hard NR` (272 scenes, seed `20260922`, $K=20, \gamma=0.1$) to test practical closed-loop behavior against frozen DP's native score:

| Variant | Extra Training? | Updates Neighbors $z^n$? | Optimization Target & Fair Protocol |
|---|---|---|---|
| Base Diffusion Planner ($K=0$) | No | — | Native DP sampling baseline |
| DP Native Score (frozen $\hat{z}^n$, matched $\tilde{\sigma}_{t_0}\approx 0.1$) | No | No | Convert frozen DP's `x_start` at $\sigma_{t_0}/\alpha_{t_0}=0.1$ with exact $\alpha_{t_0}$ scaling; hold sampled $\hat{z}^n$ fixed |
| DP Native Score (joint $(z^e, z^n)$ ascent, matched $\tilde{\sigma}_{t_0}\approx 0.1$) | No | Yes | Simultaneously update ego and valid neighbors with frozen DP score; execute ego only |
| **Standalone Fixed-Scale Ego Score (Ours, $\sigma=0.1$)** | Existing model | No | Dedicated time-independent ego marginal score $s_\phi(z^e, c)$ |

### Mandatory Experimental Controls & Verification Checks
1. **Shared initialization:** All four variants start from the **exact same DP initial sample** per scenario/step, including the **exact same initial neighbor predictions $\hat{z}^n$**.
2. **Matched inference harness:** Unify speed gating, heading projection, normalization, random seed, and valid-neighbor masks across all variants so no auxiliary implementation differences confound comparison.
3. **Step-1 implementation sanity check:** From identical initialization $(z^{e,(0)}, \hat{z}^{n,(0)})$, the **frozen-neighbor** and **joint-ascent** DP Native Score variants must produce **bit-for-bit (up to float precision) identical first-step ego updates** $z^{e,(1)}$, because $\hat{z}^n$ has not yet diverged at $k=0$.
4. **Causal attribution boundary:** Because training objective/schedule, network architecture, and target distribution (joint vs. marginal) differ simultaneously between frozen DP native score and our standalone score network, this 4-way comparison evaluates the **combined practical advantage** of our design rather than attributing the entire gain to any single factor in isolation. Do not report empirical outcomes until executed and logged.
