# Method Design Rationale & Mathematical Derivations: Standalone Fixed-Scale Score vs. Pretrained Diffusion Score, and Ego Marginal vs. Joint Density

- **Created**: 2026-12-13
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
where $\alpha_t \to 1, \sigma_t \to 0$ as $t \to 0$ (clean data) and $\alpha_t \to 0$ as $t \to 1$ (prior noise). This defines a **time-indexed family** of marginal densities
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
Diffusion Planner's default parameterization predicts clean trajectories ($x_0$-prediction / `x_start`), $\hat{x}_0(x, t, c) \approx \mathbb{E}[X_0 \mid X_t = x, c]$, trained over the entire schedule $t \in (0, 1]$:
$$
\mathcal{L}_{\text{diff}}(\theta)
= \mathbb{E}_{t,\, X_0, c,\, \epsilon}\!\left[\lambda(t)\,\big\|\hat{x}_0(\alpha_t X_0 + \sigma_t \epsilon, t, c) - X_0\big\|_2^2\right].
$$
Converting $\hat{x}_0$ into a score yields
$$
\hat{s}_{\text{diff}}(x, t, c) = \frac{\alpha_t \hat{x}_0(x, t, c) - x}{\sigma_t^2}.
$$

#### (B) Standalone Fixed-Scale Conditional Ego Score (Ours)
We fix a single smoothing scale $\sigma > 0$ (e.g., $\sigma = 0.1$, with $\alpha \equiv 1$ and no diffusion timestep $t$) over the **ego trajectory alone** $z \in \mathbb{R}^{T\times 4}$:
$$
p_\sigma(z \mid c) = \int \mathcal{N}(z;\, z_0, \sigma^2 I)\, dP_0^{\text{ego}}(z_0 \mid c).
$$
A lightweight time-independent network $s_\phi(z, c)$ minimizes fixed-scale DSM:
$$
\mathcal{L}(\phi) = \mathbb{E}_{(z_0, c),\, \epsilon}\!\left[\frac{1}{4T}\big\|\sigma s_\phi(z_0 + \sigma\epsilon, c) + \epsilon\big\|_2^2\right],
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

A sharp reviewer will ask: *If we pick $t_0$ such that the effective noise-to-signal ratio $\tilde{\sigma}_{t_0} := \sigma_{t_0}/\alpha_{t_0} = \sigma$ (e.g., $0.1$), isn't the rescaled diffusion score theoretically identical?*

Indeed, setting $Z = X_{t_0}/\alpha_{t_0} = X_0 + \tilde{\sigma}_{t_0}\epsilon$ gives $p_{\tilde{\sigma}_{t_0}}(z \mid c) = \alpha_{t_0}^{D} p_{t_0}(\alpha_{t_0} z \mid c)$, so **at the population optimum (for a single-agent variable)**,
$$
\nabla_z \log p_{\tilde{\sigma}_{t_0}}(z \mid c) = \alpha_{t_0}\, s_{\text{diff}}(\alpha_{t_0} z, t_0, c).
$$
However, four structural and statistical gaps break this equivalence in practice:

1. **Multi-Scale Loss Under-Weighting & Proposition 3.1(b) Signal-to-Noise Failure (`x_start` Near $t \to 0$):**
   - Let the $x_0$-predictor have approximation error $\delta_{x_0}(x, t_0) := \hat{x}_0(x, t_0, c) - \mathbb{E}[X_0 \mid X_{t_0}=x, c]$.
   - Converting to the $z$-space score produces score error
     $$
     e(z) = \hat{s}_z(z) - \nabla_z \log p_{\tilde{\sigma}_{t_0}}(z \mid c) = \frac{1}{\tilde{\sigma}_{t_0}^2}\,\delta_{x_0}(\alpha_{t_0} z, t_0),
     $$
     amplifying raw $x_0$ error by $1/\tilde{\sigma}_{t_0}^2$ (e.g., $100\times$ at $\tilde{\sigma}_{t_0}=0.1$).
   - Even when the $\tilde{\sigma}_{t_0}^2$ factor cancels in the update step $\Delta z = \gamma \tilde{\sigma}_{t_0}^2 \hat{s}_z(z) = \gamma(\hat{x}_0(\alpha_{t_0} z, t_0, c) - z)$, check **Proposition 3.1(b)**'s ascent condition:
     $$
     f(z') - f(z) \ge \frac{\gamma\tilde{\sigma}_{t_0}^2}{2}\big(\|g(z)\|_2^2 - \|e(z)\|_2^2\big) > 0
     \iff \|g(z)\|_2 > \|e(z)\|_2
     \iff \big\|\mathbb{E}[X_0 \mid Z=z, c] - z\big\|_2 > \big\|\delta_{x_0}(\alpha_{t_0} z, t_0)\big\|_2.
     $$
   - Because the true local mean-shift signal $\|\mathbb{E}[X_0 \mid Z=z, c] - z\|_2$ shrinks to $O(\tilde{\sigma}_{t_0})$ near small $t_0$, the irreducible MSE $\mathbb{E}[\|X_0 - \mathbb{E}[X_0 \mid X_{t_0}]\|_2^2]$ under an unweighted multi-scale $x_0$-loss scales as $O(\sigma_{t_0}^2)$—roughly **$100\times$ smaller** at $\sigma_{t_0}=0.1$ than at $\sigma_t=1.0$. Consequently, multi-scale $x_0$ training allocates negligible gradient weight to the small-noise band and leaves residual $\|\delta_{x_0}\|_2$ that is small globally yet large relative to the $O(\tilde{\sigma}_{t_0})$ local ascent signal, violating Proposition 3.1(b).
   - *(Additionally, evaluating $\hat{s}_{\text{diff}}(z, t_0, c)$ on unscaled clean $z$ without $\alpha_{t_0} z$ introduces systematic contraction bias toward the origin because the fixed point satisfies $z = \alpha_{t_0}\mathbb{E}[X_0 \mid \dots]$ with $\alpha_{t_0} < 1$.)*
   - By contrast, our fixed-scale DSM objective $\mathbb{E}[\frac{1}{4T}\|\sigma s_\phi(z_0 + \sigma\epsilon, c) + \epsilon\|_2^2]$ normalizes the regression target to unit variance $\epsilon \sim \mathcal{N}(0, I)$ **exclusively at the single target scale $\sigma$**, dedicating 100% of parameters and training updates to minimizing $\|e(z)\|_2$ where ascent actually occurs.

2. **Capacity Dilution & Inference Overhead:**
   - A multi-scale diffusion backbone (e.g., full DiT over ego + neighbors across all $t \in [0,1]$) splits capacity across global coarse generation, mid-scale interaction structuring, and fine denoising, and is far heavier per step.
   - A dedicated time-independent score head focuses 100% of capacity on one static density field and executes $K=20$ steps with a single frozen scene encoding.

3. **Generator Independence (Architectural & Paradigm Decoupling):**
   - Reusing a diffusion model's score restricts MDI to diffusion planners.
   - Regression planners (TransFuser, LTF, Urban Driver, PDM-Open), imitation-scored selectors (PlanTF, PLUTO w/o refine), Mamba/VLA planners (DRAMA, ReCogDrive, SimWAM, AUGUstus), and auto-regressive token planners (DriveGPT) **do not expose a continuous trajectory score**; flow-matching velocity fields $v_t(x_t, t)$ only convert to scores under specific Gaussian paths and suffer $1/(1-t)$ singularity near the clean endpoint.
   - Training a standalone score decouples the **inference objective** from the **proposal generator**, allowing one shared checkpoint to optimize trajectories across all compatible planner families.

4. **Joint vs. Marginal Modeling Mismatch (Detailed in Section 2 Below):**
   - Diffusion planners like Diffusion Planner model the **joint** ego–neighbor distribution, whose score cannot be directly optimized in closed-loop ego control without introducing either uncontrollable-agent optimization bias or single-rollout over-conditioning.

*(Historical provenance note: `Score_Function/docs/research_plan_original.md` §0 line 12 also records early empirical observations that converting Diffusion Planner's `x_start` prediction to a score near the clean endpoint was numerically unstable and failed to yield a reliable optimization direction.)*

---

## 2. Question 2: Why Learn the Ego Marginal Conditional Density Rather Than a Joint Ego–Neighbor Density?

### 2.1 Setup & Exact Commutation Identity
Let $z^e \in \mathbb{R}^{4T}$ be the **controllable** ego future trajectory and $z^n \in \mathbb{R}^{4MT}$ be the **uncontrollable** future trajectories of $M$ surrounding agents, given observed scene context $c$ (which already contains all agents' past histories, velocities, static objects, and map lanes).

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

### 2.2 The Core Mathematical Asymmetry: Sampling vs. Optimization

Joint ego–neighbor modeling is **not** inferior for representation learning or sampling—in fact, it is well-suited for capturing multi-agent interaction. The fundamental divergence arises specifically when moving from **sampling** to **density maximization** under **single-agent (ego-only) closed-loop control**:

- **Under Sampling (Joint = Marginal):**
  $$
  (z^e, z^n) \sim p_\sigma^{\text{joint}}(\cdot, \cdot \mid c)
  \;\Longrightarrow\;
  z^e \sim p_\sigma^{\text{marg}}(\cdot \mid c).
  $$
  Discarding $z^n$ after joint sampling preserves exact ego-marginal consistency; joint denoising therefore acts as a clean auxiliary task for generative samplers.

- **Under Density Maximization / MDI (Joint $\neq$ Marginal):**
  $$
  \arg\max_{z^e}\max_{z^n}\log p_\sigma^{\text{joint}}(z^e, z^n \mid c)
  \;\neq\;
  \arg\max_{z^e}\log \int p_\sigma^{\text{joint}}(z^e, z^n \mid c)\, dz^n.
  $$

Consequently, using a joint score at optimization time presents two flawed choices:

1. **Option A — Joint Density Ascent over $(z^e, z^n)$ (Uncontrollable-Agent / Hallucinated-Cooperation Bias):**
   - Ascending $\nabla_{(z^e, z^n)} \log p_\sigma^{\text{joint}}(z^e, z^n \mid c)$ optimizes **both** $z^e$ and $z^n$.
   - Because surrounding agents are **not controllable** in closed-loop evaluation (neither in nuPlan NR replay, nuPlan R IDM simulation, nor real driving), the optimizer can raise joint density by **shifting the predicted neighbor trajectories $z^n$** (e.g., hallucinating that a conflicting vehicle yields or slows down) while leaving the executed ego trajectory $z^e$ under-adjusted or unchanged.
   - When the hallucinated $z^n$ is discarded at execution, the ego plan receives no real safety benefit and can even suffer collisions when actual agents do not cooperate.
   - **Minimal concrete counterexample:** Suppose ego plan $A$ is robustly compatible with two neighbor responses $n_1, n_2$ with joint probabilities $(0.35, 0.35)$ (marginal $P(A) = 0.70$, max joint $= 0.35$), while ego plan $B$ only succeeds if the neighbor yields ($n_1$) with joint probabilities $(0.45, 0.00)$ (marginal $P(B) = 0.45$, max joint $= 0.45$).
     - **Joint MAP** selects $(B, n_1)$ ($0.45 > 0.35$), implicitly betting on uncontrollable neighbor cooperation.
     - **Marginal MAP** selects $A$ ($0.70 > 0.45$), choosing the ego plan with highest total probability across plausible neighbor futures.

2. **Option B — Freezing a Single Sampled Neighbor Prediction $\hat{z}^n$ (Conditional Ego Ascent):**
   - Since $\nabla_{z^e}\log p_\sigma^{\text{joint}}(z^e, \hat{z}^n \mid c) = \nabla_{z^e}\log p_\sigma(z^e \mid \hat{z}^n, c)$, holding one rollout $\hat{z}^n$ fixed avoids modifying neighbors, **but**:
     - Over-conditions ego updates on one stochastic future sample $\hat{z}^n$ even when neighbor intent is multimodal;
     - Breaks generator independence, since non-joint planners (e.g., Flow Planner with `predicted_neighbor_num=0`, PlanTF, TransFuser, PDM-Open, VLA models) do not produce $\hat{z}^n$.

### 2.3 Exact Posterior-Expectation Identity for Ego Marginal Score (Key Theoretical Justification)

Differentiating $p_\sigma^{\text{marg}}(z^e \mid c) = \int p_\sigma^{\text{joint}}(z^e, z^n \mid c)\, dz^n$ under the integral sign (rigorously justified by the smooth, exponentially decaying Gaussian kernel) yields an exact identity linking the ego marginal score to the joint score:
$$
\begin{aligned}
\nabla_{z^e}\log p_\sigma^{\text{marg}}(z^e \mid c)
&= \frac{\int \nabla_{z^e} p_\sigma^{\text{joint}}(z^e, z^n \mid c)\, dz^n}{p_\sigma^{\text{marg}}(z^e \mid c)} \\
&= \int \frac{p_\sigma^{\text{joint}}(z^e, z^n \mid c)}{p_\sigma^{\text{marg}}(z^e \mid c)}\,
        \nabla_{z^e}\log p_\sigma^{\text{joint}}(z^e, z^n \mid c)\, dz^n \\
&= \mathbb{E}_{Z^n \mid Z^e = z^e,\, c}\!\left[\nabla_{z^e}\log p_\sigma^{\text{joint}}(z^e, Z^n \mid c)\right].
\end{aligned}
$$

**Physical & control-theoretic meaning of this identity:**
1. **Interaction is NOT discarded:** The ego marginal score is mathematically the **exact posterior expectation of the joint ego-score over all plausible neighbor futures $Z^n$ conditioned on the current ego plan $z^e$ and observed scene context $c$** (which includes neighbor histories, speeds, and lane topology).
2. **100% controllable optimization:** Every gradient update acts strictly on the executable ego plan $z^e$, eliminating hallucinated neighbor-shifting bias while remaining completely generator-independent.

---

## 3. Ready-to-Adapt Manuscript Prose (for Future `sec/3_method.tex` Rewrite)

### Compact Main-Text Paragraph (Target: End of Section 3.2, ~110 words)
> Unlike multi-scale score-based generative models~\citep{song2019generative} or diffusion planners~\citep{zheng2025diffusionplanner}, $s_\phi$ takes \emph{no} diffusion timestep or noise-scale conditioning and models only the marginal conditional ego density $p_\sigma(z \mid c)$.
> Reusing a pretrained diffusion planner's own score at a small timestep $t_0$ dilutes capacity across the full noise schedule, leaves small-scale $x_0$-prediction errors under-weighted relative to the $O(\sigma_{t_0})$ local ascent signal (amplified by $1/\sigma_{t_0}^2$ in score space), and restricts refinement to diffusion generators.
> Similarly, although joint ego--neighbor modeling is natural for sampling---where discarding sampled neighbors preserves the ego marginal---maximizing a joint density at inference can shift uncontrollable neighbor trajectories rather than the executed ego plan, whereas freezing one sampled neighbor rollout over-conditions on a single assumed future and breaks generator independence.
> Directly learning $\nabla_z \log p_\sigma(z \mid c) = \mathbb{E}_{Z^n \mid Z^e=z, c}[\nabla_z \log p_\sigma^{\text{joint}}(z, Z^n \mid c)]$ concentrates all model capacity on reducing score estimation error (\cref{prop:ascent}b) for the controllable ego trajectory while implicitly marginalizing over plausible neighbor futures given the observed scene $c$.

*(Note: Keep the full proof of the marginal-vs-joint posterior expectation identity and the $x_0$-to-score error derivation in Appendix Section A if main-text space is tight!)*

---

## 4. Planned Zero-Training Controlled Ablation Spec (for Future Section 4.3)

To back Section 1 & Section 2 empirically without extra training (estimated ~20–30 min on `test14-hard NR`, 272 scenes, seed `20260922`, $K=20, \gamma=0.1$):

| Variant | Optimization Target | Description (Fair Protocol) |
|---|---|---|
| Base Diffusion Planner ($K=0$) | — | Native DP sampling baseline |
| Reused DP Score (frozen $\hat{z}^n$, matched $\tilde{\sigma}_{t_0}\approx 0.1$) | $\nabla_{z^e}\log p_{t_0}(z^e, \hat{z}^n \mid c)$ | Convert frozen DP's `x_start` at $\sigma_{t_0}/\alpha_{t_0}=0.1$ with exact $\alpha_{t_0}$ input scaling; hold sampled neighbors fixed |
| Reused DP Score (joint $(z^e, z^n)$ ascent, matched $\tilde{\sigma}_{t_0}\approx 0.1$) | $\nabla_{(z^e, z^n)}\log p_{t_0}(z^e, z^n \mid c)$ | Simultaneously update ego and neighbors with frozen DP score, execute only ego |
| **Standalone Fixed-Scale Ego Score (Ours, $\sigma=0.1$)** | $\nabla_{z^e}\log p_\sigma^{\text{marg}}(z^e \mid c)$ | Dedicated time-independent ego score network |

*(Important integrity rule: do not claim empirical outcomes of these reused-DP variants in the manuscript until the server ablation above is actually executed and logged.)*
