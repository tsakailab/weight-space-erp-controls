# A Global Random-Subspace Control Study on Theta's Latent-Space Optimization

**Author:** Tomoya Sakai, Nagasaki University  
**Date:** December 2026  
**Repository:** `https://github.com/tsakailab/weight-space-erp-controls`

---

## Abstract

Weight Space Labs recently introduced Theta, a conditional variational autoencoder pretrained on the parameters of 50,000 neural networks, and reported that optimizing a frozen decoder's latent variables on a downstream task (latent-space optimization) reaches target accuracy in substantially fewer total steps than direct optimization with Adam in weight space. Because Theta's latent space halves the parameter dimensionality, accelerated convergence can arise from multiple confounded factors: dimensionality reduction, architectural inductive bias of the decoder, and pretraining on weight distributions. We conduct an independent control study on the CIFAR-10 small CNN benchmark ($d = 14,666$, $k = 7,333$) using a data- and architecture-agnostic global random subspace implemented via efficient random projection (ERP) based on spectrum spreading and FFT-based circular convolution ($\mathcal{O}(d)$ space, $\mathcal{O}(d \log d)$ time). Across 10 seeds, phase-resolved milestone analysis reveals a pronounced asymmetry: during early-to-mid coarse training (0% $\to$ 60% test accuracy), unconstrained ERP reaches 50%, 55%, and 60% accuracy in **$1.34$–$1.38\times$ fewer steps than direct Adam** (median 1,712.5 vs. 2,287.5 steps to 60%) with only an 11% wall-clock overhead per 1,000 steps—requiring no pretraining whatsoever. Only in the late refinement phase (60% $\to$ 66%) does ERP stall (3,950.0 vs. 2,712.5 steps for Adam), causing its cumulative 0% $\to$ 66% step count (5,662.5; norm-constrained ERP: 6,337.5) to trail Adam (5,000.0). These findings indicate that (1) running a heavy foundation-model decoder from random initialization to approach a coarse functional region has little practical justification, whereas **late-stage performance refinement** is the regime where pretrained weight-space priors such as Theta can earn their value (and where comparing against an untrained decoder isolates pretraining from nonlinear architectural bias); (2) **comparing total cumulative steps to 66% conflates two opposing regimes and does not isolate Theta's essential contribution**; and (3) a practical hybrid workflow—**rapid coarse training via ERP followed by switching to Theta for late-stage polishing**—can capture the strengths of both regimes while avoiding Theta's per-step computational cost during early training. Finally, we note that analogous random-subspace and untrained-architecture controls are equally necessary for evaluating Theta's encoder-side representation claims.

---

## 1. Introduction

The success of latent diffusion models demonstrated that shifting generation and manipulation from high-dimensional raw data spaces into a smooth, learned latent manifold can transform both tractability and inductive bias [Rombach et al., 2022]. Extending this paradigm to the parameter space of neural networks—building on weight-space learning methods such as SANE [Schürholt et al., 2024] and HuggingSANE [Falk et al., 2025]—is a promising research direction. Recently, Weight Space Labs released Theta, a family of conditional variational autoencoders (200M to 3B parameters) pretrained on approximately 170B weight tokens drawn from 50,000 publicly available models [Knyazev et al., 2026].

Among the three core capabilities demonstrated in the Theta technical report (*Embed*, *Reconstruct & Refine*, and *Latent-space optimization*), this study focuses on *latent-space optimization*: rather than updating a target network's weights $\theta \in \mathbb{R}^d$ directly by backpropagation, gradients of the task loss are propagated through a frozen Theta decoder $D$ to update a lower-dimensional latent vector $z \in \mathbb{R}^k$ ($k = d/2$), producing weights $\theta = D(z)$. On a small CIFAR-10 CNN ($d = 14,666$), the report shows that latent-space optimization reaches 66% test accuracy in substantially fewer total steps than standard Adam—up to $2.81\times$ fewer steps relative to the NiNo baseline setup (7,934 steps) and roughly $1.50$–$2.00\times$ fewer relative to tuned Adam (5,656 steps).

Conceptually, optimizing $\theta = D(z)$ through a frozen pretrained decoder can be interpreted as imposing a data-driven structural regularizer (a learned generative prior) that constrains optimization to a low-dimensional manifold $\mathcal{M} = \{D(z)\}$ of plausible neural network weights. However, because the latent space has strictly fewer degrees of freedom than the ambient parameter space ($k < d$), an observed reduction in total optimization steps does not by itself establish where or why pretraining on 50,000 models helps. At least three distinct factors are potentially confounded:

1. **(a) Dimensionality reduction and restriction of degrees of freedom:** Constraining optimization to a lower-dimensional subspace alters the optimization landscape and acts as an implicit regularizer, even when the subspace is chosen at random [Li et al., 2018].
2. **(b) Architectural inductive bias:** The decoder's architecture and parameterization (e.g., Transformer blocks, normalization layers, and Language-Augmented Positional Embeddings) may induce favorable gradient conditioning or structured search behavior even prior to pretraining, analogous to the structural priors observed in untrained neural networks [Ulyanov et al., 2018].
3. **(c) Pretraining on weight distributions:** Knowledge of functional weight manifolds acquired from large-scale pretraining across diverse models.

A natural control for isolating factor (c) is to compare pretrained Theta against an untrained (randomly initialized) Theta decoder. While essential, that comparison alone is insufficient: depending on architectural design, an untrained foundation model may already possess inductive biases that partially organize or precondition weight space before any training occurs. To establish a clean baseline free of both learned data priors and model-specific architectural priors, one also requires a data- and architecture-agnostic null control—namely, optimization within a random linear subspace.

The Theta technical report does include a *random decoder* baseline that replaces Theta with a fixed $128 \times 256$ random linear projection applied independently to each 256-dimensional weight token, reporting 5,656 steps on the CIFAR-10 CNN (comparable to tuned Adam) and slower convergence on Tiny ViT and Higgs MLP [Knyazev et al., 2026]. However, a token-wise block-diagonal projection cannot mix parameters across tokens or layers, whereas Theta's Transformer decoder couples up to 2,048 tokens (524,288 weights) globally within a single window via self-attention. A fair global null control therefore requires a random projection spanning the entire parameter vector.

Constructing such a global random-subspace control at realistic network scales presents a practical bottleneck. Representing a dense random projection matrix $R \in \mathbb{R}^{k \times d}$ explicitly requires $\mathcal{O}(kd)$ memory and $\mathcal{O}(kd)$ time per step. At 2$\times$ compression ($k = d/2$), even a single Theta window ($d = 524,288$, $k = 262,144$) would demand approximately 550 GB in single precision (FP32), and a ResNet-50 scale model ($d \approx 2.56 \times 10^7$) would exceed 1 PB. Consequently, scaling global random-subspace controls beyond toy networks requires **efficient random projection (ERP)** methods that reduce memory complexity from $\mathcal{O}(kd)$ to $\mathcal{O}(d)$ and time complexity to $\mathcal{O}(d \log d)$ without explicitly materializing the projection matrix [Ailon & Chazelle, 2009; Hinrichs & Vybíral, 2011; Sakai & Imiya, 2011; Le et al., 2013; Sakai & Miyata, 2014].

While latent-space paradigms for neural networks hold genuine long-term promise, public discussion surrounding Theta has rapidly expanded across technical media and community forums, creating a risk that the narrative of "AI models developing AI models" outpaces current empirical evidence. The authors of Theta are likely already aware of many of the methodological considerations discussed here; nevertheless, we present this independent global ERP control study to clarify *which phase of training* actually benefits from pretrained weight manifolds, why cumulative step counts to 66% obscure that distinction, and how ERP and Theta can be combined constructively in practice.

---

## 2. Method

### 2.1 Global Random-Subspace Parameterization

Let $\theta_0 \in \mathbb{R}^d$ denote the randomly initialized parameter vector of a target neural network, formed by concatenating all trainable tensors. Following the intrinsic-dimension formulation of [Li et al., 2018], we parameterize weight updates within a $k$-dimensional affine random subspace ($k = \lfloor d/2 \rfloor$, matching Theta's 2$\times$ compression ratio):

$$\theta(z) = \theta_0 + R^\top z, \qquad z \in \mathbb{R}^k,$$

initialized at $z = \mathbf{0}$. During training on a downstream task with loss $\mathcal{L}(\theta)$, forward passes evaluate the target network at $\theta(z)$, and backpropagation computes the latent gradient via the adjoint operator:

$$\nabla_z \mathcal{L} = R \, \nabla_\theta \mathcal{L}.$$

Only $z \in \mathbb{R}^k$ is updated by Adam; $\theta_0$ and the random operator $R$ remain fixed throughout training.

### 2.2 Efficient Random Projection (ERP)

To avoid storing a $k \times d$ matrix, we implement both $R^\top : \mathbb{R}^k \to \mathbb{R}^d$ (forward expansion) and $R : \mathbb{R}^d \to \mathbb{R}^k$ (backward projection) via spectrum spreading and FFT-based circular convolution [Sakai & Imiya, 2011; Sakai & Miyata, 2014]. Let $N = 2^{\lceil \log_2 d \rceil}$ be the smallest power of two not less than $d$. We pre-generate and store only $\mathcal{O}(d)$ objects:

1. A Rademacher spreading sequence $\mathbf{s} \in \{+1, -1\}^d$ with i.i.d. entries.
2. A white Gaussian vector $\mathbf{w} \in \mathbb{R}^N$ with $w_i \sim \mathcal{N}(0, 1/d)$, stored via its real FFT $\hat{\mathbf{w}} = \mathcal{F}[\mathbf{w}]$.
3. A random subset of $k$ distinct indices $L = \{l_1, \dots, l_k\} \subset \{0, \dots, N-1\}$.

Given $z \in \mathbb{R}^k$, the forward expansion $\Delta \theta = R^\top z$ is computed in $\mathcal{O}(d \log d)$ time:

1. Scatter $z$ into a zero vector $\mathbf{u} \in \mathbb{R}^N$ at indices $L$ (i.e., $u_{l_j} = z_j$).
2. Compute circular convolution $\mathbf{v} = \mathcal{F}^{-1}[\hat{\mathbf{w}} \odot \mathcal{F}[\mathbf{u}]]$.
3. Truncate to length $d$ and apply spectrum spreading: $\Delta \theta = \mathbf{s} \odot \mathbf{v}_{0:d}$.

Given $g = \nabla_\theta \mathcal{L} \in \mathbb{R}^d$, the exact adjoint $\nabla_z \mathcal{L} = R g$ is computed symmetrically:

1. Apply $\mathbf{s}$ and zero-pad to length $N$: $\tilde{\mathbf{g}}_{0:d} = \mathbf{s} \odot g$, $\tilde{\mathbf{g}}_{d:N} = \mathbf{0}$.
2. Compute cross-correlation $\mathbf{c} = \mathcal{F}^{-1}[\hat{\mathbf{w}}^* \odot \mathcal{F}[\tilde{\mathbf{g}}]]$.
3. Gather entries at indices $L$: $\nabla_z \mathcal{L} = \mathbf{c}_L$.

With variance $1/d$ for $\mathbf{w}$, the expansion satisfies the isometric scaling $\mathbb{E}[\|R^\top z\|_2^2] = \|z\|_2^2$, keeping gradient magnitudes comparable to direct optimization in weight space. Because the spectrum-spreading step disperses energy uniformly in the Fourier domain, approximate distance and inner-product preservation holds even when weight or gradient vectors are sparse or structured [Johnson & Lindenstrauss, 1984; Hinrichs & Vybíral, 2011; Sakai & Imiya, 2011].

We implement `EfficientRandomProjectionFn` as a custom PyTorch `autograd.Function` and verify exactness of the forward–backward adjoint identity $\langle R^\top z, g \rangle = \langle z, Rg \rangle$ numerically prior to each run (relative error $\le 4.01 \times 10^{-6}$ in FP32).

### 2.3 Norm-Constrained Control (`ERP + Norm`)

Because Theta's best CIFAR-10 result incorporates a shell constraint that keeps latent vectors near the typical set of the Gaussian prior [Knyazev et al., 2026], we include a norm-constrained variant (`ERP + Norm`) that projects $z$ onto a Euclidean ball of radius $\alpha \|\theta_0\|_2$ after each Adam update:

$$z \leftarrow z \cdot \min\!\left(1, \frac{\alpha \|\theta_0\|_2}{\|z\|_2}\right).$$

---

## 3. Experiments

### 3.1 Experimental Alignment with Theta's Benchmark

This control study targets specifically the **CIFAR-10 small CNN task within Theta's *Latent-space optimization* evaluation** [Knyazev et al., 2026]—the flagship task among the three evaluated benchmarks (CIFAR-10 CNN, Tiny ViT, and Higgs MLP), where Theta reported its largest step reduction ($2.81\times$ relative to the NiNo baseline). Table 1 explicitly summarizes which experimental conditions are matched to Theta's benchmark, which elements are intentionally altered to construct the global ERP control, and which low-level implementation details may differ due to independent reimplementation.

**Table 1: Alignment of experimental settings between Theta's latent-space optimization benchmark [Knyazev et al., 2026] and this ERP control study.**

| Dimension | Theta Technical Report (*Latent-space optimization*) | This Control Study | Status |
| :--- | :--- | :--- | :--- |
| **Target task & dataset** | CIFAR-10 image classification (10 classes; cross-entropy loss) | CIFAR-10 image classification (10 classes; cross-entropy loss) | **Matched** |
| **Target architecture** | NiNo C10-16 small 3-layer CNN (16–32–32 channels, $3\times 3$ conv, ReLU, $2\times 2$ max pooling after layers 1–2, GAP, linear head; $d = 14,666$) | Identical 3-layer CNN architecture ($d = 14,666$) | **Matched** |
| **Compression ratio & latent dim** | $2\times$ compression (256 $\to$ 128 per weight token; effective $k = d/2$) | $2\times$ compression ($k = d/2 = 7,333$) | **Matched** |
| **Optimizer & reference LR** | Adam (`lr=0.003` for NiNo baseline; tuned LR for tuned Adam and Theta) | Constant-LR Adam (`lr=0.003` reference; 2-seed LR sweep for all conditions) | **Matched** |
| **Primary metric & seeds** | Median training steps to reach 66% CIFAR-10 test accuracy across 10 random seeds | Median training steps to reach 66% CIFAR-10 test accuracy across 10 random seeds (`seed = 0..9`) | **Matched** |
| **Latent norm regularization** | Shell constraint keeping $z$ near the Gaussian prior's typical set | `ERP + Norm`: Euclidean ball projection $\|z\|_2 \le \alpha \|\theta_0\|_2$ ($\alpha = 6.0$) | **Matched analogue** |
| **Weight parameterization** | Frozen pretrained Theta Transformer decoder (or token-wise $128 \times 256$ local random linear decoder) | Global affine ERP subspace $\theta(z) = \theta_0 + R^\top z$ spanning all $d$ weights | **Control variable** |
| **Diagnostic logging** | Cumulative steps to 66% target accuracy | Intermediate milestones (50%, 55%, 60%, 66%) every 25 steps, interval steps (60% $\to$ 66%), wall-clock time, clip rate | **Extended diagnostic** |
| **Training loop details** | Official Theta/NiNo notebook setup (exact data augmentation / sampling / init details) | Standalone PyTorch script: batch size 128, channel-wise standardization without data augmentation, default PyTorch initialization, max 10,000 steps | **Independent implementation** |

All experiments were executed on a single NVIDIA Tesla T4 GPU (Google Colaboratory, PyTorch 2.14.1+cu130, CUDA 13.0) with the CIFAR-10 training and test tensors resident in GPU memory. Test accuracy is evaluated every 25 steps on the full 10,000-image test set.

### 3.2 Stage 1: Learning-Rate Sweep and Norm-Radius Selection

To ensure fair comparison across parameterizations, we first swept learning rates $\eta \in \{0.001, 0.003, 0.01, 0.03\}$ over 2 seeds (`seed = 0, 1`) for each condition. In a preliminary sweep with $\alpha = 2.0$, `ERP + Norm` clipped $z$ on 51.1%–99.7% of steps and failed to reach 66% at any learning rate (median best accuracy 0.4681–0.5833), indicating that $2.0 \|\theta_0\|_2$ overly restricts weight displacement during training. Relaxing the radius to $\alpha = 6.0$ yielded well-behaved, interior optima for all three conditions (Table 2).

**Table 2: Stage 1 learning-rate sweep (2 seeds; median steps to 66% test accuracy, `>10000` indicates non-attainment).**

| Condition | $\eta = 0.001$ | $\eta = 0.003$ | $\eta = 0.01$ | $\eta = 0.03$ | Selected $\eta$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Adam (direct)** | >10,000 (0/2) | **5,412.5** (2/2) | 9,088.0 (1/2) | >10,000 (0/2) | `0.003` |
| **ERP ($k = d/2$)** | >10,000 (0/2) | 9,087.5 (2/2) | **5,375.0** (2/2) | >10,000 (0/2) | `0.01` |
| **ERP + Norm ($\alpha = 6.0$)** | >10,000 (0/2) | 9,225.0 (2/2) | **5,437.5** (2/2) | >10,000 (0/2) | `0.01` |

### 3.3 Stage 2: Phase-Resolved 10-Seed Benchmark Results

Using the selected learning rates, we ran 10 seeds (`seed = 0..9`), matching the 10-seed median protocol of the Theta technical report. Table 3 separates early-to-mid coarse training (0% $\to$ 60%) from late-stage refinement (60% $\to$ 66%), while Table 4 reports full distribution statistics and wall-clock efficiency.

**Table 3: Phase decomposition of 10-seed median steps on CIFAR-10 CNN ($d = 14,666$, $k = 7,333$). Relative speedups are reported as Adam steps divided by method steps.**

| Condition | 0% $\to$ 50% | 0% $\to$ 55% | **Early/Mid Coarse Phase (0% $\to$ 60%)** | **Late Refinement Phase (60% $\to$ 66%)** | Cumulative Total (0% $\to$ 66%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Adam (direct, `lr=0.003`)** | 825.0 (1.00$\times$) | 1,362.5 (1.00$\times$) | 2,287.5 (1.00$\times$) | **2,712.5** (1.00$\times$) | **5,000.0** (1.00$\times$) |
| **ERP ($k = d/2$, `lr=0.01`)** | **600.0** (**1.38$\times$**) | **1,000.0** (**1.36$\times$**) | **1,712.5** (**1.34$\times$**) | 3,950.0 (0.69$\times$) | 5,662.5 (0.88$\times$) |
| **ERP + Norm ($\alpha = 6.0$, `lr=0.01`)** | **600.0** (**1.38$\times$**) | **1,000.0** (**1.36$\times$**) | **1,812.5** (**1.26$\times$**) | 4,525.0 (0.60$\times$) | 6,337.5 (0.79$\times$) |

**Table 4: Full 10-seed summary statistics and wall-clock cost (`seed = 0..9`, target test accuracy 66%).**

| Condition | LR | Reached | Median Steps | IQR [Q1, Q3] | Mean $\pm$ SD | Best Acc (Med) | Time / 1k steps | Clip Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adam (direct)** | 0.003 | 10/10 | 5,000.0 | [4,375, 5,325] | 5,190.0 $\pm$ 1,467.3 | 0.6621 | 4.25 s | – |
| **ERP ($k = d/2$)** | 0.01 | 10/10 | 5,662.5 | [5,000, 6,350] | 5,735.0 $\pm$ 876.4 | 0.6615 | 4.72 s | – |
| **ERP + Norm ($\alpha = 6.0$)** | 0.01 | 10/10 | 6,337.5 | [6,100, 6,500] | 6,125.0 $\pm$ 698.4 | 0.6618 | 4.83 s | 43.5% |

*Per-seed steps to 66% (`seed = 0..9`):*
- **Adam:** `[4925, 5325, 5075, 4025, 4625, 5400, 3850, 9075, 5225, 4375]`
- **ERP:** `[6925, 5725, 5525, 5625, 5000, 4750, 5700, 7200, 6350, 4550]`
- **ERP + Norm:** `[6650, 4400, 6100, 6400, 6300, 6375, 5500, 6775, 6500, 6250]`

*Reference 10-seed medians reported in [Knyazev et al., 2026] (for context; see Table 1 and Section 4.4 regarding environment differences):* Adam (NiNo setup, `lr=0.003`): 7,934 steps; Adam (tuned): 5,656 steps; local token-wise random decoder ($128 \times 256$): 5,656 steps; Theta-3B: 3,766 steps; Theta-200M: 3,534 steps; Theta-200M + shell: 2,822 steps.

An independent prior 10-seed run on the same hardware reproduced the same phase split: both ERP variants led Adam by $1.33$–$1.37\times$ through 60% accuracy (1,712.5–1,737.5 vs. 2,312.5 steps), before stalling between 60% and 66% (total 6,100.0 and 5,912.5 vs. 5,362.5 for Adam).

---

## 4. Discussion

### 4.1 Coarse Early Training vs. Late-Stage Refinement: Where Theta Actually Matters

The central finding of this study is not simply that ERP takes more cumulative steps to reach 66%, but *why* the trajectory splits sharply around 60% accuracy:

1. **Rapid coarse model formation is driven by factor (a) and does not require a pretrained weight manifold.** From random initialization up to 60% test accuracy, ERP consistently outperforms direct Adam by **$1.34$–$1.38\times$** in step count (600.0 vs. 825.0 at 50%; 1,000.0 vs. 1,362.5 at 55%; 1,712.5 vs. 2,287.5 at 60%) while adding only 11% wall-clock overhead (4.25 s $\to$ 4.72 s per 1,000 steps on a T4 GPU). Importantly, this early advantage is not an artifact of giving ERP an unfair learning rate: in Stage 1 (Table 2), raising direct Adam's learning rate to `0.01` destabilizes training (only 1/2 seeds reached 66%, median 9,088.0 steps), whereas restricting updates to the half-dimensional ERP subspace stabilizes `lr=0.01` as a reliable optimum. Thus, dimensionality restriction itself (factor (a)) enables larger effective steps when moving from a random initialization $\theta_0$ toward a coarse, functional region of weight space. Invoking a 200M–3B parameter Transformer decoder at every step during this early traversal offers little practical justification relative to its heavy computational cost.
2. **Late-stage polishing is the regime that tests factors (b) and (c).** Between 60% and 66% accuracy, the dynamics reverse: ERP requires 3,950.0 additional steps (and ERP + Norm requires 4,525.0) compared with 2,712.5 for direct Adam. Once coarse features are formed, fine-grained decision-boundary refinement encounters the approximation ceiling of a fixed *linear* random subspace. Overcoming this linear ceiling could still partly involve factor (b) (nonlinear reparameterization and architectural inductive bias of an untrained decoder); therefore, this late-stage refinement regime—improving performance once a model is already near a functional region—is precisely where comparing pretrained Theta against an untrained Theta decoder isolates the genuine contribution of pretraining (factor (c)).

### 4.2 Why Cumulative Steps to 66% Is Not an Essential Evaluation of Theta

Because early coarse training and late-stage refinement exhibit opposite behaviors under dimensionality reduction, **comparing total cumulative steps from random initialization to 66% is a confounded and non-diagnostic metric for evaluating Theta**:

- A substantial portion of the early-phase step reduction from random initialization can already be obtained without pretraining via a global random subspace (factor (a)).
- Conversely, aggregating early acceleration and late-stage stall into a single end-to-end step count obscures whether a weight-space foundation model truly excels at late-stage manifold navigation.

A principled evaluation of Theta should therefore report **phase-resolved learning curves and interval metrics** (e.g., steps required for 60% $\to$ 66% or higher accuracy regimes, starting from matched coarse checkpoints), alongside both a global ERP control and a *frozen, randomly initialized Theta decoder* control to separate factor (b) from factor (c).

### 4.3 Practical Proposal: Two-Stage Hybrid Training (ERP-to-Theta Switching)

These observations point directly to a practical two-stage workflow that aligns computational cost with where each method is most effective:

1. **Stage 1 — Rapid Coarse Training via ERP (0% $\to$ ~60%):** Train from random initialization in a global ERP subspace ($\mathcal{O}(d)$ memory, $\mathcal{O}(d \log d)$ time, near-Adam wall-clock speed) to quickly obtain a coarse functional model without incurring Transformer decoder overhead.
2. **Stage 2 — Late-Stage Polishing via Theta (e.g., 60% $\to$ target accuracy):** Encode the coarse ERP-trained checkpoint into Theta's latent space (or initialize Theta's latent vector from it) and switch to latent-space optimization with Theta only for the final refinement stage, where a fixed linear random subspace stalls and a learned weight manifold is expected to provide its primary benefit.

Evaluating such an ERP-to-Theta switching protocol—measuring both step count and **wall-clock time**—would directly test Theta in the regime where it has the highest practical leverage, while making latent-space optimization far more viable at larger model scales.

### 4.4 Scope and Limitations of the Present Experiment

As noted in Table 1, our direct Adam baseline (`lr=0.003`) reached 66% in 5,000.0 steps, which requires fewer steps than the NiNo baseline setup reported in [Knyazev et al., 2026] (7,934 steps) and is closer to their tuned Adam (5,656 steps). This gap likely reflects implementation differences in data augmentation, initialization, or batch sampling in our standalone PyTorch reimplementation. For this reason, we avoid drawing conclusions from absolute step counts across environments and base our interpretation strictly on within-environment relative comparisons and milestone trajectories. In addition, our experiments are limited to a single small-scale vision task (CIFAR-10 CNN) and a fixed compression ratio ($k/d = 0.5$); extending global ERP controls and testing the proposed ERP-to-Theta switching workflow on Tiny ViT, Higgs MLP, and larger networks is left for future work.

### 4.5 The Need for Parallel Control Studies on the Encoder (`Embed`)

The experiments above address only Theta's decoder application (latent-space optimization) and provide no empirical test of Theta's encoder. Nevertheless, similar null controls—comparing pretrained Theta against both *data-independent random projections* and *untrained (randomly initialized) Theta encoders*—are equally important for evaluating encoder-side representation claims. In particular, the Theta technical report visualizes unlabeled latent embeddings of 50,000 models using t-SNE and reports 94% nearest-neighbor domain agreement, stating: *"Without labels, the latent space sorts the collection by what the models do."* [Knyazev et al., 2026]. Three methodological considerations warrant caution before attributing such cluster structure primarily to learned semantic knowledge of model function:

1. **Clustering bias inherent to t-SNE:** t-SNE is a nonlinear visualization technique designed to preserve local neighborhood probabilities and accentuate cluster separation [van der Maaten & Hinton, 2008]. Depending on perplexity and ambient distance distributions, t-SNE can visually exaggerate group structure even in data with weak or purely geometric separation [Wattenberg et al., 2016].
2. **Structural contributions of architecture and scale:** Neural network parameter distributions vary substantially across model families not only because of learned task knowledge, but also because of architecture type (e.g., CNN vs. Transformer), layer topology, parameter count, and initialization/normalization conventions. Because random projections approximately preserve pairwise distances [Johnson & Lindenstrauss, 1984], a completely untrained random projection—or an untrained Theta encoder—may already preserve these structural differences and exhibit apparent domain clustering under t-SNE and high $k$-NN domain agreement.
3. **Metadata signal via Language-Augmented Positional Embeddings (LAPE):** Theta's encoder conditions weight tokens on LAPE, which embeds tensor names and shapes (e.g., layer identifiers and matrix dimensions) using a text encoder [Knyazev et al., 2026]. Because tensor naming conventions and shapes differ systematically across modalities (e.g., vision backbones versus language transformers), LAPE alone may confer substantial domain-sorting capability even before weight-space pretraining. Disentangling weight-derived representations from metadata- and architecture-driven grouping requires ablations that (i) evaluate untrained encoders with and without LAPE, and (ii) compare against pure weight-only ERP embeddings.

---

## 5. Concluding Remarks

Building foundation models over neural network weights is an ambitious and scientifically compelling line of inquiry. Our global ERP control study on CIFAR-10 demonstrates that a data-agnostic random subspace already accelerates early coarse training (0% $\to$ 60%) by $1.34$–$1.38\times$ over direct Adam at minimal wall-clock cost—by stabilizing larger learning rates through dimensionality restriction—and only stalls during late-stage refinement (60% $\to$ 66%). Consequently, evaluating Theta via total steps from random initialization to 66% conflates two distinct regimes and fails to isolate what Theta's pretrained manifold uniquely offers. Focusing evaluation on late-stage refinement (including untrained-decoder controls to separate architectural bias from pretraining)—and exploring practical hybrid workflows that use memory-efficient ERP ($\mathcal{O}(d)$ space) for rapid coarse training before switching to Theta for polishing—alongside parallel random-projection and untrained-architecture controls for the encoder, provides a constructive path toward rigorous and practically grounded weight-space foundation models.

---

## References

- Ailon, N., & Chazelle, B. (2009). The Fast Johnson–Lindenstrauss Transform and Approximate Nearest Neighbors. *SIAM Journal on Computing*, 39(1), 302–322.
- Falk, D., Schürholt, K., et al. (2025). Learning Model Representations Using Publicly Available Model Hubs. *arXiv preprint arXiv:2510.02096*.
- Hinrichs, A., & Vybíral, J. (2011). Johnson–Lindenstrauss lemma for circulant matrices. *Random Structures & Algorithms*, 39(3), 391–398.
- Johnson, W. B., & Lindenstrauss, J. (1984). Extensions of Lipschitz mappings into a Hilbert space. *Contemporary Mathematics*, 26, 189–206.
- Knyazev, B., Moudgil, A., Lajoie, G., Belilovsky, E., & Lacoste-Julien, S. (2025). Accelerating Training with Neuron Interaction and Nowcasting Networks. *International Conference on Learning Representations (ICLR 2025)*, arXiv:2409.04434.
- Knyazev, B., Lutz, U., Falk, D., Jin, D., Asefaw, A., et al. (2026). Introducing Theta: The first foundation model of neural networks. *Weight Space Labs Technical Report*, December 2026. https://weightspacelabs.ai/theta/
- Le, Q., Sarlós, T., & Smola, A. (2013). Fastfood — Approximating Kernel Expansions in Loglinear Time. *Proceedings of the 30th International Conference on Machine Learning (ICML 2013)*.
- Li, C., Farkhoor, H., Liu, R., & Yosinski, J. (2018). Measuring the Intrinsic Dimension of Objective Landscapes. *International Conference on Learning Representations (ICLR 2018)*, arXiv:1804.08838.
- Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). High-Resolution Image Synthesis with Latent Diffusion Models. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2022)*, 10684–10695.
- Sakai, T., & Imiya, A. (2011). Practical Algorithms of Spectral Clustering: Toward Large-Scale Vision-Based Motion Analysis. In *Machine Learning for Vision-Based Motion Analysis: Theory and Techniques*, Advances in Pattern Recognition, ch. 1, pp. 3–26. Springer.
- Sakai, T., & Miyata, D. (2014). Learning High-Dimensional Nonlinear Mapping via Compressed Sensing. *Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP 2014)*, 5232–5236. https://doi.org/10.1109/ICASSP.2014.6854601
- Schürholt, K., Mahoney, M. W., & Borth, D. (2024). Towards Scalable and Versatile Weight Space Learning. *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, arXiv:2406.09997.
- Ulyanov, D., Vedaldi, A., & Lempitsky, V. (2018). Deep Image Prior. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2018)*, 9446–9454.
- van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. *Journal of Machine Learning Research*, 9, 2579–2605.
- Wattenberg, M., Viégas, F., & Johnson, I. (2016). How to Use t-SNE Effectively. *Distill*, 1(10), e2. https://doi.org/10.23915/distill.00002
