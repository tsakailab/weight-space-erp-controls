# A Global Random-Subspace Control Study on Theta's Latent-Space Optimization

**Author:** Tomoya Sakai, Nagasaki University  
**Date:** December 2026  
**Repository:** `https://github.com/tsakailab/weight-space-erp-controls`

---

## Abstract

Weight Space Labs recently introduced Theta, a conditional variational autoencoder pretrained on the parameters of 50,000 neural networks, and reported that optimizing a frozen decoder's latent variables directly on a downstream task (latent-space optimization) reaches target accuracy in substantially fewer steps than direct optimization with Adam in weight space. Because Theta's latent space halves the parameter dimensionality, faster convergence can arise from multiple confounded factors: dimensionality reduction, architectural inductive bias of the decoder, and pretraining on weight distributions. We conduct an independent control study on the CIFAR-10 small CNN benchmark ($d = 14,666$, $k = 7,333$) using a data- and architecture-agnostic global random subspace implemented via efficient random projection (ERP) based on spectrum spreading and FFT circular convolution ($\mathcal{O}(d)$ space, $\mathcal{O}(d \log d)$ time). Across 10 seeds, neither unconstrained ERP (median 5,662.5 steps; $1.13\times$ Adam) nor norm-constrained ERP (median 6,337.5 steps; $1.27\times$ Adam) improves upon direct Adam (median 5,000.0 steps) in reaching the 66% target accuracy. However, milestone analysis reveals a consistent phase asymmetry: ERP traverses the early-to-mid training regime (50%–60% accuracy) approximately $1.34$–$1.38\times$ faster than Adam before stalling between 60% and 66%. While these results provide a negative control indicating that naive global dimensionality reduction alone does not reproduce Theta's reported final-step speedups, we argue that rigorous evaluation of weight-space foundation models requires both random-subspace and untrained-architecture controls—not only for decoder-side optimization, but also for encoder-side representation claims.

---

## 1. Introduction

The success of latent diffusion models demonstrated that shifting generation and manipulation from high-dimensional raw data spaces into a smooth, learned latent manifold can transform both tractability and inductive bias [Rombach et al., 2022]. Extending this paradigm to the parameter space of neural networks—building on weight-space learning methods such as SANE [Schürholt et al., 2024] and HuggingSANE [Falk et al., 2025]—is a promising research direction. Recently, Weight Space Labs released Theta, a family of conditional variational autoencoders (200M to 3B parameters) pretrained on approximately 170B weight tokens drawn from 50,000 publicly available models [Knyazev et al., 2026].

Among the capabilities demonstrated in the Theta technical report is *latent-space optimization*: rather than updating a target network's weights $\theta \in \mathbb{R}^d$ directly by backpropagation, gradients of the task loss are propagated through a frozen Theta decoder $D$ to update a lower-dimensional latent vector $z \in \mathbb{R}^k$ ($k = d/2$), producing weights $\theta = D(z)$. On a small CIFAR-10 CNN ($d = 14,666$), the report shows that latent-space optimization reaches 66% test accuracy in substantially fewer steps than standard Adam—up to $2.81\times$ fewer steps relative to the NiNo baseline setup (7,934 steps) and roughly $1.50$–$2.00\times$ fewer relative to tuned Adam (5,656 steps).

Conceptually, optimizing $\theta = D(z)$ through a frozen pretrained decoder can be interpreted as imposing a data-driven structural regularizer (a learned generative prior) that constrains optimization to a low-dimensional manifold $\mathcal{M} = \{D(z)\}$ of plausible neural network weights. However, because the latent space has strictly fewer degrees of freedom than the ambient parameter space ($k < d$), an observed reduction in optimization steps does not by itself establish that pretraining on 50,000 models is the primary cause. At least three distinct factors are potentially confounded:

1. **(a) Dimensionality reduction and restriction of degrees of freedom:** Constraining optimization to a lower-dimensional subspace alters the optimization landscape and acts as an implicit regularizer, even when the subspace is chosen at random [Li et al., 2018].
2. **(b) Architectural inductive bias:** The decoder's architecture and parameterization (e.g., Transformer blocks, normalization layers, and Language-Augmented Positional Embeddings) may induce favorable gradient conditioning or structured search behavior even prior to pretraining, analogous to the structural priors observed in untrained neural networks [Ulyanov et al., 2018].
3. **(c) Pretraining on weight distributions:** Knowledge of functional weight manifolds acquired from large-scale pretraining across diverse models.

A natural control for isolating factor (c) is to compare pretrained Theta against an untrained (randomly initialized) Theta decoder. While essential, that comparison alone is insufficient: depending on architectural design, an untrained foundation model may already possess inductive biases that partially organize or precondition weight space before any training occurs. To establish a clean baseline free of both learned data priors and model-specific architectural priors, one also requires a data- and architecture-agnostic null control—namely, optimization within a random linear subspace.

The Theta technical report does include a *random decoder* baseline that replaces Theta with a fixed $128 \times 256$ random linear projection applied independently to each 256-dimensional weight token, reporting 5,656 steps on the CIFAR-10 CNN (comparable to tuned Adam) and slower convergence on Tiny ViT and Higgs MLP [Knyazev et al., 2026]. However, a token-wise block-diagonal projection cannot mix parameters across tokens or layers, whereas Theta's Transformer decoder couples up to 2,048 tokens (524,288 weights) globally within a single window via self-attention. A fair global null control therefore requires a random projection spanning the entire parameter vector.

Constructing such a global random-subspace control at realistic network scales presents a practical bottleneck. Representing a dense random projection matrix $R \in \mathbb{R}^{k \times d}$ explicitly requires $\mathcal{O}(kd)$ memory and $\mathcal{O}(kd)$ time per step. At 2$\times$ compression ($k = d/2$), even a single Theta window ($d = 524,288$, $k = 262,144$) would demand approximately 550 GB in single precision (FP32), and a ResNet-50 scale model ($d \approx 2.56 \times 10^7$) would exceed 1 PB. Consequently, scaling global random-subspace controls beyond toy networks requires **efficient random projection (ERP)** methods that reduce memory complexity from $\mathcal{O}(kd)$ to $\mathcal{O}(d)$ and time complexity to $\mathcal{O}(d \log d)$ without explicitly materializing the projection matrix [Ailon & Chazelle, 2009; Hinrichs & Vybíral, 2011; Sakai & Imiya, 2011; Le et al., 2013; Sakai & Miyata, 2014].

While latent-space paradigms for neural networks hold genuine long-term promise, public discussion surrounding Theta has rapidly expanded across technical media and community forums, creating a risk that the narrative of "AI models developing AI models" outpaces current empirical evidence. The authors of Theta are likely already aware of many of the methodological considerations discussed here; nevertheless, we present this independent global ERP control study as a constructive contribution toward rigorous, reproducible evaluation in weight-space learning.

---

## 2. Method

### 2.1 Global Random-Subspace Parameterization

Let $\theta_0 \in \mathbb{R}^d$ denote the randomly initialized parameter vector of a target neural network, formed by concatenating all trainable tensors. Following the intrinsic-dimension formulation of [Li et al., 2018], we parameterize weight updates within a $k$-dimensional affine random subspace ($k = \lfloor d/2 \rfloor$, matching Theta's 2$\times$ compression ratio):

$$\theta(z) = \theta_0 + R^\top z, \qquad z \in \mathbb{R}^k,$$

initialized at $z = \mathbf{0}$. During training on a downstream task with loss $\mathcal{L}(\theta)$, forward passes evaluate the target network at $\theta(z)$, and backpropagation computes the latent gradient via the adjoint operator:

$$\nabla_z \mathcal{L} = R \, \nabla_\theta \mathcal{L}.$$

Only $z \in \mathbb{R}^k$ is updated by Adam; $\theta_0$ and the random operator $R$ remain fixed throughout training.

### 2.2 Efficient Random Projection (ERP)

To avoid storing a $k \times d$ matrix, we implement both $R^\top : \mathbb{R}^k \to \mathbb{R}^d$ (forward expansion) and $R : \mathbb{R}^d \to \mathbb{R}^k$ (backward projection) via spectrum spreading and fast circular convolution [Sakai & Imiya, 2011; Sakai & Miyata, 2014]. Let $N = 2^{\lceil \log_2 d \rceil}$ be the smallest power of two not less than $d$. We pre-generate and store only $\mathcal{O}(d)$ objects:

1. A Rademacher spreading sequence $\mathbf{s} \in \{+1, -1\}^d$ with i.i.d. entries.
2. A white Gaussian vector $\mathbf{w} \in \mathbb{R}^N$ with $w_i \sim \mathcal{N}(0, 1/d)$, stored via its real fast Fourier transform $\hat{\mathbf{w}} = \mathcal{F}[\mathbf{w}]$.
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

We implement the ERP operator as a custom PyTorch `autograd.Function` and verify the exactness of the forward–backward adjoint identity $\langle R^\top z, g \rangle = \langle z, Rg \rangle$ numerically prior to each run (relative error $\le 4.01 \times 10^{-6}$ in FP32).

### 2.3 Norm-Constrained Control (`ERP + Norm`)

Because Theta's best CIFAR-10 result incorporates a shell constraint that keeps latent vectors near the typical set of the Gaussian prior [Knyazev et al., 2026], we include a norm-constrained variant (`ERP + Norm`) that projects $z$ onto a Euclidean ball of radius $\alpha \|\theta_0\|_2$ after each Adam update:

$$z \leftarrow z \cdot \min\!\left(1, \frac{\alpha \|\theta_0\|_2}{\|z\|_2}\right).$$

---

## 3. Experiments

### 3.1 Experimental Setup

We replicate the small CIFAR-10 CNN benchmark from the NiNo [Knyazev et al., 2025] and Theta [Knyazev et al., 2026] evaluations: a 3-layer convolutional network (16, 32, and 32 channels with $3 \times 3$ kernels, ReLU activations, $2 \times 2$ max pooling after the first two layers, global average pooling, and a linear classifier) with $d = 14,666$ total parameters and latent dimension $k = 7,333$. Models are trained on CIFAR-10 with cross-entropy loss, batch size 128, and constant-learning-rate Adam for up to 10,000 steps. Test accuracy is evaluated every 25 steps on the full 10,000-image test set. We record the first step reaching intermediate milestones (50%, 55%, 60%) and the target accuracy (66%), along with wall-clock time and norm-clipping rate. All experiments were executed on a single NVIDIA Tesla T4 GPU (Google Colaboratory, PyTorch 2.14.1+cu130, CUDA 13.0) with CIFAR-10 resident in GPU memory.

### 3.2 Stage 1: Learning-Rate Sweep and Norm-Radius Selection

To ensure fair comparison across parameterizations, we first swept learning rates $\eta \in \{0.001, 0.003, 0.01, 0.03\}$ over 2 seeds (`seed = 0, 1`) for each condition. In a preliminary sweep with $\alpha = 2.0$, `ERP + Norm` clipped $z$ on 51.1%–99.7% of steps and failed to reach 66% at any learning rate (median best accuracy 0.4681–0.5833), indicating that $2.0 \|\theta_0\|_2$ overly restricts weight displacement during training. Relaxing the radius to $\alpha = 6.0$ yielded well-behaved, interior optima for all three conditions (Table 1).

**Table 1: Stage 1 learning-rate sweep (2 seeds; median steps to 66% test accuracy, `>10000` indicates non-attainment).**

| Condition | $\eta = 0.001$ | $\eta = 0.003$ | $\eta = 0.01$ | $\eta = 0.03$ | Selected $\eta$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Adam (direct)** | >10,000 (0/2) | **5,412.5** (2/2) | 9,088.0 (1/2) | >10,000 (0/2) | `0.003` |
| **ERP ($k = d/2$)** | >10,000 (0/2) | 9,087.5 (2/2) | **5,375.0** (2/2) | >10,000 (0/2) | `0.01` |
| **ERP + Norm ($\alpha = 6.0$)** | >10,000 (0/2) | 9,225.0 (2/2) | **5,437.5** (2/2) | >10,000 (0/2) | `0.01` |

### 3.3 Stage 2: 10-Seed Benchmark Results

Using the selected learning rates, we ran 10 seeds (`seed = 0..9`), matching the 10-seed median protocol of the Theta technical report. Table 2 summarizes the main results alongside the reference values reported in [Knyazev et al., 2026].

**Table 2: Stage 2 main benchmark on CIFAR-10 CNN ($d = 14,666$, $k = 7,333$, 10 seeds, target test accuracy 66%).**

| Condition | LR | Reached | Median Steps (vs. Adam) | IQR [Q1, Q3] | Mean $\pm$ SD | Milestones: 50% / 55% / 60% / 66% | Best Acc (Med) | Time / 1k steps | Clip Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **Adam (direct)** | 0.003 | 10/10 | **5,000.0** (1.00$\times$) | [4,375, 5,325] | 5,190.0 $\pm$ 1,467.3 | 825.0 / 1,362.5 / 2,287.5 / **5,000.0** | 0.6621 | 4.25 s | – |
| **ERP ($k = d/2$)** | 0.01 | 10/10 | **5,662.5** (1.13$\times$) | [5,000, 6,350] | 5,735.0 $\pm$ 876.4 | **600.0 / 1,000.0 / 1,712.5** / 5,662.5 | 0.6615 | 4.72 s | – |
| **ERP + Norm ($\alpha = 6.0$)** | 0.01 | 10/10 | **6,337.5** (1.27$\times$) | [6,100, 6,500] | 6,125.0 $\pm$ 698.4 | **600.0 / 1,000.0 / 1,812.5** / 6,337.5 | 0.6618 | 4.83 s | 43.5% |

*Per-seed steps to 66% (`seed = 0..9`):*
- **Adam:** `[4925, 5325, 5075, 4025, 4625, 5400, 3850, 9075, 5225, 4375]`
- **ERP:** `[6925, 5725, 5525, 5625, 5000, 4750, 5700, 7200, 6350, 4550]`
- **ERP + Norm:** `[6650, 4400, 6100, 6400, 6300, 6375, 5500, 6775, 6500, 6250]`

*Reference 10-seed medians reported in [Knyazev et al., 2026] (for context; see Section 4.2 regarding environment differences):* Adam (NiNo setup, `lr=0.003`): 7,934 steps; Adam (tuned): 5,656 steps; local token-wise random decoder ($128 \times 256$): 5,656 steps; Theta-3B: 3,766 steps; Theta-200M: 3,534 steps; Theta-200M + shell: 2,822 steps.

An independent prior 10-seed run on the same hardware produced the same qualitative pattern: Adam reached 66% in a median of 5,362.5 steps versus 6,100.0 steps for ERP and 5,912.5 steps for ERP + Norm, while both ERP variants led Adam by roughly $1.33$–$1.37\times$ through the 60% milestone.

---

## 4. Discussion

### 4.1 Implications for Decoder-Side Latent Optimization

Three observations emerge from the 10-seed control study:

1. **Global dimensionality reduction alone does not reproduce Theta's final-step speedup.** At the 66% target accuracy, both unconstrained ERP ($1.13\times$ Adam) and norm-constrained ERP ($1.27\times$ Adam) require more steps than direct Adam. Together with Theta's local token-wise random decoder baseline (which matched tuned Adam at 5,656 steps), this result acts as a negative control ruling out factor (a)—naive 2$\times$ parameter reduction or simple Euclidean norm clipping—as a standalone explanation for Theta's reported step reductions.
2. **Early-phase acceleration versus late-phase stall.** Milestone tracking uncovers a sharp phase asymmetry. Up to 60% accuracy, ERP consistently outperforms Adam by $1.34$–$1.38\times$ (600.0 vs. 825.0 steps at 50%; 1,000.0 vs. 1,362.5 at 55%; 1,712.5 vs. 2,287.5 at 60%). However, in the final 60% $\to$ 66% interval, ERP requires 3,950.0 additional steps (and ERP + Norm requires 4,525.0) compared with 2,712.5 for Adam. A plausible explanation is that coarse feature learning can proceed rapidly within a half-dimensional random subspace at a larger learning rate, whereas fine-grained decision-boundary refinement encounters approximation limits of the fixed random subspace. Consequently, reporting full learning curves or milestone tables alongside random-subspace controls would provide a much clearer diagnostic of whether pretrained weight manifolds specifically avoid this late-stage stall.
3. **Computational efficiency and remaining decoder confounds.** ERP adds only an 11% wall-clock overhead relative to direct Adam on a Tesla T4 (4.25 s $\to$ 4.72 s per 1,000 steps) while requiring $\mathcal{O}(d)$ memory, making it practical as a standard control when latent-space optimization is scaled to larger networks. To isolate factor (b) (architectural inductive bias of the Transformer decoder and positional encodings) from factor (c) (pretraining), an additional control using a *frozen, randomly initialized Theta decoder* on the same tasks remains highly desirable.

### 4.2 Scope and Limitations of the Present Experiment

Our direct Adam baseline (`lr=0.003`) reached 66% in 5,000.0 steps, which is faster than the NiNo baseline setup reported in [Knyazev et al., 2026] (7,934 steps) and closer to their tuned Adam (5,656 steps). This gap likely reflects minor implementation differences in initialization, data preprocessing, or batch sampling. For this reason, we avoid drawing conclusions from absolute step counts across environments and base our interpretation strictly on within-environment relative comparisons and milestone trajectories. In addition, our experiments are limited to a single small-scale vision task (CIFAR-10 CNN) and a fixed compression ratio ($k/d = 0.5$); extending global ERP controls to Tiny ViT, Higgs MLP, and varying compression ratios is left for future work.

### 4.3 The Need for Parallel Control Studies on the Encoder (`Embed`)

The experiments above address only Theta's decoder application (latent-space optimization) and provide no empirical test of Theta's encoder. Nevertheless, analogous null controls are equally important for evaluating encoder-side representation claims. In the Theta technical report, the authors visualize unlabeled 128-dimensional latent embeddings of 50,000 models with t-SNE and report 94% nearest-neighbor domain agreement, stating: *"Without labels, the latent space sorts the collection by what the models do."* [Knyazev et al., 2026].

Importantly, the authors themselves include an informative baseline without Theta—averaging the raw 256-dimensional weight tokens—which already achieves 89.5% domain agreement and 86.0% model-family agreement (versus roughly 40% and <1% chance rates, respectively), noting that fine-tuned descendants of the same base model naturally lie close in parameter space [Knyazev et al., 2026]. What remains untested, however, is how much of the remaining incremental gain (approximately +4.5 percentage points in domain agreement at half the embedding dimensionality) and the visual cluster separation can be attributed to weight-space pretraining versus non-learned factors. Three considerations motivate explicit *random-projection* and *untrained-encoder* controls:

1. **Clustering bias inherent to t-SNE:** t-SNE is a nonlinear visualization technique designed to preserve local neighborhood probabilities and accentuate cluster separation [van der Maaten & Hinton, 2008]. Depending on perplexity and ambient distance distributions, t-SNE can visually exaggerate group structure even when separation is weak or purely geometric [Wattenberg et al., 2016].
2. **Structural contributions of architecture and scale under random projection:** As the 89.5% raw-token baseline itself demonstrates, neural network parameter distributions already separate strongly across model families due to architecture type (e.g., CNN vs. Transformer), layer topology, parameter scale, and fine-tuning lineage—not solely due to learned task semantics. Because random projections approximately preserve pairwise distances [Johnson & Lindenstrauss, 1984], a data-independent random projection (such as ERP mapping 256-dimensional tokens or full weight vectors into 128 dimensions) would likely retain much of this geometric separation and exhibit comparable t-SNE clustering without any pretraining.
3. **Metadata signal via Language-Augmented Positional Embeddings (LAPE) and untrained encoders:** Theta's encoder conditions weight tokens on LAPE, which embeds tensor names and shapes using a text encoder [Knyazev et al., 2026]. Because tensor naming conventions and shapes differ systematically across modalities (e.g., vision backbones versus language transformers), LAPE alone may contribute substantially to domain sorting even prior to weight-space pretraining. Disentangling learned weight representations from metadata and architectural inductive bias therefore requires comparing pretrained Theta against (i) a dimensionality-matched random projection of raw weights (without LAPE), and (ii) a randomly initialized (untrained) Theta encoder evaluated both with and without LAPE.

---

## 5. Concluding Remarks

Building foundation models over neural network weights is an ambitious and scientifically compelling line of inquiry. Our global ERP control study on CIFAR-10 indicates that naive 2$\times$ global dimensionality reduction does not reproduce Theta's reported step reductions to 66% accuracy—offering a constructive negative control—while highlighting an early-versus-late optimization asymmetry that merits closer inspection through full milestone reporting. More broadly, pairing scalable, memory-efficient random projections ($\mathcal{O}(d)$ space) with untrained-architecture controls across both decoder and encoder evaluations provides a principled, low-cost foundation for separating genuine pretraining gains from dimensionality, architectural, and metadata effects.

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
