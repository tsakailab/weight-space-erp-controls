# weight-space-erp-controls

**A Global Random-Subspace Control Study on Theta's Latent-Space Optimization**  
*Tomoya Sakai, Nagasaki University (December 2026)*

Full technical report: **[`REPORT.md`](./REPORT.md)**

---
> **TL;DR:** I ran on the CIFAR-10 CNN setup from the Theta report, comparing direct Adam against a global random subspace (via Efficient Random Projection).
Without any pretraining, the random subspace reaches 60% accuracy 1.34x faster than direct Adam (1,712.5 vs. 2,287.5 steps) and only stalls during late refinement (60% -> 66%). If Theta's prior helps, it is likely in late-stage polishing rather than replacing early training from random weights.

## Core Findings

We evaluate a data- and architecture-agnostic global random subspace—implemented via **efficient random projection (ERP)** ($\mathcal{O}(d)$ memory, $\mathcal{O}(d \log d)$ time via spectrum spreading and FFT-based circular convolution)—as a null control for Weight Space Labs' Theta latent-space optimization on the CIFAR-10 small CNN benchmark ($d = 14,666$, $k = 7,333$, 10 seeds).

1. **ERP accelerates early coarse training (0% $\to$ 60%) without any pretraining:**  
   Up to 60% test accuracy, global ERP reaches 50%, 55%, and 60% in **$1.34$–$1.38\times$ fewer steps than direct Adam** (median 1,712.5 vs. 2,287.5 steps to 60%) while adding only ~11% wall-clock overhead per 1,000 steps (4.25 s $\to$ 4.72 s on a Tesla T4). By stabilizing larger learning rates (`0.01`, which destabilizes direct Adam), dimensionality restriction alone drives rapid traversal from random initialization toward a coarse functional region—leaving little justification for running a 200M–3B Transformer decoder during early training.
2. **Late-stage refinement (60% $\to$ 66%) is where Theta's value should be tested:**  
   ERP stalls only in the final refinement interval (60% $\to$ 66%: 3,950.0 steps vs. 2,712.5 for Adam), where fine-grained tuning hits the approximation ceiling of a fixed linear random subspace. This late-stage polishing regime—evaluated alongside an untrained Theta decoder control to separate nonlinear architectural bias from pretraining—is where Theta's learned weight manifold can genuinely earn its cost.
3. **Total steps to 66% is not an essential evaluation of Theta:**  
   Comparing cumulative steps from random initialization to 66% conflates two opposing regimes (early coarse acceleration vs. late-stage polishing) and obscures what Theta's pretrained weight manifold uniquely contributes. Phase-resolved metrics (e.g., 60% $\to$ 66% from matched coarse checkpoints) are needed.
4. **Practical proposal — Two-Stage ERP-to-Theta Switching:**  
   Use memory-efficient ERP to rapidly train a coarse model from random initialization at near-Adam wall-clock speed, then switch to Theta's latent space specifically for late-stage polishing where fixed linear random subspaces stall.
5. **Encoder-side controls are also needed:**  
   Evaluating Theta's unlabeled model embeddings (`Embed`) similarly requires random-projection and untrained-encoder controls to separate learned semantics from t-SNE clustering bias, architecture/scale differences, and LAPE metadata signals (see Section 4.5 of [`REPORT.md`](./REPORT.md)).

---

## Phase-Resolved Summary (10-Seed Medians, CIFAR-10 CNN)

| Condition | 0% $\to$ 50% | 0% $\to$ 55% | **Early/Mid Coarse (0% $\to$ 60%)** | **Late Refinement (60% $\to$ 66%)** | Cumulative Total (0% $\to$ 66%) | Time / 1k steps (T4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adam (direct, `lr=0.003`)** | 825.0 | 1,362.5 | 2,287.5 (1.00$\times$) | **2,712.5** | **5,000.0** | 4.25 s |
| **ERP ($k = d/2$, `lr=0.01`)** | **600.0** | **1,000.0** | **1,712.5** (**1.34$\times$**) | 3,950.0 | 5,662.5 | 4.72 s |
| **ERP + Norm ($\alpha = 6.0$, `lr=0.01`)** | **600.0** | **1,000.0** | **1,812.5** (**1.26$\times$**) | 4,525.0 | 6,337.5 | 4.83 s |

---

## Repository Structure

- [`REPORT.md`](./REPORT.md) — Full technical report (motivation, ERP formulation, Stage 1 & Stage 2 results, ERP-to-Theta proposal, encoder-side control analysis, and references).
- [`experiments/cifar10_erp_control.py`](./experiments/cifar10_erp_control.py) — Standalone PyTorch script implementing `EfficientRandomProjectionFn` / `EfficientRandomProjector` (with numerical adjoint verification), Stage 1 learning-rate sweep, and Stage 2 10-seed phase-resolved benchmarking.

---

## Reproducing the Experiments

### Requirements

- Python 3.10+
- PyTorch (2.x) and `torchvision`
- A CUDA-capable GPU (tested on a single NVIDIA Tesla T4 in Google Colaboratory; typically completes in ~5–10 minutes)

### Usage

Run both Stage 1 (2-seed learning-rate sweep) and Stage 2 (10-seed main benchmark) and save the full JSON log:

```bash
python experiments/cifar10_erp_control.py --stage all --output-json results/stage1_stage2.json
```

Run Stage 2 only using the selected learning rates (`--lr-adam 0.003 --lr-erp 0.01 --lr-erp-norm 0.01`, which are the defaults):

```bash
python experiments/cifar10_erp_control.py --stage 2
```

Run Stage 1 only (e.g., to test different norm-clipping radii via `--max-norm-mult`):

```bash
python experiments/cifar10_erp_control.py --stage 1 --max-norm-mult 6.0
```

CIFAR-10 is downloaded automatically to `./data` (configurable via `--data-dir`) and kept resident on the GPU during training.

---

## Citation

If you reference this technical report, code, or the ERP formulation, please cite:

- T. Sakai, *"A Global Random-Subspace Control Study on Theta's Latent-Space Optimization,"* Technical Report, Nagasaki University, Dec. 2026. `https://github.com/tsakailab/weight-space-erp-controls`
- T. Sakai and A. Imiya, *"Practical Algorithms of Spectral Clustering: Toward Large-Scale Vision-Based Motion Analysis,"* in *Machine Learning for Vision-Based Motion Analysis*, Springer, pp. 3–26, 2011.
- T. Sakai and D. Miyata, *"Learning High-Dimensional Nonlinear Mapping via Compressed Sensing,"* Proc. IEEE ICASSP, pp. 5232–5236, 2014.
