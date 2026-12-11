# A Global Random-Subspace Control Study on Theta's Latent-Space Optimization

**Author:** Tomoya Sakai, Nagasaki University  
**Technical Report:** [`REPORT.md`](./REPORT.md)

This repository provides an independent, reproducible control study examining latent-space optimization in [Theta](https://weightspacelabs.ai/theta/) (Weight Space Labs, Dec. 2026). Using a data- and architecture-agnostic global random subspace implemented via **efficient random projection (ERP)** ($\mathcal{O}(d)$ memory, $\mathcal{O}(d \log d)$ time), we dissect *which phase of training* genuinely benefits from a pretrained weight manifold on the CIFAR-10 small CNN benchmark.

---

## Key Findings

Evaluated on the CIFAR-10 small CNN ($d = 14,666$, $k = 7,333$, 10 seeds, target test accuracy 66%, NVIDIA Tesla T4):

| Condition | LR | Reached | Coarse Training: 50% / 55% / 60% | Late Refinement ($\Delta$ 60% $\to$ 66%) | Total Steps to 66% | Time / 1k steps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adam (direct)** | 0.003 | 10/10 | 825.0 / 1,362.5 / 2,287.5 | **+2,712.5** | **5,000.0** | 4.25 s |
| **ERP ($k = d/2$)** | 0.01 | 10/10 | **600.0 / 1,000.0 / 1,712.5** ($1.34$–$1.38\times$ faster) | +3,950.0 | 5,662.5 | 4.72 s |
| **ERP + Norm ($\alpha = 6.0$)** | 0.01 | 10/10 | **600.0 / 1,000.0 / 1,812.5** ($1.26$–$1.38\times$ faster) | +4,525.0 | 6,337.5 | 4.83 s |

1. **Coarse model training from random initialization does not require a pretrained foundation model (0% $\to$ 60%):** Data-independent ERP reaches 50%–60% accuracy **$1.34$–$1.38\times$ faster** than direct Adam with only ~11% wall-clock overhead on a Tesla T4. Approaching a plausible weight region from random initialization is already accelerated by a simple global random subspace.
2. **Total steps to 66% does not isolate Theta's essential value:** ERP stalls specifically in the late refinement phase (60% $\to$ 66%: +3,950.0 vs. +2,712.5 steps for Adam), indicating that Theta's pretrained weight manifold primarily matters for *late-stage performance refinement*, not early exploration. Comparing end-to-end total steps from random initialization to 66% conflates these two distinct regimes.
3. **Practical two-stage proposal (ERP $\to$ Theta):** Rather than incurring the heavy per-step cost of a 200M–3B Transformer decoder from random initialization, a practical workflow is to rapidly train a coarse model via memory-efficient ERP ($\mathcal{O}(d)$ space, $\mathcal{O}(d \log d)$ time) and switch to Theta only for late-stage polishing.
4. **Scalability and encoder controls:** Because explicit dense random projections require $\mathcal{O}(kd)$ memory (~550 GB in FP32 for a single 524,288-weight Theta window), ERP provides a scalable baseline for larger models. In [`REPORT.md`](./REPORT.md), we also discuss why parallel controls—untrained architectures and dimensionality-matched random projections, with and without LAPE—are needed on both the decoder and encoder (`Embed`) sides.

See [`REPORT.md`](./REPORT.md) for the full motivation, mathematical formulation, Stage 1 learning-rate sweep, per-seed logs, and discussion.

---

## Repository Structure

```text
.
├── README.md
├── REPORT.md                     # Full technical report
└── experiments/
    └── run_erp_control.py        # Self-contained PyTorch script (Stage 1 sweep & Stage 2 10-seed benchmark)
