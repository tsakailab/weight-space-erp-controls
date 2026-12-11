#!/usr/bin/env python3
"""Global random-subspace control study on CIFAR-10 small CNN via Efficient Random Projection (ERP).

Repository: https://github.com/tsakailab/weight-space-erp-controls
Author:     Tomoya Sakai, Nagasaki University
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call
from torchvision import datasets


# ============================================================================
# 1. Efficient Random Projection (Spectrum Spreading + FFT Circular Convolution)
#    Memory: O(d), Time: O(d log d)
#    forward : R^T z (k -> d), backward : R g (d -> k)
# ============================================================================
class EfficientRandomProjectionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        z: torch.Tensor,
        s: torch.Tensor,
        w_fft: torch.Tensor,
        idx: torch.Tensor,
        d: int,
        n_fft: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(s, w_fft, idx)
        ctx.d = d
        ctx.n_fft = n_fft

        u = torch.zeros(n_fft, device=z.device, dtype=z.dtype)
        u[idx] = z
        v = torch.fft.irfft(w_fft * torch.fft.rfft(u), n=n_fft)
        return s * v[:d]

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        s, w_fft, idx = ctx.saved_tensors
        g = torch.zeros(ctx.n_fft, device=grad_out.device, dtype=grad_out.dtype)
        g[: ctx.d] = s * grad_out
        c = torch.fft.irfft(torch.conj(w_fft) * torch.fft.rfft(g), n=ctx.n_fft)
        return c[idx], None, None, None, None, None


class EfficientRandomProjector:
    """Memory-efficient global random projection operator R in R^{k x d}."""

    def __init__(self, d: int, k: int, seed: int, device: torch.device) -> None:
        self.d = d
        self.k = k
        self.n_fft = 1 << (d - 1).bit_length()  # Smallest power of two >= d

        gen = torch.Generator(device=device).manual_seed(seed)
        # Rademacher spreading sequence s in {+1, -1}^d
        self.s = (
            torch.randint(0, 2, (d,), generator=gen, device=device, dtype=torch.float32)
            * 2.0
            - 1.0
        )
        # White Gaussian sequence w ~ N(0, 1/d) for isometric scaling E[||R^T z||^2] = ||z||^2
        w = torch.randn(self.n_fft, generator=gen, device=device, dtype=torch.float32) / math.sqrt(d)
        self.w_fft = torch.fft.rfft(w)
        # Random subset of k distinct indices in {0, ..., n_fft - 1}
        self.idx = torch.randperm(self.n_fft, generator=gen, device=device)[:k]

    def expand(self, z: torch.Tensor) -> torch.Tensor:
        return EfficientRandomProjectionFn.apply(
            z, self.s, self.w_fft, self.idx, self.d, self.n_fft
        )

    def verify_adjoint(self, tol: float = 1e-4) -> float:
        """Verify <R^T z, g> == <z, R g> numerically."""
        z = torch.randn(self.k, device=self.s.device, requires_grad=True)
        g = torch.randn(self.d, device=self.s.device)
        lhs = torch.dot(self.expand(z), g)
        lhs.backward()
        rhs = torch.dot(z.detach(), z.grad)
        rel_err = (lhs.detach() - rhs).abs().item() / (lhs.detach().abs().item() + 1e-12)
        assert rel_err < tol, f"Adjoint check failed: rel_err={rel_err:.3e}"
        return rel_err


# ============================================================================
# 2. Target Network: Small CIFAR-10 CNN (NiNo C10-16 setup, d = 14,666)
# ============================================================================
class SmallCIFAR10CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.fc = nn.Linear(32, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.conv3(x))
        x = x.mean(dim=(2, 3))  # Global average pooling
        return self.fc(x)


# ============================================================================
# 3. Data Loading and Evaluation
# ============================================================================
def load_cifar10_to_device(
    device: torch.device, data_dir: str = "./data"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)

    train_ds = datasets.CIFAR10(root=data_dir, train=True, download=True)
    test_ds = datasets.CIFAR10(root=data_dir, train=False, download=True)

    x_train = torch.tensor(train_ds.data, dtype=torch.float32, device=device).permute(0, 3, 1, 2) / 255.0
    x_train = (x_train - mean) / std
    y_train = torch.tensor(train_ds.targets, dtype=torch.long, device=device)

    x_test = torch.tensor(test_ds.data, dtype=torch.float32, device=device).permute(0, 3, 1, 2) / 255.0
    x_test = (x_test - mean) / std
    y_test = torch.tensor(test_ds.targets, dtype=torch.long, device=device)
    return x_train, y_train, x_test, y_test


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    params_dict: dict[str, torch.Tensor] | None,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    batch_size: int = 1000,
) -> float:
    correct = 0
    for i in range(0, len(x_test), batch_size):
        xb = x_test[i : i + batch_size]
        yb = y_test[i : i + batch_size]
        logits = functional_call(model, params_dict, (xb,)) if params_dict is not None else model(xb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
    return correct / len(x_test)


# ============================================================================
# 4. Single-Seed Training Loop and Summary Statistics
# ============================================================================
def run_one_seed(
    mode: str,
    seed: int,
    data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    lr: float,
    batch_size: int = 128,
    max_steps: int = 10000,
    target_acc: float = 0.66,
    milestones: tuple[float, ...] = (0.50, 0.55, 0.60, 0.66),
    eval_every: int = 25,
    compress_ratio: float = 0.5,
    max_norm_mult: float = 6.0,
) -> dict[str, Any]:
    x_train, y_train, x_test, y_test = data
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = SmallCIFAR10CNN().to(device)
    names = [n for n, _ in model.named_parameters()]
    shapes = [p.shape for _, p in model.named_parameters()]
    numels = [p.numel() for _, p in model.named_parameters()]
    d = sum(numels)
    assert d == 14666, f"Expected 14,666 parameters, got {d}"

    n_train = len(x_train)
    perm_gen = torch.Generator(device=device).manual_seed(seed + 1000)

    def unflatten(theta_vec: torch.Tensor) -> dict[str, torch.Tensor]:
        return {n: t.view(s) for n, t, s in zip(names, theta_vec.split(numels), shapes)}

    if mode == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif mode in ("erp", "erp_norm"):
        theta0 = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
        k = int(d * compress_ratio)
        projector = EfficientRandomProjector(d=d, k=k, seed=seed + 2000, device=device)
        z = nn.Parameter(torch.zeros(k, device=device))
        optimizer = torch.optim.Adam([z], lr=lr)
        max_norm = theta0.norm().item() * max_norm_mult
    else:
        raise ValueError(f"Unknown mode: {mode}")

    ptr = n_train
    perm = None
    milestones_hit: dict[float, int | None] = {m: None for m in milestones}
    best_acc = 0.0
    clip_count = 0
    recent_losses: list[float] = []
    t_start = time.time()
    steps_run = 0

    for step in range(1, max_steps + 1):
        steps_run = step
        if ptr + batch_size > n_train:
            perm = torch.randperm(n_train, generator=perm_gen, device=device)
            ptr = 0
        idx = perm[ptr : ptr + batch_size]
        ptr += batch_size
        xb, yb = x_train[idx], y_train[idx]

        optimizer.zero_grad(set_to_none=True)
        if mode == "adam":
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
            params_dict = None
        else:
            theta = theta0 + projector.expand(z)
            params_dict = unflatten(theta)
            loss = F.cross_entropy(functional_call(model, params_dict, (xb,)), yb)
            loss.backward()
            optimizer.step()
            if mode == "erp_norm":
                with torch.no_grad():
                    zn = z.norm()
                    if zn > max_norm:
                        z.mul_(max_norm / (zn + 1e-12))
                        clip_count += 1

        recent_losses.append(loss.item())
        if len(recent_losses) > 50:
            recent_losses.pop(0)

        if step % eval_every == 0:
            if mode != "adam":
                with torch.no_grad():
                    params_dict = unflatten(theta0 + projector.expand(z))
            acc = evaluate_accuracy(model, params_dict, x_test, y_test)
            if acc > best_acc:
                best_acc = acc
            for m in milestones:
                if milestones_hit[m] is None and acc >= m:
                    milestones_hit[m] = step
            if acc >= target_acc:
                break

    elapsed = time.time() - t_start
    return {
        "seed": seed,
        "reached": milestones_hit[target_acc] is not None,
        "target_step": milestones_hit[target_acc],
        "milestones": {f"{int(m * 100)}%": milestones_hit[m] for m in milestones},
        "best_acc": round(best_acc, 4),
        "final_train_loss": round(sum(recent_losses) / len(recent_losses), 4),
        "elapsed_sec": round(elapsed, 2),
        "sec_per_1k_steps": round(elapsed / (steps_run / 1000.0), 2),
        "clip_rate": round(clip_count / steps_run, 4) if mode == "erp_norm" else None,
    }


def summarize_runs(
    runs: list[dict[str, Any]],
    max_steps: int = 10000,
    milestones: tuple[float, ...] = (0.50, 0.55, 0.60, 0.66),
) -> dict[str, Any]:
    n = len(runs)
    reached_steps = [r["target_step"] for r in runs if r["reached"]]
    n_reached = len(reached_steps)

    censored_steps = sorted([r["target_step"] if r["reached"] else max_steps + 1 for r in runs])
    q1 = censored_steps[n // 4]
    med = statistics.median(censored_steps)
    q3 = censored_steps[(3 * n) // 4]

    ms_medians: dict[str, float | str] = {}
    for m in milestones:
        key = f"{int(m * 100)}%"
        vals = [r["milestones"][key] if r["milestones"][key] is not None else max_steps + 1 for r in runs]
        mv = statistics.median(vals)
        ms_medians[key] = mv if mv <= max_steps else f">{max_steps}"

    # Late-stage refinement interval (60% -> 66%) derived from milestone medians
    late_stage_delta: float | str = "N/A"
    if isinstance(ms_medians.get("60%"), (int, float)) and isinstance(ms_medians.get("66%"), (int, float)):
        late_stage_delta = round(float(ms_medians["66%"]) - float(ms_medians["60%"]), 1)

    clip_rates = [r["clip_rate"] for r in runs if r["clip_rate"] is not None]
    return {
        "n_seeds": n,
        "reached": f"{n_reached}/{n}",
        "median_steps": med if med <= max_steps else f">{max_steps}",
        "iqr_steps": (
            f"[{q1 if q1 <= max_steps else '>' + str(max_steps)}, "
            f"{q3 if q3 <= max_steps else '>' + str(max_steps)}]"
        ),
        "mean_reached_steps": round(statistics.mean(reached_steps), 1) if n_reached > 0 else None,
        "std_reached_steps": round(statistics.stdev(reached_steps), 1) if n_reached > 1 else None,
        "per_seed_steps": [r["target_step"] for r in runs],
        "milestone_medians": ms_medians,
        "late_stage_60_to_66": late_stage_delta,
        "median_best_acc": round(statistics.median([r["best_acc"] for r in runs]), 4),
        "mean_final_loss": round(statistics.mean([r["final_train_loss"] for r in runs]), 4),
        "mean_sec_per_seed": round(statistics.mean([r["elapsed_sec"] for r in runs]), 2),
        "mean_sec_per_1k": round(statistics.mean([r["sec_per_1k_steps"] for r in runs]), 2),
        "mean_clip_rate": round(statistics.mean(clip_rates), 4) if clip_rates else None,
    }


def sweep_rank_key(summary: dict[str, Any], max_steps: int) -> tuple[int, float, float]:
    reached_num = int(summary["reached"].split("/")[0])
    med = summary["median_steps"]
    med_val = float(med) if isinstance(med, (int, float)) else float(max_steps + 1000)
    return (-reached_num, med_val, -float(summary["median_best_acc"]))


# ============================================================================
# 5. CLI Entry Point
# ============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CIFAR-10 small CNN control study using Efficient Random Projection (ERP)."
    )
    parser.add_argument(
        "--stage",
        choices=("1", "2", "all"),
        default="all",
        help="Run Stage 1 (LR sweep), Stage 2 (10-seed benchmark), or both (default: all).",
    )
    parser.add_argument("--data-dir", type=str, default="./data", help="Directory for CIFAR-10 download.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--target-acc", type=float, default=0.66)
    parser.add_argument("--compress-ratio", type=float, default=0.5)
    parser.add_argument("--max-norm-mult", type=float, default=6.0)
    parser.add_argument("--sweep-seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--main-seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument(
        "--lr-candidates", type=float, nargs="+", default=[0.001, 0.003, 0.01, 0.03]
    )
    parser.add_argument("--lr-adam", type=float, default=0.003, help="Stage 2 LR for direct Adam.")
    parser.add_argument("--lr-erp", type=float, default=0.01, help="Stage 2 LR for ERP.")
    parser.add_argument("--lr-erp-norm", type=float, default=0.01, help="Stage 2 LR for ERP + Norm.")
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save full JSON results.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    milestones = (0.50, 0.55, 0.60, args.target_acc)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    d_total = 14666
    k_latent = int(d_total * args.compress_ratio)
    adjoint_err = EfficientRandomProjector(d=d_total, k=k_latent, seed=0, device=device).verify_adjoint()
    data = load_cifar10_to_device(device, data_dir=args.data_dir)

    env_info = {
        "device": str(device),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "model_params_d": d_total,
        "latent_dim_k": k_latent,
        "batch_size": args.batch_size,
        "max_steps": args.max_steps,
        "eval_every": args.eval_every,
        "target_acc": args.target_acc,
        "max_norm_mult": args.max_norm_mult,
        "adjoint_rel_err": f"{adjoint_err:.2e}",
    }
    print("=== [ENVIRONMENT] ===")
    print(json.dumps(env_info, indent=2))

    results_payload: dict[str, Any] = {"environment": env_info}
    stage2_lrs = {
        "adam": args.lr_adam,
        "erp": args.lr_erp,
        "erp_norm": args.lr_erp_norm,
    }

    # --- Stage 1: Learning-Rate Sweep ---
    if args.stage in ("1", "all"):
        print("\nRunning Stage 1 (Learning-Rate Sweep)...")
        sweep_results: dict[str, dict[str, Any]] = {}
        best_lrs: dict[str, float] = {}

        for mode in ("adam", "erp", "erp_norm"):
            sweep_results[mode] = {}
            best_lr = args.lr_candidates[0]
            best_score = None
            for lr in args.lr_candidates:
                runs = [
                    run_one_seed(
                        mode=mode,
                        seed=s,
                        data=data,
                        device=device,
                        lr=lr,
                        batch_size=args.batch_size,
                        max_steps=args.max_steps,
                        target_acc=args.target_acc,
                        milestones=milestones,
                        eval_every=args.eval_every,
                        compress_ratio=args.compress_ratio,
                        max_norm_mult=args.max_norm_mult,
                    )
                    for s in args.sweep_seeds
                ]
                summ = summarize_runs(runs, max_steps=args.max_steps, milestones=milestones)
                sweep_results[mode][str(lr)] = summ
                sc = sweep_rank_key(summ, args.max_steps)
                if best_score is None or sc < best_score:
                    best_score = sc
                    best_lr = lr
                print(
                    f"  [Sweep] {mode:8s} lr={lr:<6g} | reached={summ['reached']} | "
                    f"med={summ['median_steps']} | best_acc={summ['median_best_acc']} | "
                    f"clip={summ['mean_clip_rate']}"
                )
            best_lrs[mode] = best_lr
            stage2_lrs[mode] = best_lr

        results_payload["stage1"] = {"best_lrs": best_lrs, "sweep": sweep_results}
        print("\n=== [STAGE 1 SUMMARY] ===")
        print("Selected LRs:", json.dumps(best_lrs))

    # --- Stage 2: 10-Seed Main Benchmark ---
    if args.stage in ("2", "all"):
        print("\nRunning Stage 2 (Main Benchmark)...")
        configs = [
            ("Adam (direct)", "adam", stage2_lrs["adam"]),
            ("ERP (k=d/2)", "erp", stage2_lrs["erp"]),
            (f"ERP + Norm (alpha={args.max_norm_mult:g})", "erp_norm", stage2_lrs["erp_norm"]),
        ]

        stage2_summaries: dict[str, Any] = {}
        for label, mode, lr in configs:
            print(f"\n--- Running: {label} (lr={lr}, {len(args.main_seeds)} seeds) ---")
            runs = []
            for s in args.main_seeds:
                r = run_one_seed(
                    mode=mode,
                    seed=s,
                    data=data,
                    device=device,
                    lr=lr,
                    batch_size=args.batch_size,
                    max_steps=args.max_steps,
                    target_acc=args.target_acc,
                    milestones=milestones,
                    eval_every=args.eval_every,
                    compress_ratio=args.compress_ratio,
                    max_norm_mult=args.max_norm_mult,
                )
                runs.append(r)
                print(
                    f"  seed={s} | step={r['target_step']} | best_acc={r['best_acc']} | "
                    f"loss={r['final_train_loss']} | time={r['elapsed_sec']}s | clip={r['clip_rate']}"
                )
            summ = summarize_runs(runs, max_steps=args.max_steps, milestones=milestones)
            summ["lr"] = lr
            stage2_summaries[label] = summ

        results_payload["stage2"] = stage2_summaries

        print("\n=== [STAGE 2 FINAL REPORT] ===")
        print(
            "| Condition | LR | Reached | 0->50% | 0->55% | 0->60% | 60->66% | "
            "0->66% (Med) | IQR | Mean±SD | Sec/1k | Clip Rate |"
        )
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for label, sm in stage2_summaries.items():
            ms = sm["milestone_medians"]
            mean_sd = (
                f"{sm['mean_reached_steps']}±{sm['std_reached_steps']}"
                if sm["mean_reached_steps"] is not None
                else "N/A"
            )
            clip_str = f"{sm['mean_clip_rate']:.4f}" if sm["mean_clip_rate"] is not None else "-"
            print(
                f"| {label} | {sm['lr']} | {sm['reached']} | {ms['50%']} | {ms['55%']} | "
                f"{ms['60%']} | {sm['late_stage_60_to_66']} | {sm['median_steps']} | "
                f"{sm['iqr_steps']} | {mean_sd} | {sm['mean_sec_per_1k']}s | {clip_str} |"
            )

        print("\nPer-seed raw steps to target accuracy:")
        for label, sm in stage2_summaries.items():
            print(f"  {label}: {sm['per_seed_steps']}")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to: {out_path}")


if __name__ == "__main__":
    main()
