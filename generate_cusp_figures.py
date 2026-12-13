"""Generate 6 publication-grade 300-DPI figures (zero Type 3 fonts) for 10-view CliffMKL / CuspMKL."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.3,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

VIEW_NAMES_10 = [
    "ECFP4", "Morgan-R2", "Morgan-R3", "MACCS",
    "FCFP4", "RDKFP",
    "AtomPair", "Torsion",
    "ChemBERTa-2", "Physchem",
]

MODEL_ORDER = [
    "ChemBERTa_Ridge",
    "ACA_MPNN",
    "MPNN",
    "ChemBERTa_MLP",
    "ACA_MLP",
    "MLP_ECFP",
    "LightGBM",
    "RF",
    "KRR_ECFP",
    "XGBoost",
    "SVR_RBF_CV",
    "SVR_RBF",
    "SVR_All10V",
    "KRR_Uniform_10V",
    "CuspMKL",
    "SmoothMKL_10V",
]

MODEL_LABELS = {
    "ChemBERTa_Ridge": "ChemBERTa-2 (Ridge)",
    "ACA_MPNN": "ACA-MPNN (3L Graph)",
    "MPNN": "MPNN (3L Graph)",
    "ChemBERTa_MLP": "ChemBERTa-2 (MLP)",
    "ACA_MLP": "ACA-MLP (Metric Loss)",
    "MLP_ECFP": "MLP-ECFP",
    "LightGBM": "LightGBM",
    "RF": "Random Forest",
    "KRR_ECFP": "KRR-ECFP",
    "XGBoost": "XGBoost",
    "SVR_RBF_CV": "SVR-RBF (CV-Tuned)",
    "SVR_RBF": "SVR-RBF (ECFP4)",
    "SVR_All10V": "SVR-RBF (All 10 Views)",
    "KRR_Uniform_10V": "KRR-Uniform (All 10 Views)",
    "CuspMKL": "CuspMKL (10V, p in (0.4,1))",
    "SmoothMKL_10V": "CliffMKL-10V (Ours, p=1)",
}

MODEL_COLORS = {
    "ChemBERTa_Ridge": "#8E44AD",
    "ACA_MPNN": "#B03A2E",
    "MPNN": "#CB4335",
    "ChemBERTa_MLP": "#9B59B6",
    "ACA_MLP": "#E74C3C",
    "MLP_ECFP": "#5B9BD5",
    "LightGBM": "#CC79A7",
    "RF": "#E69F00",
    "KRR_ECFP": "#7F8C8D",
    "XGBoost": "#D55E00",
    "SVR_RBF_CV": "#117A65",
    "SVR_RBF": "#009E73",
    "SVR_All10V": "#1ABC9C",
    "KRR_Uniform_10V": "#2980B9",
    "CuspMKL": "#D35400",
    "SmoothMKL_10V": "#C0392B",
}


def make_fig1_arch(fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.8, 5.1))
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 5.1)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec="#2C3E50"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=9.3, fontweight="bold", color="#1A252F")
        if sub:
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=7.8, color="#34495E")

    def arrow(x1, y1, x2, y2, col="#34495E"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5, mutation_scale=12))

    ax.text(6.4, 4.84, "10-View Provably-PSD Analytical-LOO Multiple Kernel Learning (CliffMKL-10V / CuspMKL)", ha="center", va="center", fontsize=11.6, fontweight="bold", color="#1A252F")

    box(0.15, 1.85, 1.75, 1.35, "Canonical\nSMILES", "Zero Test Leakage\nTrain-Only Scalers", "#EBF5FB", "#2980B9")

    box(2.40, 3.60, 2.85, 0.85, "Local Circular Views (4)", "ECFP4 (Tanimoto), Morgan r=2, r=3,\nMACCS (Non-Neg Cosine)", "#FEF9E7", "#D68910")
    box(2.40, 2.55, 2.85, 0.85, "Pharmacophore & Path (2)", "FCFP4 (Feature-Invariant) &\nRDKFP (Subgraph Path, maxPath=5)", "#FDEDEC", "#B03A2E")
    box(2.40, 1.50, 2.85, 0.85, "Long-Range Topology (2)", "AtomPair (2D Through-Bond) &\nTopological Torsion (4-Atom Path)", "#E8F8F5", "#117A65")
    box(2.40, 0.45, 2.85, 0.85, "Foundation LM & Physchem (2)", "ChemBERTa-77M-MTR Shifted Cos\n(1+cos)/2 + 22 RDKit Props (RBF)", "#F4ECF7", "#7D3C98")

    for yy in (4.02, 2.97, 1.92, 0.87):
        arrow(1.90, 2.52, 2.40, yy)

    box(5.80, 1.45, 2.55, 2.25, "Schoenberg PSD\n10-View Kernel", "21-22 Target-Adaptive Params:\n10 Weights w_v (Softmax)\n10 Decay Bandwidths g_v\n1 Ridge lam (+ optional p in [0.4,1])\nK = sum w_v exp(-g_v (1 - S_v)^p)\nStrictly PSD Verified (All 30)", "#FDEDEC", "#C0392B")
    for yy, ty in [(4.02, 3.30), (2.97, 2.85), (1.92, 2.30), (0.87, 1.85)]:
        arrow(5.25, yy, 5.80, ty)

    box(8.90, 2.95, 3.65, 1.35, "Bi-Level Exact Analytical LOO", "Inner: KRR Closed-Form alpha = (K+lam I)^(-1) y\ny_LOO = y - alpha / diag((K+lam I)^(-1))\nOuter: Huber-LOO Backprop for theta\n(100% Train Data, 4.2s / target GPU)", "#FDEBD0", "#BA4A00")
    arrow(8.35, 3.00, 8.90, 3.55, "#BA4A00")
    ax.annotate("", xy=(7.1, 3.70), xytext=(10.7, 4.30), arrowprops=dict(arrowstyle="-|>", color="#BA4A00", lw=1.4, ls="--", connectionstyle="arc3,rad=0.20", mutation_scale=12))
    ax.text(8.85, 4.48, "End-to-End GPU Hyperparameter Gradients", ha="center", va="center", fontsize=8.0, color="#BA4A00", fontweight="bold")

    box(8.90, 0.80, 3.65, 1.65, "Inference & Dual Interpretability", "1. Closed-Form Potency y_hat = K_te alpha\n2. Direct Pairwise Cliff Jump Delta-pKi\n3. Target-Specific 10-Modality Weights w_v\n4. Exact Atom-Masking SAR Attribution\n   (Causal Perturbation |Delta y_hat|)", "#EBF5FB", "#1F618D")
    arrow(8.35, 2.10, 8.90, 1.65, "#1F618D")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_benchmark(df_b: pd.DataFrame, df_pair: pd.DataFrame, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    agg = df_b.groupby("model")[["rmse_all", "rmse_cliff"]].mean()
    models = [m for m in MODEL_ORDER if m in agg.index]
    y_pos = np.arange(len(models))
    h = 0.37

    ax1.barh(y_pos + h / 2, [agg.loc[m, "rmse_all"] for m in models], height=h, color=[MODEL_COLORS[m] for m in models], alpha=0.90, label="Overall RMSE")
    ax1.barh(y_pos - h / 2, [agg.loc[m, "rmse_cliff"] for m in models], height=h, color=[MODEL_COLORS[m] for m in models], alpha=0.40, hatch="//", edgecolor="#2C3E50", lw=0.5, label="Activity-Cliff RMSE")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([MODEL_LABELS[m] for m in models])
    ax1.set_xlabel("Mean RMSE Across All 30 MoleculeACE Targets (Lower is Better)")
    ax1.set_title("(a) Grand 30-Target Benchmark (16 Models, 48,714 Records)")
    ax1.set_xlim(0.55, max(agg["rmse_cliff"].max(), agg["rmse_all"].max()) + 0.06)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True)

    a_top = agg.loc["SmoothMKL_10V", "rmse_all"]
    c_top = agg.loc["SmoothMKL_10V", "rmse_cliff"]
    ax1.text(a_top + 0.007, len(models) - 1 + h / 2, f"{a_top:.4f}", va="center", fontsize=8.0, fontweight="bold", color="#C0392B")
    ax1.text(c_top + 0.007, len(models) - 1 - h / 2, f"{c_top:.4f}", va="center", fontsize=8.0, fontweight="bold", color="#922B21")

    # Panel B: STRICT Direct Pairwise Activity-Cliff Jump (Delta-pActivity) RMSE across n=29 qualifying targets!
    p_order = ["ACA_MLP", "SVR_RBF", "SVR_All10V", "KRR_Uniform_10V", "CliffMKL_10V", "CuspMKL"]
    p_labels = {
        "ACA_MLP": "ACA-MLP (Metric Loss)",
        "SVR_RBF": "SVR-RBF (ECFP4)",
        "SVR_All10V": "SVR-RBF (All 10 Views)",
        "KRR_Uniform_10V": "KRR-Uniform (All 10 Views)",
        "CliffMKL_10V": "CliffMKL-10V (Ours, p=1)",
        "CuspMKL": "CuspMKL (10V, p in (0.4,1))",
    }
    p_colors = {
        "ACA_MLP": "#E74C3C",
        "SVR_RBF": "#009E73",
        "SVR_All10V": "#1ABC9C",
        "KRR_Uniform_10V": "#2980B9",
        "CliffMKL_10V": "#C0392B",
        "CuspMKL": "#D35400",
    }
    df_p_clean = df_pair.dropna(subset=["strict_delta_rmse"])
    p_agg = df_p_clean.groupby("model")["strict_delta_rmse"].mean()
    p_se = df_p_clean.groupby("model")["strict_delta_rmse"].sem()
    yp2 = np.arange(len(p_order))
    bars = ax2.barh(
        yp2, [p_agg[m] for m in p_order], xerr=[p_se[m] for m in p_order],
        color=[p_colors[m] for m in p_order], alpha=0.90, capsize=3.5, height=0.55,
    )
    ax2.set_yticks(yp2)
    ax2.set_yticklabels([p_labels[m] for m in p_order])
    ax2.set_xlabel("Strict Pairwise Cliff-Jump $\\Delta\\mathrm{pActivity}$ RMSE ± SE (n = 29 Targets)")
    ax2.set_title("(b) Strict Pairwise $\\Delta\\mathrm{pActivity}$ Cliff Jumps (Zero Fallback)\n(526 Test Analog Pairs: $T_{\\mathrm{ECFP4}} \\geq 0.75$, $|\\Delta y| \\geq 1.0$)")
    ax2.set_xlim(1.05, p_agg.max() + 0.08)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for b, m in zip(bars, p_order):
        ax2.text(p_agg[m] + p_se[m] + 0.008, b.get_y() + b.get_height() / 2, f"{p_agg[m]:.4f}", va="center", fontsize=8.3, fontweight="bold")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_30target_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_ablation(df_ab: pd.DataFrame, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    agg = df_ab.groupby("variant")[["rmse_all", "rmse_cliff"]].mean().sort_values("rmse_all")
    order = agg.index.tolist()
    y_pos = np.arange(len(order))
    h = 0.36
    cols = []
    for v in order:
        if "Smooth p=1.0" in v:
            cols.append("#C0392B")
        elif "CuspMKL (Full" in v:
            cols.append("#D35400")
        else:
            cols.append("#5D6D7E")

    ax.barh(y_pos + h / 2, [agg.loc[v, "rmse_all"] for v in order], height=h, color=cols, alpha=0.90, label="Overall RMSE")
    ax.barh(y_pos - h / 2, [agg.loc[v, "rmse_cliff"] for v in order], height=h, color=cols, alpha=0.40, hatch="//", edgecolor="#2C3E50", lw=0.6, label="Activity-Cliff RMSE")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlabel("Mean RMSE Across All 30 MoleculeACE Targets (Lower is Better)")
    ax.set_title("30-Target Component, Kernel Roughness, and Modality Ablation (11 Configurations)")
    ax.set_xlim(agg["rmse_all"].min() - 0.02, agg["rmse_cliff"].max() + 0.03)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)

    for i, v in enumerate(order):
        ax.text(agg.loc[v, "rmse_all"] + 0.0025, i + h / 2, f"{agg.loc[v, 'rmse_all']:.4f}", va="center", fontsize=7.6)
        ax.text(agg.loc[v, "rmse_cliff"] + 0.0025, i - h / 2, f"{agg.loc[v, 'rmse_cliff']:.4f}", va="center", fontsize=7.6)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_30target_ablation.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_weights(df_w: pd.DataFrame, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.3), gridspec_kw={"width_ratios": [1.55, 1.0]})
    w_cols = [f"w_{v}" for v in VIEW_NAMES_10]
    mat = df_w.set_index("target")[w_cols]
    im = ax1.imshow(mat.values, cmap="YlGnBu", aspect="auto", vmin=0.04, vmax=max(0.24, float(mat.values.max())))
    ax1.set_xticks(np.arange(len(VIEW_NAMES_10)))
    ax1.set_xticklabels(VIEW_NAMES_10, rotation=32, ha="right")
    ax1.set_yticks(np.arange(len(mat.index)))
    ax1.set_yticklabels([t.replace("_Ki", "").replace("_EC50", "*") for t in mat.index], fontsize=7.3)
    ax1.set_title("(a) Target-Adaptive Learned 10-Modality Weights $w_v$ (All 30 Targets)")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.035, pad=0.02)
    cbar.set_label("Learned Kernel Weight $w_v$")

    means = mat.mean(axis=0).values
    stds = mat.std(axis=0).values
    order = np.argsort(means)[::-1]
    y_p = np.arange(len(VIEW_NAMES_10))
    colors = ["#C0392B" if VIEW_NAMES_10[i] in ("AtomPair", "FCFP4") else "#2980B9" for i in order]
    ax2.barh(y_p, means[order], xerr=stds[order], color=colors, alpha=0.88, capsize=3.0)
    ax2.set_yticks(y_p)
    ax2.set_yticklabels([VIEW_NAMES_10[i] for i in order])
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Learned Weight ± SD (30 Targets)")
    ax2.set_title("(b) Global 10-Modality Importance Ranking")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for idx_y, i in enumerate(order):
        ax2.text(means[i] + stds[i] + 0.004, idx_y, f"{means[i]:.3f}", va="center", fontsize=8.2, fontweight="bold")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_10view_weights.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_scaffold(df_sc: pd.DataFrame, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    models = ["ChemBERTa_Ridge", "ACA_MLP", "XGBoost", "SVR_RBF", "KRR_Uniform_10V", "SmoothMKL_10V", "CuspMKL"]
    agg = df_sc.groupby("model")[["rmse_all", "rmse_cliff"]].mean()
    y_p = np.arange(len(models))
    h = 0.36
    ax1.barh(y_p + h / 2, [agg.loc[m, "rmse_all"] for m in models], height=h, color=[MODEL_COLORS[m] for m in models], alpha=0.90, label="Scaffold Overall RMSE")
    ax1.barh(y_p - h / 2, [agg.loc[m, "rmse_cliff"] for m in models], height=h, color=[MODEL_COLORS[m] for m in models], alpha=0.42, hatch="//", edgecolor="#2C3E50", lw=0.6, label="Scaffold Cliff RMSE")
    ax1.set_yticks(y_p)
    ax1.set_yticklabels([MODEL_LABELS[m] for m in models])
    ax1.set_xlabel("Mean Bemis-Murcko Scaffold-Split RMSE (30 Targets × 3 Seeds = 90 Splits)")
    ax1.set_title("(a) 3-Seed Full 30-Target Zero-Scaffold-Overlap Generalization")
    ax1.set_xlim(0.68, max(agg["rmse_cliff"].max(), agg["rmse_all"].max()) + 0.06)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True)

    c_a, c_c = agg.loc["CuspMKL", "rmse_all"], agg.loc["CuspMKL", "rmse_cliff"]
    ax1.text(c_a + 0.008, len(models) - 1 + h / 2, f"{c_a:.4f}", va="center", fontsize=8.2, fontweight="bold", color="#D35400")
    ax1.text(c_c + 0.008, len(models) - 1 - h / 2, f"{c_c:.4f}", va="center", fontsize=8.2, fontweight="bold", color="#A04000")

    piv = df_sc.groupby(["target", "model"])["rmse_all"].mean().unstack()
    x_cusp = piv["CuspMKL"].values
    y_svr = piv["SVR_RBF"].values
    y_aca = piv["ACA_MLP"].values
    lo = min(x_cusp.min(), y_svr.min(), y_aca.min()) - 0.04
    hi = max(x_cusp.max(), y_svr.max(), y_aca.max()) + 0.04
    ax2.plot([lo, hi], [lo, hi], "k--", lw=1.2, alpha=0.65, label="Parity (Tie)")
    ax2.scatter(x_cusp, y_svr, s=44, color="#009E73", alpha=0.85, marker="o", label=f"vs. SVR-RBF (CuspMKL wins {(x_cusp < y_svr).sum()}/30)")
    ax2.scatter(x_cusp, y_aca, s=44, color="#E74C3C", alpha=0.80, marker="s", label=f"vs. ACA-MLP (CuspMKL wins {(x_cusp < y_aca).sum()}/30)")
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_xlabel("CuspMKL 3-Seed Mean Scaffold RMSE")
    ax2.set_ylabel("Baseline 3-Seed Mean Scaffold RMSE")
    ax2.set_title("(b) Per-Target 3-Seed Scaffold RMSE (All 30 Targets)\n(Points Above Diagonal = CuspMKL Wins)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.2)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig5_scaffold_30targets_3seeds.png", bbox_inches="tight")
    plt.close(fig)


def make_fig6_sar(sar_cases: list, fig_dir: Path) -> None:
    if not sar_cases:
        return
    n = len(sar_cases)
    fig = plt.figure(figsize=(13.0, 4.3 * n))
    gs = fig.add_gridspec(n, 2, width_ratios=[2.1, 1.0], wspace=0.18, hspace=0.30)

    for i, c in enumerate(sar_cases):
        t = c["target"]
        ax_img = fig.add_subplot(gs[i, 0])
        p = fig_dir / f"sar_mask_{t}.png"
        if p.exists():
            ax_img.imshow(mpimg.imread(p))
        ax_img.axis("off")
        ax_img.set_title(
            f"Case {i + 1}: {t} — True $\\Delta pK_i$ = {c['delta_true']:+.2f} "
            f"(Blue: Ref Edit; Red/Gold: Query Edit & Exact Atom-Masking Attribution)",
            fontsize=8.9,
        )

        ax_bar = fig.add_subplot(gs[i, 1])
        cfs = c["counterfactuals"]
        labels = [x["label"] for x in cfs]
        vals = [x["pred_cuspmkl"] for x in cfs]
        cols = ["#2980B9"] + (["#E67E22"] * (len(vals) - 2)) + ["#C0392B"]
        bars = ax_bar.bar(np.arange(len(labels)), vals, color=cols, alpha=0.90, width=0.55)
        ax_bar.axhline(c["y_qry_true"], color="#2C3E50", linestyle="--", lw=1.2, alpha=0.75, label=f"True Query ({c['y_qry_true']:.2f})")
        for b, v in zip(bars, vals):
            ax_bar.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax_bar.set_xticks(np.arange(len(labels)))
        ax_bar.set_xticklabels(labels, fontsize=8.4)
        ax_bar.set_ylabel("Predicted Potency (pKi)")
        ax_bar.set_ylim(0, max(vals + [c["y_ref_true"]]) + 1.3)
        ax_bar.set_title(f"10-View Perturbation Response (Max Mask $|\\Delta\\hat{{y}}|$={c['max_atom_mask_delta']:.2f})", fontsize=8.8)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
        ax_bar.legend(loc="lower right", frameon=True, fontsize=8.0)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig6_atom_masking_sar.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = Path("results_cusp")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_b = pd.read_csv(out_dir / "benchmark_30targets.csv")
    df_pair = pd.read_csv(out_dir / "strict_pairwise_30targets.csv")
    df_ab = pd.read_csv(out_dir / "ablation_30targets.csv")
    df_w = pd.read_csv(out_dir / "learned_params_30targets.csv")
    df_sc = pd.read_csv(out_dir / "scaffold_30targets_3seeds.csv")
    sar = json.loads((out_dir / "sar_counterfactuals.json").read_text(encoding="utf-8"))

    make_fig1_arch(fig_dir)
    make_fig2_benchmark(df_b, df_pair, fig_dir)
    make_fig3_ablation(df_ab, fig_dir)
    make_fig4_weights(df_w, fig_dir)
    make_fig5_scaffold(df_sc, fig_dir)
    make_fig6_sar(sar, fig_dir)
    print(f"Saved all 6 300-DPI figures to {fig_dir}")


if __name__ == "__main__":
    main()
