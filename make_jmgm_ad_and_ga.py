"""1. Compute exact 30-target Kernel-Similarity Applicability Domain (AD) stratification (OECD Principle 3).
2. Generate a dedicated Elsevier JMGM 5:2 (1500x600 px, 300 DPI) Graphical Abstract (distinct from Fig. 1).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import root_mean_squared_error

from run_cliffmkl_30targets import fit_ps_strict, load_or_extract_8views
from run_cuspmkl_30targets import build_10_psd_views, load_or_extract_extra2v


def run_ad_audit() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_lp = pd.read_csv("results_cusp/learned_params_30targets.csv").set_index("target")
    targets = df_lp.index.tolist()
    view_names = ["ECFP4", "Morgan-R2", "Morgan-R3", "MACCS", "FCFP4", "RDKFP", "AtomPair", "Torsion", "ChemBERTa-2", "Physchem"]

    rows = []
    for t in targets:
        b = load_or_extract_8views(t, None, None, device)
        fcfp4, rdkfp = load_or_extract_extra2v(t, b["smiles"])
        tr, te = b["split_train"], ~b["split_train"]
        y_tr, y_te = b["y"][tr], b["y"][te]
        ps_tr, ps_te = fit_ps_strict(b["physchem"][tr], b["physchem"][te])
        v10_tr, v10_te = build_10_psd_views(b, fcfp4, rdkfp, tr, te, ps_tr, ps_te, device)

        w = torch.tensor([df_lp.loc[t, f"w_{v}"] for v in view_names], dtype=torch.float32, device=device).view(10, 1, 1)
        g = torch.tensor([df_lp.loc[t, f"g_{v}"] for v in view_names], dtype=torch.float32, device=device).view(10, 1, 1)
        lam = float(df_lp.loc[t, "lam"])

        with torch.no_grad():
            K_tr = (w * torch.exp(-g * (1.0 - v10_tr).clamp(min=0.0))).sum(dim=0)
            K_te = (w * torch.exp(-g * (1.0 - v10_te).clamp(min=0.0))).sum(dim=0)
            ym, ys = float(y_tr.mean()), float(y_tr.std()) + 1e-6
            yt = torch.tensor((y_tr - ym) / ys, dtype=torch.float32, device=device)
            alpha = torch.linalg.solve(K_tr + lam * torch.eye(len(y_tr), device=device), yt)
            yp = (K_te @ alpha).cpu().numpy() * ys + ym
            # Natural kernel Applicability Domain score: max similarity to any training molecule in [0, 1]
            s_max = K_te.max(dim=1).values.cpu().numpy()

        q25, q50, q75 = np.percentile(s_max, [25, 50, 75])
        in_ad = s_max >= q25  # top 75% most similar (in-domain)
        out_ad = s_max < q25  # bottom 25% least similar (out-of-domain)
        hi_ad = s_max >= q75  # top 25% nearest neighbors
        rows.append({
            "target": t,
            "smax_median": float(q50),
            "rmse_top25_hiAD": float(root_mean_squared_error(y_te[hi_ad], yp[hi_ad])),
            "rmse_inAD_75": float(root_mean_squared_error(y_te[in_ad], yp[in_ad])),
            "rmse_outAD_25": float(root_mean_squared_error(y_te[out_ad], yp[out_ad])),
            "abs_err_spearman": float(pd.Series(s_max).corr(pd.Series(np.abs(y_te - yp)), method="spearman")),
        })

    df_ad = pd.DataFrame(rows)
    df_ad.to_csv("results_cusp/applicability_domain_30targets.csv", index=False)
    print("=== 30-TARGET KERNEL APPLICABILITY DOMAIN (AD) AUDIT ===")
    print(f"Top-25% High-AD RMSE:  {df_ad['rmse_top25_hiAD'].mean():.4f}")
    print(f"In-AD (Top 75%) RMSE:  {df_ad['rmse_inAD_75'].mean():.4f}")
    print(f"Out-of-AD (Bot 25%):   {df_ad['rmse_outAD_25'].mean():.4f}")
    print(f"Mean Spearman(s_max, |err|): {df_ad['abs_err_spearman'].mean():.4f} (negative = higher sim -> lower error; {(df_ad['abs_err_spearman'] < 0).sum()}/30 targets negative!)")


def make_graphical_abstract() -> None:
    """Dedicated 5:2 landscape (1500 x 600 px at 300 DPI) Graphical Abstract for Elsevier JMGM."""
    fig, ax = plt.subplots(figsize=(5.0, 2.0), dpi=300)
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    # Background subtle panel
    fig.patch.set_facecolor("#FFFFFF")

    def card(x, y, w, h, title, body, fc, ec, tc="#1A252F"):
        r = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=1.4)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=6.8, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=5.4, color="#2C3E50", linespacing=1.35)

    def arr(x1, y1, x2, y2, col="#34495E"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, mutation_scale=9))

    # Top banner
    ax.text(5.0, 3.72, "Provably PSD 10-View Analytical-LOO Kernel Learning for Activity Cliffs", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#154360")

    # Stage 1: Problem & 10 Views
    card(0.18, 0.45, 2.65, 2.90, "1. 10 PSD Chemical Views",
         "• Local Circular (4): ECFP4, Morgan r2/r3, MACCS\n"
         "• Pharmacophore/Path (2): FCFP4, RDKFP\n"
         "• 2D Through-Bond (2): AtomPair, Torsion\n"
         "• Pretrained LM (1): ChemBERTa-2 (1+cos)/2\n"
         "• Physchem (1): 22 RDKit Descriptors (RBF)",
         "#EBF5FB", "#2980B9", "#1B4F72")

    arr(2.90, 1.90, 3.32, 1.90, "#2980B9")

    # Stage 2: Schoenberg PSD Kernel + Bi-Level LOO
    card(3.38, 0.45, 2.95, 2.90, "2. CliffMKL-10V / CuspMKL",
         "Schoenberg PSD Kernel Mixture:\n"
         "K = Σ w_v exp(-γ_v (1 - S_v)^p)\n"
         "Only 21–22 Target-Adaptive Params\n"
         "Inner: Closed-Form KRR Dual α\n"
         "Outer: GPU Huber-LOO (4.2 s/target)",
         "#FDEDEC", "#C0392B", "#922B21")

    arr(6.40, 1.90, 6.82, 1.90, "#C0392B")

    # Stage 3: 30-Target Results & SAR
    card(6.88, 0.45, 2.95, 2.90, "3. 30-Target Proof & SAR",
         "• 30 MoleculeACE Targets (48,714 mols):\n"
         "  #1 Overall 0.6246 | Cliff 0.7174 | R² 0.710\n"
         "• Pairwise ΔpActivity: p_Holm = 0.044 (22/30)\n"
         "• 90 Zero-Scaffold Splits: #1 (0.7625/0.8040)\n"
         "• Built-in Kernel AD + Atom-Masking SAR",
         "#E8F8F5", "#117A65", "#0E6251")

    out_p = Path("paper_cusp/JMGM_Submission_Kit/Graphical_Abstract_JMGM.png")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved dedicated 5:2 300-DPI Graphical Abstract to {out_p}")


if __name__ == "__main__":
    run_ad_audit()
    make_graphical_abstract()
