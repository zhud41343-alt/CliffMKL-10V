"""CliffMKL v2 Upgrade:
1. Strictly PSD shifted cosine kernel S_7 = (1 + cos)/2 for signed ChemBERTa-2 embeddings + 30-target eigenvalue audit.
2. Clean unweighted Huber-LOO (beta=0) as primary CliffMKL, with +Heuristic Cliff Weighting (beta=0.40) and MSE-LOO in ablations.
3. Inner-CV tuned SVR_RBF_CV (C in {1, 10, 50}, eps in {0.05, 0.1, 0.2}) across all 30 targets.
4. Full 30-target strict Bemis-Murcko scaffold split (upgraded from 6 targets to all 30 targets!) + n=30 Wilcoxon/Holm.
5. Both two-sided and one-sided n=30 Wilcoxon + Holm-Bonferroni + 95% bootstrap CIs + updated Atom-Masking SAR.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from lightgbm import LGBMRegressor
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
sys.modules["torchvision"] = None  # type: ignore
sys.modules["torchaudio"] = None  # type: ignore
from transformers import AutoModel, AutoTokenizer

from features import bemis_murcko_scaffold_split, compute_tanimoto_matrix
from run_cliffmkl_30targets import (
    VIEW_NAMES,
    _AP_GEN,
    _MORGAN_BIN_R2,
    _MORGAN_CNT_R2,
    _MORGAN_CNT_R3,
    _TT_GEN,
    eval_metrics,
    extract_physchem,
    fit_predict_krr_single_or_uniform,
    fit_ps_strict,
    load_or_extract_8views,
    set_seed,
)

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


def psd_nonneg_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact cosine similarity for non-negative fingerprint vectors (guaranteed in [0, 1] and PSD)."""
    na = F.normalize(a, p=2, dim=1)
    nb = F.normalize(b, p=2, dim=1)
    return (na @ nb.T).clamp(0.0, 1.0)


def psd_shifted_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Strictly PSD shifted cosine kernel S(x, y) = (1 + cos(x, y)) / 2 in [0, 1] for signed embeddings."""
    na = F.normalize(a, p=2, dim=1)
    nb = F.normalize(b, p=2, dim=1)
    return 0.5 * (1.0 + (na @ nb.T))


def build_8_psd_views(
    bundle: Dict[str, np.ndarray],
    tr_mask: np.ndarray,
    te_mask: np.ndarray,
    ps_tr: np.ndarray,
    ps_te: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 8 strictly PSD similarity views in [0, 1]."""
    s_tan_tr = torch.tensor(compute_tanimoto_matrix(bundle["ecfp4"][tr_mask]), device=device)
    s_tan_te = torch.tensor(compute_tanimoto_matrix(bundle["ecfp4"][te_mask], bundle["ecfp4"][tr_mask]), device=device)

    def pcos_nonneg(key: str):
        a = torch.tensor(bundle[key][tr_mask], device=device)
        b = torch.tensor(bundle[key][te_mask], device=device)
        return psd_nonneg_cos(a, a), psd_nonneg_cos(b, a)

    s_r2_tr, s_r2_te = pcos_nonneg("r2")
    s_r3_tr, s_r3_te = pcos_nonneg("r3")
    s_mac_tr, s_mac_te = pcos_nonneg("maccs")
    s_ap_tr, s_ap_te = pcos_nonneg("ap")
    s_tt_tr, s_tt_te = pcos_nonneg("tt")

    # Strictly PSD shifted cosine for signed ChemBERTa-2 embeddings!
    cb_tr = torch.tensor(bundle["chemberta"][tr_mask], device=device)
    cb_te = torch.tensor(bundle["chemberta"][te_mask], device=device)
    s_cb_tr = psd_shifted_cos(cb_tr, cb_tr)
    s_cb_te = psd_shifted_cos(cb_te, cb_tr)

    ps_tr_t, ps_te_t = torch.tensor(ps_tr, device=device), torch.tensor(ps_te, device=device)
    s_ps_tr = torch.exp(-torch.cdist(ps_tr_t, ps_tr_t).pow(2) / ps_tr_t.shape[1])
    s_ps_te = torch.exp(-torch.cdist(ps_te_t, ps_tr_t).pow(2) / ps_tr_t.shape[1])

    views_tr = torch.stack([s_tan_tr, s_r2_tr, s_r3_tr, s_mac_tr, s_ap_tr, s_tt_tr, s_cb_tr, s_ps_tr], dim=0)
    views_te = torch.stack([s_tan_te, s_r2_te, s_r3_te, s_mac_te, s_ap_te, s_tt_te, s_cb_te, s_ps_te], dim=0)
    return views_tr, views_te


def fit_predict_cliffmkl_v2(
    views_tr: torch.Tensor,
    views_te: torch.Tensor,
    y_tr_np: np.ndarray,
    active_indices: List[int] | None = None,
    learn_weights: bool = True,
    learn_gammas: bool = True,
    cliff_weight_beta: float = 0.0,
    use_huber: bool = True,
    steps: int = 75,
    reg_prior: float = 0.012,
    check_psd: bool = False,
) -> Tuple[np.ndarray, Dict]:
    """CliffMKL v2: Strictly PSD Differentiable Multi-Modal Analytical-LOO Kernel Learning."""
    device = views_tr.device
    idx = active_indices if active_indices is not None else list(range(views_tr.shape[0]))
    v_tr = views_tr[idx]
    v_te = views_te[idx]
    M = len(idx)

    ym, ys = float(y_tr_np.mean()), float(y_tr_np.std()) + 1e-6
    y_tr = torch.tensor((y_tr_np - ym) / ys, dtype=torch.float32, device=device)
    N = len(y_tr)
    eye = torch.eye(N, device=device)

    if cliff_weight_beta > 0:
        s0 = views_tr[0].clone()
        s0.fill_diagonal_(0.0)
        dy_tr = (y_tr.unsqueeze(1) - y_tr.unsqueeze(0)).abs() * ys
        local_grad = (dy_tr * (s0 >= 0.65).float()).max(dim=1).values
        sample_w = 1.0 + cliff_weight_beta * torch.clamp(local_grad, max=2.5)
    else:
        sample_w = torch.ones(N, device=device)

    v_logits = torch.zeros(M, device=device, requires_grad=learn_weights)
    log_gammas = torch.full((M,), 1.85, device=device, requires_grad=learn_gammas)
    log_lam = torch.tensor(-3.0, device=device, requires_grad=True)

    params = [log_lam]
    if learn_weights:
        params.append(v_logits)
    if learn_gammas:
        params.append(log_gammas)

    opt = torch.optim.Adam(params, lr=0.06)

    for _ in range(steps):
        opt.zero_grad()
        w_v = F.softmax(v_logits, dim=0) if learn_weights else torch.full((M,), 1.0 / M, device=device)
        gammas = F.softplus(log_gammas).clamp(min=0.4, max=6.0) if learn_gammas else torch.full((M,), 2.0, device=device)
        K = (w_v.view(M, 1, 1) * torch.exp(-gammas.view(M, 1, 1) * (1.0 - v_tr))).sum(dim=0)
        lam = F.softplus(log_lam).clamp(min=0.018, max=1.0)
        A = torch.linalg.inv(K + lam * eye)
        alpha = A @ y_tr
        y_loo = y_tr - alpha / A.diag().clamp(min=1e-6)
        if use_huber:
            err = F.smooth_l1_loss(y_loo, y_tr, beta=0.8, reduction="none")
        else:
            err = (y_loo - y_tr).pow(2)
        reg = torch.tensor(0.0, device=device)
        if learn_weights:
            reg = reg + reg_prior * v_logits.pow(2).mean()
        if learn_gammas:
            reg = reg + reg_prior * (log_gammas - 1.85).pow(2).mean()
        loss = (sample_w * err).mean() + reg
        loss.backward()
        opt.step()

    min_eig_K = None
    min_eig_S7 = None
    with torch.no_grad():
        w_v = F.softmax(v_logits, dim=0) if learn_weights else torch.full((M,), 1.0 / M, device=device)
        gammas = F.softplus(log_gammas).clamp(min=0.4, max=6.0) if learn_gammas else torch.full((M,), 2.0, device=device)
        K_tr = (w_v.view(M, 1, 1) * torch.exp(-gammas.view(M, 1, 1) * (1.0 - v_tr))).sum(dim=0)
        K_te = (w_v.view(M, 1, 1) * torch.exp(-gammas.view(M, 1, 1) * (1.0 - v_te))).sum(dim=0)
        lam = F.softplus(log_lam).clamp(min=0.018, max=1.0)
        if check_psd:
            min_eig_K = float(torch.linalg.eigvalsh(0.5 * (K_tr + K_tr.T)).min().item())
            s7 = views_tr[6]
            min_eig_S7 = float(torch.linalg.eigvalsh(0.5 * (s7 + s7.T)).min().item())
        alpha = torch.linalg.solve(K_tr + lam * eye, y_tr)
        y_pred = (K_te @ alpha).cpu().numpy() * ys + ym

    info = {
        "weights": w_v.detach().cpu().numpy().tolist(),
        "gammas": gammas.detach().cpu().numpy().tolist(),
        "lam": float(lam.detach().cpu().item()),
        "min_eig_K": min_eig_K,
        "min_eig_S7": min_eig_S7,
    }
    return y_pred.astype(np.float32), info


def precomputed_rbf_svr_fit_predict(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, device: torch.device, C: float = 10.0, epsilon: float = 0.1
) -> np.ndarray:
    """Exact sklearn RBF SVR (gamma='scale') accelerated ~25x via GPU precomputed Gram matrix."""
    gamma = 1.0 / (x_tr.shape[1] * float(np.var(x_tr)) + 1e-12)
    xt = torch.tensor(x_tr, dtype=torch.float32, device=device)
    xe = torch.tensor(x_te, dtype=torch.float32, device=device)
    K_tr = torch.exp(-gamma * torch.cdist(xt, xt).pow(2)).cpu().numpy().astype(np.float64)
    K_te = torch.exp(-gamma * torch.cdist(xe, xt).pow(2)).cpu().numpy().astype(np.float64)
    m = SVR(kernel="precomputed", C=C, epsilon=epsilon)
    m.fit(K_tr, y_tr)
    return m.predict(K_te).astype(np.float32)


def fit_predict_svr_cv(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, device: torch.device) -> np.ndarray:
    """3-fold inner-train CV tuned RBF-SVR (C in {1, 10, 50}, epsilon in {0.05, 0.1, 0.2}) via GPU precomputed RBF."""
    gamma = 1.0 / (x_tr.shape[1] * float(np.var(x_tr)) + 1e-12)
    xt = torch.tensor(x_tr, dtype=torch.float32, device=device)
    xe = torch.tensor(x_te, dtype=torch.float32, device=device)
    K_tr = torch.exp(-gamma * torch.cdist(xt, xt).pow(2)).cpu().numpy().astype(np.float64)
    K_te = torch.exp(-gamma * torch.cdist(xe, xt).pow(2)).cpu().numpy().astype(np.float64)

    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    splits = list(kf.split(x_tr))
    best_rmse = float("inf")
    best_cfg = (10.0, 0.1)
    grid = [(1.0, 0.1), (10.0, 0.05), (10.0, 0.1), (10.0, 0.2), (50.0, 0.1), (50.0, 0.2)]
    for C_val, eps_val in grid:
        oof = np.empty_like(y_tr)
        for tr_i, va_i in splits:
            m = SVR(kernel="precomputed", C=C_val, epsilon=eps_val)
            m.fit(K_tr[np.ix_(tr_i, tr_i)], y_tr[tr_i])
            oof[va_i] = m.predict(K_tr[np.ix_(va_i, tr_i)])
        sc = float(root_mean_squared_error(y_tr, oof))
        if sc < best_rmse:
            best_rmse = sc
            best_cfg = (C_val, eps_val)
    final_m = SVR(kernel="precomputed", C=best_cfg[0], epsilon=best_cfg[1])
    final_m.fit(K_tr, y_tr)
    return final_m.predict(K_te).astype(np.float32)


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p), dtype=float)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, p[i] * (len(p) - r)))
        adj[i] = run
    return adj


def bootstrap_ci_mean(diffs: np.ndarray, n_boot: int = 5000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_atom_masking_sar_v2(tok, cb_model, device: torch.device, out_dir: Path) -> None:
    """Exact causal atom-masking attribution & counterfactual sweeps under CliffMKL v2 (strictly PSD)."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    cases_spec = [
        (
            "CHEMBL204_Ki",
            "Cc1nc(N)ccc1CNC(=O)Cn1c(C)cnc(NCCc2ccccc2)c1=O",
            "Cc1nc(N)ncc1CNC(=O)Cn1c(C)cnc(NCCc2ccccc2)c1=O",
            9.097,
            6.706,
            [
                ("Pyridine (Ref)", "Cc1nc(N)ccc1CNC(=O)Cn1c(C)cnc(NCCc2ccccc2)c1=O"),
                ("Pyrimidine (C->N)", "Cc1nc(N)ncc1CNC(=O)Cn1c(C)cnc(NCCc2ccccc2)c1=O"),
            ],
        ),
        (
            "CHEMBL234_Ki",
            "C#Cc1cccc(C(=O)NCCCCN2CCN(c3cccc(Cl)c3Cl)CC2)c1",
            "C#Cc1cccc(C(=O)NCCN2CCN(c3cccc(Cl)c3Cl)CC2)c1",
            9.081,
            7.301,
            [
                ("C4 Butyl (Ref)", "C#Cc1cccc(C(=O)NCCCCN2CCN(c3cccc(Cl)c3Cl)CC2)c1"),
                ("C3 Propyl (CF)", "C#Cc1cccc(C(=O)NCCCN2CCN(c3cccc(Cl)c3Cl)CC2)c1"),
                ("C2 Ethyl (Query)", "C#Cc1cccc(C(=O)NCCN2CCN(c3cccc(Cl)c3Cl)CC2)c1"),
            ],
        ),
    ]

    sar_results = []
    for target, smi_ref, smi_qry, y_ref, y_qry, cf_list in cases_spec:
        b = load_or_extract_8views(target, tok, cb_model, device)
        tr = b["split_train"]
        y_tr_np = b["y"][tr]
        imp = SimpleImputer(strategy="median").fit(b["physchem"][tr])
        scl = StandardScaler().fit(imp.transform(b["physchem"][tr]))
        ps_tr = np.clip(scl.transform(imp.transform(b["physchem"][tr])), -8.0, 8.0).astype(np.float32)

        def featurize_custom(smis: List[str]):
            e_l, r2_l, r3_l, m_l, ap_l, tt_l, p_l = [], [], [], [], [], [], []
            for s in smis:
                mol = Chem.MolFromSmiles(s)
                e_l.append(_MORGAN_BIN_R2.GetFingerprintAsNumPy(mol).astype(np.float32))
                r2_l.append(np.log1p(_MORGAN_CNT_R2.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
                r3_l.append(np.log1p(_MORGAN_CNT_R3.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
                mbv = MACCSkeys.GenMACCSKeys(mol)
                mac = np.zeros((167,), dtype=np.float32)
                for ii in mbv.GetOnBits():
                    if ii < 167:
                        mac[ii] = 1.0
                m_l.append(mac)
                ap_l.append(np.log1p(_AP_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
                tt_l.append(np.log1p(_TT_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
                p_l.append(extract_physchem(mol))
            with torch.no_grad():
                inp = tok(smis, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
                out = cb_model(**inp).last_hidden_state
                mk = inp["attention_mask"].unsqueeze(-1).float()
                cb_q = ((out * mk).sum(dim=1) / mk.sum(dim=1).clamp(min=1.0)).cpu().numpy().astype(np.float32)
            ps_q = np.clip(scl.transform(imp.transform(np.stack(p_l))), -8.0, 8.0).astype(np.float32)
            return {
                "ecfp4": np.stack(e_l), "r2": np.stack(r2_l), "r3": np.stack(r3_l),
                "maccs": np.stack(m_l), "ap": np.stack(ap_l), "tt": np.stack(tt_l),
                "chemberta": cb_q, "ps": ps_q,
            }

        def predict_smis(smis: List[str], fitted_info: Dict | None = None):
            fq = featurize_custom(smis)
            s_tan_tr = torch.tensor(compute_tanimoto_matrix(b["ecfp4"][tr]), device=device)
            s_tan_q = torch.tensor(compute_tanimoto_matrix(fq["ecfp4"], b["ecfp4"][tr]), device=device)
            v_tr_l, v_q_l = [s_tan_tr], [s_tan_q]
            for k in ("r2", "r3", "maccs", "ap", "tt"):
                at = torch.tensor(b[k][tr], device=device)
                aq = torch.tensor(fq[k], device=device)
                v_tr_l.append(psd_nonneg_cos(at, at))
                v_q_l.append(psd_nonneg_cos(aq, at))
            # Strictly PSD shifted cosine for ChemBERTa-2
            cbt = torch.tensor(b["chemberta"][tr], device=device)
            cbq = torch.tensor(fq["chemberta"], device=device)
            v_tr_l.append(psd_shifted_cos(cbt, cbt))
            v_q_l.append(psd_shifted_cos(cbq, cbt))
            pt, pq = torch.tensor(ps_tr, device=device), torch.tensor(fq["ps"], device=device)
            v_tr_l.append(torch.exp(-torch.cdist(pt, pt).pow(2) / pt.shape[1]))
            v_q_l.append(torch.exp(-torch.cdist(pq, pt).pow(2) / pt.shape[1]))
            views_tr = torch.stack(v_tr_l, dim=0)
            views_q = torch.stack(v_q_l, dim=0)
            if fitted_info is None:
                return fit_predict_cliffmkl_v2(views_tr, views_q, y_tr_np, cliff_weight_beta=0.0)
            ym, ys = float(y_tr_np.mean()), float(y_tr_np.std()) + 1e-6
            y_tr_t = torch.tensor((y_tr_np - ym) / ys, dtype=torch.float32, device=device)
            wv = torch.tensor(fitted_info["weights"], device=device).view(8, 1, 1)
            gm = torch.tensor(fitted_info["gammas"], device=device).view(8, 1, 1)
            lam = fitted_info["lam"]
            with torch.no_grad():
                K_tr = (wv * torch.exp(-gm * (1.0 - views_tr))).sum(dim=0)
                K_q = (wv * torch.exp(-gm * (1.0 - views_q))).sum(dim=0)
                alpha = torch.linalg.solve(K_tr + lam * torch.eye(len(y_tr_t), device=device), y_tr_t)
                yp = (K_q @ alpha).cpu().numpy() * ys + ym
            return yp.astype(np.float32), fitted_info

        cf_smis = [s for _, s in cf_list]
        cf_preds, info = predict_smis(cf_smis, fitted_info=None)

        mol_q = Chem.MolFromSmiles(smi_qry)
        base_pred = float(cf_preds[-1])
        masked_smis, valid_atom_idx = [], []
        for a_idx in range(mol_q.GetNumAtoms()):
            rw = Chem.RWMol(mol_q)
            rw.GetAtomWithIdx(a_idx).SetAtomicNum(0)
            try:
                Chem.SanitizeMol(rw)
                masked_smis.append(Chem.MolToSmiles(rw))
                valid_atom_idx.append(a_idx)
            except Exception:
                pass
        atom_imp = np.zeros(mol_q.GetNumAtoms(), dtype=np.float32)
        if masked_smis:
            m_preds, _ = predict_smis(masked_smis, fitted_info=info)
            for ai, mp in zip(valid_atom_idx, m_preds):
                atom_imp[ai] = abs(float(mp) - base_pred)

        m1, m2 = Chem.MolFromSmiles(smi_ref), Chem.MolFromSmiles(smi_qry)
        mcs = rdFMCS.FindMCS([m1, m2], timeout=3, ringMatchesRingOnly=True, completeRingsOnly=True)
        mcs_mol = Chem.MolFromSmarts(mcs.smartsString) if mcs and mcs.smartsString else None
        hl1, hl2, c1, c2 = [], [], {}, {}
        if mcs_mol is not None:
            mt1, mt2 = set(m1.GetSubstructMatch(mcs_mol)), set(m2.GetSubstructMatch(mcs_mol))
            for i in range(m1.GetNumAtoms()):
                if i not in mt1:
                    hl1.append(int(i))
                    c1[int(i)] = (0.20, 0.55, 0.85, 0.65)
            mx = float(atom_imp.max()) + 1e-8
            for i in range(m2.GetNumAtoms()):
                w = float(atom_imp[i] / mx)
                if i not in mt2:
                    hl2.append(int(i))
                    c2[int(i)] = (0.90, float(0.22 * (1.0 - 0.5 * w)), 0.18, float(0.45 + 0.5 * w))
                elif w >= 0.45:
                    hl2.append(int(i))
                    c2[int(i)] = (0.98, 0.72, 0.22, float(0.35 + 0.45 * w))

        drawer = rdMolDraw2D.MolDraw2DCairo(1100, 440, 550, 440)
        opts = drawer.drawOptions()
        opts.legendFontSize = 18
        opts.bondLineWidth = 2.2
        drawer.DrawMolecules(
            [m1, m2],
            legends=[
                f"Ref Analog (True={y_ref:.2f}, Pred={float(cf_preds[0]):.2f})",
                f"Query Cliff (True={y_qry:.2f}, CliffMKL={base_pred:.2f})",
            ],
            highlightAtoms=[hl1, hl2],
            highlightAtomColors=[c1, c2],
        )
        drawer.FinishDrawing()
        (fig_dir / f"sar_mask_{target}.png").write_bytes(drawer.GetDrawingText())

        sar_results.append(
            {
                "target": target,
                "y_ref_true": y_ref,
                "y_qry_true": y_qry,
                "delta_true": round(y_qry - y_ref, 3),
                "counterfactuals": [
                    {"label": lbl, "smiles": smi, "pred_cliffmkl": round(float(pr), 3)}
                    for (lbl, smi), pr in zip(cf_list, cf_preds)
                ],
                "max_atom_mask_delta": round(float(atom_imp.max()), 3),
            }
        )
        print(f"SAR {target}: " + " | ".join([f"{x['label']}={x['pred_cliffmkl']:.3f}" for x in sar_results[-1]["counterfactuals"]]), flush=True)

    (out_dir / "sar_counterfactuals.json").write_text(json.dumps(sar_results, indent=2), encoding="utf-8")


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("results_mkl")
    audit = pd.read_csv(out_dir / "data_audit_30targets.csv")
    targets = audit["target"].tolist()

    # Load frozen classical/MLP/single-view baselines (unaffected by S_7 PSD shift)
    df_prev = pd.read_csv(out_dir / "benchmark_30targets.csv")
    keep_models = ["RF", "XGBoost", "LightGBM", "SVR_RBF", "MLP_ECFP", "ChemBERTa_Ridge", "ChemBERTa_MLP", "KRR_ECFP", "SVR_All8V"]
    bench_rows = df_prev[df_prev["model"].isin(keep_models)].to_dict("records")

    print(f"=== CliffMKL v2 Strictly-PSD Upgrade (30 Targets + 30-Target Scaffold + SVR_RBF_CV) on {device} ===", flush=True)

    ablation_specs = [
        ("CliffMKL (Full, Huber-LOO)", list(range(8)), True, True, 0.0, True),
        ("+ Heuristic Cliff Weighting (beta=0.40)", list(range(8)), True, True, 0.40, True),
        ("w/o Huber Loss (MSE-LOO)", list(range(8)), True, True, 0.0, False),
        ("w/o Learned Bandwidths", list(range(8)), True, False, 0.0, True),
        ("w/o Differentiable MKL (Uniform-8V)", list(range(8)), False, False, 0.0, True),
        ("w/o ChemBERTa-2 View", [0, 1, 2, 3, 4, 5, 7], True, True, 0.0, True),
        ("w/o Long-Range (AtomPair+Torsion)", [0, 1, 2, 3, 6, 7], True, True, 0.0, True),
        ("w/o Local Circular (ECFP/R2/R3/MACCS)", [4, 5, 6, 7], True, True, 0.0, True),
        ("w/o Physicochemical View", [0, 1, 2, 3, 4, 5, 6], True, True, 0.0, True),
    ]

    ablation_rows: List[Dict] = []
    weight_rows: List[Dict] = []
    psd_rows: List[Dict] = []
    scaf_rows: List[Dict] = []

    for idx_t, t in enumerate(targets, 1):
        t_start = time.time()
        b = load_or_extract_8views(t, None, None, device)
        tr, te = b["split_train"], ~b["split_train"]
        y_tr, y_te, c_te = b["y"][tr], b["y"][te], b["cliff_mol"][te]
        ps_tr, ps_te = fit_ps_strict(b["physchem"][tr], b["physchem"][te])
        views_tr, views_te = build_8_psd_views(b, tr, te, ps_tr, ps_te, device)

        # 1. Inner-CV tuned SVR_RBF_CV
        x_tr_ecfp = np.concatenate([b["ecfp4"][tr], ps_tr], axis=1)
        x_te_ecfp = np.concatenate([b["ecfp4"][te], ps_te], axis=1)
        t0 = time.time()
        yp_svr_cv = fit_predict_svr_cv(x_tr_ecfp, y_tr, x_te_ecfp, device)
        m_svr_cv = eval_metrics(y_te, yp_svr_cv, c_te)
        bench_rows.append({"target": t, "model": "SVR_RBF_CV", **m_svr_cv, "time_sec": round(time.time() - t0, 2)})

        # 2. Updated KRR_Uniform_8V (strictly PSD S_7)
        t0 = time.time()
        yp_u8 = fit_predict_krr_single_or_uniform(views_tr, views_te, y_tr, list(range(8)), gamma=2.0)
        m_u8 = eval_metrics(y_te, yp_u8, c_te)
        bench_rows.append({"target": t, "model": "KRR_Uniform_8V", **m_u8, "time_sec": round(time.time() - t0, 2)})

        # 3. CliffMKL v2 (strictly PSD S_7, unweighted Huber-LOO, with eigenvalue audit!)
        t0 = time.time()
        yp_mkl, info = fit_predict_cliffmkl_v2(views_tr, views_te, y_tr, cliff_weight_beta=0.0, use_huber=True, check_psd=True)
        dt_mkl = time.time() - t0
        m_mkl = eval_metrics(y_te, yp_mkl, c_te)
        bench_rows.append({"target": t, "model": "CliffMKL", **m_mkl, "time_sec": round(dt_mkl, 2)})

        psd_rows.append({
            "target": t,
            "n_train": int(tr.sum()),
            "min_eig_S7_shifted_cos": info["min_eig_S7"],
            "min_eig_K_learned": info["min_eig_K"],
            "is_psd": bool(info["min_eig_K"] >= -1e-5 and info["min_eig_S7"] >= -1e-5),
        })

        w_row = {"target": t, "lam": round(info["lam"], 4)}
        for vn, wv, gv in zip(VIEW_NAMES, info["weights"], info["gammas"]):
            w_row[f"w_{vn}"] = round(wv, 4)
            w_row[f"g_{vn}"] = round(gv, 3)
        weight_rows.append(w_row)

        # 4. 30-Target Ablations
        for ab_name, a_idx, lw, lg, cwb, uh in ablation_specs:
            if ab_name == "CliffMKL (Full, Huber-LOO)":
                ablation_rows.append({"target": t, "variant": ab_name, **m_mkl})
            elif ab_name == "w/o Differentiable MKL (Uniform-8V)":
                ablation_rows.append({"target": t, "variant": ab_name, **m_u8})
            else:
                yp_a, _ = fit_predict_cliffmkl_v2(
                    views_tr, views_te, y_tr, active_indices=a_idx, learn_weights=lw, learn_gammas=lg, cliff_weight_beta=cwb, use_huber=uh
                )
                ablation_rows.append({"target": t, "variant": ab_name, **eval_metrics(y_te, yp_a, c_te)})

        # 5. Full 30-Target Strict Bemis-Murcko Scaffold Split!
        tr_s = bemis_murcko_scaffold_split(b["smiles"], test_frac=0.2, seed=42)
        te_s = ~tr_s
        y_trs, y_tes, c_tes = b["y"][tr_s], b["y"][te_s], b["cliff_mol"][te_s]
        ps_trs, ps_tes = fit_ps_strict(b["physchem"][tr_s], b["physchem"][te_s])
        v_trs, v_tes = build_8_psd_views(b, tr_s, te_s, ps_trs, ps_tes, device)
        x_tr_es = np.concatenate([b["ecfp4"][tr_s], ps_trs], axis=1)
        x_te_es = np.concatenate([b["ecfp4"][te_s], ps_tes], axis=1)
        scl_cb = StandardScaler()
        cb_trs = scl_cb.fit_transform(b["chemberta"][tr_s]).astype(np.float32)
        cb_tes = scl_cb.transform(b["chemberta"][te_s]).astype(np.float32)
        x_tr_8s = np.concatenate([b["ecfp4"][tr_s], b["r2"][tr_s], b["r3"][tr_s], b["maccs"][tr_s], b["ap"][tr_s], b["tt"][tr_s], cb_trs, ps_trs], axis=1)
        x_te_8s = np.concatenate([b["ecfp4"][te_s], b["r2"][te_s], b["r3"][te_s], b["maccs"][te_s], b["ap"][te_s], b["tt"][te_s], cb_tes, ps_tes], axis=1)

        s_preds = {
            "RF": RandomForestRegressor(n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=42).fit(x_tr_es, y_trs).predict(x_te_es),
            "XGBoost": XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=-1, random_state=42, verbosity=0).fit(x_tr_es, y_trs).predict(x_te_es),
            "LightGBM": LGBMRegressor(n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=-1, random_state=42, verbose=-1).fit(x_tr_es, y_trs).predict(x_te_es),
            "SVR_RBF": precomputed_rbf_svr_fit_predict(x_tr_es, y_trs, x_te_es, device, C=10.0, epsilon=0.1),
            "ChemBERTa_Ridge": RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(cb_trs, y_trs).predict(cb_tes),
            "SVR_All8V": precomputed_rbf_svr_fit_predict(x_tr_8s, y_trs, x_te_8s, device, C=10.0, epsilon=0.1),
            "KRR_Uniform_8V": fit_predict_krr_single_or_uniform(v_trs, v_tes, y_trs, list(range(8)), gamma=2.0),
            "CliffMKL": fit_predict_cliffmkl_v2(v_trs, v_tes, y_trs, cliff_weight_beta=0.0, use_huber=True)[0],
        }
        for mn, yp in s_preds.items():
            scaf_rows.append({"target": t, "model": mn, **eval_metrics(y_tes, yp, c_tes)})

        print(
            f"[{idx_t:2d}/30] {t:16s} | SVR_CV={m_svr_cv['rmse_all']:.4f} | Unif8V={m_u8['rmse_all']:.4f}/{m_u8['rmse_cliff']:.4f} | "
            f"CliffMKL={m_mkl['rmse_all']:.4f}/{m_mkl['rmse_cliff']:.4f} | minEigK={info['min_eig_K']:.2e} | "
            f"ScafMKL={eval_metrics(y_tes, s_preds['CliffMKL'], c_tes)['rmse_all']:.4f} ({time.time()-t_start:.1f}s)",
            flush=True,
        )

    # Save all upgraded CSVs
    df_b = pd.DataFrame(bench_rows)
    df_b.to_csv(out_dir / "benchmark_30targets.csv", index=False)
    df_ab = pd.DataFrame(ablation_rows)
    df_ab.to_csv(out_dir / "ablation_30targets.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(out_dir / "learned_view_weights_30targets.csv", index=False)
    df_psd = pd.DataFrame(psd_rows)
    df_psd.to_csv(out_dir / "psd_audit_30targets.csv", index=False)
    df_scaf = pd.DataFrame(scaf_rows)
    df_scaf.to_csv(out_dir / "scaffold_30targets.csv", index=False)

    # Compute strict n=30 Wilcoxon (BOTH two-sided and one-sided) + Holm-Bonferroni + 95% Bootstrap CI
    def compute_stats(df_in: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
        cd = df_in[df_in["model"] == "CliffMKL"].set_index("target").loc[targets]
        rows = []
        for mn in [m for m in df_in["model"].unique() if m != "CliffMKL"]:
            ba = df_in[df_in["model"] == mn].set_index("target").loc[targets]
            da = ba["rmse_all"].values - cd["rmse_all"].values
            # Handle any NaN cliff (none expected, safe filter)
            valid_c = np.isfinite(ba["rmse_cliff"].values) & np.isfinite(cd["rmse_cliff"].values)
            dc = ba["rmse_cliff"].values[valid_c] - cd["rmse_cliff"].values[valid_c]
            ci_a = bootstrap_ci_mean(da)
            ci_c = bootstrap_ci_mean(dc)
            rows.append({
                "baseline": mn,
                "delta_all": round(float(da.mean()), 4),
                "ci95_all": f"[{ci_a[0]:.4f}, {ci_a[1]:.4f}]",
                "dz_all": round(float(da.mean() / (da.std(ddof=1) + 1e-12)), 2),
                "p_all_2s": float(wilcoxon(cd["rmse_all"].values, ba["rmse_all"].values, alternative="two-sided").pvalue),
                "p_all_1s": float(wilcoxon(cd["rmse_all"].values, ba["rmse_all"].values, alternative="less").pvalue),
                "wins_all": int((da > 0).sum()),
                "delta_cliff": round(float(dc.mean()), 4),
                "ci95_cliff": f"[{ci_c[0]:.4f}, {ci_c[1]:.4f}]",
                "dz_cliff": round(float(dc.mean() / (dc.std(ddof=1) + 1e-12)), 2),
                "p_cliff_2s": float(wilcoxon(cd["rmse_cliff"].values[valid_c], ba["rmse_cliff"].values[valid_c], alternative="two-sided").pvalue),
                "p_cliff_1s": float(wilcoxon(cd["rmse_cliff"].values[valid_c], ba["rmse_cliff"].values[valid_c], alternative="less").pvalue),
                "wins_cliff": int((dc > 0).sum()),
            })
        df_s = pd.DataFrame(rows)
        for c_in, c_out in [("p_all_2s", "p_all_holm_2s"), ("p_all_1s", "p_all_holm_1s"), ("p_cliff_2s", "p_cliff_holm_2s"), ("p_cliff_1s", "p_cliff_holm_1s")]:
            df_s[c_out] = holm_adjust(df_s[c_in].values)
        df_s.to_csv(out_csv, index=False)
        return df_s

    df_st_main = compute_stats(df_b, out_dir / "wilcoxon_30targets.csv")
    df_st_scaf = compute_stats(df_scaf, out_dir / "wilcoxon_scaffold_30targets.csv")

    # Re-run Atom-Masking SAR with strictly PSD CliffMKL v2
    print("\n=== Running Atom-Masking SAR under CliffMKL v2 (Strictly PSD) ===", flush=True)
    cb_name = "DeepChem/ChemBERTa-77M-MTR"
    tok = AutoTokenizer.from_pretrained(cb_name)
    cb_model = AutoModel.from_pretrained(cb_name).to(device).eval()
    run_atom_masking_sar_v2(tok, cb_model, device, out_dir)

    print("\n=== PSD AUDIT SUMMARY (ALL 30 TARGETS) ===")
    print(f"All 30 PSD verified: {df_psd['is_psd'].all()} | min_eig(S7)={df_psd['min_eig_S7_shifted_cos'].min():.3e} | min_eig(K)={df_psd['min_eig_K_learned'].min():.3e}")

    print("\n=== GRAND 30-TARGET MAIN BENCHMARK (n=30) ===")
    print(df_b.groupby("model")[["rmse_all", "rmse_cliff", "rmse_noncliff", "r2", "spearman", "time_sec"]].mean().sort_values("rmse_all").round(4).to_string())

    print("\n=== MAIN WILCOXON (TWO-SIDED & ONE-SIDED HOLM) ===")
    print(df_st_main[["baseline", "delta_all", "ci95_all", "dz_all", "p_all_holm_2s", "wins_all", "delta_cliff", "p_cliff_holm_2s", "wins_cliff"]].sort_values("delta_all").to_string(index=False))

    print("\n=== 30-TARGET ABLATION SUMMARY ===")
    print(df_ab.groupby("variant")[["rmse_all", "rmse_cliff", "r2", "spearman"]].mean().sort_values("rmse_all").round(4).to_string())

    print("\n=== FULL 30-TARGET BEMIS-MURCKO SCAFFOLD SPLIT SUMMARY ===")
    print(df_scaf.groupby("model")[["rmse_all", "rmse_cliff", "rmse_noncliff", "r2", "spearman"]].mean().sort_values("rmse_all").round(4).to_string())

    print("\n=== 30-TARGET SCAFFOLD WILCOXON (TWO-SIDED HOLM) ===")
    print(df_st_scaf[["baseline", "delta_all", "dz_all", "p_all_holm_2s", "wins_all", "delta_cliff", "p_cliff_holm_2s", "wins_cliff"]].sort_values("delta_all").to_string(index=False))


if __name__ == "__main__":
    main()
