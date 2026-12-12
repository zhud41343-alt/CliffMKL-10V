"""Full 30-target MoleculeACE benchmark, 30-target ablations, 6-target scaffold split, and atom-masking SAR for CliffMKL."""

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
import torch.nn as nn
import torch.nn.functional as F
from lightgbm import LGBMRegressor
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, QED, rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
sys.modules["torchvision"] = None  # type: ignore
sys.modules["torchaudio"] = None  # type: ignore
from transformers import AutoModel, AutoTokenizer

from features import bemis_murcko_scaffold_split, compute_tanimoto_matrix

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

VIEW_NAMES = ["ECFP4", "Morgan-R2", "Morgan-R3", "MACCS", "AtomPair", "Torsion", "ChemBERTa-2", "Physchem"]

_MORGAN_BIN_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_MORGAN_CNT_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_MORGAN_CNT_R3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
_AP_GEN = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
_TT_GEN = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_physchem(mol: Chem.Mol) -> np.ndarray:
    vals = [
        Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol), Descriptors.NumRotatableBonds(mol),
        Descriptors.FractionCSP3(mol), float(mol.GetNumHeavyAtoms()), Descriptors.RingCount(mol),
        Descriptors.NumAromaticRings(mol), Descriptors.NumAliphaticRings(mol), Descriptors.NumSaturatedRings(mol),
        Descriptors.NumHeteroatoms(mol), Descriptors.LabuteASA(mol), Descriptors.BertzCT(mol),
        Descriptors.BalabanJ(mol), Descriptors.HallKierAlpha(mol), Descriptors.Kappa1(mol),
        Descriptors.Kappa2(mol), Descriptors.MolMR(mol), QED.qed(mol), Descriptors.MaxAbsPartialCharge(mol),
    ]
    arr = np.asarray(vals, dtype=np.float32)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def load_or_extract_8views(
    target: str,
    tok,
    cb_model,
    device: torch.device,
    data_dir: Path = Path("data"),
    cache_dir: Path = Path("data/cache_8v"),
) -> Dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / f"{target}_8v.npz"
    if cp.exists():
        d = np.load(cp, allow_pickle=True)
        return {k: d[k] for k in d.files}

    df = pd.read_csv(data_dir / f"{target}.csv")
    y_col = "y [pEC50/pKi]" if "y [pEC50/pKi]" in df.columns else "y"

    smis, ys, cliffs, trs = [], [], [], []
    ecfp4_l, r2_l, r3_l, mac_l, ap_l, tt_l, ps_l = [], [], [], [], [], [], []

    for _, row in df.iterrows():
        smi = str(row["smiles"])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        smis.append(smi)
        ys.append(float(row[y_col]))
        cliffs.append(int(row["cliff_mol"]))
        trs.append(str(row["split"]).strip().lower() == "train")

        ecfp4_l.append(_MORGAN_BIN_R2.GetFingerprintAsNumPy(mol).astype(np.float32))
        r2_l.append(np.log1p(_MORGAN_CNT_R2.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
        r3_l.append(np.log1p(_MORGAN_CNT_R3.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
        mbv = MACCSkeys.GenMACCSKeys(mol)
        mac = np.zeros((167,), dtype=np.float32)
        for idx in mbv.GetOnBits():
            if idx < 167:
                mac[idx] = 1.0
        mac_l.append(mac)
        ap_l.append(np.log1p(_AP_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
        tt_l.append(np.log1p(_TT_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
        ps_l.append(extract_physchem(mol))

    embs = []
    with torch.no_grad():
        for i in range(0, len(smis), 128):
            inp = tok(smis[i : i + 128], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            out = cb_model(**inp).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1).float()
            embs.append(((out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).cpu().numpy().astype(np.float32))
    cb_arr = np.concatenate(embs, axis=0)

    bundle = {
        "smiles": np.asarray(smis, dtype=object),
        "y": np.asarray(ys, dtype=np.float32),
        "cliff_mol": np.asarray(cliffs, dtype=np.int64),
        "split_train": np.asarray(trs, dtype=bool),
        "ecfp4": np.stack(ecfp4_l),
        "r2": np.stack(r2_l),
        "r3": np.stack(r3_l),
        "maccs": np.stack(mac_l),
        "ap": np.stack(ap_l),
        "tt": np.stack(tt_l),
        "chemberta": cb_arr,
        "physchem": np.stack(ps_l),
    }
    np.savez_compressed(cp, **bundle)
    return bundle


def fit_ps_strict(ps_tr: np.ndarray, ps_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    tr = np.clip(scl.fit_transform(imp.fit_transform(ps_tr)), -8.0, 8.0).astype(np.float32)
    te = np.clip(scl.transform(imp.transform(ps_te)), -8.0, 8.0).astype(np.float32)
    return tr, te


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, cliff_mask: np.ndarray) -> Dict[str, float]:
    c_idx = cliff_mask == 1
    nc_idx = cliff_mask == 0
    return {
        "rmse_all": float(root_mean_squared_error(y_true, y_pred)),
        "rmse_cliff": float(root_mean_squared_error(y_true[c_idx], y_pred[c_idx])) if c_idx.any() else float("nan"),
        "rmse_noncliff": float(root_mean_squared_error(y_true[nc_idx], y_pred[nc_idx])) if nc_idx.any() else float("nan"),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
    }


def cos_sim_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (F.normalize(a, p=2, dim=1) @ F.normalize(b, p=2, dim=1).T).clamp(0.0, 1.0)


def build_8_similarity_views(
    bundle: Dict[str, np.ndarray],
    tr_mask: np.ndarray,
    te_mask: np.ndarray,
    ps_tr: np.ndarray,
    ps_te: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    s_tan_tr = torch.tensor(compute_tanimoto_matrix(bundle["ecfp4"][tr_mask]), device=device)
    s_tan_te = torch.tensor(compute_tanimoto_matrix(bundle["ecfp4"][te_mask], bundle["ecfp4"][tr_mask]), device=device)

    def pcos(key: str):
        a = torch.tensor(bundle[key][tr_mask], device=device)
        b = torch.tensor(bundle[key][te_mask], device=device)
        return cos_sim_t(a, a), cos_sim_t(b, a)

    s_r2_tr, s_r2_te = pcos("r2")
    s_r3_tr, s_r3_te = pcos("r3")
    s_mac_tr, s_mac_te = pcos("maccs")
    s_ap_tr, s_ap_te = pcos("ap")
    s_tt_tr, s_tt_te = pcos("tt")
    s_cb_tr, s_cb_te = pcos("chemberta")

    ps_tr_t, ps_te_t = torch.tensor(ps_tr, device=device), torch.tensor(ps_te, device=device)
    s_ps_tr = torch.exp(-torch.cdist(ps_tr_t, ps_tr_t).pow(2) / ps_tr_t.shape[1])
    s_ps_te = torch.exp(-torch.cdist(ps_te_t, ps_tr_t).pow(2) / ps_tr_t.shape[1])

    views_tr = torch.stack([s_tan_tr, s_r2_tr, s_r3_tr, s_mac_tr, s_ap_tr, s_tt_tr, s_cb_tr, s_ps_tr], dim=0)
    views_te = torch.stack([s_tan_te, s_r2_te, s_r3_te, s_mac_te, s_ap_te, s_tt_te, s_cb_te, s_ps_te], dim=0)
    return views_tr, views_te


def fit_predict_cliffmkl(
    views_tr: torch.Tensor,
    views_te: torch.Tensor,
    y_tr_np: np.ndarray,
    active_indices: List[int] | None = None,
    learn_weights: bool = True,
    learn_gammas: bool = True,
    cliff_weight_beta: float = 0.40,
    steps: int = 75,
    reg_prior: float = 0.012,
) -> Tuple[np.ndarray, Dict]:
    """
    CliffMKL: Differentiable Cliff-Weighted Multi-Modal Analytical-LOO Kernel Learning.
    Optimizes exact analytical Leave-One-Out Huber loss directly on GPU with zero test leakage.
    """
    device = views_tr.device
    idx = active_indices if active_indices is not None else list(range(views_tr.shape[0]))
    v_tr = views_tr[idx]
    v_te = views_te[idx]
    M = len(idx)

    ym, ys = float(y_tr_np.mean()), float(y_tr_np.std()) + 1e-6
    y_tr = torch.tensor((y_tr_np - ym) / ys, dtype=torch.float32, device=device)
    N = len(y_tr)
    eye = torch.eye(N, device=device)

    # Purely training-set local potency gradient (using ECFP4 view 0 from full views_tr; zero test leakage!)
    s0 = views_tr[0].clone()
    s0.fill_diagonal_(0.0)
    dy_tr = (y_tr.unsqueeze(1) - y_tr.unsqueeze(0)).abs() * ys
    local_grad = (dy_tr * (s0 >= 0.65).float()).max(dim=1).values
    sample_w = 1.0 + cliff_weight_beta * torch.clamp(local_grad, max=2.5) if cliff_weight_beta > 0 else torch.ones(N, device=device)

    v_logits = torch.zeros(M, device=device, requires_grad=learn_weights)
    # Initialize gamma ~ 2.0 (softplus(1.85) ~ 2.0)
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
        err = F.smooth_l1_loss(y_loo, y_tr, beta=0.8, reduction="none")
        reg = torch.tensor(0.0, device=device)
        if learn_weights:
            reg = reg + reg_prior * v_logits.pow(2).mean()
        if learn_gammas:
            reg = reg + reg_prior * (log_gammas - 1.85).pow(2).mean()
        loss = (sample_w * err).mean() + reg
        loss.backward()
        opt.step()

    with torch.no_grad():
        w_v = F.softmax(v_logits, dim=0) if learn_weights else torch.full((M,), 1.0 / M, device=device)
        gammas = F.softplus(log_gammas).clamp(min=0.4, max=6.0) if learn_gammas else torch.full((M,), 2.0, device=device)
        K_tr = (w_v.view(M, 1, 1) * torch.exp(-gammas.view(M, 1, 1) * (1.0 - v_tr))).sum(dim=0)
        K_te = (w_v.view(M, 1, 1) * torch.exp(-gammas.view(M, 1, 1) * (1.0 - v_te))).sum(dim=0)
        lam = F.softplus(log_lam).clamp(min=0.018, max=1.0)
        alpha = torch.linalg.solve(K_tr + lam * eye, y_tr)
        y_pred = (K_te @ alpha).cpu().numpy() * ys + ym

    info = {
        "weights": w_v.detach().cpu().numpy().tolist(),
        "gammas": gammas.detach().cpu().numpy().tolist(),
        "lam": float(lam.detach().cpu().item()),
    }
    return y_pred.astype(np.float32), info


def fit_predict_krr_single_or_uniform(
    views_tr: torch.Tensor,
    views_te: torch.Tensor,
    y_tr_np: np.ndarray,
    active_indices: List[int],
    gamma: float = 2.0,
) -> np.ndarray:
    """Closed-form analytical-LOOCV KRR with fixed uniform view weights and fixed bandwidth."""
    device = views_tr.device
    v_tr = views_tr[active_indices]
    v_te = views_te[active_indices]
    ym, ys = float(y_tr_np.mean()), float(y_tr_np.std()) + 1e-6
    y_tr = torch.tensor((y_tr_np - ym) / ys, dtype=torch.float32, device=device)
    eye = torch.eye(len(y_tr), device=device)

    K_tr = torch.exp(-gamma * (1.0 - v_tr)).mean(dim=0)
    K_te = torch.exp(-gamma * (1.0 - v_te)).mean(dim=0)

    best_mse = float("inf")
    best_alpha = None
    with torch.no_grad():
        for lam in (0.01, 0.03, 0.08, 0.20, 0.50):
            A = torch.linalg.inv(K_tr + lam * eye)
            alpha = A @ y_tr
            y_loo = y_tr - alpha / A.diag().clamp(min=1e-6)
            mse = float((y_tr - y_loo).pow(2).mean().item())
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha
        y_pred = (K_te @ best_alpha).cpu().numpy() * ys + ym
    return y_pred.astype(np.float32)


def train_mlp_gpu(x_tr: np.ndarray, y_tr_np: np.ndarray, x_te: np.ndarray, device: torch.device, seed: int = 42) -> np.ndarray:
    set_seed(seed)
    ym, ys = float(y_tr_np.mean()), float(y_tr_np.std()) + 1e-6
    n = len(y_tr_np)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(round(0.15 * n)))
    va_i, tr_i = perm[:n_val], perm[n_val:]

    xt = torch.tensor(x_tr[tr_i], dtype=torch.float32, device=device)
    yt = torch.tensor((y_tr_np[tr_i] - ym) / ys, dtype=torch.float32, device=device)
    xv = torch.tensor(x_tr[va_i], dtype=torch.float32, device=device)
    yv = y_tr_np[va_i]
    xte = torch.tensor(x_te, dtype=torch.float32, device=device)

    model = nn.Sequential(
        nn.Linear(x_tr.shape[1], 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.25),
        nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.20),
        nn.Linear(128, 1),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-3)
    best_v, best_st, no_i = 1e9, None, 0
    for _ in range(60):
        model.train()
        p = torch.randperm(len(tr_i), device=device)
        for s in range(0, len(tr_i), 128):
            bi = p[s : s + 128]
            opt.zero_grad()
            loss = F.smooth_l1_loss(model(xt[bi]).squeeze(-1), yt[bi], beta=0.5)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(xv).squeeze(-1).cpu().numpy() * ys + ym
            vr = float(root_mean_squared_error(yv, vp))
        if vr < best_v - 1e-4:
            best_v, best_st, no_i = vr, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            no_i += 1
            if no_i >= 12:
                break
    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        return (model(xte).squeeze(-1).cpu().numpy() * ys + ym).astype(np.float32)


def run_atom_masking_sar(tok, cb_model, device: torch.device, out_dir: Path) -> None:
    """Exact causal atom-masking attribution & counterfactual sweeps under CliffMKL on Thrombin & Dopamine D3."""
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
            for k in ("r2", "r3", "maccs", "ap", "tt", "chemberta"):
                at = torch.tensor(b[k][tr], device=device)
                aq = torch.tensor(fq[k], device=device)
                v_tr_l.append(cos_sim_t(at, at))
                v_q_l.append(cos_sim_t(aq, at))
            pt, pq = torch.tensor(ps_tr, device=device), torch.tensor(fq["ps"], device=device)
            v_tr_l.append(torch.exp(-torch.cdist(pt, pt).pow(2) / pt.shape[1]))
            v_q_l.append(torch.exp(-torch.cdist(pq, pt).pow(2) / pt.shape[1]))
            views_tr = torch.stack(v_tr_l, dim=0)
            views_q = torch.stack(v_q_l, dim=0)
            if fitted_info is None:
                return fit_predict_cliffmkl(views_tr, views_q, y_tr_np)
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

        # Fit once on training split and predict counterfactuals
        cf_smis = [s for _, s in cf_list]
        cf_preds, info = predict_smis(cf_smis, fitted_info=None)

        # Exact atom-masking attribution on query molecule (remove/replace each heavy atom with dummy [*] or delete if valid)
        mol_q = Chem.MolFromSmiles(smi_qry)
        base_pred = float(cf_preds[-1])
        masked_smis = []
        valid_atom_idx = []
        for a_idx in range(mol_q.GetNumAtoms()):
            rw = Chem.RWMol(mol_q)
            rw.GetAtomWithIdx(a_idx).SetAtomicNum(0)  # Wildcard dummy mask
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

        # Render RDKit 2D comparison figure with exact atom-masking attribution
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
    out_dir.mkdir(parents=True, exist_ok=True)

    audit = pd.read_csv(out_dir / "data_audit_30targets.csv")
    targets = audit["target"].tolist()
    print(f"=== Running CliffMKL 30-Target Full MoleculeACE Benchmark on {device} ===", flush=True)

    cb_name = "DeepChem/ChemBERTa-77M-MTR"
    tok = AutoTokenizer.from_pretrained(cb_name)
    cb_model = AutoModel.from_pretrained(cb_name).to(device).eval()

    bench_rows: List[Dict] = []
    ablation_rows: List[Dict] = []
    weight_rows: List[Dict] = []

    ablation_specs = [
        ("CliffMKL (Full)", list(range(8)), True, True, 0.40),
        ("w/o Cliff Sample Weighting", list(range(8)), True, True, 0.0),
        ("w/o Learned Bandwidths", list(range(8)), True, False, 0.40),
        ("w/o Differentiable MKL (Uniform-8V)", list(range(8)), False, False, 0.0),
        ("w/o ChemBERTa-2 View", [0, 1, 2, 3, 4, 5, 7], True, True, 0.40),
        ("w/o Long-Range (AtomPair+Torsion)", [0, 1, 2, 3, 6, 7], True, True, 0.40),
        ("w/o Local Circular (ECFP/R2/R3/MACCS)", [4, 5, 6, 7], True, True, 0.40),
        ("w/o Physicochemical View", [0, 1, 2, 3, 4, 5, 6], True, True, 0.40),
    ]

    for idx_t, t in enumerate(targets, 1):
        t_start = time.time()
        b = load_or_extract_8views(t, tok, cb_model, device)
        tr, te = b["split_train"], ~b["split_train"]
        y_tr, y_te, c_te = b["y"][tr], b["y"][te], b["cliff_mol"][te]
        ps_tr, ps_te = fit_ps_strict(b["physchem"][tr], b["physchem"][te])

        views_tr, views_te = build_8_similarity_views(b, tr, te, ps_tr, ps_te, device)

        # Classical & Pretrained Baselines (all zero-leakage, 100% train usage)
        x_tr_ecfp = np.concatenate([b["ecfp4"][tr], ps_tr], axis=1)
        x_te_ecfp = np.concatenate([b["ecfp4"][te], ps_te], axis=1)

        # All-8-view concatenated standardized matrix for SVR_All8V (exact representation fairness!)
        scl_cb = StandardScaler()
        cb_tr_s = scl_cb.fit_transform(b["chemberta"][tr]).astype(np.float32)
        cb_te_s = scl_cb.transform(b["chemberta"][te]).astype(np.float32)
        x_tr_8v = np.concatenate([b["ecfp4"][tr], b["r2"][tr], b["r3"][tr], b["maccs"][tr], b["ap"][tr], b["tt"][tr], cb_tr_s, ps_tr], axis=1)
        x_te_8v = np.concatenate([b["ecfp4"][te], b["r2"][te], b["r3"][te], b["maccs"][te], b["ap"][te], b["tt"][te], cb_te_s, ps_te], axis=1)

        def record(mname: str, yp: np.ndarray, dt: float):
            m = eval_metrics(y_te, yp, c_te)
            bench_rows.append({"target": t, "model": mname, **m, "time_sec": round(dt, 2)})
            return m

        # 1. RF
        t0 = time.time()
        yp = RandomForestRegressor(n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=42).fit(x_tr_ecfp, y_tr).predict(x_te_ecfp)
        record("RF", yp, time.time() - t0)

        # 2. XGBoost
        t0 = time.time()
        yp = XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=-1, random_state=42, verbosity=0).fit(x_tr_ecfp, y_tr).predict(x_te_ecfp)
        record("XGBoost", yp, time.time() - t0)

        # 3. LightGBM
        t0 = time.time()
        yp = LGBMRegressor(n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=-1, random_state=42, verbose=-1).fit(x_tr_ecfp, y_tr).predict(x_te_ecfp)
        record("LightGBM", yp, time.time() - t0)

        # 4. SVR_RBF (ECFP4 + Physchem)
        t0 = time.time()
        yp = SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale").fit(x_tr_ecfp, y_tr).predict(x_te_ecfp)
        m_svr = record("SVR_RBF", yp, time.time() - t0)

        # 5. MLP_ECFP
        t0 = time.time()
        yp = train_mlp_gpu(x_tr_ecfp, y_tr, x_te_ecfp, device, seed=42)
        record("MLP_ECFP", yp, time.time() - t0)

        # 6. ChemBERTa_Ridge (Pretrained 77M Transformer)
        t0 = time.time()
        yp = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(cb_tr_s, y_tr).predict(cb_te_s)
        record("ChemBERTa_Ridge", yp, time.time() - t0)

        # 7. ChemBERTa_MLP
        t0 = time.time()
        yp = train_mlp_gpu(cb_tr_s, y_tr, cb_te_s, device, seed=42)
        record("ChemBERTa_MLP", yp, time.time() - t0)

        # 8. KRR_ECFP (Single-view Tanimoto KRR)
        t0 = time.time()
        yp = fit_predict_krr_single_or_uniform(views_tr, views_te, y_tr, [0], gamma=2.0)
        record("KRR_ECFP", yp, time.time() - t0)

        # 9. KRR_Uniform_8V (Identical 8 views, fixed uniform weights & bandwidth)
        t0 = time.time()
        yp = fit_predict_krr_single_or_uniform(views_tr, views_te, y_tr, list(range(8)), gamma=2.0)
        m_u8 = record("KRR_Uniform_8V", yp, time.time() - t0)

        # 10. SVR_All8V (Identical 8 views concatenated into RBF SVR)
        t0 = time.time()
        yp = SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale").fit(x_tr_8v, y_tr).predict(x_te_8v)
        m_s8 = record("SVR_All8V", yp, time.time() - t0)

        # 11. CliffMKL (Ours)
        t0 = time.time()
        yp_mkl, info = fit_predict_cliffmkl(views_tr, views_te, y_tr)
        m_mkl = record("CliffMKL", yp_mkl, time.time() - t0)

        w_row = {"target": t, "lam": round(info["lam"], 4)}
        for vn, wv, gv in zip(VIEW_NAMES, info["weights"], info["gammas"]):
            w_row[f"w_{vn}"] = round(wv, 4)
            w_row[f"g_{vn}"] = round(gv, 3)
        weight_rows.append(w_row)

        # 30-Target Ablations (super fast: views already on GPU!)
        for ab_name, a_idx, lw, lg, cwb in ablation_specs:
            if ab_name == "CliffMKL (Full)":
                ablation_rows.append({"target": t, "variant": ab_name, **m_mkl})
            elif ab_name == "w/o Differentiable MKL (Uniform-8V)":
                ablation_rows.append({"target": t, "variant": ab_name, **m_u8})
            else:
                yp_a, _ = fit_predict_cliffmkl(views_tr, views_te, y_tr, active_indices=a_idx, learn_weights=lw, learn_gammas=lg, cliff_weight_beta=cwb)
                ablation_rows.append({"target": t, "variant": ab_name, **eval_metrics(y_te, yp_a, c_te)})

        print(
            f"[{idx_t:2d}/30] {t:16s} | SVR={m_svr['rmse_all']:.4f}/{m_svr['rmse_cliff']:.4f} | "
            f"Unif8V={m_u8['rmse_all']:.4f}/{m_u8['rmse_cliff']:.4f} | "
            f"SVR8V={m_s8['rmse_all']:.4f}/{m_s8['rmse_cliff']:.4f} | "
            f"CliffMKL={m_mkl['rmse_all']:.4f}/{m_mkl['rmse_cliff']:.4f} ({time.time()-t_start:.1f}s)",
            flush=True,
        )

        # Save incrementally
        if idx_t % 5 == 0 or idx_t == len(targets):
            pd.DataFrame(bench_rows).to_csv(out_dir / "benchmark_30targets.csv", index=False)
            pd.DataFrame(ablation_rows).to_csv(out_dir / "ablation_30targets.csv", index=False)
            pd.DataFrame(weight_rows).to_csv(out_dir / "learned_view_weights_30targets.csv", index=False)

    # 6-Target Strict Bemis-Murcko Scaffold-Split Generalization
    print("\n=== Running 6-Target Strict Bemis-Murcko Scaffold-Split Validation ===", flush=True)
    scaf_targets = ["CHEMBL204_Ki", "CHEMBL214_Ki", "CHEMBL234_Ki", "CHEMBL235_EC50", "CHEMBL262_Ki", "CHEMBL2971_Ki"]
    scaf_rows = []
    for t in scaf_targets:
        b = load_or_extract_8views(t, tok, cb_model, device)
        tr = bemis_murcko_scaffold_split(b["smiles"], test_frac=0.2, seed=42)
        te = ~tr
        y_tr, y_te, c_te = b["y"][tr], b["y"][te], b["cliff_mol"][te]
        ps_tr, ps_te = fit_ps_strict(b["physchem"][tr], b["physchem"][te])
        views_tr, views_te = build_8_similarity_views(b, tr, te, ps_tr, ps_te, device)
        x_tr_ecfp = np.concatenate([b["ecfp4"][tr], ps_tr], axis=1)
        x_te_ecfp = np.concatenate([b["ecfp4"][te], ps_te], axis=1)
        scl_cb = StandardScaler()
        cb_tr_s = scl_cb.fit_transform(b["chemberta"][tr]).astype(np.float32)
        cb_te_s = scl_cb.transform(b["chemberta"][te]).astype(np.float32)
        x_tr_8v = np.concatenate([b["ecfp4"][tr], b["r2"][tr], b["r3"][tr], b["maccs"][tr], b["ap"][tr], b["tt"][tr], cb_tr_s, ps_tr], axis=1)
        x_te_8v = np.concatenate([b["ecfp4"][te], b["r2"][te], b["r3"][te], b["maccs"][te], b["ap"][te], b["tt"][te], cb_te_s, ps_te], axis=1)

        preds = {
            "RF": RandomForestRegressor(n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=42).fit(x_tr_ecfp, y_tr).predict(x_te_ecfp),
            "XGBoost": XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=-1, random_state=42, verbosity=0).fit(x_tr_ecfp, y_tr).predict(x_te_ecfp),
            "LightGBM": LGBMRegressor(n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=-1, random_state=42, verbose=-1).fit(x_tr_ecfp, y_tr).predict(x_te_ecfp),
            "SVR_RBF": SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale").fit(x_tr_ecfp, y_tr).predict(x_te_ecfp),
            "ChemBERTa_Ridge": RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(cb_tr_s, y_tr).predict(cb_te_s),
            "KRR_Uniform_8V": fit_predict_krr_single_or_uniform(views_tr, views_te, y_tr, list(range(8)), gamma=2.0),
            "SVR_All8V": SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale").fit(x_tr_8v, y_tr).predict(x_te_8v),
            "CliffMKL": fit_predict_cliffmkl(views_tr, views_te, y_tr)[0],
        }
        for mn, yp in preds.items():
            scaf_rows.append({"target": t, "model": mn, **eval_metrics(y_te, yp, c_te)})
        print(f"SCAF {t:15s} | SVR={eval_metrics(y_te, preds['SVR_RBF'], c_te)['rmse_all']:.4f} | Unif8V={eval_metrics(y_te, preds['KRR_Uniform_8V'], c_te)['rmse_all']:.4f} | CliffMKL={eval_metrics(y_te, preds['CliffMKL'], c_te)['rmse_all']:.4f}", flush=True)
    pd.DataFrame(scaf_rows).to_csv(out_dir / "scaffold_6targets.csv", index=False)

    # Atom-Masking SAR & Counterfactual Verification
    print("\n=== Running Exact Atom-Masking SAR & Counterfactual Sweeps ===", flush=True)
    run_atom_masking_sar(tok, cb_model, device, out_dir)

    # Print Grand Summary + Strict n=30 Independent-Target Wilcoxon + Holm-Bonferroni!
    df_b = pd.read_csv(out_dir / "benchmark_30targets.csv")
    print("\n=== GRAND 30-TARGET SUMMARY (n=30 INDEPENDENT TARGETS) ===")
    print(df_b.groupby("model")[["rmse_all", "rmse_cliff", "rmse_noncliff", "r2", "spearman", "time_sec"]].mean().sort_values("rmse_all").round(4).to_string())

    cd = df_b[df_b["model"] == "CliffMKL"].set_index("target").loc[targets]
    stat_rows = []
    for mn in [m for m in df_b["model"].unique() if m != "CliffMKL"]:
        ba = df_b[df_b["model"] == mn].set_index("target").loc[targets]
        da = ba["rmse_all"].values - cd["rmse_all"].values
        dc = ba["rmse_cliff"].values - cd["rmse_cliff"].values
        pa = float(wilcoxon(cd["rmse_all"].values, ba["rmse_all"].values, alternative="less").pvalue)
        pc = float(wilcoxon(cd["rmse_cliff"].values, ba["rmse_cliff"].values, alternative="less").pvalue)
        stat_rows.append({
            "baseline": mn,
            "delta_all": round(float(da.mean()), 4),
            "dz_all": round(float(da.mean() / (da.std(ddof=1) + 1e-12)), 2),
            "p_all_n30": pa,
            "wins_all_of_30": int((da > 0).sum()),
            "delta_cliff": round(float(dc.mean()), 4),
            "dz_cliff": round(float(dc.mean() / (dc.std(ddof=1) + 1e-12)), 2),
            "p_cliff_n30": pc,
            "wins_cliff_of_30": int((dc > 0).sum()),
        })
    df_st = pd.DataFrame(stat_rows)
    for col, out_c in [("p_all_n30", "p_all_holm"), ("p_cliff_n30", "p_cliff_holm")]:
        p = df_st[col].values
        order = np.argsort(p)
        adj = np.empty(len(p))
        run = 0.0
        for r, i in enumerate(order):
            run = max(run, min(1.0, p[i] * (len(p) - r)))
            adj[i] = run
        df_st[out_c] = adj
    df_st.to_csv(out_dir / "wilcoxon_30targets.csv", index=False)
    print("\n=== STRICT n=30 TARGET-LEVEL WILCOXON + HOLM-BONFERRONI ===")
    print(df_st.sort_values("delta_all").to_string(index=False))

    df_ab = pd.read_csv(out_dir / "ablation_30targets.csv")
    print("\n=== 30-TARGET ABLATION SUMMARY ===")
    print(df_ab.groupby("variant")[["rmse_all", "rmse_cliff", "r2", "spearman"]].mean().sort_values("rmse_all").round(4).to_string())


if __name__ == "__main__":
    main()
