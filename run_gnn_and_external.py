"""Major Q3/Q2 Upgrade:
Part A: Real 3-Layer Edge-Conditioned Molecular Graph Neural Network (MPNN) and 2026 ACANet-Style
        Cliff-Aware Graph Network (ACA-MPNN) benchmarked across ALL 30 MoleculeACE targets on GPU.
Part B: True Zero-Tuning Prospective Independent External Validation on two benchmarks completely
        outside MoleculeACE:
        1. MoleculeNet BACE-1 (1,513 human beta-secretase 1 pIC50 inhibitors)
        2. MoleculeNet Lipophilicity (4,200 AstraZeneca experimental logD7.4 compounds)
        Evaluated under BOTH 3-seed random and 3-seed strict Bemis-Murcko scaffold splits!
"""

from __future__ import annotations

import hashlib
import os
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
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
sys.modules["torchvision"] = None  # type: ignore
sys.modules["torchaudio"] = None  # type: ignore
from transformers import AutoModel, AutoTokenizer

from features import bemis_murcko_scaffold_split, compute_tanimoto_matrix
from run_cliffmkl_30targets import (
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
from run_cliffmkl_v2_upgrade import bootstrap_ci_mean, holm_adjust, precomputed_rbf_svr_fit_predict
from run_cuspmkl_30targets import (
    _FCFP4_GEN,
    _RDK5_GEN,
    build_10_psd_views,
    fit_predict_cuspmkl,
    load_or_extract_extra2v,
)
from upgrade_jcamd_rigor import eval_strict_pairwise

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # C, N, O, F, P, S, Cl, Br, I
HYB_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]


def mol_to_graph_tensors(smi: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert SMILES to (node_feat [n, 24], edge_index [2, E], edge_feat [E, 6])."""
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None or mol.GetNumAtoms() == 0:
        return np.zeros((1, 24), dtype=np.float32), np.zeros((2, 0), dtype=np.int64), np.zeros((0, 6), dtype=np.float32)

    n = mol.GetNumAtoms()
    nf = np.zeros((n, 24), dtype=np.float32)
    for i, a in enumerate(mol.GetAtoms()):
        anum = a.GetAtomicNum()
        if anum in ATOM_LIST:
            nf[i, ATOM_LIST.index(anum)] = 1.0
        else:
            nf[i, 9] = 1.0
        nf[i, 10] = min(a.GetDegree(), 5) / 5.0
        nf[i, 11] = np.clip(a.GetFormalCharge(), -2, 2) / 2.0
        nf[i, 12] = min(a.GetTotalNumHs(), 4) / 4.0
        nf[i, 13] = 1.0 if a.GetIsAromatic() else 0.0
        nf[i, 14] = 1.0 if a.IsInRing() else 0.0
        hyb = a.GetHybridization()
        if hyb in HYB_LIST:
            nf[i, 15 + HYB_LIST.index(hyb)] = 1.0
        else:
            nf[i, 20] = 1.0
        nf[i, 21] = a.GetMass() / 100.0
        nf[i, 22] = 1.0 if a.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0
        nf[i, 23] = min(a.GetTotalValence(), 6) / 6.0

    src, dst, ef = [], [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = b.GetBondType()
        feat = [
            1.0 if bt == Chem.rdchem.BondType.SINGLE else 0.0,
            1.0 if bt == Chem.rdchem.BondType.DOUBLE else 0.0,
            1.0 if bt == Chem.rdchem.BondType.TRIPLE else 0.0,
            1.0 if bt == Chem.rdchem.BondType.AROMATIC else 0.0,
            1.0 if b.GetIsConjugated() else 0.0,
            1.0 if b.IsInRing() else 0.0,
        ]
        src.extend([u, v])
        dst.extend([v, u])
        ef.extend([feat, feat])

    if src:
        ei = np.array([src, dst], dtype=np.int64)
        ef_a = np.array(ef, dtype=np.float32)
    else:
        ei = np.zeros((2, 0), dtype=np.int64)
        ef_a = np.zeros((0, 6), dtype=np.float32)
    return nf, ei, ef_a


def collate_graphs(graphs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], device: torch.device):
    """Fast pure-PyTorch disjoint-union batching for arbitrary molecular graphs (zero PyG dependency)."""
    x_l, ei_l, ef_l, batch_l = [], [], [], []
    offset = 0
    for gi, (nf, ei, ef) in enumerate(graphs):
        n = nf.shape[0]
        x_l.append(nf)
        batch_l.append(np.full(n, gi, dtype=np.int64))
        if ei.shape[1] > 0:
            ei_l.append(ei + offset)
            ef_l.append(ef)
        offset += n
    x = torch.tensor(np.concatenate(x_l, axis=0), dtype=torch.float32, device=device)
    batch = torch.tensor(np.concatenate(batch_l, axis=0), dtype=torch.long, device=device)
    if ei_l:
        ei = torch.tensor(np.concatenate(ei_l, axis=1), dtype=torch.long, device=device)
        ef = torch.tensor(np.concatenate(ef_l, axis=0), dtype=torch.float32, device=device)
    else:
        ei = torch.zeros((2, 0), dtype=torch.long, device=device)
        ef = torch.zeros((0, 6), dtype=torch.float32, device=device)
    return x, ei, ef, batch, len(graphs)


class EdgeMPNN(nn.Module):
    """3-Layer Edge-Conditioned Message-Passing Neural Network with Residual LayerNorm + Mean/Max Readout."""

    def __init__(self, in_node: int = 24, in_edge: int = 6, hid: int = 128, layers: int = 3):
        super().__init__()
        self.node_emb = nn.Linear(in_node, hid)
        self.edge_emb = nn.Linear(in_edge, hid)
        self.msg_mlps = nn.ModuleList([nn.Sequential(nn.Linear(hid * 2, hid), nn.SiLU(), nn.Linear(hid, hid)) for _ in range(layers)])
        self.upd_mlps = nn.ModuleList([nn.Sequential(nn.Linear(hid * 2, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(0.15)) for _ in range(layers)])
        self.proj = nn.Sequential(nn.Linear(hid * 2, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(0.15))
        self.head = nn.Linear(hid, 1)

    def encode(self, x: torch.Tensor, ei: torch.Tensor, ef: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        h = F.silu(self.node_emb(x))
        e = F.silu(self.edge_emb(ef)) if ef.shape[0] > 0 else torch.zeros((0, h.shape[1]), device=h.device)
        for m_mlp, u_mlp in zip(self.msg_mlps, self.upd_mlps):
            agg = torch.zeros_like(h)
            if ei.shape[1] > 0:
                src, dst = ei[0], ei[1]
                msg = m_mlp(torch.cat([h[src], e], dim=-1))
                agg.index_add_(0, dst, msg)
            h = h + u_mlp(torch.cat([h, agg], dim=-1))

        # Global mean + max pooling
        mean_pool = torch.zeros((num_graphs, h.shape[1]), device=h.device)
        counts = torch.zeros((num_graphs, 1), device=h.device)
        mean_pool.index_add_(0, batch, h)
        counts.index_add_(0, batch, torch.ones((h.shape[0], 1), device=h.device))
        mean_pool = mean_pool / counts.clamp(min=1.0)

        max_pool = torch.full((num_graphs, h.shape[1]), -1e4, device=h.device)
        max_pool.scatter_reduce_(0, batch.unsqueeze(1).expand_as(h), h, reduce="amax", include_self=True)
        return self.proj(torch.cat([mean_pool, max_pool], dim=-1))

    def forward(self, x, ei, ef, batch, num_graphs):
        z = self.encode(x, ei, ef, batch, num_graphs)
        return self.head(z).squeeze(-1), z


def train_predict_mpnn(
    graphs_tr: List,
    y_tr_np: np.ndarray,
    graphs_te: List,
    device: torch.device,
    use_aca: bool = False,
    seed: int = 42,
    epochs: int = 55,
    alpha_aca: float = 0.25,
) -> np.ndarray:
    set_seed(seed)
    ym, ys = float(y_tr_np.mean()), float(y_tr_np.std()) + 1e-6
    n = len(y_tr_np)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_va = max(1, int(round(0.15 * n)))
    va_i, tr_i = perm[:n_va], perm[n_va:]

    tr_g = [graphs_tr[i] for i in tr_i]
    va_g = [graphs_tr[i] for i in va_i]
    y_tr_s = (y_tr_np[tr_i] - ym) / ys
    y_tr_raw = y_tr_np[tr_i]
    y_va = y_tr_np[va_i]

    model = EdgeMPNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
    best_v, best_st, bad = 1e9, None, 0

    def predict_list(glist):
        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(glist), 128):
                bx, bei, bef, bb, bn = collate_graphs(glist[s : s + 128], device)
                pr, _ = model(bx, bei, bef, bb, bn)
                preds.append(pr.cpu().numpy())
        return np.concatenate(preds, axis=0) * ys + ym

    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(tr_g))
        for s in range(0, len(tr_g), 64):
            bi = order[s : s + 64]
            if len(bi) < 4:
                continue
            bx, bei, bef, bb, bn = collate_graphs([tr_g[k] for k in bi], device)
            by = torch.tensor(y_tr_s[bi], dtype=torch.float32, device=device)
            opt.zero_grad()
            pred, z = model(bx, bei, bef, bb, bn)
            loss = F.mse_loss(pred, by)
            if use_aca:
                by_r = torch.tensor(y_tr_raw[bi], dtype=torch.float32, device=device)
                zn = F.normalize(z, p=2, dim=1)
                d_emb = torch.cdist(zn, zn)
                dy = (by_r.unsqueeze(1) - by_r.unsqueeze(0)).abs()
                pos = (dy < 0.5) & (~torch.eye(len(bi), dtype=torch.bool, device=device))
                neg = dy >= 1.0
                if pos.any() and neg.any():
                    margin = torch.clamp(0.5 * dy, max=1.5)
                    aca = d_emb[pos].pow(2).mean() + F.relu(margin[neg] - d_emb[neg]).pow(2).mean()
                    loss = loss + alpha_aca * aca
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        vp = predict_list(va_g)
        vr = float(root_mean_squared_error(y_va, vp))
        if vr < best_v - 1e-4:
            best_v = vr
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 10:
                break

    if best_st is not None:
        model.load_state_dict(best_st)
    return predict_list(graphs_te).astype(np.float32)


def run_part_a_30target_gnn(device: torch.device, out_dir: Path) -> None:
    print("=== PART A: Running Real 3-Layer Edge-MPNN & 2026 ACA-MPNN Across All 30 MoleculeACE Targets ===", flush=True)
    df_b = pd.read_csv(out_dir / "benchmark_30targets.csv")
    targets = sorted(df_b["target"].unique().tolist())

    gnn_rows, pair_rows = [], []
    for idx_t, t in enumerate(targets, 1):
        t0 = time.time()
        b = load_or_extract_8views(t, None, None, device)
        tr, te = b["split_train"], ~b["split_train"]
        y_tr, y_te, c_te = b["y"][tr], b["y"][te], b["cliff_mol"][te]
        all_g = [mol_to_graph_tensors(s) for s in b["smiles"]]
        tr_g = [all_g[i] for i in np.where(tr)[0]]
        te_g = [all_g[i] for i in np.where(te)[0]]
        s_te_te = compute_tanimoto_matrix(b["ecfp4"][te])

        t1 = time.time()
        yp_mpnn = train_predict_mpnn(tr_g, y_tr, te_g, device, use_aca=False, seed=42)
        m_mpnn = eval_metrics(y_te, yp_mpnn, c_te)
        gnn_rows.append({"target": t, "model": "MPNN", **m_mpnn, "time_sec": round(time.time() - t1, 2)})
        rm_m, da_m, np_m = eval_strict_pairwise(s_te_te, y_te, yp_mpnn)
        pair_rows.append({"target": t, "model": "MPNN", "strict_delta_rmse": rm_m, "dir_acc": da_m, "n_pairs": np_m})

        t1 = time.time()
        yp_aca = train_predict_mpnn(tr_g, y_tr, te_g, device, use_aca=True, seed=42)
        m_aca = eval_metrics(y_te, yp_aca, c_te)
        gnn_rows.append({"target": t, "model": "ACA_MPNN", **m_aca, "time_sec": round(time.time() - t1, 2)})
        rm_a, da_a, np_a = eval_strict_pairwise(s_te_te, y_te, yp_aca)
        pair_rows.append({"target": t, "model": "ACA_MPNN", "strict_delta_rmse": rm_a, "dir_acc": da_a, "n_pairs": np_a})

        print(f"[{idx_t:2d}/30] {t:16s} | MPNN={m_mpnn['rmse_all']:.4f}/{m_mpnn['rmse_cliff']:.4f} | ACA_MPNN={m_aca['rmse_all']:.4f}/{m_aca['rmse_cliff']:.4f} ({time.time()-t0:.1f}s)", flush=True)

    df_gnn = pd.DataFrame(gnn_rows)
    df_gnn.to_csv(out_dir / "gnn_30targets.csv", index=False)
    df_gp = pd.DataFrame(pair_rows)
    df_gp.to_csv(out_dir / "gnn_strict_pairwise_30targets.csv", index=False)

    # Merge into benchmark_30targets.csv (avoiding duplicates) & recompute exact m=14 Holm Wilcoxon!
    df_clean = df_b[~df_b["model"].isin(["MPNN", "ACA_MPNN"])]
    df_all = pd.concat([df_clean, df_gnn], ignore_index=True)
    df_all.to_csv(out_dir / "benchmark_30targets.csv", index=False)

    cd = df_all[df_all["model"] == "SmoothMKL_10V"].set_index("target").loc[targets]
    st_rows = []
    for mn in [m for m in df_all["model"].unique() if m not in ("SmoothMKL_10V", "CuspMKL")]:
        ba = df_all[df_all["model"] == mn].set_index("target").loc[targets]
        da = ba["rmse_all"].values - cd["rmse_all"].values
        dc = ba["rmse_cliff"].values - cd["rmse_cliff"].values
        ci_a = bootstrap_ci_mean(da)
        st_rows.append({
            "baseline": mn,
            "d_all": round(float(da.mean()), 4),
            "ci_all": f"[{ci_a[0]:.4f}, {ci_a[1]:.4f}]",
            "dz_all": round(float(da.mean() / (da.std(ddof=1) + 1e-12)), 2),
            "p_all": float(wilcoxon(cd["rmse_all"], ba["rmse_all"], alternative="two-sided").pvalue),
            "w_all": int((da > 0).sum()),
            "d_cliff": round(float(dc.mean()), 4),
            "dz_cliff": round(float(dc.mean() / (dc.std(ddof=1) + 1e-12)), 2),
            "p_cliff": float(wilcoxon(cd["rmse_cliff"], ba["rmse_cliff"], alternative="two-sided").pvalue),
            "w_cliff": int((dc > 0).sum()),
        })
    df_st = pd.DataFrame(st_rows)
    df_st["p_all_holm"] = holm_adjust(df_st["p_all"].values)
    df_st["p_cliff_holm"] = holm_adjust(df_st["p_cliff"].values)
    df_st.to_csv(out_dir / "wilcoxon_smooth10v_30targets.csv", index=False)

    print("\n=== PART A SUMMARY: MPNN & ACA-MPNN (n=30) ===")
    print(df_gnn.groupby("model")[["rmse_all", "rmse_cliff", "rmse_noncliff", "r2", "spearman", "time_sec"]].mean().round(4).to_string())
    print("GNN Strict Pairwise (n=29):")
    print(df_gp.dropna().groupby("model")[["strict_delta_rmse", "dir_acc"]].mean().round(4).to_string())
    print("Updated Holm m=14 for MPNN, ACA_MPNN, KRR_Uniform_10V:")
    print(df_st[df_st["baseline"].isin(["MPNN", "ACA_MPNN", "KRR_Uniform_10V", "SVR_RBF", "SVR_All10V"])][["baseline", "d_all", "ci_all", "p_all_holm", "w_all", "d_cliff", "p_cliff_holm", "w_cliff"]].to_string(index=False))


def extract_external_bundle(name: str, csv_path: Path, smi_col: str, y_col: str, tok, cb_model, device: torch.device) -> Tuple[Dict, np.ndarray, np.ndarray]:
    cache_p = Path("data/external") / f"{name}_10v.npz"
    if cache_p.exists():
        d = np.load(cache_p, allow_pickle=True)
        b = {k: d[k] for k in d.files if k not in ("fcfp4", "rdkfp")}
        return b, d["fcfp4"], d["rdkfp"]

    df = pd.read_csv(csv_path)
    smis, ys = [], []
    e_l, r2_l, r3_l, m_l, f_l, rk_l, ap_l, tt_l, ps_l = [], [], [], [], [], [], [], [], []
    for _, row in df.iterrows():
        s = str(row[smi_col])
        mol = Chem.MolFromSmiles(s)
        if mol is None or not np.isfinite(float(row[y_col])):
            continue
        smis.append(Chem.MolToSmiles(mol, canonical=True))
        ys.append(float(row[y_col]))
        e_l.append(_MORGAN_BIN_R2.GetFingerprintAsNumPy(mol).astype(np.float32))
        r2_l.append(np.log1p(_MORGAN_CNT_R2.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
        r3_l.append(np.log1p(_MORGAN_CNT_R3.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
        mbv = MACCSkeys.GenMACCSKeys(mol)
        mac = np.zeros((167,), dtype=np.float32)
        for ii in mbv.GetOnBits():
            if ii < 167:
                mac[ii] = 1.0
        m_l.append(mac)
        f_l.append(np.log1p(_FCFP4_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
        rk_l.append(_RDK5_GEN.GetFingerprintAsNumPy(mol).astype(np.float32))
        ap_l.append(np.log1p(_AP_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
        tt_l.append(np.log1p(_TT_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
        ps_l.append(extract_physchem(mol))

    embs = []
    with torch.no_grad():
        for i in range(0, len(smis), 128):
            inp = tok(smis[i : i + 128], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            out = cb_model(**inp).last_hidden_state
            mk = inp["attention_mask"].unsqueeze(-1).float()
            embs.append(((out * mk).sum(dim=1) / mk.sum(dim=1).clamp(min=1.0)).cpu().numpy().astype(np.float32))
    cb_arr = np.concatenate(embs, axis=0)

    # Mark activity-cliff molecules (ECFP4 Tanimoto >= 0.75 & |Delta y| >= 1.0)
    ecfp_a = np.stack(e_l)
    y_a = np.asarray(ys, dtype=np.float32)
    s_all = compute_tanimoto_matrix(ecfp_a)
    np.fill_diagonal(s_all, 0.0)
    dy_all = np.abs(y_a[:, None] - y_a[None, :])
    cliff_a = ((s_all >= 0.75) & (dy_all >= 1.0)).any(axis=1).astype(np.int64)

    bundle = {
        "smiles": np.asarray(smis, dtype=object),
        "y": y_a,
        "cliff_mol": cliff_a,
        "ecfp4": ecfp_a,
        "r2": np.stack(r2_l),
        "r3": np.stack(r3_l),
        "maccs": np.stack(m_l),
        "ap": np.stack(ap_l),
        "tt": np.stack(tt_l),
        "chemberta": cb_arr,
        "physchem": np.stack(ps_l),
    }
    fcfp_a, rdk_a = np.stack(f_l), np.stack(rk_l)
    np.savez_compressed(cache_p, **bundle, fcfp4=fcfp_a, rdkfp=rdk_a)
    return bundle, fcfp_a, rdk_a


def run_part_b_external_validation(device: torch.device, out_dir: Path) -> None:
    print("\n=== PART B: Zero-Tuning Prospective Independent External Validation (BACE-1 pIC50 & Lipophilicity logD) ===", flush=True)
    cb_name = "DeepChem/ChemBERTa-77M-MTR"
    tok = AutoTokenizer.from_pretrained(cb_name)
    cb_model = AutoModel.from_pretrained(cb_name).to(device).eval()

    ext_specs = [
        ("BACE1_pIC50", Path("data/external/bace.csv"), "mol", "pIC50"),
        ("Lipophilicity_logD", Path("data/external/Lipophilicity.csv"), "smiles", "exp"),
    ]

    ext_rows = []
    for name, path, smi_col, y_col in ext_specs:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        b, fcfp4, rdkfp = extract_external_bundle(name, path, smi_col, y_col, tok, cb_model, device)
        all_g = [mol_to_graph_tensors(s) for s in b["smiles"]]
        n = len(b["y"])
        print(f"External {name}: N={n}, cliff_mols={int(b['cliff_mol'].sum())} ({b['cliff_mol'].mean()*100:.1f}%), sha256={sha}", flush=True)

        for split_type in ("random", "scaffold"):
            for sd in (42, 43, 44):
                if split_type == "random":
                    rng = np.random.RandomState(sd)
                    perm = rng.permutation(n)
                    n_te = int(round(0.2 * n))
                    tr = np.ones(n, dtype=bool)
                    tr[perm[:n_te]] = False
                else:
                    tr = bemis_murcko_scaffold_split(b["smiles"], test_frac=0.2, seed=sd)
                te = ~tr
                y_tr, y_te, c_te = b["y"][tr], b["y"][te], b["cliff_mol"][te]
                ps_tr, ps_te = fit_ps_strict(b["physchem"][tr], b["physchem"][te])
                v10_tr, v10_te = build_10_psd_views(b, fcfp4, rdkfp, tr, te, ps_tr, ps_te, device)

                scl_cb = StandardScaler()
                cb_tr_s = scl_cb.fit_transform(b["chemberta"][tr]).astype(np.float32)
                cb_te_s = scl_cb.transform(b["chemberta"][te]).astype(np.float32)
                x_tr_e = np.concatenate([b["ecfp4"][tr], ps_tr], axis=1)
                x_te_e = np.concatenate([b["ecfp4"][te], ps_te], axis=1)
                x_tr_10 = np.concatenate([b["ecfp4"][tr], b["r2"][tr], b["r3"][tr], b["maccs"][tr], fcfp4[tr], rdkfp[tr], b["ap"][tr], b["tt"][tr], cb_tr_s, ps_tr], axis=1)
                x_te_10 = np.concatenate([b["ecfp4"][te], b["r2"][te], b["r3"][te], b["maccs"][te], fcfp4[te], rdkfp[te], b["ap"][te], b["tt"][te], cb_te_s, ps_te], axis=1)

                tr_g = [all_g[i] for i in np.where(tr)[0]]
                te_g = [all_g[i] for i in np.where(te)[0]]

                preds = {
                    "ChemBERTa_Ridge": RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(cb_tr_s, y_tr).predict(cb_te_s),
                    "XGBoost": XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=-1, random_state=sd, verbosity=0).fit(x_tr_e, y_tr).predict(x_te_e),
                    "SVR_RBF": precomputed_rbf_svr_fit_predict(x_tr_e, y_tr, x_te_e, device, C=10.0, epsilon=0.1),
                    "SVR_All10V": precomputed_rbf_svr_fit_predict(x_tr_10, y_tr, x_te_10, device, C=10.0, epsilon=0.1),
                    "MPNN": train_predict_mpnn(tr_g, y_tr, te_g, device, use_aca=False, seed=sd),
                    "ACA_MPNN": train_predict_mpnn(tr_g, y_tr, te_g, device, use_aca=True, seed=sd),
                    "KRR_Uniform_10V": fit_predict_krr_single_or_uniform(v10_tr, v10_te, y_tr, list(range(10)), gamma=2.0),
                    "CliffMKL_10V": fit_predict_cuspmkl(v10_tr, v10_te, y_tr, learn_powers=False, fixed_power=1.0)[0],
                    "CuspMKL": fit_predict_cuspmkl(v10_tr, v10_te, y_tr, learn_powers=True)[0],
                }
                for mn, yp in preds.items():
                    ext_rows.append({"dataset": name, "split": split_type, "seed": sd, "model": mn, **eval_metrics(y_te, yp, c_te)})

    df_ext = pd.DataFrame(ext_rows)
    df_ext.to_csv(out_dir / "external_validation_bace_lipo.csv", index=False)
    print("\n=== PART B SUMMARY: ZERO-TUNING INDEPENDENT EXTERNAL VALIDATION (3-SEED MEANS) ===")
    for (ds, sp), grp in df_ext.groupby(["dataset", "split"]):
        print(f"\n--- {ds} ({sp}, 3 seeds) ---")
        print(grp.groupby("model")[["rmse_all", "rmse_cliff", "r2", "spearman"]].mean().sort_values("rmse_all").round(4).to_string())


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("results_cusp")
    run_part_a_30target_gnn(device, out_dir)
    run_part_b_external_validation(device, out_dir)


if __name__ == "__main__":
    main()
