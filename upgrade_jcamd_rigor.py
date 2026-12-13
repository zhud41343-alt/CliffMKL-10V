"""Fast GPU Rigor Upgrade closing all 3 high-ROI JCAMD/JMGM audit items from Codex gpt-6.3-astra (high):
1. Strict Pairwise Cliff Jump (T_ECFP4 >= 0.75 AND |Delta y| >= 1.0, ZERO fallback, NA if 0 pairs) + Direction Accuracy + two-sided Holm (m=4).
2. True Blind Leave-Pair-Out (LPO) validation on Thrombin & Dopamine D3 (BOTH endpoints removed from train before refitting scalers + model!).
3. Deployable Train-Frozen OECD Principle 3 Applicability Domain threshold tau_t = Q_0.25(train LOO max-sim),
   evaluated on official 30-target test splits AND 4 mutually exclusive quartiles (Q1/Q2/Q3/Q4) + 30-target scaffold splits!
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys
from scipy.stats import wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import StandardScaler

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
    extract_physchem,
    fit_predict_krr_single_or_uniform,
    fit_ps_strict,
    load_or_extract_8views,
    set_seed,
)
from run_cliffmkl_v2_upgrade import bootstrap_ci_mean, holm_adjust, precomputed_rbf_svr_fit_predict, psd_nonneg_cos, psd_shifted_cos
from run_cuspmkl_30targets import (
    VIEW_NAMES_10,
    _FCFP4_GEN,
    _RDK5_GEN,
    build_10_psd_views,
    fit_predict_cuspmkl,
    load_or_extract_extra2v,
    train_aca_mlp_gpu,
)

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


def eval_strict_pairwise(s_te_te: np.ndarray, y_te: np.ndarray, yp_te: np.ndarray, sim_thresh: float = 0.75, delta_thresh: float = 1.0):
    """STRICT pairwise cliff jump: T_ECFP4 >= 0.75 AND |Delta y| >= 1.0, NO fallback! Returns (rmse, dir_acc, n_pairs)."""
    ii, kk = np.where(np.triu(s_te_te >= sim_thresh, k=1))
    if len(ii) == 0:
        return float("nan"), float("nan"), 0
    dy_true = y_te[ii] - y_te[kk]
    cm = np.abs(dy_true) >= delta_thresh
    n_pairs = int(cm.sum())
    if n_pairs == 0:
        return float("nan"), float("nan"), 0
    dy_t = dy_true[cm]
    dy_p = yp_te[ii[cm]] - yp_te[kk[cm]]
    rmse = float(root_mean_squared_error(dy_t, dy_p))
    dir_acc = float(np.mean(np.sign(dy_t) == np.sign(dy_p)))
    return rmse, dir_acc, n_pairs


def run_strict_pairwise_and_ad(device: torch.device, out_dir: Path) -> None:
    df_lp = pd.read_csv(out_dir / "learned_params_30targets.csv").set_index("target")
    targets = df_lp.index.tolist()

    pair_rows: List[Dict] = []
    ad_rows: List[Dict] = []
    ad_scaf_rows: List[Dict] = []

    for t in targets:
        b = load_or_extract_8views(t, None, None, device)
        fcfp4, rdkfp = load_or_extract_extra2v(t, b["smiles"])
        tr, te = b["split_train"], ~b["split_train"]
        y_tr, y_te, c_te = b["y"][tr], b["y"][te], b["cliff_mol"][te]
        ps_tr, ps_te = fit_ps_strict(b["physchem"][tr], b["physchem"][te])
        v10_tr, v10_te = build_10_psd_views(b, fcfp4, rdkfp, tr, te, ps_tr, ps_te, device)

        s_te_te = compute_tanimoto_matrix(b["ecfp4"][te])

        # Reconstruct exact test predictions for the 6 pairwise models
        scl_cb = StandardScaler()
        cb_tr_s = scl_cb.fit_transform(b["chemberta"][tr]).astype(np.float32)
        cb_te_s = scl_cb.transform(b["chemberta"][te]).astype(np.float32)
        x_tr_ecfp = np.concatenate([b["ecfp4"][tr], ps_tr], axis=1)
        x_te_ecfp = np.concatenate([b["ecfp4"][te], ps_te], axis=1)
        x_tr_10v = np.concatenate([b["ecfp4"][tr], b["r2"][tr], b["r3"][tr], b["maccs"][tr], fcfp4[tr], rdkfp[tr], b["ap"][tr], b["tt"][tr], cb_tr_s, ps_tr], axis=1)
        x_te_10v = np.concatenate([b["ecfp4"][te], b["r2"][te], b["r3"][te], b["maccs"][te], fcfp4[te], rdkfp[te], b["ap"][te], b["tt"][te], cb_te_s, ps_te], axis=1)

        yp_aca = train_aca_mlp_gpu(x_tr_ecfp, y_tr, x_te_ecfp, device, seed=42)
        yp_svr = precomputed_rbf_svr_fit_predict(x_tr_ecfp, y_tr, x_te_ecfp, device, C=10.0, epsilon=0.1)
        yp_s10 = precomputed_rbf_svr_fit_predict(x_tr_10v, y_tr, x_te_10v, device, C=10.0, epsilon=0.1)
        yp_u10 = fit_predict_krr_single_or_uniform(v10_tr, v10_te, y_tr, list(range(10)), gamma=2.0)
        yp_sm10, info_sm = fit_predict_cuspmkl(v10_tr, v10_te, y_tr, learn_powers=False, fixed_power=1.0)
        yp_cusp, _ = fit_predict_cuspmkl(v10_tr, v10_te, y_tr, learn_powers=True)

        for mn, yp in [
            ("ACA_MLP", yp_aca),
            ("SVR_RBF", yp_svr),
            ("SVR_All10V", yp_s10),
            ("KRR_Uniform_10V", yp_u10),
            ("CliffMKL_10V", yp_sm10),
            ("CuspMKL", yp_cusp),
        ]:
            rm, da, npairs = eval_strict_pairwise(s_te_te, y_te, yp, sim_thresh=0.75, delta_thresh=1.0)
            pair_rows.append({"target": t, "model": mn, "strict_delta_rmse": rm, "dir_acc": da, "n_pairs": npairs})

        # Deployable Train-Frozen OECD Applicability Domain threshold tau_t = Q_0.25(train LOO max-sim)!
        w = torch.tensor(info_sm["weights"], dtype=torch.float32, device=device).view(10, 1, 1)
        g = torch.tensor(info_sm["gammas"], dtype=torch.float32, device=device).view(10, 1, 1)
        with torch.no_grad():
            K_tr = (w * torch.exp(-g * (1.0 - v10_tr).clamp(min=0.0))).sum(dim=0)
            K_te = (w * torch.exp(-g * (1.0 - v10_te).clamp(min=0.0))).sum(dim=0)
            K_tr_ns = K_tr.clone()
            K_tr_ns.fill_diagonal_(-1.0)
            s_tr_nn = K_tr_ns.max(dim=1).values.cpu().numpy()
            s_te_nn = K_te.max(dim=1).values.cpu().numpy()

        tau_25, tau_50, tau_75 = np.percentile(s_tr_nn, [25, 50, 75])
        in_ad = s_te_nn >= tau_25
        out_ad = ~in_ad
        # 4 mutually exclusive quartiles defined STRICTLY by train-frozen thresholds!
        q1 = s_te_nn < tau_25
        q2 = (s_te_nn >= tau_25) & (s_te_nn < tau_50)
        q3 = (s_te_nn >= tau_50) & (s_te_nn < tau_75)
        q4 = s_te_nn >= tau_75

        def safe_rmse(mask):
            return float(root_mean_squared_error(y_te[mask], yp_sm10[mask])) if mask.any() else float("nan")

        ad_rows.append({
            "target": t,
            "tau_25_train": float(tau_25),
            "ad_coverage": float(in_ad.mean()),
            "rmse_in_ad": safe_rmse(in_ad),
            "rmse_out_ad": safe_rmse(out_ad),
            "rmse_q1_lowest": safe_rmse(q1),
            "rmse_q2": safe_rmse(q2),
            "rmse_q3": safe_rmse(q3),
            "rmse_q4_highest": safe_rmse(q4),
            "cliff_in_ad": safe_rmse(in_ad & (c_te == 1)),
            "cliff_out_ad": safe_rmse(out_ad & (c_te == 1)),
        })

        # Also test Train-Frozen AD on Bemis-Murcko scaffold split (seed 42)!
        tr_s = bemis_murcko_scaffold_split(b["smiles"], test_frac=0.2, seed=42)
        te_s = ~tr_s
        y_trs, y_tes = b["y"][tr_s], b["y"][te_s]
        ps_trs, ps_tes = fit_ps_strict(b["physchem"][tr_s], b["physchem"][te_s])
        v10_trs, v10_tes = build_10_psd_views(b, fcfp4, rdkfp, tr_s, te_s, ps_trs, ps_tes, device)
        yp_sc, info_sc = fit_predict_cuspmkl(v10_trs, v10_tes, y_trs, learn_powers=False, fixed_power=1.0)
        ws = torch.tensor(info_sc["weights"], dtype=torch.float32, device=device).view(10, 1, 1)
        gs = torch.tensor(info_sc["gammas"], dtype=torch.float32, device=device).view(10, 1, 1)
        with torch.no_grad():
            Ks_tr = (ws * torch.exp(-gs * (1.0 - v10_trs).clamp(min=0.0))).sum(dim=0)
            Ks_te = (ws * torch.exp(-gs * (1.0 - v10_tes).clamp(min=0.0))).sum(dim=0)
            Ks_tr.fill_diagonal_(-1.0)
            s_trs_nn = Ks_tr.max(dim=1).values.cpu().numpy()
            s_tes_nn = Ks_te.max(dim=1).values.cpu().numpy()
        tau_s = float(np.percentile(s_trs_nn, 25))
        in_s = s_tes_nn >= tau_s
        out_s = ~in_s
        ad_scaf_rows.append({
            "target": t,
            "tau_25_train": tau_s,
            "ad_coverage": float(in_s.mean()),
            "rmse_in_ad": float(root_mean_squared_error(y_tes[in_s], yp_sc[in_s])) if in_s.any() else float("nan"),
            "rmse_out_ad": float(root_mean_squared_error(y_tes[out_s], yp_sc[out_s])) if out_s.any() else float("nan"),
        })

    df_pair = pd.DataFrame(pair_rows)
    df_pair.to_csv(out_dir / "strict_pairwise_30targets.csv", index=False)
    df_ad = pd.DataFrame(ad_rows)
    df_ad.to_csv(out_dir / "deployable_ad_official_30targets.csv", index=False)
    df_ads = pd.DataFrame(ad_scaf_rows)
    df_ads.to_csv(out_dir / "deployable_ad_scaffold_30targets.csv", index=False)

    # Print Strict Pairwise Stats
    valid_t = df_pair[(df_pair["model"] == "CliffMKL_10V") & (df_pair["n_pairs"] > 0)]
    print(f"\n=== STRICT PAIRWISE CLIFF JUMP (T_ECFP4 >= 0.75 & |Delta y| >= 1.0, ZERO FALLBACK) ===")
    print(f"Qualifying targets: {len(valid_t)}/30 | Total qualifying test pairs: {int(valid_t['n_pairs'].sum())} | Per-target pairs median={valid_t['n_pairs'].median():.0f} (min={valid_t['n_pairs'].min()}, max={valid_t['n_pairs'].max()})")
    print(df_pair.dropna(subset=["strict_delta_rmse"]).groupby("model")[["strict_delta_rmse", "dir_acc"]].mean().sort_values("strict_delta_rmse").round(4).to_string())

    ref = df_pair[df_pair["model"] == "CliffMKL_10V"].dropna(subset=["strict_delta_rmse"]).set_index("target")
    bnames = ["KRR_Uniform_10V", "SVR_All10V", "SVR_RBF", "ACA_MLP"]
    pvals, srows = [], []
    for bn in bnames:
        bd = df_pair[df_pair["model"] == bn].dropna(subset=["strict_delta_rmse"]).set_index("target")
        common = ref.index.intersection(bd.index)
        diff = bd.loc[common, "strict_delta_rmse"].values - ref.loc[common, "strict_delta_rmse"].values
        ci = bootstrap_ci_mean(diff)
        pv = float(wilcoxon(ref.loc[common, "strict_delta_rmse"], bd.loc[common, "strict_delta_rmse"], alternative="two-sided").pvalue)
        pvals.append(pv)
        srows.append({
            "baseline": bn, "n_targets": len(common),
            "delta_rmse": round(float(diff.mean()), 4),
            "ci95": f"[{ci[0]:.4f}, {ci[1]:.4f}]",
            "p_raw": pv, "wins": int((diff > 0).sum()),
        })
    df_pst = pd.DataFrame(srows)
    df_pst["p_holm_m4"] = holm_adjust(np.array(pvals))
    df_pst.to_csv(out_dir / "strict_pairwise_wilcoxon.csv", index=False)
    print(df_pst.to_string(index=False))

    print("\n=== DEPLOYABLE TRAIN-FROZEN OECD AD (OFFICIAL 30 TARGETS) ===")
    print(f"Mean AD Coverage (s_max >= tau_25_train): {df_ad['ad_coverage'].mean()*100:.1f}%")
    print(f"In-AD RMSE:  {df_ad['rmse_in_ad'].mean():.4f}  | Out-of-AD RMSE:  {df_ad['rmse_out_ad'].mean():.4f}")
    print(f"In-AD Cliff: {df_ad['cliff_in_ad'].mean():.4f}  | Out-of-AD Cliff: {df_ad['cliff_out_ad'].mean():.4f}")
    print(f"4 Mutually Exclusive Train-Frozen Quartiles (Q1 lowest -> Q4 highest):")
    print(f"  Q1={df_ad['rmse_q1_lowest'].mean():.4f} -> Q2={df_ad['rmse_q2'].mean():.4f} -> Q3={df_ad['rmse_q3'].mean():.4f} -> Q4={df_ad['rmse_q4_highest'].mean():.4f}")

    print("\n=== DEPLOYABLE TRAIN-FROZEN OECD AD (30-TARGET SCAFFOLD SPLIT, SEED 42) ===")
    print(f"Mean Scaffold AD Coverage: {df_ads['ad_coverage'].mean()*100:.1f}%")
    print(f"Scaffold In-AD RMSE: {df_ads['rmse_in_ad'].mean():.4f} | Scaffold Out-of-AD RMSE: {df_ads['rmse_out_ad'].mean():.4f}")


def run_true_leave_pair_out_sar(device: torch.device, out_dir: Path) -> None:
    """TRUE BLIND Leave-Pair-Out (LPO) validation on Thrombin & Dopamine D3:
    BOTH Ref and Query molecules are removed from training before refitting ALL scalers and CliffMKL-10V!"""
    cb_name = "DeepChem/ChemBERTa-77M-MTR"
    tok = AutoTokenizer.from_pretrained(cb_name)
    cb_model = AutoModel.from_pretrained(cb_name).to(device).eval()

    cases = [
        (
            "CHEMBL204_Ki",
            "Cc1nc(N)ccc1CNC(=O)Cn1c(C)cnc(NCCc2ccccc2)c1=O",
            "Cc1nc(N)ncc1CNC(=O)Cn1c(C)cnc(NCCc2ccccc2)c1=O",
            9.097,
            6.706,
            [
                ("Pyridine (Ref, Blind)", "Cc1nc(N)ccc1CNC(=O)Cn1c(C)cnc(NCCc2ccccc2)c1=O"),
                ("Pyrimidine (Query, Blind)", "Cc1nc(N)ncc1CNC(=O)Cn1c(C)cnc(NCCc2ccccc2)c1=O"),
            ],
        ),
        (
            "CHEMBL234_Ki",
            "C#Cc1cccc(C(=O)NCCCCN2CCN(c3cccc(Cl)c3Cl)CC2)c1",
            "C#Cc1cccc(C(=O)NCCN2CCN(c3cccc(Cl)c3Cl)CC2)c1",
            9.081,
            7.301,
            [
                ("C4 Butyl (Ref, Blind)", "C#Cc1cccc(C(=O)NCCCCN2CCN(c3cccc(Cl)c3Cl)CC2)c1"),
                ("C3 Propyl (Unlabeled CF)", "C#Cc1cccc(C(=O)NCCCN2CCN(c3cccc(Cl)c3Cl)CC2)c1"),
                ("C2 Ethyl (Query, Blind)", "C#Cc1cccc(C(=O)NCCN2CCN(c3cccc(Cl)c3Cl)CC2)c1"),
            ],
        ),
    ]

    lpo_results = []
    for target, smi_ref, smi_qry, y_ref, y_qry, cf_list in cases:
        b = load_or_extract_8views(target, tok, cb_model, device)
        fcfp_all, rdk_all = load_or_extract_extra2v(target, b["smiles"])
        # Canonicalize to guarantee BOTH ref and query are excluded from training!
        c_ref = Chem.MolToSmiles(Chem.MolFromSmiles(smi_ref), canonical=True)
        c_qry = Chem.MolToSmiles(Chem.MolFromSmiles(smi_qry), canonical=True)
        canon_all = np.array([Chem.MolToSmiles(Chem.MolFromSmiles(str(s)), canonical=True) for s in b["smiles"]])
        tr_lpo = b["split_train"] & (canon_all != c_ref) & (canon_all != c_qry)
        removed = int(b["split_train"].sum() - tr_lpo.sum())

        y_tr_np = b["y"][tr_lpo]
        imp = SimpleImputer(strategy="median").fit(b["physchem"][tr_lpo])
        scl = StandardScaler().fit(imp.transform(b["physchem"][tr_lpo]))
        ps_tr = np.clip(scl.transform(imp.transform(b["physchem"][tr_lpo])), -8.0, 8.0).astype(np.float32)

        # Featurize custom queries
        smis = [s for _, s in cf_list]
        e_l, r2_l, r3_l, m_l, f_l, rk_l, ap_l, tt_l, p_l = [], [], [], [], [], [], [], [], []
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
            f_l.append(np.log1p(_FCFP4_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
            rk_l.append(_RDK5_GEN.GetFingerprintAsNumPy(mol).astype(np.float32))
            ap_l.append(np.log1p(_AP_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
            tt_l.append(np.log1p(_TT_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)))
            p_l.append(extract_physchem(mol))
        with torch.no_grad():
            inp = tok(smis, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            out = cb_model(**inp).last_hidden_state
            mk = inp["attention_mask"].unsqueeze(-1).float()
            cb_q = ((out * mk).sum(dim=1) / mk.sum(dim=1).clamp(min=1.0)).cpu().numpy().astype(np.float32)
        ps_q = np.clip(scl.transform(imp.transform(np.stack(p_l))), -8.0, 8.0).astype(np.float32)

        v_tr_l = [torch.tensor(compute_tanimoto_matrix(b["ecfp4"][tr_lpo]), device=device)]
        v_q_l = [torch.tensor(compute_tanimoto_matrix(np.stack(e_l), b["ecfp4"][tr_lpo]), device=device)]
        for k, arr_q in [("r2", np.stack(r2_l)), ("r3", np.stack(r3_l)), ("maccs", np.stack(m_l))]:
            at, aq = torch.tensor(b[k][tr_lpo], device=device), torch.tensor(arr_q, device=device)
            v_tr_l.append(psd_nonneg_cos(at, at))
            v_q_l.append(psd_nonneg_cos(aq, at))
        af, bf = torch.tensor(fcfp_all[tr_lpo], device=device), torch.tensor(np.stack(f_l), device=device)
        v_tr_l.append(psd_nonneg_cos(af, af))
        v_q_l.append(psd_nonneg_cos(bf, af))
        v_tr_l.append(torch.tensor(compute_tanimoto_matrix(rdk_all[tr_lpo]), device=device))
        v_q_l.append(torch.tensor(compute_tanimoto_matrix(np.stack(rk_l), rdk_all[tr_lpo]), device=device))
        for k, arr_q in [("ap", np.stack(ap_l)), ("tt", np.stack(tt_l))]:
            at, aq = torch.tensor(b[k][tr_lpo], device=device), torch.tensor(arr_q, device=device)
            v_tr_l.append(psd_nonneg_cos(at, at))
            v_q_l.append(psd_nonneg_cos(aq, at))
        cbt, cbq = torch.tensor(b["chemberta"][tr_lpo], device=device), torch.tensor(cb_q, device=device)
        v_tr_l.append(psd_shifted_cos(cbt, cbt))
        v_q_l.append(psd_shifted_cos(cbq, cbt))
        pt, pq = torch.tensor(ps_tr, device=device), torch.tensor(ps_q, device=device)
        v_tr_l.append(torch.exp(-torch.cdist(pt, pt).pow(2) / pt.shape[1]))
        v_q_l.append(torch.exp(-torch.cdist(pq, pt).pow(2) / pt.shape[1]))

        yp_lpo, _ = fit_predict_cuspmkl(torch.stack(v_tr_l, dim=0), torch.stack(v_q_l, dim=0), y_tr_np, learn_powers=False, fixed_power=1.0)
        entry = {
            "target": target,
            "train_endpoints_removed": removed,
            "y_ref_true": y_ref,
            "y_qry_true": y_qry,
            "delta_true": round(y_qry - y_ref, 3),
            "delta_lpo_pred": round(float(yp_lpo[-1] - yp_lpo[0]), 3),
            "predictions": [{"label": lbl, "pred_lpo": round(float(p), 3)} for (lbl, _), p in zip(cf_list, yp_lpo)],
        }
        lpo_results.append(entry)
        print(f"LPO BLIND {target} (removed {removed} from train): " + " | ".join([f"{x['label']}={x['pred_lpo']:.3f}" for x in entry["predictions"]]) + f" | PredDelta={entry['delta_lpo_pred']:+.3f} vs True={entry['delta_true']:+.3f}")

    (out_dir / "lpo_blind_sar.json").write_text(json.dumps(lpo_results, indent=2), encoding="utf-8")


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("results_cusp")
    run_strict_pairwise_and_ad(device, out_dir)
    run_true_leave_pair_out_sar(device, out_dir)


if __name__ == "__main__":
    main()
