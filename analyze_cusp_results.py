import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from run_cliffmkl_v2_upgrade import bootstrap_ci_mean, holm_adjust

df = pd.read_csv("results_cusp/benchmark_30targets.csv")
targets = sorted(df["target"].unique())

print("=== GRAND 30-TARGET BENCHMARK MEANS ===")
print(df.groupby("model")[["rmse_all", "rmse_cliff", "rmse_noncliff", "r2", "spearman", "time_sec"]].mean().sort_values("rmse_all").round(4).to_string())

print("\n=== CliffMKL-10V (SmoothMKL_10V) VS ALL BASELINES (TWO-SIDED HOLM, m=12) ===")
cd = df[df["model"] == "SmoothMKL_10V"].set_index("target").loc[targets]
rows = []
for m in [x for x in df["model"].unique() if x not in ("SmoothMKL_10V", "CuspMKL")]:
    ba = df[df["model"] == m].set_index("target").loc[targets]
    da = ba["rmse_all"].values - cd["rmse_all"].values
    dc = ba["rmse_cliff"].values - cd["rmse_cliff"].values
    ci_a = bootstrap_ci_mean(da)
    ci_c = bootstrap_ci_mean(dc)
    rows.append({
        "baseline": m,
        "d_all": round(float(da.mean()), 4),
        "ci_all": f"[{ci_a[0]:.4f}, {ci_a[1]:.4f}]",
        "dz_all": round(float(da.mean() / (da.std(ddof=1) + 1e-12)), 2),
        "p_all": float(wilcoxon(cd["rmse_all"], ba["rmse_all"], alternative="two-sided").pvalue),
        "w_all": int((da > 0).sum()),
        "d_cliff": round(float(dc.mean()), 4),
        "ci_cliff": f"[{ci_c[0]:.4f}, {ci_c[1]:.4f}]",
        "dz_cliff": round(float(dc.mean() / (dc.std(ddof=1) + 1e-12)), 2),
        "p_cliff": float(wilcoxon(cd["rmse_cliff"], ba["rmse_cliff"], alternative="two-sided").pvalue),
        "w_cliff": int((dc > 0).sum()),
    })
st = pd.DataFrame(rows)
st["p_all_holm"] = holm_adjust(st["p_all"].values)
st["p_cliff_holm"] = holm_adjust(st["p_cliff"].values)
st.to_csv("results_cusp/wilcoxon_smooth10v_30targets.csv", index=False)
print(st.sort_values("d_all")[["baseline", "d_all", "ci_all", "dz_all", "p_all_holm", "w_all", "d_cliff", "dz_cliff", "p_cliff_holm", "w_cliff"]].to_string(index=False))

print("\n=== PAIRWISE DELTA-pKi WILCOXON (CuspMKL vs others) ===")
dp = pd.read_csv("results_cusp/pairwise_delta_30targets.csv").dropna()
c_p = dp[dp["model"] == "CuspMKL"].set_index("target")
s_p = dp[dp["model"] == "SmoothMKL_10V"].set_index("target")
for ref_name, ref_df in [("CuspMKL", c_p), ("SmoothMKL_10V", s_p)]:
    print(f"--- Reference: {ref_name} (mean={ref_df['delta_pki_rmse'].mean():.4f}) ---")
    for m in ["KRR_Uniform_10V", "SVR_All10V", "SVR_RBF", "ACA_MLP"]:
        b_p = dp[dp["model"] == m].set_index("target")
        common = ref_df.index.intersection(b_p.index)
        diff = b_p.loc[common, "delta_pki_rmse"].values - ref_df.loc[common, "delta_pki_rmse"].values
        pv = float(wilcoxon(ref_df.loc[common, "delta_pki_rmse"].values, b_p.loc[common, "delta_pki_rmse"].values, alternative="two-sided").pvalue)
        print(f"  vs {m:16s} (n={len(common)}): base={b_p.loc[common, 'delta_pki_rmse'].mean():.4f} | diff={diff.mean():+.4f} | p_2s={pv:.3e} | wins={(diff>0).sum()}/{len(common)}")

w = pd.read_csv("results_cusp/learned_params_30targets.csv")
wcols = [c for c in w.columns if c.startswith("w_")]
print("\n=== LEARNED 10-VIEW WEIGHTS (MEAN +- SD) ===")
print(pd.DataFrame({"mean": w[wcols].mean(), "sd": w[wcols].std()}).sort_values("mean", ascending=False).round(4).to_string())

print("\n=== SAR COUNTERFACTUALS ===")
print(open("results_cusp/sar_counterfactuals.json").read())
