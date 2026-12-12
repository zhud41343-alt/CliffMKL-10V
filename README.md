# CliffMKL-10V / CuspMKL

Official implementation and frozen 30-target MoleculeACE benchmark results for:

> **Provably Positive Semi-Definite Multi-View Kernel Learning for Activity-Cliff Molecular Potency Prediction**  
> Author: **Yuda Zhu** (School of Computer Science and Artificial Intelligence, Aliyun School of Big Data, School of Software, Changzhou University, Changzhou 213164, China; Contact: `2400980334@smail.cczu.edu.cn`)

## Highlights
- **10 Provably PSD Chemical Views**: ECFP4, Morgan counts ($r=2,3$), MACCS, pharmacophore-invariant FCFP4, subgraph-path RDKFP (`maxPath=5`), 2D AtomPair, Topological Torsion, frozen attention-masked `DeepChem/ChemBERTa-77M-MTR` via shifted cosine kernel $S_9 = (1 + \cos)/2$, and 22 standardized RDKit physicochemical descriptors (RBF).
- **Schoenberg Fractional-Power Kernel Mixture**: $K = \sum_v w_v \exp(-\gamma_v (1 - S_v)^p)$ ($p = 1$ for **CliffMKL-10V**; $p \in (0.40, 1.0)$ for **CuspMKL**), unconditionally PSD by Schoenberg's theorem (1938) and empirically verified strictly positive definite across all 30 targets ($\lambda_{\min}(K) \in [1.41\times 10^{-3}, 7.29\times 10^{-2}]$).
- **Full 30-Target MoleculeACE Results (48,714 records)**: **CliffMKL-10V** ranks #1 on all macro-averaged metrics (**0.6246** overall RMSE, **0.7174** cliff RMSE, **0.7100** $R^2$, **0.8348** Spearman), beating all 12 baselines (including identical-10-view `KRR-Uniform-10V`, $p_{\text{Holm}} = 1.9\times 10^{-3}$, 23/30 wins) and significantly reducing pairwise $\Delta\mathrm{pActivity}$ cliff-jump error ($p_{\text{Holm}} = 0.044$, 22/30 wins).
- **90 Zero-Scaffold-Overlap Splits (30 targets × 3 seeds)**: **CuspMKL** attains the top descriptive rank on all 5 metrics (**0.7625** overall / **0.8040** cliff RMSE).
- **OECD Applicability Domain**: Native max-kernel similarity $s_{\max}$ inversely correlates with absolute error on **30/30 targets** (High-AD Top-25% RMSE = **0.4990**, In-AD Top-75% = **0.5539**, Out-of-AD Bottom-25% = **0.7971**).

## Environment
- Python 3.11+, RDKit 2026.09.3, PyTorch 2.6.0+cu124, Transformers 5.20.2, scikit-learn 1.8.0, SciPy 1.17.1, XGBoost 3.2.0, LightGBM 4.7.0
- Hardware: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)

## Quick Reproduction
```bash
python download_all_30.py
python run_cliffmkl_30targets.py
python run_cliffmkl_v2_upgrade.py
python run_cuspmkl_30targets.py
python analyze_cusp_results.py
python make_jmgm_ad_and_ga.py
python generate_cusp_figures.py
```

## Included Files
- Complete source scripts (`download_all_30.py`, `features.py`, `run_cliffmkl_30targets.py`, `run_cliffmkl_v2_upgrade.py`, `run_cuspmkl_30targets.py`, `analyze_cusp_results.py`, `make_jmgm_ad_and_ga.py`, `generate_cusp_figures.py`)
- All 10 frozen 30-target result CSVs & SAR JSON (`benchmark_30targets.csv`, `wilcoxon_smooth10v_30targets.csv`, `ablation_30targets.csv`, `scaffold_30targets_3seeds.csv`, `pairwise_delta_30targets.csv`, `psd_audit_30targets.csv`, `applicability_domain_30targets.csv`, `sensitivity_30targets.csv`, `learned_params_30targets.csv`, `data_audit_30targets.csv`, `sar_counterfactuals.json`)
- Bundled archive: `CliffMKL10V_Reproducibility_Package.zip`
