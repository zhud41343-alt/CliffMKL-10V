# CliffMKL-10V / CuspMKL

Official implementation and frozen 30-target MoleculeACE + external MoleculeNet benchmark results for:

> **Provably Positive Semi-Definite Multi-View Kernel Learning for Activity-Cliff Molecular Potency Prediction**  
> Author: **Yuda Zhu** (School of Computer Science and Artificial Intelligence, Aliyun School of Big Data, School of Software, Changzhou University, Changzhou 213164, China; Contact: `2400980334@smail.cczu.edu.cn`)

## Highlights
- **10 Provably PSD Chemical Views**: ECFP4, Morgan counts ($r=2,3$), MACCS, pharmacophore-invariant FCFP4, subgraph-path RDKFP (`maxPath=5`), 2D AtomPair, Topological Torsion, frozen attention-masked `DeepChem/ChemBERTa-77M-MTR` via shifted cosine kernel $S_9 = (1 + \cos)/2$, and 22 standardized RDKit physicochemical descriptors (RBF).
- **Schoenberg Fractional-Power Kernel Mixture**: $K = \sum_v w_v \exp(-\gamma_v (1 - S_v)^p)$ ($p = 1$ for **CliffMKL-10V**; $p \in (0.40, 1.0)$ for **CuspMKL**), unconditionally PSD by Schoenberg's theorem (1938) and empirically verified strictly positive definite across all 30 targets ($\lambda_{\min}(K) \in [1.36\times 10^{-3}, 7.27\times 10^{-2}]$).
- **Full 30-Target MoleculeACE Benchmark (48,714 records, 16 models / 14 baselines)**: **CliffMKL-10V** ranks #1 on every macro-averaged metric (**0.6246** overall RMSE, **0.7174** cliff RMSE, **0.7100** $R^2$, **0.8348** Spearman), achieving two-sided Holm-corrected ($m=14$) overall RMSE gains over all 14 baselines—including identical-10-view `KRR-Uniform-10V` ($p_{\text{Holm}} = 1.9\times 10^{-3}$, 23/30 wins), `SVR-All10V`, CV-tuned `SVR-RBF`, and 3-layer molecular graph networks (`MPNN`, `ACA-MPNN`).
- **Strict Pairwise $\Delta\mathrm{pActivity}$ Cliff Jumps (Zero Fallback, $n=29$ targets, 526 test pairs)**: **CliffMKL-10V** achieves the highest descriptive direction accuracy (**84.19%**) and significantly lowers pairwise cliff-jump RMSE vs. `KRR-Uniform-10V` (`1.1637` vs. `1.1743`, $p_{\text{Holm}} = 0.0155$, 22/29 wins) and `SVR-RBF` ($p_{\text{Holm}} = 0.0172$, 21/29 wins).
- **90 Zero-Scaffold-Overlap Splits (30 targets × 3 seeds)**: **CuspMKL** attains the top descriptive rank on all 5 metrics (**0.7625** overall / **0.8040** cliff RMSE).
- **External Benchmark Validation (Frozen Training Protocol)**: On MoleculeNet `BACE-1` ($N=1{,}513$) and AstraZeneca `Lipophilicity` ($N=4{,}200$), **CliffMKL-10V** achieves the lowest cliff RMSE across all splits and outperforms `KRR-Uniform-10V` by up to **0.0152** overall and **0.0278** property-cliff RMSE.
- **Deployable Train-Frozen OECD Applicability Domain & Blind Leave-Pair-Out SAR**: Train-frozen threshold $\tau_{0.25,t}$ separates 4 mutually exclusive quartiles monotonically (`Q1=0.7980 -> Q2=0.5994 -> Q3=0.5509 -> Q4=0.4945`; unseen scaffolds `0.6057` vs. `0.8383`), and blind Leave-Pair-Out reproduces a 246-fold Thrombin cliff within **0.005** log units ($\Delta\hat{y}_{\text{LPO}} = -2.386$ vs. $-2.391$).

## Environment
- Python 3.11+, RDKit 2026.09.3, PyTorch 2.6.0+cu124, Transformers 5.20.2, scikit-learn 1.8.0, SciPy 1.17.1, XGBoost 3.2.0, LightGBM 4.7.0
- Hardware: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)

## Complete Reproduction Order
```bash
python download_all_30.py
python run_cliffmkl_30targets.py
python run_cliffmkl_v2_upgrade.py
python run_cuspmkl_30targets.py
python upgrade_jcamd_rigor.py
python run_gnn_and_external.py
python analyze_cusp_results.py
python make_jmgm_ad_and_ga.py
python generate_cusp_figures.py
```
