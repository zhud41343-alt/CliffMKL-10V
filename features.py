"""Molecular feature extraction, graph construction, and scaffold splitting for CliffDiff."""

from __future__ import annotations

import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, BRICS, Descriptors, MACCSkeys, QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

CORE_TARGETS: List[str] = [
    "CHEMBL204_Ki",
    "CHEMBL214_Ki",
    "CHEMBL234_Ki",
    "CHEMBL235_EC50",
    "CHEMBL237_Ki",
    "CHEMBL244_Ki",
    "CHEMBL262_Ki",
    "CHEMBL2971_Ki",
]

EXTERNAL_TARGETS: List[str] = [
    "CHEMBL1871_Ki",
    "CHEMBL218_EC50",
]

TARGET_META: Dict[str, Tuple[str, str]] = {
    "CHEMBL204_Ki": ("Thrombin (F2)", "Serine Protease"),
    "CHEMBL214_Ki": ("Serotonin 5-HT1A", "GPCR"),
    "CHEMBL234_Ki": ("Dopamine D3", "GPCR"),
    "CHEMBL235_EC50": ("PPAR-gamma", "Nuclear Receptor"),
    "CHEMBL237_Ki": ("Kappa Opioid (KOR)", "GPCR"),
    "CHEMBL244_Ki": ("Coagulation Factor Xa", "Serine Protease"),
    "CHEMBL262_Ki": ("GSK-3beta", "Kinase"),
    "CHEMBL2971_Ki": ("JAK2 Tyrosine Kinase", "Kinase"),
    "CHEMBL1871_Ki": ("Androgen Receptor", "Nuclear Receptor"),
    "CHEMBL218_EC50": ("Cannabinoid CB1", "GPCR"),
}

ATOM_SYMBOLS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B"]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
]

_MORGAN_BIN_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_MORGAN_CNT_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_MORGAN_CNT_R3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)


def _one_hot(value, choices) -> List[float]:
    vec = [0.0] * (len(choices) + 1)
    try:
        idx = choices.index(value)
    except ValueError:
        idx = len(choices)
    vec[idx] = 1.0
    return vec


def _extract_physchem(mol: Chem.Mol) -> np.ndarray:
    vals = [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.FractionCSP3(mol),
        float(mol.GetNumHeavyAtoms()),
        Descriptors.RingCount(mol),
        Descriptors.NumAromaticRings(mol),
        Descriptors.NumAliphaticRings(mol),
        Descriptors.NumSaturatedRings(mol),
        Descriptors.NumHeteroatoms(mol),
        Descriptors.LabuteASA(mol),
        Descriptors.BertzCT(mol),
        Descriptors.BalabanJ(mol),
        Descriptors.HallKierAlpha(mol),
        Descriptors.Kappa1(mol),
        Descriptors.Kappa2(mol),
        Descriptors.MolMR(mol),
        QED.qed(mol),
        Descriptors.MaxAbsPartialCharge(mol),
    ]
    arr = np.asarray(vals, dtype=np.float32)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _extract_fingerprints(mol: Chem.Mol) -> Tuple[np.ndarray, np.ndarray]:
    ecfp4_bin = _MORGAN_BIN_R2.GetFingerprintAsNumPy(mol).astype(np.float32)
    cnt_r2 = np.log1p(_MORGAN_CNT_R2.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    cnt_r3 = np.log1p(_MORGAN_CNT_R3.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    maccs_bv = MACCSkeys.GenMACCSKeys(mol)
    maccs = np.zeros((167,), dtype=np.float32)
    for idx in maccs_bv.GetOnBits():
        if idx < 167:
            maccs[idx] = 1.0
    fp_multi = np.concatenate([cnt_r2, cnt_r3, maccs], axis=0).astype(np.float32)
    return ecfp4_bin, fp_multi


def _extract_graph(mol: Chem.Mol, max_atoms: int = 80) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        AllChem.ComputeGasteigerCharges(mol)
    except Exception:
        pass

    brics_atoms = set()
    try:
        for (a1, a2), _ in BRICS.FindBRICSBonds(mol):
            brics_atoms.add(a1)
            brics_atoms.add(a2)
    except Exception:
        pass

    n_atoms = min(mol.GetNumAtoms(), max_atoms)
    atom_dim = 40
    node_feat = np.zeros((max_atoms, atom_dim), dtype=np.float32)
    adj = np.zeros((max_atoms, max_atoms), dtype=np.float32)
    node_mask = np.zeros((max_atoms,), dtype=np.float32)

    for i in range(n_atoms):
        atom = mol.GetAtomWithIdx(i)
        sym = _one_hot(atom.GetSymbol(), ATOM_SYMBOLS)  # 11
        deg = _one_hot(min(atom.GetDegree(), 5), [0, 1, 2, 3, 4, 5])  # 7
        chg = _one_hot(atom.GetFormalCharge(), [-1, 0, 1])  # 4
        hyb = _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)  # 5
        arom = [1.0 if atom.GetIsAromatic() else 0.0]  # 1
        nhs = _one_hot(min(atom.GetTotalNumHs(), 4), [0, 1, 2, 3, 4])  # 6
        in_ring = [1.0 if atom.IsInRing() else 0.0]  # 1
        ring_sz = [1.0 if atom.IsInRingSize(sz) else 0.0 for sz in (5, 6)]  # 2
        try:
            g_chg = float(atom.GetProp("_GasteigerCharge"))
            if not np.isfinite(g_chg):
                g_chg = 0.0
        except Exception:
            g_chg = 0.0
        g_chg = float(np.clip(g_chg, -1.0, 1.0))
        is_brics = 1.0 if i in brics_atoms else 0.0
        mass_norm = float(atom.GetMass()) / 100.0
        feat = sym + deg + chg + hyb + arom + nhs + in_ring + ring_sz + [g_chg, is_brics, mass_norm]
        node_feat[i, : len(feat)] = np.asarray(feat, dtype=np.float32)
        node_mask[i] = 1.0

    bond_weight_map = {
        Chem.rdchem.BondType.SINGLE: 1.0,
        Chem.rdchem.BondType.AROMATIC: 1.5,
        Chem.rdchem.BondType.DOUBLE: 2.0,
        Chem.rdchem.BondType.TRIPLE: 3.0,
    }
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        if u < max_atoms and v < max_atoms:
            w = bond_weight_map.get(bond.GetBondType(), 1.0)
            adj[u, v] = w
            adj[v, u] = w

    return node_feat, adj, node_mask


def load_target_data(
    target_name: str,
    data_dir: str | Path = "data",
    cache_dir: str | Path = "data/cache",
    max_atoms: int = 80,
) -> Dict[str, np.ndarray]:
    """Load MoleculeACE target CSV and extract/cache molecular fingerprints, descriptors, and graphs."""
    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{target_name}_ma{max_atoms}.npz"

    if cache_path.exists():
        loaded = np.load(cache_path, allow_pickle=True)
        return {k: loaded[k] for k in loaded.files}

    csv_path = data_dir / f"{target_name}.csv"
    df = pd.read_csv(csv_path)

    smiles_list: List[str] = []
    y_list: List[float] = []
    cliff_list: List[int] = []
    train_list: List[bool] = []
    ecfp4_list: List[np.ndarray] = []
    fpmulti_list: List[np.ndarray] = []
    physchem_list: List[np.ndarray] = []
    node_list: List[np.ndarray] = []
    adj_list: List[np.ndarray] = []
    mask_list: List[np.ndarray] = []

    y_col = "y [pEC50/pKi]" if "y [pEC50/pKi]" in df.columns else "y"

    for _, row in df.iterrows():
        smi = str(row["smiles"])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        ecfp4_bin, fp_multi = _extract_fingerprints(mol)
        physchem = _extract_physchem(mol)
        nf, adj, nm = _extract_graph(mol, max_atoms=max_atoms)

        smiles_list.append(smi)
        y_list.append(float(row[y_col]))
        cliff_list.append(int(row["cliff_mol"]))
        train_list.append(str(row["split"]).strip().lower() == "train")
        ecfp4_list.append(ecfp4_bin)
        fpmulti_list.append(fp_multi)
        physchem_list.append(physchem)
        node_list.append(nf)
        adj_list.append(adj)
        mask_list.append(nm)

    bundle = {
        "smiles": np.asarray(smiles_list, dtype=object),
        "y": np.asarray(y_list, dtype=np.float32),
        "cliff_mol": np.asarray(cliff_list, dtype=np.int64),
        "split_train": np.asarray(train_list, dtype=bool),
        "ecfp4_bin": np.stack(ecfp4_list, axis=0).astype(np.float32),
        "fp_multi": np.stack(fpmulti_list, axis=0).astype(np.float32),
        "physchem": np.stack(physchem_list, axis=0).astype(np.float32),
        "node_feat": np.stack(node_list, axis=0).astype(np.float32),
        "adj": np.stack(adj_list, axis=0).astype(np.float32),
        "node_mask": np.stack(mask_list, axis=0).astype(np.float32),
    }
    np.savez_compressed(cache_path, **bundle)
    return bundle


def compute_tanimoto_matrix(ecfp4_a: np.ndarray, ecfp4_b: np.ndarray | None = None) -> np.ndarray:
    """Fast exact Tanimoto similarity matrix on binary ECFP4 arrays."""
    a = np.asarray(ecfp4_a, dtype=np.float32)
    b = a if ecfp4_b is None else np.asarray(ecfp4_b, dtype=np.float32)
    dot = a @ b.T
    na = a.sum(axis=1, keepdims=True)
    nb = b.sum(axis=1, keepdims=True).T
    return (dot / (na + nb - dot + 1e-8)).astype(np.float32)


def bemis_murcko_scaffold_split(
    smiles_list: np.ndarray | List[str],
    test_frac: float = 0.2,
    seed: int = 42,
) -> np.ndarray:
    """Strict Bemis-Murcko scaffold split ensuring zero scaffold overlap between train and test."""
    scaffolds: Dict[str, List[int]] = defaultdict(list)
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            scaf = f"invalid_{idx}"
        else:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if not scaf:
                scaf = f"acyclic_{idx}"
        scaffolds[scaf].append(idx)

    rng = np.random.RandomState(seed)
    groups = list(scaffolds.values())
    # Sort largest scaffolds first for deterministic balance, with seeded tie-breaking
    order = rng.permutation(len(groups))
    groups = [groups[i] for i in order]
    groups.sort(key=len, reverse=True)

    n_total = len(smiles_list)
    n_test_target = int(round(n_total * test_frac))
    test_indices: List[int] = []
    train_indices: List[int] = []

    # Assign medium/smaller scaffolds to test until quota is reached (standard DeepChem/TDC protocol)
    for grp in reversed(groups):
        if len(test_indices) + len(grp) <= n_test_target or len(test_indices) < int(0.85 * n_test_target):
            if len(test_indices) < n_test_target:
                test_indices.extend(grp)
            else:
                train_indices.extend(grp)
        else:
            train_indices.extend(grp)

    train_mask = np.zeros((n_total,), dtype=bool)
    train_mask[train_indices] = True
    return train_mask
