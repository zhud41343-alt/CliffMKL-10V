"""Download and SHA-256 audit all 30 official MoleculeACE ChEMBL benchmark datasets."""

from __future__ import annotations

import hashlib
import pathlib
import pandas as pd
import requests


def main() -> None:
    api = "https://api.github.com/repos/molML/MoleculeACE/contents/MoleculeACE/Data/benchmark_data"
    r = requests.get(api, timeout=20)
    r.raise_for_status()
    files = sorted([x["name"] for x in r.json() if x["name"].endswith(".csv")])
    print(f"Found {len(files)} official MoleculeACE CSVs", flush=True)

    data_dir = pathlib.Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir = pathlib.Path("results_mkl")
    out_dir.mkdir(parents=True, exist_ok=True)

    base = "https://cdn.jsdelivr.net/gh/molML/MoleculeACE@main/MoleculeACE/Data/benchmark_data/{}"
    rows = []
    for fn in files:
        p = data_dir / fn
        if not p.exists():
            resp = requests.get(base.format(fn), timeout=25)
            resp.raise_for_status()
            p.write_bytes(resp.content)
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        df = pd.read_csv(p)
        rows.append(
            {
                "target": fn.replace(".csv", ""),
                "total": len(df),
                "train": int((df["split"] == "train").sum()),
                "test": int((df["split"] == "test").sum()),
                "test_cliff": int(((df["split"] == "test") & (df["cliff_mol"] == 1)).sum()),
                "sha256_16": h,
            }
        )
    df_a = pd.DataFrame(rows)
    df_a.to_csv(out_dir / "data_audit_30targets.csv", index=False)
    print(df_a.to_string(index=False))
    total_mols = int(df_a["total"].sum())
    print(f"\nTOTAL MOLECULES ACROSS {len(df_a)} TARGETS: {total_mols}")


if __name__ == "__main__":
    main()
