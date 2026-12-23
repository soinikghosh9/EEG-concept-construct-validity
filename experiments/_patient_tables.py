"""Clinical tables read by script 269: P-ADIC MMSE and BrainLat MoCA, from the public releases.

Set ALZ_ROOT to the folder that holds `datasets/` and the cleaned recordings in `harmonised/`.
"""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAN = ROOT / "outputs" / "results" / "canonical"
ALZ = Path(os.environ.get("ALZ_ROOT", ROOT))
BLAT = ALZ / "datasets" / "BrainLat Data" / "brainlat"


def brainlat_table():
    import pandas as pd
    rows = []
    for g, tag in (("HC", "CN"), ("AD", "AD"), ("bvFTD", "FTD")):
        d = pd.read_csv(BLAT / f"Demographics_{g}_EEG_data.csv").drop_duplicates("id EEG")
        c = pd.read_csv(BLAT / f"Cognition_{g}_EEG_data.csv")[["id EEG", "moca_total"]].drop_duplicates("id EEG")
        d = d.merge(c, on="id EEG", how="left")
        for _, r in d.iterrows():
            ctry = str(r["path"]).split("/")[-1]
            rows.append((f"BRAINLAT_{tag}_{r['id EEG']}",
                         {"country": ctry if ctry in ("AR", "CL") else None,
                          "sex_female": (None if pd.isna(r["sex"]) else int(r["sex"]) == 0),
                          "age": None if pd.isna(r["Age"]) else float(r["Age"]),
                          "education": None if pd.isna(r["years_education"]) else float(r["years_education"]),
                          "moca": None if pd.isna(r["moca_total"]) else float(r["moca_total"])}))
    return dict(rows)


def padic_mmse_dates():
    import h5py
    P = ALZ / "datasets" / "P-ADIC"
    out = {}
    for f, s, grp in (("p-adic alz/alz_c1_new.mat", "alz_r", "AD"), ("p-adic mci/mci_c1_new.mat", "mci_r", "MCI")):
        with h5py.File(P / f, "r") as h:
            g = h[s]; mm, dd = [], []
            for j in range(g["m"].shape[1]):
                a = np.array(h[g["m"][0][j]]).ravel()
                mm.append(float(a[0]) if a.size and a.dtype != np.uint64 else np.nan)
                d = h[g["eegdate"][0][j]]; arr = np.array(d).ravel()
                dd.append("".join(map(chr, arr)) if d.dtype == np.uint16 else "")
        out[grp] = {"mmse": mm, "dates": dd}
    return out
