"""P1 criterion check (MMSE) in patients only, pooled over ds004504 and P-ADIC.

The published check 4/6 used 87 ds004504 people whose 29 controls all score 30, so it largely repeats the
patient-versus-control contrast. This script follows the plan fixed beforehand (its SHA-256 is recorded in the
output), reproduces the published values first, and stops if they differ.

    python experiments/269_criterion_patients_only.py --plan <00-analysis-plan.md>
Out: outputs/results/audit/criterion_patients_only.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from src.models.v6.concepts import AMPLITUDE_CONCEPT_NAMES, CONCEPT_NAMES, ConceptExtractor, aggregate_subject  # noqa: E402
from src.utils.provenance import write_result  # noqa: E402

FEAT, AUD = ROOT / "outputs" / "harmonised_features", ROOT / "outputs" / "results" / "audit"
NAMES = CONCEPT_NAMES[:15]
I_ART = CONCEPT_NAMES.index("artefact_proxy")
N_BOOT, SEED = 10_000, 269


def _mod(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


R129, R148 = _mod("r129", "129_concept_validity_harmonised.py"), _mod("r148", "148_amplitude_concepts.py")
TABLES = _mod("tables", "_patient_tables.py")


def subjects(folder, keep=None, amp=False):
    d = FEAT / folder
    A = np.load(d / ("window_amp_concepts.npy" if amp else "window_concepts.npy"))
    m = np.load(d / "meta.npz", allow_pickle=False); g = m["groups"].astype(str)
    agg = (lambda a: np.nanmedian(a, axis=0)) if amp else aggregate_subject
    return {s: np.asarray(agg(A[g == s]), float) for s in np.unique(g) if keep is None or keep(s)}, m


# ---------------------------------------------------------------- rank statistics
def ranks_resid(M, Z):
    """Average ranks of each column of M (n, p) with the covariates Z (n, q) regressed out."""
    R = rankdata(M, axis=0)
    X = np.column_stack([np.ones(len(M))] + ([] if Z is None else [Z]))
    return R - X @ np.linalg.lstsq(X, R, rcond=None)[0]


def corr_with(Rx, y):
    y = y - y.mean(0); Rx = Rx - Rx.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return Rx.T @ y / np.sqrt((Rx ** 2).sum(0) * (y ** 2).sum())


def cov(c, age=False):
    """Diagnosis (when it varies), and age ranks when asked."""
    z = [] if len(set(c["dx"])) == 1 else [(c["dx"] == c["dx"][0]).astype(float)]
    if age:
        z.append(rankdata(c["age"]))
    return np.column_stack(z) if z else None


def cohort_corrs(c, age=False):
    Z = cov(c, age); k = 0 if Z is None else Z.shape[1]
    R = ranks_resid(np.column_stack([c["X"], c["art"], c["cog"]]), Z)
    return corr_with(R[:, :-2], R[:, -1]), corr_with(R[:, :-2], R[:, -2]), float(corr_with(R[:, [-2]], R[:, -1])[0]), k


def fisher(r, n, k):
    z, se = np.arctanh(r), np.sqrt(1.06 / (n - 3 - k))
    return z, se, [np.tanh(z - 1.96 * se).tolist(), np.tanh(z + 1.96 * se).tolist()], (2 * norm.sf(abs(z) / se)).tolist()


def pool(zs, ses):
    zs, w = np.array(zs), 1 / np.array(ses) ** 2
    fe = (w * zs).sum() / w.sum(); Q = float((w * (zs - fe) ** 2).sum()); df = len(zs) - 1
    tau2 = max(0.0, (Q - df) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (1 / w + tau2); re, se = (ws * zs).sum() / ws.sum(), ws.sum() ** -0.5
    ci = lambda m, s: [float(np.tanh(m - 1.96 * s)), float(np.tanh(m + 1.96 * s))]  # noqa: E731
    fse = w.sum() ** -0.5
    return {"rho": float(np.tanh(re)), "ci95": ci(re, se), "p": float(2 * norm.sf(abs(re) / se)),
            "fixed_rho": float(np.tanh(fe)), "fixed_ci95": ci(fe, fse), "fixed_p": float(2 * norm.sf(abs(fe) / fse)),
            "Q": Q, "I2": max(0.0, (Q - df) / Q) if Q > 0 else 0.0, "tau2": float(tau2)}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); m = 0.0
    for i, j in enumerate(o):
        m = max(m, (len(p) - i) * p[j]); out[j] = min(1.0, m)
    return out


def williams(r_art, r_mmse, r_am, n):
    """Script 129's orientation: concept so r_art >= 0, criterion so r_mmse >= 0."""
    if r_art < 0:
        r_art, r_mmse = -r_art, -r_mmse
    if r_mmse < 0:
        r_mmse, r_am = -r_mmse, -r_am
    return R129.williams(r_art, r_mmse, r_am, n)


def boot_D(cohorts, s_art, s_cog, rng, weights):
    out = np.zeros((N_BOOT, len(s_art)))
    for c, w in zip(cohorts, weights):
        strata = [np.flatnonzero(c["dx"] == d) for d in sorted(set(c["dx"]))]
        for b in range(N_BOOT):
            i = np.concatenate([rng.choice(s, len(s)) for s in strata])
            cc = {k: v[i] for k, v in c.items() if isinstance(v, np.ndarray)}
            rc, ra, _, _ = cohort_corrs(cc)
            out[b] += w * (s_art * ra - s_cog * rc)
    return out


def analyse(cohorts, names, s_art, s_cog, age=False, boot=True):
    per, zs, ses = {}, [], []
    D = np.zeros(len(names)); W = np.array([len(c["cog"]) - 3 for c in cohorts], float); W /= W.sum()
    for c, w in zip(cohorts, W):
        n = len(c["cog"]); rc, ra, ram, k = cohort_corrs(c, age)
        z, se, _, _ = fisher(rc, n, k); zs.append(z); ses.append(se)
        D += w * (s_art * ra - s_cog * rc)
        per[c["name"]] = {"n": n, "rho_artefact_cognition": ram, "cognition_range": [float(c["cog"].min()), float(c["cog"].max())],
                          "concepts": {}}
        for j, nm in enumerate(names):
            _, _, ci, p = fisher(rc[j], n, k); t, wp = williams(ra[j], rc[j], ram, n - k)
            per[c["name"]]["concepts"][nm] = {"rho_cognition": float(rc[j]), "ci95": ci, "p": p, "rho_artefact": float(ra[j]),
                                              "williams_t": t, "williams_p": wp, "D": float(s_art[j] * ra[j] - s_cog[j] * rc[j])}
    for c in cohorts:  # descriptive, not in the plan
        e = per[c["name"]]["concepts"]
        for nm, h in zip(names, holm([e[nm]["p"] for nm in names])):
            e[nm]["p_holm_within_cohort_unplanned"] = float(h)
    out = {"cohorts": per}
    if len(cohorts) == 1:
        return out
    P = [pool([z[j] for z in zs], ses) for j in range(len(names))]
    ph = holm([p["p"] for p in P])
    if boot:
        B = boot_D(cohorts, s_art, s_cog, np.random.default_rng(SEED), W)
        pd_ = np.array([min(1.0, 2 * (min((B[:, j] <= 0).sum(), (B[:, j] >= 0).sum()) + 1) / (N_BOOT + 1)) for j in range(len(names))])
        dh = holm(pd_)
    out["pooled"] = {}
    for j, nm in enumerate(names):
        e = dict(P[j], p_holm=float(ph[j]), expected_sign=int(s_cog[j]), artefact_sign=int(s_art[j]))
        same = all(np.sign(z[j]) == s_cog[j] for z in zs) and np.sign(e["rho"]) == s_cog[j]
        e["association"] = ("supported" if same and ph[j] < .05 else "nominal" if same and e["p"] < .05 else "not shown")
        if boot:
            lo, hi = np.percentile(B[:, j], [2.5, 97.5])
            e.update(D=float(D[j]), D_ci95=[float(lo), float(hi)], D_p=float(pd_[j]), D_p_holm=float(dh[j]))
            crit, art = hi < 0 and e["association"] != "not shown", lo > 0
            e["verdict"] = ("criterion-dominated" if crit and dh[j] < .05 else "artefact-dominated" if art and dh[j] < .05
                            else "unresolved")
            e["nominal_verdict"] = "criterion-dominated" if crit else "artefact-dominated" if art else "unresolved"
        out["pooled"][nm] = e
    return out


# ---------------------------------------------------------------- between-session agreement
def icc31(A, B):
    """Column-wise ICC(3,1), consistency, for two sessions; arrays (..., n, p)."""
    Y = np.stack([A, B], -1); n = Y.shape[-3]
    g = Y.mean((-3, -1), keepdims=True)
    r = 2 * ((Y.mean(-1, keepdims=True) - g) ** 2).sum((-3, -1)); c = n * ((Y.mean(-3, keepdims=True) - g) ** 2).sum((-3, -1))
    e = ((Y - g) ** 2).sum((-3, -1)) - r - c
    msr, mse = r / (n - 1), e / (n - 1)
    return (msr - mse) / (msr + mse)


def sessions():
    E, _ = subjects("protocol_ecd"); P, _ = subjects("protocol_pho"); ids = sorted(set(E) & set(P))
    A = np.array([E[s][:15] for s in ids]); B = np.array([P[s][:15] for s in ids])
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1); A, B = A[ok], B[ok]
    rng = np.random.default_rng(SEED); v = icc31(A, B)
    bs = np.array([icc31(A[i], B[i]) for i in (rng.integers(0, len(A), len(A)) for _ in range(N_BOOT))])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return {"n": int(len(A)), "statistic": "ICC(3,1)", "median": float(np.median(v)),
            "concepts": {nm: {"icc": float(v[j]), "ci95": [float(lo[j]), float(hi[j])]} for j, nm in enumerate(NAMES)}}


# ---------------------------------------------------------------- main
def gate(X, on, m, y_amp):
    ref = json.loads((AUD / "concept_validity_harmonised_channel_clean.json").read_text())["concepts"]; diffs = []
    art, mm = X[on, I_ART], m[on]
    tab = {}
    for j, nm in enumerate(NAMES):
        r, a, am = R129.spearman(X[on, j], mm), R129.spearman(X[on, j], art), R129.spearman(art, mm)
        t, p = williams(a, r, am, int(on.sum()))
        diffs += [abs(r - ref[nm]["rho_mmse"]), abs(a - ref[nm]["rho_artefact_mmse_sample"]), abs(p - ref[nm]["williams_p"])]
        tab[nm] = {"rho_mmse": r, "rho_artefact": a, "williams_p": p, "verdict": ref[nm]["verdict"]}
    ref = json.loads((AUD / "amplitude_concepts_clean.json").read_text())["arms"]["global"]["concepts"]; amp = {}
    for j, nm in enumerate(AMPLITUDE_CONCEPT_NAMES):
        v = y_amp[on, j]; r, a, am = R148.spearman(v, mm), R148.spearman(v, art), R148.spearman(art, mm)
        _, p_pub = R148.williams_superseded(abs(a), abs(r), am, int(on.sum())); t, p_fix = williams(a, r, am, int(on.sum()))
        diffs += [abs(r - ref[nm]["rho_mmse"]), abs(a - ref[nm]["rho_artefact"]), abs(p_pub - ref[nm].get("williams_p_superseded", ref[nm]["williams_p"]))]
        amp[nm] = {"rho_mmse": r, "rho_artefact": a, "williams_p_published_formula": p_pub, "williams_p_script129_formula": p_fix}
    worst = float(np.max(diffs))  # np.max propagates NaN, so a missing value fails the gate
    print(f"gate: {len(diffs)} values, largest difference from the published all-87 values {worst:.2e}")
    if not worst < 1e-6:
        sys.exit("STOP: published values do not reproduce")
    ctl = json.loads((AUD / "amplitude_concepts_clean.json").read_text())["arms"]["channel"]["concepts"]
    am = R129.spearman(art, mm)  # per-channel scaling arm, script 129's formula on script 148's stored correlations
    control = {nm: {"rho_mmse": e["rho_mmse"], "rho_artefact": e["rho_artefact"],
                    "williams_p": williams(e["rho_artefact"], e["rho_mmse"], am, int(on.sum()))[1]} for nm, e in ctl.items()}
    return {"max_abs_difference": worst, "relative": tab, "amplitude": amp, "amplitude_control_arm": control}


def padic_amplitude(ids):
    """Amplitude concepts for P-ADIC AD with script 148's functions, on the exact windows of padic_channel_clean."""
    import torch
    from src.data.scaling import robust_scale
    m = np.load(FEAT / "padic_channel_clean" / "meta.npz", allow_pickle=False); g, st = m["groups"].astype(str), m["start"]
    ex, out = ConceptExtractor(), {}
    for s in ids:
        d = np.load(TABLES.ALZ / "harmonised" / f"{s}.npy")
        W = np.stack([robust_scale(d[:, a:a + 1024], "global") for a in st[g == s]]).astype(np.float32)
        with torch.no_grad():
            out[s] = np.nanmedian(ex.amplitude_concepts(torch.from_numpy(W)).numpy(), axis=0)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--plan", required=True); a = ap.parse_args()
    sha = hashlib.sha256(Path(a.plan).read_bytes()).hexdigest(); print("plan", sha)
    X, meta = subjects("channel_clean"); g = meta["groups"].astype(str); ids = sorted(X)
    first = {s: i for i, s in reversed(list(enumerate(g)))}
    coh = np.array([str(meta["cohort"][first[s]]) for s in ids]); lab = np.array([str(meta["labels"][first[s]]) for s in ids])
    pt = pd.read_csv(TABLES.ALZ / "datasets" / "openneuro_ds004504_raw" / "participants.tsv", sep="\t").set_index("participant_id")
    mm = pt["MMSE"].astype(float).to_dict()  # the datasets moved out of the project folder after script 129 ran
    M = np.array([X[s] for s in ids]); m87 = np.array([mm.get(s, np.nan) for s in ids]); on = np.isfinite(m87)
    AMP, _ = subjects("global_clean", amp=True); amp = np.array([AMP[s] for s in ids])
    out = {"plan_sha256": sha, "gate_all87": gate(M, on, m87, amp)}

    # signs, from the training cohort only
    ca = coh == "CAUEEG"; dem, cn = np.isin(lab, ["AD", "FTD"]) & ca, (lab == "CN") & ca

    def signs(V, names, base):
        sa = np.array([np.sign(R129.spearman(V[ca, j], M[ca, I_ART])) for j in range(len(names))])
        sd = np.array([np.sign(R129.CLINICAL_DIRECTION.get(b, 0) or R129.cliffs_delta(V[dem, j], V[cn, j])) for j, b in enumerate(base)])
        return sa, -sd
    s_art, s_cog = signs(M, NAMES, NAMES)
    out["signs"] = {"n_caueeg": int(ca.sum()), "cognition": dict(zip(NAMES, s_cog.tolist())), "artefact": dict(zip(NAMES, s_art.tolist()))}

    pid = [s for s in ids if s in pt.index and pt.loc[s, "Group"] in "AF" and np.isfinite(mm.get(s, np.nan))]
    ds = {"name": "ds004504", "X": np.array([X[s][:15] for s in pid]), "art": np.array([X[s][I_ART] for s in pid]),
          "cog": np.array([mm[s] for s in pid]), "dx": np.array([pt.loc[s, "Group"] for s in pid]),
          "age": pt.loc[pid, "Age"].to_numpy(float)}
    PX, _ = subjects("padic_channel_clean", lambda s: "_AD_" in s); qid = sorted(PX)
    md = TABLES.padic_mmse_dates()["AD"]["mmse"]; pm = json.loads((TABLES.CAN / "padic_subject_meta.json").read_text())
    pa = {"name": "P-ADIC", "X": np.array([PX[s][:15] for s in qid]), "art": np.array([PX[s][I_ART] for s in qid]),
          "cog": np.array([md[int(s.rsplit("_", 1)[1])] for s in qid], float), "dx": np.array(["A"] * len(qid)),
          "age": np.array([pm[s]["age"] for s in qid], float)}
    assert len(pid) == 58 and len(qid) == 42 and np.isfinite(ds["X"]).all() and np.isfinite(pa["X"]).all()
    sub = lambda c, k: {q: (v[k] if isinstance(v, np.ndarray) else v) for q, v in c.items()}  # noqa: E731

    out["primary"] = analyse([ds, pa], NAMES, s_art, s_cog)
    S = out["sensitivity"] = {}
    S["ad_only"] = analyse([sub(ds, ds["dx"] == "A"), pa], NAMES, s_art, s_cog, boot=False)
    S["age_adjusted"] = analyse([sub(c, np.isfinite(c["age"])) for c in (ds, pa)], NAMES, s_art, s_cog, age=True, boot=False)
    S["padic_without_mmse30"] = analyse([ds, sub(pa, pa["cog"] < 30)], NAMES, s_art, s_cog, boot=False)
    BX, _ = subjects("brainlat_channel_clean", lambda s: "_AD_" in s); bl = TABLES.brainlat_table()
    bid = [s for s in sorted(BX) if (bl.get(s) or {}).get("moca") is not None]
    S["brainlat_ad_moca"] = analyse([{"name": "BrainLat", "X": np.array([BX[s][:15] for s in bid]), "art": np.array([BX[s][I_ART] for s in bid]),
                                      "cog": np.array([bl[s]["moca"] for s in bid], float), "dx": np.array(["A"] * len(bid))}], NAMES, s_art, s_cog)
    OX, _ = subjects("channel_clean_orig", lambda s: s in set(pid))
    S["wide_band_ds004504_patients"] = analyse([dict(ds, X=np.array([OX[s][:15] for s in pid]), art=np.array([OX[s][I_ART] for s in pid]))],
                                               NAMES, s_art, s_cog)

    # amplitude-referenced concepts
    base = ["posterior_maximality", "ap_gradient_alpha", "asymmetry_alpha"]
    # Set after the plan: the log-ratio form of maximality falls with disease, whereas the rank form rises.
    R148_dir = {"posterior_maximality": -1}
    PA = padic_amplitude(qid)
    sa = np.array([np.sign(R129.spearman(amp[ca, j], M[ca, I_ART])) for j in range(3)])
    sc = np.array([-np.sign(R148_dir.get(b) or R129.CLINICAL_DIRECTION[b] or R129.cliffs_delta(amp[dem, j], amp[cn, j])) for j, b in enumerate(base)])
    out["amplitude"] = analyse([dict(ds, X=np.array([AMP[s] for s in pid])), dict(pa, X=np.array([PA[s] for s in qid]))],
                               AMPLITUDE_CONCEPT_NAMES, sa, sc)

    # validity against use
    prof = json.loads((AUD / "concept_task_profile.json").read_text())["tasks"]; use = {}
    for t, d in prof.items():
        nm = list(d["concepts"]); imp = [d["concepts"][n]["importance"] for n in nm]
        r = spearmanr([abs(out["primary"]["pooled"][n]["rho"]) for n in nm], imp)
        r0 = spearmanr([abs(d["concepts"][n]["rho_mmse"]) for n in nm], imp)
        use[t] = {"n": len(nm), "rho": float(r.statistic), "p": float(r.pvalue), "published_rho": float(r0.statistic), "published_p": float(r0.pvalue)}
    out["validity_vs_use"] = use
    out["between_session"] = sessions()
    write_result(AUD / "criterion_patients_only.json", out, script=Path(__file__).name)

    for sec in ("primary", "amplitude"):
        print(f"\n{sec}: concept, ds004504, P-ADIC, pooled [CI] p pHolm I2 assoc | D [CI] p pHolm verdict (nominal)")
        for n, e in out[sec]["pooled"].items():
            c = [out[sec]["cohorts"][k]["concepts"][n] for k in ("ds004504", "P-ADIC")]
            print(f"{n:25s}{c[0]['rho_cognition']:+.2f} {c[1]['rho_cognition']:+.2f} {e['rho']:+.2f} [{e['ci95'][0]:+.2f},{e['ci95'][1]:+.2f}] {e['p']:.4f} {e['p_holm']:.3f} "
                  f"{e['I2']:.2f} {e['association']:9s}| {e['D']:+.2f} [{e['D_ci95'][0]:+.2f},{e['D_ci95'][1]:+.2f}] {e['D_p']:.4f} {e['D_p_holm']:.3f} {e['verdict']} ({e['nominal_verdict']}) W {c[0]['williams_p']:.3f} {c[1]['williams_p']:.3f}")
    print(json.dumps({"amp87": out["gate_all87"]["amplitude"], "use": use, "icc": {k: round(v["icc"], 2) for k, v in out["between_session"]["concepts"].items()},
                      "icc_median": out["between_session"]["median"], "n": out["between_session"]["n"]}, indent=0))


if __name__ == "__main__":
    main()
