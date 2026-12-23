"""P1 figures and supplement tables for the patients-only criterion analysis (script 269).

    python experiments/270_fig_criterion_patients_only.py --out jne_build_revised/Figs
Out: fig6_validity.pdf, fig8_concepts.pdf in --out; tab_criterion_patients.tex in its parent folder
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import _figstyle_2026 as S  # noqa: E402

AUD = ROOT / "outputs" / "results" / "audit"
NICE = {"rel_theta": "Relative theta", "pdr_frequency": "PDR frequency", "posterior_maximality": "Posterior maximality",
        "asymmetry_alpha": "Alpha asymmetry", "asymmetry_freq": "Frequency asymmetry", "pdr_prominence": "PDR prominence",
        "slowing_ratio": "Slowing ratio", "aperiodic_exponent": "Aperiodic exponent", "pdr_variability": "PDR variability",
        "ap_gradient_alpha": "A-P alpha gradient", "ap_gradient_freq": "A-P frequency gradient",
        "theta_alpha_ratio": "Theta/alpha ratio", "rel_alpha": "Relative alpha", "spectral_edge": "Spectral median",
        "spectral_entropy": "Spectral entropy"}
TASKS = [("CN_vs_AD", "Alzheimer's"), ("CN_vs_dementia", "Dementia"), ("CN_vs_impaired", "Screening"), ("CN_vs_MCI", "Prodromal")]


def validity(plt, d, out):
    pool = d["primary"]["pooled"]; co = d["primary"]["cohorts"]; old = d["gate_all87"]["relative"]
    wide = d["sensitivity"]["wide_band_ds004504_patients"]["cohorts"]["ds004504"]["concepts"]
    names = sorted(pool, key=lambda n: pool[n]["expected_sign"] * pool[n]["rho"]); y = np.arange(len(names))
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 4.3), sharey=True, gridspec_kw={"width_ratios": [0.9, 1.35, 1]})
    for i, n in enumerate(names):
        m, a = abs(wide[n]["rho_cognition"]), abs(wide[n]["rho_artefact"]); bad = wide[n]["williams_p"] < .05 and a > m
        ax[0].plot([m, a], [i, i], color=S.HAIR, lw=1.6, zorder=1)
        ax[0].scatter(m, i, s=17, color=S.SLATE, zorder=3); ax[0].scatter(a, i, s=17, color=S.TERRA if bad else S.STONE, zorder=2)
        s, e = pool[n]["expected_sign"], pool[n]
        lo, hi = sorted(s * v for v in e["ci95"])
        ax[1].plot([lo, hi], [i, i], color=S.SLATE, lw=1.3, zorder=2)
        ax[1].scatter(s * e["rho"], i, s=22, color=S.SLATE, zorder=4)
        ax[1].scatter(s * co["ds004504"]["concepts"][n]["rho_cognition"], i + .24, s=11, marker="s", color=S.PLUM, zorder=3)
        ax[1].scatter(s * co["P-ADIC"]["concepts"][n]["rho_cognition"], i + .24, s=13, marker="^", color=S.SAND, zorder=3)
        ax[1].scatter(s * old[n]["rho_mmse"], i - .24, s=13, marker="D", facecolor="none", edgecolor=S.MUTED, lw=.8, zorder=3)
        ax[2].plot(e["D_ci95"], [i, i], color=S.INK_SOFT, lw=1.3); ax[2].scatter(e["D"], i, s=20, color=S.INK_SOFT, zorder=3)
    ax[0].set_yticks(y); ax[0].set_yticklabels([NICE[n] for n in names]); ax[0].tick_params(axis="y", length=0, labelcolor=S.INK_SOFT)
    for a in ax[1:]:
        a.axvline(0, color=S.MUTED, lw=.8, ls=(0, (2, 2)), zorder=0); a.tick_params(axis="y", length=0)
    for a, t, xl in zip(ax, ["wide bands, 58 patients", "20 Hz ceiling, association with MMSE", "20 Hz ceiling, artefact minus MMSE"],
                        ["absolute association $|\\rho|$", "$\\rho$ with MMSE (positive = expected)", "difference in $\\rho$"]):
        a.set_title(t, loc="left", fontsize=7.4); a.set_xlabel(xl); a.set_ylim(-.7, len(names) - .3); S.hgrid(a, "x")
        a.spines["left"].set_visible(False)
    ax[0].set_xlim(0, 1); ax[1].set_xlim(-.6, .9); ax[2].set_xlim(-.75, .75)
    L = lambda m, c, t, **k: plt.Line2D([], [], ls=k.pop("ls", ""), marker=m, color=c, ms=4, label=t, **k)  # noqa: E731
    ax[0].legend(handles=[L("o", S.SLATE, "with MMSE"), L("o", S.STONE, "with artefact"), L("o", S.TERRA, "artefact-dominated")],
                 loc="upper center", bbox_to_anchor=(.45, -.15), fontsize=6.3)
    ax[1].legend(handles=[L("o", S.SLATE, "patients, pooled (95% CI)", ls="-"), L("s", S.PLUM, "ds004504 patients (58)"),
                          L("^", S.SAND, "P-ADIC patients (42)"), L("D", S.MUTED, "ds004504 with controls (87)", markerfacecolor="none")],
                 loc="upper center", bbox_to_anchor=(.5, -.15), fontsize=6.3)
    ax[2].legend(handles=[L("o", S.INK_SOFT, "patients, pooled (95% CI)", ls="-")], loc="upper center", bbox_to_anchor=(.5, -.15), fontsize=6.3)
    for a, t in zip(ax, "abc"):
        a.annotate(t, (0, 1), xycoords="axes fraction", xytext=(-9, 9), textcoords="offset points", fontsize=9, fontweight="semibold", ha="right")
    fig.subplots_adjust(left=.19, right=.985, top=.92, bottom=.25, wspace=.14)
    fig.savefig(out / "fig6_validity.pdf"); plt.close(fig)


def concepts(plt, d, out):
    prof = json.loads((AUD / "concept_task_profile.json").read_text())["tasks"]; pool = d["primary"]["pooled"]
    names = list(prof["CN_vs_AD"]["concepts"])
    get = lambda k: np.array([[prof[t]["concepts"][n][k] for t, _ in TASKS] for n in names])  # noqa: E731
    imp, sig = get("importance"), get("significant"); o = np.argsort(-imp.max(1)); names = [names[i] for i in o]; imp, sig = imp[o], sig[o]
    rho = np.array([abs(pool[n]["rho"]) for n in names]); best = imp.max(1); k = len(names)
    fig = plt.figure(figsize=(7.2, 4.1)); gs = fig.add_gridspec(1, 2, wspace=.78); ax, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    im = ax.imshow(np.clip(imp, -.02, .15), cmap=S.sequential(plt), vmin=-.02, vmax=.15, aspect="auto")
    for i, j in zip(*np.nonzero(sig)):
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, edgecolor=S.TERRA, lw=1.4, zorder=4))
    ax.set_xticks(range(4)); ax.set_xticklabels([t for _, t in TASKS], fontsize=6.4, rotation=28, ha="right")
    ax.set_yticks(range(k)); ax.set_yticklabels([NICE[n] for n in names], fontsize=6.4); ax.tick_params(length=0, labelcolor=S.INK_SOFT)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("permutation importance by task", loc="left", fontsize=7.6)
    cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.09); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=5.8, length=0)
    cb.ax.set_title("drop in\nAUC", fontsize=5.8, pad=4)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=S.TERRA, lw=1.2, label="95% interval excludes zero")],
              loc="upper center", bbox_to_anchor=(.5, -.17), fontsize=6.2)
    left, right = np.argsort(np.argsort(-rho)), np.argsort(np.argsort(-best, kind="stable"))
    for i, n in enumerate(names):
        c = S.SLATE if pool[n]["association"] == "nominal" else S.MUTED
        b.plot([0, 1], [left[i], right[i]], color=c, lw=1.2, marker="o", ms=3.4)
        b.annotate(f"{NICE[n]} ({rho[i]:.2f})", (0, left[i]), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=6)
        b.annotate("%.3f" % best[i] if best[i] > 1e-9 else "none", (1, right[i]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=6)
    b.set_xlim(-.05, 1.05); b.set_ylim(k - .4, -.6); b.set_yticks([]); b.set_xticks([0, 1]); b.tick_params(length=0, labelcolor=S.INK_SOFT)
    b.set_xticklabels(["rank by $|\\rho|$\nwith MMSE", "rank by largest\nimportance"], fontsize=6.4)
    for s in b.spines.values():
        s.set_visible(False)
    b.set_title("criterion association and contribution", loc="left", fontsize=7.6)
    b.legend(handles=[plt.Line2D([], [], color=S.SLATE, marker="o", ms=3.4, label="MMSE association nominal (unadjusted p < 0.05)"),
                      plt.Line2D([], [], color=S.MUTED, marker="o", ms=3.4, label="MMSE association not shown")],
             loc="upper center", bbox_to_anchor=(.35, -.13), fontsize=6.2)
    for a, t, x in ((ax, "a", -80), (b, "b", -98)):
        a.annotate(t, (0, 1), xycoords="axes fraction", xytext=(x, 9), textcoords="offset points", fontsize=9, fontweight="semibold")
    fig.subplots_adjust(left=.17, right=.95, top=.92, bottom=.2)
    fig.savefig(out / "fig8_concepts.pdf"); plt.close(fig)


def tables(d, out):
    f = lambda v: f"${v:+.2f}$"  # noqa: E731
    iv = lambda c: f"[{c[0]:+.2f}, {c[1]:+.2f}]".replace("-", "$-$").replace("+", "$+$")  # noqa: E731
    pv = lambda p: "$<$0.001" if p < .001 else "1.00" if p > .995 else f"{p:.3f}"  # noqa: E731
    P, C, S_ = d["primary"]["pooled"], d["primary"]["cohorts"], d["sensitivity"]
    A, B = C["ds004504"]["concepts"], C["P-ADIC"]["concepts"]; icc = d["between_session"]["concepts"]
    old, bl = d["gate_all87"]["relative"], S_["brainlat_ad_moca"]["cohorts"]["BrainLat"]["concepts"]

    def tab(label, spec, head, rows, cap, sep="4pt"):
        return ["\\begin{table}[htbp]", "\\centering\\scriptsize", f"\\setlength{{\\tabcolsep}}{{{sep}}}", f"\\caption{{{cap}}}",
                f"\\begin{{tabular}}{{@{{}}{spec}@{{}}}}", "\\toprule", head + " \\\\", "\\midrule",
                *[" & ".join(x) + " \\\\" for x in rows], "\\bottomrule", "\\end{tabular}", f"\\label{{{label}}}", "\\end{table}", ""]
    n = sorted(P, key=lambda k: -P[k]["expected_sign"] * P[k]["rho"]); L = ["% generated by experiments/270_fig_criterion_patients_only.py"]
    L += tab("tab:critpat", "lrlllrrr", "Concept & all 87 & ds004504 (58) & P-ADIC (42) & pooled & $p$ & Holm $p$ & $I^2$",
             [[NICE[k] + ("*" if P[k]["association"] == "nominal" else ""), f(old[k]["rho_mmse"]), f(A[k]["rho_cognition"]) + " " + iv(A[k]["ci95"]), f(B[k]["rho_cognition"]) + " " + iv(B[k]["ci95"]),
               f(P[k]["rho"]) + " " + iv(P[k]["ci95"]), pv(P[k]["p"]), pv(P[k]["p_holm"]), f"{P[k]['I2']:.2f}"] for k in n],
             "Association with MMSE in patients only, 20\\,Hz ceiling. The ds004504 column is a partial Spearman correlation adjusted for "
             "diagnosis (36 Alzheimer's disease, 22 frontotemporal dementia); P-ADIC is 42 patients with Alzheimer's disease; the pooled column is a "
             "random-effects estimate on Fisher's $z$. Brackets are 95\\% intervals, and $I^2$ is the share of variation between the two cohorts. "
             "An asterisk marks a nominal association: the expected direction in both cohorts and unadjusted $p<0.05$. The first column gives the correlation in all 87 "
             "ds004504 subjects, whose 29 controls all score 30.", "3pt")
    L += tab("tab:critart", "lrrrrlrrl", "Concept & \\multicolumn{2}{c}{ds004504: $\\rho$ art., $p$} & \\multicolumn{2}{c}{P-ADIC: $\\rho$ art., $p$} & pooled difference & $p$ & Holm $p$ & Verdict",
             [[NICE[k], f(A[k]["rho_artefact"]), pv(A[k]["williams_p"]), f(B[k]["rho_artefact"]), pv(B[k]["williams_p"]),
               f(P[k]["D"]) + " " + iv(P[k]["D_ci95"]), pv(P[k]["D_p"]), pv(P[k]["D_p_holm"]), P[k]["verdict"]] for k in n],
             "Check 6 in patients only. For each cohort, the correlation with the artefact instrument and the $p$ value of Williams's test against the "
             "correlation with MMSE. The pooled difference is the artefact correlation minus the MMSE correlation, each oriented by a sign fixed "
             "outside these patients (positive: closer to the artefact instrument), with a 95\\% percentile interval from 10{,}000 resamples within cohort and diagnosis.")
    AD, AG, NO = (S_[k]["pooled"] for k in ("ad_only", "age_adjusted", "padic_without_mmse30"))
    L += tab("tab:critsens", "lrrrrrrrr", " & \\multicolumn{2}{c}{AD only (36, 42)} & \\multicolumn{2}{c}{age-adjusted (58, 42)} & \\multicolumn{2}{c}{without MMSE 30 (58, 41)} & MoCA & between-session \\\\\nConcept & $\\rho$ & $p$ & $\\rho$ & $p$ & $\\rho$ & $p$ & BrainLat (25) & ICC (68) [95\\% CI]",
             [[NICE[k], *[x for T in (AD, AG, NO) for x in (f(T[k]["rho"]), pv(T[k]["p"]))], f(bl[k]["rho_cognition"]),
               f"{icc[k]['icc']:.2f} [{icc[k]['ci95'][0]:.2f}, {icc[k]['ci95'][1]:.2f}]"] for k in n],
             "Sensitivity of the pooled MMSE association (unadjusted $p$), the correlation with the Montreal Cognitive Assessment (MoCA) in BrainLat's "
             "patients with Alzheimer's disease, and agreement between two sessions on the same day in 68 subjects of the dementia site (eyes closed and photic stimulation, from the dataset authors' preprocessed files; ICC(3,1), 95\\% bootstrap interval).", "2.4pt")
    am, g = d["amplitude"], d["gate_all87"]["amplitude"]
    L += tab("tab:critamp", "lrrrrlrrl", "Concept (absolute power) & \\multicolumn{2}{c}{all 87: $\\rho$, $p$} & ds004504 & P-ADIC & pooled & $p$ & Holm $p$ & Verdict",
             [[lab, f(g[k]["rho_mmse"]), pv(g[k]["williams_p_script129_formula"]), f(am["cohorts"]["ds004504"]["concepts"][k]["rho_cognition"]),
               f(am["cohorts"]["P-ADIC"]["concepts"][k]["rho_cognition"]), f(am["pooled"][k]["rho"]) + " " + iv(am["pooled"][k]["ci95"]),
               pv(am["pooled"][k]["p"]), pv(am["pooled"][k]["p_holm"]), am["pooled"][k]["verdict"]]
              for k, lab in (("amp_posterior_maximality", "Occipital maximality"), ("amp_ap_gradient_alpha", "Anterior--posterior gradient"), ("amp_asymmetry_alpha", "Left--right asymmetry"))],
             "The amplitude-referenced concepts against MMSE in all 87 ds004504 subjects (with the $p$ value of Williams's test against the artefact instrument) and in patients only. "
             "Holm adjustment is across the three concepts.")
    (out.parent / "tab_criterion_patients.tex").write_text("\n".join(L), encoding="utf-8", newline="\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S.apply(plt); plt.rcParams["pdf.fonttype"] = 42
    d = json.loads((AUD / "criterion_patients_only.json").read_text())
    validity(plt, d, a.out); concepts(plt, d, a.out); tables(d, a.out)


if __name__ == "__main__":
    main()
