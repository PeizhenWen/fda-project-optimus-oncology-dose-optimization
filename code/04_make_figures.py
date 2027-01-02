#!/usr/bin/env python3
"""
Project Optimus Oncology Dose-Optimization Audit — release Pure Vector PDF Figure Generator 
Strict 3F+2T main layout (Figure_1..Figure_3) + 2 Supplementary Figures (eFigure 1..2 -> Figure_S1..Figure_S2).
170.00 mm width, TrueType vector PDF (Type 3 = 0), zero code leaks, JAMA no-leading-zero P values,
zero label truncation, zero legend/bar overlap, min font >= 6.0 pt.
"""
import json
import re
import shutil
import subprocess
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
RES_DIR = BASE / "_WORK" / "03_results"
FIG_DIR = BASE / "_WORK" / "04_figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG = FIG_DIR
for d in (FIG_DIR, PREV_DIR, SUB_FIG):
    d.mkdir(parents=True, exist_ok=True)

RES = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))
DF_Q = pd.read_csv(RES_DIR / "p14_quarterly_its.csv")
DF_NME = pd.read_csv(RES_DIR / "p14_layerB_nme_tolerability.csv")
DF_MV = pd.read_csv(RES_DIR / "p14_multiverse_twfe_specs.csv")

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#1A1A1A",
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
})

MM = 1.0 / 25.4
W_IN = 170.0 * MM
C_NAVY = "#00468B"
C_TEAL = "#0099B4"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_RED = "#AD002A"
C_SLATE = "#64748B"
C_LIGHT = "#94A3B8"


def fmt_jama_p(p: float) -> str:
    if p < 0.001:
        return "P < .001"
    if p < 0.01:
        return f"P = {p:.3f}".replace("0.", ".")
    return f"P = {p:.2f}".replace("0.", ".")


def save_fig(fig, stem: str, is_main: bool = True):
    pdf_p = FIG_DIR / f"{stem}.pdf"
    fig.savefig(pdf_p, format="pdf", dpi=300)
    plt.close(fig)
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_p), str(PREV_DIR / stem)],
        check=True,
    )
    print(f"  [SAVED] {pdf_p.name} ({pdf_p.stat().st_size:,} B)")


def panel_tag(fig, x: float, y: float, txt: str):
    fig.text(x, y, txt, fontsize=10.5, fontweight="bold", ha="left", va="top", color="#000000")


# ==============================================================================
# FIGURE 1: Longitudinal Quarterly Adoption (Incl. Strict-RDO Control Strip) & Event Study
# ==============================================================================
def make_figure_1():
    H_IN = 132.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs_left = fig.add_gridspec(2, 1, left=0.088, right=0.475, top=0.77, bottom=0.135, height_ratios=[1.45, 0.95], hspace=0.22)
    gs_right = fig.add_gridspec(1, 1, left=0.575, right=0.975, top=0.77, bottom=0.135)
    ax_a1 = fig.add_subplot(gs_left[0, 0])
    ax_a2 = fig.add_subplot(gs_left[1, 0], sharex=ax_a1)
    ax_b = fig.add_subplot(gs_right[0, 0])
    panel_tag(fig, 0.015, 0.975, "A")
    panel_tag(fig, 0.505, 0.975, "B")

    la = RES["layerA_cohort"]
    q = DF_Q.sort_values("q_idx").reset_index(drop=True)
    qs = q["q_idx"].values
    opt_q = int(q.loc[q["quarter"] == "2022Q1", "q_idx"].iloc[0])

    ax_a1.axvline(opt_q, color=C_RED, lw=0.95, ls="--", zorder=1)
    ax_a1.text(opt_q + 0.6, 4.75, "Project Optimus\n(2022 Q1)", fontsize=6.3, color=C_RED, va="top", fontweight="bold")
    ax_a1.plot(qs, q["onc_exp_opt_pct"], color=C_NAVY, lw=1.8, marker="o", ms=2.2, label="Oncology: Explicit Dose Optimization (%)")
    ax_a1.plot(qs, q["onc_rdo_pct"], color=C_TEAL, lw=1.45, marker="s", ms=2.0, label="Oncology: Strict Matched-Backbone RDO (%)")
    ax_a1.plot(qs, q["nononc_exp_opt_pct"], color=C_SLATE, lw=1.25, ls=":", marker="^", ms=1.9, label="Non-Oncology: Explicit Dose Optimization (%)")
    ax_a1.set_ylim(0, max(5.2, q["onc_exp_opt_pct"].max() * 1.22, q["onc_rdo_pct"].max() * 1.22))
    ax_a1.tick_params(axis="y", labelsize=6.8)
    ax_a1.tick_params(axis="x", labelbottom=False)
    ax_a1.set_ylabel("Trials (%)", fontsize=7.2)
    ax_a1.set_title("Quarterly Adoption Trajectories (N = 41,971)", fontsize=7.9, fontweight="bold", pad=45)
    ax_a1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=6.2, frameon=False)

    ax_a2.axvline(opt_q, color=C_RED, lw=0.95, ls="--", zorder=1)
    ax_a2.plot(
        qs, q["nononc_rdo_pct"], color=C_VERM, lw=1.45, ls="--", marker="d", ms=2.0,
        label=f"Non-Oncology Strict RDO ({la['nononc_pre_strict_rdo_pct']:.1f}%→{la['nononc_post_strict_rdo_pct']:.1f}%)",
    )
    ax_a2.plot(
        qs, q["onc_rdo_pct"], color=C_TEAL, lw=1.35, marker="s", ms=1.8,
        label=f"Oncology Strict RDO ({la['onc_pre_strict_rdo_pct']:.1f}%→{la['onc_post_strict_rdo_pct']:.1f}%)",
    )
    ticks_q = [int(q.loc[q["quarter"] == f"{y}Q1", "q_idx"].iloc[0]) for y in range(2015, 2027, 2) if (q["quarter"] == f"{y}Q1").any()]
    lbls_q = [str(y) for y in range(2015, 2027, 2) if (q["quarter"] == f"{y}Q1").any()]
    ax_a2.set_xticks(ticks_q)
    ax_a2.set_xticklabels(lbls_q, fontsize=6.8)
    ax_a2.tick_params(axis="y", labelsize=6.8)
    ax_a2.set_ylim(0, max(29.0, q["nononc_rdo_pct"].max() * 1.38))
    ax_a2.set_yticks([0, 10, 20])
    ax_a2.set_xlabel("Trial Start Year (2015–2026; 2026 Q4 to Dec 14)", fontsize=6.8)
    ax_a2.set_ylabel("Strict RDO (%)", fontsize=7.0)
    ax_a2.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#DDDDDD", borderpad=0.3)

    rc = RES["r_4_5_3_cross_verification"]
    es_exp = rc["parallel_trends_event_study"]
    es_rdo = rc["parallel_trends_strict_rdo"]
    yrs = list(range(2015, 2027))

    def _extract_es(es_dict):
        est, lo, hi = [], [], []
        for y in yrs:
            if y == 2020:
                est.append(0.0); lo.append(0.0); hi.append(0.0)
            else:
                d = es_dict[str(y)]
                est.append(d["did_pp"]); lo.append(d["ci_low"]); hi.append(d["ci_high"])
        return np.array(est), np.array(lo), np.array(hi)

    e1, l1, h1 = _extract_es(es_exp["yearly_estimates"])
    e2, l2, h2 = _extract_es(es_rdo["yearly_estimates"])
    xs = np.array(yrs, dtype=float)

    p_exp_15_21 = fmt_jama_p(es_exp["pre_2015_2021_wald_p_qtr"])
    p_rdo_15_21 = fmt_jama_p(es_rdo["pre_2015_2021_wald_p_qtr"])

    ax_b.axhline(0.0, color="#222222", lw=0.8, ls="--", zorder=1)
    ax_b.axvline(2021.5, color=C_RED, lw=1.0, ls="--", zorder=1)
    ax_b.text(2021.65, 6.65, "Post-2022\nRollout", fontsize=6.4, color=C_RED, va="top", ha="left", fontweight="bold")
    ax_b.errorbar(
        xs - 0.14, e1, yerr=[e1 - l1, h1 - e1], fmt="o-", color=C_NAVY, lw=1.5, ms=3.4, capsize=2.2,
        label=f"Explicit Dose Optimization (2015–2021 Wald {p_exp_15_21})",
    )
    ax_b.errorbar(
        xs + 0.14, e2, yerr=[e2 - l2, h2 - e2], fmt="s-", color=C_VERM, lw=1.4, ms=3.2, capsize=2.2,
        label=f"Strict Matched-Backbone RDO (2015–2021 Wald {p_rdo_15_21})",
    )

    ax_b.set_xticks(range(2015, 2027, 2))
    ax_b.set_xticklabels([str(y) for y in range(2015, 2027, 2)], fontsize=6.9)
    ax_b.tick_params(axis="y", labelsize=6.9)
    ax_b.set_ylim(-7.2, 7.2)
    ax_b.set_xlabel("Trial Start Year (Reference = 2020; Quarter-Clustered 95% CI)", fontsize=6.9)
    ax_b.set_ylabel("Event-Study Estimate (pp)", fontsize=7.3)
    ax_b.set_title("Two-Way Fixed-Effects Event Study", fontsize=7.9, fontweight="bold", pad=34)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=6.2, frameon=False)

    save_fig(fig, "Figure_1", is_main=True)


# ==============================================================================
# FIGURE 2: Clean 3-Panel Layout (A: Disparities | B: Validation | C: Dual-Scale Resources)
# ==============================================================================
def make_figure_2():
    H_IN = 138.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs_left = fig.add_gridspec(1, 1, left=0.165, right=0.475, top=0.84, bottom=0.115)
    gs_b = fig.add_gridspec(1, 1, left=0.635, right=0.975, top=0.885, bottom=0.635)
    gs_c = fig.add_gridspec(2, 1, left=0.635, right=0.975, top=0.405, bottom=0.10, hspace=0.74)

    ax_a = fig.add_subplot(gs_left[0, 0])
    ax_b = fig.add_subplot(gs_b[0, 0])
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0])

    panel_tag(fig, 0.015, 0.975, "A")
    panel_tag(fig, 0.515, 0.975, "B")
    panel_tag(fig, 0.515, 0.470, "C")

    la = RES["layerA_cohort"]
    groups = [
        ("Industry Sponsor", la["by_sponsor"]["Industry"]["pre_exp_opt_pct"], la["by_sponsor"]["Industry"]["post_exp_opt_pct"]),
        ("Academic / IIT", la["by_sponsor"]["Academic/IIT"]["pre_exp_opt_pct"], la["by_sponsor"]["Academic/IIT"]["post_exp_opt_pct"]),
        ("US-Participating", la["by_region"]["US-Participating (FDA IND)"]["pre_exp_opt_pct"], la["by_region"]["US-Participating (FDA IND)"]["post_exp_opt_pct"]),
        ("Asia-Pacific Only", la["by_region"]["Asia-Pacific-Only (Ex-US)"]["pre_exp_opt_pct"], la["by_region"]["Asia-Pacific-Only (Ex-US)"]["post_exp_opt_pct"]),
        ("Europe Only", la["by_region"]["Europe-Only (Ex-US)"]["pre_exp_opt_pct"], la["by_region"]["Europe-Only (Ex-US)"]["post_exp_opt_pct"]),
        ("Phase I/II", la["by_phase"]["Phase I/II"]["pre_exp_opt_pct"], la["by_phase"]["Phase I/II"]["post_exp_opt_pct"]),
        ("Phase I", la["by_phase"]["Phase I"]["pre_exp_opt_pct"], la["by_phase"]["Phase I"]["post_exp_opt_pct"]),
        ("Phase II", la["by_phase"]["Phase II"]["pre_exp_opt_pct"], la["by_phase"]["Phase II"]["post_exp_opt_pct"]),
    ]
    ys = np.arange(len(groups))[::-1]
    h = 0.35
    ax_a.barh(ys + h / 2, [g[1] for g in groups], height=h, color=C_LIGHT, label="Pre-2022 (2015–2021)")
    ax_a.barh(ys - h / 2, [g[2] for g in groups], height=h, color=C_NAVY, label="Post-2022 (2022–2026)")
    for y, (_, pre_v, post_v) in zip(ys, groups):
        ax_a.text(post_v + 0.12, y - h / 2, f"{post_v:.2f}%", va="center", ha="left", fontsize=6.4, fontweight="bold", color=C_NAVY)
    ax_a.axhline(5.5, color="#CCCCCC", lw=0.6)
    ax_a.axhline(2.5, color="#CCCCCC", lw=0.6)
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([g[0] for g in groups], fontsize=6.8)
    ax_a.tick_params(axis="x", labelsize=6.8)
    ax_a.set_xlim(0, 6.5)
    ax_a.set_xlabel("Explicit Dose-Optimization Prevalence (%)", fontsize=7.0)
    ax_a.set_title("Adoption Disparities by Subgroup", fontsize=7.9, fontweight="bold", pad=22)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=6.1, frameon=False)

    va = RES["validation_400_audit"]
    eo_aud = RES["additional_deterministic_audits"]["oncology_explicit_dose_opt_audit_200"]
    v_items = [
        ("Specificity", va["ht_specificity_pct"], va["ht_specificity_ci95"][0], va["ht_specificity_ci95"][1], C_GREEN,
         f"{va['ht_specificity_pct']:.1f}% ({va['ht_specificity_ci95'][0]:.1f}–{va['ht_specificity_ci95'][1]:.1f})"),
        ("Sensitivity*", va["ht_sensitivity_pct"], va["ht_sensitivity_ci95"][0], va["ht_sensitivity_ci95"][1], C_TEAL,
         f"{va['ht_sensitivity_pct']:.1f}% ({va['ht_sensitivity_ci95'][0]:.1f}–{va['ht_sensitivity_ci95'][1]:.1f})"),
        ("Strict RDO PPV", va["ht_ppv_pct"], va["ht_ppv_ci95"][0], va["ht_ppv_ci95"][1], C_NAVY,
         f"{va['ht_ppv_pct']:.1f}% ({va['ht_ppv_ci95'][0]:.1f}–{va['ht_ppv_ci95'][1]:.1f})"),
    ]
    yb = np.arange(len(v_items))[::-1]
    for y, (lbl, val, lo, hi, col, vtxt) in zip(yb, v_items):
        ax_b.barh(y, val, height=0.52, color=col, alpha=0.88)
        ax_b.errorbar([val], [y], xerr=[[val - lo], [hi - val]], fmt="none", ecolor="#111111", elinewidth=1.0, capsize=2.4, zorder=4)
        ax_b.text(max(hi, val) + 2.0, y, vtxt, va="center", ha="left", fontsize=6.0, fontweight="bold", color=col)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[0] for x in v_items], fontsize=6.6)
    ax_b.tick_params(axis="x", labelsize=6.6)
    ax_b.set_xlim(0, 165)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("HT Weighted Agreement With Reference Rule (%)", fontsize=6.6)
    ax_b.set_title("Held-Out Rule Audit (Strict RDO n = 400)", fontsize=7.5, fontweight="bold", pad=8)
    fig.text(
        0.530, 0.560,
        f"*Zero-FN sensitivity: pooled 0/200 = {va['zero_fn_pooled_200_sens_pct']:.1f}%; stratum 0/100 = {va['zero_fn_stratum_100_sens_pct']:.1f}%.\n"
        f"Pure matched-backbone PPV = {va['pure_matched_backbone_rdo_audit']['ppv_pct']:.1f}%; Explicit-opt PPV (n = 200) = {eo_aud['ht_ppv_pct']:.1f}%.",
        fontsize=6.0, color="#333333", ha="left", va="top",
    )

    qm = RES["r_4_5_3_cross_verification"]["quantile_models"]
    rt = la["resource_tradeoff"]
    p_enr = fmt_jama_p(qm["enrollment_rdo_p"])
    p_dur = fmt_jama_p(qm["duration_rdo_p"])

    ax_c1.barh([0.18], [rt["nonrdo_med_enr"]], height=0.30, color=C_LIGHT, label="Non-RDO Median")
    ax_c1.barh([-0.18], [rt["rdo_med_enr"]], height=0.30, color=C_VERM, label="Strict RDO Median")
    ax_c1.text(rt["nonrdo_med_enr"] + 2.0, 0.18, f"{rt['nonrdo_med_enr']:.0f}", va="center", ha="left", fontsize=6.3, color="#444444")
    ax_c1.text(rt["rdo_med_enr"] + 2.0, -0.18, f"{rt['rdo_med_enr']:.0f} pts", va="center", ha="left", fontsize=6.4, fontweight="bold", color=C_VERM)
    ax_c1.set_yticks([0.0])
    ax_c1.set_yticklabels([f"Enrollment\n(n = {rt['n_enr_eval']:,})\nAdj. +{qm['enrollment_rdo_delta']:.1f}, {p_enr}"], fontsize=6.1)
    ax_c1.set_xlim(0, 120)
    ax_c1.set_xticks([0, 30, 60, 90, 120])
    ax_c1.tick_params(axis="x", labelsize=6.5)
    ax_c1.set_xlabel("Median Registered Enrollment (Patients)", fontsize=6.5)
    ax_c1.set_title("Strict RDO Registered Size & Duration", fontsize=7.6, fontweight="bold", pad=18)
    ax_c1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.04), ncol=2, fontsize=6.0, frameon=False)

    ax_c2.barh([0.18], [rt["nonrdo_med_dur_mo"]], height=0.30, color=C_LIGHT)
    ax_c2.barh([-0.18], [rt["rdo_med_dur_mo"]], height=0.30, color=C_VERM)
    ax_c2.text(rt["nonrdo_med_dur_mo"] + 1.0, 0.18, f"{rt['nonrdo_med_dur_mo']:.1f}", va="center", ha="left", fontsize=6.3, color="#444444")
    ax_c2.text(rt["rdo_med_dur_mo"] + 1.0, -0.18, f"{rt['rdo_med_dur_mo']:.1f} mo", va="center", ha="left", fontsize=6.4, fontweight="bold", color=C_VERM)
    ax_c2.set_yticks([0.0])
    ax_c2.set_yticklabels([f"Completion\n(n = {rt['n_dur_eval']:,})\nAdj. +{qm['duration_rdo_delta_mo']:.2f}, {p_dur}"], fontsize=6.1)
    ax_c2.set_xlim(0, 50)
    ax_c2.set_xticks([0, 10, 20, 30, 40, 50])
    ax_c2.tick_params(axis="x", labelsize=6.5)
    ax_c2.set_xlabel("Median Registered Primary Completion (Months)", fontsize=6.5)

    save_fig(fig, "Figure_2", is_main=True)


# ==============================================================================
# FIGURE 3: Three-State FDA Label Accounting (146/146 Retrieved Labels; n = 98 Reported)
# ==============================================================================
def make_figure_3():
    H_IN = 132.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, left=0.195, right=0.975, top=0.74, bottom=0.14, wspace=0.36)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.015, 0.975, "A")
    panel_tag(fig, 0.545, 0.975, "B")

    lb = RES["layerB_nme_cohort"]
    mods_order = [
        ("Oral Small Molecule", f"Oral Small Mol.\n(n = {lb['by_modality']['Oral Small Molecule']['n']})"),
        ("Antibody-Drug Conjugate (ADC)", f"ADCs\n(n = {lb['by_modality']['Antibody-Drug Conjugate (ADC)']['n']})"),
        ("Cytotoxic, Radioligand, or IV Targeted", f"Cytotoxic / IV\n(n = {lb['by_modality']['Cytotoxic, Radioligand, or IV Targeted']['n']})"),
        ("Bispecific Antibody", f"Bispecific Abs\n(n = {lb['by_modality']['Bispecific Antibody']['n']})"),
        ("Immune Checkpoint Inhibitor", f"Immune Checkpoint\n(n = {lb['by_modality']['Immune Checkpoint Inhibitor']['n']})"),
        ("Non-ICI Monoclonal Antibody / Other Biologic", f"Non-ICI mAbs / Bio\n(n = {lb['by_modality']['Non-ICI Monoclonal Antibody / Other Biologic']['n']})"),
    ]
    ym = np.arange(len(mods_order))[::-1]
    rep_pct = [100 * lb["by_modality"][m]["n_dr_reported"] / lb["by_modality"][m]["n"] for m, _ in mods_order]
    nr_pct  = [100 * lb["by_modality"][m]["n_dr_not_recommended"] / lb["by_modality"][m]["n"] for m, _ in mods_order]
    cmb_pct = [100 * lb["by_modality"][m]["n_dr_combined_only"] / lb["by_modality"][m]["n"] for m, _ in mods_order]
    nqr_pct = [100 * (lb["by_modality"][m]["n_dr_unknown"] - lb["by_modality"][m]["n_dr_combined_only"]) / lb["by_modality"][m]["n"] for m, _ in mods_order]

    left1 = np.array(rep_pct)
    left2 = left1 + np.array(nr_pct)
    left3 = left2 + np.array(cmb_pct)

    ax_a.barh(ym, rep_pct, height=0.58, color=C_NAVY, label=f"Quantitative % Reported (n = {lb['dr_reported_n']})")
    ax_a.barh(ym, nr_pct, left=left1, height=0.58, color=C_VERM, label=f"Not Recommended (n = {lb['dr_not_recommended_n']}; 11/11 ICIs)")
    ax_a.barh(ym, cmb_pct, left=left2, height=0.58, color=C_ORANGE, label=f"Combined DR/DI Only (n = {lb['dr_combined_only_n']})")
    ax_a.barh(ym, nqr_pct, left=left3, height=0.58, color="#CBD5E1", label=f"Not Quantitatively Reported (n = {lb['dr_not_quantitatively_reported_n']})")

    ax_a.text(102, ym[0] + 0.48, "Rep/NR/Unk", va="bottom", ha="left", fontsize=6.0, fontweight="bold", color="#333333")
    for y, (m, _) in zip(ym, mods_order):
        d = lb["by_modality"][m]
        ax_a.text(102, y, f"{d['n_dr_reported']}/{d['n_dr_not_recommended']}/{d['n_dr_unknown']}", va="center", ha="left", fontsize=6.3, color="#222222")

    ax_a.set_yticks(ym)
    ax_a.set_yticklabels([x[1] for x in mods_order], fontsize=6.4)
    ax_a.tick_params(axis="x", labelsize=6.8)
    ax_a.set_xlim(0, 130)
    ax_a.set_ylim(-0.6, 5.85)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Share of Originator NMEs by Label State (%)", fontsize=6.8)
    ax_a.set_title("Three-State FDA Label Accounting (146/146 Labels)", fontsize=7.4, fontweight="bold", pad=54)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=1, fontsize=6.0, frameon=False)

    # Panel B: All 5 classes with >= 1 quantitatively reporting NME (sums to exact n = 98!)
    rep_mods = [
        ("Antibody-Drug Conjugate (ADC)", f"ADCs\n(n = {lb['by_modality']['Antibody-Drug Conjugate (ADC)']['n_dr_reported']})", C_RED),
        ("Oral Small Molecule", f"Oral Small Mol.\n(n = {lb['by_modality']['Oral Small Molecule']['n_dr_reported']})", C_NAVY),
        ("Cytotoxic, Radioligand, or IV Targeted", f"Cytotoxic / IV\n(n = {lb['by_modality']['Cytotoxic, Radioligand, or IV Targeted']['n_dr_reported']})", C_TEAL),
        ("Bispecific Antibody", f"Bispecific Abs\n(n = {lb['by_modality']['Bispecific Antibody']['n_dr_reported']})", C_VERM),
        ("Non-ICI Monoclonal Antibody / Other Biologic", f"Non-ICI mAb*\n(n = {lb['by_modality']['Non-ICI Monoclonal Antibody / Other Biologic']['n_dr_reported']})", C_SLATE),
    ]
    yr = np.arange(len(rep_mods))[::-1]
    med_all = lb["overall_reported_med_dr_pct"]
    ci_all = lb["overall_reported_boot_ci95_dr"]
    ax_b.axvspan(ci_all[0], ci_all[1], color="#E0F2FE", alpha=0.85, zorder=0)
    ax_b.axvline(med_all, color=C_NAVY, lw=1.1, ls="--", zorder=1)
    ax_b.annotate(
        f"Overall Reported Median {med_all:.1f}%\n(95% CI, {ci_all[0]:.1f}%–{ci_all[1]:.1f}%)",
        xy=(med_all, 4.62), xytext=(44.0, 4.62),
        fontsize=6.0, color=C_NAVY, va="center", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9),
    )

    rng = np.random.default_rng(42)
    for y, (m, lbl, col) in zip(yr, rep_mods):
        vals = DF_NME.loc[DF_NME["modality"] == m, "dose_reduction_pct"].dropna().values
        if len(vals) == 1:
            ax_b.scatter(vals, [y], color=col, marker="D", s=26, zorder=5)
            ax_b.text(vals[0] + 3.0, y, f"{vals[0]:.1f}% (olaratumab, withdrawn)", fontsize=6.0, fontweight="bold", color=col, ha="left", va="center")
        else:
            jit = rng.uniform(-0.15, 0.15, size=len(vals))
            ax_b.scatter(vals, y + jit, color=col, s=14, alpha=0.68, edgecolors="white", linewidths=0.3, zorder=3)
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            ax_b.plot([q25, q75], [y, y], color="#111111", lw=2.2, zorder=4)
            ax_b.scatter([med], [y], color="#111111", marker="D", s=24, zorder=5)
            if m == "Bispecific Antibody":
                ax_b.text(50.0, y, f"Med {med:.1f}%\n(5, 14, 46%)", fontsize=6.0, fontweight="bold", color=col, ha="left", va="center")
            elif m == "Oral Small Molecule":
                ax_b.text(q75 + 2.5, y + 0.27, f"Med {med:.1f}%", fontsize=6.3, fontweight="bold", color=col, ha="left")
            elif m == "Antibody-Drug Conjugate (ADC)":
                ax_b.text(40.0, y, f"Med {med:.1f}%", fontsize=6.3, fontweight="bold", color=col, ha="left", va="center")
            else:
                ax_b.text(q75 + 2.5, y + 0.24, f"Med {med:.1f}%", fontsize=6.3, fontweight="bold", color=col, ha="left")

    ax_b.set_yticks(yr)
    ax_b.set_yticklabels([x[1] for x in rep_mods], fontsize=6.4)
    ax_b.tick_params(axis="x", labelsize=6.8)
    ax_b.set_xlim(0, 88)
    ax_b.set_ylim(-0.6, 5.05)
    ax_b.set_xlabel("FDA Label Section 6 Dose-Reduction Rate (%)", fontsize=6.9)
    ax_b.set_title(f"Reported-Only Dose Reduction (n = {lb['dr_reported_n']})", fontsize=7.5, fontweight="bold", pad=16)

    save_fig(fig, "Figure_3", is_main=True)


# ==============================================================================
# SUPPLEMENTARY eFIGURE 1: Unified TWFE Multiverse Specifications & Modality Trends
# ==============================================================================
def make_figure_s1():
    H_IN = 136.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, left=0.315, right=0.975, top=0.85, bottom=0.12, wspace=0.45, width_ratios=[1.18, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.015, 0.975, "A")
    panel_tag(fig, 0.605, 0.975, "B")

    # Select 16 key unified TWFE & subgroup specifications from p14_multiverse_twfe_specs.csv
    pick_specs = [
        ("01. Primary Explicit", "01. Explicit Dose Opt (TWFE DiD)"),
        ("02. Explicit Optimization Excl. 'Project Optimus' Trademark", "02. Excl. 'Project Optimus' Term (TWFE)"),
        ("03. Explicit Optimization Excl. 'Project Optimus' & 'RP2D'", "03. Excl. 'Project Optimus' & 'RP2D'"),
        ("05. Primary Strict Matched-Backbone RDO", "05. Strict Matched-Backbone RDO (TWFE)"),
        ("06. Pure Matched-Backbone RDO", "06. Pure Matched-Backbone RDO (TWFE)"),
        ("09. Strict Phase I & Phase I/II", "09. Phase I & I/II Only (TWFE)"),
        ("13. Industry-Sponsored", "13. Industry-Sponsored Only (TWFE)"),
        ("14. Academic / IIT", "14. Academic / IIT Only (TWFE)"),
        ("15. US-Participating", "15. US-Participating Only (TWFE)"),
        ("16. Confirmed Ex-US", "16. Confirmed Ex-US Only (TWFE)"),
        ("17. Europe-Only", "17. Europe-Only Ex-US (Pre-Post)"),
        ("25. Excluding Incomplete 2026 Q4", "25. Excl. Incomplete 2026 Q4 (TWFE)"),
        ("26. Excluding All of 2026", "26. Excl. All of 2026 (TWFE)"),
        ("27. Alternative Policy Cutpoint: Jan 2023", "27. Jan 2023 Draft Cutpoint (TWFE)"),
        ("28. Alternative Policy Cutpoint: Aug 2024", "28. Aug 2024 Final Cutpoint (TWFE)"),
        ("29. Overlap-Weighted (ATO)", "29. Overlap-Weighted ATO (TWFE)"),
        ("30. Entropy-Balanced", "30. Entropy-Balanced (TWFE)"),
    ]
    sel_labels, sel_vals = [], []
    for pref, clean_lbl in pick_specs:
        hit = DF_MV[DF_MV["spec"].str.startswith(pref)]
        assert len(hit) == 1, f"Expected 1 match for {pref}, got {len(hit)}"
        v = float(hit["did_or_diff_pp"].iloc[0])
        sel_labels.append(clean_lbl)
        sel_vals.append(v)

    ym = np.arange(len(sel_labels))[::-1]
    cols = [C_NAVY if v > 0 else C_VERM for v in sel_vals]
    ax_a.axvline(0.0, color="#222222", lw=0.8, ls="--")
    ax_a.barh(ym, sel_vals, height=0.62, color=cols, alpha=0.88)
    for y, v in zip(ym, sel_vals):
        x_pos = v + 0.12 if v >= 0 else 0.12
        ax_a.text(x_pos, y, f"{v:+.2f}", va="center", ha="left", fontsize=6.0, color="#222222")
    ax_a.set_yticks(ym)
    ax_a.set_yticklabels(sel_labels, fontsize=6.0)
    ax_a.tick_params(axis="x", labelsize=6.8)
    ax_a.set_xlim(-0.5, 5.4)
    ax_a.set_xlabel("TWFE DiD or Pre-Post Shift (pp)", fontsize=6.9)
    ax_a.set_title("Unified TWFE Sensitivity Multiverse", fontsize=7.6, fontweight="bold", pad=12)

    bm = RES["layerA_cohort"]["by_modality"]
    m_pairs = [
        ("Antibody-Drug Conjugate (ADC)", "ADCs"),
        ("Oral Small Molecule / Targeted", "Oral Small Mol."),
        ("Bispecific / T-Cell Engager", "Bispecific Abs"),
        ("Immune Checkpoint Inhibitor", "Immune Checkpoint"),
        ("Monoclonal Antibody / Biologic", "Non-ICI mAbs / Bio"),
        ("Cell/Gene Therapy", "Cell / Gene Therapy"),
    ]
    m_pairs = [(k, lbl) for k, lbl in m_pairs if k in bm]
    yb = np.arange(len(m_pairs))[::-1]
    pre_m = [bm[k]["pre_exp_opt_pct"] for k, _ in m_pairs]
    post_m = [bm[k]["post_exp_opt_pct"] for k, _ in m_pairs]
    ax_b.barh(yb + 0.17, pre_m, height=0.32, color=C_LIGHT, label="Pre-2022")
    ax_b.barh(yb - 0.17, post_m, height=0.32, color=C_TEAL, label="Post-2022")
    for y, v in zip(yb, post_m):
        ax_b.text(v + 0.08, y - 0.17, f"{v:.2f}%", va="center", ha="left", fontsize=6.2, fontweight="bold", color=C_TEAL)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([lbl for _, lbl in m_pairs], fontsize=6.4)
    ax_b.tick_params(axis="x", labelsize=6.8)
    ax_b.set_xlim(0, 4.15)
    ax_b.set_xlabel("Explicit Dose-Opt Prevalence (%)", fontsize=6.9)
    ax_b.set_title("Modality-Stratified Adoption", fontsize=7.6, fontweight="bold", pad=22)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=6.1, frameon=False)

    save_fig(fig, "Figure_S1", is_main=False)


# ==============================================================================
# SUPPLEMENTARY eFIGURE 2: Dose Interruption/Discontinuation & EMA Approval Lag
# ==============================================================================
def make_figure_s2():
    H_IN = 118.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, left=0.18, right=0.975, top=0.78, bottom=0.145, wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.015, 0.975, "A")
    panel_tag(fig, 0.530, 0.975, "B")

    lb = RES["layerB_nme_cohort"]
    mods = [
        "Oral Small Molecule", "Non-ICI Monoclonal Antibody / Other Biologic",
        "Cytotoxic, Radioligand, or IV Targeted", "Antibody-Drug Conjugate (ADC)",
        "Bispecific Antibody", "Immune Checkpoint Inhibitor",
    ]
    short = [
        f"Oral Small Mol.\n(n={lb['by_modality']['Oral Small Molecule']['n_di_eval']}/{lb['by_modality']['Oral Small Molecule']['n_dc_eval']})",
        f"Non-ICI mAbs\n(n={lb['by_modality']['Non-ICI Monoclonal Antibody / Other Biologic']['n_di_eval']}/{lb['by_modality']['Non-ICI Monoclonal Antibody / Other Biologic']['n_dc_eval']})",
        f"Cytotoxic / IV\n(n={lb['by_modality']['Cytotoxic, Radioligand, or IV Targeted']['n_di_eval']}/{lb['by_modality']['Cytotoxic, Radioligand, or IV Targeted']['n_dc_eval']})",
        f"ADCs\n(n={lb['by_modality']['Antibody-Drug Conjugate (ADC)']['n_di_eval']}/{lb['by_modality']['Antibody-Drug Conjugate (ADC)']['n_dc_eval']})",
        f"Bispecific Abs\n(n={lb['by_modality']['Bispecific Antibody']['n_di_eval']}/{lb['by_modality']['Bispecific Antibody']['n_dc_eval']})",
        f"ICIs\n(n={lb['by_modality']['Immune Checkpoint Inhibitor']['n_di_eval']}/{lb['by_modality']['Immune Checkpoint Inhibitor']['n_dc_eval']})",
    ]
    ys = np.arange(len(mods))[::-1]
    di_v = [lb["by_modality"][m]["med_di_pct"] or 0 for m in mods]
    dc_v = [lb["by_modality"][m]["med_dc_pct"] or 0 for m in mods]
    ax_a.barh(ys + 0.17, di_v, height=0.32, color=C_TEAL, label=f"Dose Interruption (n = {lb['di_eval_n']})")
    ax_a.barh(ys - 0.17, dc_v, height=0.32, color=C_RED, label=f"Perm. Discontinuation (n = {lb['dc_eval_n']})")
    for y, v1, v2 in zip(ys, di_v, dc_v):
        ax_a.text(v1 + 1.1, y + 0.17, f"{v1:.1f}%", va="center", ha="left", fontsize=6.1, fontweight="bold", color=C_TEAL)
        ax_a.text(v2 + 1.1, y - 0.17, f"{v2:.1f}%", va="center", ha="left", fontsize=6.1, fontweight="bold", color=C_RED)
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels(short, fontsize=6.1)
    ax_a.tick_params(axis="x", labelsize=6.8)
    ax_a.set_xlim(0, 66)
    ax_a.set_xlabel("FDA Label Section 6 Median Rate (%)", fontsize=6.9)
    ax_a.set_title("Dose Interruption & Discontinuation", fontsize=7.7, fontweight="bold", pad=35)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=1, fontsize=6.0, frameon=False)

    lags = DF_NME.loc[DF_NME["ema_authorised"] == 1, "ema_lag_months"].dropna().values
    counts, _, _ = ax_b.hist(lags, bins=18, color=C_NAVY, alpha=0.84, edgecolor="white", linewidth=0.5)
    med_lag = float(np.median(lags))
    excl_blen = RES["r_4_5_3_cross_verification"]["layerB_summary"]["ema_excl_blenrep_med_lag_mo"]
    ax_b.axvline(med_lag, color=C_RED, lw=1.4, ls="--", label=f"Median {med_lag:.2f} mo (n = {len(lags)})\nExcl. belantamab: {excl_blen:.2f} mo")
    ax_b.set_ylim(0, max(counts) * 1.32)
    ax_b.tick_params(axis="both", labelsize=6.8)
    ax_b.set_xlabel("EMA vs FDA Approval Lag (Months)", fontsize=6.9)
    ax_b.set_ylabel("Originator Oncology NMEs (n)", fontsize=6.9)
    ax_b.set_title("Transatlantic Authorization Lag", fontsize=7.7, fontweight="bold", pad=14)
    ax_b.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CCCCCC")

    save_fig(fig, "Figure_S2", is_main=False)


def audit_vector_pdfs():
    print("\n=== VECTOR PDF AUDIT (Study release) ===")
    for stale in ("Figure_4.pdf", "Figure_5.pdf"):
        sp = SUB_FIG / stale
        if sp.exists():
            sp.unlink()
            print(f"  [REMOVED STALE] {sp.name} from figures/")
    for stem in ("Figure_1", "Figure_2", "Figure_3", "Figure_S1", "Figure_S2"):
        p = FIG_DIR / f"{stem}.pdf"
        raw = p.read_bytes()
        sz_mb = len(raw) / (1024 * 1024)
        type3 = len(re.findall(rb"/Subtype\s*/Type3\b", raw))
        sizes = []
        for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
            blk = m.group(1)
            try:
                blk = zlib.decompress(blk)
            except Exception:
                pass
            for fm in re.finditer(rb"/[A-Za-z0-9_]+\s+([0-9.]+)\s+Tf", blk):
                v = float(fm.group(1))
                if v > 0:
                    sizes.append(v)
            for bad in (b"fixest", b"feols", b"P<0.", b"P=0."):
                assert bad not in blk, f"Forbidden token {bad} found in {stem}.pdf!"
        min_pt = min(sizes) if sizes else 6.0
        assert type3 == 0 and sz_mb < 2.5 and min_pt >= 6.0, f"{stem} audit failed ({sz_mb:.2f}MB, Type3={type3}, min={min_pt})"
        print(f"  [PASS] {stem}.pdf | {sz_mb:.3f} MB | Type3={type3} | min_font={min_pt:.2f} pt")


def main():
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_s1()
    make_figure_s2()
    audit_vector_pdfs()


if __name__ == "__main__":
    main()
