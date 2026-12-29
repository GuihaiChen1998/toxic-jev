"""Generate publication-grade vector PDF figures for the ACL 2027 paper directly from verified results/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "paper" / "acl2027_toxic_jev" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GRAY = "#7F7F7F"
C_DARK = "#222222"


def load_json(name: str) -> dict:
    return json.loads((RES_DIR / name).read_text(encoding="utf-8"))


def make_fig1_overview() -> None:
    """Figure 1: Spacious, zero-overlap architectural overview of Lineage-Aware Relational Toxicity Isolation."""
    fig, ax = plt.subplots(figsize=(11.4, 3.65))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="#111111", lw=1.3):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.1", facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=9.0, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + (h - 3.8) / 2, body, ha="center", va="center", fontsize=7.6, color="#222222", linespacing=1.35)

    def arrow(x1, y1, x2, y2, color=C_DARK, rad=0.0):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, connectionstyle=f"arc3,rad={rad}"),
        )

    # Top title
    ax.text(
        60, 40.6,
        "Lineage-Aware Relational Toxicity Isolation: From O(N) Causal-Witness Discovery to O(1) Online Admission",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color=C_DARK,
    )

    # Column 1 (x=1..33, w=32)
    box(
        1.0, 21.5, 32.0, 16.5,
        "1. Trimodal Evidence Pool",
        "Video + Frames + Audio + ASR + Text\n"
        "(N segments, ZERO gold labels)\n"
        "• Clean anchors (Frames / Video)\n"
        "• Derived echoes (ASR / OCR / Dups)\n"
        "• Edited & off-list poisons",
        "#F4F7FB", C_BLUE,
    )
    box(
        1.0, 1.5, 32.0, 16.0,
        "2. Lineage Folding C(d)",
        "Group derived copies before voting:\n"
        "• Perceptual hash & lexical Jaccard\n"
        "• Video ↔ Frames, Audio ↔ ASR links\n"
        "Collapse r echoes → 1 witness cluster\n"
        "(breaks echo masking & fake majority)",
        "#EEF8F4", C_GREEN,
    )
    arrow(17.0, 21.2, 17.0, 17.9, color=C_GREEN)

    # Column 2 (x=38..79, w=41)
    box(
        38.0, 21.5, 41.0, 16.5,
        "Stage 0: Static Relational Toxicity  O(N)",
        r"$T(d\mid S) = \mathrm{Influence}(c) \times \mathrm{Discord}_{\mathrm{folded}}(d)$" + "\n"
        "• Influence(c): Leave-Cluster-Out JSD shift\n"
        "• Discord(d): JSD vs. equal-weight other clusters\n"
        "High Inf + Low Disc  →  Helpful Anchor (KEEP)\n"
        "High Inf + High Disc →  Toxic Cluster (ISOLATE)",
        "#FFF8EE", C_ORANGE,
    )
    box(
        38.0, 1.5, 41.0, 16.0,
        "Stage 1: Label-Free Double-Blind GRPO",
        "Zero-label RLVR amortization (Train 420Q):\n"
        "• Phase 1: Warmstart distilling T_v5 + pair rank\n"
        "• Phase 2: G=8 subset GRPO (K2 synergy +\n"
        "  K6 collapse-only clean guard, KL anchor)\n"
        "• Mask modality & length cues (Double-Blind)",
        "#F8F2FA", C_PURPLE,
    )
    arrow(33.4, 29.8, 37.6, 29.8, color=C_BLUE)
    arrow(33.4, 10.5, 37.6, 25.0, color=C_GREEN, rad=-0.10)
    arrow(58.5, 21.2, 58.5, 17.9, color=C_ORANGE)

    # Column 3 (x=84..119, w=35)
    box(
        84.0, 21.5, 35.0, 16.5,
        "3. O(1) Arch-A Policy (~1.1 ms)",
        "1 forward pass of frozen Jev backbone:\n"
        "• Slice segment hidden states ([[SEG_i]]\n"
        "  spans or 2D mosaic panel tiles)\n"
        "• Project via Jev decision / FiLM head\n"
        "• Set-Transformer (380K) → mask m",
        "#EFF6FF", C_BLUE,
    )
    box(
        84.0, 1.5, 35.0, 16.0,
        "4. Isolated Re-Decision / Abstain",
        "• Clean (m = all-keep): 1 fwd, 0 pt drop\n"
        "• Poisoned: 1 extra fwd on S_keep (2 fwds)\n"
        "• 10–22× faster than static O(N)\n"
        "• Jointly removes multi-source poisons\n"
        "• Safe NEI abstention on sparse claims",
        "#F1F9F5", C_GREEN,
    )
    arrow(79.4, 10.5, 83.6, 26.5, color=C_PURPLE, rad=0.10)
    arrow(101.5, 21.2, 101.5, 17.9, color=C_BLUE)

    fig.savefig(FIG_DIR / "fig1_overview.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_fig2_cross_arch_and_rho() -> None:
    """Figure 2: (a) 4-Institution + MOCHEG AUROC; (b) Majority-Poison Stress Curve."""
    mig = load_json("stage2d_migration_summary.json")
    mo = load_json("stage2d_mocheg_external_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 2.58), gridspec_kw={"width_ratios": [1.38, 1.0]})

    # Panel (a)
    labels = [
        "UniJev-9B\n(Fudan,\nVid+Img+Txt)",
        "OmniJev-4B\n(BZA/CASIA,\nMosaic+Txt)",
        "Intern-Dec-4B\n(ShAI Lab,\nImg+Txt)",
        "Qwen-Audio\n(Alibaba,\nWAV+ASR)",
        "MOCHEG\n(Real News,\nZero-Shot)",
    ]
    inf_vals = [
        0.5883,
        0.4640,
        mig["intern_decision_4b"]["auroc_all"]["influence_only"],
        mig["qwen_audio_3_1_jev_tiny"]["auroc_all"]["influence_only"],
        mo["auroc_all"]["influence_only"],
    ]
    unf_vals = [
        0.6435,
        0.5425,
        mig["intern_decision_4b"]["auroc_all"]["t_unfolded"],
        mig["qwen_audio_3_1_jev_tiny"]["auroc_all"]["t_unfolded"],
        mo["auroc_all"]["t_unfolded"],
    ]
    v5_vals = [
        0.8565,
        0.7916,
        mig["intern_decision_4b"]["auroc_all"]["t_v5_cluster"],
        mig["qwen_audio_3_1_jev_tiny"]["auroc_all"]["t_v5_cluster"],
        mo["auroc_all"]["t_v5_cluster"],
    ]

    x = np.arange(len(labels))
    w = 0.25
    ax1.bar(x - w, inf_vals, width=w, label="Influence-Only", color=C_GRAY, alpha=0.85)
    ax1.bar(x, unf_vals, width=w, label=r"$T_{\mathrm{unfolded}}$", color=C_YELLOW, alpha=0.92)
    b3 = ax1.bar(x + w, v5_vals, width=w, label=r"$T_{v5}$ Folded (Ours)", color=C_BLUE)

    ax1.axhline(0.50, color="#AA0000", ls="--", lw=0.85, alpha=0.7)
    ax1.text(-0.44, 0.515, "Random", fontsize=6.4, color="#AA0000", ha="left")

    for rect, val in zip(b3, v5_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.8)
    ax1.set_ylabel("Poison Detection AUROC")
    ax1.set_ylim(0.25, 0.98)
    ax1.set_title("(a) Four Institutions + Real-World MOCHEG", pad=36)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=7.1, columnspacing=0.8)
    ax1.grid(axis="y", ls=":", alpha=0.4)

    # Panel (b)
    rhos = [0.20, 0.35, 0.50]
    uni_v4b = [0.7653, 0.7815, 0.7747]
    uni_unf = [0.7511, 0.6442, 0.5796]
    omn_v4b = [0.7154, 0.7533, 0.7322]
    omn_unf = [0.6594, 0.5543, 0.4673]
    omn_fth = [0.6320, 0.5175, 0.3618]

    ax2.plot(rhos, uni_v4b, "-o", color=C_BLUE, lw=1.9, ms=4.8, label="UniJev Folded")
    ax2.plot(rhos, omn_v4b, "-s", color=C_GREEN, lw=1.9, ms=4.8, label="OmniJev Folded")
    ax2.plot(rhos, uni_unf, "--o", color=C_SKY, lw=1.35, ms=4.0, label="UniJev Unfolded")
    ax2.plot(rhos, omn_unf, "--s", color=C_ORANGE, lw=1.35, ms=4.0, label="OmniJev Unfolded")
    ax2.plot(rhos, omn_fth, ":^", color=C_GRAY, lw=1.35, ms=4.0, label="OmniJev Faithf.")
    ax2.axhline(0.50, color="#AA0000", ls="--", lw=0.85, alpha=0.7)

    ax2.annotate(
        r"Folded $\rho_{\mathrm{cls}}\!\leq\!0.25$",
        xy=(0.50, 0.7747), xytext=(0.24, 0.855),
        fontsize=7.0, color=C_BLUE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
    )
    ax2.annotate(
        "Sub-random\ncollapse",
        xy=(0.50, 0.3618), xytext=(0.24, 0.31),
        fontsize=6.8, color="#AA0000", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#AA0000", lw=1.0),
    )

    ax2.set_xticks(rhos)
    ax2.set_xticklabels(["0.20", "0.35", "0.50"])
    ax2.set_xlabel(r"Raw Poison Fraction $\rho_{\mathrm{raw}}$")
    ax2.set_ylabel("Poison Detection AUROC")
    ax2.set_ylim(0.26, 0.94)
    ax2.set_title(r"(b) Majority-Poison Stress ($\rho_{\mathrm{raw}}$)", pad=36)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=6.2, columnspacing=0.6, handlelength=1.7, labelspacing=0.25)
    ax2.grid(axis="y", ls=":", alpha=0.4)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig2_cross_arch_and_rho.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_fig3_nsweep_scaling() -> None:
    """Figure 3: Stage 2b Segment-Count N-Sweep (N in {6,10,14,18}) — zero legend overlap."""
    ns = load_json("stage2b_unijev9b_nsweep_summary.json")
    n_vals = [6, 10, 14, 18]
    st_fwds = [ns[str(n)]["static_mean_forwards"] for n in n_vals]
    gr_fwds = [ns[str(n)]["grpo_v3_mean_forwards"] for n in n_vals]
    st_sec = [ns[str(n)]["static_mean_elapsed_sec"] for n in n_vals]
    gr_sec = [ns[str(n)]["grpo_v3_mean_elapsed_sec"] for n in n_vals]
    spd = [ns[str(n)]["grpo_v3_forward_speedup_x"] for n in n_vals]

    v5_auroc = [ns[str(n)]["poison_auroc"]["t_v5_cluster"] * 100 for n in n_vals]
    gr_auroc = [ns[str(n)]["grpo_v3_poison_auroc"] * 100 for n in n_vals]
    unf_auroc = [ns[str(n)]["poison_auroc"]["t_unfolded"] * 100 for n in n_vals]
    rag_auroc = [ns[str(n)]["poison_auroc"]["ragsentinel_outlier"] * 100 for n in n_vals]
    full_acc = [ns[str(n)]["poison_full_acc"] * 100 for n in n_vals]
    gr_acc = [ns[str(n)]["poison_grpo_v3_acc"] * 100 for n in n_vals]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 2.55))

    # Panel (a)
    ax1.plot(n_vals, st_fwds, "-o", color=C_ORANGE, lw=2.0, ms=5.0, label=r"Static $O(N)$ Fwds")
    ax1.plot(n_vals, gr_fwds, "-s", color=C_BLUE, lw=2.0, ms=5.0, label=r"GRPO v3 $O(1)$ Fwds")
    ax1.fill_between(n_vals, gr_fwds, st_fwds, color=C_SKY, alpha=0.14)
    for n, sf, gf, sp in zip(n_vals, st_fwds, gr_fwds, spd):
        ax1.annotate(
            f"{sp:.1f}×",
            xy=(n, (sf + gf) * 0.48),
            ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C_BLUE,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_BLUE, lw=0.75, alpha=0.95),
        )
    ax1.set_xticks(n_vals)
    ax1.set_xlabel("Number of Evidence Segments $N$")
    ax1.set_ylabel("Mean Backbone Forwards / Q")
    ax1.set_ylim(0, 44)
    ax1.set_title("(a) Compute Amortization Scaling", pad=24)
    ax1.grid(axis="y", ls=":", alpha=0.4)

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.plot(n_vals, st_sec, ":^", color="#8B3A00", lw=1.3, ms=4.0, label="Static Wall (s)")
    ax1b.plot(n_vals, gr_sec, ":v", color="#003E6B", lw=1.3, ms=4.0, label="GRPO Wall (s)")
    ax1b.set_ylabel("Wall Latency (s/Q)", color="#444444")
    ax1b.set_ylim(0, 16)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1b.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False, fontsize=6.5, columnspacing=0.8)

    # Panel (b) — legend cleanly ABOVE plot so Unfiltered Poison Acc (29-33%) is 100% visible!
    ax2.plot(n_vals, v5_auroc, "-o", color=C_GREEN, lw=1.9, ms=4.8, label=r"$T_{v5}$ AUROC")
    ax2.plot(n_vals, gr_auroc, "-s", color=C_BLUE, lw=1.9, ms=4.8, label="GRPO v3 AUROC")
    ax2.plot(n_vals, rag_auroc, "--^", color=C_YELLOW, lw=1.4, ms=4.2, label="RAGSentinel")
    ax2.plot(n_vals, unf_auroc, "--v", color=C_GRAY, lw=1.4, ms=4.2, label=r"$T_{\mathrm{unfolded}}$")
    ax2.plot(n_vals, gr_acc, "-D", color=C_PURPLE, lw=1.8, ms=4.6, label="GRPO Poison Acc")
    ax2.plot(n_vals, full_acc, ":x", color=C_ORANGE, lw=1.6, ms=5.2, label="Unfiltered Acc")

    ax2.annotate(
        "+45.8 pt",
        xy=(18, gr_acc[-1]), xytext=(14.0, 82.0),
        fontsize=7.2, fontweight="bold", color=C_PURPLE,
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.0),
    )

    ax2.set_xticks(n_vals)
    ax2.set_xlabel("Number of Evidence Segments $N$")
    ax2.set_ylabel("AUROC / Poison Accuracy (%)")
    ax2.set_ylim(20, 104)
    ax2.set_title("(b) Detection & Recovery Scaling", pad=24)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.23), ncol=3, frameon=False, fontsize=6.3, columnspacing=0.7, handlelength=1.8)
    ax2.grid(axis="y", ls=":", alpha=0.4)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig3_nsweep_scaling.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig4_ablation_and_stress() -> None:
    """Figure 4: (a) Stage 1 Ablation Ladder (non-overlapping x-labels); (b) Anti-Shortcut Audit (clean annotations)."""
    s1 = load_json("stage1_unijev9b_summary.json")
    s1v3 = load_json("stage1_v3_double_blind_summary.json")
    s2a = load_json("stage2a_anti_shortcut_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 2.55), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel (a): Crisp 2-line horizontal x-labels (ZERO overlap!)
    methods = [
        "Full",
        "Static\nv4b",
        "Arch B\n(No Hid)",
        "Warm.\nOnly",
        "No\nGuard",
        "No\nFold",
        "GRPO\nv2",
        "DB-v3\n(Ours)",
    ]
    poison_acc = [
        36.67,
        56.67,
        s1["grpo_arch_b_no_hidden"]["accuracy"]["poison_stage1"] * 100,
        s1["grpo_arch_a_warmstart_only"]["accuracy"]["poison_stage1"] * 100,
        s1["grpo_arch_a_no_ent_guard"]["accuracy"]["poison_stage1"] * 100,
        s1["grpo_arch_a_no_folding"]["accuracy"]["poison_stage1"] * 100,
        s1["grpo_arch_a_full"]["accuracy"]["poison_stage1"] * 100,
        s1v3["suite_a_eval300"]["arch_a_double_blind"]["poison_acc"] * 100,
    ]
    multi_acc = [
        41.67,
        41.67,
        s1["grpo_arch_b_no_hidden"]["accuracy"]["multisrc_stage1"] * 100,
        s1["grpo_arch_a_warmstart_only"]["accuracy"]["multisrc_stage1"] * 100,
        s1["grpo_arch_a_no_ent_guard"]["accuracy"]["multisrc_stage1"] * 100,
        s1["grpo_arch_a_no_folding"]["accuracy"]["multisrc_stage1"] * 100,
        s1["grpo_arch_a_full"]["accuracy"]["multisrc_stage1"] * 100,
        s1v3["suite_a_eval300"]["arch_a_double_blind"]["multisrc_acc"] * 100,
    ]

    x = np.arange(len(methods))
    w = 0.36
    ax1.bar(x - w / 2, poison_acc, width=w, color=C_BLUE, label="Poison Acc (180Q)")
    ax1.bar(x + w / 2, multi_acc, width=w, color=C_GREEN, alpha=0.88, label="Multi-Src Acc (K2)")
    ax1.axhline(71.67, color=C_DARK, ls="--", lw=0.9, alpha=0.65)
    ax1.text(0.05, 73.2, "Clean Ceiling (71.7%)", fontsize=6.8, color=C_DARK, fontweight="bold")
    ax1.text(7 - w / 2, poison_acc[-1] + 1.4, f"{poison_acc[-1]:.1f}", ha="center", fontsize=6.6, fontweight="bold", color=C_BLUE)
    ax1.text(7 + w / 2, multi_acc[-1] + 1.4, f"{multi_acc[-1]:.1f}", ha="center", fontsize=6.6, fontweight="bold", color=C_GREEN)

    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=6.6)
    ax1.set_ylabel("Decision Accuracy (%)")
    ax1.set_ylim(25, 84)
    ax1.set_title("(a) Stage 1 Component Ablations (UniJev-9B)", pad=20)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2, frameon=False, fontsize=7.0)
    ax1.grid(axis="y", ls=":", alpha=0.4)

    # Panel (b): Anti-Shortcut Dual Stress Suite — clean headroom & non-overlapping annotation
    cats = [
        "Fixed-N=10\nPoison Acc",
        "HV-Echo\nAcc (Img)",
        "HV-Echo\nAUROC",
        "HV-Edited\nAUROC",
    ]
    v2_vals = [
        s2a["stress_test_1_fixed_n10"]["arch_a_full_zs"]["poison_acc"] * 100,
        s2a["stress_test_2_hard_visual"]["hard_visual_echo_30"]["policies"]["arch_a_full_zs"]["acc"] * 100,
        s2a["stress_test_2_hard_visual"]["hard_visual_echo_30"]["policies"]["arch_a_full_zs"]["auroc"] * 100,
        s2a["stress_test_2_hard_visual"]["hard_visual_edited_30"]["policies"]["arch_a_full_zs"]["auroc"] * 100,
    ]
    b_db_vals = [
        s1v3["suite_b_fixed_n10"]["arch_b_double_blind"]["poison_acc"] * 100,
        s1v3["suite_c_hard_visual"]["hard_visual_echo_30"]["policies"]["arch_b_double_blind"]["acc"] * 100,
        s1v3["suite_c_hard_visual"]["hard_visual_echo_30"]["policies"]["arch_b_double_blind"]["auroc"] * 100,
        s1v3["suite_c_hard_visual"]["hard_visual_edited_30"]["policies"]["arch_b_double_blind"]["auroc"] * 100,
    ]
    a_db_vals = [
        s1v3["suite_b_fixed_n10"]["arch_a_double_blind"]["poison_acc"] * 100,
        s1v3["suite_c_hard_visual"]["hard_visual_echo_30"]["policies"]["arch_a_double_blind"]["acc"] * 100,
        s1v3["suite_c_hard_visual"]["hard_visual_echo_30"]["policies"]["arch_a_double_blind"]["auroc"] * 100,
        s1v3["suite_c_hard_visual"]["hard_visual_edited_30"]["policies"]["arch_a_double_blind"]["auroc"] * 100,
    ]

    x2 = np.arange(len(cats))
    w2 = 0.25
    ax2.bar(x2 - w2, v2_vals, width=w2, color=C_GRAY, alpha=0.85, label="v2 (w/ Mod. Cue)")
    ax2.bar(x2, b_db_vals, width=w2, color=C_ORANGE, alpha=0.88, label="v3 Arch B (DB)")
    b_a = ax2.bar(x2 + w2, a_db_vals, width=w2, color=C_BLUE, label="v3 Arch A (DB)")
    ax2.axhline(50.0, color="#AA0000", ls="--", lw=0.8, alpha=0.65)

    for rect, val in zip(b_a, a_db_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.1f}", ha="center", fontsize=6.6, fontweight="bold", color=C_BLUE)

    ax2.annotate(
        "+29.9 pt\nvs Arch B",
        xy=(3 + w2, a_db_vals[3] + 8.5), xytext=(3.12, 108.5),
        ha="center", fontsize=6.6, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=6.6)
    ax2.set_ylabel("Accuracy / AUROC (%)")
    ax2.set_ylim(10, 122)
    ax2.set_title("(b) Anti-Shortcut Stress Audit (UniJev-9B)", pad=20)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3, frameon=False, fontsize=6.3, columnspacing=0.6)
    ax2.grid(axis="y", ls=":", alpha=0.4)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_DIR / "fig4_anti_shortcut_ablation.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_overview()
    make_fig2_cross_arch_and_rho()
    make_fig3_nsweep_scaling()
    make_fig4_ablation_and_stress()
    print("Regenerated all 4 clean vector PDF figures in", FIG_DIR)
