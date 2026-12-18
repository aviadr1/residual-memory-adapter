"""Generate 2-panel 300-DPI figure summarizing Gauntlet 3 (Threat 1 Missing-Baseline Kill-Test)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_G3 = ROOT / "results" / "scrutiny_3_threat1_killtest.json"
DATA_G1A = ROOT / "results" / "scrutiny_1a_fintwit_results.json"
OUT_PNG = ROOT / "fig_threat1_killtest.png"


def main() -> None:
    g3 = json.loads(DATA_G3.read_text(encoding="utf-8"))
    g1a = json.loads(DATA_G1A.read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#D0D7DE",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    # =========================================================================
    # PANEL A: Target Stream NLL Across All 6 Streams (Threat 1 Fires 6/6)
    # =========================================================================
    streams = [
        ("Qwen3B Civil\n(Clean)", g3["qwen25_3b"]["qwen3b_civil_clean"]),
        ("Qwen3B Civil\n(15% Noise)", g3["qwen25_3b"]["qwen3b_civil_noise15"]),
        ("Qwen3B FinTwit\n(BGE-33M)", g3["qwen25_3b"]["qwen3b_fintwit_auditor"]),
        ("FinBERT FinTwit\n(BGE-33M)", g3["finbert"]["finbert_decoupled_BGE33M"]),
        ("FinBERT FinTwit\n(MiniLM-22M)", g3["finbert"]["finbert_decoupled_MiniLM22M"]),
        ("FinBERT FinTwit\n(Internal cls768)", g3["finbert"]["finbert_internal_cls768"]),
    ]

    methods_meta = [
        ("GlobalRecal_hl400", "GlobalRecal (m0 only)", "#94A3B8"),
        ("Blend_Recal_Plus_KNN", "Blend (Recal + kNN)", "#F59E0B"),
        ("RAG_ICL_Recal", "RAG-ICL + Recal", "#EF4444"),
        ("U_RMA_Default", "U-RMA Default (11-exp)", "#2563EB"),
        ("CalLin_m0phi_CausalSel", "CalLin (a*m0 + W*phi + b)", "#059669"),
    ]

    y_pos = np.arange(len(streams))
    bar_h = 0.145
    offsets = np.linspace(-2 * bar_h, 2 * bar_h, len(methods_meta))

    for mi, (mkey, mlabel, mcol) in enumerate(methods_meta):
        vals = []
        ys = []
        for si, (_, sdata) in enumerate(streams):
            if mkey in sdata["methods"]:
                vals.append(sdata["methods"][mkey]["stream_eval"]["nll"])
                ys.append(y_pos[si] + offsets[mi])
        bars = ax1.barh(ys, vals, height=bar_h * 0.92, label=mlabel, color=mcol, alpha=0.92, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            if mkey in ("CalLin_m0phi_CausalSel", "U_RMA_Default", "RAG_ICL_Recal"):
                weight = "bold" if mkey == "CalLin_m0phi_CausalSel" else "normal"
                ax1.text(
                    v + 0.005,
                    b.get_y() + b.get_height() / 2.0,
                    f"{v:.3f}",
                    va="center",
                    ha="left",
                    fontsize=7.6,
                    fontweight=weight,
                    color="#1E293B",
                )

    # Annotate paired block-bootstrap 95% CI delta (CalLin - U-RMA, negative = CalLin better)
    for si, (_, sdata) in enumerate(streams):
        ci = sdata["paired_bootstrap_ci95"]["URMA_minus_CalLin_m0phi_CausalSel"]["stream_eval"]
        d = -ci["nll_diff"]
        lo, hi = -ci["nll_ci95"][1], -ci["nll_ci95"][0]
        ax1.text(
            0.642,
            y_pos[si],
            f"CalLin - U-RMA:\n{d:+.3f} [{lo:+.3f}, {hi:+.3f}]",
            va="center",
            ha="left",
            fontsize=7.4,
            color="#047857",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=0.7),
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([s[0] for s in streams], fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 0.87)
    ax1.set_xlabel("Target Stream Causal NLL  (Lower is Better)")
    ax1.set_title("A. Threat 1 Fires 6/6 on Target NLL\n(Yet CalLin & U-RMA Both Beat Recalibrated RAG-ICL & Blend)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.13), fontsize=8.1, ncol=2)

    # =========================================================================
    # PANEL B: FinBERT (BGE-33M) Adaptation vs. Cross-Style Retention Frontier
    # =========================================================================
    fb_bge = g3["finbert"]["finbert_decoupled_BGE33M"]["methods"]

    # CalLin nodecay sweep (l2 = 0.5, 2, 10)
    cl_nd_keys = ["CalLin_m0phi_nodecay_l2_0.5", "CalLin_m0phi_nodecay_l2_2", "CalLin_m0phi_nodecay_l2_10"]
    cl_nd_x = [fb_bge[k]["stream_eval"]["nll"] for k in cl_nd_keys]
    cl_nd_y = [fb_bge[k]["holdouts"]["auditor_ret"]["acc"] * 100.0 for k in cl_nd_keys]

    # CalLin hl400 sweep (l2 = 0.5, 2, 10)
    cl_hl_keys = ["CalLin_m0phi_hl400_l2_0.5", "CalLin_m0phi_hl400_l2_2", "CalLin_m0phi_hl400_l2_10"]
    cl_hl_x = [fb_bge[k]["stream_eval"]["nll"] for k in cl_hl_keys]
    cl_hl_y = [fb_bge[k]["holdouts"]["auditor_ret"]["acc"] * 100.0 for k in cl_hl_keys]

    # U-RMA lam_scale Pareto curve on decoupled BGE-33M from Gauntlet 1A
    urma_curve = g1a["pareto"]["decoupled_BGE_33M"]
    urma_x = [p["ft_nll"] for p in urma_curve]
    urma_y = [p["au_acc"] * 100.0 for p in urma_curve]

    ax2.plot(
        cl_nd_x, cl_nd_y, "-s", color="#059669", linewidth=2.0, markersize=7, label="CalLin (a*m0 + W*phi + b, nodecay, l2=0.5/2/10)"
    )
    ax2.plot(
        cl_hl_x, cl_hl_y, "--^", color="#10B981", linewidth=1.8, markersize=6.5, label="CalLin (a*m0 + W*phi + b, hl=400, l2=0.5/2/10)"
    )
    ax2.plot(
        urma_x, urma_y, "-o", color="#2563EB", linewidth=2.3, markersize=7.5, label="U-RMA Local Kernel (BGE-33M, lam=0.25..6)"
    )

    # Highlight U_RMA_Default (lam=1.0)
    u_def_x = fb_bge["U_RMA_Default"]["stream_eval"]["nll"]
    u_def_y = fb_bge["U_RMA_Default"]["holdouts"]["auditor_ret"]["acc"] * 100.0
    ax2.scatter([u_def_x], [u_def_y], s=140, color="#1D4ED8", edgecolor="white", linewidth=1.6, zorder=6)

    # Reference points: Frozen Base, GlobalRecal, Online LoRA
    froz_x, froz_y = g1a["frozen_base"]["ft_nll"], g1a["frozen_base"]["au_acc"] * 100.0
    lora_x, lora_y = g1a["online_lora_ref"]["ft_nll"], g1a["online_lora_ref"]["au_acc"] * 100.0
    recal_x = fb_bge["GlobalRecal_hl400"]["stream_eval"]["nll"]
    recal_y = fb_bge["GlobalRecal_hl400"]["holdouts"]["auditor_ret"]["acc"] * 100.0

    ax2.scatter([froz_x], [froz_y], s=110, marker="D", color="#64748B", zorder=6, label="Frozen FinBERT")
    ax2.scatter([recal_x], [recal_y], s=110, marker="P", color="#94A3B8", edgecolor="#334155", zorder=6, label="GlobalRecal (hl=400)")
    ax2.scatter([lora_x], [lora_y], s=135, marker="X", color="#DC2626", zorder=6, label="Online LoRA (white-box)")

    # Reference line at Frozen Auditor Accuracy
    ax2.axhline(froz_y, color="#64748B", linestyle=":", linewidth=1.2, alpha=0.75)

    # Clean, non-overlapping annotations placed in open whitespace
    ax2.annotate(
        "CalLin CausalSel (l2=0.5)\nBest target (0.490 NLL)\nbut -9.5pp forgetting",
        xy=(cl_nd_x[0], cl_nd_y[0]),
        xytext=(0.474, 85.4),
        fontsize=8.0,
        fontweight="bold",
        color="#047857",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1, connectionstyle="arc3,rad=0.12"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.7),
    )
    ax2.annotate(
        "U-RMA Default\n(0.534 NLL, 89.8% AU)\nStrictly dominates\nCalLin hl400 l2=2",
        xy=(u_def_x, u_def_y),
        xytext=(0.562, 85.1),
        fontsize=8.0,
        fontweight="bold",
        color="#1D4ED8",
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.7),
    )
    ax2.annotate(
        "Online LoRA (white-box)\n(0.539 NLL, 78.3% AU)",
        xy=(lora_x, lora_y),
        xytext=(0.562, 78.0),
        fontsize=8.0,
        fontweight="bold",
        color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
    )
    ax2.annotate(
        "GlobalRecal\n(0.592, 91.3%)",
        xy=(recal_x, recal_y),
        xytext=(0.625, 91.3),
        fontsize=7.9,
        color="#334155",
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.9),
    )
    ax2.annotate(
        "Frozen\n(0.711, 89.3%)",
        xy=(froz_x, froz_y),
        xytext=(0.668, 86.2),
        fontsize=7.9,
        color="#475569",
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.9),
    )

    ax2.set_xlabel("FinTwit Target Stream NLL  (Lower is Better -> Left)")
    ax2.set_ylabel("Auditor Retention Acc (%)  (Higher is Better)")
    ax2.set_title(
        "B. Adaptation vs. Cross-Style Retention (FinBERT + BGE-33M)\n(Global Linear Leaks Globally; Local Kernel Preserves High-Retention Frontier)",
        pad=10,
    )
    ax1.set_title(
        "A. Threat 1 Fires 6/6 on Target NLL\n(Yet CalLin & U-RMA Both Beat Recalibrated RAG-ICL & Blend)",
        pad=10,
    )
    ax2.set_xlim(0.468, 0.735)
    ax2.set_ylim(76.8, 93.4)
    ax2.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.13), fontsize=7.9, ncol=2)

    fig.suptitle(
        "Gauntlet 3 (Threat 1 Kill-Test): Calibrated Linear Head vs. U-RMA & Recalibrated RAG-ICL (PR #29 Standards)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
