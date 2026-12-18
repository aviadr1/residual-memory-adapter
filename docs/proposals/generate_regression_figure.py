"""Generate 2-panel 300-DPI figure of the verified tabular/time-series regression results from review/peer-review-tabular.md."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT_PNG = Path(__file__).resolve().parent / "fig_regression_evidence.png"


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#CBD5E1",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Panel A: RMSE Gain Across All 7 Regression Streams (review/peer-review-tabular.md)
    # =========================================================================
    streams = [
        "UK Air Quality\n(hourly, multi-stn)",
        "Toulouse Bikes\n(spatiotemporal)",
        "Bike Sharing\n(hourly, 1-wk delay)",
        "NYC Taxis\n(temporal)",
        "Elevators\n(shuffled control)",
        "King County\nHouses",
        "Online News\nPopularity",
    ]
    gain_vs_froz_recal = [15.8, 9.3, 9.1, 4.9, 3.7, 1.9, 1.1]
    gain_vs_best_non = [15.4, 9.3, 7.5, 3.7, 1.5, 1.4, 0.6]

    y = np.arange(len(streams))
    h = 0.34
    b1 = ax1.barh(y - h / 2, gain_vs_froz_recal, height=h, color="#64748B", alpha=0.85, label="Frozen+Adapter vs. Frozen+Recal (median -4.9%)")
    b2 = ax1.barh(y + h / 2, gain_vs_best_non, height=h, color="#0F766E", alpha=0.95, label="Best Adapter vs. Best Non-Adapter incl. Retrain+Recal (median -3.7%)")

    for bars, col, fw in [(b1, "#475569", "normal"), (b2, "#0F766E", "bold")]:
        for bar in bars:
            w = bar.get_width()
            ax1.text(w + 0.25, bar.get_y() + bar.get_height() / 2, f"-{w:.1f}%", va="center", ha="left", fontsize=8.0, color=col, fontweight=fw)

    ax1.axvline(3.7, color="#0F766E", linestyle="--", linewidth=1.1, alpha=0.7)
    ax1.text(3.9, 6.25, "Median vs. Best\nNon-Adapter: -3.7%", fontsize=7.8, color="#0F766E", fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(streams, fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 19.2)
    ax1.set_xlabel("RMSE Reduction (%)  —  Higher = Larger Gain (Development Streams, Single Seed)")
    ax1.set_title("A. Regression Residual Gains vs. Retrain + Recal\n(Strongest on Short-Term Structure; Held-Out Sensors Negative)", pad=10, fontsize=10.2)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), fontsize=7.8, ncol=1)

    # =========================================================================
    # Panel B: Bike Sharing Lagged Forecasting Check (1-Week Label Delay)
    # =========================================================================
    labels = [
        "Frozen\n(orig)",
        "Frozen+Lags\n(bare)",
        "Retrain\n(bare)",
        "Retrain+Lags\n(bare)",
        "Frozen+Lags\n+Recal",
        "Ridge\n(froz+lags)",
        "Retrain+Lags\n+Recal",
        "Frozen\n+Recal",
        "Retrain\n+Recal",
        "Frozen\n+Adapter",
        "Retrain\n+Adapter",
    ]
    rmses = [115.72, 94.85, 83.99, 79.42, 75.41, 67.09, 67.01, 64.17, 58.79, 58.31, 54.40]
    colors = [
        "#CBD5E1", "#CBD5E1", "#94A3B8", "#94A3B8",
        "#64748B", "#D97706", "#64748B", "#475569", "#334155",
        "#0EA5E9", "#0F766E",
    ]

    x = np.arange(len(labels))
    bars = ax2.bar(x, rmses, width=0.68, color=colors, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, rmses):
        fw = "bold" if val < 59.0 or abs(val - 67.09) < 0.1 else "normal"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.5,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight=fw,
            color="#1E293B",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.1, rotation=32, ha="right")
    ax2.set_ylim(0, 128)
    ax2.set_ylabel("Bike Sharing RMSE  (Lower is Better)")
    ax2.set_title("B. Bike Sharing (1-Wk Delay): Lagged-Feature Check\n(Ridge+Lags 67.1 vs. Retrain+Adapter 54.4; 1-Hr Delay Untested)", pad=10, fontsize=10.2)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.set_axisbelow(True)

    fig.suptitle(
        "Verified Time-Series & Tabular Regression Evidence (Source: review/peer-review-tabular.md, PR #29)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.94], w_pad=2.4)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
