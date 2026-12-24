"""Plot held-out Macro-F1 and the CPU latency/quality trade-off."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from protocol import RESULTS

LABELS = {
    "codet5_frozen": "CodeT5 đóng băng", "codet5_finetuned": "CodeT5 tinh chỉnh",
}
COLORS = ["#1F62AA", "#007D73"]
HOLDOUTS = {
    "test_python": "AIGCodeSet\nGemini",
    "test_generator": "AIGCodeSet\nCodestral",
    "droid_python": "Droid\nPython",
    "droid_java": "Droid\nJava",
}


def main():
    report = json.loads((RESULTS / "tong_hop.json").read_text(encoding="utf-8"))
    methods = report["methods"]
    fig, (quality, tradeoff) = plt.subplots(
        1, 2, figsize=(13.0, 4.7), layout="constrained", gridspec_kw={"width_ratios": [1.45, 1]}
    )
    fig.set_facecolor("#FFFFFF")
    fig.suptitle("Phát hiện mã AI  ·  Hiệu năng và độ trễ trên CPU",
                 fontsize=16, fontweight="bold", color="#162B40")

    x = np.arange(len(HOLDOUTS))
    width = 0.30
    for i, (name, label) in enumerate(LABELS.items()):
        color = COLORS[i]
        result = methods[name]
        scores = [result["evaluations"][split]["macro_f1"] for split in HOLDOUTS]
        quality.bar(x + (i - 0.5) * width, scores, width=width, label=label, color=color)
        delay = result["resources"]["batch1_ms_p50"]
        tradeoff.scatter(delay, scores[0], s=78, color=color, edgecolors="white", linewidths=0.8, zorder=3)
    quality.set_title("Macro-F1 theo tập kiểm thử", loc="left", fontsize=12, fontweight="bold")
    quality.set_xticks(x, HOLDOUTS.values())
    quality.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncols=2, frameon=False,
                   fontsize=9)
    tradeoff.set_title("Macro-F1 trên AIGCodeSet Gemini", loc="left", fontsize=12, fontweight="bold")
    tradeoff.set_xscale("log")
    tradeoff.set_xlabel("Độ trễ p50 cho 1 mẫu (ms, thang log)")
    tradeoff.grid(axis="x", color="#E4EBF2", linewidth=0.7)
    for ax in (quality, tradeoff):
        ax.set_ylim(0, 1.01)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#DDE5ED", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#AABAC8")
        ax.tick_params(length=0, colors="#294254")
    fig.savefig(RESULTS / "hieu_nang_va_do_tre.png", dpi=190, bbox_inches="tight")


if __name__ == "__main__":
    main()

