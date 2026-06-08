from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent))
import analyze

CONDITIONS = ["hardsilicone", "softwood", "sponge", "styrofoam", "cricket", "food"]
OUT_DIR = Path(r"D:\neurons\figure2_7cond\outputs\hardsilicone_priority_baseline1s_recolor")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    match_df = analyze._cached_match_df(80.0)
    pivot_dict, shared_keys = analyze._cached_traces(match_df, CONDITIONS, (-1, 2))
    _, neuron_classes = analyze.score_and_plot(
        pivot_dict, shared_keys, CONDITIONS, (-1, 2), (0, 1),
        priority_cond="hardsilicone", priority_auc_thresh=0.6,
    )

    rw_min, rw_max = 0, 1
    color_map = analyze._group_colors(CONDITIONS)
    all_groups = [c for c in CONDITIONS if any(v == c for v in neuron_classes.values())]
    if any(v == "nonresponsive" for v in neuron_classes.values()):
        all_groups = all_groups + ["nonresponsive"]

    records = []
    for cond in CONDITIONS:
        df = pivot_dict[cond]
        win_cols = df.columns[(df.columns >= rw_min) & (df.columns <= rw_max)]
        for neuron, grp in neuron_classes.items():
            if neuron not in df.index:
                continue
            records.append({
                "DominantType": grp,
                "Condition": cond,
                "Neuron": neuron,
                "ZScore": float(df.loc[neuron, win_cols].mean()),
            })

    df_plot = pd.DataFrame(records)
    palette_colors = [color_map[c] for c in CONDITIONS]

    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = 8

    fig, ax = plt.subplots(figsize=(max(10, len(all_groups) * 1.6), 5))
    sns.barplot(
        data=df_plot, x="DominantType", y="ZScore", hue="Condition",
        order=all_groups, hue_order=CONDITIONS,
        palette=palette_colors, errorbar="se",
        err_kws={"linewidth": 1.5}, capsize=0.12, ax=ax,
    )
    sns.stripplot(
        data=df_plot, x="DominantType", y="ZScore", hue="Condition",
        order=all_groups, hue_order=CONDITIONS,
        dodge=True, marker="o", palette="dark:black",
        alpha=0.35, size=3, ax=ax,
    )

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[:len(CONDITIONS)], labels[:len(CONDITIONS)],
        title="Condition", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8,
    )
    ax.axhline(0, linestyle="--", color="gray", linewidth=0.8)
    ax.set_ylabel("Mean Z-score (response window)", fontsize=8)
    ax.set_xlabel("Condition group", fontsize=8)
    ax.set_title("")
    ax.tick_params(labelsize=8)
    ax.grid(False)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(0.5)

    plt.tight_layout()
    base = OUT_DIR / "groupedbar_rank1_prem1_post2_notitle"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=600)
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(base)


if __name__ == "__main__":
    main()
