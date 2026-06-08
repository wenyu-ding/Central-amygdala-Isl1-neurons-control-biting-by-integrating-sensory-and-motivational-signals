from pathlib import Path
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent))
import analyze


OUT_DIR = Path(r"D:\neurons\figure2_7cond\outputs\hardsilicone_priority_baseline1s_recolor")
CONDITIONS = ["hardsilicone", "softwood", "sponge", "styrofoam", "cricket", "food"]


def viridis_colors():
    cmap = plt.cm.viridis
    vals = np.linspace(0.12, 0.88, len(CONDITIONS))
    colors = {c: cmap(v) for c, v in zip(CONDITIONS, vals)}
    colors["nonresponsive"] = (0.68, 0.68, 0.68, 1.0)
    return colors


def load_data():
    match_df = analyze._cached_match_df(80.0)
    pivot_dict, shared_keys = analyze._cached_traces(match_df, CONDITIONS, (-1, 2))
    _, neuron_classes = analyze.score_and_plot(
        pivot_dict,
        shared_keys,
        CONDITIONS,
        (-1, 2),
        (0, 1),
        priority_cond="hardsilicone",
        priority_auc_thresh=0.6,
    )
    return pivot_dict, shared_keys, neuron_classes


def build_neuron_df(pivot_dict, neuron_classes, response_window=(0, 1)):
    rw_min, rw_max = response_window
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
            records.append(
                {
                    "Group": grp,
                    "DominantType": grp,
                    "Condition": cond,
                    "Neuron": neuron,
                    "Mouse": neuron.split("_")[0],
                    "MeanActivity": float(df.loc[neuron, win_cols].mean()),
                    "ZScore": float(df.loc[neuron, win_cols].mean()),
                }
            )
    return pd.DataFrame(records), all_groups


def replot_pie(neuron_classes):
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = 8
    color_map = viridis_colors()
    all_groups = CONDITIONS + ["nonresponsive"]
    counts = Counter(neuron_classes.values())
    groups = [g for g in all_groups if counts.get(g, 0) > 0]
    sizes = [counts[g] for g in groups]
    labels = [f"{g}\n(n={counts[g]})" for g in groups]
    colors = [color_map[g] for g in groups]

    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 8, "color": "white"},
        wedgeprops={"linewidth": 0.6, "edgecolor": "white"},
    )
    for t in texts + autotexts:
        t.set_color("white")
        t.set_fontfamily("Arial")
        t.set_fontsize(8)
    ax.set_title("")
    plt.tight_layout()
    base = OUT_DIR / "pie_rank1_prem1_post2_viridis_Arial8_whiteText"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=600)
    plt.close(fig)
    return base


def replot_boxplot(plot_df, all_groups):
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = 8
    palette = {c: viridis_colors()[c] for c in CONDITIONS}

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    sns.boxplot(
        data=plot_df,
        x="Group",
        y="MeanActivity",
        hue="Condition",
        order=all_groups,
        hue_order=CONDITIONS,
        palette=palette,
        ax=ax,
        linewidth=0.7,
        fliersize=1.8,
        width=0.72,
    )
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.6)
    ax.set_xlabel("Condition group", fontsize=8)
    ax.set_ylabel("Mean z-score (response window)", fontsize=8)
    ax.set_title("")
    ax.legend(title="Condition", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, title_fontsize=8)
    ax.tick_params(labelsize=8)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(0.5)
    plt.tight_layout()
    base = OUT_DIR / "boxplot_rank1_prem1_post2_viridis_Arial8"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=600)
    plt.close(fig)
    return base


def replot_groupedbar_mouse_se(plot_df, all_groups):
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = 8
    palette_colors = [viridis_colors()[c] for c in CONDITIONS]

    mouse_df = (
        plot_df.groupby(["DominantType", "Condition", "Mouse"], as_index=False)["ZScore"]
        .mean()
        .rename(columns={"ZScore": "MouseMeanZScore"})
    )

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    sns.barplot(
        data=mouse_df,
        x="DominantType",
        y="MouseMeanZScore",
        hue="Condition",
        order=all_groups,
        hue_order=CONDITIONS,
        palette=palette_colors,
        errorbar="se",
        err_kws={"linewidth": 1.2},
        capsize=0.10,
        ax=ax,
    )
    sns.stripplot(
        data=mouse_df,
        x="DominantType",
        y="MouseMeanZScore",
        hue="Condition",
        order=all_groups,
        hue_order=CONDITIONS,
        dodge=True,
        marker="o",
        palette="dark:black",
        alpha=0.5,
        size=3.6,
        ax=ax,
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[: len(CONDITIONS)],
        labels[: len(CONDITIONS)],
        title="Condition",
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
        fontsize=8,
        title_fontsize=8,
    )
    ax.axhline(0, linestyle="--", color="gray", linewidth=0.6)
    ax.set_ylabel("Mean Z-score per mouse", fontsize=8)
    ax.set_xlabel("Condition group", fontsize=8)
    ax.set_title("")
    ax.tick_params(labelsize=8)
    ax.grid(False)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(0.5)
    plt.tight_layout()
    base = OUT_DIR / "groupedbar_rank1_prem1_post2_mouseSE_viridis_Arial8_narrow"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=600)
    mouse_df.to_csv(base.with_name(base.stem + "_per_mouse.csv"), index=False)
    plt.close(fig)
    return base


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pivot_dict, shared_keys, neuron_classes = load_data()
    plot_df, all_groups = build_neuron_df(pivot_dict, neuron_classes)
    pie_base = replot_pie(neuron_classes)
    box_base = replot_boxplot(plot_df, all_groups)
    bar_base = replot_groupedbar_mouse_se(plot_df, all_groups)
    print(pie_base)
    print(box_base)
    print(bar_base)


if __name__ == "__main__":
    main()
