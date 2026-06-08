from pathlib import Path
import sys
from collections import Counter
from matplotlib.lines import Line2D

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
CM_PER_INCH = 2.54


def viridis_colors():
    cmap = plt.cm.viridis
    vals = np.linspace(0.12, 0.88, len(CONDITIONS))
    colors = {c: cmap(v) for c, v in zip(CONDITIONS, vals)}
    colors["nonresponsive"] = (0.68, 0.68, 0.68, 1.0)
    return colors


def cm_to_inch(cm):
    return cm / CM_PER_INCH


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
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=600)
    fig.savefig(base.with_name(base.stem + "_ppt.png"), bbox_inches="tight", dpi=900)
    plt.close(fig)

    # text-free version for figure assembly
    fig2, ax2 = plt.subplots(figsize=(6.2, 6.2))
    ax2.pie(
        sizes,
        labels=None,
        colors=colors,
        startangle=90,
        wedgeprops={"linewidth": 0.6, "edgecolor": "white"},
    )
    ax2.set_title("")
    plt.tight_layout()
    base2 = OUT_DIR / "pie_rank1_prem1_post2_viridis_Arial8_noText"
    fig2.savefig(base2.with_suffix(".pdf"), bbox_inches="tight")
    fig2.savefig(base2.with_suffix(".svg"), bbox_inches="tight")
    fig2.savefig(base2.with_suffix(".png"), bbox_inches="tight", dpi=600)
    fig2.savefig(base2.with_name(base2.stem + "_ppt.png"), bbox_inches="tight", dpi=900)
    plt.close(fig2)

    # final-size exports for A4/PPT placement: 3 cm x 3 cm
    final_cm = 3.0
    final_in = cm_to_inch(final_cm)

    fig3, ax3 = plt.subplots(figsize=(final_in, final_in))
    wedges3, texts3, autotexts3 = ax3.pie(
        sizes,
        labels=None,
        colors=colors,
        autopct="%1.0f%%",
        pctdistance=0.68,
        startangle=90,
        textprops={"fontsize": 4.8, "color": "white"},
        wedgeprops={"linewidth": 0.35, "edgecolor": "white"},
    )
    for t in autotexts3:
        t.set_color("white")
        t.set_fontfamily("Arial")
        t.set_fontsize(4.8)
    ax3.set_title("")
    plt.tight_layout(pad=0.04)
    base3 = OUT_DIR / "pie_rank1_prem1_post2_viridis_Arial_final3cm_whitePct"
    fig3.savefig(base3.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.005)
    fig3.savefig(base3.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.005)
    fig3.savefig(base3.with_suffix(".png"), bbox_inches="tight", pad_inches=0.005, dpi=900)
    plt.close(fig3)

    fig4, ax4 = plt.subplots(figsize=(final_in, final_in))
    ax4.pie(
        sizes,
        labels=None,
        colors=colors,
        startangle=90,
        wedgeprops={"linewidth": 0.35, "edgecolor": "white"},
    )
    ax4.set_title("")
    plt.tight_layout(pad=0.04)
    base4 = OUT_DIR / "pie_rank1_prem1_post2_viridis_Arial_final3cm_noText"
    fig4.savefig(base4.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.005)
    fig4.savefig(base4.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.005)
    fig4.savefig(base4.with_suffix(".png"), bbox_inches="tight", pad_inches=0.005, dpi=900)
    plt.close(fig4)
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
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=600)
    fig.savefig(base.with_name(base.stem + "_ppt.png"), bbox_inches="tight", dpi=900)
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
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=600)
    fig.savefig(base.with_name(base.stem + "_ppt.png"), bbox_inches="tight", dpi=900)
    mouse_df.to_csv(base.with_name(base.stem + "_per_mouse.csv"), index=False)
    plt.close(fig)

    # tighter ylim version
    fig2, ax2 = plt.subplots(figsize=(8.6, 4.6))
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
        ax=ax2,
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
        ax=ax2,
    )
    handles, labels = ax2.get_legend_handles_labels()
    ax2.legend(
        handles[: len(CONDITIONS)],
        labels[: len(CONDITIONS)],
        title="Condition",
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
        fontsize=8,
        title_fontsize=8,
    )
    ax2.axhline(0, linestyle="--", color="gray", linewidth=0.6)
    ax2.set_ylabel("Mean Z-score per mouse", fontsize=8)
    ax2.set_xlabel("Condition group", fontsize=8)
    ax2.set_title("")
    ax2.tick_params(labelsize=8)
    ax2.grid(False)
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax2.spines[spine].set_linewidth(0.5)
    ax2.set_ylim(-0.9, 2.2)
    plt.tight_layout()
    base2 = OUT_DIR / "groupedbar_rank1_prem1_post2_mouseSE_viridis_Arial8_narrow_tightY"
    fig2.savefig(base2.with_suffix(".pdf"), bbox_inches="tight")
    fig2.savefig(base2.with_suffix(".svg"), bbox_inches="tight")
    fig2.savefig(base2.with_suffix(".png"), bbox_inches="tight", dpi=600)
    fig2.savefig(base2.with_name(base2.stem + "_ppt.png"), bbox_inches="tight", dpi=900)
    plt.close(fig2)

    # final-size export for A4/PPT placement: 8 cm wide x 6 cm high
    final_w_cm = 8.0
    final_h_cm = 6.0
    fig3, ax3 = plt.subplots(figsize=(cm_to_inch(final_w_cm), cm_to_inch(final_h_cm)))
    sns.barplot(
        data=mouse_df,
        x="DominantType",
        y="MouseMeanZScore",
        hue="Condition",
        order=all_groups,
        hue_order=CONDITIONS,
        palette=palette_colors,
        errorbar="se",
        err_kws={"linewidth": 0.8},
        capsize=0.08,
        ax=ax3,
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
        alpha=0.32,
        size=1.6,
        ax=ax3,
    )
    handles, labels = ax3.get_legend_handles_labels()
    if ax3.legend_ is not None:
        ax3.legend_.remove()
    ax3.axhline(0, linestyle="--", color="gray", linewidth=0.45)
    ax3.set_ylabel("Mean Z-score per mouse", fontsize=8)
    ax3.set_xlabel("Condition group", fontsize=8)
    ax3.set_title("")
    ax3.tick_params(labelsize=8, width=0.45, length=2.5)
    ax3.grid(False)
    for spine in ["top", "right"]:
        ax3.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax3.spines[spine].set_linewidth(0.45)
    ax3.set_ylim(-0.9, 2.2)
    plt.tight_layout(pad=0.12)
    base3 = OUT_DIR / "groupedbar_rank1_prem1_post2_mouseSE_viridis_Arial8_final8x6cm"
    fig3.savefig(base3.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig3.savefig(base3.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.01)
    fig3.savefig(base3.with_suffix(".png"), bbox_inches="tight", pad_inches=0.01, dpi=900)
    plt.close(fig3)

    fig5, ax5 = plt.subplots(figsize=(cm_to_inch(final_w_cm), cm_to_inch(final_h_cm)))
    sns.barplot(
        data=mouse_df,
        x="DominantType",
        y="MouseMeanZScore",
        hue="Condition",
        order=all_groups,
        hue_order=CONDITIONS,
        palette=palette_colors,
        errorbar="se",
        err_kws={"linewidth": 0.8},
        capsize=0.08,
        ax=ax5,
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
        alpha=0.32,
        size=1.6,
        ax=ax5,
    )
    if ax5.legend_ is not None:
        ax5.legend_.remove()
    ax5.axhline(0, linestyle="--", color="gray", linewidth=0.45)
    ax5.set_xlabel("")
    ax5.set_ylabel("")
    ax5.set_title("")
    ax5.set_xticklabels([])
    ax5.set_yticklabels([])
    ax5.tick_params(width=0.45, length=2.5)
    ax5.grid(False)
    for spine in ["top", "right"]:
        ax5.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax5.spines[spine].set_linewidth(0.45)
    ax5.set_ylim(-0.9, 2.2)
    plt.tight_layout(pad=0.12)
    base5 = OUT_DIR / "groupedbar_rank1_prem1_post2_mouseSE_viridis_Arial8_final8x6cm_noText"
    fig5.savefig(base5.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig5.savefig(base5.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.01)
    fig5.savefig(base5.with_suffix(".png"), bbox_inches="tight", pad_inches=0.01, dpi=900)
    plt.close(fig5)

    legend_handles = [
        Line2D([0], [0], marker="s", linestyle="none", markersize=6,
               markerfacecolor=palette_colors[i], markeredgecolor=palette_colors[i], label=cond)
        for i, cond in enumerate(CONDITIONS)
    ]
    fig4, ax4 = plt.subplots(figsize=(cm_to_inch(3.2), cm_to_inch(4.0)))
    ax4.axis("off")
    ax4.legend(
        handles=legend_handles,
        labels=CONDITIONS,
        title="Condition",
        loc="center left",
        fontsize=8,
        title_fontsize=8,
        frameon=False,
        handletextpad=0.5,
        labelspacing=0.45,
        borderaxespad=0.0,
    )
    plt.tight_layout(pad=0.02)
    base4 = OUT_DIR / "groupedbar_rank1_prem1_post2_mouseSE_viridis_Arial8_final8x6cm_legend"
    fig4.savefig(base4.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig4.savefig(base4.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.01)
    fig4.savefig(base4.with_suffix(".png"), bbox_inches="tight", pad_inches=0.01, dpi=900)
    plt.close(fig4)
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
