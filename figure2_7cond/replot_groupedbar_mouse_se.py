from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.multicomp import pairwise_tukeyhsd

sys.path.insert(0, str(Path(__file__).parent))
import analyze


OUT_DIR = Path(r"D:\neurons\figure2_7cond\outputs\hardsilicone_priority_baseline1s_recolor")
CONDITIONS = ["hardsilicone", "softwood", "sponge", "styrofoam", "cricket", "food"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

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

    rw_min, rw_max = (0, 1)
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
            mouse = neuron.split("_")[0]
            records.append(
                {
                    "DominantType": grp,
                    "Condition": cond,
                    "Neuron": neuron,
                    "Mouse": mouse,
                    "ZScore": float(df.loc[neuron, win_cols].mean()),
                }
            )

    df_plot = pd.DataFrame(records)
    mouse_df = (
        df_plot.groupby(["DominantType", "Condition", "Mouse"], as_index=False)["ZScore"]
        .mean()
        .rename(columns={"ZScore": "MouseMeanZScore"})
    )

    palette_colors = [color_map[c] for c in CONDITIONS]

    def compact_letters(sub_df, hue_order):
        if sub_df["Condition"].nunique() <= 1:
            return {c: "a" for c in hue_order}
        tukey = pairwise_tukeyhsd(
            endog=sub_df["MouseMeanZScore"],
            groups=sub_df["Condition"],
            alpha=0.05,
        )
        summary = pd.DataFrame(
            tukey._results_table.data[1:],
            columns=tukey._results_table.data[0],
        )
        means = sub_df.groupby("Condition")["MouseMeanZScore"].mean().reindex(hue_order)
        conds = [c for c in hue_order if c in means.index and not pd.isna(means[c])]
        reject = {(a, b): False for a in conds for b in conds}
        for _, row in summary.iterrows():
            a = row["group1"]
            b = row["group2"]
            r = bool(row["reject"])
            reject[(a, b)] = r
            reject[(b, a)] = r

        letters = []
        cond_to_letters = {c: [] for c in conds}
        alphabet = list("abcdefghijklmnopqrstuvwxyz")
        for cond in sorted(conds, key=lambda c: means[c], reverse=True):
            placed = False
            for li, members in enumerate(letters):
                if all(not reject[(cond, m)] for m in members):
                    members.append(cond)
                    cond_to_letters[cond].append(alphabet[li])
                    placed = True
            if not placed:
                letters.append([cond])
                cond_to_letters[cond].append(alphabet[len(letters) - 1])

            # back-fill current condition into any compatible existing letters
            for li, members in enumerate(letters[:-1] if placed else letters[:-1]):
                if cond not in members and all(not reject[(cond, m)] for m in members):
                    members.append(cond)
                    cond_to_letters[cond].append(alphabet[li])

        return {c: "".join(cond_to_letters[c]) if cond_to_letters[c] else "" for c in conds}, summary

    fig, ax = plt.subplots(figsize=(max(10, len(all_groups) * 1.6), 5))
    sns.barplot(
        data=mouse_df,
        x="DominantType",
        y="MouseMeanZScore",
        hue="Condition",
        order=all_groups,
        hue_order=CONDITIONS,
        palette=palette_colors,
        errorbar="se",
        err_kws={"linewidth": 1.5},
        capsize=0.12,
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
        alpha=0.55,
        size=4,
        ax=ax,
    )

    # Add compact-letter display per group using Tukey HSD on mouse-level means.
    y_min = float(mouse_df["MouseMeanZScore"].min())
    y_max = float(mouse_df["MouseMeanZScore"].max())
    y_span = y_max - y_min if y_max > y_min else 1.0
    letters_dump = []
    bar_patches = [p for p in ax.patches if p.get_width() > 0]
    n_hue = len(CONDITIONS)
    for gi, grp in enumerate(all_groups):
        sub = mouse_df[mouse_df["DominantType"] == grp]
        cld, summary = compact_letters(sub, CONDITIONS)
        letters_dump.append(f"\n=== {grp} ===\n")
        letters_dump.append(summary.to_string(index=False) + "\n")
        letters_dump.append("CLD: " + ", ".join(f"{k}={v}" for k, v in cld.items()) + "\n")
        group_patches = bar_patches[gi * n_hue:(gi + 1) * n_hue]
        for patch, cond in zip(group_patches, CONDITIONS):
            txt = cld.get(cond, "")
            if not txt:
                continue
            x = patch.get_x() + patch.get_width() / 2
            h = patch.get_height()
            offset = 0.04 * y_span if h >= 0 else -0.06 * y_span
            y = h + offset
            va = "bottom" if h >= 0 else "top"
            ax.text(x, y, txt, ha="center", va=va, fontsize=8)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[: len(CONDITIONS)],
        labels[: len(CONDITIONS)],
        title="Condition",
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
        fontsize=8,
    )
    ax.axhline(0, linestyle="--", color="gray", linewidth=0.8)
    ax.set_ylabel("Mean Z-score per mouse (response window)")
    ax.set_xlabel("Condition group")
    ax.set_title(f"Mean activity per group × condition  (mouse-level SE, resp win {rw_min}-{rw_max}s)")
    ax.grid(False)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(0.5)

    plt.tight_layout()
    base = OUT_DIR / "groupedbar_rank1_prem1_post2_mouseSE"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=600)
    plt.close(fig)

    df_plot.to_csv(base.with_name(base.stem + "_per_neuron.csv"), index=False)
    mouse_df.to_csv(base.with_name(base.stem + "_per_mouse.csv"), index=False)
    with open(base.with_name(base.stem + "_tukey_cld.txt"), "w", encoding="utf-8") as f:
        f.write("".join(letters_dump))
    print(base)


if __name__ == "__main__":
    main()
