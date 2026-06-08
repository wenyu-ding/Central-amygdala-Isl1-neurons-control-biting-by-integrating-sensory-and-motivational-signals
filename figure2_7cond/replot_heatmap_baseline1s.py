from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze


OUT_DIR = Path(r"D:\neurons\figure2_7cond\outputs\hardsilicone_priority_baseline1s_recolor")
CONDITIONS = ["hardsilicone", "softwood", "sponge", "styrofoam", "cricket", "food"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = 8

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
    sample_cols = next(iter(pivot_dict.values())).columns
    win_cols = sample_cols[(sample_cols >= rw_min) & (sample_cols <= rw_max)]

    def mean_resp(neuron, cond):
        return float(np.nanmean(pivot_dict[cond].loc[neuron, win_cols].values))

    ordered, boundaries, cur = [], [], 0
    for cond in CONDITIONS:
        subset = [n for n in shared_keys if neuron_classes[n] == cond]
        if not subset:
            continue
        subset_sorted = sorted(subset, key=lambda n, c=cond: mean_resp(n, c), reverse=True)
        ordered.extend(subset_sorted)
        cur += len(subset_sorted)
        boundaries.append(cur)

    total_means = {}
    assign_cols = sample_cols[(sample_cols >= 0) & (sample_cols <= 1)]
    for n in shared_keys:
        total_means[n] = max(float(np.nanmean(pivot_dict[c].loc[n, assign_cols].values)) for c in CONDITIONS)

    nonresp = sorted(
        [n for n in shared_keys if neuron_classes[n] == "nonresponsive"],
        key=lambda n: total_means[n],
        reverse=True,
    )
    ordered.extend(nonresp)
    cur += len(nonresp)
    boundaries.append(cur)

    tmin, tmax = (-1, 2)
    base_width_in = 12.8
    base_height_in = 9.8
    target_height_cm = 6.0
    cm_to_in = 1 / 2.54
    target_height_in = target_height_cm * cm_to_in
    target_width_in = base_width_in * (target_height_in / base_height_in)
    fig = plt.figure(figsize=(target_width_in, target_height_in), facecolor="white")
    gs = GridSpec(
        1,
        len(CONDITIONS) + 1,
        figure=fig,
        width_ratios=[1, 1, 1, 1, 1, 1, 0.18],
        wspace=0.06,
    )

    axes = [fig.add_subplot(gs[0, i]) for i in range(len(CONDITIONS))]
    cax = fig.add_subplot(gs[0, len(CONDITIONS)])

    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="lightgrey")

    for i, cond in enumerate(CONDITIONS):
        data = pivot_dict[cond].loc[ordered]
        data = data.loc[:, (data.columns >= tmin) & (data.columns <= tmax)]
        ax = axes[i]
        sns.heatmap(
            data,
            cmap=cmap,
            vmin=0,
            vmax=3,
            ax=ax,
            xticklabels=False,
            yticklabels=False,
            cbar=(i == len(CONDITIONS) - 1),
            cbar_ax=cax if i == len(CONDITIONS) - 1 else None,
            mask=data.isna(),
        )
        ax.set_title(cond, fontsize=8, pad=4)
        ax.set_xlabel("")
        if i == 0:
            ax.set_ylabel("Neuron", fontsize=8)
        else:
            ax.set_ylabel("")
        time_vals = data.columns.astype(float).values
        zero_idx = int(np.argmin(np.abs(time_vals)))
        ax.axvline(zero_idx, color="white", lw=0.6, ls="--")
        for b in boundaries[:-1]:
            ax.axhline(b, color="white", lw=0.5)
        ax.tick_params(length=0)

    cax.tick_params(labelsize=8, length=1.5, pad=1)

    base = OUT_DIR / "heatmap_rank1_prem1_post2_whitezero_noscalebar_A4_Arial8_h6cm"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=450)
    plt.close(fig)
    print(base)


if __name__ == "__main__":
    main()
