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
from config import FOOTPRINT_7COND


OUT_DIR = Path(r"D:\neurons\figure2_7cond\outputs\FigureS2")
CONDITIONS = ["hardsilicone", "softwood", "sponge", "styrofoam", "cricket", "food"]
DISPLAY_LABELS = {
    "hardsilicone": "Silicone",
    "softwood": "Softwood",
    "sponge": "Sponge",
    "styrofoam": "Polystyrene foam",
    "cricket": "Cricket",
    "food": "Food",
    "nonresponsive": "Nonresponsive",
}
SHORT_DISPLAY_LABELS = {
    **DISPLAY_LABELS,
    "styrofoam": "Polystyrene\nfoam",
}
FILE_LABELS = {
    "hardsilicone": "silicone",
    "softwood": "softwood",
    "sponge": "sponge",
    "styrofoam": "polystyrene_foam",
    "cricket": "cricket",
    "food": "food",
}
COND_COLORS = {
    "hardsilicone": "#1596B2",
    "softwood": "#2FBF71",
    "sponge": "#5A78D1",
    "styrofoam": "#3AB6C6",
    "cricket": "#D66AA7",
    "food": "#D29A2E",
    "nonresponsive": "#8E8E8E",
}
TIME_WINDOW = (-1, 2)
PANEL_A_TIME_WINDOW = (-1, 8)
RESPONSE_WINDOW = (0, 1)
PANEL_A_POST_BITE_WINDOW = (0, 8)
PANEL_A_N_BINS = 20
PNG_DPI = 600
PANEL_A_AXIS_WIDTH_CM = 3.0
PANEL_A_AXIS_HEIGHT_CM = 2.2
PANEL_A_FIG_WIDTH_CM = 4.45
PANEL_A_FIG_HEIGHT_CM = 3.95
PANEL_A_LEFT_MARGIN_CM = 0.95
PANEL_A_BOTTOM_MARGIN_CM = 0.75


def cm_to_inch(cm):
    return cm / 2.54


def load_current_data():
    match_df = analyze._cached_match_df(80.0)
    pivot_dict, shared_keys = analyze._cached_traces(match_df, CONDITIONS, TIME_WINDOW)
    _, neuron_classes = analyze.score_and_plot(
        pivot_dict,
        shared_keys,
        CONDITIONS,
        TIME_WINDOW,
        RESPONSE_WINDOW,
        priority_cond="hardsilicone",
        priority_auc_thresh=0.6,
    )
    return match_df, pivot_dict, shared_keys, neuron_classes


def export_panel_a_histograms(pivot_dict, shared_keys):
    bins = np.linspace(PANEL_A_POST_BITE_WINDOW[0], PANEL_A_POST_BITE_WINDOW[1], PANEL_A_N_BINS + 1)
    t_points = np.round(
        np.arange(
            PANEL_A_TIME_WINDOW[0],
            PANEL_A_TIME_WINDOW[1] + 1 / analyze.SAMPLING_RATE,
            1 / analyze.SAMPLING_RATE,
        ),
        3,
    )
    post_mask = (t_points >= PANEL_A_POST_BITE_WINDOW[0]) & (t_points <= PANEL_A_POST_BITE_WINDOW[1])
    all_delays = {}
    count_records = []
    max_count = 0

    match_df = analyze._cached_match_df(80.0)
    session_cache = {}

    def load_raw(mouse, cond, sess):
        is_new = str(mouse) in analyze.NEW_MICE
        key = (str(mouse), cond if is_new else sess)
        if key in session_cache:
            return session_cache[key]
        if is_new:
            raw = analyze._load_new_mice_trace(str(mouse), cond)
        elif sess in ("cricket", "food"):
            raw = analyze._load_bento_from_zip(str(mouse), sess)
        else:
            raw = analyze._load_material_csv(str(mouse), cond)
        session_cache[key] = raw
        return raw

    cell_col_map = {
        "hard": "hard_cell",
        "softwood": "softwood_cell",
        "cricket": "cricket_cell",
        "food": "food_cell",
    }

    for cond in CONDITIONS:
        sess, event_col = analyze.COND_CONFIG[cond]
        delays = []
        for _, row in match_df.iterrows():
            mouse = str(row["mouse_id"])
            is_new = mouse in analyze.NEW_MICE
            cell_id = row.get(cell_col_map[sess])
            if pd.isna(cell_id) or cell_id is None:
                continue
            raw = load_raw(mouse, cond, sess)
            if raw is None or len(raw) == 0:
                continue
            arr = analyze.extract_aligned_trace(
                raw,
                str(cell_id),
                "bite" if is_new else event_col,
                PANEL_A_TIME_WINDOW,
            )
            if arr is None:
                continue
            post_vals = np.asarray(arr)[post_mask]
            if post_vals.size == 0:
                continue
            peak_idx = int(np.nanargmax(post_vals))
            peak_value = float(post_vals[peak_idx])
            if not np.isfinite(peak_value) or peak_value <= 0:
                continue
            delays.append(float(t_points[post_mask][peak_idx]))
        all_delays[cond] = delays
        counts, _ = np.histogram(delays, bins=bins)
        for left, right, count in zip(bins[:-1], bins[1:], counts):
            count_records.append(
                {
                    "condition": cond,
                    "bin_start_s": float(left),
                    "bin_end_s": float(right),
                    "count": int(count),
                }
            )
        max_count = max(max_count, int(counts.max()) if len(counts) else 0)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8), sharex=True, sharey=True, facecolor="white")
    axes = axes.flatten()
    for ax, cond in zip(axes, CONDITIONS):
        delays = all_delays[cond]
        ax.hist(delays, bins=bins, color=COND_COLORS[cond], edgecolor="black", linewidth=0.35)
        ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(f"{SHORT_DISPLAY_LABELS[cond]}\n(n={len(delays)})", fontsize=10)
        ax.set_xlim(PANEL_A_POST_BITE_WINDOW)
        ax.set_ylim(0, max_count + 2)
        ax.set_xticks(np.arange(0, 8.01, 2))
        ax.set_ylabel("Neuron count", fontsize=9)
        ax.tick_params(labelsize=8)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_linewidth(0.5)
    for ax in axes[3:]:
        ax.set_xlabel("Peak delay after bite onset (s)", fontsize=9)
    plt.tight_layout()

    base = OUT_DIR / "FigureS2_A_response_delay_histograms"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=PNG_DPI)
    plt.close(fig)
    pd.DataFrame(count_records).to_csv(base.with_name(base.name + "_counts.csv"), index=False)

    single_dir = OUT_DIR / "single_panels"
    single_dir.mkdir(parents=True, exist_ok=True)
    for cond in CONDITIONS:
        plt.rcParams["font.family"] = "Arial"
        plt.rcParams["font.size"] = 8
        fig = plt.figure(
            figsize=(cm_to_inch(PANEL_A_FIG_WIDTH_CM), cm_to_inch(PANEL_A_FIG_HEIGHT_CM)),
            facecolor="white",
        )
        ax = fig.add_axes(
            [
                PANEL_A_LEFT_MARGIN_CM / PANEL_A_FIG_WIDTH_CM,
                PANEL_A_BOTTOM_MARGIN_CM / PANEL_A_FIG_HEIGHT_CM,
                PANEL_A_AXIS_WIDTH_CM / PANEL_A_FIG_WIDTH_CM,
                PANEL_A_AXIS_HEIGHT_CM / PANEL_A_FIG_HEIGHT_CM,
            ]
        )
        delays = all_delays[cond]
        ax.hist(delays, bins=bins, color=COND_COLORS[cond], edgecolor="black", linewidth=0.35)
        ax.axvline(0, color="gray", linestyle="--", linewidth=0.55)
        ax.set_title(f"{SHORT_DISPLAY_LABELS[cond]}\n(n={len(delays)})", fontsize=8, pad=2)
        ax.set_xlim(PANEL_A_POST_BITE_WINDOW)
        ax.set_ylim(0, max_count + 2)
        ax.set_xticks(np.arange(0, 8.01, 4))
        ax.set_xlabel("Delay (s)", fontsize=8, labelpad=1.5)
        ax.set_ylabel("Neurons", fontsize=8, labelpad=1.5)
        ax.tick_params(labelsize=8, width=0.35, length=1.5, pad=1.5)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_linewidth(0.35)
        panel_base = single_dir / f"FigureS2_A_{FILE_LABELS[cond]}_response_delay_histogram_plotarea3x2p2cm"
        fig.savefig(panel_base.with_suffix(".pdf"))
        fig.savefig(panel_base.with_suffix(".png"), dpi=PNG_DPI)
        plt.close(fig)


def export_panel_b_correlation(pivot_dict, shared_keys):
    rw_min, rw_max = RESPONSE_WINDOW
    vecs = {}
    for cond in CONDITIONS:
        df = pivot_dict[cond]
        win_cols = df.columns[(df.columns >= rw_min) & (df.columns <= rw_max)]
        vecs[cond] = df.loc[shared_keys, win_cols].mean(axis=1)
    vec_df = pd.DataFrame(vecs, index=shared_keys)
    corr = vec_df.corr(method="pearson")
    corr.index = [DISPLAY_LABELS[c] for c in corr.index]
    corr.columns = [DISPLAY_LABELS[c] for c in corr.columns]

    fig, ax = plt.subplots(figsize=(4.4, 3.7), facecolor="white")
    sns.heatmap(
        corr,
        ax=ax,
        annot=False,
        cmap="Blues",
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.35,
        linecolor="white",
        cbar_kws={"shrink": 0.62, "ticks": [0, 1]},
    )
    ax.set_title("Pearson correlation", fontsize=10, pad=6)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=8, width=0.5, length=2)
    plt.tight_layout()

    base = OUT_DIR / "FigureS2_B_pearson_correlation_matrix"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=PNG_DPI)
    plt.close(fig)


def _hard_centroid_lookup(mouse):
    hard_dir = FOOTPRINT_7COND / str(mouse) / f"{mouse}_hard"
    tiff_files = sorted(hard_dir.glob("cellmap_C*.tiff"))
    if not tiff_files:
        return {}, (256, 256)
    first_img = analyze.imread(str(tiff_files[0]))
    canvas_h, canvas_w = first_img.shape[:2]
    _, labels, centroids = analyze.load_footprints(hard_dir)
    centroid_map = {label: tuple(centroid) for label, centroid in zip(labels, centroids)}
    return centroid_map, (canvas_h, canvas_w)


def export_panel_c_spatial(match_df, neuron_classes):
    plot_df = match_df.copy()
    plot_df["match_id"] = plot_df["match_id"].astype(str)
    plot_df["DominantType"] = plot_df["match_id"].map(neuron_classes)
    plot_df["is_classified"] = plot_df["match_id"].isin(neuron_classes)
    mice = sorted(plot_df["mouse_id"].astype(str).unique().tolist())

    ncols = 3
    nrows = int(np.ceil(len(mice) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10.2, 3.4 * nrows), facecolor="white")
    axes = np.array(axes).reshape(-1)

    for ax in axes[len(mice):]:
        ax.axis("off")

    for ax, mouse in zip(axes, mice):
        sub = plot_df[plot_df["mouse_id"].astype(str) == mouse].copy()
        centroid_map, (h, w) = _hard_centroid_lookup(mouse)
        sub["x"] = sub["hard_cell"].map(lambda x: centroid_map.get(str(x), (np.nan, np.nan))[0])
        sub["y"] = sub["hard_cell"].map(lambda x: centroid_map.get(str(x), (np.nan, np.nan))[1])
        sub = sub.dropna(subset=["x", "y"])
        classified = sub[sub["is_classified"]].copy()

        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_aspect("equal")
        ax.set_title(f"Mouse {mouse}  ({len(classified)}/{len(sub)})", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        if not sub.empty:
            ax.scatter(
                sub["x"],
                sub["y"],
                s=10,
                c="#D8D8D8",
                edgecolors="none",
                alpha=0.45,
                label="all extracted",
            )

        for group in CONDITIONS + ["nonresponsive"]:
            gsub = classified[classified["DominantType"] == group]
            if gsub.empty:
                continue
            ax.scatter(
                gsub["x"],
                gsub["y"],
                s=24,
                c=COND_COLORS[group],
                edgecolors="white",
                linewidths=0.25,
                alpha=0.95,
                label=group,
            )

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="none", markersize=6,
                   markerfacecolor="#D8D8D8", markeredgecolor="#D8D8D8", label="all extracted"),
    ] + [
        plt.Line2D([0], [0], marker="o", linestyle="none", markersize=6,
                   markerfacecolor=COND_COLORS[group], markeredgecolor=COND_COLORS[group], label=group)
        for group in CONDITIONS + ["nonresponsive"]
    ]
    fig.legend(
        handles=handles,
        labels=["all extracted"] + [DISPLAY_LABELS[g] for g in CONDITIONS + ["nonresponsive"]],
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.02),
    )
    plt.tight_layout(rect=(0, 0.06, 1, 1))

    base = OUT_DIR / "FigureS2_C_spatial_locations_FOV_clusters"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=PNG_DPI)
    plt.close(fig)

    single_dir = OUT_DIR / "single_panels"
    single_dir.mkdir(parents=True, exist_ok=True)
    for mouse in mice:
        sub = plot_df[plot_df["mouse_id"].astype(str) == mouse].copy()
        centroid_map, (h, w) = _hard_centroid_lookup(mouse)
        sub["x"] = sub["hard_cell"].map(lambda x: centroid_map.get(str(x), (np.nan, np.nan))[0])
        sub["y"] = sub["hard_cell"].map(lambda x: centroid_map.get(str(x), (np.nan, np.nan))[1])
        sub = sub.dropna(subset=["x", "y"])
        classified = sub[sub["is_classified"]].copy()

        fig, ax = plt.subplots(figsize=(3.0, 3.0), facecolor="white")
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_aspect("equal")
        ax.set_title(f"Mouse {mouse}  ({len(classified)}/{len(sub)})", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        if not sub.empty:
            ax.scatter(sub["x"], sub["y"], s=10, c="#D8D8D8", edgecolors="none", alpha=0.45)
        for group in CONDITIONS + ["nonresponsive"]:
            gsub = classified[classified["DominantType"] == group]
            if gsub.empty:
                continue
            ax.scatter(
                gsub["x"],
                gsub["y"],
                s=24,
                c=COND_COLORS[group],
                edgecolors="white",
                linewidths=0.25,
                alpha=0.95,
            )

        plt.tight_layout()
        panel_base = single_dir / f"FigureS2_C_mouse_{mouse}_spatial_locations_FOV_clusters"
        fig.savefig(panel_base.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(panel_base.with_suffix(".png"), bbox_inches="tight", dpi=PNG_DPI)
        plt.close(fig)


def export_manifest(match_df, neuron_classes):
    mice = sorted(match_df[match_df["match_id"].astype(str).isin(neuron_classes)]["mouse_id"].astype(str).unique().tolist())
    lines = [
        "Figure S2 exports",
        f"Conditions: {', '.join(DISPLAY_LABELS[c] for c in CONDITIONS)}",
        f"Current matched mice in pipeline: {', '.join(mice)}",
        f"Current classified neurons: {len(neuron_classes)}",
        "Panel A: peak-delay histograms recomputed from current 6-condition trace matrix.",
        "Panel B: Pearson correlation matrix recomputed from current 6-condition response window.",
        "Panel C: per-mouse hard-session footprint centroids colored by current DominantType labels.",
        "Exports: 600 dpi PNG + PDF.",
    ]
    (OUT_DIR / "FigureS2_manifest.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    match_df, pivot_dict, shared_keys, neuron_classes = load_current_data()
    export_panel_a_histograms(pivot_dict, shared_keys)
    export_panel_b_correlation(pivot_dict, shared_keys)
    export_panel_c_spatial(match_df, neuron_classes)
    export_manifest(match_df, neuron_classes)
    print(OUT_DIR)


if __name__ == "__main__":
    main()
