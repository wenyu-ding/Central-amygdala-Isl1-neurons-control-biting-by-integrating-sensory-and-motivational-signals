from pathlib import Path
import sys

import colorsys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyze


CONDITIONS = ["hardsilicone", "softwood", "sponge", "styrofoam", "cricket", "food"]
CM_PER_INCH = 2.54

ACCENT_COLORS = {
    "hardsilicone": "#1596B2",
    "softwood": "#2FBF71",
    "sponge": "#5A78D1",
    "styrofoam": "#3AB6C6",
    "cricket": "#D66AA7",
    "food": "#D29A2E",
    "nonresponsive": "#8E8E8E",
}


def blend(color_a, color_b, t):
    a = np.array(mcolors.to_rgb(color_a))
    b = np.array(mcolors.to_rgb(color_b))
    return tuple((1 - t) * a + t * b)


def darken(color, amount=0.18):
    return blend(color, "black", amount)


def cm_to_inch(cm):
    return cm / CM_PER_INCH


def saturate(rgba, factor=1.8):
    r, g, b, a = rgba
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    s = min(1.0, s * factor)
    v = min(1.0, v * 1.05)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (r, g, b, a)


def load_baseline1s_data():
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
    return pivot_dict, neuron_classes


def compute_cell_data(pivot_dict, neuron_classes, time_window=(-1, 2), response_window=(0, 1)):
    all_groups = [c for c in CONDITIONS if any(v == c for v in neuron_classes.values())]
    if any(v == "nonresponsive" for v in neuron_classes.values()):
        all_groups = all_groups + ["nonresponsive"]

    sample_t = pivot_dict[CONDITIONS[0]].columns.astype(float)
    t_mask = (sample_t >= time_window[0]) & (sample_t <= time_window[1])
    timepoints = sample_t[t_mask]
    resp_mask = (timepoints >= response_window[0]) & (timepoints <= response_window[1])

    cell_data = {}
    ymins, ymaxs = [], []
    scores = []

    for grp in all_groups:
        neurons = [n for n, cls in neuron_classes.items() if cls == grp]
        for cond in CONDITIONS:
            df = pivot_dict[cond].loc[[n for n in neurons if n in pivot_dict[cond].index], :]
            df = df.loc[:, t_mask]
            if df.empty:
                cell_data[(grp, cond)] = None
                continue

            mouse_ids = sorted(set(n.split("_")[0] for n in df.index))
            mouse_curves = []
            for mid in mouse_ids:
                rows = df.loc[[n for n in df.index if n.split("_")[0] == mid]]
                if not rows.empty:
                    mouse_curves.append(rows.mean(axis=0))
            if not mouse_curves:
                cell_data[(grp, cond)] = None
                continue

            stacked = pd.concat(mouse_curves, axis=1)
            mean_curve = stacked.mean(axis=1)
            sem_curve = stacked.sem(axis=1).fillna(0.0)
            resp_score = float(mean_curve.loc[resp_mask].mean())
            peak_score = float(mean_curve.loc[resp_mask].max())
            score = max(resp_score, peak_score * 0.8)

            ymins.append(float((mean_curve - sem_curve).min()))
            ymaxs.append(float((mean_curve + sem_curve).max()))
            scores.append(score)
            cell_data[(grp, cond)] = {
                "mean_curve": mean_curve,
                "sem_curve": sem_curve,
                "n": len(neurons),
                "score": score,
            }

    ylim = (min(ymins) - 0.05, max(ymaxs) + 0.05) if ymins else (-1, 3)
    scores = np.array(scores, dtype=float)
    q10 = float(np.quantile(scores, 0.10))
    q95 = float(np.quantile(scores, 0.95))
    if q95 <= q10:
        q95 = q10 + 1e-6
    return all_groups, timepoints, cell_data, ylim, (q10, q95)


def scheme_robust_magma(grp, cond, score, norm_t):
    cmap = plt.cm.magma
    fill = cmap(0.18 + 0.74 * norm_t)
    line = cmap(0.10 + 0.82 * norm_t)
    return line, fill, 0.34


def scheme_viridis_balanced(grp, cond, score, norm_t):
    cmap = plt.cm.viridis
    fill = cmap(0.18 + 0.68 * norm_t)
    line = cmap(0.10 + 0.82 * norm_t)
    return line, fill, 0.34


def scheme_viridis_contrast(grp, cond, score, norm_t):
    cmap = plt.cm.viridis
    t = norm_t ** 1.6
    fill = cmap(0.10 + 0.85 * t)
    line = cmap(0.08 + 0.90 * t)
    return line, fill, 0.50


def scheme_viridis_diag_boost(grp, cond, score, norm_t):
    cmap = plt.cm.viridis
    if grp == cond:
        t = min(1.0, norm_t ** 0.72 + 0.18)
        fill = cmap(0.14 + 0.76 * t)
        line = cmap(0.08 + 0.90 * t)
        alpha = 0.38
    else:
        t = norm_t ** 1.25
        fill = cmap(0.10 + 0.42 * t)
        line = cmap(0.12 + 0.48 * t)
        alpha = 0.22
    return line, fill, alpha


def scheme_diag_focus(grp, cond, score, norm_t):
    if grp == cond:
        base = ACCENT_COLORS[cond]
        fill = blend("#EDF2F7", base, 0.38 + 0.58 * norm_t)
        line = darken(blend("#DDEAF0", base, 0.52 + 0.44 * norm_t), 0.10)
        alpha = 0.36
    else:
        neutral = blend("#E9E6F2", "#8E6EB3", 0.18 + 0.50 * norm_t)
        fill = neutral
        line = darken(neutral, 0.18)
        alpha = 0.30
    return line, fill, alpha


def scheme_row_accent(grp, cond, score, norm_t):
    base = ACCENT_COLORS.get(grp, "#8E8E8E")
    fill = blend("#F2F3F5", base, 0.18 + 0.56 * norm_t)
    line = darken(blend("#E8ECF0", base, 0.32 + 0.60 * norm_t), 0.12)
    alpha = 0.33
    return line, fill, alpha


SCHEMES = {
    "robust_magma": scheme_robust_magma,
    "diag_focus": scheme_diag_focus,
    "row_accent": scheme_row_accent,
    "viridis_balanced": scheme_viridis_balanced,
    "viridis_contrast": scheme_viridis_contrast,
    "viridis_diag_boost": scheme_viridis_diag_boost,
}


def draw_variant(name, scheme_fn, out_dir, all_groups, timepoints, cell_data, ylim, score_limits,
                 zero_line_color="#A9A9A9"):
    q10, q95 = score_limits
    n_rows, n_cols = len(all_groups), len(CONDITIONS)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.5 * n_cols, 1.8 * n_rows),
        sharex=True,
        sharey=True,
        facecolor="white",
    )
    if n_rows == 1:
        axes = [axes]
    if n_cols == 1:
        axes = [[ax] for ax in axes]

    for i, grp in enumerate(all_groups):
        for j, cond in enumerate(CONDITIONS):
            ax = axes[i][j]
            entry = cell_data.get((grp, cond))
            if entry is None:
                ax.set_visible(False)
                continue

            norm_t = np.clip((entry["score"] - q10) / (q95 - q10), 0.0, 1.0)
            line, fill, fill_alpha = scheme_fn(grp, cond, entry["score"], norm_t)
            mean_curve = entry["mean_curve"]
            sem_curve = entry["sem_curve"]

            ax.fill_between(
                timepoints,
                mean_curve - sem_curve,
                mean_curve + sem_curve,
                color=fill,
                alpha=fill_alpha,
                linewidth=0,
            )
            ax.plot(timepoints, mean_curve.values, color=line, linewidth=2.4)
            zero_line_width = 1.4 if zero_line_color == "#FF2020" else 0.8
            ax.axvline(0, linestyle="-", color=zero_line_color, linewidth=zero_line_width)
            ax.set_ylim(ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(cond, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{grp}\n(n={entry['n']})", fontsize=8)

    plt.suptitle(f"Group × Condition avg response  [{name}]", fontsize=11)
    plt.tight_layout()

    pdf_path = out_dir / f"curvegrid_rank1_prem1_post2_{name}.pdf"
    png_path = out_dir / f"curvegrid_rank1_prem1_post2_{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    return png_path


def build_contact_sheet(image_paths, out_path):
    fig, axes = plt.subplots(1, len(image_paths), figsize=(8 * len(image_paths), 10), facecolor="white")
    if len(image_paths) == 1:
        axes = [axes]
    for ax, img_path in zip(axes, image_paths):
        img = plt.imread(img_path)
        ax.imshow(img)
        ax.set_title(img_path.stem, fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    out_dir = Path(r"D:\neurons\figure2_7cond\outputs\hardsilicone_priority_baseline1s_recolor")
    out_dir.mkdir(parents=True, exist_ok=True)

    pivot_dict, neuron_classes = load_baseline1s_data()
    all_groups, timepoints, cell_data, ylim, score_limits = compute_cell_data(pivot_dict, neuron_classes)

    pngs = []
    for name, scheme_fn in SCHEMES.items():
        zero_line_color = "#FF2020" if name == "viridis_contrast" else "#A9A9A9"
        png_path = draw_variant(
            name, scheme_fn, out_dir, all_groups, timepoints, cell_data, ylim, score_limits,
            zero_line_color=zero_line_color
        )
        pngs.append(png_path)

    # Additional high-res export for the preferred viridis_contrast variant.
    name = "viridis_contrast"
    scheme_fn = SCHEMES[name]
    q10, q95 = score_limits
    n_rows, n_cols = len(all_groups), len(CONDITIONS)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3.5 * n_cols, 1.8 * n_rows),
        sharex=True, sharey=True, facecolor="white"
    )
    if n_rows == 1:
        axes = [axes]
    if n_cols == 1:
        axes = [[ax] for ax in axes]
    for i, grp in enumerate(all_groups):
        for j, cond in enumerate(CONDITIONS):
            ax = axes[i][j]
            entry = cell_data.get((grp, cond))
            if entry is None:
                ax.set_visible(False)
                continue
            norm_t = np.clip((entry["score"] - q10) / (q95 - q10), 0.0, 1.0)
            line, fill, fill_alpha = scheme_fn(grp, cond, entry["score"], norm_t)
            mean_curve = entry["mean_curve"]
            sem_curve = entry["sem_curve"]
            ax.fill_between(timepoints, mean_curve - sem_curve, mean_curve + sem_curve,
                            color=fill, alpha=fill_alpha, linewidth=0)
            ax.plot(timepoints, mean_curve.values, color=line, linewidth=2.4)
            ax.axvline(0, linestyle="-", color="#FF2020", linewidth=2.2)
            ax.set_ylim(ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(cond, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{grp}\n(n={entry['n']})", fontsize=8)
    plt.suptitle("Group × Condition avg response  [viridis_contrast_hd]", fontsize=11)
    plt.tight_layout()
    base = out_dir / "curvegrid_rank1_prem1_post2_viridis_contrast_hd"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=400)
    plt.close(fig)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3.5 * n_cols, 1.8 * n_rows),
        sharex=True, sharey=True, facecolor="white"
    )
    if n_rows == 1:
        axes = [axes]
    if n_cols == 1:
        axes = [[ax] for ax in axes]
    for i, grp in enumerate(all_groups):
        for j, cond in enumerate(CONDITIONS):
            ax = axes[i][j]
            entry = cell_data.get((grp, cond))
            if entry is None:
                ax.set_visible(False)
                continue
            norm_t = np.clip((entry["score"] - q10) / (q95 - q10), 0.0, 1.0)
            line, fill, fill_alpha = scheme_fn(grp, cond, entry["score"], norm_t)
            mean_curve = entry["mean_curve"]
            sem_curve = entry["sem_curve"]
            ax.fill_between(
                timepoints,
                mean_curve - sem_curve,
                mean_curve + sem_curve,
                color=fill,
                alpha=fill_alpha,
                linewidth=0,
            )
            ax.plot(timepoints, mean_curve.values, color=line, linewidth=2.4)
            ax.axvline(0, linestyle="-", color="#FF2020", linewidth=1.2)
            ax.set_ylim(ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    plt.tight_layout()
    base = out_dir / "curvegrid_rank1_prem1_post2_viridis_contrast_hd_noText"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=400)
    plt.close(fig)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3.5 * n_cols, 1.8 * n_rows),
        sharex=True, sharey=True, facecolor="white"
    )
    if n_rows == 1:
        axes = [axes]
    if n_cols == 1:
        axes = [[ax] for ax in axes]
    for i, grp in enumerate(all_groups):
        for j, cond in enumerate(CONDITIONS):
            ax = axes[i][j]
            entry = cell_data.get((grp, cond))
            if entry is None:
                ax.set_visible(False)
                continue
            norm_t = np.clip((entry["score"] - q10) / (q95 - q10), 0.0, 1.0)
            line, fill, fill_alpha = scheme_fn(grp, cond, entry["score"], norm_t)
            mean_curve = entry["mean_curve"]
            sem_curve = entry["sem_curve"]
            ax.fill_between(
                timepoints,
                mean_curve - sem_curve,
                mean_curve + sem_curve,
                color=fill,
                alpha=fill_alpha,
                linewidth=0,
            )
            ax.plot(timepoints, mean_curve.values, color=line, linewidth=2.4)
            ax.axvline(0, linestyle="-", color="#FF2020", linewidth=1.5)
            ax.set_ylim(ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    plt.tight_layout()
    base = out_dir / "curvegrid_rank1_prem1_post2_viridis_contrast_hd_noText_redthick"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=400)
    plt.close(fig)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3.5 * n_cols, 1.8 * n_rows),
        sharex=True, sharey=True, facecolor="white"
    )
    if n_rows == 1:
        axes = [axes]
    if n_cols == 1:
        axes = [[ax] for ax in axes]
    for i, grp in enumerate(all_groups):
        for j, cond in enumerate(CONDITIONS):
            ax = axes[i][j]
            entry = cell_data.get((grp, cond))
            if entry is None:
                ax.set_visible(False)
                continue
            norm_t = np.clip((entry["score"] - q10) / (q95 - q10), 0.0, 1.0)
            line, fill, fill_alpha = scheme_fn(grp, cond, entry["score"], norm_t)
            mean_curve = entry["mean_curve"]
            sem_curve = entry["sem_curve"]
            ax.fill_between(
                timepoints,
                mean_curve - sem_curve,
                mean_curve + sem_curve,
                color=fill,
                alpha=fill_alpha,
                linewidth=0,
            )
            ax.plot(timepoints, mean_curve.values, color=line, linewidth=2.4)
            ax.axvline(0, linestyle="-", color="#FF2020", linewidth=1.6)
            ax.set_ylim(ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    plt.tight_layout()
    base = out_dir / "curvegrid_rank1_prem1_post2_viridis_contrast_hd_noText_redsolid"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=400)
    plt.close(fig)

    # Final no-text export for PPT/A4 placement: fixed 6 cm height,
    # proportional width, solid thicker red zero-line.
    base_w_in = 3.5 * n_cols
    base_h_in = 1.8 * n_rows
    aspect = base_w_in / base_h_in
    final_h_cm = 6.0
    final_w_cm = final_h_cm * aspect
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(cm_to_inch(final_w_cm), cm_to_inch(final_h_cm)),
        sharex=True, sharey=True, facecolor="white"
    )
    if n_rows == 1:
        axes = [axes]
    if n_cols == 1:
        axes = [[ax] for ax in axes]
    for i, grp in enumerate(all_groups):
        for j, cond in enumerate(CONDITIONS):
            ax = axes[i][j]
            entry = cell_data.get((grp, cond))
            if entry is None:
                ax.set_visible(False)
                continue
            norm_t = np.clip((entry["score"] - q10) / (q95 - q10), 0.0, 1.0)
            line, fill, fill_alpha = scheme_fn(grp, cond, entry["score"], norm_t)
            mean_curve = entry["mean_curve"]
            sem_curve = entry["sem_curve"]
            ax.fill_between(
                timepoints,
                mean_curve - sem_curve,
                mean_curve + sem_curve,
                color=fill,
                alpha=fill_alpha,
                linewidth=0,
            )
            ax.plot(timepoints, mean_curve.values, color=line, linewidth=2.4)
            ax.axvline(0, linestyle="-", color="#FF2020", linewidth=1.5)
            ax.set_ylim(ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    plt.tight_layout()
    base = out_dir / "curvegrid_rank1_prem1_post2_viridis_contrast_final_h6cm_noText_redsolid"
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=900)
    plt.close(fig)

    build_contact_sheet(pngs, out_dir / "curvegrid_rank1_prem1_post2_recolor_contact_sheet.png")

    # 6 cm high, proportional width, high-saturation viridis_contrast, for PPT.
    scheme_fn = SCHEMES["viridis_contrast"]
    q10, q95 = score_limits
    n_rows, n_cols = len(all_groups), len(CONDITIONS)
    aspect = (3.5 * n_cols) / (1.8 * n_rows)
    final_h_cm = 6.0
    final_w_cm = final_h_cm * aspect
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(cm_to_inch(final_w_cm), cm_to_inch(final_h_cm)),
        sharex=True, sharey=True, facecolor="white"
    )
    if n_rows == 1:
        axes = [axes]
    if n_cols == 1:
        axes = [[ax] for ax in axes]
    for i, grp in enumerate(all_groups):
        for j, cond in enumerate(CONDITIONS):
            ax = axes[i][j]
            entry = cell_data.get((grp, cond))
            if entry is None:
                ax.set_visible(False)
                continue
            norm_t = np.clip((entry["score"] - q10) / (q95 - q10), 0.0, 1.0)
            line, fill, fill_alpha = scheme_fn(grp, cond, entry["score"], norm_t)
            line = saturate(mcolors.to_rgba(line))
            fill = saturate(mcolors.to_rgba(fill))
            mean_curve = entry["mean_curve"]
            sem_curve = entry["sem_curve"]
            ax.fill_between(
                timepoints,
                mean_curve - sem_curve,
                mean_curve + sem_curve,
                color=fill,
                alpha=fill_alpha,
                linewidth=0,
            )
            ax.plot(timepoints, mean_curve.values, color=line, linewidth=1.6)
            ax.axvline(0, linestyle="-", color="#FF2020", linewidth=1.2)
            ax.set_ylim(ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    plt.tight_layout(pad=0.2)
    base = out_dir / "curvegrid_6cm_hisat"
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=900)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    print(f"saved variants to {out_dir}")


if __name__ == "__main__":
    main()
