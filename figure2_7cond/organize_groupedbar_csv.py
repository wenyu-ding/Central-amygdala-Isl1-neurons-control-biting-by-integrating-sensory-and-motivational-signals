from pathlib import Path

import pandas as pd


OUT_DIR = Path(r"D:\neurons\figure2_7cond\outputs\hardsilicone_priority_baseline1s_recolor")
CLEAN_DIR = OUT_DIR / "groupedbar_csv_clean"


def main():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    per_mouse_src = OUT_DIR / "groupedbar_rank1_prem1_post2_mouseSE_viridis_Arial8_narrow_per_mouse.csv"
    per_neuron_src = OUT_DIR / "groupedbar_rank1_prem1_post2_mouseSE_per_neuron.csv"

    mouse_df = pd.read_csv(per_mouse_src)
    neuron_df = pd.read_csv(per_neuron_src)

    mouse_df = mouse_df.rename(
        columns={
            "DominantType": "group",
            "Condition": "condition",
            "Mouse": "mouse",
            "MouseMeanZScore": "mouse_mean_zscore",
        }
    ).sort_values(["group", "condition", "mouse"]).reset_index(drop=True)

    neuron_df = neuron_df.rename(
        columns={
            "DominantType": "group",
            "Condition": "condition",
            "Neuron": "neuron",
            "Mouse": "mouse",
            "ZScore": "neuron_mean_zscore",
        }
    ).sort_values(["group", "condition", "mouse", "neuron"]).reset_index(drop=True)

    summary_df = (
        mouse_df.groupby(["group", "condition"])["mouse_mean_zscore"]
        .agg(
            n_mice="count",
            mean_mouse_zscore="mean",
            sd_mouse_zscore="std",
            se_mouse_zscore="sem",
        )
        .reset_index()
        .sort_values(["group", "condition"])
        .reset_index(drop=True)
    )

    manifest = pd.DataFrame(
        [
            {
                "file": "groupedbar_mouse_level_values.csv",
                "description": "One row per group-condition-mouse; values used for mouse-level bars and SE.",
            },
            {
                "file": "groupedbar_neuron_level_values.csv",
                "description": "One row per neuron; raw neuron-level values before mouse averaging.",
            },
            {
                "file": "groupedbar_mouse_level_summary.csv",
                "description": "Per group-condition summary with n_mice, mean, SD, and SE.",
            },
        ]
    )

    mouse_df.to_csv(CLEAN_DIR / "groupedbar_mouse_level_values.csv", index=False)
    neuron_df.to_csv(CLEAN_DIR / "groupedbar_neuron_level_values.csv", index=False)
    summary_df.to_csv(CLEAN_DIR / "groupedbar_mouse_level_summary.csv", index=False)
    manifest.to_csv(CLEAN_DIR / "groupedbar_csv_manifest.csv", index=False)

    print(CLEAN_DIR)


if __name__ == "__main__":
    main()
