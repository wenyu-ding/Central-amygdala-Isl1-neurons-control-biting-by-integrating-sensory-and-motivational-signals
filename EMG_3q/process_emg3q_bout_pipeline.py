#!/usr/bin/env python3
"""
EMG_3q bout-based processing pipeline.
Mirrors the EMG_4i workflow:
1) build trial -> recording index
2) extract bite bouts from behavior Excel
3) extract EMG segments from Open Ephys per bout
4) preprocess with CAR + bandpass
5) compute bout-level features for masseter and temporalis
6) run summary statistics
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon, ttest_rel

BASE_DIR = Path(r"d:\neurons\EMG_3q")
OE_ROOT = BASE_DIR / "2026-04-28_16-36-39" / "Record Node 109" / "experiment2"
BEHAVIOR_DIR = BASE_DIR / "behavior"
CONDITION_TABLE = BEHAVIOR_DIR / "EMG_table(1).xlsx"
OUTPUT_DIR = BASE_DIR / "outputs"
SEGMENTS_DIR = OUTPUT_DIR / "emg_segments"
PREP_DIR = OUTPUT_DIR / "emg_preprocessed"

FS = 30000
BIT_VOLTS = 0.195
FREQ_LO = 20
FREQ_HI = 500
FILTER_ORDER = 4

REFERENCE_CH = [16, 17, 18]
EMG_CH = list(range(16))
MASSETER_CH = [0, 1, 2, 3, 12, 13, 14, 15]
TEMPORALIS_CH = [4, 5, 6, 7, 8, 9, 10, 11]

OUTPUT_DIR.mkdir(exist_ok=True)
SEGMENTS_DIR.mkdir(exist_ok=True)
PREP_DIR.mkdir(exist_ok=True)

sos = signal.butter(FILTER_ORDER, [FREQ_LO, FREQ_HI], btype="bandpass", fs=FS, output="sos")


def load_condition_table() -> pd.DataFrame:
    if not CONDITION_TABLE.exists():
        return pd.DataFrame(columns=["recording", "trial", "mouse_id", "condition"])

    raw = pd.read_excel(CONDITION_TABLE, sheet_name=0, header=0)
    rows = []
    for _, row in raw.iterrows():
        recording = row.get("EMG")
        behavior = row.get("behavior")
        mouse_id = row.get("mouse ID")
        condition = row.get("condition")
        if pd.isna(recording) or pd.isna(behavior) or pd.isna(condition):
            continue
        match = re.search(r"trial\s*(\d+)", str(behavior), flags=re.I)
        if not match:
            continue
        rows.append(
            {
                "recording": str(recording).strip(),
                "recording_norm": str(recording).strip().lower(),
                "trial": int(match.group(1)),
                "mouse_id": int(mouse_id) if pd.notna(mouse_id) else np.nan,
                "condition": str(condition).strip(),
            }
        )
    return pd.DataFrame(rows)


def parse_trial_number(path: Path) -> int:
    match = re.search(r"Trial\s*(\d+)", path.name)
    if not match:
        raise ValueError(f"Cannot parse trial number from {path.name}")
    return int(match.group(1))


def extract_bite_events(excel_path: Path, trial_id: int) -> list[dict]:
    df = pd.read_excel(excel_path, skiprows=40, header=None)
    time = df.iloc[:, 0].astype(float).to_numpy()
    bite = df.iloc[:, 9].fillna(0).astype(int).to_numpy()

    diff = np.diff(bite, prepend=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    if len(starts) == 0:
        return []
    if bite[-1] == 1:
        ends = np.concatenate([ends, [len(bite) - 1]])

    bouts = []
    for bout_id, (start_idx, end_idx) in enumerate(zip(starts, ends), start=1):
        if end_idx <= start_idx:
            continue
        bouts.append(
            {
                "trial": trial_id,
                "bout": bout_id,
                "start_time": float(time[start_idx]),
                "end_time": float(time[end_idx]),
                "duration": float(time[end_idx] - time[start_idx]),
                "n_frames": int(end_idx - start_idx + 1),
            }
        )
    return bouts


def load_recording_catalog() -> pd.DataFrame:
    rows = []
    for rec_dir in sorted([p for p in OE_ROOT.iterdir() if p.is_dir()]):
        struct_path = rec_dir / "structure.oebin"
        if not struct_path.exists():
            continue
        with open(struct_path, "r", encoding="utf-8") as f:
            struct = json.load(f)
        cont = struct["continuous"][0]
        dat_path = rec_dir / "continuous" / cont["folder_name"] / "continuous.dat"
        if not dat_path.exists():
            continue
        n_channels = int(cont["num_channels"])
        n_samples = os.path.getsize(dat_path) // (n_channels * 2)
        duration_s = n_samples / FS
        rows.append(
            {
                "recording": rec_dir.name,
                "oe_dir": str(rec_dir),
                "dat_path": str(dat_path),
                "structure_path": str(struct_path),
                "n_channels": n_channels,
                "n_samples": n_samples,
                "duration_s": duration_s,
            }
        )
    return pd.DataFrame(rows)


def build_data_index() -> pd.DataFrame:
    excel_files = sorted(BASE_DIR.glob("Raw data-EMG 3q-Trial *.xlsx"))
    if not excel_files:
        raise FileNotFoundError("No EMG_3q Excel files found")

    rec_df = load_recording_catalog()
    if rec_df.empty:
        raise FileNotFoundError("No Open Ephys recordings found")

    condition_df = load_condition_table()

    trial_rows = []
    for excel_path in excel_files:
        trial_id = parse_trial_number(excel_path)
        behavior_df = pd.read_excel(excel_path, skiprows=40, header=None)
        duration_s = float(behavior_df.iloc[-1, 0] - behavior_df.iloc[0, 0])
        trial_rows.append(
            {
                "trial": trial_id,
                "excel_path": str(excel_path),
                "excel_ok": True,
                "behavior_duration_s": duration_s,
            }
        )

    trial_df = pd.DataFrame(trial_rows).sort_values("trial").reset_index(drop=True)

    cost = np.abs(trial_df["behavior_duration_s"].to_numpy()[:, None] - rec_df["duration_s"].to_numpy()[None, :])
    row_ind, col_ind = linear_sum_assignment(cost)

    matched_rec = rec_df.iloc[col_ind].reset_index(drop=True)
    matched_trial = trial_df.iloc[row_ind].reset_index(drop=True)
    index_df = pd.concat([matched_trial, matched_rec], axis=1)
    index_df["duration_diff_s"] = np.abs(index_df["behavior_duration_s"] - index_df["duration_s"])

    if not condition_df.empty:
        index_df = index_df.merge(condition_df.drop_duplicates(subset=["trial"]), on="trial", how="left", suffixes=("", "_table"))
        if "condition_table" in index_df.columns:
            index_df["condition"] = index_df["condition"].fillna(index_df["condition_table"])
            index_df = index_df.drop(columns=["condition_table"])
        if "mouse_id_table" in index_df.columns:
            index_df["mouse_id"] = index_df["mouse_id"].fillna(index_df["mouse_id_table"])
            index_df = index_df.drop(columns=["mouse_id_table"])

    if "condition" not in index_df.columns:
        index_df["condition"] = np.nan
    if "mouse_id" not in index_df.columns:
        index_df["mouse_id"] = np.nan

    index_df = index_df.sort_values("trial").reset_index(drop=True)
    index_df.to_csv(OUTPUT_DIR / "data_index.csv", index=False, encoding="utf-8-sig")

    print("[Step 1] Data index")
    print(index_df[["trial", "recording", "mouse_id", "condition", "behavior_duration_s", "duration_s", "duration_diff_s"]].to_string(index=False))
    print(f"Saved: {OUTPUT_DIR / 'data_index.csv'}")
    return index_df


def build_bite_events(index_df: pd.DataFrame) -> pd.DataFrame:
    all_bouts = []
    for _, row in index_df.iterrows():
        bouts = extract_bite_events(Path(row["excel_path"]), int(row["trial"]))
        for bout in bouts:
            bout.update(
                {
                    "mouse_id": row.get("mouse_id", np.nan),
                    "condition": row.get("condition", np.nan),
                    "excel_path": row["excel_path"],
                    "oe_dir": row["oe_dir"],
                    "recording": row["recording"],
                }
            )
        all_bouts.extend(bouts)
        print(f"  Trial {int(row['trial']):>2d} -> {len(bouts)} bouts")

    bite_df = pd.DataFrame(all_bouts)
    bite_df.to_csv(OUTPUT_DIR / "bite_events.csv", index=False, encoding="utf-8-sig")
    print(f"Saved: {OUTPUT_DIR / 'bite_events.csv'} ({len(bite_df)} bouts)")
    return bite_df


def load_recording_array(dat_path: str, n_channels: int) -> np.memmap:
    return np.memmap(dat_path, dtype=np.int16, mode="r").reshape(-1, n_channels)


def extract_segments(index_df: pd.DataFrame, bite_df: pd.DataFrame) -> pd.DataFrame:
    meta_rows = []

    for _, trial_row in index_df.iterrows():
        trial = int(trial_row["trial"])
        bouts = bite_df[bite_df["trial"] == trial].copy()
        if bouts.empty:
            continue

        with open(trial_row["structure_path"], "r", encoding="utf-8") as f:
            struct = json.load(f)
        n_channels = int(struct["continuous"][0]["num_channels"])
        data = load_recording_array(trial_row["dat_path"], n_channels)
        total_frames = data.shape[0]

        for _, bout_row in bouts.iterrows():
            bout = int(bout_row["bout"])
            start_time = float(bout_row["start_time"])
            end_time = float(bout_row["end_time"])

            start_frame = max(0, int(round(start_time * FS)))
            end_frame = min(total_frames, int(round(end_time * FS)))
            if end_frame <= start_frame:
                continue

            traces = data[start_frame:end_frame].astype(np.float32) * BIT_VOLTS
            fname = f"trial{trial:02d}_bout{bout:03d}.npy"
            np.save(SEGMENTS_DIR / fname, traces)

            meta_rows.append(
                {
                    "trial": trial,
                    "bout": bout,
                    "condition": bout_row.get("condition", np.nan),
                    "mouse_id": bout_row.get("mouse_id", np.nan),
                    "start_time": start_time,
                    "end_time": end_time,
                    "duration": end_time - start_time,
                    "n_samples": traces.shape[0],
                    "n_channels": traces.shape[1],
                    "filename": fname,
                    "recording": trial_row["recording"],
                }
            )

        print(f"  Trial {trial:>2d}: saved {len(bouts)} segments")

    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(OUTPUT_DIR / "emg_segments_meta.csv", index=False, encoding="utf-8-sig")
    print(f"Saved: {OUTPUT_DIR / 'emg_segments_meta.csv'} ({len(meta_df)} segments)")
    return meta_df


def preprocess_and_extract_features(meta_df: pd.DataFrame) -> pd.DataFrame:
    report_rows = []
    feature_rows = []

    for i, row in meta_df.iterrows():
        arr = np.load(SEGMENTS_DIR / row["filename"])
        ref_mean = arr[:, REFERENCE_CH].mean(axis=1, keepdims=True)
        arr_car = arr.copy()
        arr_car[:, EMG_CH] = arr[:, EMG_CH] - ref_mean

        arr_filt = arr_car.copy()
        for ch in EMG_CH:
            arr_filt[:, ch] = signal.sosfiltfilt(sos, arr_car[:, ch])

        np.save(PREP_DIR / row["filename"], arr_filt.astype(np.float32))

        def channel_features(ch_idx: list[int]) -> dict:
            ch_data = arr_filt[:, ch_idx]
            rms = np.sqrt(np.mean(ch_data**2, axis=0))
            peak = np.max(np.abs(ch_data), axis=0)
            mean_sig = ch_data.mean(axis=1)
            wl = np.sum(np.abs(np.diff(mean_sig)))

            freqs = np.fft.rfftfreq(len(mean_sig), d=1 / FS)
            spec = np.abs(np.fft.rfft(mean_sig))
            if spec.sum() > 0:
                cumsum = np.cumsum(spec)
                mdf = freqs[np.argmin(np.abs(cumsum - cumsum[-1] / 2))]
                mnf = np.average(freqs, weights=spec)
            else:
                mdf = 0.0
                mnf = 0.0

            return {
                "rms": float(rms.mean()),
                "peak": float(peak.mean()),
                "wl": float(wl),
                "mdf": float(mdf),
                "mnf": float(mnf),
            }

        masseter = channel_features(MASSETER_CH)
        temporalis = channel_features(TEMPORALIS_CH)

        feature_rows.append(
            {
                "trial": int(row["trial"]),
                "bout": int(row["bout"]),
                "condition": row.get("condition", np.nan),
                "mouse_id": row.get("mouse_id", np.nan),
                "recording": row["recording"],
                "duration": float(row["duration"]),
                "masseter_rms": masseter["rms"],
                "masseter_peak": masseter["peak"],
                "masseter_wl": masseter["wl"],
                "masseter_mdf": masseter["mdf"],
                "masseter_mnf": masseter["mnf"],
                "temporalis_rms": temporalis["rms"],
                "temporalis_peak": temporalis["peak"],
                "temporalis_wl": temporalis["wl"],
                "temporalis_mdf": temporalis["mdf"],
                "temporalis_mnf": temporalis["mnf"],
            }
        )

        report_rows.append(
            {
                "trial": int(row["trial"]),
                "bout": int(row["bout"]),
                "condition": row.get("condition", np.nan),
                "mouse_id": row.get("mouse_id", np.nan),
                "recording": row["recording"],
                "duration": float(row["duration"]),
                "rms_mean_uV": float(np.mean([masseter["rms"], temporalis["rms"]])),
                "rms_max_uV": float(max(masseter["peak"], temporalis["peak"])),
                "rms_min_uV": float(min(masseter["rms"], temporalis["rms"])),
            }
        )

        if (i + 1) % 50 == 0:
            print(f"  processed {i + 1}/{len(meta_df)} segments")

    feature_df = pd.DataFrame(feature_rows)
    report_df = pd.DataFrame(report_rows)
    feature_df.to_csv(OUTPUT_DIR / "Step5_features.csv", index=False, encoding="utf-8-sig")
    report_df.to_csv(OUTPUT_DIR / "Step4_preprocess_report.csv", index=False, encoding="utf-8-sig")
    print(f"Saved: {OUTPUT_DIR / 'Step5_features.csv'}")
    print(f"Saved: {OUTPUT_DIR / 'Step4_preprocess_report.csv'}")
    return feature_df


def summarize_features(feature_df: pd.DataFrame) -> pd.DataFrame:
    summary_rows = []
    for muscle in ["masseter", "temporalis"]:
        col_prefix = muscle
        summary_rows.append(
            {
                "muscle": muscle,
                "n_bouts": int(len(feature_df)),
                "rms_mean": float(feature_df[f"{col_prefix}_rms"].mean()),
                "rms_std": float(feature_df[f"{col_prefix}_rms"].std()),
                "rms_median": float(feature_df[f"{col_prefix}_rms"].median()),
                "peak_mean": float(feature_df[f"{col_prefix}_peak"].mean()),
                "mdf_mean": float(feature_df[f"{col_prefix}_mdf"].mean()),
                "mnf_mean": float(feature_df[f"{col_prefix}_mnf"].mean()),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_DIR / "Step6_summary.csv", index=False, encoding="utf-8-sig")

    paired_rms = feature_df[["masseter_rms", "temporalis_rms"]].dropna()
    stat_w = wilcoxon(paired_rms["masseter_rms"], paired_rms["temporalis_rms"])
    stat_t = ttest_rel(paired_rms["masseter_rms"], paired_rms["temporalis_rms"])

    comp_df = pd.DataFrame(
        [
            {
                "comparison": "masseter_vs_temporalis_rms",
                "masseter_mean": float(feature_df["masseter_rms"].mean()),
                "temporalis_mean": float(feature_df["temporalis_rms"].mean()),
                "mean_ratio_temporalis_over_masseter": float(feature_df["temporalis_rms"].mean() / feature_df["masseter_rms"].mean()),
                "wilcoxon_p": float(stat_w.pvalue),
                "ttest_p": float(stat_t.pvalue),
            }
        ]
    )
    comp_df.to_csv(OUTPUT_DIR / "Step6_comparison.csv", index=False, encoding="utf-8-sig")

    if "condition" in feature_df.columns and feature_df["condition"].notna().any():
        cond_rows = []
        for condition in sorted(feature_df["condition"].dropna().unique()):
            sub = feature_df[feature_df["condition"] == condition]
            if sub.empty:
                continue
            cond_rows.append(
                {
                    "condition": condition,
                    "n_bouts": int(len(sub)),
                    "masseter_rms_mean": float(sub["masseter_rms"].mean()),
                    "temporalis_rms_mean": float(sub["temporalis_rms"].mean()),
                    "masseter_peak_mean": float(sub["masseter_peak"].mean()),
                    "temporalis_peak_mean": float(sub["temporalis_peak"].mean()),
                }
            )
        cond_df = pd.DataFrame(cond_rows)
        cond_df.to_csv(OUTPUT_DIR / "Step6_condition_summary.csv", index=False, encoding="utf-8-sig")
        print("\n[Step 6] Condition summary")
        print(cond_df.to_string(index=False))
        print(f"Saved: {OUTPUT_DIR / 'Step6_condition_summary.csv'}")

    print("\n[Step 6] Summary")
    print(summary_df.to_string(index=False))
    print("\n[Step 6] RMS comparison")
    print(comp_df.to_string(index=False))
    print(f"Saved: {OUTPUT_DIR / 'Step6_summary.csv'}")
    print(f"Saved: {OUTPUT_DIR / 'Step6_comparison.csv'}")
    return summary_df


def main() -> None:
    print("\n" + "=" * 72)
    print("EMG_3q bout-based pipeline")
    print("=" * 72)

    index_df = build_data_index()
    bite_df = build_bite_events(index_df)
    meta_df = extract_segments(index_df, bite_df)
    feature_df = preprocess_and_extract_features(meta_df)
    summarize_features(feature_df)

    print("\nDone.")


if __name__ == "__main__":
    main()
