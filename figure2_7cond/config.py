from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_ROOT    = Path(r"D:\neurons\mpicode_data")
TRACES_DIR   = DATA_ROOT / "footprint_material" / "Traces"
OUT_DIR      = Path(r"D:\neurons\figure2_7cond\outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR    = Path(r"D:\neurons\figure2_7cond\cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CRICKET_ZIP    = Path(r"C:\Users\10993\xwechat_files\wxid_qppai8tm9nbm22_25c4\msg\file\2026-04\cricket_food_new_traces(1)dui jia.zip")
CRICKET_SUBDIR = "cricket_from_bento_07042026"
FOOD_SUBDIR    = "food_bento"

# New mice (147, 226, 228): all data in one zip
NEW_FIGURE2_ZIP    = Path(r"C:\Users\10993\xwechat_files\wxid_qppai8tm9nbm22_25c4\msg\file\2026-04\new_for_figure2.zip")
NEW_MICE_TRACES_DIR = Path(r"D:\neurons\figure2_7cond\new_mice_traces")

# New cricket data for old mice (01052026): better footprints + traces
NEW_CRICKET_ZIP    = Path(r"D:\neurons\figure2_7cond\new_mice_traces\new_cricket_01052026.zip")
NEW_CRICKET_DIR    = NEW_MICE_TRACES_DIR / "new_cricket_01052026"
NEW_CRICKET_BENTO_DIR = NEW_CRICKET_DIR / "cricket_01052026_cell_traces"
# old mice that have new cricket data (excludes 3141 which has no cricket, excludes 2097 not in analysis)
NEW_CRICKET_MICE   = ["1891", "2021", "2099", "3118", "3152"]

# Footprint folders for each session (hub-and-spoke: hard is reference)
FOOTPRINT_7COND = Path(r"C:\Users\10993\Desktop\MPIBI\pipeline\docs\data\7conditon")
FOOTPRINT_FOOD  = Path(r"C:\Users\10993\Desktop\MPICODE\Social_Food\DATA\filtered\food")

# Pre-curated 4-session match table (69 neurons, already validated by MPIBI)
MPIBI_MATCH_CSV    = FOOTPRINT_7COND / "final_4condition_wide_match.csv"
# MPIBI material trace files — cell IDs match the match table
MPIBI_TRACES_DIR   = Path(r"C:\Users\10993\Desktop\MPIBI\pipeline\docs\data\footprint_material\Traces")

# ─── Mice ─────────────────────────────────────────────────────────────────────
OLD_MICE = ["1891", "2021", "2099", "3118", "3141", "3152"]
NEW_MICE = ["147", "226", "228"]  # new mice: all traces in NEW_FIGURE2_ZIP, event_col='bite'
ALL_MICE = OLD_MICE + NEW_MICE
# Note: 3141 has no cricket trace — will be skipped for cricket condition only

# ─── Conditions ───────────────────────────────────────────────────────────────
# Maps condition name → (session_key_in_match_table, event_col_in_trace_csv)
# session_key: "hard" | "softwood" | "cricket" | "food"
COND_CONFIG = {
    "hardsilicone": ("hard",     "Behavior catch"),
    "siliconesoft": ("hard",     "Behavior catch"),
    "softwood":     ("softwood", "Behavior bitepoint"),
    "sponge":       ("softwood", "Behavior bitepoint"),
    "styrofoam":    ("softwood", "Behavior bitepoint"),
    "cricket":      ("cricket",  "bite"),
    "food":         ("food",     "bite"),
}

# Filename variants for MPIBI material traces
MPIBI_MATERIAL_FILENAME = {
    "hardsilicone": "siliconehard",
    "siliconesoft": "siliconesoft",
    "softwood":     "softwood",
    "sponge":       "sponge",
    "styrofoam":    "styrofoam",
}

# Material conditions and their filename in the trace folder (old mice use siliconehard)
MATERIAL_FILENAME = {
    "hardsilicone": ["siliconehard", "hardsilicone"],
    "siliconesoft": ["siliconesoft"],
    "softwood":     ["softwood"],
    "sponge":       ["sponge"],
    "styrofoam":    ["styrofoam"],
}

N_CLUSTERS     = 7
SAMPLING_RATE  = 10    # Hz
MIN_CONDITIONS = 6     # B3: neuron must have data in all 6 conditions

# B1: registration - primary distance + extended IoU fallback
DIST_PRIMARY   = 50.0  # px: keep unconditionally
DIST_EXTENDED  = 80.0  # px: keep only if IoU ≥ IOUmin  (same-day softwood)
IOU_MIN        = 0.05  # minimum IoU for extended matches

# Window scan
SCAN_PRE      = [-1]
SCAN_POST     = [2]
SCAN_RESP_WIN = [(0, 1)]
