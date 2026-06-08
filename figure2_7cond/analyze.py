"""
figure2_7cond/analyze.py
7-condition heatmap: hardsilicone, siliconesoft, softwood, sponge, styrofoam, cricket, food
Registration: hub-and-spoke (hard session = reference) with MNN + ICP + IoU matching.
Run: python analyze.py  (from D:/neurons/figure2_7cond/)
"""
import zipfile
import numpy as np
import pandas as pd
import scipy.ndimage
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from skimage.io import imread
from skimage.measure import label, regionprops
from sklearn.neighbors import NearestNeighbors
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent))
from config import (TRACES_DIR, OUT_DIR, CACHE_DIR, CRICKET_ZIP, CRICKET_SUBDIR, FOOD_SUBDIR,
                    FOOTPRINT_7COND, FOOTPRINT_FOOD, MPIBI_MATCH_CSV, MPIBI_TRACES_DIR,
                    MPIBI_MATERIAL_FILENAME, ALL_MICE, NEW_MICE, COND_CONFIG,
                    MATERIAL_FILENAME, N_CLUSTERS, SAMPLING_RATE, MIN_CONDITIONS,
                    DIST_PRIMARY, DIST_EXTENDED, IOU_MIN,
                    SCAN_PRE, SCAN_POST, SCAN_RESP_WIN,
                    NEW_FIGURE2_ZIP, NEW_MICE_TRACES_DIR,
                    NEW_CRICKET_DIR, NEW_CRICKET_BENTO_DIR, NEW_CRICKET_MICE,
                    OLD_MICE)


# ─── New mice setup (one-time extraction) ────────────────────────────────────

# Maps zip session folder suffix → standard session key used in pipeline
_NEW_SESS_MAP = {
    'hardsilicone': 'hard',
    'hard_silicone': 'hard',
    'softwood':      'softwood',
    'cricket':       'cricket',
    'food':          'food',
    'sponge':        'sponge',
    'styrofoam':     'styrofoam',
    # linguinine: skipped (not in analysis)
}


def setup_new_mice():
    """
    One-time extraction of footprints + traces for 147, 226, 228 from NEW_FIGURE2_ZIP.
    Footprints are renamed to cellmap_C{N:03d}.tiff and placed in FOOTPRINT_7COND / FOOTPRINT_FOOD.
    Traces are extracted to NEW_MICE_TRACES_DIR as-is.
    Skips files that already exist.
    """
    import re as _re
    NEW_MICE_TRACES_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(NEW_FIGURE2_ZIP) as z:
        names = z.namelist()

        # --- footprints ---
        for name in names:
            if not name.endswith('.tiff'):
                continue
            parts = name.split('/')
            if len(parts) < 5:
                continue
            mouse = parts[2]
            session_folder = parts[3]   # e.g. "147_cricket"
            fname = parts[4]

            # derive session key from folder name
            session_raw = session_folder[len(mouse) + 1:]  # strip "{mouse}_"
            session_std = _NEW_SESS_MAP.get(session_raw)
            if session_std is None:
                continue  # linguinine etc.

            # parse cell number, reformat to 3-digit
            m = _re.search(r'_C(\d+)\.tiff$', fname)
            if not m:
                continue
            cell_num = int(m.group(1))
            new_fname = f'cellmap_C{cell_num:03d}.tiff'

            out_dir = (FOOTPRINT_FOOD / f'{mouse}_food') if session_std == 'food' \
                      else (FOOTPRINT_7COND / mouse / f'{mouse}_{session_std}')
            out_path = out_dir / new_fname
            if out_path.exists():
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src:
                out_path.write_bytes(src.read())

        # --- traces ---
        for name in names:
            if not (name.endswith('.csv') and '/traces/' in name):
                continue
            fname = name.split('/')[-1]
            out_path = NEW_MICE_TRACES_DIR / fname
            if out_path.exists():
                continue
            with z.open(name) as src:
                out_path.write_bytes(src.read())

    print(f"  New mice data ready (footprints + traces extracted)")


def setup_new_cricket():
    """
    One-time: replace old sparse cricket footprints for old mice with new ones from
    NEW_CRICKET_DIR. Old directory is renamed to {mouse}_cricket_old as backup.
    New footprints are renamed from '{mouse}_cell_images_C{N}.tiff' → 'cellmap_C{N:03d}.tiff'.
    """
    import re as _re
    import shutil

    for mouse in NEW_CRICKET_MICE:
        src_dir = NEW_CRICKET_DIR / f"{mouse}_cricket"
        dst_dir = FOOTPRINT_7COND / mouse / f"{mouse}_cricket"

        if not src_dir.exists():
            print(f"  [SKIP] {mouse}: new cricket source not found: {src_dir}")
            continue

        # backup old directory if it exists and hasn't been backed up
        backup_dir = FOOTPRINT_7COND / mouse / f"{mouse}_cricket_old"
        if dst_dir.exists() and not backup_dir.exists():
            dst_dir.rename(backup_dir)
            print(f"  backed up {mouse}_cricket → {mouse}_cricket_old")

        dst_dir.mkdir(parents=True, exist_ok=True)

        n_copied = 0
        for src_file in sorted(src_dir.glob("*.tiff")):
            m = _re.search(r'_C(\d+)\.tiff$', src_file.name)
            if not m:
                continue
            cell_num = int(m.group(1))
            dst_file = dst_dir / f"cellmap_C{cell_num:03d}.tiff"
            if not dst_file.exists():
                import shutil as _sh
                _sh.copy2(src_file, dst_file)
                n_copied += 1

        print(f"  {mouse}: {n_copied} new cricket footprints installed → {dst_dir}")

    print("  setup_new_cricket() done")


def _load_new_mice_trace(mouse: str, condition: str) -> pd.DataFrame:
    """Load trace CSV for a new mouse from NEW_MICE_TRACES_DIR."""
    path = NEW_MICE_TRACES_DIR / f'{mouse}_{condition}.csv'
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


# ─── MPIBI match table loader ─────────────────────────────────────────────────

def load_mpibi_match_table() -> pd.DataFrame:
    """
    Load the pre-curated 4-session match table (69 neurons).
    Converts cellmap filenames → cell IDs and renames columns to match
    the rest of the pipeline (hard_cell, softwood_cell, cricket_cell, food_cell).
    """
    def strip(val):
        if pd.isna(val):
            return None
        return str(val).replace("cellmap_", "").replace(".tiff", "")

    df = pd.read_csv(MPIBI_MATCH_CSV)
    for col in ['hard', 'softwood', 'cricket', 'food']:
        df[col] = df[col].apply(strip)
    df = df.rename(columns={
        'hard':     'hard_cell',
        'softwood': 'softwood_cell',
        'cricket':  'cricket_cell',
        'food':     'food_cell',
        'match_key': 'match_id',
    })
    df['mouse_id'] = df['mouse_id'].astype(str)
    print(f"MPIBI match table: {len(df)} neurons, {df['mouse_id'].nunique()} mice")
    print(df.groupby('mouse_id').size().to_string())
    return df[['match_id', 'mouse_id', 'hard_cell', 'softwood_cell', 'cricket_cell', 'food_cell']]


# ─── Registration (IoU-based) ─────────────────────────────────────────────────

def load_footprints(folder: Path):
    """
    Load cellmap_C*.tiff files from folder.
    Returns (masks: list of binary arrays, labels: list of str, centroids: ndarray [N,2] in x,y)
    All masks are padded to the same canvas shape (max dims across all TIFFs).
    """
    # first pass: find canvas shape
    canvas_h, canvas_w = 0, 0
    tiff_files = [f for f in sorted(folder.glob("cellmap_C*.tiff"))
                  if f.stat().st_size > 0 and imread(str(f)).max() > 0]
    for fpath in tiff_files:
        img = imread(str(fpath))
        canvas_h = max(canvas_h, img.shape[0])
        canvas_w = max(canvas_w, img.shape[1])

    masks, labels, centroids = [], [], []
    for fpath in tiff_files:
        img = imread(str(fpath))
        # pad to canvas
        if img.shape != (canvas_h, canvas_w):
            padded = np.zeros((canvas_h, canvas_w), dtype=img.dtype)
            padded[:img.shape[0], :img.shape[1]] = img
            img = padded
        binary = (img > 0).astype(np.uint8)
        try:
            ch_num = int(fpath.stem.split('_C')[-1])
        except ValueError:
            ch_num = len(masks)
        lbl_img = label(binary)
        for i, prop in enumerate(regionprops(lbl_img)):
            comp_mask = (lbl_img == prop.label).astype(np.uint8)
            masks.append(comp_mask)
            y, x = prop.centroid
            centroids.append([x, y])
            suffix = f"_{i}" if i > 0 else ""
            labels.append(f"C{ch_num:03d}{suffix}")
    if not centroids:
        return [], [], np.empty((0, 2))
    return masks, labels, np.array(centroids)


def _svd_rigid(src: np.ndarray, dst: np.ndarray):
    """SVD rigid registration: find R, t such that dst ≈ R @ src + t."""
    sc = src - src.mean(0)
    dc = dst - dst.mean(0)
    H = sc.T @ dc
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = Vt.T @ U.T
    t = dst.mean(0) - R @ src.mean(0)
    return R, t


def compute_rigid_mnn_icp(ref_coords: np.ndarray, mov_coords: np.ndarray,
                            n_iter: int = 4):
    """
    Mutual nearest-neighbor anchor selection + ICP iterations.
    Returns R (2×2), t (2,) such that mov_aligned = R @ mov + t.
    """
    src = mov_coords.copy()

    for _ in range(n_iter):
        nbrs_ref = NearestNeighbors(n_neighbors=1).fit(ref_coords)
        nbrs_mov = NearestNeighbors(n_neighbors=1).fit(src)

        # mutual nearest neighbours
        d_r, i_r = nbrs_ref.kneighbors(src)      # for each src: nearest ref
        d_m, i_m = nbrs_mov.kneighbors(ref_coords)  # for each ref: nearest src

        mnn_pairs = []
        for j, (ref_idx, _) in enumerate(zip(i_r.flatten(), d_r.flatten())):
            if i_m[ref_idx, 0] == j:              # mutual
                mnn_pairs.append((ref_idx, j))

        if len(mnn_pairs) < 4:
            break  # too few anchors, stop early

        ref_anch = ref_coords[[p[0] for p in mnn_pairs]]
        src_anch = src[[p[1] for p in mnn_pairs]]

        R, t = _svd_rigid(src_anch, ref_anch)
        src = (R @ mov_coords.T).T + t  # apply to full src

    R_final, t_final = _svd_rigid(src_anch, ref_anch) if len(mnn_pairs) >= 4 else (np.eye(2), np.zeros(2))
    # recompute final R,t from original mov to aligned
    R_full, t_full = _svd_rigid(mov_coords, src)
    return R_full, t_full


def match_sessions(ref_folder: Path, mov_folder: Path, mouse_id: str,
                    dist_threshold: float = DIST_PRIMARY,
                    dist_extended: float = DIST_EXTENDED,
                    iou_min: float = IOU_MIN):
    """
    Register mov session → ref session using MNN+ICP rigid alignment.
    B1 dual-criterion filter:
      - keep if distance ≤ dist_threshold  (strict, no IoU needed)
      - OR keep if distance ≤ dist_extended AND IoU ≥ iou_min  (relaxed, needs overlap)
    Returns DataFrame: mouse_id, ref_cell, mov_cell, distance, iou
    """
    ref_masks, ref_labels, ref_coords = load_footprints(ref_folder)
    mov_masks, mov_labels, mov_coords = load_footprints(mov_folder)

    if len(ref_coords) == 0 or len(mov_coords) == 0:
        print(f"  [SKIP] {mouse_id} {ref_folder.name}↔{mov_folder.name}: empty footprint")
        return pd.DataFrame()

    R, t = compute_rigid_mnn_icp(ref_coords, mov_coords)
    mov_aligned = (R @ mov_coords.T).T + t

    # Hungarian on distance matrix
    dist_mat = cdist(ref_coords, mov_aligned)
    row_ind, col_ind = linear_sum_assignment(dist_mat)

    # Pad masks to common canvas for IoU computation
    all_shapes = [m.shape for m in ref_masks + mov_masks]
    H = max(s[0] for s in all_shapes)
    W = max(s[1] for s in all_shapes)

    def pad(mask):
        if mask.shape == (H, W):
            return mask
        out = np.zeros((H, W), dtype=mask.dtype)
        out[:mask.shape[0], :mask.shape[1]] = mask
        return out

    rows = []
    for r, c in zip(row_ind, col_ind):
        d = dist_mat[r, c]
        # B1: reject if beyond extended range
        if d > dist_extended:
            continue

        # compute IoU
        shift_xy = mov_aligned[c] - mov_coords[c]
        shifted = scipy.ndimage.shift(
            pad(mov_masks[c]).astype(float),
            shift=[shift_xy[1], shift_xy[0]],
            order=0, mode='constant', cval=0
        )
        shifted_bin = (shifted > 0.5).astype(np.uint8)
        ref_p = pad(ref_masks[r])
        inter = int((ref_p & shifted_bin).sum())
        union = int((ref_p | shifted_bin).sum())
        iou = inter / union if union > 0 else 0.0

        # B1: within dist_threshold → keep unconditionally
        #     between dist_threshold and dist_extended → need IoU ≥ iou_min
        if d > dist_threshold and iou < iou_min:
            continue

        rows.append({
            'mouse_id': str(mouse_id),
            'ref_cell': ref_labels[r],
            'mov_cell': mov_labels[c],
            'distance': round(d, 2),
            'iou':      round(iou, 4),
        })

    return pd.DataFrame(rows)


def build_match_df_7cond(mice: list, cricket_food_ext: float = 80.0) -> pd.DataFrame:
    """
    Hub-and-spoke: hard session is reference.
    Register softwood, cricket, food → hard for each mouse.
    Returns DataFrame with columns:
      mouse_id, hard_cell, softwood_cell, cricket_cell, food_cell, match_id
    cricket_food_ext: dist_extended for cricket/food sessions (softwood always uses DIST_EXTENDED)
    """
    all_rows = []

    for mouse in tqdm(mice, desc="Registering (IoU)"):
        hard_dir     = FOOTPRINT_7COND / mouse / f"{mouse}_hard"
        softwood_dir = FOOTPRINT_7COND / mouse / f"{mouse}_softwood"
        cricket_dir  = FOOTPRINT_7COND / mouse / f"{mouse}_cricket"
        food_dir     = FOOTPRINT_FOOD  / f"{mouse}_food"

        # check required folders exist
        missing = [d for d in [hard_dir, softwood_dir] if not d.exists()]
        if missing:
            print(f"  [SKIP] {mouse}: missing {[d.name for d in missing]}")
            continue

        sw = match_sessions(hard_dir, softwood_dir, mouse)
        cr = match_sessions(hard_dir, cricket_dir, mouse,
                            dist_threshold=50.0, dist_extended=cricket_food_ext) if cricket_dir.exists() else pd.DataFrame()
        fd = match_sessions(hard_dir, food_dir, mouse,
                            dist_threshold=50.0, dist_extended=cricket_food_ext) if food_dir.exists() else pd.DataFrame()

        print(f"  {mouse}: softwood={len(sw)}  cricket={len(cr)}  food={len(fd)}")

        if sw.empty:
            continue

        # merge: hard_cell as key
        merged = sw[['mouse_id', 'ref_cell', 'mov_cell']].rename(
            columns={'ref_cell': 'hard_cell', 'mov_cell': 'softwood_cell'})

        if not cr.empty:
            merged = merged.merge(
                cr[['ref_cell', 'mov_cell']].rename(
                    columns={'ref_cell': 'hard_cell', 'mov_cell': 'cricket_cell'}),
                on='hard_cell', how='left')
        else:
            merged['cricket_cell'] = None

        if not fd.empty:
            merged = merged.merge(
                fd[['ref_cell', 'mov_cell']].rename(
                    columns={'ref_cell': 'hard_cell', 'mov_cell': 'food_cell'}),
                on='hard_cell', how='left')
        else:
            merged['food_cell'] = None

        merged['match_id'] = [f"{mouse}_m{i:03d}" for i in range(len(merged))]
        all_rows.append(merged)

    if not all_rows:
        return pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True)


def save_match_qc(match_df: pd.DataFrame, mice: list):
    """
    Save two reviewer-facing QC outputs:
    1. match_summary.csv: per-mouse match counts
    2. registration_validation.pdf: 3 example matched pairs per session per mouse
       (hard footprint in red, other-session footprint in green, overlay)
    """
    summary = match_df.groupby('mouse_id').agg(
        total_matched=('hard_cell', 'count'),
        has_cricket=('cricket_cell', lambda x: x.notna().sum()),
        has_food=('food_cell', lambda x: x.notna().sum()),
    )
    summary.to_csv(OUT_DIR / "match_summary.csv")
    print(summary.to_string())

    # Validation figure: for each mouse × session, show up to 3 matched pairs
    # (hard footprint red, other-session footprint green, overlaid)
    session_info = [
        ('softwood', 'softwood_cell', lambda m: FOOTPRINT_7COND / m / f"{m}_softwood"),
        ('cricket',  'cricket_cell',  lambda m: FOOTPRINT_7COND / m / f"{m}_cricket"),
        ('food',     'food_cell',     lambda m: FOOTPRINT_FOOD  / f"{m}_food"),
    ]
    n_ex = 3
    rows_total = len(mice) * len(session_info)
    fig, axes = plt.subplots(rows_total, n_ex, figsize=(n_ex * 2, rows_total * 2))
    axes = np.array(axes).reshape(rows_total, n_ex)

    ax_row = 0
    for mouse in mice:
        hard_dir = FOOTPRINT_7COND / mouse / f"{mouse}_hard"
        hard_masks_raw, hard_labels, _ = load_footprints(hard_dir)
        hard_lookup = {lbl: mask for lbl, mask in zip(hard_labels, hard_masks_raw)}
        mouse_rows = match_df[match_df['mouse_id'] == mouse]

        for sess, col_key, dir_fn in session_info:
            mov_dir = dir_fn(mouse)
            valid_pairs = mouse_rows[mouse_rows[col_key].notna()].head(n_ex)

            if mov_dir.exists():
                mov_masks_raw, mov_labels, _ = load_footprints(mov_dir)
                mov_lookup = {lbl: mask for lbl, mask in zip(mov_labels, mov_masks_raw)}
            else:
                mov_lookup = {}

            for ex_i, ax in enumerate(axes[ax_row]):
                ax.axis('off')
                if ex_i >= len(valid_pairs):
                    ax.set_title(f"{mouse}/{sess}\n—", fontsize=5)
                    continue
                pr = valid_pairs.iloc[ex_i]
                hm = hard_lookup.get(pr['hard_cell'])
                mm = mov_lookup.get(pr[col_key])
                if hm is None or mm is None:
                    continue
                H = max(hm.shape[0], mm.shape[0])
                W = max(hm.shape[1], mm.shape[1])
                def _pad(m, _H=H, _W=W):
                    out = np.zeros((_H, _W), dtype=np.float32)
                    out[:m.shape[0], :m.shape[1]] = m
                    return out
                rgb = np.zeros((H, W, 3), dtype=np.float32)
                rgb[:, :, 0] = _pad(hm)
                rgb[:, :, 1] = _pad(mm)
                ax.imshow(rgb)
                ax.set_title(f"{mouse}/{sess}", fontsize=5)
            ax_row += 1

    plt.suptitle("Registration validation (red=hard, green=other session)", fontsize=7)
    plt.tight_layout()
    out_path = OUT_DIR / "registration_validation.pdf"
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"  validation figure: {out_path}")


# ─── Trace extraction ─────────────────────────────────────────────────────────

def _load_bento_from_zip(mouse: str, session: str) -> pd.DataFrame:
    # For old mice cricket: use new bento files (more cells, cleaner data)
    if session == 'cricket' and mouse in NEW_CRICKET_MICE:
        new_path = NEW_CRICKET_BENTO_DIR / f"{mouse}_cricket_01052026_bento.csv"
        if new_path.exists():
            df = pd.read_csv(new_path)
            if 'Cell' in df.columns:
                df['Cell'] = df['Cell'].astype(str).str.strip()
            # rename bite_start_label → bite so downstream event_col='bite' works
            if 'bite_start_label' in df.columns and 'bite' not in df.columns:
                df = df.rename(columns={'bite_start_label': 'bite'})
            return df

    subdir = CRICKET_SUBDIR if session == 'cricket' else FOOD_SUBDIR
    fname  = f"{subdir}/{mouse}_{session}.csv"
    try:
        with zipfile.ZipFile(CRICKET_ZIP) as z:
            if fname not in z.namelist():
                return pd.DataFrame()
            with z.open(fname) as f:
                df = pd.read_csv(f)
        if 'Cell' in df.columns:
            df['Cell'] = df['Cell'].astype(str).str.strip()
        return df
    except Exception as e:
        print(f"  [ERR] zip read {fname}: {e}")
        return pd.DataFrame()


def _load_material_csv(mouse: str, condition: str) -> pd.DataFrame:
    mouse_dir = TRACES_DIR / mouse
    for v in MATERIAL_FILENAME.get(condition, [condition]):
        path = mouse_dir / f"{mouse}_{v}_samecell.csv"
        if path.exists():
            return pd.read_csv(path)
    return pd.DataFrame()


def extract_aligned_trace(raw_df: pd.DataFrame, cell_id: str,
                           event_col: str, time_window: tuple,
                           baseline_win: tuple = (-1.0, 0.0)):
    """
    Global z-score (single normalization), then per-event baseline shift:
    subtract pre-event mean z-score so each trial starts at 0.
    This corrects for session-level DC offset without rescaling (no double normalization).
    baseline_win: window for baseline estimation before event (default -1.0~0.0s, 10 points)
    """
    tmin, tmax = time_window
    bl_min, bl_max = baseline_win
    t_points = np.arange(tmin, tmax + 1/SAMPLING_RATE, 1/SAMPLING_RATE)

    # cell_id may be "C003" or "C03" — try both exact and zero-padded
    dc = raw_df[raw_df['Cell'].astype(str) == str(cell_id)]
    if len(dc) == 0:
        try:
            num = int(cell_id.lstrip('C'))
            for fmt in [f"C{num:03d}", f"C{num:02d}", f"C{num:d}"]:
                dc = raw_df[raw_df['Cell'].astype(str) == fmt]
                if len(dc) > 0:
                    break
        except Exception:
            pass
    if len(dc) == 0:
        return None

    # single global z-score
    mu, sd = dc['F'].mean(), dc['F'].std()
    dc = dc.copy()
    dc['zscore'] = (dc['F'] - mu) / (sd if sd > 0 else 1.0)

    event_times = dc[dc[event_col] == 1]['Time'].values
    if len(event_times) == 0:
        return None

    traces = []
    for ev in event_times:
        win = dc[(dc['Time'] >= ev + tmin) & (dc['Time'] <= ev + tmax)]
        if len(win) < 2:
            continue
        # baseline shift only (subtract, don't rescale)
        bl = dc[(dc['Time'] >= ev + bl_min) & (dc['Time'] < ev + bl_max)]
        bl_shift = float(bl['zscore'].mean()) if len(bl) >= 2 else 0.0
        try:
            fi = interp1d(win['Time'] - ev, win['zscore'].values - bl_shift,
                          kind='linear', bounds_error=False, fill_value='extrapolate')
            traces.append(fi(t_points))
        except Exception:
            continue
    return np.mean(traces, axis=0) if traces else None


def build_trace_matrix(match_df: pd.DataFrame, conditions: list, time_window: tuple):
    """
    Build per-condition trace matrices using the IoU-based match table.
    Returns (pivot_dict, shared_keys) for neurons with data in ALL conditions.
    """
    tmin, tmax = time_window
    t_points = np.round(np.arange(tmin, tmax + 1/SAMPLING_RATE, 1/SAMPLING_RATE), 3)

    traces = {c: {} for c in conditions}

    for mouse in tqdm(match_df['mouse_id'].unique(), desc="Building traces"):
        rows = match_df[match_df['mouse_id'] == mouse]

        # session cache
        bento_cache = {}

        is_new = mouse in NEW_MICE

        for _, row in rows.iterrows():
            mk = row['match_id']
            for cond in conditions:
                sess, event_col = COND_CONFIG[cond]
                if is_new:
                    event_col = 'bite'  # new mice use 'bite' for all conditions

                # determine cell ID for this session
                cell_col_map = {
                    'hard': 'hard_cell', 'softwood': 'softwood_cell',
                    'cricket': 'cricket_cell', 'food': 'food_cell'
                }
                cell_id = row.get(cell_col_map[sess])
                if pd.isna(cell_id) or cell_id is None:
                    traces[cond][mk] = None
                    continue

                # load raw trace
                if is_new:
                    cache_key = f'new_{cond}'
                    if cache_key not in bento_cache:
                        bento_cache[cache_key] = _load_new_mice_trace(mouse, cond)
                    raw = bento_cache[cache_key]
                elif sess in ('cricket', 'food'):
                    if sess not in bento_cache:
                        bento_cache[sess] = _load_bento_from_zip(mouse, sess)
                    raw = bento_cache[sess]
                else:
                    raw = _load_material_csv(mouse, cond)

                if raw is None or len(raw) == 0:
                    traces[cond][mk] = None
                    continue

                arr = extract_aligned_trace(raw, str(cell_id), event_col, time_window)
                traces[cond][mk] = arr

    # B3: keep neurons with data in ≥ MIN_CONDITIONS of 7 conditions
    valid_per_cond = {c: {k for k, v in traces[c].items() if v is not None} for c in conditions}
    all_keys = sorted(set.union(*valid_per_cond.values()))
    counts = {k: sum(1 for c in conditions if k in valid_per_cond[c]) for k in all_keys}
    shared_keys = sorted(k for k, cnt in counts.items() if cnt >= MIN_CONDITIONS)
    print(f"  Neurons with data in ≥{MIN_CONDITIONS}/{len(conditions)} conditions: {len(shared_keys)}")

    pivot_dict = {}
    for cond in conditions:
        mat = []
        for k in shared_keys:
            arr = traces[cond].get(k)
            mat.append(arr if arr is not None else np.full(len(t_points), np.nan))
        pivot_dict[cond] = pd.DataFrame(mat, index=shared_keys, columns=t_points)

    return pivot_dict, shared_keys


# ─── Clustering + heatmap ─────────────────────────────────────────────────────

def score_and_plot(pivot_dict, shared_keys, conditions, time_window, response_window,
                   nonresp_threshold=0.5, vmin=0, vmax=3, title="", save_path=None,
                   assign_method='auc', auc_win=(0.0, 1.0),
                   priority_cond=None, priority_auc_thresh=None):
    """
    assign_method: 'peak' = nanmax in 0-0.5s window (old behaviour)
                   'auc'  = nanmean in auc_win (default 0-1s), more robust
    nonresp_threshold: applied to whichever metric is used (peak or mean AUC).
                       Default 0.5 suits AUC-mean (was 1.0 for peak).
    priority_cond: if set (e.g. 'hardsilicone'), neurons with AUC >= priority_auc_thresh
                   in that condition are assigned to it, regardless of other conditions.
    priority_auc_thresh: minimum AUC for priority_cond to take effect (e.g. 0.7).
    """
    rw_min, rw_max = response_window
    sample_cols = next(iter(pivot_dict.values())).columns
    win_cols = sample_cols[(sample_cols >= rw_min) & (sample_cols <= rw_max)]
    if len(win_cols) == 0:
        return None, {}

    if assign_method == 'auc':
        auc_min, auc_max = auc_win
        assign_cols = sample_cols[(sample_cols >= auc_min) & (sample_cols <= auc_max)]
        if len(assign_cols) == 0:
            assign_cols = win_cols
        def _score(vals): return float(np.nanmean(vals))
    else:  # peak
        assign_cols = sample_cols[(sample_cols >= 0) & (sample_cols <= 0.5)]
        if len(assign_cols) == 0:
            assign_cols = win_cols
        def _score(vals): return float(np.nanmax(vals))

    neuron_classes, total_means = {}, {}
    for n in shared_keys:
        resp = {c: _score(pivot_dict[c].loc[n, assign_cols].values) for c in conditions}
        total_means[n] = float(np.nanmax(list(resp.values())))
        
        # Priority condition: assign to priority_cond if its AUC meets threshold
        if priority_cond and priority_auc_thresh is not None and priority_cond in resp:
            if resp[priority_cond] >= priority_auc_thresh:
                neuron_classes[n] = priority_cond
            else:
                neuron_classes[n] = max(resp, key=resp.get)
        else:
            neuron_classes[n] = max(resp, key=resp.get)
    
    for n in shared_keys:
        if total_means[n] <= nonresp_threshold:
            neuron_classes[n] = 'nonresponsive'

    # silhouette: encode condition labels numerically for scoring
    cond_index = {c: i for i, c in enumerate(conditions)}
    label_arr = np.array([cond_index.get(neuron_classes[n], len(conditions))
                          for n in shared_keys])
    concat = pd.concat([pivot_dict[c].loc[shared_keys] for c in conditions], axis=1)
    concat_rw = concat.loc[:, (concat.columns >= rw_min) & (concat.columns <= rw_max)]
    X = StandardScaler().fit_transform(concat_rw.fillna(0).values)
    try:
        sil = silhouette_score(X, label_arr) if len(set(label_arr)) > 1 else None
    except Exception:
        sil = None

    if save_path is None:
        return sil, neuron_classes

    # Condition-specificity grouping: order by preferred condition, then by response strength
    ordered, boundaries, cur = [], [], 0
    for cond in conditions:
        subset = [n for n in shared_keys if neuron_classes[n] == cond]
        if not subset:
            continue
        subset_sorted = sorted(subset,
            key=lambda n, c=cond: float(np.nanmean(pivot_dict[c].loc[n, win_cols].values)),
            reverse=True)
        ordered.extend(subset_sorted)
        cur += len(subset_sorted)
        boundaries.append(cur)

    nonresp = sorted([n for n in shared_keys if neuron_classes[n] == 'nonresponsive'],
                     key=lambda n: total_means[n], reverse=True)
    ordered.extend(nonresp)
    cur += len(nonresp)
    boundaries.append(cur)

    tmin, tmax = time_window
    fig, axes = plt.subplots(1, len(conditions), figsize=(3.5 * len(conditions), 10), sharey=True)
    if len(conditions) == 1:
        axes = [axes]

    for i, cond in enumerate(conditions):
        data = pivot_dict[cond].loc[ordered]
        data = data.loc[:, (data.columns >= tmin) & (data.columns <= tmax)]
        ax = axes[i]
        cmap = plt.cm.viridis.copy()
        cmap.set_bad(color='lightgrey')
        sns.heatmap(data, cmap=cmap, vmin=vmin, vmax=vmax,
                    ax=ax, xticklabels=False, yticklabels=False,
                    cbar=(i == len(conditions) - 1),
                    mask=data.isna())
        ax.set_title(cond, fontsize=9)
        ax.set_xlabel("Time (s)")
        if i == 0:
            ax.set_ylabel("Neuron")
        time_vals = data.columns.astype(float).values
        ax.axvline(int(np.argmin(np.abs(time_vals))), color='white', lw=1, ls='--')
        for b in boundaries[:-1]:
            ax.axhline(b, color='white', lw=0.8)

    plt.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"  saved: {save_path}")
    plt.close()
    return sil, neuron_classes


# ─── Companion analyses ───────────────────────────────────────────────────────

def _group_colors(conditions: list) -> dict:
    """Shared color mapping: conditions in order, then 'nonresponsive' as gray."""
    cmap = plt.cm.get_cmap('tab10', len(conditions))
    colors = {c: cmap(i) for i, c in enumerate(conditions)}
    colors['nonresponsive'] = (0.7, 0.7, 0.7, 1.0)
    return colors


def plot_pie_chart(neuron_classes: dict, conditions: list, save_path: Path):
    """Pie chart: proportion of neurons assigned to each condition / nonresponsive."""
    from collections import Counter
    all_groups = conditions + ['nonresponsive']
    color_map = _group_colors(conditions)
    counts = Counter(neuron_classes.values())

    groups  = [g for g in all_groups if counts.get(g, 0) > 0]
    sizes   = [counts[g] for g in groups]
    labels  = [f"{g}\n(n={counts[g]})" for g in groups]
    colors  = [color_map[g] for g in groups]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
           startangle=90, textprops={'fontsize': 9})
    ax.set_title(f"Neuron condition distribution (n={sum(sizes)})", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"  saved: {save_path}")
    plt.close()


def plot_average_curves(pivot_dict: dict, neuron_classes: dict, conditions: list,
                        time_window: tuple, save_path: Path):
    """
    One subplot per condition group (vertically stacked).
    Each subplot: all conditions overlaid as colored mean ± SEM lines.
    Matches reference notebook plot_average_curves() style.
    """
    groups = [c for c in conditions if any(v == c for v in neuron_classes.values())]
    if any(v == 'nonresponsive' for v in neuron_classes.values()):
        groups = groups + ['nonresponsive']

    tmin, tmax = time_window
    cond_colors = _group_colors(conditions)

    fig, axes = plt.subplots(len(groups), 1,
                             figsize=(6, 3 * len(groups)),
                             sharex=True)
    if len(groups) == 1:
        axes = [axes]

    for ax, grp in zip(axes, groups):
        neurons_in_grp = [n for n, cls in neuron_classes.items() if cls == grp]
        for cond in conditions:
            df = pivot_dict[cond].loc[
                [n for n in neurons_in_grp if n in pivot_dict[cond].index]
            ]
            if df.empty:
                continue
            t = df.columns.astype(float)
            mean_tr = df.mean(axis=0)
            sem_tr  = df.sem(axis=0)
            color = cond_colors[cond]
            ax.plot(t, mean_tr, label=cond, color=color, linewidth=1.2)
            ax.fill_between(t, mean_tr - sem_tr, mean_tr + sem_tr,
                            color=color, alpha=0.2)
        ax.axvline(0, color='black', linestyle='--', linewidth=0.8)
        ax.set_ylabel("Z-score")
        ax.set_title(f"{grp}  (n={len(neurons_in_grp)})", fontsize=10)
        ax.set_xlim(tmin, tmax)

    axes[-1].set_xlabel("Time (s)")
    axes[0].legend(loc='upper right', fontsize=8)
    plt.suptitle("Average response curves per group", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"  saved: {save_path}")
    plt.close()


def plot_boxplot_tukey(pivot_dict: dict, neuron_classes: dict, conditions: list,
                      response_window: tuple, save_path: Path):
    """
    Boxplot: x=condition group, hue=condition, y=mean z-score in response window.
    Followed by Tukey HSD pairwise comparison printed per group.
    """
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    all_groups = [c for c in conditions if any(v == c for v in neuron_classes.values())]
    if any(v == 'nonresponsive' for v in neuron_classes.values()):
        all_groups = all_groups + ['nonresponsive']

    rw_min, rw_max = response_window
    color_map = _group_colors(conditions)

    records = []
    for grp in all_groups:
        neurons_in_grp = [n for n, cls in neuron_classes.items() if cls == grp]
        for cond in conditions:
            df = pivot_dict[cond]
            valid = [n for n in neurons_in_grp if n in df.index]
            if not valid:
                continue
            win_cols = df.columns[(df.columns >= rw_min) & (df.columns <= rw_max)]
            avg = df.loc[valid, win_cols].mean(axis=1)
            for neuron, val in avg.items():
                records.append({'Group': grp, 'Condition': cond,
                                'Neuron': neuron, 'MeanActivity': val})

    plot_df = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(max(10, len(all_groups) * 1.8), 5))
    sns.boxplot(data=plot_df, x='Group', y='MeanActivity', hue='Condition',
                order=all_groups, palette={c: color_map[c] for c in conditions},
                ax=ax, linewidth=0.8, fliersize=2)
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.7)
    ax.set_xlabel("Condition group")
    ax.set_ylabel("Mean z-score (response window)")
    ax.set_title(f"Activity per group × condition  (resp win {rw_min}–{rw_max}s)")
    ax.legend(title='Condition', bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"  saved: {save_path}")
    plt.close()

    # Tukey HSD per group
    tukey_path = save_path.with_suffix('.txt')
    with open(tukey_path, 'w') as f:
        for grp in all_groups:
            sub = plot_df[plot_df['Group'] == grp]
            if sub['Condition'].nunique() <= 1:
                f.write(f"\n=== {grp}: only one condition, skipping ===\n")
                continue
            tukey = pairwise_tukeyhsd(endog=sub['MeanActivity'],
                                      groups=sub['Condition'], alpha=0.05)
            f.write(f"\n=== Tukey HSD: {grp} (n={len(sub['Neuron'].unique())}) ===\n")
            f.write(str(tukey.summary()) + '\n')
    print(f"  saved: {tukey_path}")


def plot_curve_grid(pivot_dict: dict, neuron_classes: dict, conditions: list,
                    time_window: tuple, save_path: Path):
    """
    Grid: rows=condition groups, cols=conditions.
    Each cell: mean ± SEM response curve, color from viridis scaled by mean amplitude.
    Clean minimal style (no spines/ticks). Matches plot_cluster_condition_grid2.
    """
    import matplotlib as mpl

    all_groups = [c for c in conditions if any(v == c for v in neuron_classes.values())]
    if any(v == 'nonresponsive' for v in neuron_classes.values()):
        all_groups = all_groups + ['nonresponsive']

    tmin, tmax = time_window
    norm = mpl.colors.Normalize(vmin=0, vmax=2)
    cmap_v = plt.cm.viridis

    # unified y limits
    ymins, ymaxs = [], []
    for grp in all_groups:
        neurons = [n for n, cls in neuron_classes.items() if cls == grp]
        for cond in conditions:
            df = pivot_dict[cond].loc[[n for n in neurons if n in pivot_dict[cond].index]]
            if not df.empty:
                m = df.mean(axis=0)
                ymins.append(float(m.min()))
                ymaxs.append(float(m.max()))
    ylim = (min(ymins) - 0.05, max(ymaxs) + 0.05) if ymins else (-1, 3)

    n_rows, n_cols = len(all_groups), len(conditions)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.5 * n_cols, 1.8 * n_rows),
                             sharex=True, sharey=True)
    if n_rows == 1:
        axes = [axes]
    if n_cols == 1:
        axes = [[ax] for ax in axes]

    sample_t = pivot_dict[conditions[0]].columns.astype(float)
    t_mask = (sample_t >= tmin) & (sample_t <= tmax)
    timepoints = sample_t[t_mask]

    for i, grp in enumerate(all_groups):
        neurons = [n for n, cls in neuron_classes.items() if cls == grp]
        for j, cond in enumerate(conditions):
            ax = axes[i][j]
            df = pivot_dict[cond].loc[[n for n in neurons if n in pivot_dict[cond].index], :]
            df = df.loc[:, t_mask]
            if df.empty:
                ax.set_visible(False)
                continue
            # Per-mouse average: each mouse contributes equally regardless of neuron count.
            # Prevents large-N mice with few trials from dominating the group mean.
            mouse_ids = sorted(set(n.split('_')[0] for n in df.index))
            mouse_curves = []
            for mid in mouse_ids:
                rows = df.loc[[n for n in df.index if n.split('_')[0] == mid]]
                if not rows.empty:
                    mouse_curves.append(rows.mean(axis=0))
            if not mouse_curves:
                ax.set_visible(False)
                continue
            stacked = pd.concat(mouse_curves, axis=1)
            mean_curve = stacked.mean(axis=1)
            sem_curve  = stacked.sem(axis=1).fillna(0.0)
            color = cmap_v(norm(float(mean_curve.mean())))
            ax.plot(timepoints, mean_curve.values, color=color, linewidth=1.2)
            ax.fill_between(timepoints, mean_curve - sem_curve, mean_curve + sem_curve,
                            color=color, alpha=0.4)
            ax.axvline(0, linestyle='--', color='gray', linewidth=0.7)
            ax.set_ylim(ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(cond, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{grp}\n(n={len(neurons)})", fontsize=8)

    plt.suptitle("Group × Condition avg response", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"  saved: {save_path}")
    plt.close()


def plot_grouped_bar(pivot_dict: dict, neuron_classes: dict, conditions: list,
                     response_window: tuple, save_path: Path):
    """
    Bar + strip plot: x=condition group, hue=condition, y=mean z-score in response window.
    Barplot shows mean ± SEM; stripplot overlays individual neurons.
    Also saves a CSV of per-neuron values.
    """
    rw_min, rw_max = response_window
    color_map = _group_colors(conditions)

    all_groups = [c for c in conditions if any(v == c for v in neuron_classes.values())]
    if any(v == 'nonresponsive' for v in neuron_classes.values()):
        all_groups = all_groups + ['nonresponsive']

    records = []
    for cond in conditions:
        df = pivot_dict[cond]
        win_cols = df.columns[(df.columns >= rw_min) & (df.columns <= rw_max)]
        for neuron, grp in neuron_classes.items():
            if neuron not in df.index:
                continue
            records.append({
                'DominantType': grp,
                'Condition': cond,
                'Neuron': neuron,
                'ZScore': float(df.loc[neuron, win_cols].mean()),
            })

    df_plot = pd.DataFrame(records)
    palette_colors = [color_map[c] for c in conditions]

    fig, ax = plt.subplots(figsize=(max(10, len(all_groups) * 1.6), 5))
    sns.barplot(data=df_plot, x='DominantType', y='ZScore', hue='Condition',
                order=all_groups, hue_order=conditions,
                palette=palette_colors, errorbar='se',
                err_kws={'linewidth': 1.5}, capsize=0.12, ax=ax)
    sns.stripplot(data=df_plot, x='DominantType', y='ZScore', hue='Condition',
                  order=all_groups, hue_order=conditions,
                  dodge=True, marker='o', palette='dark:black',
                  alpha=0.35, size=3, ax=ax)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:len(conditions)], labels[:len(conditions)],
              title='Condition', bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)
    ax.axhline(0, linestyle='--', color='gray', linewidth=0.8)
    ax.set_ylabel("Mean Z-score (response window)")
    ax.set_xlabel("Condition group")
    ax.set_title(f"Mean activity per group × condition  (resp win {rw_min}–{rw_max}s)")
    ax.grid(False)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_linewidth(0.5)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"  saved: {save_path}")
    plt.close()

    csv_path = save_path.with_suffix('.csv')
    df_plot.to_csv(csv_path, index=False)
    print(f"  saved: {csv_path}")


def plot_pca_manifold(pivot_dict: dict, shared_keys: list, neuron_classes: dict,
                      conditions: list, time_window: tuple, save_path: Path):
    """
    Nature-style 3D neural population manifold.
    Dots along trajectory colored by condition; pure white background, no panes/grid.
    Time window fixed to -0.5–2s. Dot at t=0 is larger.
    """
    from sklearn.decomposition import PCA as _PCA
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    tmin, tmax = -0.5, 2.0
    color_map = _group_colors(conditions)

    sample_cols = pivot_dict[conditions[0]].columns
    t_mask = (sample_cols >= tmin) & (sample_cols <= tmax)
    timepoints = sample_cols[t_mask].values

    # Only use responsive neurons for PCA
    resp_keys = [n for n in shared_keys if neuron_classes.get(n) != 'nonresponsive']

    traj = {}
    for cond in conditions:
        df = pivot_dict[cond].loc[resp_keys, t_mask]
        traj[cond] = df.fillna(0).values.T  # T × N

    X_all = np.vstack(list(traj.values()))
    pca = _PCA(n_components=3)
    pca.fit(X_all)
    var_exp = pca.explained_variance_ratio_ * 100
    coords_all = {cond: pca.transform(traj[cond]) for cond in conditions}

    zero_idx = int(np.argmin(np.abs(timepoints)))

    fig = plt.figure(figsize=(8, 7), facecolor='white')
    ax = fig.add_subplot(111, projection='3d', facecolor='white')

    # Remove pane fill and edges
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor('none')

    # Remove grid and axis lines
    ax.grid(False)
    ax.set_axis_off()

    for cond in conditions:
        c = coords_all[cond]
        color = color_map[cond]
        T = len(timepoints)

        # Dots sized by time position (small → large)
        sizes = np.linspace(6, 22, T)
        sizes[zero_idx] = 80  # large dot at stim onset

        ax.scatter(c[:, 0], c[:, 1], c[:, 2],
                   c=[color] * T, s=sizes, alpha=0.85,
                   edgecolors='none', zorder=3, label=cond)

        # Thin connecting line
        ax.plot(c[:, 0], c[:, 1], c[:, 2],
                color=color, lw=0.8, alpha=0.4, zorder=2)

        # Large dot at t=0, black outline
        ax.scatter(*c[zero_idx], color=color, s=90,
                   edgecolors='black', linewidths=0.8, zorder=5)

    # Minimal axis labels only
    ax.text2D(0.5, -0.02, f'PC1 ({var_exp[0]:.1f}%)', transform=ax.transAxes,
              ha='center', fontsize=8, color='#444')
    ax.text2D(-0.04, 0.5, f'PC2 ({var_exp[1]:.1f}%)', transform=ax.transAxes,
              ha='center', fontsize=8, color='#444', rotation=90)

    leg = ax.legend(fontsize=7, frameon=False, loc='upper left',
                    bbox_to_anchor=(0.0, 1.0), markerscale=1.4)

    ax.set_title(f'Neural manifold  ●= stim onset', fontsize=9, pad=4, color='#333')
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=200, facecolor='white')
    print(f"  saved: {save_path}")
    plt.close()


def plot_dpca_manifold(pivot_dict: dict, shared_keys: list, neuron_classes: dict,
                       conditions: list, time_window: tuple, save_path: Path,
                       elev: float = 20, azim: float = -60):
    """
    dPCA neural manifold: Nature-style 3D plot of condition-specific trajectories.
    Uses Z['s'] (condition marginalization) dPC1-2-3.
    Pure white background, no grid/panes, ink-dot style.
    """
    from dPCA import dPCA as dPCA_lib
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    tmin, tmax = time_window
    color_map = _group_colors(conditions)

    sample_cols = pivot_dict[conditions[0]].columns
    t_mask = (sample_cols >= tmin) & (sample_cols <= tmax)
    timepoints = sample_cols[t_mask].values
    T, S = len(timepoints), len(conditions)

    resp_keys = [n for n in shared_keys if neuron_classes.get(n) != 'nonresponsive']
    N = len(resp_keys)

    data = np.zeros((N, S, T))
    for si, cond in enumerate(conditions):
        data[:, si, :] = pivot_dict[cond].loc[resp_keys, t_mask].fillna(0).values

    from sklearn.decomposition import PCA as _PCA

    dpca = dPCA_lib.dPCA(labels='st', n_components=3, regularizer=1e-3)
    Z = dpca.fit_transform(data)

    var = dpca.explained_variance_ratio_
    s_var = [round(v * 100, 1) for v in var.get('s', [0, 0, 0])]

    # Z['s'] shape: (3, S, T) — condition marginalization
    Zs = Z['s']  # 3 × 6 × T

    # PCA PC3 on stacked data for third axis
    X_all = np.vstack([data[:, si, :].T for si in range(S)])  # (S*T) × N
    pca3 = _PCA(n_components=3)
    pca3.fit(X_all)
    pca_var = pca3.explained_variance_ratio_ * 100

    # Per-condition PC3 trajectory
    pc3_traj = {}
    for si, cond in enumerate(conditions):
        coords = pca3.transform(data[:, si, :].T)  # T × 3
        pc3_traj[cond] = coords[:, 2]  # PC3 only

    zero_idx = int(np.argmin(np.abs(timepoints)))
    # baseline: -1 to -0.5s; fall back to all pre-stim if not available
    pre_mask = (timepoints >= -1.0) & (timepoints < -0.5)
    if pre_mask.sum() == 0:
        pre_mask = timepoints < 0

    fig = plt.figure(figsize=(8, 7), facecolor='white')
    ax = fig.add_subplot(111, projection='3d', facecolor='white')

    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor('none')
    ax.grid(False)
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)

    for si, cond in enumerate(conditions):
        x = Zs[0, si, :] - Zs[0, si, pre_mask].mean()  # dPC1-s, baseline-corrected
        y = Zs[1, si, :] - Zs[1, si, pre_mask].mean()  # dPC2-s, baseline-corrected
        z = pc3_traj[cond] - pc3_traj[cond][pre_mask].mean()  # PC3, baseline-corrected
        color = color_map[cond]

        # Ink-wash brush stroke: upsample + layered lines (wide+faint → thin+opaque)
        from scipy.interpolate import interp1d as _interp1d
        t_idx = np.arange(T)
        t_fine = np.linspace(0, T - 1, T * 6)
        xi = _interp1d(t_idx, x, kind='cubic')(t_fine)
        yi = _interp1d(t_idx, y, kind='cubic')(t_fine)
        zi = _interp1d(t_idx, z, kind='cubic')(t_fine)
        n_fine = len(t_fine)
        time_norm = np.linspace(0, 1, n_fine)

        # Draw segments with time-gradient alpha
        layers = [(5, 0.06), (1.8, 0.70)]
        for lw_l, base_alpha in layers:
            for i in range(n_fine - 1):
                seg_alpha = base_alpha * (0.4 + 0.6 * time_norm[i])
                ax.plot(xi[i:i+2], yi[i:i+2], zi[i:i+2],
                        color=color, lw=lw_l, alpha=seg_alpha,
                        solid_capstyle='round', solid_joinstyle='round')

        ax.plot([], [], [], color=color, lw=3, label=cond)

    ax.text2D(0.5, -0.02,
              f'dPC1-s ({s_var[0]}%)', transform=ax.transAxes,
              ha='center', fontsize=8, color='#444')
    ax.text2D(-0.04, 0.5,
              f'dPC2-s ({s_var[1]}%)', transform=ax.transAxes,
              ha='center', fontsize=8, color='#444', rotation=90)
    ax.set_zlabel(f'PC3 ({pca_var[2]:.1f}%)', fontsize=7, labelpad=2)

    ax.legend(fontsize=7, frameon=False, loc='upper left',
              bbox_to_anchor=(0.0, 1.0), markerscale=1.4)
    ax.set_title(f'dPC1-s / dPC2-s / PCA-PC3  (responsive n={N})',
                 fontsize=9, pad=4, color='#333')
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=200, facecolor='white')
    print(f"  saved: {save_path}")
    plt.close()


def plot_pearson_correlation(pivot_dict: dict, shared_keys: list, conditions: list,
                              response_window: tuple, save_path: Path):
    """
    Pearson correlation matrix between conditions based on population response vectors.
    """
    rw_min, rw_max = response_window
    vecs = {}
    for cond in conditions:
        df = pivot_dict[cond]
        win_cols = df.columns[(df.columns >= rw_min) & (df.columns <= rw_max)]
        vecs[cond] = df.loc[shared_keys, win_cols].mean(axis=1)
    vec_df = pd.DataFrame(vecs, index=shared_keys)
    corr = vec_df.corr(method='pearson')

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, ax=ax, annot=True, fmt='.2f',
                cmap='RdYlBu_r', vmin=-1, vmax=1,
                square=True, linewidths=0.5,
                cbar_kws={'label': 'Pearson r', 'shrink': 0.8})
    ax.set_title('Population correlation across conditions', fontsize=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right', fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"  saved: {save_path}")
    plt.close()


# ─── Main ─────────────────────────────────────────────────────────────────────

def _cached_match_df(cricket_food_ext: float) -> pd.DataFrame:
    import pickle
    cache_path = CACHE_DIR / f"match_df_ext{cricket_food_ext}.pkl"
    if cache_path.exists():
        print("  [cache] match_df loaded from disk")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    match_df = build_match_df_7cond(ALL_MICE, cricket_food_ext=cricket_food_ext)
    with open(cache_path, 'wb') as f:
        pickle.dump(match_df, f)
    return match_df


def _cached_traces(match_df: pd.DataFrame, conditions: list, time_window: tuple):
    import pickle, config as _cfg
    pre, post = time_window
    mc = _cfg.MIN_CONDITIONS
    cache_path = CACHE_DIR / f"traces_pre{pre}_post{post}_mc{mc}.pkl"
    if cache_path.exists():
        print(f"  [cache] traces {time_window} mc={mc} loaded from disk")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    pivot_dict, shared_keys = build_trace_matrix(match_df, conditions, time_window)
    with open(cache_path, 'wb') as f:
        pickle.dump((pivot_dict, shared_keys), f)
    return pivot_dict, shared_keys


def _fmt_time_for_name(value: float) -> str:
    text = f"{float(value):g}"
    return text.replace('-', 'm').replace('.', 'p')


def run_pipeline(cricket_food_ext: float, out_subdir: str, require_cell: str = None,
                 time_pre: float = None, time_post: float = None,
                 mice_subset: list = None,
                 priority_cond: str = None, priority_auc_thresh: float = None):
    """
    require_cell:       keep only neurons where that column is not NaN.
    mice_subset:        if set, restrict analysis to these mouse IDs (e.g. OLD_MICE).
    priority_cond:      if set (e.g. 'hardsilicone'), neurons with AUC >= priority_auc_thresh
                        in that condition are assigned to it, regardless of other conditions.
    priority_auc_thresh: minimum AUC for priority_cond to take effect (e.g. 0.7).
    """
    out = OUT_DIR / out_subdir
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== cricket/food ext={cricket_food_ext}px require={require_cell} → {out_subdir} ===")

    print("\n[0/3] Setting up new mice data")
    setup_new_mice()
    setup_new_cricket()

    print("\n[1/3] Registration")
    match_df = _cached_match_df(cricket_food_ext)
    if mice_subset is not None:
        match_df = match_df[match_df['mouse_id'].astype(str).isin([str(m) for m in mice_subset])].reset_index(drop=True)
        print(f"  Filtered to mice {mice_subset}: {len(match_df)} neurons")
    if require_cell:
        match_df = match_df[match_df[require_cell].notna()].reset_index(drop=True)
        print(f"  Filtered to neurons with {require_cell}: {len(match_df)}")
    match_df.to_csv(out / "match_df_iou.csv", index=False)
    print(f"Total matched neurons: {len(match_df)}")

    # QC summary
    summary = match_df.groupby('mouse_id').agg(
        total=('hard_cell', 'count'),
        cricket=('cricket_cell', lambda x: x.notna().sum()),
        food=('food_cell', lambda x: x.notna().sum()),
    )
    summary.to_csv(out / "match_summary.csv")
    print(summary.to_string())

    conditions = ["hardsilicone", "softwood", "sponge", "styrofoam", "cricket", "food"]

    print("\n[2/3] Traces + window scan")
    results = []
    scan_pre_list = [time_pre] if time_pre is not None else SCAN_PRE
    scan_post_list = [time_post] if time_post is not None else SCAN_POST
    for pre in scan_pre_list:
        for post in scan_post_list:
            tw = (pre, post)
            pivot_dict, shared_keys = _cached_traces(match_df, conditions, tw)
            if len(shared_keys) < N_CLUSTERS + 1:
                continue
            for rw in SCAN_RESP_WIN:
                sil, _ = score_and_plot(pivot_dict, shared_keys, conditions, tw, rw,
                                        priority_cond=priority_cond, priority_auc_thresh=priority_auc_thresh)
                if sil is not None:
                    results.append({'time_pre': pre, 'time_post': post,
                                    'resp_win_start': rw[0], 'resp_win_end': rw[1],
                                    'n_neurons': len(shared_keys), 'silhouette': round(sil, 4)})

    if not results:
        print("No valid windows.")
        return

    scan_df = pd.DataFrame(results).sort_values('silhouette', ascending=False)
    scan_df.to_csv(out / "window_scan_results.csv", index=False)
    print(scan_df.to_string(index=False))

    print("\n[3/3] Top-3 heatmaps")
    for rank, (_, row) in enumerate(scan_df.head(3).iterrows(), start=1):
        tw = (row['time_pre'], row['time_post'])
        rw = (row['resp_win_start'], row['resp_win_end'])
        pivot_dict, shared_keys = _cached_traces(match_df, conditions, tw)
        if len(shared_keys) < N_CLUSTERS + 1:
            continue
        title = (f"ext={cricket_food_ext}px | Rank{rank} pre={int(tw[0])}s post={int(tw[1])}s "
                 f"resp=({rw[0]},{rw[1]}) sil={row['silhouette']:.3f} n={row['n_neurons']}")
        pre_tag = _fmt_time_for_name(tw[0])
        post_tag = _fmt_time_for_name(tw[1])
        save_path = out / f"heatmap_rank{rank}_pre{pre_tag}_post{post_tag}.pdf"
        _, neuron_classes = score_and_plot(pivot_dict, shared_keys, conditions, tw, rw,
                                           title=title, save_path=save_path,
                                           priority_cond=priority_cond, priority_auc_thresh=priority_auc_thresh)
        if rank == 1 and neuron_classes:
            plot_pie_chart(neuron_classes, conditions,
                           out / f"pie_rank1_pre{pre_tag}_post{post_tag}.pdf")
            plot_average_curves(pivot_dict, neuron_classes, conditions, tw,
                                out / f"curves_rank1_pre{pre_tag}_post{post_tag}.pdf")
            plot_boxplot_tukey(pivot_dict, neuron_classes, conditions, rw,
                               out / f"boxplot_rank1_pre{pre_tag}_post{post_tag}.pdf")
            plot_curve_grid(pivot_dict, neuron_classes, conditions, tw,
                            out / f"curvegrid_rank1_pre{pre_tag}_post{post_tag}.pdf")
            plot_grouped_bar(pivot_dict, neuron_classes, conditions, rw,
                             out / f"groupedbar_rank1_pre{pre_tag}_post{post_tag}.pdf")
            plot_pca_manifold(pivot_dict, shared_keys, neuron_classes, conditions, tw,
                              out / f"pca_rank1_pre{pre_tag}_post{post_tag}.pdf")
            try:
                plot_dpca_manifold(pivot_dict, shared_keys, neuron_classes, conditions, tw,
                                   out / f"dpca_rank1_pre{pre_tag}_post{post_tag}.pdf")
            except ModuleNotFoundError as exc:
                if exc.name != 'dPCA':
                    raise
                print("  [skip] dPCA plot requires the optional 'dPCA' package")
            plot_pearson_correlation(pivot_dict, shared_keys, conditions, rw,
                                     out / f"pearson_rank1_pre{pre_tag}_post{post_tag}.pdf")

    print(f"Done → {out}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--compare', action='store_true',
                        help='Run both ext=70 and ext=80 for comparison')
    parser.add_argument('--ext', type=float, default=80.0,
                        help='cricket/food dist_extended (default 80)')
    parser.add_argument('--tag', type=str, default='',
                        help='output subdirectory tag (default: use OUT_DIR directly)')
    parser.add_argument('--time-pre', type=float, default=None,
                        help='Override scan pre-window in seconds')
    parser.add_argument('--time-post', type=float, default=None,
                        help='Override scan post-window in seconds')
    parser.add_argument('--old-only', action='store_true',
                        help='Restrict to old mice only (exclude 147/226/228)')
    parser.add_argument('--priority-cond', type=str, default=None,
                        help='Priority condition (e.g. hardsilicone) for neuron assignment')
    parser.add_argument('--priority-auc-thresh', type=float, default=None,
                        help='Minimum AUC threshold for priority_cond (e.g. 0.7)')
    args = parser.parse_args()

    mice_subset = OLD_MICE if args.old_only else None

    if args.compare:
        run_pipeline(cricket_food_ext=70.0, out_subdir='compare_ext70')
        run_pipeline(cricket_food_ext=80.0, out_subdir='compare_ext80')
        run_pipeline(cricket_food_ext=100.0, out_subdir='compare_ext100')
    elif args.tag == 'cricket_only':
        run_pipeline(cricket_food_ext=args.ext, out_subdir='cricket_only', require_cell='cricket_cell')
    elif args.tag == 'food_only':
        run_pipeline(cricket_food_ext=args.ext, out_subdir='food_only', require_cell='food_cell',
                     time_pre=args.time_pre, time_post=args.time_post)
    else:
        out_subdir = args.tag if args.tag else 'current'
        run_pipeline(cricket_food_ext=args.ext, out_subdir=out_subdir,
                     time_pre=args.time_pre, time_post=args.time_post,
                     mice_subset=mice_subset,
                     priority_cond=args.priority_cond, priority_auc_thresh=args.priority_auc_thresh)


if __name__ == "__main__":
    main()
