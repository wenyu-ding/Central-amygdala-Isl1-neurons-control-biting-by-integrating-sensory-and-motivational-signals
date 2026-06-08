"""Build traces cache with pre=4s, post=2s for PC1 timecourse -4..2 plot."""
import sys
sys.path.insert(0, r"D:\neurons\figure2_7cond")
import analyze

CONDITIONS = ["hardsilicone", "softwood", "cricket", "sponge", "styrofoam", "food"]
TW = (-4, 2)

print("Building match_df...")
match_df = analyze._cached_match_df(cricket_food_ext=80.0)
print(f"match_df: {len(match_df)} rows")

print(f"Building traces cache for window {TW}...")
pivot_dict, shared_keys = analyze._cached_traces(match_df, CONDITIONS, TW)
print(f"Done. shared_keys: {len(shared_keys)}")
print(f"Time columns range: {pivot_dict[CONDITIONS[0]].columns.astype(float).min():.1f} .. {pivot_dict[CONDITIONS[0]].columns.astype(float).max():.1f}")
