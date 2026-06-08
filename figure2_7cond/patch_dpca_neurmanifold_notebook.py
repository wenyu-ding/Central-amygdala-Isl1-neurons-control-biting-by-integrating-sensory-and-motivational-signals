#!/usr/bin/env python
import json
from pathlib import Path


NOTEBOOK_PATH = Path(r"D:\neurons\figure2_7cond\dpca_neurmanifold.ipynb")


def get_source(cell):
    return "".join(cell["source"])


def set_source(cell, text):
    cell["source"] = text.splitlines(keepends=True)


def main():
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    old_install = """# Install dPCA and dependencies using pip
import subprocess
import sys

print("Installing dPCA and dependencies...")
try:
    # Install numexpr first (dPCA dependency)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "numexpr", "-q"])
    print("✓ numexpr installed")
except Exception as e:
    print(f"⚠ numexpr install failed: {e}")

try:
    import dPCA
    print("✓ dPCA already installed")
except ImportError:
    print("Installing dPCA from PyPI...")
    try:
        # Try pip install first (easiest)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "dPCA", "-q"])
        print("✓ dPCA installed successfully via pip")
    except Exception as e:
        print(f"⚠ pip install failed: {e}")
        print("Trying GitHub install...")
        try:
            # Fallback to GitHub if pip fails
            subprocess.check_call([sys.executable, "-m", "pip", "install", 
                                   "git+https://github.com/machenslab/dPCA.git", "-q"])
            print("✓ dPCA installed successfully from GitHub")
        except Exception as e2:
            print(f"❌ GitHub install also failed: {e2}")
            print("⚠ dPCA may not be available - will try to continue with fallback")
            import warnings
            warnings.warn("dPCA could not be installed. Please install manually: pip install dPCA")
"""

    new_install = """# Ensure dPCA is available in the current environment
import importlib.util
import subprocess
import sys

print("Checking dPCA dependencies...")

if importlib.util.find_spec("numexpr") is None:
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "numexpr", "-q"])
        print("✓ numexpr installed")
    except Exception as e:
        print(f"⚠ numexpr install failed: {e}")
else:
    print("✓ numexpr already installed")

if importlib.util.find_spec("dPCA") is None:
    print("Installing dPCA from PyPI...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "dPCA", "-q"])
        print("✓ dPCA installed successfully via pip")
    except Exception as e:
        raise RuntimeError(
            "dPCA is not available in this environment and automatic installation failed."
        ) from e
else:
    print("✓ dPCA already installed")
"""

    old_cache = """# Path to outputs
output_dir = Path(r"D:\\neurons\\figure2_7cond\\outputs\\hardsilicone_priority_ext1_2")
cache_dir = Path(r"D:\\neurons\\figure2_7cond\\cache")

print(f"Cache directory: {cache_dir}")
print(f"Cache exists: {cache_dir.exists()}")

# List available cache files
if cache_dir.exists():
    cache_files = list(cache_dir.glob("*.pkl"))
    print(f"\\nAvailable cache files ({len(cache_files)}):")
    for f in sorted(cache_files)[:10]:  # Show first 10
        print(f"  - {f.name}")
    if len(cache_files) > 10:
        print(f"  ... and {len(cache_files)-10} more")
else:
    print("⚠ Cache directory does not exist!")

# Load pickle data (traces and neuron classes)
import pickle

# Try different cache file patterns
possible_files = [
    cache_dir / "pivot_dict_-1_2_mc6.pkl",
    cache_dir / "pivot_dict_-1_2_mc5.pkl",
    cache_dir / "pivot_dict.pkl",
]

cache_file = None
for f in possible_files:
    if f.exists():
        cache_file = f
        print(f"\\n✓ Found cache file: {cache_file.name}")
        break

if cache_file is None:
    print(f"\\n❌ No matching cache file found!")
    print(f"Searched for:")
    for f in possible_files:
        print(f"  - {f.name}")
    print("\\nPlease run analyze.py first to generate cache files.")
else:
    with open(cache_file, 'rb') as f:
        pivot_dict, shared_keys = pickle.load(f)
    print(f"✓ Loaded {len(shared_keys)} neurons")
    print(f"  Conditions: {list(pivot_dict.keys())}")
    print(f"  Shape per condition: {pivot_dict[list(pivot_dict.keys())[0]].shape}")
    print(f"  Data type: {type(pivot_dict)}")
    print(f"  Memory: ~{sum(v.memory_usage(deep=True).sum() for v in pivot_dict.values()) / 1e6:.1f} MB")
"""

    new_cache = """# Path to outputs
output_dir = Path(r"D:\\neurons\\figure2_7cond\\outputs\\hardsilicone_priority_ext1_2")
cache_dir = Path(r"D:\\neurons\\figure2_7cond\\cache")

print(f"Cache directory: {cache_dir}")
print(f"Cache exists: {cache_dir.exists()}")

# List available cache files
if cache_dir.exists():
    cache_files = list(cache_dir.glob("*.pkl"))
    print(f"\\nAvailable cache files ({len(cache_files)}):")
    for f in sorted(cache_files)[:10]:
        print(f"  - {f.name}")
    if len(cache_files) > 10:
        print(f"  ... and {len(cache_files)-10} more")
else:
    raise FileNotFoundError(f"Cache directory does not exist: {cache_dir}")

import pickle

possible_files = [
    cache_dir / "traces_pre-1_post2_mc6.pkl",
    cache_dir / "traces_pre-1.0_post2.0_mc6.pkl",
    cache_dir / "pivot_dict_-1_2_mc6.pkl",
    cache_dir / "pivot_dict_-1_2_mc5.pkl",
    cache_dir / "pivot_dict.pkl",
]

cache_file = next((f for f in possible_files if f.exists()), None)
if cache_file is None:
    cache_file = next(iter(sorted(cache_dir.glob("traces_pre*_post*_mc*.pkl"))), None)

if cache_file is None:
    searched = "\\n".join(f"  - {f.name}" for f in possible_files)
    raise FileNotFoundError(
        "No compatible cache file found in the cache directory.\\nSearched for:\\n"
        f"{searched}"
    )

print(f"\\n✓ Found cache file: {cache_file.name}")

with open(cache_file, "rb") as f:
    loaded = pickle.load(f)

if not (isinstance(loaded, tuple) and len(loaded) == 2):
    raise ValueError(f"Unexpected cache payload in {cache_file.name}: {type(loaded)}")

pivot_dict, shared_keys = loaded
print(f"✓ Loaded {len(shared_keys)} neurons")
print(f"  Conditions: {list(pivot_dict.keys())}")
print(f"  Shape per condition: {pivot_dict[list(pivot_dict.keys())[0]].shape}")
print(f"  Data type: {type(pivot_dict)}")
print(f"  Memory: ~{sum(v.memory_usage(deep=True).sum() for v in pivot_dict.values()) / 1e6:.1f} MB")
"""

    replaced_install = False
    replaced_cache = False
    replaced_cmap = False
    for cell in nb["cells"]:
        source = get_source(cell)
        if source.startswith("# Install dPCA and dependencies using pip") or source.startswith(
            "# Ensure dPCA is available in the current environment"
        ):
            set_source(cell, new_install)
            replaced_install = True
        elif source.startswith("# Path to outputs"):
            set_source(cell, new_cache)
            replaced_cache = True
        elif "plt.cm.get_cmap('tab10', len(conditions))" in source:
            set_source(
                cell,
                source.replace(
                    "plt.cm.get_cmap('tab10', len(conditions))",
                    "plt.get_cmap('tab10', len(conditions))",
                ),
            )
            replaced_cmap = True

    if not replaced_install:
        raise RuntimeError("Install cell not found.")
    if not replaced_cache:
        raise RuntimeError("Cache-loading cell not found.")
    if not replaced_cmap and "plt.get_cmap('tab10', len(conditions))" not in NOTEBOOK_PATH.read_text(encoding="utf-8"):
        raise RuntimeError("Color-map cell not found.")

    NOTEBOOK_PATH.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
