#!/usr/bin/env python
"""
Execute dpca_neurmanifold_interactive.ipynb cells in sequence with a shared namespace.
"""
import json
import os
import traceback
from pathlib import Path


os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CODEX_NOTEBOOK_HEADLESS", "1")

notebook_path = Path(__file__).with_name("dpca_neurmanifold_interactive.ipynb")
with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

print(f"Running {notebook_path.name}...\n")
print("=" * 70)

exec_globals = {
    "__name__": "__main__",
    "__file__": str(notebook_path),
}

cell_count = 0
code_count = 0
error_count = 0

for cell in nb["cells"]:
    cell_count += 1
    if cell["cell_type"] != "code":
        continue

    code = "".join(cell["source"])
    if not code.strip():
        continue

    code_count += 1
    print(f"\n[Code Cell {code_count}] Executing...")
    print("-" * 70)
    first_line = code.split("\n")[0]
    print(f"  {first_line[:70]}")

    try:
        exec(code, exec_globals)
        if "plt" in exec_globals:
            exec_globals["plt"].show = lambda *args, **kwargs: None
        print("  Success")
    except Exception as e:
        error_count += 1
        print(f"  ERROR {type(e).__name__}: {str(e)[:100]}")
        traceback.print_exc()

print("\n" + "=" * 70)
print(f"Execution completed: {code_count} code cells executed")
print(f"Errors: {error_count}")
print(f"\nProcessed {cell_count} total cells")
print("\nExpected output files:")
print(f"  - {notebook_path.with_name('dpca_manifold_3d_interactive.html')}")
print(f"  - {notebook_path.with_name('dpca_variance_interactive.png')}")
