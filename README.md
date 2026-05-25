# Figure 1 analysis notebooks

This repository contains selected analysis notebooks and compact exported data tables for the Figure 1 calcium-imaging / behavior analyses.

## Contents

- `notebooks/figure1_wenyu_new_1_visual_group_heatmap_final_fixed_prebite.ipynb`
  - Multi-material heatmap and population-average plotting workflow.
- `notebooks/for_new_figure1_HIJ_step1_May9_anticipatory_prebite_added.ipynb`
  - Peri-event and pre-bite activity analysis workflow.
- `notebooks/linguinine_individual_file_choose_bouts_separate_behavior_KEEP_CHEWING.ipynb`
  - Linguinine single-file/bout plotting workflow that keeps biting and chewing annotations.
- `data/`
  - Exported event-aligned activity CSV files for linguinine, silicon, and styrofoam.
- `figures/`
  - Selected exported population heatmap figures.

## Data note

The notebooks were copied from the working analysis folder and outputs were cleared for easier review in GitHub. Absolute local paths in the copied notebooks were replaced with relative placeholder paths where possible.

The full raw per-condition CSV folders are not included here. To rerun the notebooks from raw data, place the source CSV folders under `data/final/` or update the `CONDITION_DIRS` dictionary near the top of each notebook.

## Environment

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

The notebooks were developed with Python, pandas, NumPy, matplotlib, seaborn, and SciPy.
