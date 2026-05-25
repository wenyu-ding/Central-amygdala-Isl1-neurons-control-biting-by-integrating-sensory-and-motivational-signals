# Central amygdala Isl1 neurons control biting by integrating sensory and motivational signals

This repository contains analysis notebooks, processed data tables, and generated figure outputs for Figure 1 analyses in the study **Central amygdala Isl1 neurons control biting by integrating sensory and motivational signals**.

The uploaded branch focuses on publication-ready Figure 1 analysis code and outputs. The linguinine condition was removed from this version.

## Repository Layout

- `notebooks/code for final figures/`
  - `Figure1_multi_material_heatmap_population_prebite.ipynb`
    - Builds multi-material peri-event heatmaps, population-average traces, and all-condition pre-bite summary plots.
  - `figure1_states_comparation.ipynb`
    - Compares neuronal activity during biting and matched non-biting periods.
- `notebooks/code for preprocess/`
  - Preprocessing notebooks and helper code used to prepare TTL, behavior, calcium trace, and merged data tables.
- `data/final/`
  - Processed per-condition CSV files used by the final figure notebooks.
  - Included conditions: `styrofoam`, `softwood`, `sponge`, `food`, `cricket`, and `silicon`.
- `figures/`
  - Regenerated figure outputs from the final figure notebooks.
  - Includes per-condition heatmaps/line plots, population heatmap summaries, pre-bite all-condition statistics, and biting vs non-biting comparison output.

## Main Outputs

- `figures/multi_material_heatmap_population_average.png`
- `figures/heatmap_lineplot_2p3cm/`
- `figures/peri_event_lineplot_6cm/`
- `figures/output_prebite_anticipatory_all_conditions/`
- `figures/figure1_states_comparation_biting_vs_non_biting_3cm_300dpi.png`

## Environment

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

The notebooks use Python with NumPy, pandas, matplotlib, seaborn, SciPy, and Jupyter.

## Reproducing Figures

Run notebooks from the repository root so relative paths resolve correctly:

```bash
jupyter notebook
```

Then execute:

1. `notebooks/code for final figures/Figure1_multi_material_heatmap_population_prebite.ipynb`
2. `notebooks/code for final figures/figure1_states_comparation.ipynb`

Generated outputs are written to `figures/`.

## Data Note

The CSV files in `data/final/` are processed analysis inputs. Raw acquisition files are not included in this repository.
