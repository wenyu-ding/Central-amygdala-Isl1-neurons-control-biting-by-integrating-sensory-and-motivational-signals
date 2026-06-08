# Central amygdala Isl1 neurons control biting by integrating sensory and motivational signals

Analysis code, processed source data, and generated figure outputs for the study **Central amygdala Isl1 neurons control biting by integrating sensory and motivational signals**.

## Repository Layout

```
notebooks/
  code for preprocess/          # Step 1–6: TTL, behavior, Ca2+ trace preprocessing
  code for final figures/       # Figure 1 and licking-experiment notebooks
figure2_v2/                     # Figure 2 (6-condition material analysis, 6 material types)
  config.py                     # paths and parameters
  analyze.py                    # main analysis pipeline
figure2_7cond/                  # Figure 2 extended (7-condition: materials + cricket + food)
  config.py                     # paths and parameters
  analyze.py                    # main analysis pipeline
  replot_*.py / recolor_*.py    # figure-style replot scripts
  pca_neurmanifold.ipynb         # Figure 2E: PCA neural manifold (3D, interactive)
EMG_3q/                         # Figure 3 hM3Dq (excitatory DREADD) EMG analysis
EMG_4i/                         # Figure 3 hM4Di (inhibitory DREADD) EMG analysis
EMG_saline/                     # Figure 3 saline control EMG analysis
figures/
  figure2/                      # Figure 2 panel outputs
  figure3/                      # Figure 3 panel outputs + source_data/
data/                           # place raw data here (see Data section)
requirements.txt
```

## Environment

```bash
pip install -r requirements.txt
```

Python 3.10+ recommended. Key dependencies: numpy, pandas, matplotlib, seaborn, scipy, scikit-learn, scikit-image, statsmodels, plotly, spikeinterface, jupyter.

## Data

Raw data are not included in this repository. Set the environment variable `NEURONS_DATA_ROOT` to the directory containing the raw data:

```bash
export NEURONS_DATA_ROOT=/path/to/your/data   # Linux/macOS
set NEURONS_DATA_ROOT=C:\path\to\your\data    # Windows
```

If the variable is not set, scripts default to `<repo_root>/data/`.

Expected data layout under `NEURONS_DATA_ROOT`:

```
footprint_material/Traces/      # per-mouse per-condition trace CSV files
7condition/                     # 7-condition footprint data + final_4condition_wide_match.csv
food/                           # food-condition footprint data
raw/cricket_food_new_traces.zip # cricket/food trace archive
raw/new_for_figure2.zip         # new-mice trace archive
```

## Reproducing Figures

### Preprocessing (Steps 1–6)

Run notebooks in `notebooks/code for preprocess/` in order (step1 → step6). Outputs are written to `../../data/processed/` relative to the notebook directory (i.e., `data/processed/` in the repo root).

### Figure 1

```bash
jupyter notebook "notebooks/code for final figures/Figure1_multi_material_heatmap_population_prebite.ipynb"
jupyter notebook "notebooks/code for final figures/figure1_states_comparation.ipynb"
```

### Figure 2 (7-condition material + cricket + food)

```bash
python figure2_7cond/analyze.py
```

Individual replot scripts (`replot_viridis_final.py`, `replot_heatmap_baseline1s.py`, etc.) regenerate specific panels from cached analysis results.

Interactive PCA manifold (Figure 2E):

```bash
jupyter notebook figure2_7cond/pca_neurmanifold.ipynb
```

### Figure 3 EMG panels

EMG trace figures:

```bash
python EMG_3q/generate_waveform_4col_trace.py     # Figure 3B: hM3Dq 4-column trace
python EMG_4i/generate_waveform_4i_original_style.py  # Figure 3E: hM4Di 8×4 trace
```

Source data for peak-amplitude comparison panels (3C/D, 3F/G) are in `figures/figure3/source_data/`.

## Figure Panel Index

| Panel | Description | Script / Notebook |
|-------|-------------|-------------------|
| 1A | Multi-material sorted heatmap | `notebooks/code for final figures/Figure1_...ipynb` |
| 2A | 7-condition heatmap (407 neurons, 7 clusters) | `figure2_7cond/analyze.py` + `replot_heatmap_baseline1s.py` |
| 2B | Cluster-averaged activity curves | `figure2_7cond/recolor_curvegrid.py` |
| 2C | Grouped bar (7 conditions × 7 clusters) | `figure2_7cond/replot_viridis_final.py` |
| 2D | Pie chart (neuron distribution, 7 clusters) | `figure2_7cond/replot_pie_box_viridis.py` |
| 2E | PCA neural manifold 3D | `figure2_7cond/pca_neurmanifold.ipynb` |
| 3B | hM3Dq EMG 4-column waveform trace | `EMG_3q/generate_waveform_4col_trace.py` |
| 3C/D | hM3Dq masseter/temporalis peak amplitude | `figures/figure3/source_data/figure3CD_*.xlsx` |
| 3E | hM4Di EMG 8×4 waveform trace | `EMG_4i/_archive/Step_SpikeInterface3_Complete_Pipeline copy.ipynb` Cell 41 |
| 3F/G | hM4Di masseter/temporalis peak amplitude | `figures/figure3/source_data/figure3FG_*.xlsx` |
