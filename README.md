# Coupled Flow Matching for Paired Multiomic States
CSCI 2470 (Fall 2026) — individual final project.

## Research question
How do explicit modality fusion and Gaussian source dependence affect conditional paired RNA–ATAC generation? This is an independently implemented, reduced MultiFlow-inspired study, not a reproduction of the published biological perturbation benchmark.

### Experiment A: controlled perturbation simulation
- 4,800 paired synthetic cells: 6 ordered cellular contexts, 4 conditions (0 is control), 200 cells/group, 96 RNA genes and 160 binary ATAC peaks.
- Hold out contexts 2 and 4 (zero-indexed), 3 seeds (11, 29, 47), 3 active interventions. Two separately trained 16-D autoencoders and conditional flow matching. Six flow variants: 2 × 3 factorial of independent/identical noise and no fusion/concat/bidirectional cross-attention.
- Non-flow references: no-change, nearest-context paired resampling and condition-only MLP with independent featurewise residual draws for RNA and Bernoulli ATAC.
- Sensitivities: rho ∈ {0,.25,.5,.75,1} for concat and attention; latent dimensions 8,16,32 for independent concat; nested per-group training size 50,100,200 (1,000/2,000/4,000 total).
- Boundary holdouts 0 and 5 vs interior 2 and 4: no-change and 3 independent-source flows. All active held-out cells excluded from training. Observed controls from held-out context condition sampling.
- 114 flow fits and 6 conditional MLP fits.

### Experiment B: measured PBMC cell-state generation
- Public 10x Genomics PBMC multiome matrix with paired RNA and ATAC (11,909 nuclei, 36,601 genes, 108,377 peaks).
- Random subset of 6,000 paired nuclei; split 4,800 train / 1,200 test before feature selection. Use 128 genes based on training variance and detection, 256 binary peaks based on training Bernoulli variance. Fit train-only RNA PCA and KMeans (4 pseudo-contexts); assign held-out labels by frozen transforms. These are not annotated cell types, and there are no perturbation labels.
- Same 2 × 3 factorial flow architecture. Non-flow baselines: within-cluster paired resampling, its ATAC-row permutation (identical empirical margins, different pairing), and conditional MLP with independent residual draws.
- Source correlation rho ∈ {0,.25,.5,.75,1}, latent dimension 8,16,32, training size 1,200/2,400/4,800 (fixed full-training feature/cluster definition and test set). Evaluate 4 held-out clusters, equal cluster-weighted averages, 3 training seeds. Covariance entry PCC and Frobenius norm ratio supplement covariance RMSE.
- 48 flow fits and 3 MLP fits; total across both studies = 162 flow fits and 9 MLP fits (not counting reused reference rows).

## Install
Python 3.10+; reported experiments used CPU PyTorch 2.5.1 and Python 3.12. No GPU needed.
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce the simulation experiments
```bash
python run_experiment.py --out results --threads 2
python summarize.py --sim results --out outputs
for h in 2 4; do
  for s in 11 29 47; do
    python run_sensitivity.py --holdout "$h" --seed "$s" --out "extended/h${h}_s${s}" --threads 1
  done
done
for h in 0 5; do
  python run_experiment.py --holdouts "$h" --out "edge/h${h}" --threads 1 --methods Control Independent 'Concat independent' 'Attention independent'
done
python summarize_extended.py --extended extended --edge edge --out outputs
```
The original factorial jobs ran separately in two batches for the original four and added two architectures; the command above runs all six together. Minor differences may result from library/hardware versions even when seeds match.

## Reproduce measured PBMC experiments
The processed, compact subset (`outputs/pbmc/pbmc_subset.npz`) and train/test metadata are included. This is enough to reproduce the neural-model experiments without downloading the source matrix.

```bash
mkdir -p real
cp outputs/pbmc/pbmc_subset.npz outputs/pbmc/pbmc_subset.json real/
```

Alternatively, regenerate the same subset from the public source (155 MiB, not bundled):

```bash
mkdir -p data real
curl -L 'https://cf.10xgenomics.com/samples/cell-arc/1.0.0/pbmc_granulocyte_sorted_10k/pbmc_granulocyte_sorted_10k_filtered_feature_bc_matrix.h5' -o data/pbmc.h5
python prepare_pbmc.py --input data/pbmc.h5 --out real/pbmc_subset.npz --n 6000
```

Train and aggregate, after the simulation summary is written:
```bash
for s in 11 29 47; do
  python run_pbmc_extended.py --data real/pbmc_subset.npz --seed "$s" --out "real/s${s}" --threads 1
done
python summarize_pbmc_extended.py --real real --out outputs
```
The six simulation sensitivity workers and three PBMC workers originally ran concurrently. Same test observations and evaluation scaling are used for all settings within a dataset/fold. Endpoint and default rows are explicitly reused, not claimed as extra independent fits.

## Genomics visualizations
The revised report includes descriptive RNA/ATAC t-SNE, held-out gene marker dot plots, peak accessibility heatmaps, fixed training-PCA projections of measured and generated cells, per-feature expression/accessibility plots, per-cell selected-feature sparsity, and within-cluster gene–peak correlation heatmaps. Gene/peak selections are based on training observations; the qualitative generation panels use the exported samples for seed 11 and the largest held-out cluster. The four groups are pseudo-clusters, not validated cell-type annotations. These plots use the included processed data and example files, so there is no need to retrain or obtain the raw matrix.

```bash
python plot_genomics.py
python plot_sensitivity.py
```

The observations are available under `outputs/pbmc/genomics/` as PNG and CSV files. The t-SNE step is descriptive-only and may take a few minutes. To regenerate the other plots but keep the saved t-SNE figure, use `python plot_genomics.py --skip-tsne`.

## Regenerate report
The archive includes all reported metrics, plot assets, representative generated paired profiles, model/training logs, source subsets and seed metadata, so the report can be regenerated without fitting again. Model checkpoints are not bundled.

```bash
python make_report.py --author "Your Name" --login "Brown Login"
```
Review the methodological claims and add your own reflection; do not submit unchanged without verifying the implementation and course policy.

## Repository layout
- `run_experiment.py`: simulator, autoencoders, velocity fields, Heun sampling, metrics, interior/boundary benchmark.
- `run_sensitivity.py`: synthetic MLP/resampling baselines and source, dimension, size sensitivity.
- `prepare_pbmc.py`, `run_pbmc_extended.py`: real-data preprocessing and extended experiment.
- `summarize.py`, `summarize_extended.py`, `summarize_pbmc_extended.py`: all results plots and summaries.
- `outputs/simulation/`, `outputs/extension/`, `outputs/pbmc/`: actual exported computed results, configurations and example profiles.
- `plot_genomics.py`, `plot_sensitivity.py`: genomic visualization and cross-dataset source-correlation plot.
- `make_report.py`, `STUDY_GUIDE.md`: report generation and conceptual study guide.

## Sources and transparency
- Wang, H., Zhang, C., Zhang, M., Nie, X. & Liu, Q. (2026). *MultiFlow: coupled flow matching for predicting single-cell multiomic perturbation responses in unseen cellular contexts*. bioRxiv, DOI: 10.64898/2026.08.20.746112. https://github.com/liuq-lab/MultiFlow — conceptual inspiration, not copied code or exact paper benchmark.
- Lipman, Y. et al. (2023), *Flow Matching for Generative Modeling*, ICLR. https://arxiv.org/abs/2210.02747.
- 10x Genomics (2020), *PBMC from a Healthy Donor - Granulocytes Removed Through Cell Sorting (10k)*, Cell Ranger ARC 1.0.0. Public data, CC BY 4.0. https://www.10xgenomics.com/datasets/pbmc-from-a-healthy-donor-granulocytes-removed-through-cell-sorting-10-k-1-standard-1-0-0. The real subset retains selected barcodes and feature names; attribution remains with 10x Genomics.
Frameworks: PyTorch, NumPy, SciPy, pandas, scikit-learn, matplotlib, h5py, ReportLab.

