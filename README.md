# Sensing or Probing? Pareto-Optimal Configuration for Millimeter-Wave Beam Management

Code and results of the paper

> A. K. Abasi, N. Khasawneh, N. Ababneh, and M. Guizani, "Sensing or Probing? Pareto-Optimal Configuration for
> Millimeter-Wave Beam Management," submitted to *IEEE Transactions on Vehicular Technology*, 2026.

The framework selects, for each site, which sensors the base station uses (GPS report, LiDAR, camera, radar), at which
rate and resolution, and how the beam is probed (number of probes *K*, sweep interval *N*, tracking or sensor-guided
placement). An any-configuration predictor is trained once per site, NSGA-II searches the configuration space against
four objectives (Top-1 error, probing overhead, energy and latency), and an operator rule picks one configuration from
the Pareto front. All experiments use the measured DeepSense 6G scenarios 31-34 (and 9, 35 in the supplementary material).

## Repository layout
```
j1/                      package
  config.py              paths (J1_DATA_ROOT, J1_OUT_ROOT) and per-scenario metadata
  features.py            inputs of one site: GPS, LiDAR sector, camera, radar, pass structure, clear-peak mask
  config_space.py        configuration genes (sensors, rate, resolution, K, N, placement), repair, restricted space S0
  costs.py               overhead, energy, latency and privacy; every constant has its datasheet source
  models/anyconfig.py    any-configuration predictor (per-sensor encoders, absent tokens, configuration input)
  train/                 configuration-aware training
  select.py              sequential sweep / probe / select evaluator, metrics, adaptive probing, bootstrap CIs
  search/moo.py          NSGA-II/III, MOEA/D, SMS-EMOA, random search, weighted sum; HV, IGD, knee and operator rules
  theory.py              analytical Top-1 of the radio-only tracking (Propositions 1 and 2)
  kang.py                feedback-only and probe-verified baselines
scripts/                 data preparation, experiments, CSV export and all tables and figures
tests/                   unit tests (run before every experiment)
slurm/                   job scripts for a SLURM cluster
kaggle/make_nb.py        notebook used to run the experiments on Kaggle (2 x T4 GPUs)
results/csv/             all results as CSV files (large files gzipped); the tables and figures read only these
```

## Installation
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Developed with Python 3.13, PyTorch 2.x and pymoo 0.6.2. The experiments of the paper were run on Kaggle
(2 x NVIDIA T4) and on a SLURM cluster.

## 1. Tables and figures from the saved results (a few minutes, CPU)
The CSV files in `results/csv/` contain every number of the paper and of the supplementary material.
```
python scripts/make_paper.py            # Tables II-IV, Figs. 2-5
python scripts/make_compact_tables.py   # compact Tables III and IV of the paper
python scripts/make_supp.py             # supplementary tables and figures
python scripts/make_supp_doc.py         # supplementary tables in their final form
```
The outputs are written to `paper_outputs/` (set `J1_MAN_DIR` to change it).

## 2. Full reproduction (GPU required)
**Data.** Download the DeepSense 6G scenarios 31, 32, 33, 34 and 35 (and 9 for the supplementary material) from
https://www.deepsense6g.net/ and put the zip files in `data/scenarios/` (or set `J1_DATA_ROOT` to the folder that
contains `scenarios/`). The data set is not redistributed here; please follow its license and cite it.
```
python scripts/preprocess_multi.py                 # radar range-angle maps, beam labels, pass index -> data/processed_multi/
python scripts/cache_power.py                      # 64-beam received power
python scripts/cache_gps.py                        # GPS positions of the user and the base station
python scripts/extract_subset.py --sites 31 32 33 34 --passes 0 --out full   # camera and LiDAR features
python scripts/extract_subset.py --sites 35 --passes 0 --out full --no_lidar   # scenario 35 has no LiDAR
python tests/test_core.py && python tests/test_j1.py
```
Scenario 9 (supplementary material only) needs the range-angle maps of the earlier radar study; see
`scripts/prepare_scenario9.py`.

**Experiments.** `scripts/run_all.py` runs every stage and skips the steps whose result file already exists:
```
python scripts/run_all.py --stages within loso restricted --seeds 0 1 2   # training, search, baselines, switched rule
python scripts/run_all.py --stages report                                # CSV export, merged front, tables and figures
```
On a SLURM cluster: `bash slurm/setup_env.sh` once, then `bash slurm/submit_j1.sh`.
On Kaggle: `python kaggle/make_nb.py J1_kaggle.ipynb` writes the notebook that was used for the paper.

**Raw results.** The per-run JSON files (about 880 MB, from which `results/csv/` is exported) are attached to the
GitHub Release of this repository as `J1_raw_results.tar.gz`. Unpack it in the repository root to rerun
`scripts/export_csv.py`, `scripts/merge_front.py` or `scripts/sensitivity_merged.py` without retraining.

## Protocol
- Splits by vehicle pass (never by frame): 5 pass folds x 3 seeds per site, 68/12/20 train/validation/test.
- Top-1 accuracy on clear-peak frames (peak at least 3 dB above the median); power loss on all frames.
- Every table and figure is generated only from the saved result files.

## Note on the GPS energy constant
The searches were run with a GPS receiver power of 0.1 W. The constant was later corrected to the u-blox ZED-F9P
datasheet value (68 mA at 3.0 V, i.e., 0.204 W, 19.0 mJ per frame), and every energy value in `results/csv/` and in the
paper was recomputed with the corrected value. The stored hypervolume, IGD and picks of the search runs keep the earlier
value; see Section S-III of the supplementary material.

## Citation
```
@article{abasi2026sensing,
  author  = {A. K. Abasi and N. Khasawneh and N. Ababneh and M. Guizani},
  title   = {Sensing or Probing? {Pareto}-Optimal Configuration for Millimeter-Wave Beam Management},
  journal = {submitted to IEEE Trans. Veh. Technol.},
  year    = {2026}}
```
Please also cite the DeepSense 6G data set (A. Alkhateeb et al., IEEE Commun. Mag., vol. 61, no. 9, pp. 122-128, 2023).

## License
MIT (see `LICENSE`). The DeepSense 6G data set has its own license.
