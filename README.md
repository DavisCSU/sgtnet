# SGTNet

Code and data for the manuscript "Sparse Kalman projection and triad pack optimization for brand preference prediction".

## Install

```bash
pip install -r requirements.txt
```

## Data

`data/processed/` contains the brand-level interaction tables used in the paper (All Beauty and Health and Personal Care), together with the split labels and the realised split statistics.

To rebuild them from the public review files:

```bash
python -m src.download_data --category All_Beauty
python -m src.data_prep --category All_Beauty --scales 1000,2000,4000,8000
```

## Reproduce one run

```bash
python -m src.train --method SGTNet --scale 4000 --seed 42 --optimizer TPO --set use_covariates=1 --set kf_level=1
```

## Reproduce the tables

```bash
python -m experiments.run_main --scales 1000,2000,4000,8000 --workers 4
python -m experiments.run_ablation --workers 4
python -m experiments.run_optimizers --workers 4
python -m experiments.run_attention --workers 4
python -m experiments.run_skp_variants --workers 4
python -m experiments.run_sensitivity --workers 4
python -m experiments.run_noise --workers 4
python -m experiments.run_encoding --workers 4
python -m analysis.make_tables
```
