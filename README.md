# SGTNet

Code for the manuscript "Sparse Kalman projection and triad pack optimization for brand preference prediction".

## Install

```bash
pip install -r requirements.txt
```

## Data

The review data are not redistributed here; download them from the public source and run the preparation script:

- Amazon Reviews 2023: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023

```bash
python -m src.download_data --category All_Beauty
python -m src.data_prep --category All_Beauty --scales 1000,2000,4000,8000
```

## Code layout

| Path | Content |
|---|---|
| `src/` | data pipeline, SKP, GDA, TPO and the training engine |
| `experiments/` | main comparison driver |
| `analysis/` | table and figure generation |
