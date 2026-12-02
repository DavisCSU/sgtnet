# SGTNet

Code for the manuscript "Sparse Kalman projection and triad pack optimization for brand preference prediction".

## Install

```bash
pip install -r requirements.txt
```

## Data

The review data are not redistributed here. They are publicly available at:

- Amazon Reviews 2023: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023

The scripts that download the raw files and build the brand-level tables are in `src/`.

## Layout

| Path | Content |
|---|---|
| `src/` | data pipeline, SKP, GDA, TPO and the training engine |
| `experiments/` | main comparison driver |
