# Drift-Aware Recommendation System for Art Auctions

Reproducibility artifact for the master thesis *Drift-Aware Recommendation
System for Art Auctions* (Tim Mats Nick Straub, NOVA IMS, July 2026).

The thesis document is the authoritative source for the theory, methodology,
and result discussion; it is distributed separately, like the dataset. This
README covers only the practical side and is meant to be read top to bottom:
set up the two Python environments, drop the source data into place, run the
pipelines, then re-execute the notebooks to reproduce every number and figure
cited in the thesis.

The repository implements two coupled contributions:

1. **Recommender comparison**: four neural rankers (MultiRec, AANeuMF, DSSM,
   DeepFM) trained on auction interaction histories from a German art-auction
   house, evaluated against TopPopular and random baselines on HR@K, NDCG@K,
   MRR, and item coverage. MultiRec is the champion model and is
   operationally deployed.
2. **Drift-aware production loop**: retrospective Webb 2016/2018 drift
   profiling over the training window emits per-feature calibration; an
   auction-by-auction layered detector (HHT Request-and-Reverify, Yu et al.
   2018) instantiated with Webb-grounded layers monitors the post-cutoff
   stream; a shadow-retrain adaptation step closes the loop and verifies the
   drift signal clears on the adapted model.

## Repository layout

```
.
├── README.md
└── pipeline-ar/                      ← Kedro project root
    ├── conf/base/                    ← parameters_*.yml, catalog_*.yml
    ├── data/                         ← 8 Kedro data layers (empty until you populate 01_raw)
    ├── notebooks/                    ← thesis-figure notebooks (re-run after pipelines)
    ├── src/pipeline_ar/
    │   ├── pipelines/                ← one directory per Kedro pipeline
    │   ├── models/                   ← {aaneumf, deepfm, dssm, multirec}.py
    │   └── utils/                    ← shared helpers (evaluation, drift, …)
    ├── pyproject.toml
    ├── requirements.txt              ← venv for multirec / aaneumf / dssm / tooling
    └── requirements_deepfm.txt       ← separate venv for DeepFM (TF 1-style API)
```

## Prerequisites

- **Operating system**: macOS (Apple Silicon tested) or Linux. Windows is
  untested.
- **Python**: `3.11.x`. Other 3.x versions are not supported because of the
  TensorFlow 2.18.0 pin (see below).
- **Memory and disk**: drift profiling and the full pipeline scan are
  comfortable in 16 GB RAM; the cleaned dataset is ~65k rows and fits well
  under 1 GB on disk including intermediate Kedro artifacts.
- **Apple Silicon note**: TensorFlow must be pinned to `2.18.0`. Version
  `2.20.0` triggers a mutex deadlock inside the MultiRec / AANeuMF training
  loops on the M-series chips. The pin is already in `requirements.txt`.

## 1. Obtain the raw data

The proprietary Nagel-Auctions interaction dataset is distributed separately
by the thesis author. Place the two CSV exports into `pipeline-ar/data/01_raw/`:

```
pipeline-ar/data/01_raw/hist_data.csv         ← training-era interactions
pipeline-ar/data/01_raw/fresh_hist_data.csv   ← post-cutoff stream (for the drift loop)
```

The `data/` directory is committed with the Kedro layered structure
(`01_raw/`, `02_cleaned/`, …, `08_reporting/`) but is otherwise empty. The
two CSVs must be added manually before any pipeline can run.

## 2. Set up the two Python environments

DeepFM requires a separate environment because its dependencies are
incompatible with the TF 2.18 stack used by the other three rankers. Both
environments are plain `venv` + `pip`; there are no exotic build steps.

```bash
cd pipeline-ar

# Main env: used by MultiRec, AANeuMF, DSSM, the baseline, every drift
# pipeline, every notebook, and all gridsearch pipelines except DeepFM's.
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
deactivate

# DeepFM env: used only for the deepfm and gridsearch_deepfm pipelines.
python3.11 -m venv .venv_deepfm
source .venv_deepfm/bin/activate
pip install --upgrade pip
pip install -r requirements_deepfm.txt
pip install -e .
deactivate
```

Confirm Kedro can discover all pipelines from the main env:

```bash
source .venv/bin/activate
kedro registry list   # should list every pipeline named below
```

## 3. Reproduce the recommender comparison (Thesis §4.1)

```bash
source .venv/bin/activate
kedro run --pipeline data_prep              # cleaning + split + feature_engineering + candidates + model_input
kedro run --pipeline multirec               # champion model
kedro run --pipeline aaneumf
kedro run --pipeline dssm
kedro run --pipeline baseline_top_popular   # TopPopular + random
deactivate

source .venv_deepfm/bin/activate
kedro run --pipeline deepfm
deactivate
```

Then open `pipeline-ar/notebooks/recommender_comparison.ipynb` and
restart-and-run-all to produce Tables 4.1–4.4, Figures 4.1–4.3, and the
significance test outputs in Tables A.2–A.3.

> **Note on reproducibility.** The neural rankers are not all fully
> deterministic (non-deterministic GPU/CPU kernel scheduling, unseeded
> parallelism), so the metrics you obtain may differ slightly from the exact
> values reported in the thesis from run to run. The differences are small and
> do not change the ranking of the models or any reported conclusion.

## 4. Reproduce the drift loop (Thesis §4.2–4.4)

```bash
source .venv/bin/activate

# Train the production (train+val) model the drift detector scores against.
kedro run --pipeline multirec_production

# Drift profiling: Webb σ_PX / σ_PY / σ_PY|X over the training window,
# emits per-feature calibration thresholds. Reproduces Fig 4.4–4.11,
# Tab 4.5–4.6.
kedro run --pipeline drift_profiling

# Drift detection on the post-cutoff stream. Reads fresh_hist_data.csv
# plus the profiling calibration; runs the 5-layer detector per auction.
# Reproduces Fig 4.12–4.20.
kedro run --pipeline drift_data_prep
kedro run --pipeline drift_detection

# Adaptation loop: retrain on train+val+fresh[<=first-drift-auction]
# and rerun the detector with the frozen calibration. Reproduces Tab 4.7,
# Fig 4.21–4.22.
kedro run --pipeline drift_adapt_verify
```

Composite pipeline shortcuts:

- `drift_complete = drift_profiling + drift_detection`
- `drift_full = drift_data_prep + drift_detection`
- `drift_adapt_verify = drift_detection + multirec_adapted + drift_adaptation`

After the pipelines finish, re-execute the analysis notebooks. The mapping
between notebook and thesis artifact is:

| Notebook                            | Thesis artifact                                                                                                        |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `auction_eda.ipynb`               | §3.1 dataset numbers, Tab A.5 cleaning waterfall, Tab A.8 bin-count sweep                                             |
| `recommender_comparison.ipynb`    | Tab 4.1–4.4, Fig 4.1–4.3, Tab A.2–A.3                                                                               |
| `drift_profiling_analysis.ipynb`  | Fig 4.4–4.11, Tab 4.5–4.6                                                                                            |
| `drift_detection_analysis.ipynb`  | Fig 4.12–4.20                                                                                                         |
| `drift_adaptation_analysis.ipynb` | Tab 4.7, Fig 4.21–4.22                                                                                                |
| `text_embedding_eda.ipynb`        | Supporting ablation for the TF-IDF/SVD text-encoder configuration (Ch. 3 feature engineering); not a numbered artifact |

`auction_eda.ipynb` is self-contained: it only needs
`data/01_raw/hist_data.csv` and reproduces every dataset-side number cited
in §3.1 and Appendices A.4 and A.5.

## 5. (Optional) Re-verify hyperparameters

The tuned hyperparameters reported in Thesis Table A.1 sit in
`pipeline-ar/conf/base/parameters_<model>.yml`. To re-verify they are local
optima, run the gridsearch pipelines (small bracket sweep around each tuned
value):

```bash
source .venv/bin/activate
kedro run --pipeline gridsearch_multirec
kedro run --pipeline gridsearch_aaneumf
kedro run --pipeline gridsearch_dssm
deactivate

source .venv_deepfm/bin/activate
kedro run --pipeline gridsearch_deepfm
```
