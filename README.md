# Anchored Ensemble Updating for Fraud Detection With Delayed Labels

Research code for “Anchored Ensemble Updating for Fraud Detection With Delayed Labels: A Decision-Level Evaluation.” The experiments compare fraud-screening decisions under delayed label availability, including a matched-count comparison of reusing versus separating threshold-fitting labels.

## Quick check

Use the Python environment already active in your terminal. The release was checked with Python 3.12.7. To install the pinned dependencies into that environment, run:

```sh
python -m pip install -r requirements.txt
```

Run these commands from the repository root:

```sh
python -m unittest discover -s experiment/tests
python -m unittest discover -s strong_experiment/tests
python experiment/analyze_review_round3.py
```

On Windows, `verify.bat` runs those three checks with the active Python. No provider dataset is needed. The analysis verifies 2,310 archived common-pool evaluations, computes the paired summaries, and reruns the 1,200-setting known-probability diagnostic. Outputs go to `results/probability_analysis/`. Use `--known-probability-only` to run just the synthetic diagnostic.

For a small end-to-end smoke test, use synthetic data generated on the fly:

```sh
python strong_experiment/run_benchmark.py --demo --models lightgbm xgboost catboost --regimes full --trials 1 --max-trees 25 --tree-patience 3 --test-months 5 --delays 0 --costs 20 --fprs --jobs 2 --device cpu --save-scores
```

This toy run checks the pipeline. Its scores are unrelated to the paper’s results.

## Get the data

Download the indicated versions from the providers and follow their access and use terms. Keep the original filenames and bytes. [Input checksums and archived settings](config/experiment-settings.json) identify the files used in the study.

| Source | Version and local inputs | Preparation |
| --- | --- | --- |
| [Bank Account Fraud (BAF)](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022/versions/2) | Version 2, `Base.csv`. Place it in `data/` or use the directory containing it. | Use the supplied month and retain its test-month populations. |
| [ULB Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/versions/3) | Version 3, `creditcard.csv`. Place it in `data/external/ULB2013/` or use `--data-file`. | Keep the first occurrence of each exact duplicate and form eight timestamp-quantile periods. |
| [Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set/versions/1) | Version 1, `elliptic_txs_features.csv` and `elliptic_txs_classes.csv`. Pass the containing directory to `--data-dir`. | Keep the labeled subset and 93 local features. Aggregate the 49 publisher steps into seven groups of seven. |
| [Fraud Detection Handbook simulator](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook/blob/main/Chapter_3_GettingStarted/SimulatedDataset.ipynb) | Public `SimulatedDataset.ipynb`, Git blob `3af320f0098f23c11e7fb7ff8262d9cca59daffe`. | Generate the fixed 49-day stream using customer seed 1102 and terminal seed 1103, then form seven-day groups. |

The BAF, ULB and Elliptic scripts fit the feature encoders on eligible training rows. The full partition recipe, seeds, search budgets, selection controls and runtime scope are in [REPRODUCE.md](REPRODUCE.md).

## Implementation and outputs

| Path | Contents |
| --- | --- |
| `experiment/anchored_ensemble.py`, `experiment/review_update.py` | Combination models, historical anchoring, out-of-fold selection, calibration and operating decisions. |
| `experiment/review_matched_allocation.py`, `experiment/run_matched_allocation.py` | Matched threshold-sample allocation. |
| `strong_experiment/` | Base-learner adapters, chronological prediction banks, and benchmark controls. |
| `experiment/run_ulb_external.py`, `experiment/run_elliptic_review.py`, `experiment/run_entropy_handbook.py` | Dataset entry points. |
| `experiment/analyze_review_round3.py`, `experiment/entropy_r1_diagnostics.py` | Probability, availability, calibration, threshold and timing analyses. |
| `reference_results/` | Existing metrics at the period, method or seed level, for checking against the paper. |

Training builds prediction caches and native model files locally. The release contains the source, configurations and selected aggregate reference results. Download provider data directly. See [third-party notices](THIRD_PARTY_NOTICES.md) for the baseline sources and license scope.
