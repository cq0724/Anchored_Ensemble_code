# Reproduce the experiments

Run all commands from the repository root with an active Python environment. The examples use forward-slash paths accepted by Python on Windows and Unix. An exercise labeled `--prepare-only` records input and split information without fitting any model.

## Environments

- `requirements.txt` pins the stack used to check this release on Windows and Python 3.12.7. The paper’s revision-stage GPU work used the CUDA 12.4 build of PyTorch 2.6.0. Install that build using the [official PyTorch installation commands](https://pytorch.org/get-started/previous-versions/) for GPU runs.
- [Original BAF/ULB versions](config/requirements-original.txt) record the older Python 3.9.25 stack. Its original TabM runs used PyTorch 2.8.0 with CUDA 12.8. The selected build, processor and numeric libraries can affect fitted results and timings. Use `--device cpu` where supported for a CPU rerun.

## 1. BAF and ULB prediction banks

BAF Base, full historical grid, seed 42:

```sh
python strong_experiment/run_benchmark.py --datasets Base --data-dir data --models baf_lgbm lightgbm xgboost catboost tabm --regimes pooled recent full --train-budget 50000 --trials 100 --tabm-trials 8 --max-trees 5000 --max-epochs 120 --patience 15 --tree-patience 100 --seeds 42 --delays 0 1 --test-months 5 6 7 --costs 10 20 50 100 --fprs 0.01 0.05 0.1 --jobs 4 --device cuda --save-scores
```

Keep the printed run directory under `results/strong_benchmark/`. The adjacent `model_bank/` stores native models and the corresponding prediction caches. Use `--device cpu` to run without CUDA. BAF runs up to 100 tree searches per configuration and takes substantially longer than the smoke test.

ULB version 3:

```sh
python experiment/run_ulb_external.py --no-download --data-file data/external/ULB2013/creditcard.csv --seed 42 --jobs 4 --device cuda
```

This entry point uses the four full-history families and the 20-tree/4-TabM trials per fitted entry. Remove `--no-download` and `--data-file` to retrieve the official Kaggle version through KaggleHub.

For the original-library BAF component, cost-ratio and update-fold analyses, retain the BAF bank and run:

```sh
python experiment/run_cached_improvement.py --phase evaluate --data-file data/Base.csv --costs 20
python experiment/paper_evidence_suite.py --data-file data/Base.csv
```

## 2. Common pool and matched-count controls

With both prediction banks available:

```sh
python experiment/run_review_revision.py --datasets BAF ULB --base-seed 42 --selection-seeds 42 7 123 2025 2026 --costs 20
python experiment/run_matched_allocation.py --datasets ULB --base-seed 42 --selection-seeds 42 7 123 2025 2026 --costs 10 20 50 --delays 0 1 --test-periods 5 6 7
python experiment/run_matched_allocation.py --datasets BAF --base-seed 42 --selection-seeds 42 7 123 2025 2026 --costs 10 20 50 --delays 0 --test-periods 5 6 7
python experiment/run_matched_allocation.py --datasets BAF --base-seed 42 --selection-seeds 42 7 123 2025 2026 --costs 10 20 50 --delays 1 --test-periods 6 7
```

Use `--baf-run-dir` and `--ulb-run-dir` to select specific completed banks when multiple runs exist. Both commands accept `--baf-data-file` and `--ulb-data-file`. The delayed BAF matched-control command intentionally uses months 6 and 7, the archived coverage reported in the paper. Test month 5 requires a complete cutoff-3 bank. The matched runner checks all required cache identities before fitting.

The original common-pool evaluation uses all six combinations of delays and test periods. If the available bank is incomplete, use the included [common-pool reference results](reference_results/common_pool/) for the archived numerical analysis while rebuilding the missing bank. Period-level workload, cost, AP and calibration metrics appear in `metrics.csv`. The normalized cost is `1000 * (FP + rho * FN) / N`, with counts pooled across the specified test windows before normalizing.

For an exact-shape rerun of the complete 2,310-row audit, use `python experiment/analyze_review_round3.py --source results/review_revision/COMMON_POOL_RUN_ID` to summarize the newly created results. Keep smaller or different analysis grids separate.

## 3. Elliptic and synthetic transfer

For the main Elliptic experiment, use the official CSV directory or replace `--data-dir path/to/elliptic` with `--download`.

```sh
python experiment/run_elliptic_review.py --data-dir path/to/elliptic --base-seeds 42 --jobs 4 --device cuda
python experiment/run_elliptic_review.py --data-dir path/to/elliptic --compact-trees --base-seeds 42 7 123 --jobs 2 --device cpu
```

The first command uses LightGBM, XGBoost, CatBoost and TabM. The study’s compact independent-training check uses three native tree learners, three trials, at most 600 iterations and patience 60. It writes the complete per-seed outputs under `results/entropy_r1/elliptic_tree_repeats/`. Each base-training seed uses the same five nested update-fold seeds. Pair rules within a base seed and test window. Pool the three test windows for each update-fold seed, average over the five folds, then summarize the three base-seed differences.

```sh
python experiment/run_entropy_handbook.py
```

This entry point retrieves the published notebook and checks its Git blob hash before loading the five simulator functions. If GitHub is unavailable, use `--notebook path/to/SimulatedDataset.ipynb` with that exact upstream version. The generated test groups should contain 11,975 records and 1,486 frauds in total.

## 4. Probability, sensitivity and timing

```sh
python experiment/analyze_review_round3.py
python experiment/entropy_r1_diagnostics.py --run-dir results/review_new_stream/ELLIPTIC_RUN_ID
python experiment/benchmark_review_updates.py
```

Replace `ELLIPTIC_RUN_ID` with the completed four-family seed-42 Elliptic run ID. The diagnostics rebuild the label-release and threshold-resampling analysis and measure prepared-batch time from native predictions through alerts. `--timing-only` selects the timing part. It needs the locally generated scores and fitted models adjacent to the run. Load only native estimators generated in your own environment. The separate BAF/ULB benchmark reads both banks and measures combination, final calibration and threshold fitting, with base inference excluded.

## Seed and split conventions

- Base seed `b=42` in the primary banks and `b in [42, 7, 123]` for the compact Elliptic repeats. Trial `r` uses seed `b+r`.
- For test period `t` and additional delay `d`, the update cutoff is `c=t-d-1`. Initial cutoff is 2. Seed the alternating validation/history and update/threshold half-splits with `b+c` and `b+1000+c`, respectively. BAF and ULB test periods are 5–7. Elliptic and the Handbook test groups are 4–6.
- For each of `42, 7, 123, 2025, 2026`, stratified three-fold selection uses that seed plus `c`. Within a fold, the disjoint and matched controls use the resulting fold seed plus 1000 and the zero-based fold number. The matched multipliers are `0, 0.5, 1, 2`, and the primary paired result uses 1.
- The known-probability analysis uses 50 replicates `r=0..49`, threshold sizes `n in [128, 512, 2048, 8192]`, and generator seed `r+100000*n`. Elliptic’s label-release simulations use seeds `101, 202, 303, 404, 505` plus the cutoff. Threshold stress uses 200 stratified bootstrap draws under each class-count setting.

[Recorded experiment settings](config/experiment-settings.json) include input hashes, software versions and the archived argument values. Base search grids and default settings are in [models.py](strong_experiment/models.py). The candidate library and fitting settings are in [anchored_ensemble.py](experiment/anchored_ensemble.py) and [review_update.py](experiment/review_update.py).
