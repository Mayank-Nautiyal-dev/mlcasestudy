# Project Structure and Walkthrough

This is a short map of the judicial-delay project: what each important file does, how the folders connect, and where to start when reviewing the work. For the full explanation of source fields, labels, models, metric definitions, and limitations, see the repository's [`detailedsteps.md`](../detailedsteps.md). For the simple oral-exam explanation, see the [viva guide](judicial_delay_viva_guide.docx).

## Project in one line

DDL case records → selected Maharashtra cohorts → three-year outcome labels → filing-time features → temporal model comparison and delay-rate analysis → tables, charts, conclusion, and paper draft.

## Folder map

```text
project root/
├── README.md                         Project summary, setup, headline results
├── structure.md                      Research questions and project plan
├── detailedsteps.md                  Full technical and file-by-file guide
├── docs/
│   └── data_audit.md                 Data quality, target rules, cohort counts
├── datasetddl/
│   └── README.md                     DDL download source and expected local layout
├── codebase/                         Scripts that build and analyze the study
├── result/
│   ├── data/                         Derived case-level cohorts/features/predictions
│   ├── models/                       Saved fitted sklearn model objects
│   ├── tables/                       Aggregate metrics and analysis tables
│   └── figures/                      Evaluation and descriptive charts
├── conclusion/                       Generated text summary of results
├── judicial_delay_temporal_paper_draft.pdf  Research-style draft
└── viva/
    ├── judicial_delay_viva_guide.docx         Plain-language viva preparation
    └── PROJECT_STRUCTURE_AND_WALKTHROUGH.md  This file
```

The raw DDL CSV files are not included in this checkout. They must be downloaded from the [DDL Judicial Data portal](https://www.devdatalab.org/judicial-data) and placed in the layout described in [`datasetddl/README.md`](../datasetddl/README.md) before rerunning the pipeline. Derived case-level CSVs and model binaries can be regenerated and are excluded from Git because they are large and include case identifiers.

## How the parts connect

```text
DDL annual case CSVs + acts/sections + codebooks
                    │
                    ▼
       audit and cohort-building scripts
   state filter → date/label rules → exclusions
                    │
                    ▼
      case types, courts, act-section features
                    │
                    ▼
     train 2010–2012 | validate 2013 | test 2014
                    │
             ┌──────┴──────┐
             ▼             ▼
      model comparison   delay-rate analysis
             │             │
             └──────┬──────┘
                    ▼
 result tables, figures, saved model objects, conclusion
                    │
                    ▼
         research paper and viva explanations
```

The temporal split means older filing years teach the models, 2013 chooses each learned model's classification cutoff, and a random 20% sample from 2014 is held aside for the final evaluation. The analysis is for Maharashtra (state code `01`). It is not a national estimate. The judge identity/religion analysis was cancelled and is not part of the active results.

## What each code file does

| File | Role in the workflow | Main output or connection |
|---|---|---|
| [`config.py`](../codebase/config.py) | Shared paths, state/year defaults, random seed, output folders, and last-list plausibility ceiling. | Used by the pipeline scripts so they agree on input and output locations. |
| [`audit_date_coverage.py`](../codebase/audit_date_coverage.py) | Checks date coverage and suspicious date values in a yearly source file. | Date-audit table under `result/tables/`; diagnostics do not identify the source extraction cutoff. |
| [`build_cohort.py`](../codebase/build_cohort.py) | Reads an annual case CSV in chunks, filters to the state, deduplicates IDs, parses dates, applies the three-year label/censoring rule. | `result/data/cohort_state...csv` and yearly sample-flow table. |
| [`build_temporal_cohorts.py`](../codebase/build_temporal_cohorts.py) | Runs cohort construction across the requested filing years and combines them. | Combined cohort and year-level prevalence/sample-flow tables. |
| [`features_utils.py`](../codebase/features_utils.py) | Normalizes act and section codes into stable tokens. | Helper used by the feature-building stage. |
| [`build_temporal_features.py`](../codebase/build_temporal_features.py) | Joins case-type and court names, aggregates each case's act/section pairs into binary tokens. | `temporal_features...csv` plus feature-coverage table. |
| [`label_sensitivity.py`](../codebase/label_sensitivity.py) | Repeats pending-case eligibility under different last-list date ceilings. | Label-sensitivity table showing how the operational definition changes cohort size/rate. |
| [`train_temporal_models.py`](../codebase/train_temporal_models.py) | Samples the chronological splits, fits encoders using training data only, trains baselines/classifiers, chooses 2013 thresholds, evaluates 2014. | Metric table, predictions, evaluation plots, run settings, and four serialized model pipelines. |
| [`analyze_patterns.py`](../codebase/analyze_patterns.py) | Calculates observed 2014 delay rates by case type, court, and act/section pair. | Pattern tables and charts. These are unadjusted descriptions, not causal effects. |
| [`bootstrap_temporal_metrics.py`](../codebase/bootstrap_temporal_metrics.py) | Resamples test cases to estimate metric uncertainty. | Bootstrap interval table; intervals are not court-clustered. |
| [`write_conclusion.py`](../codebase/write_conclusion.py) | Reads current result tables and writes a short narrative summary. | Markdown file in `conclusion/`. |
| [`run_pipeline.py`](../codebase/run_pipeline.py) | Calls the analysis stages in sequence. | Orchestrates the whole run. |
| [`run_pipeline.sh`](../codebase/run_pipeline.sh) | Shell entry point to run the pipeline from the project root. | Use this for the documented default run. |
| [`requirements.txt`](../codebase/requirements.txt) | Lists Python packages used by the pipeline. | Install before rerunning if dependencies are missing. |
| [`codebase/README.md`](../codebase/README.md) | Short setup and code-module guide. | Code-specific starting point. |

## What is in `result/`

### `result/data/` — intermediate and case-level outputs

- `cohort_state01_yearYYYY.csv`: filtered annual cohort with selected source fields and derived target/status/date columns.
- `temporal_cohort_state01_2010_2014.csv`: combined temporal cohort before final feature joins.
- `temporal_features_state01_2010_2014.csv`: main feature table with `case_type`, `court_name`, and `act_section_tokens`.
- `temporal_test_predictions_state01_2010_2014.csv`: test labels, model scores, and predictions for the main 2014 sample.
- `temporal_knn_test_sample_state01_2010_2014.csv`: predictions for k-NN's smaller stratified test sample.
- `temporal_feature_coverage_state01_2010_2014.csv`: counts showing coverage of act/section and lookup features.

These files can contain case identifiers. Avoid publishing or sharing them casually. They are not needed just to read the aggregate findings.

### `result/models/` — saved fitted pipelines

The `.joblib` files contain the already-fitted preprocessing steps together with each trained scikit-learn estimator for logistic regression, decision tree, Naive Bayes, and sampled k-NN. They are serialized Python objects, not compiled C files. Re-running the code can recreate them, and reloading them requires compatible Python and scikit-learn versions. The prevalence and historical-rate baselines do not have saved model files in this run.

### `result/tables/` — numeric evidence

Suggested review order:

1. `temporal_sample_flow_state01_2010_2014.csv` — how many records moved through selection and label eligibility.
2. `temporal_prevalence_by_year_state01_2010_2014.csv` — label proportions across filing years.
3. `label_sensitivity_state01_2010_2014.csv` — impact of pending-date plausibility choices.
4. `temporal_model_metrics_state01_2010_2012_val2013_test2014.csv` — main model comparison, test scope, and chosen cutoffs.
5. `temporal_metric_bootstrap_ci_state01_2010_2014.csv` — case-level uncertainty intervals.
6. `temporal_delay_by_case_type_state01_test2014.csv`, `temporal_delay_by_court_state01_test2014.csv`, and `temporal_delay_by_act_section_state01_test2014.csv` — observed group rates, counts, and approximate intervals.
7. `temporal_run_info_state01_2010_2012_val2013_test2014.json` — machine-readable settings and run sizes.

### `result/figures/` — charts

- ROC and precision-recall curves compare score ranking across cutoffs.
- Calibration plot compares predicted scores with observed rates.
- Confusion matrix visualizes false and correct predictions at the selected threshold.
- Case-type, court, and act/section figures show descriptive 2014 delay rates.

The charts visualize the calculations; the corresponding CSV tables contain the numbers and denominators.

## Paper and conclusion

- [`conclusion/temporal_evaluation_state01_2010_2012_val2013_test2014.md`](../conclusion/temporal_evaluation_state01_2010_2012_val2013_test2014.md) is a generated compact summary based on result tables.
- [`judicial_delay_temporal_paper_draft.pdf`](../judicial_delay_temporal_paper_draft.pdf) presents the study in article form. Treat the tables and code outputs as the underlying evidence and check claims against their sample sizes and limitations.

## A short guided tour

1. Read [`README.md`](../README.md) to learn the question, data source, and headline findings.
2. Read [`docs/data_audit.md`](../docs/data_audit.md) to understand the target and which unresolved cases are excluded.
3. Read [`detailedsteps.md`](../detailedsteps.md) for full field, method, script, and result explanations.
4. Follow `run_pipeline.py` to see the order of code stages; inspect `build_cohort.py`, `build_temporal_features.py`, and `train_temporal_models.py` for the core processing and training.
5. Open the metric table and confusion-matrix figure to understand classification performance. Remember: logistic regression leads on ROC-AUC, F1, and recall among full-test classifiers, while the historical-rate baseline leads on PR-AUC and Brier score.
6. Open the pattern tables with the `cases` counts beside each rate. Describe them as associations; do not claim they prove a cause.
7. Read the generated conclusion and paper draft last, checking their statements against the aggregate result tables.

## Rerunning the pipeline

After downloading the DDL CSV release into the documented `datasetddl/csv/` layout and installing the packages in `codebase/requirements.txt`, run from the repository root:

```bash
bash codebase/run_pipeline.sh
```

The default run uses Maharashtra, trains on 2010–2012, selects thresholds on 2013, and tests on a sampled 2014 cohort. The raw data are large, so the run reads CSVs in chunks and may need substantial time and disk space.
