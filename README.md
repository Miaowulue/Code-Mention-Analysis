# An Empirical Study of Code Mentions in IR-Based Bug Localization

This repository contains the open-source replication package for the paper *An Empirical Study of Code Mentions in IR-Based Bug Localization*.

This study examines 28,686 bug reports from LTR, ABLoTS, and SWE-bench Lite. Each module includes the paper's aggregate results in its `results/` directory.

| Directory | Contents |
| --- | --- |
| `data_processing/` | Scripts to clean the reports and identify repair targets, plus project-level statistics |
| `code_mention_extraction/` | Four-stage extraction pipeline and exact-span evaluation results for 549 reports |
| `rq_analysis/RQ1/` | Code mention coverage, frequency, repetition, and distribution across report regions |
| `rq_analysis/RQ2/` | Relationships between mentions and repaired files, their prevalence across reports, and their distribution within reports |
| `rq_analysis/RQ3/` | File-level ablation results and paired tests for five localization methods, plus a script to run the external methods |

## Generate the figures and table

From the repository root, create a Python 3.12 environment with uv and run the scripts:

```bash
bash setup_venv.sh
source .venv/bin/activate
python rq_analysis/RQ1/scripts/plot_quantity_ecdf.py
python rq_analysis/RQ2/scripts/plot_relation_coverage.py
python rq_analysis/RQ3/scripts/build_table.py
```

RQ1 and RQ2 write plots to their respective `figures/` directories. RQ3 writes the ablation table as a CSV file in `tables/`.

## Rerun the experiments

Place the raw datasets in `LTR-dataset/`, `ABLoTS-dataset/`, and `SWE-bench_Lite/` under `data_processing/`. Download them from [LTR](https://doi.org/10.6084/m9.figshare.951967), [ABLoTS](https://doi.org/10.7910/DVN/N5APOB), and the [SWE-bench Lite test split](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite/blob/6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2/data/test-00000-of-00001.parquet).

Data processing requires Universal Ctags with JSON support. For extraction, set `MODEL` and `OPENAI_BASE_URL` for an OpenAI-compatible endpoint. Set `OPENAI_API_KEY` if the endpoint requires authentication.

```bash
export CMA_ARTIFACT_ROOT="$PWD/runs/experiment-01"
bash data_processing/sources/fetch_sources.sh
bash data_processing/sources/verify_sources.sh
bash data_processing/process_datasets.sh --fetch-reports
bash code_mention_extraction/run_all.sh full_corpus "$MODEL" "$OPENAI_BASE_URL"
```

To rerun localization, set `RQ3_WORKSPACE` to the directory containing the five methods and their experiment adapters, `RQ3_VARIANT_ROOT` to the prepared report variants, and `RQ3_RESULTS_ROOT` to the output directory. Preview the commands with `bash rq_analysis/RQ3/scripts/run_ablation.sh --dry-run all`.
