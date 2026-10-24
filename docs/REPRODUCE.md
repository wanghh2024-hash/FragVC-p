# Reproducing the analyses

This page maps each released entry point to what it produces. It lists the code that is in this
repository and nothing else: where a display item of the paper has no entry point here, the table
says so rather than pointing at an approximation.

Before anything except the bundled demo, put the archived inputs in place, see
[DATA.md](DATA.md). Paths are relative to the repository root and all commands run from there.

## What runs with no download

| Goal | Command | Time |
| :--- | :--- | :--- |
| Check the install and the metric code | `python examples/moa_metrics_demo.py` | about 1 s |
| Run the tests | `pytest -q` | about 3 s |
| Validate candidate structures for lead optimization | `python -m downstream.lead_optimization validate --input downstream/lead_optimization/examples/candidates.csv` | about 1 s |

Everything below needs the archived inputs, and most of it needs a GPU.

## Perturbation model

The default run uses seed `364039`, the SMILES-based split, batch size 32 and 25 maximum epochs.
It writes `best_model.pt`, `last_model.pt`, `meta.json` and `test_metrics.json` under
`result/fragvcp_model/`.

```bash
python src/fragvc_p/train.py \
  --dev cuda:0 \
  --seed 364039 \
  --split_data_type smiles_split \
  --kpgt_node_cache_path data/LINCS2020/kpgt_node_feats_max64_fp16.pkl \
  --out_dir result \
  --out_tag fragvcp_model
```

Evaluate a trained checkpoint on the same inputs:

```bash
python src/fragvc_p/infer.py \
  --checkpoint result/fragvcp_model/best_model.pt \
  --split test \
  --device cuda:0 \
  --out_json result/eval/test_metrics.json
```

`src/fragvc_p/train.py --eval_only --checkpoint <path>` does the same through the training
script and additionally accepts the `--export_*` options for per-sample and per-gene detail.

### Evaluation settings

`--split_data_type` selects the partitioning. Add `--fold_id 0..4` for every setting that
cross-validates, and `--export_split_dir <dir>` to write the fold assignment used.

| Value | Setting | Partitioning |
| :--- | :--- | :--- |
| `smiles_split` | cold-drug | grouped by canonical SMILES, train:valid:test = 3:1:1 |
| `random_split` | warm-start | grouped by signature, train:valid:test = 3:1:1 |
| `smiles_split_x41` | cold-drug | grouped by canonical SMILES, 4:1 train:test, no validation fold |
| `random_split_x41` | warm-start | grouped by signature, 4:1 train:test, no validation fold |
| `cells_split` | cold-cell | grouped by cell line, with a separate validation fold |
| `cells_split_x41` | cold-cell | grouped by cell line, 4:1 train:test, no validation fold |

The `_x41` variants reproduce the released fold assignments of the benchmarked method, which
carry only train and test labels. Under those variants the evaluation fold is also the
model-selection set, as stated in the Methods. Use them for comparisons against published
numbers, and the three-way splits for runs that need an independent validation fold.

### Ablations

`--ablation <preset>` overrides the matching configuration or training field; `none` is the full
model. The presets are defined at the top of `src/fragvc_p/train.py`.

| Preset | Removes |
| :--- | :--- |
| `B_cell_global_vector` | gene-level tokenization, replaced by a single cell vector |
| `D_direct_x2` | residual prediction, predicting the treated profile directly |
| `E_no_corr_loss` | the correlation term of the training objective |
| `ctrl_drug_blind` | every drug input |

## Drug response prediction

`downstream/drp/run.py` drives the GDSC workflow in three resumable stages. `all` runs them in
order.

```bash
python downstream/drp/run.py all --device cuda:0
```

| Stage | Does | Writes |
| :--- | :--- | :--- |
| `features` | caches KPGT representations for the GDSC compounds | `downstream/drp/results/drug_features/` |
| `precompute` | runs the frozen backbone over every pair | `downstream/drp/results/features/` |
| `train` | ten-fold cross-validation of the response head under four partitioning schemes | `downstream/drp/results/train/` |

`--schemes` selects among `mixed`, `cell_blind`, `drug_blind` and `disjoint`, and `--folds`
restricts the fold numbers. The aggregation and plotting scripts read the stage outputs:

| Script | Produces |
| :--- | :--- |
| `downstream/drp/gdsc/report_table1.py` | fold-level metrics aggregated per scheme |
| `downstream/drp/gdsc/report_baselines.py` | the same table with the comparison rows |
| `downstream/drp/plot_gdsc_table1.py` | the per-scheme performance panel |
| `downstream/drp/plot_gdsc_oof.py` | observed against predicted, pooled out-of-fold |
| `downstream/drp/plot_gdsc_roc_pr.py` | ROC and precision-recall curves |
| `downstream/drp/plot_gdsc_missing_ic50.py` | predicted responses for unmeasured pairs |
| `downstream/drp/plot_external_roc.py` | one ROC panel over GDSC, NCI-60 and PRISM, from per-dataset prediction CSVs |

## Phenotype-based prioritization

```bash
python downstream/disease/disease_signature_reversal.py \
  --checkpoint src/fragvc_p/weights/best_model.pt \
  --processed-h5 data/LINCS2020/processed_data.h5 \
  --modz-x1 data/modz_x1.pickle
```

Scores a disease up/down signature against predicted expression changes. The weighted score
prioritizes compounds that oppose the signature; the connectivity and direction-count scores are
available for comparison with other ranking procedures. `--help` lists the remaining paths.

| Script | Produces |
| :--- | :--- |
| `downstream/disease/validate_gbm_gdsc.py` | external validation of the GBM ranking against GDSC2 responses, with bootstrap intervals, permutation tests and enrichment |
| `downstream/disease/plot_gbm_application_two_cell.py` | the two-cell-line GBM panels |

## Lead optimization

The pipeline runs as five ordered steps under `downstream/lead_optimization/steps/`, or through
the command-line interface. Generation calls an external LLM and needs `OPENAI_API_KEY` in the
environment; validation and scoring do not.

```bash
# Structure validation only: no API key, no GPU, no download.
python -m downstream.lead_optimization validate \
  --input downstream/lead_optimization/examples/candidates.csv

# Validation followed by FragVC-P prediction and signature-reversal scoring.
python -m downstream.lead_optimization score \
  --input downstream/lead_optimization/examples/candidates.csv \
  --config downstream/lead_optimization/config.yaml
```

Scoring additionally needs `data/disease/Broad_OLS_WEIGHTS.csv`, see [DATA.md](DATA.md). The
retained ranking table is committed at
`downstream/lead_optimization/result/tables/screening_direction_1.csv`.

## Interpretation and visualization

| Script | Produces | Inputs |
| :--- | :--- | :--- |
| `src/fragvc_p/infer_moa.py` | per-gene predicted and observed expression changes for a SMILES subset, as an `.npz` | checkpoint, LINCS inputs, node cache |
| `vision/plot_drug_attribution.py` | cross-attention per token category across fusion layers, and the fragment-masking panels | exported attribution files |
| `vision/plot_moa.py` | the per-gene distribution panel for the PLK and HSP90 sets | one `.npz` per model under `vision/data/moa/predictions/` |

`vision/plot_moa.py` expects a strict out-of-fold export for each comparison model at
`vision/data/moa/predictions/cold_drug/<model>/<moa>_<model>.npz` and refuses files that are not
tagged `cold_drug` or do not cover all five folds. Only the FragVC-P predictions are committed
here, so the panel needs the comparison exports to be regenerated before it will draw.

## Not released

The following analyses of the paper have no entry point in this repository: the representation
and pathway analyses (UMAP projections, within-mode-of-action correlations, KEGG enrichment and
the L1000 linear-inference expansion), the response heads for NCI-60 and PRISM, the retraining of
the comparison models for the perturbation benchmark, and the protein-protein interaction and
state-reconstruction experiments of the Supplementary Notes.
