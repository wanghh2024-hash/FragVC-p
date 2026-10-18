# FragVC-P

FragVC-P predicts cellular gene-expression responses to small-molecule perturbations from LINCS2020 data and molecular features.

## Installation

```bash
git clone <repository-url>
cd FragVC
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The LINCS2020 data, KPGT features, runtime checkpoint, and trained FragVC-P checkpoints are available in the [project Google Drive folder](https://drive.google.com/drive/folders/12EKRUR4tPF2cEsew0T0w0ztoWSW87TRm?usp=sharing). Download the required files before running and place the LINCS2020 inputs under `data/LINCS2020/` (or pass explicit paths):

```text
processed_data.h5
idx2smi.pickle
KPGT_emb2304.pickle
kpgt_node_feats_max64_fp16.pkl
```

The KPGT runtime checkpoint is expected at `src/fragvc_p/kpgt_runtime/weights/base.pth`. The input files and checkpoints must be available locally; their paths can be overridden with the command-line options shown below.

## Training

The default run uses the fixed seed `364039`, the SMILES-based split, batch size 32, and 25 maximum epochs. It writes `best_model.pt`, `last_model.pt`, `meta.json`, and `test_metrics.json` to `result/fragvcp_model/`.

```bash
python src/fragvc_p/train.py \
  --dev cuda:0 \
  --seed 364039 \
  --split_data_type smiles_split \
  --kpgt_node_cache_path data/LINCS2020/kpgt_node_feats_max64_fp16.pkl \
  --out_dir result \
  --out_tag fragvcp_model
```

For a reproducible comparison, keep the split type, seed, feature files, and model-selection settings unchanged. Use `--dev cpu` when CUDA is unavailable. To resume an interrupted run, add `--resume_last --out_tag fragvcp_model`.

## Evaluation

Evaluate a trained checkpoint on the test split with the same data and feature inputs:

```bash
python src/fragvc_p/train.py \
  --eval_only \
  --checkpoint result/fragvcp_model/best_model.pt \
  --dev cuda:0 \
  --kpgt_node_cache_path data/LINCS2020/kpgt_node_feats_max64_fp16.pkl \
  --out_dir result \
  --out_tag eval
```

The metrics are printed and saved as `result/eval/test_metrics.json`. For a packaged checkpoint, the shorter evaluator can write metrics directly to a JSON file:

```bash
python src/fragvc_p/infer.py \
  --checkpoint result/fragvcp_model/best_model.pt \
  --split test \
  --device cuda:0 \
  --out_json result/eval/test_metrics.json
```

Use `--split train` or `--split valid` only when those diagnostic evaluations are needed. The checkpoint stores the model configuration and training arguments; evaluation must still point to the same underlying LINCS2020 files and KPGT node-feature cache used during training.

