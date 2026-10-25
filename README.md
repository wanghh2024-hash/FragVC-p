<a id="top"></a>

<div align="center">

<h1>FragVC-P</h1>
<h3>Fragment-aware prediction of drug-induced transcriptional responses for lead optimization</h3>

<p>
  <a href="README.md"><img alt="English" src="https://img.shields.io/badge/lang-English-0969DA"></a>
  <a href="README_zh-CN.md"><img alt="简体中文" src="https://img.shields.io/badge/lang-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0969DA"></a>
  <img alt="Perturbation prediction" src="https://img.shields.io/badge/scope-perturbation%20prediction-7B61FF">
  <img alt="Drug response" src="https://img.shields.io/badge/scope-drug%20response-7B61FF">
  <img alt="Lead optimization" src="https://img.shields.io/badge/scope-lead%20optimization-7B61FF">
  <a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-2ea44f"></a>
  <a href="https://doi.org/10.5281/zenodo.23524612"><img alt="Data DOI" src="https://img.shields.io/badge/data-10.5281%2Fzenodo.23524612-1682D4"></a>
</p>

<p>
  <a href="#quick-start">🚀 Quick start</a> ·
  <a href="docs/DATA.md">📦 Data</a> ·
  <a href="docs/REPRODUCE.md">🧪 Reproduce</a> ·
  <a href="#model">🧬 Model</a> ·
  <a href="#downstream">💊 Downstream</a> ·
  <a href="CITATION.cff">📚 Cite</a>
</p>

</div>

**FragVC-P** predicts how a compound changes a cell's transcriptional state. Given a basal
expression profile over the 978 LINCS L1000 landmark genes and a compound as a SMILES string, it
predicts the expression change for every gene. What distinguishes it from a whole-molecule
predictor is that the compound enters the model at **three granularities at once**: the pooled
molecular embedding, the per-bond representations, and explicit BRICS fragment tokens. Gene
tokens then read from those drug tokens through cross-attention, so a prediction can be traced
back to the fragments that drove it.

<table align="center" width="100%">
  <tr>
    <td align="center" width="25%"><h3>78,569</h3></td>
    <td align="center" width="25%"><h3>8,316</h3></td>
    <td align="center" width="25%"><h3>164</h3></td>
    <td align="center" width="25%"><h3>978</h3></td>
  </tr>
  <tr>
    <td align="center"><sub>perturbation signatures</sub></td>
    <td align="center"><sub>compound entries</sub></td>
    <td align="center"><sub>cell lines</sub></td>
    <td align="center"><sub>landmark genes</sub></td>
  </tr>
</table>

### ✨ What it does

- **Predicts responses to unseen compounds.** Mean Pearson correlation **0.645** in the cold-drug
  setting and **0.673** warm-start, the highest among the evaluated models in both, over five
  folds (Supplementary Table 1).
- **Keeps strong responses strong.** Where several baselines shrink predicted changes towards
  zero, FragVC-P recovers the direction and the magnitude of the largest gene-level responses.
- **Attributes predictions to fragments.** Masking a fragment and measuring how far the predicted
  profile moves locates the fragments a prediction depends on, including known pharmacophoric
  groups.
- **Transfers without retraining the backbone.** With the perturbation backbone frozen, a compact
  response head reaches a mean Pearson correlation of **0.676** on drug-blind GDSC splits, and
  separate heads carry the same representation to NCI-60 and PRISM.
- **Ranks candidates for synthesis.** Scoring predicted responses against a disease expression
  signature prioritized two of fifty designed derivatives, both of which were synthesized and
  reduced viability in two hepatocellular carcinoma cell lines.

<a id="quick-start"></a>

## 🚀 Quick start

```bash
git clone https://github.com/wanghh2024-hash/FragVC-p.git
cd FragVC-p
python -m venv .venv && source .venv/bin/activate     # or any Python 3.10+ environment
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e .
python examples/moa_metrics_demo.py
```

The demo recomputes the per-signature correlations of the PLK and HSP90 predictions bundled in
this repository and checks them against the summary stored beside them. It needs no download, no
GPU and no checkpoint, so it tells you the installation and the metric code are sound before you
fetch 2 GB of inputs.

<details>
<summary><b>Expected output</b></summary>

```text
recomputing FragVC-P metrics from vision/data/moa

PLK inhibitors
  signatures        366 x 978 genes   (summary records 366)
  split field       test, train
  fold field        -1
  mean PCC          0.785746   stored 0.785746   |diff| 2.29e-08
  median PCC        0.794251   stored 0.794251   |diff| 2.55e-08
  agrees            yes
HSP90 inhibitors
  signatures        325 x 978 genes   (summary records 325)
  split field       test, train, valid
  fold field        -1
  mean PCC          0.811195   stored 0.811195   |diff| 7.93e-09
  median PCC        0.823773   stored 0.823773   |diff| 7.09e-08
  agrees            yes

all sets agree with the stored summary within 1e-06
```

These two correlations describe one bundled export, not an evaluation setting. The benchmark
numbers come from `src/fragvc_p/train.py` under the splits in
[docs/REPRODUCE.md](docs/REPRODUCE.md).

</details>

<details>
<summary><b>Install options</b></summary>

| Install | Command |
| :--- | :--- |
| Model, training and evaluation | `pip install -e .` |
| Recompute KPGT features from SMILES | `pip install -e ".[kpgt]"`, see the DGL note below |
| Lead-optimization workflow | `pip install -e ".[lead]"` |
| Tests | `pip install -e ".[dev]"` then `pytest` |

PyTorch is pinned to 2.3.1 but left without a CUDA suffix, so install the build matching your
hardware from the PyTorch index first.

**DGL is a special case.** It has no Linux wheel on PyPI and must come from the DGL index:

```bash
pip install dgl==2.2.1 -f https://data.dgl.ai/wheels/torch-2.3/repo.html
```

It is needed only to compute KPGT features for molecules outside the released caches. Training
and evaluation against the archived caches never import it.

</details>

<details>
<summary><b>System requirements</b></summary>

| | |
| :--- | :--- |
| **Operating system** | Linux. The demo and the tests were run on Ubuntu with Python 3.11; other systems are untested. |
| **Python** | 3.10 or later. |
| **Hardware** | Demo and tests: any CPU. Training and the downstream workflows: one CUDA GPU. |
| **Disk** | About 2 GB for the archived inputs and checkpoints. |
| **Demo run time** | About 1 second. |

</details>

<a id="model"></a>

## 🧬 Model

A compound is encoded as five feature types and a cell as one token per gene.

| Side | Tokens | Source |
| :--- | :--- | :--- |
| **Drug** | pooled whole-molecule embedding, fingerprint virtual node, descriptor virtual node | frozen pretrained KPGT |
| | per-bond node representations, kept before pooling | frozen pretrained KPGT |
| | one token per BRICS fragment, as a Morgan fingerprint | RDKit |
| **Cell** | one token per landmark gene: a learned gene identity embedding plus a binned basal-expression embedding | LINCS L1000 basal profile |

Five drug self-attention blocks and three cell self-attention blocks produce the two token
sequences. Four fusion layers then alternate drug self-attention, cross-attention in which gene
tokens supply the queries and drug tokens the keys and values, and gene self-attention. A shared
decoder predicts the expression change per gene, and a second decoder reconstructs the basal
profile as an auxiliary objective.

The training objective is a sum of three terms: mean squared error on the predicted expression
change, a correlation term weighted 0.8 that penalizes disagreement in the cross-gene response
pattern, and a basal-reconstruction term weighted 0.1.

```bash
python src/fragvc_p/train.py \
  --dev cuda:0 --seed 364039 --split_data_type smiles_split \
  --kpgt_node_cache_path data/LINCS2020/kpgt_node_feats_max64_fp16.pkl \
  --out_dir result --out_tag fragvcp_model
```

Evaluation settings, fold assignments and the ablation presets are in
[docs/REPRODUCE.md](docs/REPRODUCE.md).

<a id="downstream"></a>

## 💊 Downstream workflows

All three keep the perturbation backbone frozen and reuse its representations.

| Workflow | Entry point | What it does |
| :--- | :--- | :--- |
| **Drug sensitivity** | `downstream/drp/run.py` | Caches drug features, runs the frozen backbone over every GDSC pair, then trains a response head under ten-fold cross-validation and four partitioning schemes. |
| **Phenotype-based prioritization** | `downstream/disease/disease_signature_reversal.py` | Ranks compounds by how far their predicted expression changes oppose a disease signature, weighted by the strength of each gene's disease association. |
| **Lead optimization** | `python -m downstream.lead_optimization` | Validates designed structures, predicts their transcriptional changes, and scores them against a disease signature. |

```bash
python downstream/drp/run.py all --device cuda:0
```

<a id="data"></a>

## 📦 Data

The large inputs and both checkpoints are archived at
[**doi:10.5281/zenodo.23524612**](https://doi.org/10.5281/zenodo.23524612) under CC BY 4.0.
[docs/DATA.md](docs/DATA.md) gives every file, its destination path, its MD5 checksum, the two
files that are not in the archive and how to obtain them, and the upstream resource behind each
processed input.

Transcriptional profiles come from LINCS L1000 2020, preprocessed following the TranSiGen
workflow: treatments at 10 µM for 24 h, paired with same-plate DMSO controls, replicates combined
by the moderated z-score.

> [!IMPORTANT]
> Released here: the model, the training and evaluation code, the three downstream workflows, the
> interpretation and plotting scripts, and the committed inputs listed in
> [docs/DATA.md](docs/DATA.md). Not released: the representation and pathway analyses, the NCI-60
> and PRISM response heads, the retraining code for the comparison models, and the supplementary
> protein-protein interaction experiments. [docs/REPRODUCE.md](docs/REPRODUCE.md) says which
> entry point produces what.

## 🧪 Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The suite checks the metric implementations against SciPy and their boundary behaviour, verifies
that the bundled predictions reproduce the stored summary, and runs a forward pass of the model
and of every ablation switch on random tensors. Nothing in it downloads anything or needs a GPU.

<a id="citation"></a>

## 📚 Citation

Please cite the paper and the archived data when using FragVC-P. Software metadata is in
[`CITATION.cff`](CITATION.cff).

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@article{FragVCP,
  title  = {Fragment-aware prediction of drug-induced transcriptional responses
            for lead optimization},
  author = {},
  year   = {2026}
}

@dataset{FragVCP_data,
  title     = {FragVC-P data and model checkpoints},
  doi       = {10.5281/zenodo.23524612},
  publisher = {Zenodo},
  year      = {2026}
}
```

</details>

**License.** Code: [MIT](LICENSE). The KPGT runtime redistributed under
`src/fragvc_p/kpgt_runtime/` keeps the Apache License 2.0, and its descriptor modules keep their
BSD 3-Clause notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Archived data: CC BY
4.0. The upstream resources behind each processed input keep their own terms, listed in
[docs/DATA.md](docs/DATA.md). Questions and bug reports:
[open an issue](https://github.com/wanghh2024-hash/FragVC-p/issues).

<p align="center"><sub><a href="#top">Back to top ↑</a></sub></p>
