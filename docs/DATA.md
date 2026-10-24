# Data

This repository holds code and a small number of derived inputs. The large inputs, the trained
FragVC-P checkpoint and the KPGT checkpoint are archived separately and must be placed at the
paths below before anything beyond the bundled demo will run.

## Archived package

[**doi:10.5281/zenodo.23524612**](https://doi.org/10.5281/zenodo.23524612), CC BY 4.0.

Download the files and place them as shown. Paths are relative to the repository root, and every
script accepts an explicit override, so another layout only means passing more options.

| File on Zenodo | Place at | Size | MD5 |
| :--- | :--- | ---: | :--- |
| `processed_data.h5` | `data/LINCS2020/processed_data.h5` | 652 MB | `f0148a2eeeb0692666eef963928aa991` |
| `idx2smi.pickle` | `data/LINCS2020/idx2smi.pickle` | 2.5 MB | `bc7e368802b86a708a288fca7d89fd13` |
| `KPGT_emb2304.pickle` | `data/LINCS2020/KPGT_emb2304.pickle` | 78 MB | `34ea7d22aedd20fac6123a2c43f208d5` |
| `landmark_geneinfo.csv` | `data/LINCS2020/landmark_geneinfo.csv` | 87 KB | `4c02c52da8ed727f8bb759f28a648b68` |
| `modz_x1.pickle` | `data/modz_x1.pickle` | 1.1 MB | `941a0200380d9394c35aa2769a84d969` |
| `best_model.pt` | `src/fragvc_p/weights/best_model.pt` | 462 MB | `2ef7b99585972e39cf8cceba22c5f0b9` |
| `kpgt_base.pth` | `src/fragvc_p/kpgt_runtime/weights/base.pth` | 447 MB | `42393f477a710bd4b109c5ffb475ad8d` |
| `nci60_dataset_v1.tar.gz` | extract under `downstream/drp/inputs/nci60/` | 343 MB | `69cfe1ab97187d84399f2613e6435167` |
| `NCISMA99.sdz` | `downstream/drp/inputs/nci60/NCISMA99.sdz` | 3.3 MB | `6124016e6dbb13a0d8239f2d6b9141f1` |

Verify a download with `md5sum <file>`. Note the two renames: `kpgt_base.pth` becomes `base.pth`
in its destination, and `best_model.pt` goes under `src/fragvc_p/weights/`, which is where
`config.yaml` and the downstream defaults look for it.

Two files the archive does not contain:

- `data/LINCS2020/kpgt_node_feats_max64_fp16.pkl`, the per-bond KPGT feature cache that
  `--kpgt_node_cache_path` requires. Build it with the KPGT runtime (`src/fragvc_p/kpgt.py`), which
  needs the `kpgt` extra, or request it from the authors.
- `data/disease/Broad_OLS_WEIGHTS.csv`, the L1000 linear-inference weight matrix used by the
  lead-optimization scoring step. Obtain it from the Broad Institute Connectivity Map resource
  (https://clue.io/) and place it at the path in `downstream/lead_optimization/config.yaml`.

## Committed inputs

These ship with the repository because they are small and every analysis that uses them would
otherwise be unreproducible:

| Path | Contents |
| :--- | :--- |
| `downstream/drp/inputs/gdsc_csg2a/` | The GDSC2 benchmark: 82,833 pairs, 170 compounds, 580 cell lines, with basal expression over 978 landmark genes and the build statistics |
| `downstream/drp/inputs/nci60/` | NCI-60 activity, compound and cluster tables, and the preparation statistics |
| `downstream/disease/inputs/` | GBM mesenchymal-state signatures and the differential-expression tables they derive from |
| `downstream/lead_optimization/data/` | HCC disease signature, selected gene list and the cell-to-disease map |
| `vision/data/moa/` | FragVC-P predicted and observed expression changes for the PLK and HSP90 sets, and the summary the bundled demo checks |

## Upstream sources

The processed files above derive from these resources, which keep their own terms of use. Consult
each provider before redistributing anything built from them.

| Resource | Access |
| :--- | :--- |
| LINCS L1000 2020 profiles and annotations | https://clue.io/data/ |
| L1000 linear-inference weights | https://clue.io/ |
| GDSC2 responses and structures, through DRPreter | https://github.com/babaling/DRPreter |
| Basal RNA-seq, Cell Model Passports (`rnaseq_fpkm_20220624.csv`) | https://cellmodelpassports.sanger.ac.uk/downloads |
| NCI-60 growth inhibition | https://dctd.cancer.gov/data-tools-biospecimens/data/bulk-data-downloads |
| NCI-60 structures, CACTUS | https://cactus.nci.nih.gov/ |
| PRISM Repurposing 19Q4 primary screen | https://depmap.org/repurposing/ |
| GBM signatures, from the scFOCAL supplementary tables | https://doi.org/10.1038/s41467-025-67783-5 |
| GBM single-cell data | GEO `GSE229779`, `GSE231489` |
| HCC signature, TCGA through the Genomic Data Commons | https://portal.gdc.cancer.gov/ |
| KEGG 2021 human gene sets | https://www.kegg.jp/kegg/pathway.html |

## Layout once everything is in place

```text
FragVC-p/
├── data/
│   ├── LINCS2020/
│   │   ├── processed_data.h5
│   │   ├── idx2smi.pickle
│   │   ├── KPGT_emb2304.pickle
│   │   ├── landmark_geneinfo.csv
│   │   └── kpgt_node_feats_max64_fp16.pkl   # built locally, see above
│   ├── disease/Broad_OLS_WEIGHTS.csv        # obtained separately, see above
│   └── modz_x1.pickle
└── src/fragvc_p/
    ├── weights/best_model.pt
    └── kpgt_runtime/weights/base.pth
```

`data/` and `result/` are not tracked by git. Keep the archive immutable and write derived outputs
under `result/`, which every script does by default.
