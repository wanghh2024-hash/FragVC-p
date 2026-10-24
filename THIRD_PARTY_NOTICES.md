# Third-party notices

The MIT License in [LICENSE](LICENSE) covers the code written for FragVC-P. Parts of this
repository redistribute third-party code, which keeps the terms of its own authors. Those
components are listed below, with the paths they occupy here.

## KPGT (Apache License 2.0)

`src/fragvc_p/kpgt_runtime/src/` redistributes source files from the KPGT project, which
supplies the pretrained molecular graph transformer used for the whole-molecule, fingerprint,
descriptor and bond-level drug features.

| | |
| :--- | :--- |
| **Upstream** | https://github.com/lihan97/KPGT |
| **License** | Apache License 2.0 |
| **Reference** | Li, H. et al. A knowledge-guided pre-training framework for improving molecular representation learning. *Nat. Commun.* **14**, 7568 (2023). |
| **Paths here** | `src/fragvc_p/kpgt_runtime/src/model/light.py`, `src/fragvc_p/kpgt_runtime/src/data/{collator,featurizer,finetune_dataset}.py`, `src/fragvc_p/kpgt_runtime/src/model_config.py`, `src/fragvc_p/kpgt_runtime/src/data/descriptors/` |
| **Modified** | Yes, see below |

Modifications made for FragVC-P, relative to the upstream `main` branch:

- `src/model/light.py` adds `LiGhTPredictor.generate_node_feats()`, which returns the per-triplet
  representations before mean pooling so that bond-level tokens can be read out. The upstream
  forward paths are unchanged.
- `src/data/collator.py` keeps only the fine-tuning collator; the pre-training collator and its
  masking routines are removed.
- `src/data/featurizer.py` keeps only the components used at inference time.
- `src/model_config.py` is unchanged.

`src/fragvc_p/kpgt_runtime/kpgt_embedder.py` is FragVC-P code and is covered by the MIT License.
The KPGT checkpoint (`base.pth`, distributed here as `kpgt_base.pth` on Zenodo) is a model weight
file obtained from the KPGT authors and is not covered by this repository's license.

Apache License 2.0, section 4, requires that the upstream `LICENSE` text travel with redistributed
copies. A verbatim copy is kept at `src/fragvc_p/kpgt_runtime/LICENSE`.

## descriptastorus (BSD 3-Clause)

`src/fragvc_p/kpgt_runtime/src/data/descriptors/` originates from the descriptastorus project of
Novartis Institutes for BioMedical Research, reaching this repository through KPGT. The files
retain their original copyright headers.

| | |
| :--- | :--- |
| **Upstream** | https://github.com/bp-kelley/descriptastorus |
| **License** | BSD 3-Clause, Copyright (c) 2018-2021 Novartis Institutes for BioMedical Research Inc. |
| **Paths here** | `src/fragvc_p/kpgt_runtime/src/data/descriptors/{DescriptorGenerator,rdDescriptors,rdNormalizedDescriptors,dists}.py` |

The copyright headers in those files are the authoritative notice and must not be removed.

## Data resources

Input data are not redistributed under this repository's license. Each resource keeps the terms of
its provider, and [docs/DATA.md](docs/DATA.md) lists them with their access points.
