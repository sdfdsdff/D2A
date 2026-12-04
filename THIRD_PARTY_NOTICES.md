# Attribution and license provenance

The root `LICENSE` is copied unchanged from the supplied BIA-based project: MIT License, Copyright (c) 2022 Alibaba-AAIG. Retain this copyright notice for substantial portions derived from BIA. The license is not rewritten to claim the current paper's authors own all upstream code.

The upstream README is preserved in `docs/upstream_BIA_README.md` for provenance. Its old installation instructions and `train.py` command are not the D2A instructions; use the root README.

| Component | Source in the supplied project | Release handling |
|---|---|---|
| Generator and base attack infrastructure | BIA project and upstream acknowledgments | Original MIT notice retained |
| Fine-grained target models and transforms | DCL_finegrained, transform | Copied code with source attribution; separate license not found in supplied subdirectory |
| Coarse target models | cifar, stl10, svhn, utee / pytorch-playground lineage | Attribution retained; standalone upstream license not found in supplied subdirectories |
| SCM/CCM implementation | DAC/model.py | Copied source; standalone DAC license not found in supplied directory |
| Experimental preparation / baseline scripts | Original root, DAC, DenseNet_train, Response | Archived as reference; not a claim that referenced third-party packages are included |

The authors should confirm the intended license for their D2A additions and recover applicable upstream notices for DCL, DAC and pytorch-playground before public redistribution. The presence of a BIA MIT file is not proof of the license of every nested project. This release does not invent missing license grants.

Datasets, the publisher PDF, and external repository contents are not automatically licensed under the source-code MIT notice. Model weights are kept as local ignored assets rather than added to a public Git history.
