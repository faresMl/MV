# CSE480 - Machine Vision

Ain Shams University | Faculty of Engineering | Fall 2026

## Project Overview

Image recognition and segmentation using the Oxford-IIIT Pet dataset.

## Milestone 1 - Classical Image Recognition

- [Implementation Notebooks](notebooks/milestone1/)
- [Original Documentation](README_M1.md)
- [Cached Features](features/)

## Milestone 2 - Advanced Classification and Segmentation

- [Implementation Notebooks](notebooks/milestone2/)
- [Source Code](src/)
- [Automated Tests](tests/)
- [Experimental Results](results/milestone2/)
- [Milestone 2 Documentation](README_M2.md)

## Quick Demonstration

| Milestone | Demonstration |
|---|---|
| Milestone 1 | [Demonstration Notebook](notebooks/milestone1/11_Milestone_1_Demo.ipynb) |
| Milestone 2 | [Demonstration Notebook](notebooks/milestone2/M2_06_Demonstration.ipynb) |

## Reproducibility

- [Dataset Split Indices](data/splits/)
- [Demonstration Requirements](requirements-demo.txt)
- [Milestone 2 Requirements](requirements-m2.txt)
- [External Model Checkpoints](results/milestone2/CHECKPOINTS.md)

## Reports

Both milestone reports will be available in the [report directory](report/)
after final submission preparation.

## Repository Structure

- `src/`: Source code.
- `tests/`: Automated tests.
- `features/`: Cached feature matrices and feature dictionary.
- `results/`: Experimental tables and figures.
- `notebooks/`: Implementation and demonstration notebooks.
- `report/`: Milestone reports.
- `data/splits/`: Shared dataset split indices.


## Verified Demonstration Notebooks

- [Milestone 1 Portable Demonstration](notebooks/milestone1/11_Milestone_1_Demo_Portable.ipynb):
  reproduces Table 1.2 using cached features and frozen configurations.
  Large feature matrices require the external artifact directory.

- [Milestone 1 Original Demonstration](notebooks/milestone1/11_Milestone_1_Demo.ipynb):
  preserved original notebook.

- [Milestone 2 Demonstration](notebooks/milestone2/M2_06_Demonstration.ipynb):
  reproduces Table 2.2 from saved evaluation artifacts.

- [Repository Validation Audit](results/validation/repository_validation_audit.csv)

Both demonstrations were successfully verified on CPU.
No additional model training is required.

### External Milestone 1 Artifacts

See `features/m1_external_artifact_manifest.csv` for
external artifact paths, file sizes, and SHA-256 hashes.

Configure `CSE480_M1_EXTERNAL_DIR` to point to the
downloaded external Milestone 1 artifact directory.

External storage access must be arranged with the project team.
