# CSE480 — Machine Vision
## Milestone 2: Advanced Classification and Segmentation

This package contains the Milestone 2 experiments, evaluation
artifacts, architecture diagrams and reproducibility utilities
for the Oxford-IIIT Pet Dataset.

## Final Results

| Model | Evaluation Metric | TEST Result |
|---|---|---:|
| M1 Frozen Swin-Tiny + K-NN | Accuracy | 90.13% |
| ResNet-50 | Accuracy | 90.00% |
| Swin-Tiny | Accuracy | 93.38% |
| EfficientNet-B0 | Accuracy | 91.96% |
| U-Net + ResNet-34 | Mean IoU | 80.79% |
| Mask R-CNN | Mask AP50 | 97.71% |
| Mask R-CNN | Mask AP50-95 | 72.21% |

The selected Swin-Tiny classifier achieved a TEST macro-F1
of approximately 0.9322.

## Notebook Execution Order

1. M2_01_Classification.ipynb
2. M2_02_Hyperparameter_Tuning.ipynb
3. M2_03_Semantic_Segmentation.ipynb
4. M2_04_Instance_Segmentation.ipynb
5. M2_05_Final_Comparison.ipynb
6. M2_06_Demonstration.ipynb

The first five notebooks contain the original experimental
implementation and require the appropriate dataset, environment
and saved model artifacts.

Their project paths can be configured through:

- CSE480_PROJECT_DIR
- CSE480_M1_DIR

The original experiment notebooks were developed in Google
Colab and retain their Colab-specific setup operations.

## CPU Demonstration

From the repository root:

```bash
pip install -r requirements-demo.txt
```

Open `notebooks/M2_06_Demonstration.ipynb`.

If necessary, set CSE480_REPO_ROOT to the repository root.

Alternatively, run the reusable evaluation module:

```bash
PYTHONPATH=src python -m milestone2.reproduce_table --root .
```

The demonstration reconstructs the validation experiment
results and independently recalculates TEST metrics from
the saved confusion matrix.

Historical execution times and experiment settings are
retained rather than measured again.

## Automated Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -p "test_m2_*.py" -v
```

## Result Artifacts

The four required result tables are located in:

results/milestone2/final_comparison/required_tables/

The six architecture diagrams are located in:

results/milestone2/final_comparison/network_architectures/

Training histories, predictions, confusion matrices and
evaluation summaries are retained in their corresponding
experiment directories.

## External Storage

See:

- data/README.md
- features/README_M2.md
- results/milestone2/CHECKPOINTS.md
- results/milestone2/external_checkpoint_manifest.csv

## Reproducibility Scope

The portable demonstration and automated evaluation tests
can run without GPU access.

Full training reproduction requires the original dataset,
compatible PyTorch and torchvision installations, pretrained
weights, the documented configuration and sufficient GPU time.

The original Milestone 1 repository contents must be preserved
when integrating this package.

## Submission Status

The final PDF report, shared checkpoint access, repository
integration and milestone tag must be completed before
final submission.
