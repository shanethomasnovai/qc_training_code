# AutoQC

Train retinal image-quality models with IQAnet, IQAnet4 or ResNet-18.
Run commands from the project root.

## Setup

Tested with Python 3.13.15 on Windows.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set `local_root` in [config.yaml](data/samples/config.yaml) to your data folder.
For Box Drive, make it available offline. See [data setup](data/README.md).

## Train

Edit `config.yaml` for experiments, or use `optimal_model.yaml` for the selected
IQAnet lambda-2 reference settings.

```powershell
python -m auto_qc.CNN.training --config data/samples/optimal_model.yaml --check-only
python -m auto_qc.CNN.training --config data/samples/optimal_model.yaml
```

Each dated folder in `local_root/models/` contains:

- `checkpoint.pth`
- Model-named YAML config
- `dataset.xlsx`
- `training_history.csv` and `training_history.png`
- `validation_predictions.csv` and `validation_metrics.json`

`local_root/experiment_log.xlsx` updates automatically and ranks comparable runs
by validation macro F1 with sensitivity above 90%. Close it in Excel before a
run finishes; avoid simultaneous writers. To refresh it manually:

```powershell
python -m auto_qc.CNN.experiment_log --local-root "<local_root>"
```

## Evaluate

Use the run's validation-selected threshold and a new output directory:

```powershell
python -m auto_qc.CNN.testing --run-dir "<run_folder>" --local-root "<local_root>" --output-dir "<new_output_folder>" --split test --enable-test --binary-threshold 0.594 --compact
```

`0.594` belongs to the selected seed-42 lambda-2 run; other runs can differ.
Evaluation uses the saved labels/split and images from the supplied data root.
Keep `evaluation.enable_test: false` while choosing models; do not tune on test.

Grades 1-2 are acceptable; 3-5 are unacceptable. Binary reference ties count as
acceptable; tied modal grades use the lower grade. Training retains soft votes.
Checkpoint selection uses validation loss; threshold selection happens afterwards.

Seeds support repeatability in the recorded environment. A changed split needs
fresh training and threshold selection. Existing test results are exploratory
because test has been inspected repeatedly during development.
