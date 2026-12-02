# Data setup

Set `local_root` in [config.yaml](samples/config.yaml). Required files:

```text
<local_root>/
  images/                       Original PNGs
  labels/
    ganaav_labels.csv
    ratings.xlsx                Individual ratings on the Grades sheet
  datasets/
    patient_split.csv           Active patient assignments
```

The cohort comes from Ganaav's listing. Eight additional Shane-only VISUS images
are excluded. Training reads working data here; `data/datasets/` holds Explorer
copies for inspection.

## Label workbooks

```powershell
python -m data.tools.generate_datasets
```

This creates five workbooks and `manifest.json` in `local_root/datasets/` without
changing the split:

| Workbook | Labels |
|---|---|
| `ganaav_labels.xlsx` | Ganaav |
| `shane_labels.xlsx` | Shane |
| `shane_ganaav_average_labels.xlsx` | Exact pair mean |
| `shane_ganaav_average_rounded_labels.xlsx` | Pair mean rounded up |
| `multigrader_labels.xlsx` | Available individual ratings |

Existing builds are not overwritten. Verify one, or build changed ratings into
a new directory:

```powershell
python -m data.tools.generate_datasets --verify-existing
python -m data.tools.generate_datasets --output-dir "<new_dataset_folder>"
```

Keep rebuilt workbooks and metadata together. Target encoding happens during
loading; missing ratings contribute no vote.

## Patient split

Current split: **457 training / 102 validation / 102 test images** from
**71 / 16 / 20 patients**. Eyes and visits stay with their patient. Test is fixed,
including all 26 cohort VISUS images; every project appears in test.

```powershell
python -m data.tools.generate_patient_splits --seed 42
```

This previews the split. Seed 42 reproduces draw 81 using project/grade coverage
constraints, without model scores. The existing test assignments are required.
Add `--write` only to replace training/validation assignments; it updates both
the working CSV and Explorer copy. Changed membership requires fresh training.
Reference grades in the split CSV are for inspection; source labels supply targets.

Optional baseline/non-baseline training selections:

```powershell
python -m data.tools.generate_baseline_split
```

These lists leave validation/test and the training config unchanged.
