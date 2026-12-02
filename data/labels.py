"""Shared label validation, target encoding and workbook I/O.

Training reads plain label tables or a saved run's dataset snapshot through
load_workbook(). Target encoding happens after the saved patient split is read;
this module never chooses new train/validation/test assignments.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from auto_qc.CNN.utils import ROOT, read_config
from data.tools import LOCAL_FOLDERS, require_file, root_input, SOURCE_FILENAMES

VOTES = [f'target_grade_{k}' for k in range(1, 6)]
ORDINAL = [f'target_above_grade_{k}' for k in range(1, 5)]
KINDS = ('hard_ganaav', 'hard_shane', 'ceiling_mean', 'exact_mean', 'soft_categorical', 'ordinal')


def label_metadata(metadata):
    """Keep the source paths and label rules needed to understand a dataset."""
    fields = ('schema', 'grade_order', 'held_out_project', 'source_exclusions',
              'ratings_file', 'graders', 'target_kind', 'mean_missing_policy',
              'label_rule', 'resolved_split')
    result = {key: metadata[key] for key in fields if key in metadata}
    if 'sources' in metadata:
        result['sources'] = {role: {key: spec[key] for key in ('path', 'sheet') if key in spec}
                             for role, spec in metadata['sources'].items()}
    if 'variants' in metadata:
        result['variants'] = {name: {key: spec[key] for key in
            ('target_kind', 'graders', 'mean_missing_policy', 'label_rule') if key in spec}
            for name, spec in metadata['variants'].items()}
    return result


def image_key(value):
    """Remove the folder/extension, retaining every image-variant suffix."""
    text = str(value).strip().replace('\\', '/')
    path = Path(text)
    return path.stem if path.suffix.lower() in ('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp') else path.name


def canonical_graders(columns):
    """Normalize source column names to the grader names used by training."""
    return ['ganaav_grade' if c == 'previousStudent_grade' else c for c in columns]


def canonical_columns(frame):
    """Return a copy with consistent grader names and train/validation split aliases."""
    frame = frame.copy()
    if 'previousStudent_grade' in frame:
        if 'ganaav_grade' in frame and not np.allclose(pd.to_numeric(frame.ganaav_grade, errors='coerce'),
                pd.to_numeric(frame.previousStudent_grade, errors='coerce'), equal_nan=True):
            raise ValueError('Conflicting ganaav / previousStudent aliases')
        frame = frame.rename(columns={'previousStudent_grade': 'ganaav_grade'}) if 'ganaav_grade' not in frame else frame.drop(columns='previousStudent_grade')
    if 'split' not in frame and 'mode' in frame:
        frame['split'] = frame['mode']
    if 'split' in frame:
        frame['split'] = frame['split'].replace({'val': 'validation'})
        frame['mode'] = frame['split'].replace({'validation': 'val'})
    return frame


def ratings_array(frame, graders):
    """Return selected integer grades as a float array with NaN for missing votes.

    Require unique existing grader columns. Reject nonempty values outside
    integer grades 1-5, including booleans, rather than treating them as missing.
    """
    graders = canonical_graders(graders)
    if not graders or len(set(graders)) != len(graders) or not set(graders).issubset(frame.columns):
        raise ValueError('Select unique existing grader columns')
    arrays = []
    for name in graders:
        raw = frame[name]
        missing = raw.isna() | raw.astype(str).str.strip().eq('')
        values = pd.to_numeric(raw.where(~missing), errors='coerce')
        invalid = ~missing & (~values.isin(range(1, 6)) | raw.map(lambda v: isinstance(v, (bool, np.bool_))))
        if invalid.any():
            raise ValueError(f'Invalid integer 1..5 rating in {name}: {frame.loc[invalid, "image_id"].tolist()[:5]}')
        arrays.append(values.to_numpy(dtype=float))
    return np.stack(arrays, axis=1)


def generate_targets(frame, kind, graders, mean_missing_policy='require_all'):
    """Encode selected ratings without changing the rows or saved split.

    Missing ratings contribute no votes. Paired means require both grades;
    multigrader means can use all available grades. Rounded means use ceiling,
    not nearest-integer rounding. Ordinal targets are fractions above grades 1-4.
    """
    if kind not in KINDS:
        raise ValueError(f'Unsupported target kind: {kind}')
    result = canonical_columns(frame)
    graders = canonical_graders(graders)
    ratings = ratings_array(result, graders)
    counts = np.isfinite(ratings).sum(1)
    votes = np.stack([(ratings == k).sum(1) for k in range(1, 6)], axis=1)
    votes = np.divide(votes, counts[:, None], out=np.full_like(votes, np.nan, dtype=float), where=counts[:, None] > 0)
    result[VOTES] = votes
    result[ORDINAL] = np.stack([votes[:, k:].sum(1) for k in range(1, 5)], axis=1)
    result['target_binary_unacceptable'] = result[ORDINAL[1]]
    result['rating_count'] = counts
    result['eligible'] = counts > 0
    if kind in ('ceiling_mean', 'exact_mean'):
        if mean_missing_policy not in ('require_all', 'available'):
            raise ValueError('Explicit mean missing-rating policy required')
        result['eligible'] = counts == len(graders) if mean_missing_policy == 'require_all' else counts > 0
        mean = np.divide(np.nansum(ratings, axis=1), counts, out=np.full(len(frame), np.nan), where=counts > 0)
        result['target_mean_grade'] = mean
        if kind == 'ceiling_mean':
            result['target_grade'] = np.ceil(mean)
    elif kind in ('hard_ganaav', 'hard_shane'):
        if graders != (['ganaav_grade'] if kind == 'hard_ganaav' else ['shane_grade']):
            raise ValueError('Hard target grader does not match kind')
        result['target_grade'] = ratings[:, 0]
    if 'target_grade' in result:
        result['target_class_index'] = result.target_grade - 1
        result['image_grading'] = result.target_grade
    elif kind == 'exact_mean':
        result['image_grading'] = result.target_mean_grade
    result['target_kind'] = kind
    result['exclusion_reason'] = np.where(result.eligible, '', 'missing required selected ratings')
    target_names = VOTES + ORDINAL + ['target_binary_unacceptable', 'target_mean_grade', 'target_grade', 'target_class_index']
    for name in set(target_names) & set(result):
        result.loc[~result.eligible, name] = np.nan
    return result


def validate_records(frame, check_files=False, held_out='VISUS-NHP'):
    """Reject duplicate images, inconsistent IDs and patient leakage between splits."""
    required = ['image_id', 'image_path', 'patient_id', 'project', 'project_site', 'split']
    if frame.empty or not set(required).issubset(frame):
        raise ValueError('Explicit image/patient/project/site/split records required before patching')
    if frame[required].isna().any().any() or frame[required].astype(str).apply(lambda c: c.str.strip().eq('')).any().any():
        raise ValueError('Empty identity / split metadata')
    if frame.image_id.duplicated().any() or frame.image_path.map(lambda p: str(Path(p).resolve()).casefold()).duplicated().any():
        raise ValueError('Duplicate image ID or path')
    if not frame.image_id.eq(frame.image_path.map(image_key)).all():
        raise ValueError('Image ID/path mismatch; preserve full variant suffixes')
    if not frame.split.isin(('train', 'validation', 'test')).all() or frame.groupby('patient_id').split.nunique().gt(1).any():
        raise ValueError('Invalid split or patient overlap')
    if not frame.patient_id.eq(frame.image_id.str.split('_').str[:3].str.join('_')).all():
        raise ValueError('Patient identity differs from original filename crosswalk')
    if held_out:
        # Source exports use both VISUS and VISUS-NHP for the held-out project.
        projects = ('VISUS', 'VISUS-NHP') if held_out in ('VISUS', 'VISUS-NHP') else (held_out,)
        if frame.loc[frame.project.isin(projects), 'split'].ne('test').any():
            raise ValueError(f'{held_out} must remain held out')
    if check_files and not frame.image_path.map(lambda p: Path(p).is_file()).all():
        missing = frame.loc[~frame.image_path.map(lambda p: Path(p).is_file()), 'image_path'].iloc[0]
        raise FileNotFoundError(f'Missing image. Expected file: {missing}')


def save_workbook(path, frame, metadata):
    """Save a new dataset snapshot and its label metadata; refuse overwrites."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    metadata = label_metadata(metadata)
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        frame.to_excel(writer, index=False, sheet_name='dataset')
        pd.DataFrame({'key': list(metadata), 'value': [json.dumps(v, allow_nan=False) for v in metadata.values()]}).to_excel(writer, index=False, sheet_name='metadata')


def load_label_workbook(path, check_files=False, target_kind=None, graders=None, local_root=None):
    """Join a plain label workbook to saved patient assignments and encode targets.

    Use local_root to relocate working inputs when supplied. Read original
    multigrader values from the generated ratings table, not reference grades
    carried in patient_split.csv. Check IDs, label-table consistency and patient
    separation, then return the frame and metadata. No split is regenerated.
    """
    path = Path(path)
    manifest = label_metadata(read_config(require_file(path.parent / SOURCE_FILENAMES['manifest'], 'dataset manifest')))
    spec = manifest['variants'][path.name]
    if manifest['schema'] != 'autoqc_labels_v1':
        raise ValueError('Unsupported label workbook schema')
    kind = target_kind or spec['target_kind']
    selected = canonical_graders(graders if graders is not None else spec['graders'])
    if path.name == manifest['ratings_file']:
        if kind not in ('ordinal', 'soft_categorical', 'exact_mean'):
            raise ValueError('Multigrader labels require an explicit supported target encoding')
        if not selected or not set(selected).issubset(manifest['graders']):
            raise ValueError('Select reviewers present in the multigrader table')
    elif kind != spec['target_kind'] or selected != spec['graders']:
        raise ValueError('Requested target encoding/graders differ from label table')
    split_spec = manifest['sources']['split']
    split_path = (root_input(local_root, 'split') if local_root is not None else ROOT / split_spec['path'])
    require_file(split_path, 'saved patient split (copy the original; do not regenerate it)')
    frame = canonical_columns(pd.read_csv(split_path))
    fields = ['image_id', 'image_path', 'patient_id', 'project', 'project_site', 'split']
    frame = frame[fields].sort_values('image_id').reset_index(drop=True)
    ratings_path = path.parent / manifest['ratings_file']
    ratings = pd.read_excel(ratings_path, sheet_name='labels')
    if list(ratings.columns) != ['image_filename', *manifest['graders']]:
        raise ValueError('Unexpected multigrader columns')
    ratings['image_id'] = ratings.image_filename.map(image_key)
    if ratings.image_id.duplicated().any() or set(ratings.image_id) != set(frame.image_id):
        raise ValueError('Multigrader IDs must exactly match the saved population')
    aligned = ratings.set_index('image_id').reindex(frame.image_id)
    frame[manifest['graders']] = aligned[manifest['graders']].to_numpy()
    ratings_array(frame, manifest['graders'])
    frame['image_filename'] = frame.image_path
    frame = generate_targets(frame, kind, selected, spec['mean_missing_policy'])
    validate_records(frame, check_files and local_root is None, manifest['held_out_project'])
    labels = pd.read_excel(path, sheet_name='labels')
    expected = pd.DataFrame({'image_filename': frame.image_path.map(lambda p: Path(p).name)})
    if path.name == manifest['ratings_file']:
        expected[manifest['graders']] = frame[manifest['graders']]
    else:
        expected['label'] = frame['target_mean_grade' if kind == 'exact_mean' else 'target_grade']
    pd.testing.assert_frame_equal(labels, expected, check_dtype=False)
    rule = spec['label_rule'] if kind == spec['target_kind'] else {
        'exact_mean': 'exact arithmetic mean of available selected integer ratings',
        'soft_categorical': 'fraction of available selected votes for each grade 1..5; equal image weight',
    }[kind]
    metadata = dict(manifest, schema='autoqc_dataset_v1', target_kind=kind, graders=selected,
                    mean_missing_policy=spec['mean_missing_policy'], label_rule=rule)
    if local_root is not None:
        metadata['resolved_split'] = str(split_path)
        frame['image_path'] = frame.image_path.map(lambda value: str(Path(local_root) / LOCAL_FOLDERS['images'] / Path(str(value).replace('\\', '/')).name))
        validate_records(frame, check_files, manifest['held_out_project'])
    return frame, metadata


def load_workbook(path, check_files=False, *, target_kind=None, graders=None, local_root=None):
    """Return validated records and metadata from label tables or a run snapshot.

    Plain tables are joined to the saved split. Snapshots retain their own
    assignments and are checked against targets regenerated from their ratings.
    Optional target_kind/graders must agree with the saved snapshot. local_root
    relocates image paths; check_files also requires the images to exist.
    """
    require_file(path, 'dataset workbook')
    with pd.ExcelFile(path) as workbook:
        plain_labels = 'metadata' not in workbook.sheet_names
    if plain_labels:
        return load_label_workbook(path, check_files, target_kind, graders, local_root)
    frame = canonical_columns(pd.read_excel(path, sheet_name='dataset')).fillna({'exclusion_reason': ''})
    values = pd.read_excel(path, sheet_name='metadata')
    metadata = label_metadata({row.key: json.loads(row.value) for row in values.itertuples()})
    if target_kind is not None and target_kind != metadata['target_kind']:
        raise ValueError('Requested target differs from the saved dataset snapshot')
    if graders is not None and canonical_graders(graders) != metadata['graders']:
        raise ValueError('Requested graders differ from the saved dataset snapshot')
    validate_records(frame, check_files and local_root is None, metadata.get('held_out_project'))
    expected = generate_targets(frame.drop(columns=[c for c in frame if c.startswith('target_')] + ['image_grading'], errors='ignore'),
                                metadata['target_kind'], metadata['graders'], metadata.get('mean_missing_policy', 'require_all'))
    for name in [c for c in expected if c.startswith('target_') and c != 'target_kind'] + ['rating_count', 'eligible']:
        if name not in frame or not np.allclose(pd.to_numeric(frame[name]), pd.to_numeric(expected[name]), rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError(f'Workbook consumed target disagrees with source ratings: {name}')
    if local_root is not None:
        frame['image_path'] = frame.image_path.map(lambda value: str(Path(local_root) / LOCAL_FOLDERS['images'] / Path(str(value).replace('\\', '/')).name))
        validate_records(frame, check_files, metadata.get('held_out_project'))
    return frame, metadata
