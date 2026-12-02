"""Preview or write a seeded train/validation split while preserving saved test patients."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from auto_qc.CNN.utils import ROOT, read_config
from data.labels import VOTES, canonical_columns, canonical_graders, generate_targets, image_key, validate_records
from data.tools import local_paths, require_file, root_input


SPLITS = ('train', 'validation', 'test')
FRACTIONS = np.array([0.70, 0.15, 0.15])
# Counts in Shane's reference grades: columns are grade 1 and grade 5.
EXTREME_MINIMUMS = np.array([[0, 0], [0, 3], [10, 3]])


def grade_votes(frame):
    """One image contributes one total vote, shared across its available grades."""
    if set(VOTES).issubset(frame):
        return frame[VOTES].to_numpy(dtype=float)
    return np.column_stack([frame.image_grading.eq(grade) for grade in range(1, 6)]).astype(float)


def image_features(frame):
    """Balance all grader votes, plus the requested coverage in Shane's grades."""
    reference = frame['shane_grade'] if 'shane_grade' in frame else frame['image_grading']
    return np.column_stack([np.ones(len(frame)), grade_votes(frame), reference.eq(1), reference.eq(5)]).astype(float)


def validate_split(frame, *, check_records=True):
    """Return whether size, project and grade-coverage constraints are satisfied.

    First reject invalid identities or patient leakage through validate_records.
    The internal sampler may skip that repeated check after validating its
    inputs once; it moves whole patients only. Return (valid, reason), including
    minimum grade-1/5 counts in Shane's ratings and test coverage of every project.
    """
    if check_records:
        validate_records(frame, held_out='VISUS-NHP')
    if set(frame.loc[frame.split.eq('test'), 'project']) != set(frame.project):
        return False, 'test: every project must be represented by at least one whole patient'
    votes = grade_votes(frame)
    overall = votes.mean(axis=0)
    for split, fraction in zip(SPLITS, FRACTIONS):
        part = frame.loc[frame.split.eq(split)]
        if abs(len(part) / len(frame) - fraction) > 0.02:
            return False, f'{split}: image count must be within 2 percentage points of {100*fraction:.0f}%'
        distribution = votes[frame.split.eq(split).to_numpy()].sum(axis=0)
        for grade in range(1, 6):
            if distribution[grade - 1] <= 0:
                return False, f'{split}: no grade-{grade} ratings'
        if np.abs(distribution / len(part) - overall).max() > 0.05:
            return False, f'{split}: grade proportions differ from the full dataset by over 5 percentage points'
    for index, split in enumerate(SPLITS):
        counts = image_features(frame.loc[frame.split.eq(split)]).sum(axis=0)[-2:]
        for grade, actual, minimum in zip((1, 5), counts, EXTREME_MINIMUMS[index]):
            if actual < minimum:
                return False, f'{split}: needs at least {minimum} images with reference grade {grade}'
    return True, 'Valid'


def rebalance_development(source, existing, seed=42, max_attempts=100000):
    """Return a seeded development allocation and its first valid draw number.

    source and existing must contain the same image/patient identities. Preserve
    every existing test patient, and sample validation patients within each
    development project until coverage, image-size and grade constraints pass.
    No model scores enter selection. Do not write files; raise ValueError when
    identities conflict or no valid allocation is found within max_attempts.
    """
    validate_records(existing, held_out='VISUS-NHP')
    if source.image_id.duplicated().any() or set(source.image_id) != set(existing.image_id):
        raise ValueError('Source and saved split must contain the same unique images')
    identity = existing.set_index('image_id').reindex(source.image_id)
    if not np.array_equal(identity.patient_id.to_numpy(), source.patient_id.to_numpy()):
        raise ValueError('Patient identities differ from the saved split')
    validate_records(source.assign(split='train'), held_out=None)
    fixed_test = set(existing.loc[existing.split.eq('test'), 'patient_id'])
    development = source.loc[~source.patient_id.isin(fixed_test)]
    if development.groupby('patient_id').project.nunique().gt(1).any():
        raise ValueError('Each patient must belong to one project')
    validation_fraction = FRACTIONS[1] / FRACTIONS[:2].sum()
    projects = []
    for project, group in development.groupby('project', sort=True):
        patients = np.array(sorted(group.patient_id.unique()))
        if len(patients) < 2:
            raise ValueError(f'{project}: need two development patients for project coverage')
        projects.append((project, patients))
    rng = np.random.RandomState(seed)
    for attempt in range(1, max_attempts + 1):
        validation = set()
        for _, patients in projects:
            # A fixed patient quota prevents a large project crowding out small ones.
            count = max(1, min(len(patients) - 1, round(len(patients) * validation_fraction)))
            validation.update(rng.choice(patients, size=count, replace=False))
        frame = source.copy()
        frame['split'] = np.where(frame.patient_id.isin(fixed_test), 'test',
                                  np.where(frame.patient_id.isin(validation), 'validation', 'train'))
        # Only assignments change between draws; image identities were checked once.
        valid, _ = validate_split(frame, check_records=False)
        if valid:
            before = existing.set_index('image_id').split.eq('test').sort_index()
            after = frame.set_index('image_id').split.eq('test').sort_index()
            pd.testing.assert_series_equal(before, after)
            return frame, attempt
    raise ValueError(f'No valid development allocation in {max_attempts} random draws; nothing written')


def read_source(config_path):
    """Return the Ganaav-listed image cohort with aligned grader targets.

    Read source ratings from local_root and derive patient/project IDs from full
    image names. Validate selected grades and image files before splitting;
    reference grades remain available for the split-coverage constraints.
    """
    settings = read_config(config_path)
    root, paths = local_paths(settings['local_root'], config_path)
    source = pd.read_csv(require_file(root_input(root, 'ganaav'), 'Ganaav source labels'))
    source['image_id'] = source.image_filename.map(image_key)
    parts = source.image_id.str.split('_')
    source['project'] = parts.str[0]
    source['project_site'] = parts.str[:2].str.join('_')
    source['patient_id'] = parts.str[:3].str.join('_')
    source['image_path'] = source.image_id.map(lambda value: str(Path(paths['images']) / (value + '.png')))
    source['image_grading'] = pd.to_numeric(source.image_grading, errors='raise')
    if not source.image_grading.isin(range(1, 6)).all():
        raise ValueError('Ganaav source labels must be integer grades 1-5')
    ratings = canonical_columns(pd.read_excel(require_file(root_input(root, 'ratings'), 'current ratings'),
                                              sheet_name='Grades'))
    if 'image_id' not in ratings:
        ratings['image_id'] = ratings.image_filename.map(image_key)
    if ratings.image_id.duplicated().any() or not set(source.image_id).issubset(ratings.image_id):
        raise ValueError('Current ratings must contain one row for every source image')
    graders = canonical_graders(settings['data'].get('graders',
                               [name for name in ratings if name.endswith('_grade')]))
    aligned = ratings.set_index('image_id').reindex(source.image_id)
    reference_graders = [name for name in ratings if name.endswith('_grade')]
    source[reference_graders] = aligned[reference_graders].to_numpy()
    source = generate_targets(source, 'ordinal', graders)
    if not source.eligible.all():
        raise ValueError('Every image needs at least one current selected rating')
    # Check image identities and files before drawing development assignments.
    validate_records(source.assign(split='train'), check_files=True, held_out=None)
    return source.sort_values('image_id').reset_index(drop=True)


def split_table(frame):
    """Export assignments with individual grader ratings for human reference."""
    columns = ['image_id', 'image_path', 'patient_id', 'project', 'project_site', 'split']
    graders = [name for name in frame if name.endswith('_grade') and not name.startswith('target_')]
    result = frame[columns + graders].copy()
    for name in graders:
        result[name] = result[name].astype('Int64')
    return result


def main():
    """Preview a seeded development allocation, or write it with explicit --write.

    Read the existing patient split to preserve test assignments. When writing,
    replace the working CSV and project Explorer copy through temporary files.
    Changing development membership requires fresh training.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'data/samples/config.yaml')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-attempts', type=int, default=100000)
    parser.add_argument('--write', action='store_true', help='Replace train/validation assignments; test stays fixed')
    args = parser.parse_args()
    settings = read_config(args.config)
    root, _ = local_paths(settings['local_root'], args.config)
    path = root_input(root, 'split')
    frame, attempts = rebalance_development(read_source(args.config), pd.read_csv(path),
                                            args.seed, args.max_attempts)
    print(f'Seed {args.seed}, first valid random draw {attempts}; test unchanged')
    print(pd.crosstab(frame.project, frame.split).to_string())
    if not args.write:
        print('Preview only. Use --write to update the working split and project copy.')
        return
    for destination in {path.resolve(), (ROOT / 'data/datasets/patient_split.csv').resolve()}:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix('.tmp')
        split_table(frame).to_csv(temporary, index=False)
        temporary.replace(destination)
    print('Updated working patient_split.csv and its project copy')


if __name__ == '__main__':
    main()
