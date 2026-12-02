"""Select binary thresholds from saved validation predictions only."""
import numpy as np
import pandas as pd


def select_thresholds(predictions):
    """Select validation operating points from saved image probabilities.

    Use the dedicated binary head when present, otherwise summed grade-3-5
    probabilities. Return one row per policy, including maximum macro F1 with
    sensitivity strictly above 90%. Search score boundaries as well as a 0.001
    grid; prefer a readable grid threshold for identical decisions. Inputs
    must be validation predictions: this function cannot detect their split.
    """
    column = ('binary_head_p_unacceptable' if 'binary_head_p_unacceptable' in predictions
              else 'p_unacceptable')
    probabilities = predictions[column].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError('Binary probabilities must be finite and between zero and one')
    if set(predictions.binary_reference) != {'acceptable', 'unacceptable'}:
        raise ValueError('Threshold selection needs both binary reference classes')
    reference = predictions.binary_reference.eq('unacceptable').to_numpy()
    grid = np.linspace(0, 1, 1001)
    thresholds = np.unique(np.r_[grid, probabilities, np.nextafter(probabilities, 1)])
    thresholds = thresholds[(thresholds >= 0) & (thresholds <= 1)]
    predicted = probabilities[:, None] >= thresholds
    tp = (predicted & reference[:, None]).sum(0)
    tn = (~predicted & ~reference[:, None]).sum(0)
    fp = (predicted & ~reference[:, None]).sum(0)
    fn = (~predicted & reference[:, None]).sum(0)
    scores = pd.DataFrame({'threshold': thresholds, 'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
                           'sensitivity': tp / reference.sum(), 'specificity': tn / (~reference).sum(),
                           'f1': 2 * tp / (2 * tp + fp + fn), 'grid': np.isin(thresholds, grid)})
    scores['acceptable_f1'] = 2 * tn / (2 * tn + fp + fn)
    scores['macro_f1'] = (scores.f1 + scores.acceptable_f1) / 2
    # Exact score boundaries ensure no achievable operating point is missed.
    # Prefer a readable 0.001-grid value when it produces the same decisions.
    best = scores.sort_values(['f1', 'sensitivity', 'specificity', 'grid', 'threshold'],
                              ascending=[False, False, False, False, True]).iloc[0]
    sensitive = scores.loc[scores.sensitivity > .9].sort_values(
        ['specificity', 'f1', 'sensitivity', 'grid', 'threshold'],
        ascending=[False, False, False, False, True]).iloc[0]
    constrained_f1 = scores.loc[scores.sensitivity > .9].sort_values(
        ['f1', 'sensitivity', 'specificity', 'grid', 'threshold'],
        ascending=[False, False, False, False, True]).iloc[0]
    constrained_macro = scores.loc[scores.sensitivity > .9].sort_values(
        ['macro_f1', 'sensitivity', 'specificity', 'grid', 'threshold'],
        ascending=[False, False, False, False, True]).iloc[0]
    default = scores.loc[scores.threshold.eq(.5)].iloc[0]
    return pd.DataFrame([dict(policy=policy, probability_column=column, **row.drop('grid').to_dict())
                         for policy, row in [('default', default), ('maximum_validation_f1', best),
                                             ('sensitivity_above_90', sensitive),
                                             ('maximum_f1_sensitivity_above_90', constrained_f1),
                                             ('maximum_macro_f1_sensitivity_above_90', constrained_macro)]])
