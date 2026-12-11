import numpy as np
import pandas as pd


def rank_ic(pred, target):
    """Spearman correlation with average ranks for tied values."""
    valid = np.isfinite(pred) & np.isfinite(target)
    if valid.sum() < 2:
        return float('nan')
    pred_rank = pd.Series(np.asarray(pred)[valid]).rank()
    target_rank = pd.Series(np.asarray(target)[valid]).rank()
    if pred_rank.nunique() == 1 or target_rank.nunique() == 1:
        return float('nan')
    return float(pred_rank.corr(target_rank))
