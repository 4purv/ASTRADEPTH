import numpy as np


def metrics(prediction, reference, valid=None):
    mask = np.isfinite(prediction) & np.isfinite(reference)
    if valid is not None:
        mask &= valid
    x, y = prediction[mask].astype(float), reference[mask].astype(float)
    if len(x) < 3:
        raise ValueError('At least three overlapping valid pixels are required for validation.')
    residual = x-y
    return {'count': len(x), 'rmse': float(np.sqrt(np.mean(residual**2))),
            'mae': float(np.mean(np.abs(residual))), 'bias': float(np.mean(residual)),
            'median_error': float(np.median(residual)), 'p95_absolute_error': float(np.percentile(np.abs(residual),95)),
            'nmad': float(1.4826*np.median(np.abs(residual-np.median(residual)))),
            'pearson_r': float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-9 and y.std() > 1e-9 else None}
