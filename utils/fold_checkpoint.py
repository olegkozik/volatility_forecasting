"""Atomic, configuration-scoped monthly fold checkpoints.

Only trusted local checkpoint directories should be read: files are pickled to
preserve pandas timestamps, full-precision metrics and forecast series.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import re
import tempfile

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

CACHE_FORMAT = 'monthly-fold-params-only-v1'


def frame_digest(frame: pd.DataFrame) -> str:
    """Hash values, row order, timestamps, column names and dtypes."""
    hashed = pd.util.hash_pandas_object(frame, index=True, categorize=False)
    digest = sha256()
    digest.update(hashed.to_numpy(dtype='uint64', copy=False).tobytes())
    digest.update(str(tuple(frame.columns)).encode())
    digest.update(str(tuple(map(str, frame.dtypes))).encode())
    digest.update(str(frame.shape).encode())
    return digest.hexdigest()


def _jsonable(value):
    """Deterministic encoding of sklearn parameters, including selectors.

    Plain repr() embeds memory addresses for function selectors inside
    ColumnTransformer / Pipeline. ASLR changes those addresses on every
    Python start, making otherwise identical fold caches impossible to load.
    """
    if isinstance(value, (str, int, bool, float)) or value is None:
        return value
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return {"__ndarray__": _jsonable(value.tolist()),
                "dtype": str(value.dtype), "shape": list(value.shape)}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in sorted(value.items())}
    if isinstance(value, BaseEstimator):
        return {
            "__estimator__": f"{type(value).__module__}.{type(value).__qualname__}",
            "params": _jsonable(value.get_params(deep=False)),
        }
    if isinstance(value, type):
        return {"__type__": f"{value.__module__}.{value.__qualname__}"}
    if callable(value):
        module = getattr(value, '__module__', None)
        qualname = getattr(value, '__qualname__', None)
        if module and qualname:
            return {"__callable__": f"{module}.{qualname}"}
        # Callable instances with custom __call__ should be represented by
        # their class; custom state must be a declared estimator parameter.
        return {"__callable_type__":
                f"{type(value).__module__}.{type(value).__qualname__}"}
    if isinstance(value, Path):
        return str(value)
    return repr(value)


def _component(value):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value))


class FoldCheckpoint:
    """Atomic monthly checkpoints keyed by effective model parameters."""

    def __init__(self, *, root, sym, resolution, stage, algorithm, template,
                 frame_hash, feature_schema, experiments, selected_experiment,
                 collect_predictions, test_start, test_end):
        context = {
            'format': CACHE_FORMAT, 'training_version': 2, 'data': frame_hash,
            'definitions': feature_schema, 'features': experiments,
            'symbol': str(sym),
            'resolution': str(resolution),
            'stage': str(stage),
            'algorithm': str(algorithm),
            'estimator_class': f'{type(template).__module__}.{type(template).__qualname__}',
            'estimator_params': _jsonable(template.get_params(deep=True)),
            'selected_experiment': selected_experiment,
            'collect_predictions': bool(collect_predictions),
        }
        payload = json.dumps(context, ensure_ascii=True, sort_keys=True,
                             separators=(',', ':'), allow_nan=False)
        self.fingerprint = sha256(payload.encode('utf-8')).hexdigest()
        self.directory = (Path(root) / 'data' / 'fold_checkpoints'
                          / f'{_component(sym)}_{_component(resolution)}'
                          / _component(stage) / _component(algorithm)
                          / self.fingerprint[:20])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.context = context

    def _path(self, spec):
        return self.directory / f'{_component(spec[0])}.pkl'

    def load(self, spec):
        path = self._path(spec)
        if not path.exists():
            return None
        try:
            with path.open('rb') as handle:
                saved = pickle.load(handle)
            if (saved.get('fingerprint') != self.fingerprint
                    or tuple(saved.get('spec', ())) != tuple(spec)
                    or saved.get('result', (None,))[0] != spec[0]):
                raise ValueError('checkpoint context/spec does not match')
            return saved['result']
        except (OSError, EOFError, pickle.UnpicklingError, ValueError,
                TypeError, KeyError, AttributeError) as exc:
            print(f'Checkpoint unusable, recomputing {path}: {exc}', flush=True)
            return None

    def save(self, spec, result):
        path = self._path(spec)
        fd, temporary = tempfile.mkstemp(dir=self.directory,
                                         prefix=f'.{path.stem}_', suffix='.tmp')
        try:
            with os.fdopen(fd, 'wb') as handle:
                pickle.dump({
                    'fingerprint': self.fingerprint,
                    'spec': spec,
                    'result': result,
                }, handle, protocol=pickle.HIGHEST_PROTOCOL)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
