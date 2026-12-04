"""Atomic, configuration-bound completion markers for published artifacts.

Markers are separate from monthly pickle checkpoints. A completed algorithm can
be restored without unnecessary CSV/XLSX writes, but changing its estimator or
switching from baseline to tuned validation must invalidate published outputs.
"""

import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException


EXPORT_STATE_FORMAT = 'published-experiment-artifacts-v1'


def is_current(marker, expected, *, files=(), workbook_sheets=None):
    """Return True only when a matching marker and its outputs are present.

    Workbook membership is checked because the XLSX is shared by multiple
    algorithms and may have been partially rebuilt after a stopped run.
    """
    marker = Path(marker)
    if not marker.is_file():
        return False
    for filename in files:
        path = Path(filename)
        if not path.is_file() or path.stat().st_size == 0:
            return False
    try:
        with marker.open(encoding='utf-8') as handle:
            saved = json.load(handle)
        if saved != {'format': EXPORT_STATE_FORMAT, 'state': expected}:
            return False
        for filename, names in (workbook_sheets or {}).items():
            path = Path(filename)
            if not path.is_file():
                return False
            book = load_workbook(path, read_only=True, data_only=True)
            try:
                if not set(names).issubset(book.sheetnames):
                    return False
            finally:
                book.close()
        return True
    except (OSError, ValueError, json.JSONDecodeError, KeyError,
            BadZipFile, InvalidFileException):
        # A missing, partial or malformed marker is a cache miss, not a reason
        # to skip export or to repeat expensive model fitting.
        return False


def write_state(marker, state):
    """Publish the completion marker only *after* all outputs are committed."""
    marker = Path(marker)
    marker.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(
        dir=marker.parent, prefix=f'.{marker.name}_', suffix='.tmp'
    )
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump({'format': EXPORT_STATE_FORMAT, 'state': state}, handle,
                      ensure_ascii=False, indent=2, sort_keys=True)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(filename, marker)
    finally:
        if os.path.exists(filename):
            os.unlink(filename)


def read_state(marker):
    """Read a valid marker payload; return None for missing/corrupt markers."""
    try:
        with Path(marker).open(encoding='utf-8') as handle:
            payload = json.load(handle)
        if payload.get('format') == EXPORT_STATE_FORMAT:
            return payload.get('state')
    except (OSError, ValueError, json.JSONDecodeError, AttributeError):
        pass
    return None
