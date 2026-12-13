# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Persistent application settings — a tiny, robust JSON store at the repo root.

The self-calibrating
render-time estimate keeps a per-algorithm exponential moving average of
measured/predicted render cost, and that EMA must survive across runs so the
estimate sharpens with use rather than resetting every launch.

Design goals:
  • NEVER raise into a caller. A missing / corrupt / wrong-version file returns
    fresh defaults; a write failure is swallowed (an estimate that doesn't
    persist is a far smaller problem than a crashed render).
  • Versioned. `schema_version` gates migration; a mismatch resets to defaults
    rather than trusting a stale shape.
  • Atomic writes (temp file + os.replace) so a crash mid-write can't leave a
    half-written settings.json that then fails to parse on next launch.

The file lives in a per-user, OS-appropriate config directory (macOS
Application Support / Windows %APPDATA% / XDG config), so it stays writable in a
packaged .app / installed build — a repo-root file would be read-only or
app-translocated there. The repo root is the dev
fallback. Either way it is per-machine state (calibrated to THIS computer's
speed), not source, and gitignored at the repo root for the dev case.
"""
import json
import os
import pathlib
import sys
import tempfile

SCHEMA_VERSION = 1
_APP_DIR_NAME = 'TRANSMUTATION'

# Repo root = engine/..  (this file is engine/app_settings.py) — dev fallback.
_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _user_config_dir() -> pathlib.Path:
    """OS-appropriate per-user config dir (NOT created here — see save)."""
    home = pathlib.Path.home()
    if sys.platform == 'darwin':
        return home / 'Library' / 'Application Support' / _APP_DIR_NAME
    if sys.platform.startswith('win'):
        base = os.environ.get('APPDATA')
        return (pathlib.Path(base) if base else home / 'AppData' / 'Roaming') / _APP_DIR_NAME
    base = os.environ.get('XDG_CONFIG_HOME')
    return (pathlib.Path(base) if base else home / '.config') / _APP_DIR_NAME


def _resolve_settings_path() -> pathlib.Path:
    """Choose the settings file location (no filesystem side effects)."""
    try:
        return _user_config_dir() / 'settings.json'
    except Exception:
        return _ROOT / 'settings.json'


SETTINGS_PATH = _resolve_settings_path()


def _defaults() -> dict:
    """A fresh, valid settings document. Sub-systems add their own sub-dict
    lazily via load/save; the only guaranteed key is the schema version."""
    return {'schema_version': SCHEMA_VERSION}


def load_settings() -> dict:
    """Return the persisted settings dict, or fresh defaults if the file is
    absent, unreadable, not JSON, not a dict, or a different schema version.
    Never raises."""
    try:
        with open(SETTINGS_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError):
        return _defaults()
    if not isinstance(data, dict) or data.get('schema_version') != SCHEMA_VERSION:
        # Unknown shape or a different version → don't trust it. Future real
        # migrations can branch on the old version here instead of resetting.
        return _defaults()
    return data


def save_settings(data: dict) -> bool:
    """Atomically persist `data` (stamped with the current schema version).
    Returns True on success, False on any failure — callers treat persistence
    as best-effort and must not depend on the return value for correctness.

    NEVER raises: besides OSError (read-only dir, disk
    full), json.dump on a non-serializable value raises TypeError/ValueError —
    those are caught too, so a caller's render can't be sunk by a bad settings
    write."""
    tmp = None
    try:
        out = dict(data)
        out['schema_version'] = SCHEMA_VERSION
        target = SETTINGS_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        # Temp file in the SAME directory as the target so os.replace is an
        # atomic rename on the same filesystem, then swap it into place.
        fd, tmp = tempfile.mkstemp(prefix='.settings-', suffix='.tmp',
                                   dir=str(target.parent))
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=2, sort_keys=True)
        os.replace(tmp, target)
        tmp = None          # consumed by replace — nothing to clean
        return True
    except (OSError, TypeError, ValueError):
        return False
    finally:
        # Clean an orphaned temp file from any mid-write failure.
        if tmp is not None and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
