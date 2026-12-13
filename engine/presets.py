# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
SPECTRAMORPHH — Preset System
Named JSON snapshots of the full UI + engine state.
User presets live in <repo>/presets in a dev checkout and in the per-user
config directory in a frozen build; factory presets always ship beside the
code. See the PRESET_DIR / FACTORY_DIR block below.
"""
import json, logging, os, glob, sys, tempfile
from datetime import datetime

from engine.modmatrix import TARGET_RANGES as _MOD_TARGETS

# ── Where presets live ───────────────────────────────────────────────────────
# The directory the code was loaded from: the repo root in a dev checkout, and
# PyInstaller's bundle root in a frozen build — which is where
# build/transmutation.spec places its `presets/factory` data entry.
_APP_ROOT = os.path.dirname(os.path.dirname(__file__))

# FACTORY presets — read-only content SHIPPED WITH THE APP, loaded
# alongside user presets and never written to by save() / delete().
#
# ⚠ Derived from __file__ INDEPENDENTLY of PRESET_DIR since 2026-08-06. It was
# `os.path.join(PRESET_DIR, 'factory')`, so moving PRESET_DIR below would have
# silently taken all eleven factory presets with it and emptied that half of
# the picker. The original nesting was historical — factory presets were added
# into a layout where users already had <repo>/presets/*.json, and nesting
# avoided moving the user files. Nothing depends on the nesting: _is_factory_path
# is a realpath/commonpath containment test against FACTORY_DIR alone, _resolve
# probes the two parents independently, and list_all/export_all glob each
# separately.
FACTORY_DIR = os.path.join(_APP_ROOT, 'presets', 'factory')

# USER presets are WRITTEN, so in a frozen build they cannot live beside the
# code: an install tree is read-only for a standard user, `_ensure()` raises at
# os.makedirs and every save() fails with PermissionError — the SAVE button
# silently stops working, with no visible cause. In a frozen build they go to
# the same per-user directory app_settings already resolves for settings.json,
# rather than a second copy of that platform logic.
#
# Gated on sys.frozen rather than moved unconditionally,
# for two reasons that both matter more than the tidiness of a
# single code path:
#   * a dev checkout keeps <repo>/presets EXACTLY as before, so there is no
#     migration question at all — the owner's existing files keep their
#     meaning, including the two that deliberately shadow same-named factory
#     presets (user-dir-first is intentional; see _resolve);
#   * a test that forgets to monkeypatch PRESET_DIR keeps writing into the
#     repo, where `git status` shows it, instead of silently polluting the real
#     ~/Library/Application Support/TRANSMUTATION of whatever machine runs the
#     suite. That failure mode has precedent here (a4cdb78).
# Known cost: the frozen branch is only exercised by a packaged run, and a dev
# tree and an installed build see different USER preset sets. Factory presets
# are identical in both.
if getattr(sys, 'frozen', False):
    from engine import app_settings as _app_settings
    PRESET_DIR = str(_app_settings._user_config_dir() / 'presets')
else:
    PRESET_DIR = os.path.join(_APP_ROOT, 'presets')

# The full mod-route source vocabulary,
# compared case-INsensitively. Routes are stored with UPPERCASE letter sources
# ('A'..'D') plus the synthetic 'LFO'/'ENV' (morph scope) and 'SRC' (fx scope) —
# see _sanitize_route in ui_routes. The old lowercase-only set {a,b,c,d} made
# _validate() drop EVERY saved mod route on preset load (a warning was logged,
# but the routes — including the newly exposed bipolar ones — were silently
# lost). Keep this aligned with _sanitize_route's accepted sources.
_VALID_MOD_SOURCES = {'a', 'b', 'c', 'd', 'lfo', 'env', 'src'}

# Log only. A route
# that cannot be restored is written to the log and nowhere else. A WARNING
# with no handler configured goes to stderr, which the windowed build points
# at transmutation.log.
_log = logging.getLogger('transmutation.presets')


def _ensure():
    os.makedirs(PRESET_DIR, exist_ok=True)


def _safe_name(name):
    return "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in name).strip() or 'preset'


def _is_factory_path(path):
    """True iff `path` resolves under FACTORY_DIR after symlink resolution."""
    try:
        if not os.path.isdir(FACTORY_DIR):
            return False
        return (os.path.commonpath([os.path.realpath(path),
                                     os.path.realpath(FACTORY_DIR)])
                == os.path.realpath(FACTORY_DIR))
    except ValueError:
        return False


def _resolve_inside(filename):
    """Resolve `filename` to an absolute path under PRESET_DIR or FACTORY_DIR,
    or return None if it would escape (path traversal / absolute path /
    symlink).

    The form value posted by the utility-bar select is the on-disk
    filename produced by save() / list_all(), so we can be strict:
    require it to match a plain basename that already exists under
    PRESET_DIR or FACTORY_DIR. User-dir wins on collision (factory acts as
    a fallback library that user saves can shadow). Refusing anything else
    closes the ../ and absolute-path holes."""
    _ensure()
    if not filename or not isinstance(filename, str):
        return None
    # Reject anything that isn't a simple basename
    base = os.path.basename(filename)
    if base != filename or base in ('', '.', '..'):
        return None
    # Reject embedded separators / null bytes / drive letters
    if any(c in filename for c in ('/', '\\', '\x00', ':')):
        return None
    # Probe user dir first, then factory — user wins on collision.
    for parent in (PRESET_DIR, FACTORY_DIR):
        if not os.path.isdir(parent):
            continue
        candidate = os.path.realpath(os.path.join(parent, base))
        root      = os.path.realpath(parent)
        # Must stay inside the parent dir after symlink resolution
        if os.path.commonpath([candidate, root]) != root:
            continue
        if os.path.exists(candidate):
            return candidate
    return None


def _validate(state: dict) -> dict:
    """
    Drop or repair preset entries that no longer match the current engine.

    - mod_routes referencing unknown targets/sources are removed (keeps loaded
      presets functional after engine rename / removal of a target).
    - The list of dropped routes is appended to state['_warnings'] so the UI
      can surface what was lost.
    """
    warnings = list(state.get('_warnings', []))
    routes = state.get('mod_routes')
    if isinstance(routes, list):
        # A route names
        # an ADDRESSABLE modulator ('LFO 1', 'ENV 2', ...) and the preset
        # carries the registry that defines it. The fixed vocabulary above
        # knew only the legacy bare names, so every such route was dropped
        # here on load — and adding an LFO from the UI auto-creates one, so
        # that was every LFO a user ever saved. Accept an id that THIS
        # preset's own `modulators` list defines; an exact match against the
        # registry, not a prefix, so 'LFO 9' with no such modulator still
        # goes.
        mods = state.get('modulators')
        mod_ids = {m.get('id') for m in mods
                   if isinstance(m, dict) and isinstance(m.get('id'), str)
                   } if isinstance(mods, list) else set()
        kept, dropped = [], []
        for r in routes:
            tgt = r.get('target') if isinstance(r, dict) else None
            src = r.get('source') if isinstance(r, dict) else None
            if tgt in _MOD_TARGETS and (
                    str(src).lower() in _VALID_MOD_SOURCES or src in mod_ids):
                kept.append(r)
            else:
                dropped.append(f"{src or '?'}→{tgt or '?'}")
        state['mod_routes'] = kept
        if dropped:
            msg = ("Preset: dropped %d mod route(s) referencing unknown source/target: %s"
                   % (len(dropped), ', '.join(dropped)))
            warnings.append(msg)
            _log.warning('%s', msg)
    if warnings:
        state['_warnings'] = warnings
    return state


def save(name, state):
    """Persist a user preset to PRESET_DIR. Factory presets are read-only
    and live in FACTORY_DIR — save() never writes there. If the
    requested filename collides with a factory preset, the user-dir write
    still proceeds and shadows the factory entry on subsequent loads
    (user-dir wins in _resolve_inside)."""
    _ensure()
    state = dict(state)
    state['_name']  = name
    state['_saved'] = datetime.now().isoformat()
    fname = _safe_name(name) + '.json'
    path  = os.path.join(PRESET_DIR, fname)
    # Atomic write. A crash / full disk mid-write
    # previously left a truncated, unparseable preset JSON (the next list/load
    # would choke on it). Write to a temp file in the SAME directory, then
    # os.replace — an atomic rename on the same filesystem. Mirrors the
    # app_settings.save_settings pattern. Failures propagate (the save route
    # surfaces them) but never leave a half-written target or orphan temp.
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(prefix='.preset-', suffix='.tmp',
                                   dir=PRESET_DIR)
        with os.fdopen(fd, 'w') as f:
            json.dump(state, f, indent=2)
        os.replace(tmp, path)
        tmp = None          # consumed by replace
    finally:
        if tmp is not None and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return {'ok': True, 'filename': fname}


def list_all():
    """List user presets (PRESET_DIR/*.json) and factory presets
    (FACTORY_DIR/*.json). Each entry carries an `is_factory` flag
    so the UI can mark factory rows. User entries come first; factory
    entries that share a filename with a user entry are skipped (the
    user entry shadows the factory one by design)."""
    _ensure()
    out = []
    seen_basenames = set()
    # User presets (flat in PRESET_DIR). FACTORY_DIR is a separate path now,
    # not a child of this one, so the non-recursive glob excludes it by
    # construction rather than by luck — but keep it non-recursive anyway: in
    # a DEV checkout the two are still nested on disk.
    for p in sorted(glob.glob(os.path.join(PRESET_DIR, '*.json'))):
        try:
            with open(p) as f:
                d = json.load(f)
            base = os.path.basename(p)
            seen_basenames.add(base)
            out.append({
                'filename':   base,
                'name':       d.get('_name', base),
                'saved':      d.get('_saved', ''),
                'mode':       d.get('mode', ''),
                'alg':        d.get('alg_mix', [d.get('mode', '')]),
                'is_factory': False,
            })
        except Exception:
            pass
    # Factory presets — only included when not shadowed by a user entry
    if os.path.isdir(FACTORY_DIR):
        for p in sorted(glob.glob(os.path.join(FACTORY_DIR, '*.json'))):
            base = os.path.basename(p)
            if base in seen_basenames:
                continue   # user version shadows factory
            try:
                with open(p) as f:
                    d = json.load(f)
                out.append({
                    'filename':   base,
                    'name':       d.get('_name', base),
                    'saved':      d.get('_saved', ''),
                    'mode':       d.get('mode', ''),
                    'alg':        d.get('alg_mix', [d.get('mode', '')]),
                    'is_factory': True,
                })
            except Exception:
                pass
    return out


def load(filename):
    """Load a preset by filename. Resolves user-dir first, then factory.
    A user preset with the same basename as a factory preset shadows the
    factory entry — the user version wins."""
    path = _resolve_inside(filename)
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    return _validate(data) if isinstance(data, dict) else data


def delete(filename):
    """Delete a user preset. Refuses to delete factory presets (read-only).
    Returns False on attempt to delete a factory file so the caller can
    surface a friendly warning if needed."""
    path = _resolve_inside(filename)
    if not path or not os.path.exists(path):
        return False
    if _is_factory_path(path):
        return False   # factory presets are read-only
    os.remove(path)
    return True


def export_all():
    """Return list of all presets as dicts for bulk export. Includes both
    user and factory entries (factory shipped-with-app presets are not
    excluded — the export captures the user's complete session state)."""
    _ensure()
    out = []
    seen_basenames = set()
    for p in sorted(glob.glob(os.path.join(PRESET_DIR, '*.json'))):
        try:
            with open(p) as f:
                out.append(json.load(f))
            seen_basenames.add(os.path.basename(p))
        except Exception:
            pass
    if os.path.isdir(FACTORY_DIR):
        for p in sorted(glob.glob(os.path.join(FACTORY_DIR, '*.json'))):
            if os.path.basename(p) in seen_basenames:
                continue
            try:
                with open(p) as f:
                    out.append(json.load(f))
            except Exception:
                pass
    return out
