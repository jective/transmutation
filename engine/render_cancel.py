# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Per-render cancellation primitives shared by /api/morph and /render/stage1.

Previously these lived inside transmutation.py as module-level state. Moved
here so the UI form-driven render path (engine/ui_routes.render_stage_1) can
also be aborted by the same /api/abort endpoint.

The token includes a progress field (set by the algorithm
inner loops; read by /api/render/progress) so the UI can show real
percent-complete instead of an indeterminate sweep. The token remains
duck-compatible with threading.Event for code that only needs
is_set() / set() / wait().

Usage:
    tok = begin_render()
    try:
        morpher = SpectralMorpher(params, cancel=tok)
        ...
    finally:
        end_render(tok)
"""
import threading


class _RenderToken(threading.Event):
    """threading.Event subclass that also carries render progress (0..1)
    and a stage label, so the UI can display real percent-complete while
    a render is in flight. All progress mutations are guarded by a
    dedicated lock so the polling endpoint never races the worker
    thread.

    Algorithm inner loops should call set_progress(frac, stage='…')
    every N iterations (e.g. every 8 frames). Callers MUST tolerate
    `cancel=None` (no token, no-op) — the existing pattern in
    engine/algorithms/base.py::check_cancel already does this.
    """

    def __init__(self):
        super().__init__()
        self._progress = 0.0
        self._stage    = ''
        self._plock    = threading.Lock()
        # Partition scaling: algorithm inner loops report a local
        # 0..1 fraction; we remap it to a global slice so that e.g.
        # the morph algorithms occupy 5–95 % of the bar while prep
        # (0–5 %) and post-mix (95–100 %) get their own slices.
        # SpectralMorpher.process calls set_partition() before each
        # major section.
        self._part_offset = 0.0
        self._part_span   = 1.0

    def set_partition(self, offset: float, span: float) -> None:
        """Configure the slice that subsequent set_progress() calls
        map into. offset+span should be <= 1.0. Reset to (0, 1) when
        the partitioned section completes."""
        with self._plock:
            try:
                self._part_offset = max(0.0, min(1.0, float(offset)))
                self._part_span   = max(0.0, min(1.0 - self._part_offset, float(span)))
            except (TypeError, ValueError):
                self._part_offset = 0.0
                self._part_span   = 1.0

    def set_progress(self, frac: float, stage: str = '') -> None:
        with self._plock:
            try:
                f = float(frac)
            except (TypeError, ValueError):
                return
            f = max(0.0, min(1.0, f))
            mapped = self._part_offset + f * self._part_span
            # Monotonic non-decreasing: never let progress walk backwards
            # within a render (multi-algo can otherwise reset the bar).
            if mapped > self._progress:
                self._progress = max(0.0, min(1.0, mapped))
            if stage:
                self._stage = str(stage)

    def get_progress(self):
        with self._plock:
            return self._progress, self._stage


_lock   = threading.Lock()
_tokens = {}  # tab_id -> _RenderToken
_LEGACY_TAB_ID = '__legacy_singleton__'


def _resolve_tab_id():
    """Read flask.g.tab_id with a sentinel fallback. Mirrors the
    equivalent in engine.ui_state so render cancellation lives
    in the same tab-scoped namespace as the state it cancels."""
    try:
        from flask import g
        tab = getattr(g, 'tab_id', None)
        if tab:
            return tab
    except Exception:
        pass
    return _LEGACY_TAB_ID


def begin_render(tab_id=None):
    """Create a fresh cancel token for the given tab and register it
    as the active render for that tab.

    Tokens are scoped per tab so tab A's ABORT button cannot
    kill tab B's render. Older tokens for the SAME tab become
    orphaned and harmless — the next morpher in that tab gets a
    fresh one, so a stale abort signal cannot bleed across renders.

    Existing callers pass no arg → flask.g.tab_id is used; no
    behaviour change for the single-tab case.
    """
    if tab_id is None:
        tab_id = _resolve_tab_id()
    tok = _RenderToken()
    with _lock:
        _tokens[tab_id] = tok
    return tok


def end_render(tok, tab_id=None):
    """Clear the active token for the given tab IF the registered
    token is still ours (i.e. nothing else has begun a render in
    the meantime)."""
    if tab_id is None:
        tab_id = _resolve_tab_id()
    with _lock:
        if _tokens.get(tab_id) is tok:
            _tokens.pop(tab_id, None)


def abort(tab_id=None):
    """Signal the currently-running render in this tab to cancel.
    Idempotent. Does not affect other tabs' renders."""
    if tab_id is None:
        tab_id = _resolve_tab_id()
    with _lock:
        tok = _tokens.get(tab_id)
    if tok is not None:
        tok.set()
        return True
    return False


def is_busy(tab_id=None):
    """True iff a render is currently registered as active for the
    given tab. Other tabs' renders are not considered."""
    if tab_id is None:
        tab_id = _resolve_tab_id()
    with _lock:
        return tab_id in _tokens


def get_active_token(tab_id=None):
    """Return the active token for the given tab (or None).
    Use this rather than reading _tokens directly so the access is
    _lock-guarded. With no arg, resolves via flask.g."""
    if tab_id is None:
        tab_id = _resolve_tab_id()
    with _lock:
        return _tokens.get(tab_id)
