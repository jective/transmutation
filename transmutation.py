#!/usr/bin/env python3
# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""TRANSMUTATION v2.1 — run with: python transmutation.py"""
import os, sys, json, traceback


# ── Windowed-build stdio ──────────────────────────────────
# The Windows app exe is built with console=False so launching it does not
# throw up a terminal. In a frozen WINDOWED app PyInstaller leaves
# sys.stdout/sys.stderr as None — there is no stream to write to — and that
# turns two ordinary things into hard startup failures:
#
#   * `sys.stdout.buffer` down in __main__ raises AttributeError on None,
#     before a single line of the app runs. No window, no console, no error:
#     the exe simply does nothing. That is what a naive console=False flip
#     gets you, and it is why this block exists rather than a one-line change.
#   * every print(), and every line werkzeug logs, raises on a None stream.
#
# So point both at a log file under the same per-user directory app_settings
# and presets already use. A beta needs its tracebacks to survive: without
# this the console=False build is undebuggable by exactly the people who hit
# the bugs. `transmutation-debug.exe` in the same folder is the console build
# for when you want it live instead.
#
# Runs at import, above the flask import, so a failure while importing the
# engine lands in the log too. Never raises: if the log cannot be opened we
# fall back to a null sink rather than take the app down over logging.
def _attach_debug_console():
    """`transmutation.exe --debug` — give the windowed build a live console.

    Replaces the separate transmutation-debug.exe that shipped briefly on
    2026-08-12. That twin shared the Analysis, so it did NOT duplicate the
    370 MB scientific stack — but each EXE embeds its own PYZ, so it still
    weighed 36 MB and pushed the installer 107.9 -> 141.9 MiB for a
    diagnostic. AllocConsole buys the same live console out of the one binary
    for nothing.

    AttachConsole(ATTACH_PARENT_PROCESS) is tried FIRST so that running
    `transmutation.exe --debug` from an existing terminal prints into THAT
    terminal, rather than flashing up a second window the user then has to
    find. AllocConsole is the fallback for a launch from Explorer or a
    shortcut, which has no parent console to borrow.

    Returns True if stdio now points at a console.
    """
    if '--debug' not in sys.argv or sys.platform != 'win32':
        return False
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        # -1 == ATTACH_PARENT_PROCESS
        if not k32.AttachConsole(-1) and not k32.AllocConsole():
            # Already had a console (console build, or inherited handles):
            # nothing to attach, and the existing streams are fine.
            return sys.stdout is not None and sys.stderr is not None
        # A console now exists, but this process started without one, so
        # Python's sys.stdout is still None — reopen onto the console device.
        sys.stdout = open('CONOUT$', 'w', encoding='utf-8',
                          errors='replace', buffering=1)
        sys.stderr = open('CONOUT$', 'w', encoding='utf-8',
                          errors='replace', buffering=1)
        return True
    except Exception:
        return False                     # never let a diagnostic break startup


def _init_windowed_stdio():
    if _attach_debug_console():
        return None                      # --debug: live console, no log file
    if sys.stdout is not None and sys.stderr is not None:
        return None                      # console build; leave streams alone
    path = None
    try:
        from engine.app_settings import _user_config_dir
        d = _user_config_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = str(d / 'transmutation.log')
        stream = open(path, 'a', encoding='utf-8', errors='replace',
                      buffering=1)        # line-buffered: survives a hard exit
    except Exception:
        class _Null:
            def write(self, _s): return 0
            def flush(self): pass
            def isatty(self): return False
        stream = _Null()
        path = None
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream
    return path


_LOG_PATH = _init_windowed_stdio()

from flask import Flask, request, jsonify

sys.path.insert(0, os.path.dirname(__file__))

# The legacy JSON API (/api/analyze, /api/morph,
# /api/preview, /api/effects, /api/devices, /api/play, /api/stop_play,
# /api/presets[/*]) was removed once the HTMX rewrite stopped using it.
# Imports that supported those handlers (numpy, soundfile, base64, io,
# threading, send_file, render_template, SpectralMorpher,
# apply_effects_chain, generate_adsr, preset_save/list_all/load/delete/
# export_all, vae_save/vae_enabled, RenderAborted) were dropped with the
# routes. The two live callers from the current UI were relocated:
#   /api/abort -> /render/abort   (action-rail ABORT RENDER button)
from engine import config as _config
from engine import ui_state as _ui_state_mod
from engine import ui_routes as _ui_routes
from engine import render_cancel as _render_cancel

app = Flask(__name__, template_folder='templates')
# Global upload ceiling reduced 2 GiB -> 512 MiB.
# Rationale: with the legacy /api/* surface gone, the only
# multipart upload paths are per-source audio drops (capped at 500 MiB
# at engine/ui_routes.py::source_action) and preset imports (capped at
# 1 MiB per file at engine/ui_routes.py::preset_action). 512 MiB sits
# 12 MiB above the per-source cap so the multipart envelope overhead
# doesn't trip the global limit, while shrinking the local-DoS surface
# from "2 GB allocation per request" to "512 MB". A single workstation
# render session loads sources in the seconds-to-minutes range; a
# 512 MiB ceiling covers any realistic audio drop and rejects the
# pathological case of an oversized upload.
app.config['MAX_CONTENT_LENGTH'] = 512 * 1024 * 1024


# ── Per-tab identity binding ──────────────────────────────
# Each browser tab carries a tab_id (generated client-side and
# persisted in sessionStorage). The id rides on every request in
# one of three places, checked in priority order:
#   1. X-TM-Tab header (HTMX configRequest hook in app_v2.js)
#   2. ?tab=<id> query param (used for non-HTMX anchor downloads
#      like the preset EXPORT route, which can't set headers)
#   3. __tm_tab__ form field (fallback for legacy multipart paths)
# When none are present, the request is treated as the legacy
# singleton — used by the initial bootstrap page-load before JS
# attaches headers, and by any non-browser caller (curl, tests).
# engine.ui_state.get_state() and engine.render_cancel.* both read
# flask.g.tab_id with the same fallback so state and cancel-token
# namespaces stay aligned.
import uuid as _uuid
from flask import g as _g
from urllib.parse import urlsplit as _urlsplit


# ── Cross-origin write guard (CSRF) ─────────────────────────────────────────
# Flask ships no CSRF protection and this app had none, so
# every state-changing route was reachable from any page the user happened to
# have open. Demonstrated, not theorised: a form-encoded POST to
# /set/algorithm carrying `Origin: https://evil.example` and no HTMX header
# returned 302 and mutated state, while the same request with a junk engine
# key returned 400 — proving the 302 came from the far side of the handler's
# validation, i.e. after the write.
#
# WHY THE SAME-ORIGIN POLICY DOES NOT ALREADY STOP THIS: it blocks READING a
# cross-origin response, not SENDING the request. `application/x-www-form-
# urlencoded` is a CORS "simple" content type, so a browser fires it with no
# preflight and no server opt-in. The attacker never sees the reply, which
# rules out data theft, but the write lands.
#
# The tab-id binding below is not a defence either: X-TM-Tab is a custom
# header and WOULD force a preflight, but _bind_tab_id falls back to the
# legacy singleton when it is absent, so an attacker simply omits it and
# lands in the same state the real UI uses.
_LOCAL_HOSTS = frozenset(('localhost', '127.0.0.1', '::1'))


def _host_port(authority):
    """(hostname, port) from a `host:port` authority. Handles [::1]:5001."""
    try:
        parts = _urlsplit('//' + authority)
        return (parts.hostname or '').lower(), parts.port
    except ValueError:
        return None, None


@app.before_request
def _reject_cross_origin_writes():
    """403 any state-changing request that a foreign page could have sent.

    Registered BEFORE _bind_tab_id so a rejected request never reaches the
    state layer at all.
    """
    if request.method in ('GET', 'HEAD', 'OPTIONS'):
        return None                      # reads are not the exposure

    # DNS-rebinding guard. Without this, an Origin check alone is bypassable:
    # an attacker points a domain they control at 127.0.0.1, and the browser
    # then considers their page same-origin with us. Pin the Host we were
    # reached on to loopback — the real UI is only ever served there.
    host_name, host_port = _host_port(request.host or '')
    if host_name not in _LOCAL_HOSTS:
        return ('Refused: unexpected Host header.\n', 403)

    origin = request.headers.get('Origin')
    if not origin:
        # ABSENT ORIGIN IS ALLOWED, AND THIS IS THE LOAD-BEARING DECISION.
        # Browsers ALWAYS send Origin on a cross-origin POST, so its absence
        # cannot be produced by an attacker's page — only by a non-browser
        # caller: curl, the test suite, batch_runner.py, tooling. Those are
        # already outside the threat model (anything that can run curl on this
        # machine can do worse), and allowing them is what lets this land
        # without touching a single template, form or test.
        return None

    origin_name, origin_port = _host_port(origin.split('//', 1)[-1])
    if origin_name not in _LOCAL_HOSTS or origin_port != host_port:
        # Same host AND same port: a different local port is a different app.
        return ('Refused: cross-origin write.\n', 403)
    return None


@app.before_request
def _bind_tab_id():
    tab = (request.headers.get('X-TM-Tab')
           or request.args.get('tab')
           or request.form.get('__tm_tab__'))
    if not tab:
        tab = _ui_state_mod._LEGACY_TAB_ID
    _g.tab_id = tab


# ── Static-asset cache-bust ──────────────────────────────────────────
# Browsers cache /static/css/*.css and /static/js/*.js aggressively. Without a
# versioned URL, a code change can be invisible until the user hard-refreshes.
# We compute one short token at module import and append it as ?v=<token> to
# every static-asset URL in templates/base.html via Jinja (`asset_v`).
import subprocess as _subprocess

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _asset_version() -> str:
    """Resolve a cache-bust version string for static assets.

    Resolution order:
      1. git rev-parse --short HEAD (dev / CI checkout).
      2. mtime of static/js/app_v2.js (PyInstaller bundle — no .git/).
      3. literal "dev" (defensive final fallback).

    Never raises; startup must not fail on cache-bust resolution.
    """
    try:
        try:
            out = _subprocess.check_output(
                ['git', 'rev-parse', '--short', 'HEAD'],
                cwd=_PROJECT_ROOT,
                stderr=_subprocess.DEVNULL,
                timeout=2,
            )
            sha = out.decode('utf-8').strip()
            if sha:
                return sha
        except Exception:
            pass

        mtime_path = os.path.join(_PROJECT_ROOT, 'static', 'js', 'app_v2.js')
        if os.path.exists(mtime_path):
            return str(int(os.path.getmtime(mtime_path)))

        return 'dev'
    except Exception:
        return 'dev'


_ASSET_VERSION = _asset_version()


@app.context_processor
def _inject_asset_version():
    # `app_v` is the RELEASE version (config.APP_VERSION, owner-set). `asset_v`
    # is the cache-buster — a commit SHA that changes on every commit. They are
    # unrelated and must not be conflated: a stale-CSS problem is asset_v's
    # business, and "which build is this?" is app_v's.
    return {'asset_v': _ASSET_VERSION, 'app_v': _config.APP_VERSION}


# The inline value-tier badge renderer, exposed to Jinja
# so templates and the /set/param OOB live-update share one implementation.
app.jinja_env.globals['lever_badge'] = _ui_routes.lever_badge_html

# The TRUE-4-WAY engine roster is DERIVED
# (registry -> which classes have a morph4; bank -> their CODEs), never spelled
# out in prose. Exposed to Jinja rather than pushed into the state dict: it is
# a computed fact about the build, not user state, and a derived key in `state`
# would leak into presets, undo snapshots and the history fingerprint.
app.jinja_env.globals['true_4way_roster'] = _ui_state_mod.true_4way_roster

# Layout/default sweep 2026-08-06 — the wizard's DETAIL ladder lights a rung by
# comparing state.fft/state.overlap to its own numbers, so a literal that drifts
# from the shipped default lights NOTHING on a fresh session, which reads as a
# broken control rather than as a default. The whole ladder is derived from
# DEFAULT_FFT / DEFAULT_OVERLAP and snapped to LEGAL_OVERLAP. Same reason as
# true_4way_roster above — derive the fact, never restate it.
app.jinja_env.globals['detail_ladder'] = _ui_state_mod.detail_ladder

# Owner ruling 2026-08-14 — the two preset MENUS must show which preset is
# loaded. Same "derive the fact, never restate it" rule as detail_ladder
# directly above: which option is selected is computed by comparing the live
# curve / recorded path against the preset tables, so a node drag makes the
# menu fall back to its placeholder instead of leaving a stale name selected.
# Storing an "active preset" field would be a second copy of the shape.
app.jinja_env.globals['active_mseg_preset'] = _ui_routes.active_mseg_preset
app.jinja_env.globals['active_xy_preset'] = _ui_routes.active_xy_preset

# IN-DOMAIN / COHERENT toggle buttons share
# one renderer between morph.html and the /set/* OOB live re-render so their
# visual state and flip-direction hx-vals can't desync after repeated clicks.


# ── Per-render cancellation ──────────────────────────────────────────────────
# Moved to engine.render_cancel so the form-driven /render/stage1 path in
# engine/ui_routes.py can share the same token machinery.
_begin_render = _render_cancel.begin_render
_end_render   = _render_cancel.end_render


# ── Routes ────────────────────────────────────────────────────────────────────
# The legacy JSON /api/* surface and its helpers
# (_read_audio, _read_audio_meta, _to_wav_b64, _waveform, _metrics,
# _normalise) were removed once the HTMX rewrite stopped using them. The
# two live callers in the current UI are relocated from /api/* into the
# canonical /render/* namespace. /api/render/progress remains the one
# /api/* exception — it's registered below via add_url_rule and delegates
# to ui_routes.render_progress; the legacy prefix is kept so the polling
# URL in app_v2.js doesn't need to change.


@app.route('/render/abort', methods=['POST'])
def abort_render():
    """Signal the currently-running render to cancel.

    Returns ok=True even if nothing is running — abort is idempotent.
    The next morph call gets a fresh token, so a stale abort cannot
    affect it. Relocated from /api/abort.
    """
    _render_cancel.abort()
    return jsonify({'ok': True})


# /render/rate (the star widget) was DELETED 2026-08-09 on owner
# instruction — the widget is gone from the UI, and a write-only
# endpoint whose only caller has been removed is not back-compat,
# it is an unreachable branch. See CHANGELOG for the full surface.


# ── Entry point ───────────────────────────────────────────────────────────────


# ── UI presentation routes ────────────────────────────────────────────────────
# All handlers live in engine/ui_routes.py; registered here to keep
# the route table in one place and avoid circular imports.

_r = _ui_routes   # alias for brevity

app.add_url_rule('/',                      'morph',            _r.morph_view,         methods=['GET'])
app.add_url_rule('/effects',               'effects',          _r.effects_view,        methods=['GET'])
app.add_url_rule('/guide',                 'guide',            _r.guide_view,          methods=['GET'])
app.add_url_rule('/set/globals',           'set_globals',      _r.set_globals,         methods=['POST'])
app.add_url_rule('/set/preprocess',        'set_preprocess',   _r.set_preprocess,      methods=['POST'])
app.add_url_rule('/set/param',             'set_param',        _r.set_param,           methods=['POST'])
app.add_url_rule('/set/engine',            'set_engine',       _r.set_engine,          methods=['POST'])
app.add_url_rule('/set/engine/mode',       'set_engine_mode',  _r.set_engine_mode,     methods=['POST'])
# /set/curve removed alongside the curve engine mode.
# The set_curve_nodes handler is also gone from engine/ui_routes.py.
app.add_url_rule('/set/mseg/segments',      'set_mseg_segments',_r.set_mseg_segments,   methods=['POST'])
app.add_url_rule('/set/mseg/preset',         'set_mseg_preset',  _r.set_mseg_preset,     methods=['POST'])
app.add_url_rule('/set/mseg/loop',          'set_mseg_loop',    _r.set_mseg_loop,       methods=['POST'])
app.add_url_rule('/set/xy/envelopes',       'set_xy_envelopes', _r.set_xy_envelopes,    methods=['POST'])
# 4-way pad path presets (2026-08-13) — the XY-pad counterpart to
# /set/mseg/preset, which 2-way has had all along. Named paths from
# engine/xy_paths.py, in normalised time so they scale with render length.
app.add_url_rule('/set/xy/preset',          'set_xy_preset',    _r.set_xy_preset,       methods=['POST'])
app.add_url_rule('/set/xy/automation',      'set_xy_automation',_r.set_xy_automation,   methods=['POST'])
app.add_url_rule('/set/device',            'set_device',       _r.set_device,          methods=['POST'])
# App-wide light/dark theme persist.
app.add_url_rule('/set/theme',             'set_theme',        _r.set_theme,           methods=['POST'])
# 2026-08-14 — the two persisted preferences that ride with auto-trim and
# ping-pong. Both 400 on an unrecognised value rather than no-opping quietly.
app.add_url_rule('/set/auto-trim',         'set_auto_trim',    _r.set_auto_trim,       methods=['POST'])
app.add_url_rule('/set/length-default',    'set_length_default', _r.set_length_default, methods=['POST'])
# Pre-morph denoise (owner request 2026-08-16) — on/off + method, app-level.
app.add_url_rule('/set/denoise',           'set_denoise',      _r.set_denoise,         methods=['POST'])
# Wizard. Batch routes
# land with the batch slice.
# Inline effects: swap the col-4 pane in place, no nav.
app.add_url_rule('/fx/card',               'fx_card',          _r.fx_card,             methods=['GET'])
# FORMANT's pre-render LSF coverage
# readout. A component resource like /fx/card: one GET, one fragment, every
# caller. It exists as its own URL rather than as part of the panel render
# BECAUSE it is the expensive part — the algorithms panel must paint without
# waiting for an analysis, so the fragment fetches itself.
app.add_url_rule('/formant/coverage',      'formant_coverage', _r.formant_coverage,    methods=['GET'])
app.add_url_rule('/wizard',                'wizard',           _r.wizard_view,         methods=['GET'])
app.add_url_rule('/wizard/step',           'wizard_step',      _r.wizard_step,         methods=['POST'])
app.add_url_rule('/wizard/fx_preset',      'wizard_fx_preset', _r.wizard_fx_preset,    methods=['POST'])
app.add_url_rule('/wizard/batch/load',     'batch_load',       _r.batch_load,          methods=['POST'])
app.add_url_rule('/wizard/batch/match',    'batch_match',      _r.batch_match,         methods=['POST'])
app.add_url_rule('/wizard/batch/pair/<int:i>/toggle', 'batch_pair_toggle', _r.batch_pair_toggle, methods=['POST'])
app.add_url_rule('/wizard/batch/passes',   'batch_passes',     _r.batch_passes,        methods=['POST'])
app.add_url_rule('/wizard/batch/length',   'batch_set_length', _r.batch_set_length,    methods=['POST'])
app.add_url_rule('/wizard/batch/start',    'batch_start',      _r.batch_start,         methods=['POST'])
app.add_url_rule('/wizard/batch/abort',    'batch_abort',      _r.batch_abort,         methods=['POST'])
app.add_url_rule('/api/batch/progress',    'batch_progress',   _r.batch_progress,      methods=['GET'])
app.add_url_rule('/wizard/batch/download', 'batch_bundle',     _r.batch_bundle,        methods=['GET'])
app.add_url_rule('/render/history/<int:ordinal>/restore', 'restore_render_history',
                 _r.restore_render_history, methods=['POST'])
# The two immutable render-comparison slots.
# The generation log restores SETTINGS and deliberately keeps no audio, so
# these are the routes that hold the audio itself and switch between the two.
app.add_url_rule('/render/slots/<which>/hold',  'hold_render_slot',
                 _r.hold_render_slot,  methods=['POST'])
app.add_url_rule('/render/slots/<which>/clear', 'clear_render_slot',
                 _r.clear_render_slot, methods=['POST'])
app.add_url_rule('/render/slots/audition',      'set_slot_audition',
                 _r.set_slot_audition, methods=['POST'])
app.add_url_rule('/render/slots/blind',         'set_slot_blind',
                 _r.set_slot_blind,    methods=['POST'])
app.add_url_rule('/render/slots/preview',       'preview_render_slot',
                 _r.preview_render_slot, methods=['GET'])
app.add_url_rule('/fx/source/set',         'set_fx_source',    _r.set_fx_source,       methods=['POST'])
app.add_url_rule('/output/view',           'set_output_view',  _r.set_output_view,     methods=['POST'])
app.add_url_rule('/output/send/<which>',   'send_output',      _r.send_output,         methods=['POST'])
# POST-only: history entries poisoned by pre-fix boosted POSTs (see base.html
# hx-push-url) replay as GET on refresh/back. The 405 errorhandler below bounces
# a PLAIN GET home (302) while keeping the 405 for an HTMX GET, so a genuinely
# mis-wired hx-get still fails loudly (supersedes the
# earlier GET-allowed route that redirected unconditionally and swallowed the
# HTMX-GET failure signal).
app.add_url_rule('/source/<id>',           'source_action',    _r.source_action,       methods=['POST'])
app.add_url_rule('/source/<id>/play',      'source_play',      _r.source_play,         methods=['POST'])
# Analyze Sources + Level Match (2026-06-19) — pairwise Sources-panel utilities.
# HTMX-first (no legacy /api/*); handlers in engine/ui_routes.py.
app.add_url_rule('/source/level_match',    'level_match_sources', _r.level_match_sources, methods=['POST'])
app.add_url_rule('/source/analyze',        'analyze_sources',  _r.analyze_sources,     methods=['POST'])
app.add_url_rule('/source/analyze/apply',  'apply_analysis_recommendation', _r.apply_analysis_recommendation, methods=['POST'])
app.add_url_rule('/undo',                  'undo_last_action', _r.undo_last_action, methods=['POST'])
app.add_url_rule('/redo',                  'redo_last_action', _r.redo_last_action, methods=['POST'])
app.add_url_rule('/source/analyze/undo',   'undo_last_analysis', _r.undo_last_analysis, methods=['POST'])
app.add_url_rule('/render/stage1',         'render_stage_1',   _r.render_stage_1,      methods=['POST'])
app.add_url_rule('/render/stage2',         'render_stage_2',   _r.render_stage_2,      methods=['POST'])
# The ONE render route, built alongside the two above and
# deliberately UNWIRED: no template posts here. Registered so it is reachable
# for tests and by URL.
app.add_url_rule('/render',                'render_one',       _r.render_one,          methods=['POST'])
app.add_url_rule('/api/render/progress',   'render_progress',  _r.render_progress,     methods=['GET'])
app.add_url_rule('/render/stage1/preview', 'preview_stage_1',  _r.preview_stage_1,     methods=['GET'])
app.add_url_rule('/render/stage1/save',    'save_stage_1',     _r.save_stage_1,        methods=['GET'])
app.add_url_rule('/render/stage2/preview', 'preview_stage_2',  _r.preview_stage_2,     methods=['GET'])
app.add_url_rule('/render/stage2/save',    'save_stage_2',     _r.save_stage_2,        methods=['GET'])
app.add_url_rule('/transport',             'transport',        _r.transport,           methods=['POST'])
app.add_url_rule('/fx/add',                'add_fx',           _r.add_fx,              methods=['POST'])
app.add_url_rule('/fx/add/<effect_type>', 'add_fx_typed',     _r.add_fx_typed,        methods=['POST'])
app.add_url_rule('/fx/<id>/reorder',     'reorder_fx',       _r.reorder_fx,          methods=['POST'])
app.add_url_rule('/fx/<id>/toggle',        'toggle_fx',        _r.toggle_fx,           methods=['POST'])
app.add_url_rule('/fx/<id>/remove',        'remove_fx',        _r.remove_fx,           methods=['POST'])
app.add_url_rule('/fx/<id>/params',        'set_fx_params',    _r.set_fx_params,       methods=['POST'])
# Algorithms 3-slot picker. Distinct from /set/param
# (which is 204-no-repaint); the slot route mutates membership and
# returns the algorithms-panel fragment.
# Single-algorithm picker (Algorithm-picker reshape) — sets THE single morph
# engine (mix=1, others cleared) and returns the algorithms-panel fragment.
app.add_url_rule('/set/algorithm',         'set_algorithm',    _r.set_algorithm,       methods=['POST'])
app.add_url_rule('/modroute/add',          'add_modroute',     _r.add_modroute,        methods=['GET', 'POST'], defaults={'scope': 'morph'})
app.add_url_rule('/modroute/<i>/set',      'set_modroute',     _r.set_modroute,        methods=['POST'], defaults={'scope': 'morph'})
app.add_url_rule('/modroute/<i>/delete',   'delete_modroute',  _r.delete_modroute,     methods=['POST'], defaults={'scope': 'morph'})
# Effects-page matrix shares the handlers.
app.add_url_rule('/fx/modroute/add',       'add_fx_modroute',  _r.add_modroute,        methods=['GET', 'POST'], defaults={'scope': 'fx'})
app.add_url_rule('/fx/modroute/<i>/set',   'set_fx_modroute',  _r.set_modroute,        methods=['POST'], defaults={'scope': 'fx'})
app.add_url_rule('/fx/modroute/<i>/delete','delete_fx_modroute', _r.delete_modroute,   methods=['POST'], defaults={'scope': 'fx'})
# The addressable-modulator registry (shared by both
# matrix stores; see ui_routes._modulators).
app.add_url_rule('/modulator/add/<kind>',  'add_modulator',    _r.add_modulator,       methods=['GET', 'POST'])
app.add_url_rule('/modulator/<mid>/set',   'set_modulator',    _r.set_modulator,       methods=['POST'])
app.add_url_rule('/modulator/<mid>/delete','delete_modulator', _r.delete_modulator,    methods=['POST'])
app.add_url_rule('/preset/action',         'preset_action',    _r.preset_action,       methods=['POST'])
app.add_url_rule('/preset/export',         'preset_export',    _r.preset_export,       methods=['GET'])
# Server quit (Mac .app / Windows .exe can't be quit
# from a menu yet; this lets the in-browser QUIT button stop the
# process cleanly instead of forcing Activity Monitor / Task Manager).
app.add_url_rule('/shutdown',              'shutdown',         _r.shutdown,            methods=['POST'])


# 405 safety net (2026-07-11) — boosted POST forms used to push their action
# URL (/source/a, /wizard/step, …) into browser history, so refresh/back
# replayed it as a GET against a POST-only route. Templates now pin
# hx-push-url="false", but history entries written before that fix persist
# in the owner's browser. Plain-browser GETs bounce home; HTMX/non-GET
# requests keep the 405 so a genuinely mis-wired hx-get still fails loudly.
@app.errorhandler(405)
def _method_not_allowed(err):
    from flask import redirect
    if request.method == 'GET' and not request.headers.get('HX-Request'):
        return redirect('/')
    return err


def _hard_exit(signum=None, frame=None):
    """Quit NOW, the same way the QUIT button does.

    Owner report 2026-08-06: Ctrl-C in the terminal during a 4-way render
    hung, and a second Ctrl-C produced

        Exception ignored in: <module 'threading' ...>
          File ".../concurrent/futures/thread.py", line 31, in _python_exit
            t.join()
        KeyboardInterrupt

    `engine.algorithms.base` builds a process-lifetime ThreadPoolExecutor at
    import. Its workers are NON-DAEMON, and the class registers an atexit hook
    that join()s every one of them at interpreter shutdown. A worker already
    inside a numpy frame cannot be interrupted — `_ola()`'s cancel check runs
    in the SUBMITTING thread, between futures — so the join blocked until the
    render finished, and the second Ctrl-C landed inside the atexit handler.

    The app already knew the answer and applied it in one exit path only: the
    QUIT route uses os._exit(0) precisely because it is "immune to Flask's
    threaded request handling holding the interpreter open". Meanwhile the
    startup banner promises "Press Ctrl+C to quit" and that path got no such
    treatment. This routes both signals through the same door.

    Exit code 0, not the conventional 130: Ctrl-C is this app's DOCUMENTED
    quit gesture, not an abnormal termination, and the QUIT button it now
    matches exits 0. os._exit skips atexit entirely, which is the point —
    the atexit hook is the thing that hangs.
    """
    # Best-effort, exactly as the QUIT route does it: don't leave a dangling
    # sounddevice stream behind the dead process.
    try:
        import sounddevice as _sd
        _sd.stop()
    except Exception:
        pass
    # The terminal is mid-line after "^C"; leave the prompt somewhere sane.
    try:
        sys.stdout.write('\n')
        sys.stdout.flush()
    except Exception:
        pass
    os._exit(0)


def _install_signal_handlers():
    """Route SIGINT/SIGTERM to _hard_exit. Returns the signals actually bound.

    Everything here is defensive because this must not be the reason a
    Windows build fails to start: signal.signal raises ValueError off the
    main thread, and the available signal set differs per platform.
    """
    import signal as _signal
    bound = []
    for _name in ('SIGINT', 'SIGTERM'):
        _sig = getattr(_signal, _name, None)
        if _sig is None:
            continue
        try:
            _signal.signal(_sig, _hard_exit)
            bound.append(_name)
        except (ValueError, OSError, RuntimeError):
            pass
    return bound


# ── One copy, one server ───────────────
# The launcher used a fixed port, treated "something answers on 5001" as "our
# server is up", and ignored a failed bind. So a second launch attached its
# window to the FIRST copy's server (two windows silently sharing one
# session), and any other program already on 5001 was loaded into the app
# window as if it were the app.
#
# Three parts, all here so they can be imported and tested without launching:
#   * 5001 stays the default and is left only when it is taken;
#   * "taken" is asked two ways, because on Windows a second bind to a port
#     another process is listening on CAN SUCCEED (SO_REUSEADDR there means
#     share, not "reuse after close") — so we also ask whether anything
#     answers;
#   * the window opens only once the server answering on the chosen port has
#     proved it is THIS process, with a token minted per launch.
#
# A SECOND LAUNCH OPENS ITS OWN WORKING COPY on the next free port, with its
# own session, rather than bringing the first window forward. Raising another
# process's window needs per-platform window plumbing this app does not have,
# and a second window onto the same session is the defect being removed.
import secrets as _secrets

_DEFAULT_PORT = 5001
_PORT_TRIES = 20
_INSTANCE_TOKEN = _secrets.token_hex(16)


@app.route('/instance', methods=['GET'], endpoint='instance')
def _instance():
    """This launch's token. Not a secret: it identifies, it does not
    authorise — the launcher compares it with its own to tell its server
    from another program's on the same port."""
    resp = jsonify({'instance': _INSTANCE_TOKEN})
    resp.headers['Cache-Control'] = 'no-store'
    return resp


def _port_answers(port, timeout=0.25):
    """True if anything accepts a connection on `port` on this machine.
    Both loopback families: the window is opened on `localhost`, which a
    browser may resolve to ::1 first."""
    import socket as _socket
    for family, addr in ((_socket.AF_INET, '127.0.0.1'),
                         (_socket.AF_INET6, '::1')):
        try:
            sock = _socket.socket(family, _socket.SOCK_STREAM)
        except OSError:
            continue
        try:
            sock.settimeout(timeout)
            sock.connect((addr, port))
            return True
        except OSError:
            pass
        finally:
            sock.close()
    return False


def _port_is_free(port):
    """True if this process could bind `port` with nobody else on it."""
    import socket as _socket
    sock = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    try:
        # Windows only: refuse to share. Without this the probe would
        # succeed alongside another listener, which is the whole problem.
        excl = getattr(_socket, 'SO_EXCLUSIVEADDRUSE', None)
        if sys.platform == 'win32' and excl is not None:
            sock.setsockopt(_socket.SOL_SOCKET, excl, 1)
        sock.bind(('127.0.0.1', port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _pick_port(preferred=_DEFAULT_PORT, tries=_PORT_TRIES):
    """`preferred` if it is free, else the next free port above it. Falls
    back to `preferred` when nothing in range is free, so the bind fails
    loudly on the port the user expects rather than on a surprising one."""
    for port in range(preferred, preferred + tries):
        if not _port_answers(port) and _port_is_free(port):
            return port
    return preferred


def _server_is_ours(port, timeout=1.0):
    """True iff the server answering on `port` is this process."""
    import urllib.request as _ur
    try:
        # No proxies: a system HTTP proxy must not be asked about localhost.
        opener = _ur.build_opener(_ur.ProxyHandler({}))
        with opener.open('http://localhost:%d/instance' % port,
                         timeout=timeout) as resp:
            body = json.loads(resp.read(4096).decode('utf-8', 'replace'))
        return isinstance(body, dict) and body.get('instance') == _INSTANCE_TOKEN
    except Exception:
        return False


def _wait_for_own_server(port, alive=lambda: True, timeout=60.0, poll=0.1):
    """Block until OUR server answers on `port`. Replaces a fixed sleep(1.8)
    and, since Dec 2026, a poll that accepted any listener at all.

    Returns 'ours'; 'foreign' when something else keeps answering there;
    'dead' when our server thread ended without ever answering (the bind
    failed); 'timeout' when nothing answered in time.
    """
    import time as _time
    deadline = _time.time() + timeout
    foreign = 0
    while _time.time() < deadline:
        if _server_is_ours(port):
            return 'ours'
        if _port_answers(port):
            # Something is there and it is not us — or it is us, still
            # starting. Give it a few polls before calling it foreign.
            foreign += 1
            if foreign >= 15:
                return 'foreign'
        elif not alive():
            return 'dead'
        _time.sleep(poll)
    return 'timeout'


if __name__ == '__main__':
    import threading, webbrowser, time, sys

    # The `.buffer` guard is not defensive padding: in the windowed build
    # _init_windowed_stdio() has already replaced sys.stdout with a plain file
    # object or a null sink, neither of which has a .buffer. Reaching through
    # it unconditionally is precisely the AttributeError that made console=False
    # a silent no-op exe. Only re-wrap a real console stream.
    if sys.platform == 'win32' and hasattr(sys.stdout, 'buffer'):
        import io as _io
        sys.stdout = _io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    # Owner 2026-07-26 — the banner said "7 algorithms" and there are 14.
    # Same class of untruth as the wizard's hard-coded "13 engines"; read the
    # count from the registry so it cannot drift again.
    from engine.algorithms import REGISTRY as _REG
    _n_alg = len(_REG)

    # Port is env-overridable (PORT) so a second instance can run alongside
    # an already-running app (e.g. tooling preview) without colliding on 5001.
    # Read BEFORE the banner: it used to print a hard-coded ":5001" while the
    # server bound $PORT, so under PORT= the banner sent you to the wrong tab
    # (or to the OTHER instance). Same class of untruth as the algorithm count
    # two lines up — print what is true, don't restate a literal.
    #
    # PORT, when set, is used exactly as given and
    # never moved. Unset, the default is 5001 and it moves only when 5001 is
    # taken — see "One copy, one server" above.
    _port_fixed = bool(os.environ.get('PORT'))
    _port = (int(os.environ.get('PORT')) if _port_fixed
             else _pick_port(_DEFAULT_PORT))

    _url = 'http://localhost:{}'.format(_port)
    print("""
+--------------------------------------------------+
|      TRANSMUTATION  v2.1  -- standalone          |
|  {:<2} algorithms  |  Mod matrix  |  Presets        |
+--------------------------------------------------+
|  {:<48}|
|  Press Ctrl+C to quit                            |
+--------------------------------------------------+""".format(_n_alg, _url))

    # Ctrl-C is the banner's documented quit gesture — make it one that works
    # mid-render. See _hard_exit for the ThreadPoolExecutor atexit hang.
    _install_signal_handlers()

    # ── App window ────────────────────────────────────────
    # Opening the user's default browser put the UI in a tab with an address
    # bar and someone else's bookmarks bar — owner's word for it was "cheap".
    # Edge's --app= mode gives a chromeless window with its own taskbar button
    # and no browser furniture, for no new dependency and no size: msedge.exe
    # is present on every Windows 10/11 machine. A real webview (pywebview +
    # WebView2) would additionally put OUR icon on the window, but it inverts
    # the threading model — Flask would have to move off the main thread — and
    # that is not a change to make in the same pass as a beta.
    #
    # --user-data-dir points at our own profile directory on purpose. Without
    # it the window borrows the user's Edge profile: their extensions, their
    # session, and — worse for us — an existing Edge process that would make
    # the launch hand off and return immediately, breaking the close-to-quit
    # watcher below.
    def _find_edge():
        for var in ('ProgramFiles(x86)', 'ProgramFiles', 'LOCALAPPDATA'):
            base = os.environ.get(var)
            if not base:
                continue
            p = os.path.join(base, 'Microsoft', 'Edge', 'Application', 'msedge.exe')
            if os.path.isfile(p):
                return p
        return None

    def _open_app_window(url):
        """Chromeless Edge window; falls back to the default browser."""
        if sys.platform != 'win32':
            webbrowser.open(url)
            return None
        exe = _find_edge()
        if not exe:
            webbrowser.open(url)          # no Edge (rare); a tab beats nothing
            return None
        try:
            from engine.app_settings import _user_config_dir
            profile = str(_user_config_dir() / 'app-window-profile')
        except Exception:
            profile = None
        args = [exe, '--app=%s' % url, '--window-size=1600,1000',
                '--no-first-run', '--no-default-browser-check']
        if profile:
            args.insert(2, '--user-data-dir=%s' % profile)
        try:
            return _subprocess.Popen(args)
        except OSError:
            webbrowser.open(url)
            return None

    def _quit_when_window_closes(proc):
        """Closing the window quits the app — the whole point of console=False.

        Without this the windowed build leaves an invisible orphan: no console
        to Ctrl+C, no window, a server still holding the port. The UI's QUIT
        button still works and is still the documented gesture; this just makes
        the obvious gesture do the obvious thing.

        The elapsed-time floor guards the one way this misfires. If Edge ever
        hands the URL to an existing process and the one we spawned returns
        immediately, an unguarded wait() would quit the app the instant the
        window appeared. A launch that ends that fast did not open OUR window,
        so treat it as a hand-off and leave the server up.
        """
        started = time.time()
        proc.wait()
        if time.time() - started < 5.0:
            return
        _hard_exit()

    def _start_server(port):
        """Flask on a daemon thread. A failed bind ends the thread (werkzeug
        exits it), which _wait_for_own_server reports as 'dead'."""
        th = threading.Thread(
            target=lambda: app.run(host='localhost', port=port,
                                   debug=False, threaded=True),
            daemon=True)
        th.start()
        return th

    def _try_native_window(url):
        """Native WebView2 window via pywebview. True once it has closed.

        The Edge --app fallback below is a real app window,
        but it is EDGE'S window: Edge's process, Edge's identity. This is ours.
        It carries the title we set and TRANSMUTATION's own icon, and no
        browser is involved.

        Opt out with TM_NO_WEBVIEW=1 to force the Edge path (useful when
        WebView2 itself is the thing misbehaving).

        Returns False — without raising — on every way this can be
        unavailable: pywebview not installed, no WebView2 runtime, or the GUI
        failing to initialise. The caller then falls back to Edge, so a
        machine without WebView2 still gets a window rather than a stack trace.
        """
        if os.environ.get('TM_NO_WEBVIEW'):
            return False
        try:
            import webview                       # noqa: F401
        except Exception:
            return False
        # SAVING FROM THE APP WINDOW.
        # pywebview ships with downloads OFF (settings['ALLOW_DOWNLOADS'] is
        # False by default), so every save link in the app — Save WAV, the
        # wizard's final Save, preset Export, the batch ZIP — did nothing in
        # the native window: WebView2 cancelled the download silently, and
        # on a Mac WKWebView showed the WAV in place of the app. With it on,
        # pywebview opens the platform's own save dialog (a WinForms
        # SaveFileDialog on Windows, an NSSavePanel on macOS), starting in
        # Downloads with the server's filename.
        #
        # ⚠ On macOS this is only half of it. pywebview's cocoa backend turns
        # a navigation into a download when the LINK carries the HTML
        # `download` attribute, or when WebKit cannot display the type. It
        # never reads Content-Disposition, and WebKit CAN display audio/wav —
        # so the save anchors carry `download` in the templates. Remove the
        # attribute and the Mac window plays the file instead of saving it.
        #
        # Its own try: a pywebview without this key must still get a window.
        try:
            webview.settings['ALLOW_DOWNLOADS'] = True
        except Exception:
            pass
        try:
            webview.create_window(
                'TRANSMUTATION', url,
                width=1600, height=1000,         # the stage is 1920x1080 scaled
                min_size=(1280, 800),            # below this the JS scaler bites
            )
            webview.start()                      # blocks until the user closes
            return True
        except Exception:
            return False

    # ── Window ownership ──────────────────────────────────────────────
    # pywebview OWNS THE MAIN THREAD — every native GUI toolkit does, and
    # WebView2 is no exception. So Flask moves to a daemon thread and the
    # window loop runs here. The headless path keeps Flask on the main thread
    # exactly as before, so tooling, tests and NO_BROWSER runs see no change
    # at all: same signal handling, same Ctrl+C.
    if os.environ.get('NO_BROWSER'):
        app.run(host='localhost', port=_port, debug=False, threaded=True)
    else:
        # The window must not open before OUR Flask is listening, or the
        # user's first sight of the app is a connection error — or, worse,
        # somebody else's page. A fixed sleep is a guess about someone
        # else's machine; a poll that checks who answered is not.
        _th = _start_server(_port)
        _up = _wait_for_own_server(_port, _th.is_alive)
        _moves = 0
        while _up in ('foreign', 'dead') and not _port_fixed \
                and _moves < _PORT_TRIES:
            # Lost a race for the port between the probe and the bind (two
            # copies launched together). Move up and try again.
            _moves += 1
            _port = _pick_port(_port + 1)
            _url = 'http://localhost:{}'.format(_port)
            print('  Port in use; serving on {} instead'.format(_url))
            _th = _start_server(_port)
            _up = _wait_for_own_server(_port, _th.is_alive)
        if _up in ('foreign', 'dead'):
            # Never open the window onto a server that is not this process.
            print('  Could not start the server on port {}: it is in use by '
                  'another program.'.format(_port))
            os._exit(1)

        if _try_native_window(_url):
            # Window closed. _hard_exit rather than a return: the render pool's
            # atexit join is exactly the hang _hard_exit documents, and a
            # daemon Flask thread does not end the process on its own.
            _hard_exit()

        proc = _open_app_window(_url)             # fallback: Edge --app
        if proc is not None:
            _quit_when_window_closes(proc)        # blocks, then _hard_exit
            _hard_exit()
        # Last resort was a plain browser tab: there is no window handle to
        # wait on, so keep serving. QUIT in the UI and Ctrl+C both still work.
        while True:
            time.sleep(3600)
