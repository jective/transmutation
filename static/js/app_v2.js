/* ─────────────────────────────────────────────────────────────
   TRANSMUTATION · light vanilla JS · progressive enhancement
   • viewport scaling for the 1920×1080 stage
   • tab switching (Morph ↔ Effects)
   • effect chain selection
   • modulation matrix fold/unfold
   • generic toggle / segmented / cbox helpers
   • engine mode (curve / pad) switching
   • density toggle persisted via localStorage
   no framework, no build step
   ───────────────────────────────────────────────────────────── */
(function () {
  'use strict';

  // ─── re-execution guard ──────────────────────────
  // HTMX body-outerHTML swaps re-insert the <script src="app_v2.js">
  // tag, which makes the browser re-execute this IIFE. Without this
  // guard, every body swap doubles the number of event listeners
  // bound to document — which on its own is wasteful but combined
  // with the per-tab bootstrap below caused an infinite reload
  // loop (each re-execution saw the stale legacy-singleton meta tag
  // in the <head> (heads aren't swapped) and triggered another
  // reload, ad infinitum). Guard returns early on every subsequent
  // execution so handlers are bound exactly once per browser tab.
  if (window.__TM_APP_BOOTSTRAPPED__) return;
  window.__TM_APP_BOOTSTRAPPED__ = true;

  // ─── per-tab identity ─────────────────────────────
  // Each browser tab gets a UUID-like id persisted in
  // sessionStorage (per-tab, not synced across tabs). The id is
  // attached as X-TM-Tab on every HTMX request via the
  // configRequest hook below; raw fetch() calls in this file and
  // main.js use the exported window.__TM_TAB__ via window.tmFetch.
  // On initial bootstrap (browser GET without a header), the server
  // returns the legacy-singleton state and a "tm-tab" meta tag.
  // If sessionStorage already has a different id (refreshed tab),
  // JS reloads the page once via htmx.ajax with the stored id so
  // the user re-sees their per-tab state.
  var TAB_KEY    = '__tm_tab__';
  var LEGACY_TAB = '__legacy_singleton__';
  function _newTabId() {
    if (window.crypto && typeof window.crypto.randomUUID === 'function') {
      return window.crypto.randomUUID();
    }
    return 'tab-' + Math.random().toString(36).slice(2) + '-' + Date.now().toString(36);
  }
  var _storedTab = null;
  try { _storedTab = sessionStorage.getItem(TAB_KEY); } catch (e) { /* private mode */ }
  if (!_storedTab) {
    _storedTab = _newTabId();
    try { sessionStorage.setItem(TAB_KEY, _storedTab); } catch (e) { /* private mode */ }
  }
  window.__TM_TAB__ = _storedTab;
  // Monkey-patch window.fetch so every same-origin call carries the
  // X-TM-Tab header — avoids touching dozens of fetch() sites in
  // app_v2.js and main.js. Same-origin filter via URL prefix so we
  // don't leak the header to data: URIs or third-party URLs.
  var _origFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    var url = (typeof input === 'string') ? input
            : (input && input.url) ? input.url : '';
    var sameOrigin = (url === '' || url.startsWith('/')
                      || url.startsWith(window.location.origin));
    if (!sameOrigin) return _origFetch(input, init);
    init = init || {};
    var h = init.headers || {};
    if (h instanceof Headers) { h.set('X-TM-Tab', _storedTab); }
    else { h['X-TM-Tab'] = _storedTab; init.headers = h; }
    return _origFetch(input, init);
  };
  // Bound on `document` not `document.body` so the listener
  // survives htmx body-outerHTML swaps. The body element is replaced
  // wholesale on every page-style swap, taking its listeners with it
  // — that was the root cause of ADSR sliders and the curve editor
  // appearing dead after the initial bootstrap reload (mousedown
  // fired, drag worked, but the HTMX form submit / curve POST went
  // out without X-TM-Tab so the server applied the update to the
  // legacy-singleton tab, leaving the user's per-tab state stale).
  // HTMX events bubble through the swap target up to document, so
  // listening on document works equivalently.
  document.addEventListener('htmx:configRequest', function (e) {
    e.detail.headers = e.detail.headers || {};
    e.detail.headers['X-TM-Tab'] = _storedTab;
  });
  // Toast handler for `transmutation:toast` events fired via
  // HX-Trigger from the server (e.g. sounddevice-missing 501 response).
  // Pro-tool philosophy: surface the failure visibly, not just in
  // DevTools. Listener is on `document` (body
  // listeners die on outerHTML swap).
  document.addEventListener('transmutation:toast', function (e) {
    var d = e.detail || {};
    var level = d.level || 'info';
    var msg = d.msg || '';
    if (!msg) return;
    var container = document.getElementById('tm-toast-container');
    if (!container) {
      container = document.createElement('div');
      container.id = 'tm-toast-container';
      document.body.appendChild(container);
    }
    var toast = document.createElement('div');
    toast.className = 'tm-toast tm-toast-' + level;
    toast.setAttribute('role', 'alert');
    toast.textContent = msg;
    container.appendChild(toast);
    setTimeout(function () {
      toast.classList.add('is-leaving');
      setTimeout(function () { if (toast.parentNode) toast.parentNode.removeChild(toast); }, 400);
    }, 4000);
  });
  // Anchors with hx-boost="false" bypass HTMX entirely (browser
  // navigation = preset EXPORT, audio preview/save downloads). They
  // can't carry a header, so rewrite their href to include ?tab=...
  // on every page mount + after each HTMX swap.
  function _patchBypassAnchors() {
    var anchors = document.querySelectorAll('a[hx-boost="false"][href]');
    anchors.forEach(function (a) {
      var href = a.getAttribute('href') || '';
      // Skip data:, mailto:, external — only patch same-origin paths
      // starting with '/'.
      if (!href.startsWith('/')) return;
      if (/[?&]tab=/.test(href)) return;
      var sep = href.indexOf('?') === -1 ? '?' : '&';
      a.setAttribute('href', href + sep + 'tab=' + encodeURIComponent(_storedTab));
    });
  }
  document.addEventListener('DOMContentLoaded', _patchBypassAnchors);
  document.addEventListener('htmx:afterSwap', _patchBypassAnchors);
  document.addEventListener('htmx:load',      _patchBypassAnchors);
  // On first paint: if the server-allocated tab_id in the meta tag
  // differs from our stored id, the initial GET went through as the
  // legacy singleton. Reload via htmx.ajax carrying the stored id
  // so we see this tab's per-tab state.
  // The meta tag lives in <head> which htmx body-outerHTML
  // swaps do NOT replace, so after the soft reload the meta would
  // still read legacy_singleton — without the local patch + the
  // top-of-file bootstrap guard, a re-execution of this IIFE (which
  // htmx triggers by re-inserting the <script> tag in the new body)
  // would loop forever. The bootstrap guard above is the primary
  // defence; the local meta patch here keeps the in-memory DOM
  // consistent for anything else reading the meta tag.
  (function () {
    var meta = document.querySelector('meta[name="tm-tab"]');
    var pageTab = meta && meta.getAttribute('content');
    if (pageTab && pageTab !== _storedTab && pageTab === LEGACY_TAB) {
      if (meta) meta.setAttribute('content', _storedTab);
      if (window.htmx && typeof window.htmx.ajax === 'function') {
        // Defer one tick so HTMX itself has finished initialising.
        setTimeout(function () {
          window.htmx.ajax('GET', window.location.pathname + window.location.search,
            { target: 'body', swap: 'outerHTML',
              headers: { 'X-TM-Tab': _storedTab } });
        }, 0);
      }
    }
  })();

  // ─── soft reload ─────────────────────────────────────────
  // window.location.reload() is specifically wrong in this app. A navigation
  // GET carries no X-TM-Tab — that header is attached by the
  // htmx:configRequest listener below, which only fires for HTMX requests —
  // so the server renders the LEGACY SINGLETON, the browser paints an empty
  // studio, and the tab-mismatch recovery above then issues a second full-body
  // GET for the real state. Two renders, a flash of a different app between
  // them, and fitStage() running against each, including an unstyled first
  // paint where a scrollbar can appear and change the computed scale.
  //
  // htmx.ajax goes through the same pipeline as every other request here, so
  // the tab header is attached, there is one round trip, no css/js re-fetch
  // and no history entry.
  //
  // ⚠ `show:no-scroll` is a NO-OP on this path — htmx.ajax with no `source`
  // never picks up the boost default of show:'top', so there is nothing to
  // suppress. It is kept for symmetry with the HX-Reswap header the server
  // sends, where it IS load-bearing. Harmless either way.
  function _softReload() {
    var dest = window.location.pathname + window.location.search;
    if (window.htmx && typeof window.htmx.ajax === 'function') {
      return window.htmx.ajax('GET', dest,
                              { target: 'body', swap: 'outerHTML show:no-scroll' });
    }
    window.location.reload();
  }

  // ─── viewport scaling + user zoom ────────────────────────
  // The stage is a fixed 1920×1080 layout scaled to
  // the window, which means BROWSER ZOOM DOES NOTHING: at 200% zoom
  // window.innerWidth halves in CSS px, so the fit scale halves, while
  // each CSS px covers twice the device pixels — the two cancel exactly
  // and the physical size is unchanged. Combined with a 10 px type floor
  // that put the smallest labels at 6.7–8.3 px on a laptop, with no way
  // for the user to enlarge anything (WCAG 1.4.4, no workaround).
  //
  // The fix is a user zoom multiplier the scaler respects. Default 1.0 is
  // byte-identical to the old behaviour, so nothing changes until asked.
  var ZOOM_KEY = 'tm.zoom';
  // Browser-like steps rather than a free multiplier: predictable, and
  // every stop is a round number in the readout.
  var ZOOM_STEPS = [0.5, 0.67, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3];
  var _userZoom = 1;
  try {
    var _z = parseFloat(localStorage.getItem(ZOOM_KEY));
    if (_z && _z >= ZOOM_STEPS[0] && _z <= ZOOM_STEPS[ZOOM_STEPS.length - 1]) {
      _userZoom = _z;
    }
  } catch (_) {}

  function fitStage(_pass) {
    var stage = document.querySelector('.stage');
    if (!stage) return;
    // ⚠ MEASURE THE SCROLLER, NOT THE WINDOW (owner 2026-08-11: "scrollbars
    // present for the whole page even when the entire app is in view").
    // `window.innerWidth/innerHeight` INCLUDE the scrollbar; .viewport's
    // client box does not. Fitting to the window while sizing a box inside
    // the scroller is a LATCH: once a scrollbar appears for any reason the
    // stage is fitted to a box ~15px larger than the one it has to fit in,
    // so the sizer keeps overflowing and the scrollbar can never retract.
    // And one pixel is all it takes to start it — measured on this page:
    //
    //     sizer = clientWidth + 1  ->  clientWidth 1512 -> 1497   (h-bar)
    //                                  clientHeight 857 -> 842
    //                                  scrollHeight 854 > 842     (v-bar)
    //
    // i.e. a single px of horizontal overflow steals enough height to
    // trigger the VERTICAL scrollbar too, and the page then scrolls into
    // empty space with the whole app visible — exactly the report.
    var vp = document.querySelector('.viewport');
    var w = (vp && vp.clientWidth) || window.innerWidth;
    var h = (vp && vp.clientHeight) || window.innerHeight;
    // A resize event can arrive while the window reports 0 (observed during
    // an automated resize: it latched `scale(0)` and the app vanished, with
    // no later event to repair it). A degenerate measurement is not a size.
    if (!w || !h) return;
    // Fit the fixed 1920×1080 stage to the window, scaling UP as well as
    // down so it fills the browser at any size (uniform scale keeps the
    // pixel-locked design; text stays crisp as a vector transform). A
    // gentle 2.5× ceiling avoids a comically large UI on very high-res
    // displays. The ceiling is on the FIT, not on the product — capping
    // the product would silently swallow the user's own zoom.
    var fit = Math.min(w / 1920, h / 1080);
    if (fit > 2.5) fit = 2.5;
    var scale = fit * _userZoom;
    // Centre the SCALED box. transform-origin is 0 0, so translate by the
    // leftover margin / 2. Centring in CSS (place-items) used the unscaled
    // 1920×1080 size, which left the scaled stage off-centre and clipped
    // its right edge past the window.
    var left = Math.max(0, (w - 1920 * scale) / 2);
    var top = Math.max(0, (h - 1080 * scale) / 2);
    stage.style.transform =
      'translate(' + left + 'px, ' + top + 'px) scale(' + scale + ')';
    // A CSS transform does not affect layout, so the scaled stage creates
    // no scroll extent of its own and zooming past the fit would simply
    // clip. The sizer is an empty in-flow box carrying the scaled
    // dimensions, which is what gives .viewport something to scroll.
    var sizer = document.querySelector('.stage-sizer');
    if (sizer) {
      // FLOOR, not round. `fit` is derived from w and h, so 1920*fit <= w and
      // 1080*fit <= h exactly — but `Math.round` can hand back a px MORE than
      // the box it was computed from whenever innerWidth/clientWidth is
      // fractional (HiDPI + display scaling makes it so routinely). That one
      // px is the whole bug above. Flooring cannot overflow its own input, so
      // at user-zoom 1 no scrollbar can appear at all; above 1 the overflow is
      // what the user asked for and the scrollbars are correct.
      sizer.style.width = Math.floor(1920 * scale) + 'px';
      sizer.style.height = Math.floor(1080 * scale) + 'px';
      // Clearing a scrollbar hands the client box back up to ~15px in each
      // axis. Re-fit ONCE into the box we now have, so a page that arrived
      // with scrollbars up does not stay permanently undersized. Guarded to a
      // single extra pass: two passes always converge (after the first there
      // is either no scrollbar, or one the zoom genuinely requires), and the
      // guard makes an oscillation impossible rather than unlikely.
      if (!_pass && vp && (vp.clientWidth !== w || vp.clientHeight !== h)) {
        return fitStage(1);
      }
    }
    document.querySelectorAll('[data-zoom-readout]').forEach(function (el) {
      el.textContent = Math.round(_userZoom * 100) + '%';
    });
    var grp = document.querySelector('[data-zoom-group]');
    if (grp) grp.setAttribute('aria-valuetext', Math.round(_userZoom * 100) + '%');
  }

  function setZoom(next) {
    var lo = ZOOM_STEPS[0], hi = ZOOM_STEPS[ZOOM_STEPS.length - 1];
    _userZoom = Math.min(hi, Math.max(lo, next));
    try { localStorage.setItem(ZOOM_KEY, String(_userZoom)); } catch (_) {}
    fitStage();
  }

  function stepZoom(dir) {
    // Nearest step in the requested direction, so an out-of-band value
    // (a hand-edited localStorage entry) still lands back on the ladder.
    var i;
    if (dir > 0) {
      for (i = 0; i < ZOOM_STEPS.length; i++) {
        if (ZOOM_STEPS[i] > _userZoom + 1e-6) return setZoom(ZOOM_STEPS[i]);
      }
      return setZoom(ZOOM_STEPS[ZOOM_STEPS.length - 1]);
    }
    for (i = ZOOM_STEPS.length - 1; i >= 0; i--) {
      if (ZOOM_STEPS[i] < _userZoom - 1e-6) return setZoom(ZOOM_STEPS[i]);
    }
    return setZoom(ZOOM_STEPS[0]);
  }

  document.addEventListener('click', function (e) {
    var t = e.target.closest && e.target.closest('[data-zoom]');
    if (!t) return;
    e.preventDefault();
    var act = t.getAttribute('data-zoom');
    if (act === 'reset') setZoom(1); else stepZoom(act === 'in' ? 1 : -1);
  });

  // Ctrl/Cmd +/-/0 are claimed deliberately. The native shortcut they
  // shadow is provably inert here (see the note above), so leaving it
  // alone would mean the obvious gesture does nothing at all. Everything
  // else the browser binds is untouched.
  document.addEventListener('keydown', function (e) {
    if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
    var k = e.key;
    if (k === '+' || k === '=') { e.preventDefault(); stepZoom(1); }
    else if (k === '-' || k === '_') { e.preventDefault(); stepZoom(-1); }
    else if (k === '0') { e.preventDefault(); setZoom(1); }
  });
  // _initEngineCurve removed alongside the curve
  // editor retirement. The MSEG path doesn't need a mount-time
  // rebuild — server pre-renders the polyline (see _engine_mseg.html)
  // and JS only re-renders on user interaction.
  function _onMount() { fitStage(); }
  // ⚠ WRAPPED, not passed by reference. `fitStage` now takes a `_pass` flag,
  // and addEventListener hands the listener an Event — which is truthy, so
  // `fitStage` as a bare listener would treat every resize as "already the
  // second pass" and silently skip the re-fit that retracts a scrollbar. The
  // wrapper is the whole reason this line changed.
  window.addEventListener('resize', function () { fitStage(); });
  window.addEventListener('load', _onMount);
  document.addEventListener('DOMContentLoaded', _onMount);
  // re-fit after HTMX boost-driven body swap (else stage transform resets)
  document.addEventListener('htmx:afterSwap', _onMount);
  document.addEventListener('htmx:load', _onMount);

  // Render progress indicator — toggle .is-rendering on body while
  // an HTMX request is in flight to /render/stage{1,2}. Triggers the
  // CSS-driven sweep animation in the status strip.
  // A real per-frame progress poller alongside the
  // existing elapsed-time timer: the SpectralMorpher writes progress
  // into _RenderToken via render_cancel.set_progress, and the JS
  // polls /api/render/progress at ~4 Hz to read it back. When the
  // first real number lands, .has-progress is added to the body so
  // CSS can hide the indeterminate sweep and show the determinate
  // fill bar instead.
  var _renderTimer   = null;
  var _renderStartMs = 0;
  var _progressPoll  = null;
  // Accessible mirror of everything above. The
  // progressbar element is in base.html; these two helpers are the only
  // things that write to it.
  function _announce(msg) {
    var live = document.getElementById('render-announce');
    if (!live) return;
    // Re-announce an identical message by clearing first — a live region
    // whose text does not change is not read again.
    live.textContent = '';
    setTimeout(function () { live.textContent = msg; }, 30);
  }
  function _setProgressAria(percent, text) {
    var strip = document.querySelector('.status-strip[role="progressbar"]');
    if (!strip) return;
    if (percent === null) {
      // Absent aria-valuenow is how an INDETERMINATE progressbar is
      // spelled — during the sweep phase we genuinely do not know.
      strip.removeAttribute('aria-valuenow');
    } else {
      strip.setAttribute('aria-valuenow', String(percent));
    }
    if (text) strip.setAttribute('aria-valuetext', text);
    else strip.removeAttribute('aria-valuetext');
  }
  function _stopRenderTimer(e) {
    var wasRendering = document.body.classList.contains('is-rendering');
    if (_renderTimer)  { clearInterval(_renderTimer);  _renderTimer  = null; }
    if (_progressPoll) { clearInterval(_progressPoll); _progressPoll = null; }
    document.body.classList.remove('is-rendering');
    document.body.classList.remove('has-progress');
    var el = document.getElementById('render-elapsed');
    if (el) el.textContent = '';
    var pct = document.getElementById('render-percent');
    if (pct) pct.textContent = '';
    var bar = document.getElementById('render-bar-fill');
    if (bar) bar.style.width = '0%';
    if (!wasRendering) return;
    _setProgressAria(null, null);
    // htmx reports failure on the event detail; responseError calls this
    // with no argument, and that is always a failure.
    var ok = !!(e && e.detail && e.detail.successful);
    var secs = ((Date.now() - _renderStartMs) / 1000).toFixed(1);
    _announce(ok ? 'Render complete in ' + secs + ' seconds.'
                 : 'Render failed after ' + secs + ' seconds.');
  }
  document.addEventListener('htmx:beforeRequest', function (e) {
    var url = e.detail && e.detail.requestConfig && e.detail.requestConfig.path;
    if (url && (url.indexOf('/render/stage1') >= 0 || url.indexOf('/render/stage2') >= 0)) {
      document.body.classList.add('is-rendering');
      _renderStartMs = Date.now();
      _setProgressAria(null, 'Rendering, progress not yet known');
      _announce('Render started.');
      _renderTimer = setInterval(function () {
        var el = document.getElementById('render-elapsed');
        if (!el) return;
        var s = (Date.now() - _renderStartMs) / 1000;
        el.textContent = ' · ' + s.toFixed(1) + ' s elapsed';
      }, 100);
      // Start the progress poller after a short delay so a render
      // that completes faster than 300 ms never shows a stray poll.
      setTimeout(function () {
        if (!document.body.classList.contains('is-rendering')) return;
        _progressPoll = setInterval(function () {
          fetch('/api/render/progress', { headers: { 'HX-Request': 'true' } })
            .then(function (r) { return r.json(); })
            .then(function (d) {
              if (!d || !d.busy) {
                // Render finished between polls — stop now rather than
                // wait for htmx:afterRequest. This avoids extra polls
                // while HTMX processes the body.
                if (_progressPoll) { clearInterval(_progressPoll); _progressPoll = null; }
                return;
              }
              document.body.classList.add('has-progress');
              var n = Math.round((d.progress || 0) * 100);
              var pct = document.getElementById('render-percent');
              if (pct) {
                pct.textContent = ' · ' + n + '%' + (d.stage ? ' · ' + d.stage : '');
              }
              // The bar is now determinate — publish the real number.
              // aria-live is deliberately NOT used for these: at 4 Hz it
              // would talk over everything. A progressbar's value is read
              // on demand, which is the right model for a slow operation.
              _setProgressAria(n, n + '%' + (d.stage ? ', ' + d.stage : ''));
              var bar = document.getElementById('render-bar-fill');
              if (bar) bar.style.width = ((d.progress || 0) * 100).toFixed(1) + '%';
            })
            .catch(function () { /* network hiccup — keep polling */ });
        }, 250);
      }, 300);
    }
  });
  document.addEventListener('htmx:afterRequest', _stopRenderTimer);
  document.addEventListener('htmx:responseError', _stopRenderTimer);

  // ─── focus survives a body swap ────
  // <body> is hx-boosted with hx-target="body" hx-swap="outerHTML", so
  // every boosted form and link destroys and rebuilds the entire
  // document. The focused element goes with it and focus resets to
  // <body> — meaning a keyboard user tabbing to a control and
  // activating it restarts from the top of the document EVERY TIME.
  // In a UI with this many controls that is disqualifying, and it quietly
  // undoes the app's otherwise excellent focus-ring work.
  //
  // One alternative was to re-target the studio's boosted
  // swaps at real fragments the way the wizard does. That is the correct
  // root fix and it is also a rewrite of every studio interaction. This
  // restores the focus instead: it is the part the user actually feels,
  // it is ~40 lines, and it does not change a single request.
  //
  // NOTE: hx-sync was considered here and deliberately left out. Putting
  // it on <body> would make every htmx request in the app cancel every
  // other — including a /set/param 204 cancelling an in-flight render.
  // The wizard's hx-sync works because it is scoped to its four nav
  // forms; the studio equivalent is per-form and belongs with the
  // re-targeting work, not here.
  var _focusMemo = null;
  function _escape(v) {
    return (window.CSS && CSS.escape) ? CSS.escape(v)
                                      : String(v).replace(/["\\]/g, '\\$&');
  }
  function _focusSelector(el) {
    if (!el || !el.tagName || el === document.body) return null;
    if (el.id) return '#' + _escape(el.id);
    var tag = el.tagName.toLowerCase();
    var name = el.getAttribute('name');
    if (name) {
      // name alone is not unique — the 2-WAY / 4-WAY pair share one.
      var value = el.getAttribute('value');
      return tag + '[name="' + _escape(name) + '"]'
           + (value ? '[value="' + _escape(value) + '"]' : '');
    }
    // 'data-view-opt' dropped with the view seg — nothing in the
    // document carries it any more, so keeping it here would be a selector
    // this focus-restore path can never match.
    // 'data-rate' dropped with the star widget (owner, 2026-08-09) for the
    // same reason 'data-view-opt' went: nothing carries it any more.
    var attrs = ['data-name', 'data-zoom', 'data-trim', 'data-foldable'];
    for (var i = 0; i < attrs.length; i++) {
      var v = el.getAttribute(attrs[i]);
      if (v) return tag + '[' + attrs[i] + '="' + _escape(v) + '"]';
    }
    return null;
  }
  document.addEventListener('htmx:beforeSwap', function () {
    var el = document.activeElement;
    var selector = _focusSelector(el);
    if (!selector) { _focusMemo = null; return; }
    _focusMemo = { selector: selector };
    // Text fields keep their caret too, or restoring focus would jump the
    // cursor to the end of whatever the user was halfway through typing.
    try {
      if (el.selectionStart !== null && el.selectionStart !== undefined) {
        _focusMemo.start = el.selectionStart;
        _focusMemo.end = el.selectionEnd;
      }
    } catch (_) { /* selectionStart throws on some input types */ }
  });
  document.addEventListener('htmx:afterSwap', function () {
    var memo = _focusMemo;
    _focusMemo = null;
    if (!memo) return;
    var el;
    try { el = document.querySelector(memo.selector); } catch (_) { return; }
    if (!el || el === document.activeElement) return;
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') return;
    // preventScroll: the stage is inside a scroll container now (the zoom
    // work), and a focus-driven scroll would yank the view.
    try { el.focus({ preventScroll: true }); } catch (_) { el.focus(); }
    if (memo.start !== undefined) {
      try { el.setSelectionRange(memo.start, memo.end); } catch (_) {}
    }
  });

  // ─── delegated click handlers ───────────────────────────
  document.addEventListener('click', function (e) {
    var t;

    // transport buttons (▶ Play / ■ Stop on the Morph Output and
    // Effects Output panel heads) — toggle .secondary on the clicked
    // button so the user can see which is active. The fetch() onclick
    // is fire-and-forget against a 204 endpoint, so the DOM never
    // updates without this.
    // Selector generalised from
    // `.rail-transport [data-transport]` to plain `[data-transport]`
    // when the transport buttons moved from the Device Out section
    // (one cluster of three) to per-panel Play/Stop pairs (two
    // clusters, one per output panel head). parentElement-scoped
    // sibling toggle still does the right thing because each panel
    // head's <div class="right"> contains only that panel's transport
    // buttons + SAVE WAV (no data-transport attribute on the latter).
    if ((t = e.target.closest('[data-transport]'))) {
      var cluster = t.parentElement;
      cluster.querySelectorAll('[data-transport]').forEach(function (b) {
        b.classList.remove('secondary');
      });
      if (t.getAttribute('data-transport') !== 'stop') {
        t.classList.add('secondary');
      }
      // fall through — don't return; the inline onclick still fires
    }

    // tab switching
    if ((t = e.target.closest('[data-tab-target]'))) {
      var target = t.getAttribute('data-tab-target');
      document.querySelectorAll('[data-tab-target]').forEach(function (el) {
        el.classList.toggle('is-active', el === t);
      });
      document.querySelectorAll('[data-tab]').forEach(function (el) {
        el.classList.toggle('is-active', el.getAttribute('data-tab') === target);
      });
      var ws = document.querySelector('.workspace');
      if (ws) ws.setAttribute('data-tab', target);
      return;
    }

    // segmented group
    if ((t = e.target.closest('.seg .opt'))) {
      var grp = t.parentElement;
      grp.querySelectorAll('.opt').forEach(function (o) { o.classList.toggle('is-active', o === t); });
      grp.dispatchEvent(new CustomEvent('seg:change', { detail: { value: t.dataset.value } }));
      // engine mode wiring
      if (grp.hasAttribute('data-engine-modes')) {
        var engine = grp.closest('.engine');
        if (engine) engine.setAttribute('data-mode', t.dataset.value);
      }
      return;
    }

    // chip toggle (single)
    if ((t = e.target.closest('.chip[data-toggle="single"]'))) {
      var sib = t.parentElement;
      sib.querySelectorAll('.chip[data-toggle="single"]').forEach(function (c) {
        c.classList.toggle('is-active', c === t);
      });
      return;
    }
    if ((t = e.target.closest('.chip[data-toggle="self"]'))) {
      t.classList.toggle('is-active');
      return;
    }

    // generic toggle (.toggle / .cbox)
    if ((t = e.target.closest('.toggle, .cbox'))) {
      t.classList.toggle('is-on');
      return;
    }

    // effect chain item — optimistic open-state, confirmed by the htmx swap.
    // The pane is no longer a sibling in a render-all stack that
    // this could reveal; only the OPEN row's pane exists in the DOM, so the
    // pane arrives with the swap. Toggling the row is still worth doing —
    // it moves the cyan border on click instead of on response.
    if ((t = e.target.closest('.chain-item[data-fx]'))) {
      document.querySelectorAll('.chain-item[data-fx]').forEach(function (el) {
        el.classList.toggle('is-active', el === t);
      });
      return;
    }

    // modulation matrix unfold
    if ((t = e.target.closest('[data-modmatrix-toggle]'))) {
      var mm = document.querySelector('[data-modmatrix]');
      if (mm) mm.toggleAttribute('data-open');
      return;
    }
  });

  // The compact/comfortable DENSITY toggle lived here until the orphan sweep
  // of 2026-08-02. It was inert in all three of its parts: no template ever
  // rendered a [data-density-toggle] control, app.css carried ZERO
  // [data-density] rules, and the body attribute it wrote was therefore read
  // by nothing. The toggle could change the saved value
  // without changing the layout, so the unused
  // preference was removed.

  // ─── follow the OS theme while no explicit choice exists ──
  // base.html resolves data-theme="auto" to a
  // concrete palette before first paint and leaves data-theme-auto="1"
  // behind. While that marker is present, a change to the OS setting
  // should follow live rather than waiting for a reload. The theme toggle
  // removes the marker, so an explicit choice wins permanently.
  // <html> attributes survive body-outerHTML swaps, so this binds once.
  // The toggle's label names the theme you would switch TO, and the
  // server cannot render it correctly under 'auto' — it does not know
  // which way the OS resolved. Derive it from the live attribute instead,
  // on mount and after every swap.
  function _syncThemeToggleLabel() {
    var dark = document.documentElement.getAttribute('data-theme') === 'dark';
    document.querySelectorAll('.theme-toggle').forEach(function (b) {
      b.textContent = dark ? '◐ LIGHT' : '◑ DARK';
    });
  }
  document.addEventListener('DOMContentLoaded', _syncThemeToggleLabel);
  document.addEventListener('htmx:afterSwap', _syncThemeToggleLabel);
  document.addEventListener('htmx:load', _syncThemeToggleLabel);
  (function () {
    if (!window.matchMedia) return;
    var mq = window.matchMedia('(prefers-color-scheme: dark)');
    if (!mq.addEventListener) return;
    mq.addEventListener('change', function (ev) {
      var r = document.documentElement;
      if (r.getAttribute('data-theme-auto') !== '1') return;
      r.setAttribute('data-theme', ev.matches ? 'dark' : 'light');
      _syncThemeToggleLabel();
    });
  })();

  // ─── Collapsing cards / panels ────────────
  // Any [data-foldable="<key>"] folds to its head row when its
  // .collapse-chev is clicked. The collapsed set persists in
  // localStorage and re-applies after every HTMX swap (source cards
  // are outerHTML-swapped constantly, which wipes classes).
  var FOLDS_KEY = 'tm.folds';
  function _loadFolds() {
    try { return JSON.parse(localStorage.getItem(FOLDS_KEY)) || {}; }
    catch (_) { return {}; }
  }
  function _saveFolds(folds) {
    try { localStorage.setItem(FOLDS_KEY, JSON.stringify(folds)); } catch (_) {}
  }
  function _applyFolds() {
    var folds = _loadFolds();
    document.querySelectorAll('[data-foldable]').forEach(function (el) {
      var key = el.getAttribute('data-foldable');
      // A tier with data-fold-default="collapsed"
      // (the inline FX mod-matrix + source tiers) starts folded closed
      // until the user has an explicit preference stored.
      var collapsed = (key in folds)
        ? !!folds[key]
        : el.getAttribute('data-fold-default') === 'collapsed';
      el.classList.toggle('is-collapsed', collapsed);
      var button = el.querySelector('.collapse-chev');
      if (button) button.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
    });
    _enforceFnGroups();
  }

  // One open at a time, within a [data-fn-group].
  //
  // The morph column reserves a FIXED height for the function cluster, sized
  // to the tallest single body. That reserve is what stops the canvas above it
  // moving, and it only holds if at most one body is open — so this is a
  // layout invariant, not a preference.
  //
  // Deliberately expressed as "collapse the others", touching only the class
  // the fold system already sets: tm.folds persistence, the chevron,
  // aria-expanded and the HTMX re-application all keep working unchanged.
  // `keep` is the element that must stay open. With none, the winner is
  // whichever member the user JUST SWITCHED ON, and only failing that the
  // last open one in DOM order.
  //
  // ⚠ 2026-08-13 — "1 expanded at a time at most. i already stipulated this."
  // The rule was being enforced; it was choosing the wrong winner. An earlier fix addressed
  // the case where a later sibling was OFF-but-uncollapsed, but not the case
  // where the later sibling is genuinely ON and open: enabling Transient Aware
  // while Freq Follow was open left Transient `is-on is-collapsed` and Freq
  // Follow expanded, so the function the owner had just turned on never
  // appeared. Measured through the real control, not by adding classes by
  // hand — Freq Follow is LAST of the three, so DOM order made it win every
  // time and the tie-break was doing all the work.
  //
  // Fixed by remembering which members were on before the swap. "The one the
  // user just enabled" is the whole of the winner question; DOM order was
  // only ever a fallback for restoring a stored state that predates this rule.
  var _fnWasOn = null;                 // null until the first pass seeds it

  function _snapshotFnOn() {
    var m = {};
    document.querySelectorAll('[data-fn-group][data-foldable]')
      .forEach(function (el) {
        m[el.getAttribute('data-foldable')] = el.classList.contains('is-on');
      });
    return m;
  }

  function _enforceFnGroups(keep) {
    var groups = {};
    document.querySelectorAll('[data-fn-group]').forEach(function (el) {
      var g = el.getAttribute('data-fn-group');
      (groups[g] = groups[g] || []).push(el);
    });
    var wasOn = _fnWasOn;
    _fnWasOn = _snapshotFnOn();
    Object.keys(groups).forEach(function (g) {
      // ⚠ "Transient aware bar collapses if
      // disabled but doesn't expand when enabled."
      //
      // `is-collapsed` is NOT the same as "this body is hidden". CSS hides
      // a body for a second, independent reason: `.fn:not(.is-on) .fn-body`.
      // An OFF function therefore showed no body while carrying no
      // is-collapsed class, counted here as OPEN, and could WIN the
      // accordion — `winner = open[open.length - 1]`, the last in DOM
      // order. Enabling Transient Aware (first of the three) while a later
      // sibling was off-but-uncollapsed collapsed the one just enabled.
      //
      // The invariant this function exists to keep is "at most one BODY
      // open", because the column reserves a fixed height for the tallest
      // single body. An off function has no body to reserve for, so it was
      // never a candidate. Both conditions, not one.
      var members = groups[g];
      var open = members.filter(function (el) {
        return el.classList.contains('is-on')
               && !el.classList.contains('is-collapsed');
      });
      // `wasOn` is null on the very first pass, when every enabled function
      // would read as newly enabled. Seed only; never pick a winner from it.
      var justOn = null;
      if (!keep && wasOn) {
        members.forEach(function (el) {
          if (el.classList.contains('is-on')
              && wasOn[el.getAttribute('data-foldable')] === false) justOn = el;
        });
      }
      var mine = keep && keep.getAttribute('data-fn-group') === g;
      // The `open.length < 2` shortcut is not sufficient once `justOn` exists:
      // the defect state was exactly ONE open body (Freq Follow) plus a newly
      // enabled sibling sitting collapsed, which this used to return on.
      if (!mine && !justOn && open.length < 2) return;
      var winner = mine ? keep : (justOn || open[open.length - 1]);
      if (!winner) return;
      var folds = _loadFolds();
      members.forEach(function (el) {
        var loser = el !== winner;
        el.classList.toggle('is-collapsed', loser);
        var b = el.querySelector('.collapse-chev');
        if (b) b.setAttribute('aria-expanded', loser ? 'false' : 'true');
        // ⚠ PERSIST the whole group, not just the winner. Losers used to be
        // collapsed by class alone while tm.folds still said "expanded", so
        // the next swap re-expanded every one of them from storage and the
        // DOM-order tie-break re-ran — which is what made the last member
        // permanently sticky. Writing the group makes the choice survive.
        folds[el.getAttribute('data-foldable')] = loser ? 1 : 0;
      });
      _saveFolds(folds);
    });
  }
  document.addEventListener('click', function (e) {
    var chev = e.target.closest('.collapse-chev');
    if (!chev) return;
    var el = chev.closest('[data-foldable]');
    if (!el) return;
    var key = el.getAttribute('data-foldable');
    var folds = _loadFolds();
    // Flip the CURRENT effective state (the class set by _applyFolds,
    // which already honours data-fold-default) — not the raw stored
    // value, which is absent on a default-collapsed tier's first click.
    var next = !el.classList.contains('is-collapsed');
    folds[key] = next ? 1 : 0;
    _saveFolds(folds);
    el.classList.toggle('is-collapsed', next);
    chev.setAttribute('aria-expanded', next ? 'false' : 'true');
    // Opening one member of a group closes its siblings. Only on
    // OPEN: collapsing a group entirely is legitimate (all three closed is a
    // valid state, and the reserve holds either way).
    if (!next) _enforceFnGroups(el);
  });
  document.addEventListener('DOMContentLoaded', _applyFolds);
  document.addEventListener('htmx:afterSwap', _applyFolds);
  // ⚠ afterSettle as well, 2026-08-13. On a body-level refresh (_refresh_response
  // retargets the whole body with outerHTML) the afterSwap pass was writing its
  // decision onto elements that the swap then replaced: tm.folds came out
  // CORRECT while the DOM kept the old open/collapsed classes, so the accordion
  // looked broken and self-corrected on the next unrelated interaction. Measured
  // with a MutationObserver and an element mark — the enforced classes were
  // simply not on the element that survived. _applyFolds is idempotent (it reads
  // storage and re-applies), so running it again on the settled DOM costs one
  // pass and makes the visible state agree with the stored state in the same
  // frame the user acted in.
  document.addEventListener('htmx:afterSettle', _applyFolds);

  // (The blend-drawer open-state persistence lived here until 2026-08-01.
  //  Removed with <details class="alg-advanced"> itself.
  //  The Lab drawer keeps its own server-rendered `open`.)

  // ─── chain reorder (HTML5 DnD, no library) ───────────────
  // Owner QA 2026-08-09 found THREE defects here, which is why it never
  // reduced to a single reproduction:
  //
  //  1. THE OPEN ROW LEFT ITS PARAMS BEHIND. `.chain-pane` is a SIBLING of
  //     `.chain-item` (_fx_chain.html), not a child, so moving the row
  //     moved the header and stranded the open pane where it was.
  //     `_paneOf` / `_moveRow` now carry the pane with its row.
  //
  //  2. THE DOM INSERTED AND THE SERVER SWAPPED. dragover does an INSERT
  //     (move-to-position); /fx/<id>/reorder's target_id path did a SWAP of
  //     two `order` values. Those agree only for ADJACENT rows — drag
  //     across two or more and the committed order was not the one the
  //     user watched land. Now the client posts the resulting ORDER and
  //     the server applies it, so there is one description of the outcome
  //     instead of two that have to be kept equivalent by hand.
  //
  //  3. A DROP ON THE OPEN PANE POSTED NOTHING. `closest('.chain-item')`
  //     is null over the pane, so the handler returned early: no fetch, no
  //     reload, and the optimistic DOM move stood while the server never
  //     heard. The next render reverted it — read as "state persistence"
  //     but it was a move that was never sent. An open pane sits BETWEEN
  //     rows, i.e. directly in the drop path, so this was easy to hit and
  //     impossible to attribute. The commit now hangs off `dragend`, which
  //     fires for every gesture including cancels and drops onto nothing.
  var _chainDrag = null;

  function _paneOf(row) {
    var n = row && row.nextElementSibling;
    return (n && n.classList && n.classList.contains('chain-pane')) ? n : null;
  }
  // Resolve any point in the chain to the ROW that owns it, so hovering the
  // open pane targets its own row rather than falling through to nothing.
  function _rowAt(el) {
    if (!el || !el.closest) return null;
    var row = el.closest('.chain-item[draggable="true"]');
    if (row) return row;
    var pane = el.closest('.chain-pane');
    if (!pane) return null;
    var prev = pane.previousElementSibling;
    return (prev && prev.classList.contains('chain-item')) ? prev : null;
  }
  function _moveRow(row, ref, after) {
    var pane = _paneOf(row);
    // Insert AFTER the reference's own pane, or the row would land between
    // a header and the params it belongs to.
    var anchor = after ? (_paneOf(ref) || ref).nextSibling : ref;
    ref.parentNode.insertBefore(row, anchor);
    if (pane) row.parentNode.insertBefore(pane, row.nextSibling);
  }

  document.addEventListener('dragstart', function (e) {
    var t = e.target.closest('.chain-item[draggable="true"]');
    if (!t) return;
    t.classList.add('is-dragging');
    _chainDrag = { id: t.getAttribute('data-fx'), moved: false };
    e.dataTransfer.setData('text/plain', t.getAttribute('data-fx') || '');
    e.dataTransfer.effectAllowed = 'move';
  });
  document.addEventListener('dragover', function (e) {
    var t = _rowAt(e.target);
    if (!t) return;
    e.preventDefault();
    var dragging = document.querySelector('.chain-item.is-dragging');
    if (!dragging || dragging === t) return;
    var rect = t.getBoundingClientRect();
    var after = (e.clientY - rect.top) > rect.height / 2;
    _moveRow(dragging, t, after);
    if (_chainDrag) _chainDrag.moved = true;
  });
  // drop only has to stop the browser's default (navigating to the drag
  // payload). The commit is dragend's job — see the dragend handler above.
  document.addEventListener('drop', function (e) {
    if (_rowAt(e.target)) e.preventDefault();
  });
  document.addEventListener('dragend', function () {
    document.querySelectorAll('.is-dragging').forEach(function (el) { el.classList.remove('is-dragging'); });
    var drag = _chainDrag;
    _chainDrag = null;
    if (!drag || !drag.moved || !drag.id) return;
    // Read the order off the DOM the user is looking at. `.chain-item` only
    // — the ADD EFFECT <details> lives in the same container and has no
    // data-fx. Hidden slots are not rendered and are not named, which is
    // exactly right: the server permutes the visible ones among their own
    // order values and leaves every hidden slot's alone.
    var ids = Array.prototype.map.call(
      document.querySelectorAll('.chain .chain-item[data-fx]'),
      function (el) { return el.getAttribute('data-fx'); }
    ).filter(Boolean);
    if (ids.length < 2) return;
    var fd = new FormData();
    fd.append('order', ids.join(','));
    fetch('/fx/' + encodeURIComponent(drag.id) + '/reorder', {
      method: 'POST', body: fd, credentials: 'same-origin'
    }).then(function () { _softReload(); })
      // ⚠ The .catch path is now SILENT where a real reload at least produced
      // the browser's own "can't reach the server" page. htmx:sendError has no
      // listener, so a failed reorder leaves the rows where the drag put them
      // while the server still has the old order. Known; not fixed here
      // because the fix is an error surface, not a swap.
      .catch(function () { _softReload(); });
  });

  // ─── pointer drag plumbing ─────────
  // Every continuous control below was mousedown/mousemove/mouseup, so
  // none of them worked on a touchscreen laptop, tablet or convertible —
  // a realistic environment for a browser-served local app. Pointer
  // events are a near drop-in: same properties, same bubbling, but they
  // also fire for touch and pen.
  //
  // Three things the mouse version could not do, which come for free:
  //   · setPointerCapture retargets every subsequent move/up to the
  //     element that was pressed, so a drag that leaves the window still
  //     tracks and still commits (the old code lost it silently);
  //   · pointercancel gives a real end event when the OS or browser takes
  //     the gesture away, instead of a drag stuck in the "down" state;
  //   · a pointerId check stops a second finger hijacking a drag that a
  //     first finger already owns.
  //
  // The listeners stay bound to `document` — captured events still bubble
  // there, and document binding is deliberate (see the note at the head of
  // this file about controls appearing dead after a body swap).
  function _capture(el, e) {
    // Not fatal if it fails (element detached mid-gesture, exotic input);
    // the drag simply behaves as it did before capture existed.
    try { el.setPointerCapture(e.pointerId); } catch (_) {}
  }
  function _samePointer(drag, e) {
    return !!drag && drag.pointerId === e.pointerId;
  }
  function _onDragEnd(fn) {
    // pointercancel is treated exactly like pointerup: the control has
    // already painted the last value, so committing keeps the screen and
    // the server in step. Dropping it would leave them divergent.
    document.addEventListener('pointerup', fn);
    document.addEventListener('pointercancel', fn);
  }

  // (The .alg-mix-bar drag + keyboard slider handlers lived here until
  //  2026-08-01. Their only producer was the blend mixer's mix_bar
  //  macro, removed with it.)

  // ─── ADSR bar drag ───────────────────────────────
  // .adsr-bar inside .adsr-field[data-min][data-max][data-bipolar?]
  // Drag horizontally to set the value; release dispatches a
  // synthetic `change` event on the sibling <input> so its parent
  // form's onchange handler fires (which already POSTs to the
  // right route — /source/X for source ADSR, /set/playback_adsr
  // for playback, /fx/<id>/params for filter).
  // The bar's min/max/bipolar attrs live on the .adsr-field
  // parent so server-side macro and JS share one source of truth.
  var _adsrDrag = null;
  function _adsrSyncFill(field) {
    var input = field.querySelector('input.num-input');
    var bar   = field.querySelector('.adsr-bar');
    if (!input || !bar) return;
    var mn = parseFloat(field.getAttribute('data-min'));
    var mx = parseFloat(field.getAttribute('data-max'));
    var bipolar = field.getAttribute('data-bipolar') === '1';
    var v = parseFloat(input.value);
    if (!isFinite(v) || !isFinite(mn) || !isFinite(mx) || mx <= mn) return;
    var pct = Math.max(0, Math.min(100, (v - mn) / (mx - mn) * 100));
    var fill = bar.querySelector('.fill');
    if (!fill) return;
    if (bipolar) {
      fill.style.left  = Math.min(50, pct) + '%';
      fill.style.width = Math.abs(pct - 50) + '%';
    } else {
      fill.style.left  = '0';
      fill.style.width = pct + '%';
    }
  }
  document.addEventListener('pointerdown', function (e) {
    if (e.button !== 0 || _adsrDrag) return;
    var bar = e.target.closest('.adsr-bar');
    if (!bar) return;
    var field = bar.closest('.adsr-field[data-min][data-max]');
    if (!field) return;
    e.preventDefault();
    var input = field.querySelector('input.num-input');
    if (!input || input.disabled) return;
    var rect = bar.getBoundingClientRect();
    _adsrDrag = {
      field: field, bar: bar, input: input, rect: rect,
      mn: parseFloat(field.getAttribute('data-min')),
      mx: parseFloat(field.getAttribute('data-max')),
      pointerId: e.pointerId,
    };
    _capture(bar, e);
    bar.classList.add('is-dragging');
  });
  // Debounced server roundtrip during ADSR drag so the
  // bars (and the dotted overlay) update mid-drag instead of only on
  // release. 120 ms trailing-edge debounce → ~8 swaps/s during drag,
  // which is fine on localhost. Release clears any pending timer and
  // fires the final canonical submit. The same handler applies to all
  // ADSR contexts (source / playback / filter) because the form-level
  // onchange="this.requestSubmit()" pipeline is shared.
  var _adsrLiveDebounceMs = 120;
  document.addEventListener('pointermove', function (e) {
    if (!_samePointer(_adsrDrag, e)) return;
    var d = _adsrDrag;
    var pct = Math.max(0, Math.min(1, (e.clientX - d.rect.left) / d.rect.width));
    var v = d.mn + pct * (d.mx - d.mn);
    // Snap to a sensible precision: 0.01 for 0..1 ranges, 0.01 for
    // tension (-1..1), 0.01 for time ranges (0..5). All the same.
    d.input.value = v.toFixed(2);
    d.moved = true;
    _adsrSyncFill(d.field);
    // Schedule a debounced 'change' so HTMX re-fetches the source-card
    // fragment and the bars + overlay update live. Cleared on release.
    if (d.debounceTimer) clearTimeout(d.debounceTimer);
    d.debounceTimer = setTimeout(function () {
      d.input.dispatchEvent(new Event('change', { bubbles: true }));
    }, _adsrLiveDebounceMs);
  });
  _onDragEnd(function () {
    if (!_adsrDrag) return;
    var d = _adsrDrag;
    // Cancel any pending debounced submit; we're about to fire the
    // canonical one ourselves.
    if (d.debounceTimer) { clearTimeout(d.debounceTimer); d.debounceTimer = null; }
    _adsrDrag = null;
    d.bar.classList.remove('is-dragging');
    if (!d.moved) return;
    // Fire change so the existing form-level onchange="requestSubmit()"
    // pipeline picks up the new value and POSTs.
    d.input.dispatchEvent(new Event('change', { bubbles: true }));
  });
  // Also keep the bar fill in sync when the input is edited via the
  // drag-number scrubber or direct keyboard typing.
  document.addEventListener('input', function (e) {
    var input = e.target;
    if (!input || !input.classList || !input.classList.contains('num-input')) return;
    var field = input.closest('.adsr-field[data-min][data-max]');
    if (field) _adsrSyncFill(field);
  });
  document.addEventListener('change', function (e) {
    var input = e.target;
    if (!input || !input.classList || !input.classList.contains('num-input')) return;
    var field = input.closest('.adsr-field[data-min][data-max]');
    if (field) _adsrSyncFill(field);
  });

  // ─── slider drag ─────────────────────────────────────────
  // .slider[data-name][data-min][data-max] → POSTs to /set/param
  var _sliderDrag = null;
  function _sliderPaint(el, value, min, max) {
    var pct = Math.max(0, Math.min(1, (value - min) / (max - min)));
    var fill = el.querySelector('.fill');
    var knob = el.querySelector('.knob');
    var val = el.querySelector('.val');
    if (knob) knob.style.left = (pct * 100).toFixed(1) + '%';
    if (val) val.textContent = value.toFixed(2);
    if (fill) {
      if (el.classList.contains('bipolar')) {
        var p50 = pct * 100;
        fill.style.width = Math.abs(p50 - 50).toFixed(1) + '%';
        fill.style.left = Math.min(50, p50).toFixed(1) + '%';
      } else {
        fill.style.width = (pct * 100).toFixed(1) + '%';
      }
    }
    el.setAttribute('aria-valuenow', value.toFixed(4));
    el.setAttribute('aria-valuetext', value.toFixed(2));
  }
  function _sliderCommit(el, value) {
    var fd = new FormData();
    fd.append(el.getAttribute('data-name'), value.toFixed(4));
    fetch('/set/param', { method: 'POST', body: fd });
  }
  document.addEventListener('pointerdown', function (e) {
    if (_sliderDrag) return;
    var t = e.target.closest('.slider[data-name]');
    if (!t) return;
    e.preventDefault();
    var track = t.querySelector('.track');
    if (!track) return;
    var rect = track.getBoundingClientRect();
    var min  = parseFloat(t.getAttribute('data-min') || '0');
    var max  = parseFloat(t.getAttribute('data-max') || '1');
    _sliderDrag = { el: t, track: track, rect: rect, min: min, max: max,
                    name: t.getAttribute('data-name'), bipolar: t.classList.contains('bipolar'),
                    pointerId: e.pointerId };
    _capture(t, e);
  });
  document.addEventListener('pointermove', function (e) {
    if (!_samePointer(_sliderDrag, e)) return;
    var d = _sliderDrag;
    var pct = Math.max(0, Math.min(1, (e.clientX - d.rect.left) / d.rect.width));
    var v   = d.min + pct * (d.max - d.min);
    _sliderPaint(d.el, v, d.min, d.max);
    d.value = v;
  });
  _onDragEnd(function () {
    if (!_sliderDrag) return;
    var d = _sliderDrag;
    _sliderDrag = null;
    if (d.value === undefined) return;
    _sliderCommit(d.el, d.value);
  });

  // Keyboard parity for custom ARIA sliders.
  // Arrows move 1% of range (Shift = 10%); Home/End jump to bounds.
  document.addEventListener('keydown', function (e) {
    var el = e.target.closest && e.target.closest('.slider[role="slider"]');
    if (!el || el.hasAttribute('data-disabled')) return;
    var keys = ['ArrowLeft', 'ArrowDown', 'ArrowRight', 'ArrowUp', 'Home', 'End'];
    if (keys.indexOf(e.key) === -1) return;
    e.preventDefault();
    var min = parseFloat(el.getAttribute('data-min') || '0');
    var max = parseFloat(el.getAttribute('data-max') || '1');
    var value = parseFloat(el.getAttribute('aria-valuenow') || min);
    if (!isFinite(min) || !isFinite(max) || max <= min) return;
    if (!isFinite(value)) value = min;
    if (e.key === 'Home') value = min;
    else if (e.key === 'End') value = max;
    else {
      var direction = (e.key === 'ArrowRight' || e.key === 'ArrowUp') ? 1 : -1;
      value += direction * (max - min) * (e.shiftKey ? 0.10 : 0.01);
      value = Math.max(min, Math.min(max, value));
    }
    _sliderPaint(el, value, min, max);
    _sliderCommit(el, value);
  });

  // Hidden file inputs remain reachable through their visible trigger labels.
  document.addEventListener('keydown', function (e) {
    var trigger = e.target.closest && e.target.closest('[data-file-trigger]');
    if (!trigger || (e.key !== 'Enter' && e.key !== ' ')) return;
    var input = trigger.querySelector('input[type="file"]');
    if (!input) return;
    e.preventDefault();
    input.click();
  });

  // Enter inside Freq Follow's number fields must not submit the form.
  //
  // HTML implicit submission fires the form's DEFAULT BUTTON — the first
  // submit button in tree order — whenever Enter is pressed in a text-ish
  // input. #conform-form is one <form> wrapping the whole function, so its
  // Smooth / Sense / Strength fields have always had a default button behind
  // them; until 2026-08-13 that was `conform_reference=middle`, and pressing
  // Enter to commit a number silently reset Ref to Meet. Nobody noticed
  // because the reset is invisible unless you were on ▸A or ▸B.
  //
  // Moving CONFORM | RAW into .fn-head made `conform_prerender` the first
  // submit button, which would have upgraded that latent bug into "Enter runs
  // the whole conform analysis". Rather than order the markup around a
  // browser default — which would have put the buttons in the wrong tab order
  // to fix a bug in a different mechanism — block implicit submission here.
  //
  // Nothing is lost by blocking it: every field in this form posts itself.
  // The numbers carry hx-post/hx-trigger="change", and `change` fires on
  // Enter, so the value still commits — it just no longer also presses a
  // button the user cannot see.
  document.addEventListener('keydown', function (e) {
    if (e.key !== 'Enter' || e.altKey || e.ctrlKey || e.metaKey) return;
    var el = e.target;
    if (!el || !el.closest || el.tagName !== 'INPUT') return;
    if (el.type !== 'number' && el.type !== 'text') return;
    if (!el.closest('#conform-form')) return;
    e.preventDefault();
    el.blur();                 // commit via `change`, the way Tab would
  });

  // ─── XY pad drag ─────────────────────────────────────────
  // .engine-pad → updates .puck position, POSTs pad_x/pad_y to /set/engine
  // `_xyCurrent` is exposed at the IIFE scope so the
  // record RAF loop below can sample the live pad position regardless
  // of whether the user is actively dragging. The drag handlers
  // update it on pointermove; the record loop reads it each tick.
  var _xyDrag = null;
  var _xyCurrent = { x: 0.5, y: 0.5 };
  // Seed from any existing puck in the DOM on script init so first-tick
  // sample isn't (0.5, 0.5) if the user already positioned the puck.
  (function _seedPuck () {
    var pucks = document.querySelectorAll('.engine-pad .puck');
    pucks.forEach(function (p) {
      var l = parseFloat(p.style.left); var t = parseFloat(p.style.top);
      if (!isNaN(l) && !isNaN(t)) {
        _xyCurrent.x = Math.max(0, Math.min(1, l / 100));
        _xyCurrent.y = Math.max(0, Math.min(1, t / 100));
      }
    });
  })();
  document.addEventListener('pointerdown', function (e) {
    if (_xyDrag) return;
    var t = e.target.closest('.engine-pad');
    if (!t) return;
    e.preventDefault();
    _xyDrag = { el: t, rect: t.getBoundingClientRect(), pointerId: e.pointerId };
    _capture(t, e);
  });
  document.addEventListener('pointermove', function (e) {
    if (!_samePointer(_xyDrag, e)) return;
    var r  = _xyDrag.rect;
    var px = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    var py = Math.max(0, Math.min(1, (e.clientY - r.top)  / r.height));
    var puck = _xyDrag.el.querySelector('.puck');
    if (puck) { puck.style.left = (px * 100).toFixed(1) + '%';
                puck.style.top  = (py * 100).toFixed(1) + '%'; }
    _xyDrag.px = px; _xyDrag.py = py;
    _xyCurrent.x = px; _xyCurrent.y = py;
  });
  _onDragEnd(function () {
    if (!_xyDrag) return;
    var d = _xyDrag;
    _xyDrag = null;
    if (d.px === undefined) return;
    var fd = new FormData();
    fd.append('pad_x', d.px.toFixed(4));
    fd.append('pad_y', d.py.toFixed(4));
    fetch('/set/engine', { method: 'POST', body: fd });
  });

  // ─── XY pad recording ────────────────────────────────────
  // Restored from the legacy main.js::toggleXYRec.
  // RAF loop captures the live puck position for `state.length`
  // seconds (button data-length), downsamples to ~10 Hz (one node
  // per 100 ms — matches the legacy spec), and POSTs two MSEG arrays
  // (x, y) to /set/xy/envelopes. Server then sanitizes via the same
  // _sanitize_mseg_segments path that the 1D MSEG editor uses.
  var _xyRec = null;  // { active, buffer, lengthSec, startMs, button, ledEl, labelEl }
  function _xyRecStart (btn) {
    if (_xyRec && _xyRec.active) return;
    var lenSec = parseFloat(btn.getAttribute('data-length')) || 2.0;
    _xyRec = {
      active: true,
      buffer: [],
      lengthSec: lenSec,
      startMs: performance.now(),
      button: btn,
      ledEl: btn.querySelector('#btn-xy-rec-led'),
      labelEl: btn.querySelector('#btn-xy-rec-label'),
      endpoint: btn.getAttribute('data-rec-endpoint'),
    };
    btn.classList.add('is-on');
    if (_xyRec.ledEl) _xyRec.ledEl.classList.add('on');
    var tick = function () {
      if (!_xyRec || !_xyRec.active) return;
      var tSec = (performance.now() - _xyRec.startMs) / 1000.0;
      _xyRec.buffer.push({ t: tSec, x: _xyCurrent.x, y: _xyCurrent.y });
      var remain = Math.max(0, _xyRec.lengthSec - tSec);
      if (_xyRec.labelEl) _xyRec.labelEl.textContent = 'STOP ' + remain.toFixed(1) + 's';
      if (tSec >= _xyRec.lengthSec) {
        _xyRecStop();
      } else {
        requestAnimationFrame(tick);
      }
    };
    requestAnimationFrame(tick);
  }
  function _xyRecStop () {
    if (!_xyRec || !_xyRec.active) return;
    _xyRec.active = false;
    var btn = _xyRec.button;
    if (_xyRec.ledEl) _xyRec.ledEl.classList.remove('on');
    btn.classList.remove('is-on');
    if (_xyRec.labelEl) _xyRec.labelEl.textContent = 'REC';

    // Downsample to ~10 Hz (one node per ~100 ms across the recorded
    // duration). Mirrors the legacy main.js spec: nearest-time sample
    // at each target. Sorted by time first (RAF order is monotonic
    // but be defensive).
    var buf = _xyRec.buffer.slice().sort(function (a, b) { return a.t - b.t; });
    var lenSec = _xyRec.lengthSec;
    var endpoint = _xyRec.endpoint;
    _xyRec = null;

    if (buf.length < 2) return;  // nothing to commit
    // Cap at 64 to match the server-side _MSEG_MAX_SEGMENTS.
    // Going over would force a server-side downsample anyway; capping
    // here keeps the POST payload tight AND guarantees i/(targetN-1)
    // produces frac=0 at i=0 and frac=1 at i=targetN-1, so the
    // recorded automation always spans [0, lenSec] of the render.
    // (Before the cap, a 10 s render produced 100 nodes, server kept
    // the first 64, automation truncated at x=0.636.)
    var targetN = Math.max(2, Math.min(64, Math.floor(lenSec * 10)));
    var xSegs = [];
    var ySegs = [];
    for (var i = 0; i < targetN; i++) {
      var frac = i / (targetN - 1);
      var targetT = frac * lenSec;
      var best = buf[0];
      var bestD = Math.abs(buf[0].t - targetT);
      for (var j = 1; j < buf.length; j++) {
        var d = Math.abs(buf[j].t - targetT);
        if (d < bestD) { bestD = d; best = buf[j]; }
      }
      xSegs.push({ x: frac, y: best.x, tension: 0 });
      ySegs.push({ x: frac, y: best.y, tension: 0 });
    }

    var fd = new FormData();
    fd.append('x', JSON.stringify(xSegs));
    fd.append('y', JSON.stringify(ySegs));
    fetch(endpoint, { method: 'POST', body: fd, headers: { 'HX-Request': 'true' } })
      .then(function () {
        // Re-render the page so the new MSEG editors appear.
        // The route is /set/xy/envelopes which returns a redirect via
        // _resp('morph') for non-HTMX; HTMX swap won't help here
        // because we need a fuller engine-area refresh. Simplest:
        // re-render the page so the server-rendered MSEG pair view
        // takes over — in place, keeping this tab's state (2026-08-13).
        _softReload();
      })
      .catch(function () {
        // On network/server error, surface a console hint and don't
        // wipe the existing engine view.
        console.error('[xy_rec] envelope post failed');
      });
  }
  document.addEventListener('click', function (e) {
    var btn = e.target.closest('#btn-xy-rec');
    if (!btn) return;
    e.preventDefault();
    if (_xyRec && _xyRec.active) {
      _xyRecStop();
    } else {
      _xyRecStart(btn);
    }
  });

  // ─── curve editor — RETIRED 2026-05-28 ─────
  // The CURVE engine mode was removed because its UX overlapped
  // fully with MSEG (identical _build_mseg math, different chrome).
  // The pointerdown / pointermove / pointerup / click / contextmenu /
  // wheel handlers that scoped to `#engine-canvas .node` and
  // `#engine-canvas .endcap`, the _collectCurveNodes,
  // _pushCurveNodes, and _rebuildCurvePath helpers, plus the
  // canvas insert / delete / tension-wheel handlers, all lived
  // here. They posted to /set/curve which has also been retired.
  // The MSEG editor below uses its own .mseg-node / .mseg-endcap
  // selectors and its own handlers — no shared code with the
  // deleted curve path.

  // ─── MSEG editor (mode-mseg) ─────────────────────────────
  // Multi-Segment Envelope Generator. Segments are dicts of
  // {x, y, tension}. The math here MUST mirror
  // engine/ui_state.py::mseg_sample (which mirrors
  // engine/morph.py::_build_mseg) so visual === audio. Endpoint
  // segments are pinned at x=0 and x=1; interior ones can move
  // freely along x but stay sorted on commit.
  function _collectMsegSegments(canvas) {
    var nodes = Array.from(canvas.querySelectorAll('.mseg-node, .mseg-endcap'));
    var data = nodes.map(function (n) {
      var l  = parseFloat(n.style.left) || 0;
      var t  = parseFloat(n.style.top)  || 0;
      var tn = parseFloat(n.getAttribute('data-tension') || '0');
      // Force endpoints to x=0 / x=1 regardless of any drag drift.
      var isEnd = n.classList.contains('mseg-endcap');
      var firstEnd = isEnd && nodes.indexOf(n) === 0;
      var lastEnd  = isEnd && nodes.indexOf(n) === nodes.length - 1;
      var x = firstEnd ? 0 : (lastEnd ? 1 : l / 100);
      return { x: x, y: 1 - t / 100, tension: tn };
    });
    data.sort(function (a, b) { return a.x - b.x; });
    return data;
  }

  // Owner ruling 2026-08-14: the preset menus SHOW which preset is loaded,
  // instead of clearing themselves the moment one is applied ("i pick 'hold'
  // preset in 2 way [and] the menu shows 'curve' when its a flat line").
  //
  // Holding the selection is only honest while something drops it once the
  // shape stops matching, so this is the live half of that rule: edit a node
  // and the menu falls back to its placeholder. The server derives the same
  // answer independently on any full render (ui_routes.active_mseg_preset /
  // active_xy_preset compare the curve against the preset tables). Neither
  // side stores an "active preset" name — a stored name is a second copy of
  // the shape, and one drag makes it false.
  //
  // Index 0 is the disabled placeholder in both menus.
  function _clearPresetMenu(aria) {
    var sel = document.querySelector('.preset-select[aria-label="' + aria + '"]');
    if (sel && sel.selectedIndex !== 0) sel.selectedIndex = 0;
  }

  function _pushMsegSegments(canvas) {
    var endpoint = canvas.getAttribute('data-mseg-endpoint');
    if (!endpoint) return;
    // Every node edit — drag, add, delete, tension-scroll, keyboard, reset —
    // commits through here, which is why the clear hangs off this function
    // rather than off six call sites.
    _clearPresetMenu('Envelope presets');
    var segs = _collectMsegSegments(canvas);
    var fd = new FormData();
    fd.append('segments', JSON.stringify(segs));
    fetch(endpoint, { method: 'POST', body: fd, headers: { 'HX-Request': 'true' } });
  }

  function _rebuildMsegPath(canvas) {
    var svg  = canvas.querySelector('svg.mode-mseg');
    var path = svg && svg.querySelector('path.curve');
    if (!path) return;
    // Area fill under the curve tracks live drags too
    var fill = svg.querySelector('path.curve-fill');
    var segs = _collectMsegSegments(canvas);
    if (segs.length < 2) {
      path.setAttribute('d', '');
      if (fill) fill.setAttribute('d', '');
      return;
    }
    // Mirror engine/ui_state.py::mseg_sample math: piecewise with
    // tension-as-exponent. N is draw resolution for the live-drag
    // mirror only; 96 showed visible faceting on high-tension bends,
    // so it tracks the server's raised draw resolution.
    var N = 256;
    var d = '';
    for (var i = 0; i < N; i++) {
      var t = i / Math.max(N - 1, 1);
      var y = segs[0].y;
      if (t <= segs[0].x) y = segs[0].y;
      else if (t >= segs[segs.length - 1].x) y = segs[segs.length - 1].y;
      else {
        for (var j = 0; j < segs.length - 1; j++) {
          var x0 = segs[j].x, x1 = segs[j + 1].x;
          if (x0 <= t && t <= x1) {
            var segLen = Math.max(x1 - x0, 1e-10);
            var local  = (t - x0) / segLen;
            var ten    = Math.max(-1, Math.min(1, segs[j].tension || 0));
            if (Math.abs(ten) > 1e-6) {
              var k = Math.max(0.1, Math.min(10.0, Math.pow(2, -ten * 2)));
              local = Math.pow(local, k);
            }
            y = segs[j].y + (segs[j + 1].y - segs[j].y) * local;
            break;
          }
        }
      }
      y = Math.max(0, Math.min(1, y));
      var sx = (t * 100).toFixed(2);
      var sy = ((1 - y) * 100).toFixed(2);
      d += (i === 0 ? 'M ' : ' L ') + sx + ',' + sy;
    }
    path.setAttribute('d', d);
    if (fill) fill.setAttribute('d', d + ' L 100,100 L 0,100 Z');
  }

  var _msegDrag = null;
  document.addEventListener('pointerdown', function (e) {
    if (e.button !== 0 || _msegDrag) return;
    var node = e.target.closest('#engine-canvas .mseg-node, #engine-canvas .mseg-endcap');
    if (!node) return;
    e.preventDefault();
    var canvas = document.getElementById('engine-canvas');
    if (!canvas) return;
    node.classList.add('is-dragging');
    _msegDrag = {
      node: node,
      canvas: canvas,
      isEnd: node.classList.contains('mseg-endcap'),
      pointerId: e.pointerId,
    };
    _capture(node, e);
  });
  document.addEventListener('pointermove', function (e) {
    if (!_samePointer(_msegDrag, e)) return;
    var rect = _msegDrag.canvas.getBoundingClientRect();
    var y = Math.max(0, Math.min(1, 1 - (e.clientY - rect.top) / rect.height));
    _msegDrag.node.style.top = ((1 - y) * 100).toFixed(2) + '%';
    if (!_msegDrag.isEnd) {
      // Interior segments move on x too (clamped to [0,1]; sort happens
      // server-side via _sanitize_mseg_segments).
      var x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      _msegDrag.node.style.left = (x * 100).toFixed(2) + '%';
    }
    _msegDrag.moved = true;
    _msegSyncAria(_msegDrag.node);
    _rebuildMsegPath(_msegDrag.canvas);
  });
  _onDragEnd(function () {
    if (!_msegDrag) return;
    var d = _msegDrag;
    _msegDrag = null;
    d.node.classList.remove('is-dragging');
    if (!d.moved) return;
    _pushMsegSegments(d.canvas);
  });

  // Click on empty canvas in MSEG mode → insert new segment at click.
  // The earlier curve-mode click handler bails on non-curve modes, so
  // this one bails on non-mseg modes; both can coexist.
  document.addEventListener('click', function (e) {
    var canvas = e.target.closest('#engine-canvas');
    if (!canvas) return;
    if (e.target.closest('#engine-canvas .mseg-node, #engine-canvas .mseg-endcap')) return;
    var engine = canvas.closest('.engine');
    if (!engine || engine.getAttribute('data-mode') !== 'mseg') return;
    var rect = canvas.getBoundingClientRect();
    var x = Math.max(0.01, Math.min(0.99, (e.clientX - rect.left) / rect.width));
    var y = Math.max(0, Math.min(1, 1 - (e.clientY - rect.top) / rect.height));
    var holder = canvas.querySelector('.mseg-nodes');
    if (!holder) return;
    var n = document.createElement('div');
    n.className = 'mseg-node';
    // A node inserted here must be as keyboard-reachable as a server-
    // rendered one, or clicking to add a point would silently produce
    // something only a mouse can then edit (until the next full re-render).
    n.setAttribute('role', 'slider');
    n.setAttribute('tabindex', '0');
    n.setAttribute('data-tension', '0.00');
    n.setAttribute('aria-label', 'Envelope point');
    n.setAttribute('aria-valuemin', '0');
    n.setAttribute('aria-valuemax', '100');
    n.style.cssText =
      'position:absolute;' +
      'left:' + (x * 100).toFixed(2) + '%;' +
      'top:'  + ((1 - y) * 100).toFixed(2) + '%;' +
      'width:10px;height:10px;margin-left:-5px;margin-top:-5px;' +
      'border-radius:50%;background:var(--cyan);' +
      'border:2px solid var(--cyan-ink);' +
      'pointer-events:auto;cursor:grab;';
    // Insert before the LAST endcap so DOM order = sorted x order.
    var endcaps = holder.querySelectorAll('.mseg-endcap');
    var lastEnd = endcaps[endcaps.length - 1];
    if (lastEnd) holder.insertBefore(n, lastEnd); else holder.appendChild(n);
    _msegSyncAria(n);
    _rebuildMsegPath(canvas);
    _pushMsegSegments(canvas);
  });

  // Right-click on an interior MSEG node → delete (never endpoints).
  document.addEventListener('contextmenu', function (e) {
    var node = e.target.closest('#engine-canvas .mseg-node');
    if (!node) return;
    if (node.classList.contains('mseg-endcap')) return;
    e.preventDefault();
    node.remove();
    var canvas = document.getElementById('engine-canvas');
    if (!canvas) return;
    _rebuildMsegPath(canvas);
    _pushMsegSegments(canvas);
  });

  // Scroll on an MSEG node → adjust tension ±0.1 (clamped [-1,1]).
  // Visual node size scales with |tension| as a subtle proxy.
  function _msegSetTension(node, next) {
    next = Math.max(-1, Math.min(1, next));
    node.setAttribute('data-tension', next.toFixed(2));
    var size = 10 + Math.abs(next) * 4;
    node.style.width  = size + 'px';
    node.style.height = size + 'px';
    node.style.marginLeft = (-size / 2) + 'px';
    node.style.marginTop  = (-size / 2) + 'px';
    return next;
  }
  document.addEventListener('wheel', function (e) {
    var node = e.target.closest('#engine-canvas .mseg-node, #engine-canvas .mseg-endcap');
    if (!node) return;
    e.preventDefault();
    var cur  = parseFloat(node.getAttribute('data-tension') || '0');
    _msegSetTension(node, cur - Math.sign(e.deltaY) * 0.1);
    var canvas = document.getElementById('engine-canvas');
    if (!canvas) return;
    _msegSyncAria(node);
    _rebuildMsegPath(canvas);
    _pushMsegSegments(canvas);
  }, { passive: false });

  // Keyboard path for MSEG nodes. The envelope is one
  // of the two controls a user spends the most creative time in, and it had
  // no keyboard access of any kind — the five presets were reachable, so you
  // could pick a shape but never edit one, and the scroll-to-bend gesture
  // had no equivalent at all.
  //   arrows          move the point (level, and time for interior points)
  //   Shift+up/down   bend the segment — the wheel gesture's equivalent
  //   Home / End      jump the point to the start or end of its axis
  //   Delete          remove an interior point, as right-click does
  function _msegSyncAria(node) {
    var canvas = document.getElementById('engine-canvas');
    if (!canvas) return;
    var x = parseFloat(node.style.left) || 0;
    var y = 100 - (parseFloat(node.style.top) || 0);
    var tension = parseFloat(node.getAttribute('data-tension') || '0');
    node.setAttribute('aria-valuenow', y.toFixed(1));
    node.setAttribute('aria-valuetext',
      'level ' + y.toFixed(1) + '%, time ' + x.toFixed(1) + '%, tension '
      + tension.toFixed(2));
  }
  document.addEventListener('keydown', function (e) {
    var node = e.target.closest &&
      e.target.closest('#engine-canvas .mseg-node, #engine-canvas .mseg-endcap');
    if (!node) return;
    var canvas = document.getElementById('engine-canvas');
    if (!canvas) return;
    var isEnd = node.classList.contains('mseg-endcap');
    var step = e.shiftKey ? 5 : 1;      // percent of the canvas
    var x = parseFloat(node.style.left) || 0;
    var y = 100 - (parseFloat(node.style.top) || 0);
    var handled = true;

    if (e.shiftKey && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) {
      // Shift+vertical is the bend, so it must be tested BEFORE the plain
      // vertical move or the coarse level step would swallow it.
      var cur = parseFloat(node.getAttribute('data-tension') || '0');
      _msegSetTension(node, cur + (e.key === 'ArrowUp' ? 0.1 : -0.1));
    } else if (e.key === 'ArrowUp')    { y = Math.min(100, y + step); }
    else if (e.key === 'ArrowDown')    { y = Math.max(0, y - step); }
    else if (e.key === 'ArrowRight')   { if (isEnd) return; x = Math.min(100, x + step); }
    else if (e.key === 'ArrowLeft')    { if (isEnd) return; x = Math.max(0, x - step); }
    else if (e.key === 'Home')         { if (isEnd) return; x = 0; }
    else if (e.key === 'End')          { if (isEnd) return; x = 100; }
    else if (e.key === 'Delete' || e.key === 'Backspace') {
      // Endpoints are never removable — same rule the context menu follows.
      if (isEnd) return;
      e.preventDefault();
      var focusNext = node.nextElementSibling || node.previousElementSibling;
      node.remove();
      _rebuildMsegPath(canvas);
      _pushMsegSegments(canvas);
      if (focusNext && focusNext.focus) {
        try { focusNext.focus({ preventScroll: true }); } catch (_) {}
      }
      return;
    } else { handled = false; }

    if (!handled) return;
    e.preventDefault();
    node.style.left = x.toFixed(2) + '%';
    node.style.top  = (100 - y).toFixed(2) + '%';
    _msegSyncAria(node);
    _rebuildMsegPath(canvas);
    _pushMsegSegments(canvas);
  });

  // ─── XY pad MSEG-pair editor (mode-pad + recorded automation) ──
  // Restore per-axis node editing for the recorded XY
  // pad envelopes. Two independent .xy-pair-canvas elements (one per
  // axis); each holds .xy-pair-node / .xy-pair-endcap markers laid
  // out like the 1D MSEG editor. Math mirrors _collectMsegSegments /
  // _rebuildMsegPath so visual === audio (engine/morph.py::_build_mseg
  // is the canonical formula). On commit, POST both axes' segment
  // arrays to /set/xy/envelopes (the server re-runs the same
  // _sanitize_mseg_segments path used at record time).
  function _xyPairCollectAxis (axisCanvas) {
    var nodes = Array.from(axisCanvas.querySelectorAll(
      '.xy-pair-node, .xy-pair-endcap'));
    var data = nodes.map(function (n) {
      var l  = parseFloat(n.style.left) || 0;
      var t  = parseFloat(n.style.top)  || 0;
      var tn = parseFloat(n.getAttribute('data-tension') || '0');
      var isEnd = n.classList.contains('xy-pair-endcap');
      var firstEnd = isEnd && nodes.indexOf(n) === 0;
      var lastEnd  = isEnd && nodes.indexOf(n) === nodes.length - 1;
      var x = firstEnd ? 0 : (lastEnd ? 1 : l / 100);
      return { x: x, y: 1 - t / 100, tension: tn };
    });
    data.sort(function (a, b) { return a.x - b.x; });
    return data;
  }
  function _xyPairPush () {
    var wrap = document.getElementById('xy-pair-edit');
    if (!wrap) return;
    var endpoint = wrap.getAttribute('data-endpoint');
    if (!endpoint) return;
    var xCanvas = wrap.querySelector('.xy-pair-canvas[data-axis="x"]');
    var yCanvas = wrap.querySelector('.xy-pair-canvas[data-axis="y"]');
    if (!xCanvas || !yCanvas) return;
    // 4-way counterpart of the clear in _pushMsegSegments — hand-editing a
    // lane means the recorded motion is no longer the named path, so the menu
    // stops claiming it. See that function for the full reasoning.
    _clearPresetMenu('Pad path presets');
    var xSegs = _xyPairCollectAxis(xCanvas);
    var ySegs = _xyPairCollectAxis(yCanvas);
    var fd = new FormData();
    fd.append('x', JSON.stringify(xSegs));
    fd.append('y', JSON.stringify(ySegs));
    fetch(endpoint, { method: 'POST', body: fd, headers: { 'HX-Request': 'true' } });
  }
  function _xyPairRebuild (axisCanvas) {
    // The XY pair view uses a <polyline> not a Bezier path, so we
    // re-emit straight segments. Tension affects the actual audio
    // (server _build_mseg), so visual gets a piecewise approximation
    // here using the same exponent-of-local-t formula at N=64 sample
    // points per segment — visually indistinguishable from the audio
    // mapping.
    var svg = axisCanvas.querySelector('.xy-pair-svg');
    var poly = svg && svg.querySelector('polyline');
    if (!poly) return;
    var segs = _xyPairCollectAxis(axisCanvas);
    if (segs.length < 2) { poly.setAttribute('points', ''); return; }
    var pts = '';
    var N = 64;
    for (var i = 0; i <= N; i++) {
      var t = i / N;
      var y;
      if (t <= segs[0].x) y = segs[0].y;
      else if (t >= segs[segs.length - 1].x) y = segs[segs.length - 1].y;
      else {
        for (var j = 0; j < segs.length - 1; j++) {
          var x0 = segs[j].x, x1 = segs[j + 1].x;
          if (x0 <= t && t <= x1) {
            var segLen = Math.max(x1 - x0, 1e-10);
            var local  = (t - x0) / segLen;
            var ten    = Math.max(-1, Math.min(1, segs[j].tension || 0));
            if (Math.abs(ten) > 1e-6) {
              var k = Math.max(0.1, Math.min(10.0, Math.pow(2, -ten * 2)));
              local = Math.pow(local, k);
            }
            y = segs[j].y + (segs[j + 1].y - segs[j].y) * local;
            break;
          }
        }
      }
      y = Math.max(0, Math.min(1, y));
      pts += (t * 100).toFixed(2) + ',' + ((1 - y) * 100).toFixed(2) + ' ';
    }
    poly.setAttribute('points', pts);
  }

  var _xyPairDrag = null;
  document.addEventListener('pointerdown', function (e) {
    if (e.button !== 0 || _xyPairDrag) return;
    var node = e.target.closest('.xy-pair-node, .xy-pair-endcap');
    if (!node) return;
    var axisCanvas = node.closest('.xy-pair-canvas');
    if (!axisCanvas) return;
    e.preventDefault();
    node.classList.add('is-dragging');
    _xyPairDrag = {
      node: node,
      canvas: axisCanvas,
      isEnd: node.classList.contains('xy-pair-endcap'),
      moved: false,
      pointerId: e.pointerId,
    };
    _capture(node, e);
  });
  document.addEventListener('pointermove', function (e) {
    if (!_samePointer(_xyPairDrag, e)) return;
    var rect = _xyPairDrag.canvas.getBoundingClientRect();
    var y = Math.max(0, Math.min(1, 1 - (e.clientY - rect.top) / rect.height));
    _xyPairDrag.node.style.top = ((1 - y) * 100).toFixed(2) + '%';
    if (!_xyPairDrag.isEnd) {
      var x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      _xyPairDrag.node.style.left = (x * 100).toFixed(2) + '%';
    }
    _xyPairDrag.moved = true;
    _xyPairRebuild(_xyPairDrag.canvas);
  });
  _onDragEnd(function () {
    if (!_xyPairDrag) return;
    var d = _xyPairDrag;
    _xyPairDrag = null;
    d.node.classList.remove('is-dragging');
    if (!d.moved) return;
    _xyPairPush();
  });

  // Scroll on an XY-pair node → adjust tension ±0.1.
  document.addEventListener('wheel', function (e) {
    var node = e.target.closest('.xy-pair-node, .xy-pair-endcap');
    if (!node) return;
    e.preventDefault();
    var cur  = parseFloat(node.getAttribute('data-tension') || '0');
    var next = Math.max(-1, Math.min(1, cur - Math.sign(e.deltaY) * 0.1));
    node.setAttribute('data-tension', next.toFixed(2));
    var size = 8 + Math.abs(next) * 3;
    node.style.width  = size + 'px';
    node.style.height = size + 'px';
    node.style.marginLeft = (-size / 2) + 'px';
    node.style.marginTop  = (-size / 2) + 'px';
    var axisCanvas = node.closest('.xy-pair-canvas');
    if (!axisCanvas) return;
    _xyPairRebuild(axisCanvas);
    _xyPairPush();
  }, { passive: false });

  // Click on empty XY-pair canvas → insert new interior node at click.
  document.addEventListener('click', function (e) {
    var axisCanvas = e.target.closest('.xy-pair-canvas');
    if (!axisCanvas) return;
    if (e.target.closest('.xy-pair-node, .xy-pair-endcap')) return;
    var rect = axisCanvas.getBoundingClientRect();
    var x = Math.max(0.01, Math.min(0.99, (e.clientX - rect.left) / rect.width));
    var y = Math.max(0, Math.min(1, 1 - (e.clientY - rect.top) / rect.height));
    var axis = axisCanvas.getAttribute('data-axis') || 'x';
    var color = axis === 'x' ? 'var(--cyan)' : 'var(--src-b)';
    var holder = axisCanvas.querySelector('.xy-pair-nodes');
    if (!holder) return;
    var n = document.createElement('div');
    n.className = 'xy-pair-node';
    n.setAttribute('data-axis', axis);
    n.setAttribute('data-tension', '0');
    n.style.cssText =
      'position:absolute;' +
      'left:' + (x * 100).toFixed(2) + '%;' +
      'top:'  + ((1 - y) * 100).toFixed(2) + '%;' +
      'width:8px;height:8px;margin-left:-4px;margin-top:-4px;' +
      'border-radius:50%;background:' + color + ';' +
      'border:2px solid var(--bg-page);' +
      'pointer-events:auto;cursor:grab;';
    var endcaps = holder.querySelectorAll('.xy-pair-endcap');
    var lastEnd = endcaps[endcaps.length - 1];
    if (lastEnd) holder.insertBefore(n, lastEnd); else holder.appendChild(n);
    _xyPairRebuild(axisCanvas);
    _xyPairPush();
  });

  // Right-click an interior XY-pair node → delete (endpoints stay).
  document.addEventListener('contextmenu', function (e) {
    var node = e.target.closest('.xy-pair-node');
    if (!node) return;
    if (node.classList.contains('xy-pair-endcap')) return;
    e.preventDefault();
    var axisCanvas = node.closest('.xy-pair-canvas');
    node.remove();
    if (axisCanvas) {
      _xyPairRebuild(axisCanvas);
      _xyPairPush();
    }
  });

  // ─── drag-number component (DN) ──────────────────────────
  // Vertical mouse-drag on any .num-input scrubs the value in
  // increments of the input's step attribute. Holding shift makes
  // the increment 10× larger; alt makes it 0.1×. The input still
  // accepts typed values; drag is an additional affordance.
  var _dnDrag = null;
  document.addEventListener('pointerdown', function (e) {
    if (e.button !== 0 || _dnDrag) return;
    // Deliberately NOT converted for touch. Everything else in this file
    // became pointer-driven, but a vertical scrub starting on a text field
    // is exactly the gesture a touch user makes to scroll the page, and
    // claiming it would also cost them caret placement. The input still
    // accepts typed values, which is the primary path here anyway — drag
    // is the additional affordance, not the only one. Pen keeps it because
    // a stylus hovers and clicks like a mouse.
    if (e.pointerType && e.pointerType !== 'mouse' && e.pointerType !== 'pen') return;
    var inp = e.target.closest('input.num-input[type="number"]');
    if (!inp || inp.readOnly || inp.disabled) return;
    // Don't hijack a click on the up/down spinners — those are
    // implementation-defined and ignoring the press is safer than
    // attempting to discriminate by sub-pixel hit-test. Detect by
    // checking if the click was very close to the right edge.
    var rect = inp.getBoundingClientRect();
    if (e.clientX > rect.right - 14) return;
    var step = parseFloat(inp.getAttribute('step')) || 1;
    var cur  = parseFloat(inp.value) || 0;
    _dnDrag = {
      input: inp, startY: e.clientY, startVal: cur, step: step,
      moved: false, pointerId: e.pointerId,
    };
    _capture(inp, e);
    inp.classList.add('dn-dragging');
  });
  document.addEventListener('pointermove', function (e) {
    if (!_samePointer(_dnDrag, e)) return;
    var dy = _dnDrag.startY - e.clientY;          // up = increase
    if (Math.abs(dy) < 2 && !_dnDrag.moved) return;
    _dnDrag.moved = true;
    var mult = 1;
    if (e.shiftKey) mult = 10;
    else if (e.altKey) mult = 0.1;
    var next = _dnDrag.startVal + dy * _dnDrag.step * mult;
    // Round to step grid to avoid float crud in the displayed value
    var s = _dnDrag.step * mult;
    next = Math.round(next / s) * s;
    // Respect min/max if set
    var mn = parseFloat(_dnDrag.input.getAttribute('min'));
    var mx = parseFloat(_dnDrag.input.getAttribute('max'));
    if (!isNaN(mn) && next < mn) next = mn;
    if (!isNaN(mx) && next > mx) next = mx;
    var nstr = (s >= 1) ? String(Math.round(next))
                        : next.toFixed(Math.max(0, -Math.floor(Math.log10(s))));
    if (_dnDrag.input.value !== nstr) {
      _dnDrag.input.value = nstr;
    }
    e.preventDefault();
  });
  _onDragEnd(function () {
    if (!_dnDrag) return;
    var d = _dnDrag;
    _dnDrag = null;
    d.input.classList.remove('dn-dragging');
    if (!d.moved) return;
    // Fire change so existing hx-post / onchange handlers pick it up
    d.input.dispatchEvent(new Event('change', { bubbles: true }));
  });

  // ─── trim handle dragging on source waveforms ────────────
  // Drag left/right to pull the handle; release commits the new
  // normalized trim_start / trim_end to the source. Double-click on
  // a handle resets the range to its edge (0 for start, 1 for end).
  var _trimDrag = null;
  document.addEventListener('pointerdown', function (e) {
    if (_trimDrag) return;
    var h = e.target.closest('.source .wave .trim-handle');
    if (!h) return;
    e.preventDefault();
    var wave = h.closest('.wave');
    if (!wave) return;
    _trimDrag = {
      handle: h,
      wave:   wave,
      kind:   h.getAttribute('data-trim'),
      url:    wave.getAttribute('data-trim-url'),
      pointerId: e.pointerId,
    };
    _capture(h, e);
    h.classList.add('is-dragging');
  });
  document.addEventListener('pointermove', function (e) {
    if (!_samePointer(_trimDrag, e)) return;
    var rect = _trimDrag.wave.getBoundingClientRect();
    var x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    // Live-update both the handle position and the mask width.
    _trimDrag.handle.style.left = (x * 100).toFixed(2) + '%';
    var mask = _trimDrag.wave.querySelector(
      _trimDrag.kind === 'start' ? '.trim-mask-l' : '.trim-mask-r');
    if (mask) {
      if (_trimDrag.kind === 'start') {
        mask.style.width = (x * 100).toFixed(2) + '%';
      } else {
        mask.style.width = ((1 - x) * 100).toFixed(2) + '%';
      }
    }
    _trimDrag.x = x;
  });
  _onDragEnd(function () {
    if (!_trimDrag) return;
    var d = _trimDrag;
    _trimDrag = null;
    d.handle.classList.remove('is-dragging');
    if (d.x === undefined || !d.url) return;
    var fd = new FormData();
    fd.append(d.kind === 'start' ? 'trim_start' : 'trim_end', d.x.toFixed(4));
    fetch(d.url, { method: 'POST', body: fd, headers: { 'HX-Request': 'true' } });
  });
  // Keyboard path for trim. The handles were bare
  // <div>s — no tabindex, no role, no keydown — so trim was mouse-only AND
  // could not be set precisely by anyone. They are ARIA sliders now; this
  // is the matching key handling, following the same conventions as the
  // rail sliders: arrows step, Shift coarsens, Home/End jump to the edge.
  // Backspace/Delete resets the handle, which is the keyboard equivalent of
  // the existing double-click.
  var _TRIM_STEP = 0.005;       // 0.5% — finer than the 1% used elsewhere
  var _TRIM_COARSE = 0.05;      // 5% with Shift
  function _trimCommit(handle, x) {
    var wave = handle.closest('.wave');
    if (!wave) return;
    var kind = handle.getAttribute('data-trim');
    var url = wave.getAttribute('data-trim-url');
    handle.style.left = (x * 100).toFixed(2) + '%';
    var mask = wave.querySelector(kind === 'start' ? '.trim-mask-l' : '.trim-mask-r');
    if (mask) {
      mask.style.width = ((kind === 'start' ? x : 1 - x) * 100).toFixed(2) + '%';
    }
    // Keep the accessibility tree truthful DURING interaction, the way the
    // slider macro already does — a stale aria-valuenow is worse than none.
    handle.setAttribute('aria-valuenow', (x * 100).toFixed(2));
    var dur = parseFloat(handle.getAttribute('data-duration'));
    handle.setAttribute('aria-valuetext',
      (x * 100).toFixed(1) + '%'
      + (isFinite(dur) && dur > 0 ? ', ' + (x * dur).toFixed(2) + ' seconds' : ''));
    if (!url) return;
    var fd = new FormData();
    fd.append(kind === 'start' ? 'trim_start' : 'trim_end', x.toFixed(4));
    fetch(url, { method: 'POST', body: fd, headers: { 'HX-Request': 'true' } });
  }
  document.addEventListener('keydown', function (e) {
    var h = e.target.closest && e.target.closest('.source .wave .trim-handle');
    if (!h) return;
    var kind = h.getAttribute('data-trim');
    var cur = parseFloat(h.getAttribute('aria-valuenow'));
    if (!isFinite(cur)) cur = (kind === 'start' ? 0 : 100);
    cur = cur / 100;
    var step = e.shiftKey ? _TRIM_COARSE : _TRIM_STEP;
    var next = null;
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') next = cur + step;
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') next = cur - step;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = 1;
    else if (e.key === 'Backspace' || e.key === 'Delete') {
      next = (kind === 'start' ? 0 : 1);
    } else return;
    e.preventDefault();
    _trimCommit(h, Math.max(0, Math.min(1, next)));
  });
  document.addEventListener('dblclick', function (e) {
    var h = e.target.closest('.source .wave .trim-handle');
    if (!h) return;
    e.preventDefault();
    var wave = h.closest('.wave');
    var url  = wave.getAttribute('data-trim-url');
    var kind = h.getAttribute('data-trim');
    if (!url) return;
    var reset = kind === 'start' ? 0 : 1;
    h.style.left = (reset * 100) + '%';
    var mask = wave.querySelector(kind === 'start' ? '.trim-mask-l' : '.trim-mask-r');
    if (mask) mask.style.width = '0%';
    var fd = new FormData();
    fd.append(kind === 'start' ? 'trim_start' : 'trim_end', reset);
    fetch(url, { method: 'POST', body: fd, headers: { 'HX-Request': 'true' } });
  });

  // ─── file drag-and-drop onto source wave divs ─────────────
  document.addEventListener('dragover', function (e) {
    if (e.target.closest('[data-wave][data-upload-url]')) e.preventDefault();
  }, true);
  document.addEventListener('drop', function (e) {
    var target = e.target.closest('[data-wave][data-upload-url]');
    if (!target) return;
    e.preventDefault();
    e.stopPropagation();
    var file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (!file) return;
    var url = target.getAttribute('data-upload-url');
    var fd  = new FormData();
    fd.append('file', file);
    target.style.opacity = '0.5';
    // Fragment swap: send HX-Request so the
    // server returns the multi-fragment partial directly, parse it,
    // and apply primary + OOB swaps in place. Avoids the wasted
    // POST + full /morph GET round-trip that the earlier
    // implementation did.
    // Falls back to body swap on any error so the user still sees
    // warnings from a failed upload.
    var sourceId = target.getAttribute('data-wave');
    fetch(url, {
      method: 'POST',
      body: fd,
      headers: { 'HX-Request': 'true' }
    })
      .then(function (resp) {
        target.style.opacity = '';
        if (!resp.ok) {
          console.error('upload failed: HTTP ' + resp.status);
        }
        return resp.text();
      })
      .then(function (html) {
        if (!html || !sourceId) {
          // No usable response — fall back to full body swap so any
          // warning the server appended still surfaces somewhere.
          return _softReload();
        }
        // Parse the partial response and surgically swap each fragment
        // by ID. Mirrors the hx-select-oob list on the BROWSE form.
        var doc = new DOMParser().parseFromString(html, 'text/html');
        // 'source-tools' (owner QA 2026-07-27): the MATCH RMS / MATCH PEAK
        // and ANALYZE gate is "2-way + two active sources", which a drop
        // satisfies — so the bar has to repaint with the cards or it keeps
        // its stale disabled markup until an unrelated full-page swap.
        var ids = ['source-card-' + sourceId, 'action-rail', 'morph-output-panel',
                   'source-tools']
          .concat(['A', 'B', 'C', 'D']
            .filter(function (x) { return x !== sourceId; })
            .map(function (x) { return 'source-card-' + x; }));
        var swappedAny = false;
        ids.forEach(function (id) {
          var frag = doc.getElementById(id);
          var tgt  = document.getElementById(id);
          if (frag && tgt) {
            tgt.outerHTML = frag.outerHTML;
            swappedAny = true;
            // Re-bind hx-* attrs on the newly-inserted markup so
            // forms inside it (e.g. the upload BROWSE form) keep
            // their HTMX behaviour.
            var nu = document.getElementById(id);
            if (nu && window.htmx && typeof window.htmx.process === 'function') {
              window.htmx.process(nu);
            }
          }
        });
        if (!swappedAny) {
          // Response didn't contain expected IDs — fall back to
          // full body swap so the user isn't stuck with stale state.
          _softReload();
        }
      })
      .catch(function () { target.style.opacity = ''; });
  }, true);

})();

// ═══════════════════════════════════════════════════════════════════
// Document-level enhancements.
//
// HTMX body-outerHTML swaps execute the script tag in the replacement body.
// The main application IIFE above is already bootstrapped once per browser
// tab, but these later blocks were appended outside that guard. Keep
// every delegated listener in this tail single-bound too: their targets are
// re-rendered, while document is not. A second binding makes a click run the
// handler twice (the Stage toggle used to flip 1 → 2 → 1) and leaves stale
// popover closures behind after a body swap.
// ═══════════════════════════════════════════════════════════════════
if (!window.__TM_HANDOFF_ENHANCEMENTS_BOUND__) {
  window.__TM_HANDOFF_ENHANCEMENTS_BOUND__ = true;

// ─── Disabled links must actually be disabled ─────
// The "disabled" ⤓WAV / save anchors keep a live href (aria-disabled +
// tabindex=-1 + CSS only), so middle-click, context-menu open, script
// focus or AT interaction could still fire the download route. One
// capture-phase delegated guard covers every current and future
// .is-disabled-link without per-template wiring. keydown covers
// Enter/Space activation if anything refocuses the anchor.
['click', 'auxclick', 'keydown'].forEach(function (evt) {
  document.addEventListener(evt, function (e) {
    var a = e.target && e.target.closest &&
            e.target.closest('a.is-disabled-link');
    if (!a) return;
    if (evt === 'keydown' && e.key !== 'Enter' && e.key !== ' ') return;
    e.preventDefault();
    e.stopPropagation();
  }, true);
});

// ─── info / warning cursor popover ──────────────────────────
// Delegated: any element carrying data-info opens a single shared
// #info-popover at the cursor, on click or Enter/Space. Dismiss on the
// button, an outside click, or Esc. The listener is document-bound
// because dots are re-rendered.
//
// Three changes here:
//   1. The trigger selector was `.info-dot, .warn-dot`. It is now any
//      [data-info], so a control that already has a glyph (the 🐌 / ⚠
//      lever badges) can carry an explanation without being restyled
//      into a dot it does not want to be.
//   2. The popover was a bare <div> with no role, so the association
//      between trigger and text was purely visual. It is now a labelled
//      dialog — NOT role="tooltip": a tooltip
//      must not contain interactive content and this one has a Dismiss
//      button. aria-expanded / aria-controls go on the trigger.
//   3. Opening by keyboard now moves focus to Dismiss and closing
//      returns it to the trigger. Without that you could open the
//      popover from the keyboard and then never reach or close it.
(function () {
  var pop = null;
  var openTrigger = null;
  function ensure() {
    // Document listeners deliberately survive body outerHTML swaps. Their
    // cached popover does not: the old <body> takes it with it. Recreate the
    // element for the new document instead of returning a detached node (an
    // info click would otherwise update invisible DOM after any full swap).
    if (pop && pop.isConnected) return pop;
    pop = document.createElement('div');
    pop.id = 'info-popover';
    pop.hidden = true;
    pop.setAttribute('role', 'dialog');
    pop.setAttribute('aria-label', 'More information');
    // .more is the "point at the helpfile" half of the owner's 2026-08-11
    // note. It is a real <a> because .txt is written with textContent — the
    // popover must never interpret its own copy as markup — so a link spelled
    // inside data-info would render as the literal characters "[…](…)".
    // target=_blank for the same reason the top-bar ? is: a studio tab's state
    // is server-side and per-tab, and losing your place to read the docs is
    // exactly the friction that stops people reading them. hx-boost="false"
    // keeps htmx from swallowing the navigation into an AJAX swap.
    pop.innerHTML = '<div class="txt"></div>' +
      '<a class="more" target="_blank" rel="noopener" hx-boost="false" hidden></a>' +
      '<button type="button" class="dismiss">Dismiss</button>';
    document.body.appendChild(pop);
    pop.querySelector('.dismiss').addEventListener('click', function () {
      hide({ restoreFocus: true });
    });
    return pop;
  }
  function hide(opts) {
    if (pop) pop.hidden = true;
    if (openTrigger) {
      openTrigger.setAttribute('aria-expanded', 'false');
      if (opts && opts.restoreFocus && openTrigger.isConnected) {
        try { openTrigger.focus({ preventScroll: true }); } catch (_) {}
      }
      openTrigger = null;
    }
  }
  function show(el, viaKeyboard) {
    var p = ensure();
    p.querySelector('.txt').textContent = el.getAttribute('data-info') || '';
    // Set BEFORE the measurement below — the link is a row of the popover, so
    // reading offsetHeight first would fit the box to a version without it and
    // let the bottom overhang the stage on a flip-up.
    var more = p.querySelector('.more');
    var href = el.getAttribute('data-info-href') || '';
    if (href) {
      more.setAttribute('href', href);
      more.textContent = el.getAttribute('data-info-href-label')
                      || 'Read more in the user guide →';
      more.hidden = false;
    } else {
      more.removeAttribute('href');
      more.textContent = '';
      more.hidden = true;
    }
    p.hidden = false;
    if (openTrigger && openTrigger !== el) {
      openTrigger.setAttribute('aria-expanded', 'false');
    }
    openTrigger = el;
    el.setAttribute('aria-expanded', 'true');
    el.setAttribute('aria-controls', 'info-popover');
    var r = el.getBoundingClientRect();
    // Owner report 2026-08-11: "the popover is offcentre on the new ones …
    // looks like its using the same relative position as the algorithm
    // modals". Right diagnosis — and the bug was general, not new. TWO faults
    // lived in the two lines this replaces:
    //
    //  1. It clamped against the WINDOW. The 1920x1080 stage is scaled to fit
    //     and LETTERBOXED inside the viewport, so "fits on screen" is not
    //     "fits in the app". Measured at an 840x982 pane: stage occupies
    //     y 255..727, and the Onset Align popover ran to y=913 — 186px of it
    //     floating on the page background below the app. It only ever looked
    //     right because every existing dot sat high enough in the stage to
    //     land inside by luck; the new engine-function dots are at the bottom
    //     of column 2, so they fell out.
    //  2. The size was WRITTEN DOWN (288 x 160) and the popover is actually
    //     272 x 239. The flip-up test therefore reserved 160px for something
    //     239px tall and under-triggered by 79px even against the wrong box.
    //     Measured now — the element is already unhidden above, so its rect is
    //     real. A number copied out of a stylesheet is duplicated math, which
    //     is this repo's most repeated defect.
    // ⚠ `.stage` — the SAME selector fitStage uses. A first pass of this fix
    // wrote `.sizer`, which matches nothing (the in-flow spacer is
    // `.stage-sizer`, and the transformed box is `.stage`), and fell back to
    // `.viewport` — whose client box IS the full window, i.e. exactly the box
    // that caused this bug. It would have been an elaborate no-op. The probe
    // that "confirmed" the diagnosis had written `.sizer || .stage` and
    // silently taken the second branch, so the wrong name never showed.
    var host = document.querySelector('.stage');
    var b = host ? host.getBoundingClientRect()
                 : { left: 0, top: 0, right: window.innerWidth, bottom: window.innerHeight };
    // Cap the height to the stage BEFORE measuring — otherwise a description
    // longer than the app is tall reports a rect no clamp can satisfy, and it
    // escapes however the arithmetic is arranged. Measured after, so `ph` is
    // the capped height and the flip/clamp below work on what will actually
    // be drawn.
    p.style.maxHeight = Math.max(120, (b.bottom - b.top) - 12) + 'px';
    // ⚠ offsetWidth/offsetHeight, NOT getBoundingClientRect. The popover
    // animates in with `transform: scale(0.94 -> 1)`, and a rect is measured
    // POST-transform — so during the 120ms animation it reports ~94% of the
    // real size, the clamp is computed against that, and the popover then
    // grows past the bound it was just fitted to. Caught at a 300px-tall
    // stage, where three popovers sat inside on the measurement and outside
    // on screen. offset* are layout metrics and ignore the transform. Safe
    // here only because the popover hangs off <body>, outside the scaled
    // stage; anything inside .stage would need the rect and a scale divide.
    var pw = p.offsetWidth, ph = p.offsetHeight;
    var x = r.left + 18, y = r.bottom + 8;
    if (x + pw > b.right)  x = r.right - pw;      // spill right  -> right-align
    if (y + ph > b.bottom) y = r.top - 8 - ph;    // spill bottom -> flip above
    // Clamp inside the stage as well as flipping: a popover taller than the
    // space either side of its dot would otherwise still escape.
    p.style.left = Math.max(b.left + 6, Math.min(x, b.right  - pw - 6)) + 'px';
    p.style.top  = Math.max(b.top  + 6, Math.min(y, b.bottom - ph - 6)) + 'px';
    if (viaKeyboard) {
      var dismiss = p.querySelector('.dismiss');
      if (dismiss) { try { dismiss.focus({ preventScroll: true }); } catch (_) {} }
    }
  }
  document.addEventListener('click', function (e) {
    var t = e.target.closest('[data-info]');
    if (t) { e.preventDefault(); e.stopPropagation(); show(t, false); return; }
    if (pop && !pop.hidden && !e.target.closest('#info-popover')) hide();
  });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') { hide({ restoreFocus: true }); return; }
    if (e.key !== 'Enter' && e.key !== ' ') return;
    var t = e.target.closest && e.target.closest('[data-info]');
    if (t) { e.preventDefault(); show(t, true); }
  });
})();

// The 3-view workspace block (MORPH | BOTH | FX, owner redesign 2026-07-15)
// lived here until 2026-08-02. The owner replaced the three
// compositions with ONE fixed four-column layout, so there is nothing left to
// switch: the body attributes it wrote, the localStorage keys it persisted
// (tm.view / tm.outCard) and the per-view CSS grids it drove are all gone.
//
// Deleting it is also what frees the render-source toggle to be a real
// form: this block bound click on `.out-toggle .opt` and preventDefault()ed
// it, so any control reusing that class would have been silently swallowed.
// The new toggle uses .source-toggle for that reason, and this handler no
// longer exists to catch either.

}
