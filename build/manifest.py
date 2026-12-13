# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""What a source distribution of this app must contain — derived, not listed.

WHY THIS EXISTS
    Three defects in one night, all the same shape: something the app needs at
    runtime was absent from what the build packaged.

      * `presets/init.json` in the spec's datas, deleted three days earlier
        (PyInstaller RAISES — the build stopped at step one).
      * `docs/USER_GUIDE.md` never in the datas at all, though engine/guide.py
        reads it to serve /guide (a frozen build answered 200 with an EMPTY
        BODY — it fails silently, which is worse).
      * `batch_runner.py` missing from a hand-cut source zip, because the
        selection globbed engine/ templates/ static/ build/ presets/ and named
        transmutation.py — and a module at the repo ROOT is invisible to that.
        The Windows box built from that zip and shipped an installer whose
        ✦ WIZARD leads to a 500: ModuleNotFoundError.

    Every one was an ENUMERATION, and every enumeration was incomplete. So this
    module enumerates nothing. It walks the import graph from the entrypoint
    and reads the data files out of the spec, which means a new module or a new
    data file is included by existing in the first place.

NOT a PyInstaller concern. PyInstaller does its own graph walk from
transmutation.py with pathex=[ROOT] and finds first-party modules on its own
(including the function-local `import batch_runner as _br` in ui_routes). This
is for the SOURCE side: the zip a build starts from, which has no such walker.
"""
import ast
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENTRYPOINT = 'transmutation.py'

#: Files a build needs that nothing imports, so no walk can find them.
EXTRA = ('requirements.txt', 'LICENSE',
         'build/build.py', 'build/manifest.py', 'build/transmutation.spec',
         'build/transmutation.iss', 'build/transmutation.ico', 'build/transmutation.icns',
         'build/entitlements.mac.plist', 'build/sign_notarize_mac.sh',
         'build/README.md')

#: Swept wholesale, on top of the import walk.
#:
#: ⚠ NOT redundancy — the two mechanisms cover each other's blind spot, and
#: both blind spots have already bitten. A static walk cannot see a dynamic or
#: unusual import, so the sweep guarantees the package ships whole. A directory
#: sweep cannot see a module living somewhere it does not look, which is how
#: `batch_runner.py` at the repo ROOT was missed. Neither alone is sufficient;
#: a test asserts the walk's closure is a SUBSET of the final file list, so a
#: module appearing outside these directories fails loudly instead of silently
#: not shipping.
SWEPT_DIRS = ('engine',)

# The source ZIP supports both platforms regardless of the host OS.
PITCH_DIR = 'vendor/rubberband'


def _posix(rel):
    """ROOT-relative paths are an API here, so they must not change shape with
    the OS. `os.path.join`/`relpath` yield backslashes on Windows while EXTRA
    is written with slashes, so first_party_modules() and source_files()
    disagreed with each other AND with every test asserting a literal like
    'engine/ui_routes.py' — 12 failures on Windows, reported 2026-08-13.

    No product impact (zipfile normalises arcnames on write; confirmed on
    Windows — 120 entries, zero backslashes), but an API returning a different
    string on a different OS is a trap for the next caller."""
    return rel.replace(os.sep, '/') if os.sep != '/' else rel

def _resolve(dotted):
    """Dotted module name -> a file under ROOT, or None if it is third-party."""
    parts = dotted.split('.')
    for cand in (os.path.join(ROOT, *parts) + '.py',
                 os.path.join(ROOT, *parts, '__init__.py')):
        if os.path.isfile(cand):
            return cand
    return None


def _package_dir(path):
    """The directory a RELATIVE import inside `path` resolves against."""
    d = os.path.dirname(path)
    return d if os.path.basename(path) == '__init__.py' else d


def _resolve_relative(path, node):
    """Targets of a `from . import x` / `from .mod import y`, as file paths.

    ⚠ THE SECOND WALKER BUG. The first draft skipped every ImportFrom with a
    non-zero `level`, so `engine/algorithms/__init__.py`'s eight
    `from .stft import STFTMorph` lines were invisible and the closure dropped
    EVERY DSP ENGINE — stft, sms, formant, transport, nmf, granular, erb,
    partial — plus the whole of engine/fusion. A source zip cut from it would
    have been an app that cannot morph. Caught by comparing the closure against
    the .py files actually on disk, which is now a test."""
    base = _package_dir(path)
    for _ in range(node.level - 1):
        base = os.path.dirname(base)
    stems = []
    if node.module:
        stems.append(os.path.join(base, *node.module.split('.')))
    else:
        stems.append(base)
    out = []
    for stem in stems:
        for alias in node.names:
            for cand in (os.path.join(stem, alias.name) + '.py',
                         os.path.join(stem, alias.name, '__init__.py')):
                if os.path.isfile(cand):
                    out.append(cand)
        for cand in (stem + '.py', os.path.join(stem, '__init__.py')):
            if os.path.isfile(cand):
                out.append(cand)
    return out


def first_party_modules(entry=ENTRYPOINT):
    """Every repo-local .py reachable from `entry`, as ROOT-relative paths.

    ⚠ `from engine import ui_routes` is an ImportFrom whose `.module` is
    `engine` and whose NAMES carry the rest. Resolving only `.module` finds the
    package's `__init__.py`, stops there, and reports a 44-file app as three
    modules — which is exactly what the first draft of this walk did. Both
    forms are tried, relative imports are followed (see _resolve_relative), and
    tests pin both.

    `ast.walk` also reaches imports nested inside functions, which is how
    `batch_runner` is imported (three function-local sites in ui_routes)."""
    seen, stack = set(), [os.path.join(ROOT, entry)]
    while stack:
        path = stack.pop()
        rel = os.path.relpath(path, ROOT)
        if rel in seen:
            continue
        seen.add(rel)
        try:
            tree = ast.parse(open(path, encoding='utf-8').read())
        except (OSError, SyntaxError):
            continue
        names, found = [], []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    found += _resolve_relative(path, node)
                elif node.module:
                    names.append(node.module)
                    names += ['%s.%s' % (node.module, a.name) for a in node.names]
        for name in names:
            hit = _resolve(name)
            if hit:
                found.append(hit)
        stack.extend(found)
    return sorted(_posix(p) for p in seen)


def unconditional_data_paths():
    """Only the entries in the `project_datas = [...]` literal.

    These MUST exist: PyInstaller raises on a missing datas source, so a stale
    one stops the build. Platform-specific additions are checked separately."""
    spec = open(os.path.join(HERE, 'transmutation.spec'), encoding='utf-8').read()
    spec = '\n'.join(ln for ln in spec.splitlines()
                     if not ln.lstrip().startswith('#'))
    import re
    block = spec.split('project_datas = [')[1].split(']')[0]
    out = []
    for m in re.finditer(r"os\.path\.join\(ROOT,\s*([^)]+)\)", block):
        out.append(os.path.join(*[p.strip().strip('\'"')
                                  for p in m.group(1).split(',') if p.strip()]))
    return [_posix(p) for p in out]


def data_paths():
    """The spec's own `project_datas` sources, ROOT-relative.

    Read from the spec so the two cannot disagree. Comments are stripped BEFORE
    the block is split on `]` — a comment containing `(None, [])` truncated an
    earlier version of this parse mid-comment and silently dropped two entries.
    """
    spec = open(os.path.join(HERE, 'transmutation.spec'), encoding='utf-8').read()
    spec = '\n'.join(ln for ln in spec.splitlines()
                     if not ln.lstrip().startswith('#'))
    import re
    # The literal list, PLUS anything appended to it afterwards.
    #
    sources = [spec.split('project_datas = [')[1].split(']')[0]]
    sources += re.findall(r'project_datas\.append\(\((.*?)\)\s*\)', spec, re.S)
    out = []
    for chunk in sources:
        for m in re.finditer(r"os\.path\.join\(ROOT,\s*([^)]+)\)", chunk):
            parts = [p.strip().strip('\'"')
                     for p in m.group(1).split(',') if p.strip()]
            out.append(os.path.join(*parts))
    # `project_datas.append((_rb_dir, ...))` names a VARIABLE, not a literal
    # path, so resolve single-assignment locals of the same shape.
    for var, args in re.findall(
            r'^\s*(\w+)\s*=\s*os\.path\.join\(ROOT,\s*([^)]+)\)', spec, re.M):
        if re.search(r'project_datas\.append\(\(\s*%s\b' % re.escape(var), spec):
            out.append(os.path.join(*[p.strip().strip('\'"')
                                      for p in args.split(',') if p.strip()]))
    return sorted({_posix(p) for p in out})


def _walk(rel_dir):
    for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, rel_dir)):
        dirnames[:] = [d for d in dirnames if d != '__pycache__']
        for fn in filenames:
            if fn == '.DS_Store':
                continue
            yield _posix(os.path.relpath(os.path.join(dirpath, fn), ROOT))


def source_files():
    """Every ROOT-relative path a source distribution needs, sorted.

    ⚠ Never returns a path that does not exist — a manifest that promises a
    missing file is the defect it was written to prevent, so callers can rely
    on every entry being real and a test asserts it."""
    out = set(first_party_modules())
    for rel in SWEPT_DIRS:
        out.update(f for f in _walk(rel) if f.endswith('.py'))
    out.update(_walk(PITCH_DIR))
    for rel in data_paths():
        full = os.path.join(ROOT, rel)
        if os.path.isdir(full):
            out.update(_walk(rel))
        else:
            out.add(rel)
    out.update(EXTRA)
    return sorted(_posix(p) for p in out
                  if not _posix(p).startswith('samples/')
                  and os.path.exists(os.path.join(ROOT, p)))
