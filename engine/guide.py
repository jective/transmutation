"""Serve docs/USER_GUIDE.md as a browsable page.

Owner 2026-08-11: "have we baked that into a browsable link in the ui..? - we
should". We had not — the guide shipped as a .docx and a .pdf in docs/ and was
reachable from nothing inside the app.

This renders the SAME markdown the .docx is generated from
(tools/md2docx_guide.py), so the page and the document cannot drift: there is
one source and two renderers, rather than two copies.

⚠ No markdown library is installed and `pip install` is not available here, so
this handles the subset the guide actually uses — headings, paragraphs,
bullets, ordered lists, fenced code, tables, and inline bold/italic/code. That
is not a general markdown implementation and is not trying to be. A test
asserts the guide contains nothing outside the subset, so adding an unsupported
construct fails loudly rather than rendering as literal asterisks.
"""
import html as _html
import os
import re
import threading

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUIDE_PATH = os.path.join(_ROOT, 'docs', 'USER_GUIDE.md')

# (mtime, html) — re-rendered only when the file changes, so editing the guide
# during a session shows up without a restart.
_CACHE = (None, None)
_LOCK = threading.Lock()

# Constructs the renderer does NOT implement. Anything here in the source is a
# bug in the guide, not a gap to paper over silently at request time.
_UNSUPPORTED = (
    (r'^\s{0,3}>\s', 'blockquote'),
    (r'!\[', 'image'),
)


def _inline(s):
    """`code`, **bold**, *italic*, [text](href) — escaped first, so the guide
    cannot inject markup into its own page."""
    out = _html.escape(s, quote=False)
    out = re.sub(r'`([^`]+)`', lambda m: '<code>%s</code>' % m.group(1), out)
    out = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', out)
    out = re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'<em>\1</em>', out)
    # Only http(s) and in-page anchors. A relative link would point at a route
    # that does not exist, and anything else is not ours to open.
    out = re.sub(r'\[([^\]]+)\]\((https?://[^\s)]+|#[^\s)]*)\)',
                 r'<a href="\2" rel="noopener noreferrer">\1</a>', out)
    return out


def _slug(text):
    s = re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')
    return s or 'section'


def render(md):
    """Markdown subset -> HTML fragment. Returns (html, toc)."""
    lines = md.splitlines()
    out, toc, i = [], [], 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()

        if not s:
            i += 1
            continue

        if s == '---':
            out.append('<hr>')
            i += 1
            continue

        if s.startswith('```'):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith('```'):
                buf.append(_html.escape(lines[i]))
                i += 1
            i += 1
            out.append('<pre><code>%s</code></pre>' % '\n'.join(buf))
            continue

        if s.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-{2,}:?', c) for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                width = max(len(r) for r in rows)
                head = rows[0] + [''] * (width - len(rows[0]))
                body = [r + [''] * (width - len(r)) for r in rows[1:]]
                t = ['<div class="tbl-wrap"><table><thead><tr>']
                t += ['<th>%s</th>' % _inline(c) for c in head]
                t.append('</tr></thead><tbody>')
                for r in body:
                    t.append('<tr>' + ''.join('<td>%s</td>' % _inline(c)
                                              for c in r) + '</tr>')
                t.append('</tbody></table></div>')
                out.append(''.join(t))
            continue

        if s.startswith('#'):
            level = len(s) - len(s.lstrip('#'))
            text = s.lstrip('#').strip()
            sid = _slug(text)
            level = min(level, 4)
            out.append('<h%d id="%s">%s</h%d>' % (level, sid, _inline(text), level))
            if level <= 2:
                toc.append((level, sid, text))
            i += 1
            continue

        if re.match(r'^([-*]\s|\d+\.\s)', s):
            ordered = bool(re.match(r'^\d+\.\s', s))
            tag = 'ol' if ordered else 'ul'
            items = []
            while i < len(lines):
                m = re.match(r'^\s*([-*]\s|\d+\.\s)(.*)$', lines[i])
                if not m:
                    break
                text = m.group(2).strip()
                i += 1
                # continuation lines are indented and start no new construct
                while (i < len(lines) and lines[i].startswith('  ')
                       and lines[i].strip()
                       and not re.match(r'^\s*([-*]\s|\d+\.\s|\||#|```)',
                                        lines[i])):
                    text += ' ' + lines[i].strip()
                    i += 1
                items.append('<li>%s</li>' % _inline(text))
            out.append('<%s>%s</%s>' % (tag, ''.join(items), tag))
            continue

        buf = [s]
        i += 1
        while (i < len(lines) and lines[i].strip()
               and not re.match(r'^\s*(#|\||```|---\s*$|[-*]\s|\d+\.\s)',
                                lines[i])):
            buf.append(lines[i].strip())
            i += 1
        out.append('<p>%s</p>' % _inline(' '.join(buf)))

    return '\n'.join(out), toc


def unsupported_constructs(md):
    """Which unimplemented or malformed constructs the source uses. Empty is
    the contract.

    ⚠ The table check here replaces a regex that matched EVERY well-formed
    table — it looked for a pipe row followed by a non-separator line, which
    is what the second and every subsequent body row of a normal table is. It
    fired four times on a correct guide. A guard that cries on valid input is
    worse than no guard: it teaches you to ignore it. Expressed properly now —
    take each contiguous run of pipe lines and require its SECOND line to be
    the separator, which is the actual rule.
    """
    found = []
    for pat, name in _UNSUPPORTED:
        if re.search(pat, md, re.M):
            found.append(name)

    lines = md.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith('|'):
            run = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                run.append(lines[i].strip())
                i += 1
            if len(run) < 2 or not all(
                    re.fullmatch(r':?-{2,}:?', c.strip())
                    for c in run[1].strip('|').split('|')):
                found.append('table without a header separator')
                break
        else:
            i += 1
    return found


def guide_html():
    """(html, toc) for the current guide, re-rendered when the file changes."""
    global _CACHE
    try:
        mtime = os.path.getmtime(GUIDE_PATH)
    except OSError:
        return None, []
    with _LOCK:
        if _CACHE[0] == mtime:
            return _CACHE[1]
        with open(GUIDE_PATH, encoding='utf-8') as fh:
            result = render(fh.read())
        _CACHE = (mtime, result)
        return result
