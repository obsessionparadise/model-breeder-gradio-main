"""Update check against the project's GitHub Releases (opt-in: only runs when the user opens Settings -> Updates or presses the button).

* Read-only: one ordinary HTTPS GET to the public GitHub API. No account, no token, nothing about the user is sent.
* Nothing is downloaded or installed automatically; Settings -> Updates shows the releases and a link to the release zip.
* Pre-releases are included (``/releases/latest`` hides them, and a beta is exactly what a beta user wants to hear about).
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import urllib.error
import urllib.request
from typing import Callable, Optional

import dialogs

API_BASE = 'https://api.github.com'                              # (tests point this at a local fake)
UPDATE_REPO = 'obsessionparadise/model-breeder-gradio-main'     # owner/name of the GitHub repository that publishes releases
CACHE_SECONDS = 600                                             # GitHub allows 60 anonymous calls an hour; don't waste them
_SAFE_PREFIXES = ('https://github.com/', 'https://api.github.com/')
_cache: dict = {}


def parse_version(tag: str) -> Optional[tuple]:
    """'v2.1' -> (2, 1, 0, 1); 'v2.1-beta' -> (2, 1, 0, 0). A final release sorts above its own pre-release. None if unparsable."""
    m = re.match(r'^\s*[vV]?(\d+(?:\.\d+){0,3})\s*([-+_.]?\s*([A-Za-z].*))?$', str(tag or ''))
    if not m:
        return None
    nums = [int(x) for x in m.group(1).split('.')]
    nums += [0] * (3 - len(nums))
    return tuple(nums) + (0 if m.group(3) else 1,)


def is_newer(latest: str, current: str) -> bool:
    a, b = parse_version(latest), parse_version(current)
    return bool(a and b and a > b)


def _http_get_json(url: str, timeout: float = 8.0):
    req = urllib.request.Request(url, headers={'Accept': 'application/vnd.github+json', 'User-Agent': 'ModelBreeder-update-check',
                                               'X-GitHub-Api-Version': '2022-11-28'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:            # certificate verification stays on (default)
            return r.status, json.loads(r.read(2_000_000).decode('utf-8', 'replace'))
    except urllib.error.HTTPError as e:
        return e.code, None


def _safe_url(u) -> str:
    u = str(u or '')
    return u if u.startswith(_SAFE_PREFIXES) else ''


def _pick(releases) -> Optional[dict]:
    best, best_v = None, None
    for r in releases or []:
        if not isinstance(r, dict) or r.get('draft'):
            continue
        v = parse_version(r.get('tag_name', ''))
        if v and (best_v is None or v > best_v):
            best, best_v = r, v
    return best


def _download_url(rel: dict) -> str:
    for a in rel.get('assets') or []:
        name = str(a.get('name', '')).lower()
        if name.endswith('.zip') and _safe_url(a.get('browser_download_url')):
            return a['browser_download_url']
    return _safe_url(rel.get('zipball_url')) or _safe_url(rel.get('html_url'))


def check(current: str = dialogs.APP_VERSION, repo: str = UPDATE_REPO,
          fetch: Callable = _http_get_json, use_cache: bool = True) -> dict:
    """Returns {'status': 'update'|'current'|'none'|'error', ...}. Never raises."""
    now = time.time()
    hit = _cache.get((repo, current))
    if use_cache and hit and now - hit[0] < CACHE_SECONDS:
        return hit[1]
    try:
        code, data = fetch(f'{API_BASE}/repos/{repo}/releases?per_page=15')
    except Exception:
        return {'status': 'error', 'reason': 'offline', 'current': current}      # not cached: retry on the next press
    if code in (403, 429):
        return {'status': 'error', 'reason': 'rate', 'current': current}
    if code == 404:
        out = {'status': 'none', 'current': current}
    elif code != 200 or not isinstance(data, list):
        return {'status': 'error', 'reason': 'offline', 'current': current}
    else:
        rel = _pick(data)
        if rel is None:
            out = {'status': 'none', 'current': current}
        else:
            tag = str(rel.get('tag_name', ''))
            out = {'status': 'update' if is_newer(tag, current) else 'current', 'current': current,
                   'latest': tag.lstrip('vV'), 'tag': tag, 'name': str(rel.get('name') or tag)[:120], 'notes': str(rel.get('body') or '')[:1200],
                   'page': _safe_url(rel.get('html_url')), 'download': _download_url(rel),
                   'prerelease': bool(rel.get('prerelease')), 'published': str(rel.get('published_at') or '')[:10]}
    _cache[(repo, current)] = (now, out)
    return out


MAX_PAGES = 5                                                   # 5 x 100 releases is far more than this project will ever have
NOTES_MAX = 8000


def _entry(rel: dict, current: str) -> dict:
    tag = str(rel.get('tag_name', ''))
    ver = tag.lstrip('vV')
    return {'tag': tag, 'version': ver, 'name': str(rel.get('name') or tag)[:120], 'notes': str(rel.get('body') or '')[:NOTES_MAX],
            'published': str(rel.get('published_at') or '')[:10], 'prerelease': bool(rel.get('prerelease')),
            'page': _safe_url(rel.get('html_url')), 'download': _download_url(rel),
            'installed': parse_version(tag) == parse_version(current), 'newer': is_newer(tag, current)}


def parse_changelog(text: str, current: str = dialogs.APP_VERSION) -> list:
    """Offline fallback: '## 2.4' / '## 2.1 — first public release (beta)' sections of CHANGELOG.md, newest first."""
    out = []
    for part in re.split(r'(?m)^## +', str(text or ''))[1:]:
        head, _, body = part.partition('\n')
        m = re.match(r'v?(\d+(?:\.\d+){0,3})\s*(?:[-\u2013\u2014:]\s*(.*))?$', head.strip())
        if not m:
            continue
        ver = m.group(1)
        out.append({'tag': 'v' + ver, 'version': ver, 'name': ('v' + ver + (' \u2014 ' + m.group(2).strip() if m.group(2) else ''))[:120],
                    'notes': body.strip()[:NOTES_MAX], 'published': '', 'prerelease': bool(m.group(2) and 'beta' in m.group(2).lower()),
                    'page': '', 'download': '', 'installed': parse_version(ver) == parse_version(current),
                    'newer': is_newer(ver, current)})
    out.sort(key=lambda e: parse_version(e['version']) or (0,), reverse=True)
    return out


def _local_changelog() -> str:
    try:
        import paths
        return (paths.APP_ROOT / 'CHANGELOG.md').read_text(encoding='utf-8')
    except Exception:
        return ''


def releases(current: str = dialogs.APP_VERSION, repo: str = UPDATE_REPO, fetch: Callable = _http_get_json,
             use_cache: bool = True, changelog: Optional[Callable[[], str]] = None) -> dict:
    """Every published release, newest first, for Settings -> Updates. Never raises.

    {'status': 'ok'|'offline'|'rate'|'none', 'source': 'github'|'local', 'current', 'latest': entry|None, 'update': bool, 'releases': [...]}
    When GitHub cannot be reached the list is built from the CHANGELOG.md that ships with the app, so the page is never empty."""
    now = time.time()
    key = ('all', repo, current)
    hit = _cache.get(key)
    if use_cache and hit and now - hit[0] < CACHE_SECONDS:
        return hit[1]
    status, items = 'ok', []
    try:
        for page in range(1, MAX_PAGES + 1):
            code, data = fetch(f'{API_BASE}/repos/{repo}/releases?per_page=100&page={page}')
            if code in (403, 429):
                status = 'rate'
                break
            if code == 404:
                status = 'none'
                break
            if code != 200 or not isinstance(data, list):
                status = 'offline'
                break
            items += [r for r in data if isinstance(r, dict) and not r.get('draft') and parse_version(r.get('tag_name', ''))]
            if len(data) < 100:
                break
    except Exception:
        status = 'offline'
    if status in ('offline', 'rate') and not items:
        entries = parse_changelog((changelog or _local_changelog)(), current)
        source = 'local'
    else:
        entries = sorted((_entry(r, current) for r in items), key=lambda e: parse_version(e['tag']), reverse=True)
        source = 'github'
        if status == 'none' and not entries:
            entries = parse_changelog((changelog or _local_changelog)(), current)
            source = 'local'
    latest = entries[0] if entries else None
    out = {'status': status, 'source': source, 'current': current, 'latest': latest,
           'update': bool(latest and source == 'github' and latest['newer']), 'releases': entries}
    if status == 'ok':
        _cache[key] = (now, out)                                      # failures are never cached: retry on the next open
    return out


class UpdateRoute:
    """ASGI middleware: GET /mb-update/check and /mb-update/releases -> JSON. Installed *after* LockGate, so a locked app never answers it."""

    def __init__(self, app, repo: str = UPDATE_REPO):
        self.app, self.repo = app, repo

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        root = scope.get('root_path', '') or ''
        path = scope.get('path', '')
        if root and path.startswith(root):
            path = path[len(root):]
        if path not in ('/mb-update/check', '/mb-update/releases'):
            return await self.app(scope, receive, send)
        if path == '/mb-update/check':
            data = await asyncio.to_thread(check, dialogs.APP_VERSION, self.repo)
        else:
            fresh = b'fresh=1' in (scope.get('query_string') or b'')           # the button bypasses the 10-minute cache
            data = await asyncio.to_thread(releases, dialogs.APP_VERSION, self.repo, _http_get_json, not fresh)
        body = json.dumps(data).encode('utf-8')
        await send({'type': 'http.response.start', 'status': 200 if scope['method'] == 'GET' else 405,
                    'headers': [(b'content-type', b'application/json; charset=utf-8'), (b'cache-control', b'no-store'),
                                (b'x-content-type-options', b'nosniff')]})
        await send({'type': 'http.response.body', 'body': body if scope['method'] == 'GET' else b'{}'})
