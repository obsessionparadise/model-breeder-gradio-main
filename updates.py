"""Update check against the project's GitHub Releases (opt-in: only runs when the user presses the button in About).

* Read-only: one ordinary HTTPS GET to the public GitHub API. No account, no token, nothing about the user is sent.
* Nothing is downloaded or installed automatically; the About window shows a link to the release zip.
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


class UpdateRoute:
    """ASGI middleware: GET /mb-update/check -> JSON. Installed *after* LockGate, so a locked app never answers it."""

    def __init__(self, app, repo: str = UPDATE_REPO):
        self.app, self.repo = app, repo

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        root = scope.get('root_path', '') or ''
        path = scope.get('path', '')
        if root and path.startswith(root):
            path = path[len(root):]
        if path != '/mb-update/check':
            return await self.app(scope, receive, send)
        body = json.dumps(await asyncio.to_thread(check, dialogs.APP_VERSION, self.repo)).encode('utf-8')
        await send({'type': 'http.response.start', 'status': 200 if scope['method'] == 'GET' else 405,
                    'headers': [(b'content-type', b'application/json; charset=utf-8'), (b'cache-control', b'no-store'),
                                (b'x-content-type-options', b'nosniff')]})
        await send({'type': 'http.response.body', 'body': body if scope['method'] == 'GET' else b'{}'})
