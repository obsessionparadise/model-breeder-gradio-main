"""Download hub (v3.0): fetch a model from a Civitai link, a Hugging Face file link or a plain https link.

Why not aria2 / a browser download:
  * Civitai now has two front doors (civitai.com and civitai.red) with one account and one API key. Tools that
    only send the key to civitai.com get 401 on civitai.red links. Here both hosts are treated as the same site,
    and if one refuses, the other is tried.
  * The download address redirects to a pre-signed storage URL that rejects a request carrying an API key too
    ("only one auth mechanism allowed"). So redirects are followed by hand and a key is only ever sent to the
    site it belongs to.

Keys are never written to logs or messages. They are stored on disk only if the user asks (api_keys.json).
"""
from __future__ import annotations

import email.message
import hashlib
import ipaddress
import json
import os
import re
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional

import guards

CIVITAI_HOSTS = ('civitai.com', 'civitai.red', 'civitai.green')
HF_HOSTS = ('huggingface.co', 'hf.co')
MODEL_SUFFIXES = ('.safetensors', '.ckpt', '.pt', '.pth', '.bin', '.gguf')
PICKLE_SUFFIXES = ('.ckpt', '.pt', '.pth', '.bin')
USER_AGENT = 'Mozilla/5.0 (compatible; ModelBreeder/3.0)'
CHUNK = 1024 * 1024
TIMEOUT_S = 60
MAX_REDIRECTS = 8
MAX_JSON = 6 * 1024 * 1024
STAGING = '.downloads'
KEYS_FILE = 'api_keys.json'

# Hosts that may be plain http and/or on this computer. Empty in the app; the tests add their local server.
TRUSTED_LOCAL: set = set()


class DownloadError(RuntimeError):
    """A failure with a message meant for the user. `retry_other_host` marks refusals worth retrying elsewhere."""

    def __init__(self, message: str, retry_other_host: bool = False):
        super().__init__(message)
        self.retry_other_host = retry_other_host


# ── API keys ────────────────────────────────────────────────────────────
@dataclass
class Keys:
    civitai: str = ''
    hf: str = ''


def clean_key(value) -> str:
    """A pasted key without spaces / a 'Bearer ' prefix. Anything that could break a header is refused."""
    v = str(value or '').strip()
    if v.lower().startswith('bearer '):
        v = v[7:].strip()
    if not v:
        return ''
    if len(v) > 300 or not re.fullmatch(r'[\x21-\x7e]+', v):
        raise DownloadError('That API key has spaces or unusual characters in it. Copy it again.')
    return v


def load_keys(data_dir) -> Keys:
    try:
        raw = json.loads((Path(data_dir) / KEYS_FILE).read_text(encoding='utf-8'))
        return Keys(clean_key(raw.get('civitai')), clean_key(raw.get('hf')))
    except Exception:
        return Keys()


def save_keys(data_dir, civitai: str = '', hf: str = '') -> Keys:
    """Merge the non-empty values into the stored file (mode 600)."""
    cur = load_keys(data_dir)
    keys = Keys(clean_key(civitai) or cur.civitai, clean_key(hf) or cur.hf)
    folder = Path(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(folder), prefix='.keys_', suffix='.tmp')   # mkstemp: owner-only
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump({'civitai': keys.civitai, 'hf': keys.hf}, f)
    os.replace(tmp, folder / KEYS_FILE)
    return keys


def forget_keys(data_dir) -> None:
    guards.unlink_quiet(Path(data_dir) / KEYS_FILE, attempts=3)


# ── Links ───────────────────────────────────────────────────────────────
@dataclass
class Link:
    kind: str                       # 'civitai' | 'hf' | 'direct'
    url: str                        # normalised, without any ?token=
    host: str
    model_id: Optional[str] = None
    version_id: Optional[str] = None
    query: str = ''
    token: str = ''                 # a ?token= pasted inside the link


def _host(url: str) -> str:
    return (urllib.parse.urlsplit(url).hostname or '').lower().rstrip('.')


def _site(host: str, hosts) -> Optional[str]:
    """'www.civitai.red' -> 'civitai.red'; anything that merely contains the name does not match."""
    h = host[4:] if host.startswith('www.') else host
    return h if h in hosts else None


def parse_link(text: str) -> Link:
    raw = str(text or '').strip().strip('<>"\' ')
    if not raw:
        raise DownloadError('Paste a link first.')
    if any(c.isspace() for c in raw):
        raise DownloadError('Paste one link at a time (no spaces or line breaks).')
    if '://' not in raw:
        raw = 'https://' + raw
    parts = urllib.parse.urlsplit(raw)
    host = _host(raw)
    if parts.scheme not in ('https', 'http') or not host:
        raise DownloadError('That is not a web link.')
    if parts.username or parts.password:
        raise DownloadError('Links with a user name or password in them are not accepted.')
    query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    token = next((v for k, v in query if k.lower() == 'token'), '')
    query = [(k, v) for k, v in query if k.lower() != 'token']
    q = urllib.parse.urlencode(query)
    civ = _site(host, CIVITAI_HOSTS)
    if civ:
        if civ == 'civitai.green':
            civ = 'civitai.com'
        qd = dict(query)
        url = urllib.parse.urlunsplit(('https', civ, parts.path, q, ''))
        m = re.match(r'^/api/download/models/(\d+)/?$', parts.path)
        if m:
            return Link('civitai', url, civ, version_id=m.group(1), query=q, token=token)
        m = re.match(r'^/models/(\d+)(?:/.*)?$', parts.path)
        if m:
            vid = qd.get('modelVersionId', '')
            return Link('civitai', url, civ, model_id=m.group(1), version_id=vid if vid.isdigit() else None, token=token)
        m = re.match(r'^/(?:api/v1/)?model-versions/(\d+)/?$', parts.path)
        if m:
            return Link('civitai', url, civ, version_id=m.group(1), token=token)
        raise DownloadError('That Civitai page is not a model. Open the model and copy its address '
                            '(it looks like civitai.com/models/12345).')
    hf = _site(host, HF_HOSTS)
    if hf:
        m = re.match(r'^/((?:datasets/)?[^/]+/[^/]+)/(?:blob|resolve)/([^/]+)/(.+)$', parts.path)
        if not m:
            raise DownloadError('Link to one file, not the whole repository: open "Files and versions", '
                                'click the file and copy that address.')
        path = f'/{m.group(1)}/resolve/{m.group(2)}/{m.group(3)}'
        return Link('hf', urllib.parse.urlunsplit(('https', 'huggingface.co', path, q, '')), 'huggingface.co',
                    token=token)
    # a direct link keeps its whole query (signed links need every part of it, including any "token")
    return Link('direct', urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, '')), host)


# ── HTTP ────────────────────────────────────────────────────────────────
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


@dataclass
class Response:
    status: int
    headers: email.message.Message
    stream: object = None

    def read(self, n: int = -1) -> bytes:
        return self.stream.read(n) if self.stream is not None else b''

    def close(self) -> None:
        try:
            if self.stream is not None:
                self.stream.close()
        except Exception:
            pass


def urllib_transport(url: str, headers: dict) -> Response:
    opener = urllib.request.build_opener(_NoRedirect())
    req = urllib.request.Request(url, headers=headers)
    try:
        r = opener.open(req, timeout=TIMEOUT_S)
        return Response(r.status, r.headers, r)
    except urllib.error.HTTPError as e:                 # includes the redirects we did not follow
        return Response(e.code, e.headers, e)
    except urllib.error.URLError as e:
        raise DownloadError(f'Could not reach {_host(url)} ({e.reason}). Check your connection, VPN or DNS.',
                            retry_other_host=True) from None
    except (OSError, ValueError) as e:
        raise DownloadError(f'Could not reach {_host(url)} ({type(e).__name__}).', retry_other_host=True) from None


def check_address(url: str) -> None:
    """https only, and never an address on this computer or the local network (the app may be shared by link)."""
    parts = urllib.parse.urlsplit(url)
    host = _host(url)
    if host in TRUSTED_LOCAL:
        return
    if parts.scheme != 'https':
        raise DownloadError('Only https links are downloaded.')
    if _site(host, CIVITAI_HOSTS) or _site(host, HF_HOSTS):
        return
    try:
        infos = socket.getaddrinfo(host, parts.port or 443, proto=socket.IPPROTO_TCP)
    except (OSError, ValueError):
        raise DownloadError(f'Could not find the server {host}.') from None
    for info in infos:
        if not ipaddress.ip_address(info[4][0].split('%')[0]).is_global:
            raise DownloadError('Links to this computer or your local network are not downloaded.')


def auth_headers(url: str, keys: Keys) -> dict:
    parts = urllib.parse.urlsplit(url)
    host = _host(url)
    if parts.scheme != 'https' and host not in TRUSTED_LOCAL:
        return {}
    if keys.civitai and _site(host, CIVITAI_HOSTS):
        return {'Authorization': f'Bearer {keys.civitai}'}
    if keys.hf and _site(host, HF_HOSTS):
        return {'Authorization': f'Bearer {keys.hf}'}
    return {}


def fetch(url: str, keys: Keys, transport, extra: Optional[dict] = None):
    """GET url following redirects by hand -> (response, final_url). A key is added per hop, only for its own site."""
    for _ in range(MAX_REDIRECTS + 1):
        check_address(url)
        headers = {'User-Agent': USER_AGENT, 'Accept': '*/*', 'Accept-Encoding': 'identity'}
        headers.update(extra or {})
        headers.update(auth_headers(url, keys))
        resp = transport(url, headers)
        if resp.status in (301, 302, 303, 307, 308):
            where = resp.headers.get('Location')
            resp.close()
            if not where:
                raise DownloadError('The server sent an empty redirect.', retry_other_host=True)
            url = urllib.parse.urljoin(url, where)
            if _site(_host(url), CIVITAI_HOSTS) and urllib.parse.urlsplit(url).path.startswith('/login'):
                raise DownloadError(_refused_message('civitai.com', 401, keys), retry_other_host=True)
            continue
        return resp, url
    raise DownloadError('Too many redirects.')


def _refused_message(host: str, status: int, keys: Keys) -> str:
    if _site(host, CIVITAI_HOSTS):
        if not keys.civitai:
            return ('Civitai wants you to sign in for this file. Add your Civitai API key '
                    '(civitai.com → Account settings → API keys) and try again.')
        return (f'Civitai refused your API key ({status}). Create a new key, check that your account can see this '
                'model on the website (mature filter, early access), then try again.')
    if _site(host, HF_HOSTS):
        if not keys.hf:
            return ('This Hugging Face file is gated or private. Add your Hugging Face token (read access) and accept '
                    "the licence on the model's page.")
        return (f'Hugging Face refused your token ({status}). Accept the licence on the model page with the same '
                'account, and check the token has read access.')
    return f'The server refused the download ({status}). The link may need a login or may have expired.'


def _raise_for_status(resp: Response, url: str, origin: str, keys: Keys) -> None:
    s = resp.status
    if s in (200, 206, 416):
        return
    resp.close()
    if s in (401, 403):
        raise DownloadError(_refused_message(origin, s, keys), retry_other_host=True)
    if s in (404, 410, 451):
        raise DownloadError('File not found (removed, private, or a wrong link).', retry_other_host=True)
    if s == 429:
        raise DownloadError('The server says too many requests. Wait a few minutes and try again.')
    if s >= 500:
        raise DownloadError(f'The server has a problem right now ({s}). Try again later.', retry_other_host=True)
    raise DownloadError(f'The server answered {s}.')


def _get_json(url: str, keys: Keys, transport) -> dict:
    resp, final = fetch(url, keys, transport, {'Accept': 'application/json'})
    _raise_for_status(resp, final, _host(url), keys)
    try:
        data = resp.read(MAX_JSON + 1)
        if len(data) > MAX_JSON:
            raise ValueError('too large')
        out = json.loads(data)
        if not isinstance(out, dict):
            raise ValueError('not an object')
        return out
    except (ValueError, OSError):
        raise DownloadError('The server sent an unreadable reply.', retry_other_host=True) from None
    finally:
        resp.close()


# ── What to download ────────────────────────────────────────────────────
@dataclass
class Target:
    urls: list                      # tried in order
    name: str = ''                  # best known file name ('' = ask the server)
    area: str = ''                  # 'ckpt' | 'lora' | 'vae' | 'other' | '' (look inside the file)
    sha256: str = ''
    notes: list = field(default_factory=list)


def _other_civitai(host: str) -> str:
    return 'civitai.com' if host == 'civitai.red' else 'civitai.red'


def _on_host(url: str, host: str) -> str:
    p = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(('https', host, p.path, p.query, ''))


def _area_for(model_type: str, file_type: str) -> str:
    if str(file_type).lower() == 'vae':
        return 'vae'
    t = str(model_type).lower()
    if t == 'checkpoint':
        return 'ckpt'
    if t in ('lora', 'locon', 'dora'):
        return 'lora'
    if t == 'vae':
        return 'vae'
    return 'other' if t else ''


def _civitai_info(link: Link, keys: Keys, transport) -> tuple:
    """-> (version json, model type). Asks the link's own site first, then the other one."""
    first = None
    for host in (link.host, _other_civitai(link.host)):
        try:
            if link.version_id:
                v = _get_json(f'https://{host}/api/v1/model-versions/{link.version_id}', keys, transport)
                return v, str((v.get('model') or {}).get('type') or '')
            m = _get_json(f'https://{host}/api/v1/models/{link.model_id}', keys, transport)
            versions = m.get('modelVersions') or []
            if not versions:
                raise DownloadError('That model has no downloadable version you can see.', retry_other_host=True)
            return versions[0], str(m.get('type') or '')
        except DownloadError as e:
            first = first or e
            if not e.retry_other_host:
                raise
    raise first


def resolve(link: Link, keys: Keys, transport) -> Target:
    if link.kind == 'hf':
        name = urllib.parse.unquote(urllib.parse.urlsplit(link.url).path.rsplit('/', 1)[-1])
        return Target([link.url], name=name)
    if link.kind == 'direct':
        return Target([link.url], name=urllib.parse.unquote(urllib.parse.urlsplit(link.url).path.rsplit('/', 1)[-1]))

    direct = link.url if '/api/download/models/' in link.url else ''
    try:
        version, model_type = _civitai_info(link, keys, transport)
    except DownloadError:
        if not direct:                      # a model page needs the answer; a download link can do without it
            raise
        version, model_type = {}, ''

    files = [f for f in (version.get('files') or []) if isinstance(f, dict)]
    pick = (next((f for f in files if f.get('primary')), None)
            or next((f for f in files if str(f.get('type', '')).endswith('Model')), None)
            or (files[0] if files else None))
    notes = []
    if direct:
        url = direct
        exact = pick if not link.query else None       # ?type=&format= choose another file: take names from the reply
    else:
        url = str((pick or {}).get('downloadUrl') or '')
        if not _site(_host(url), CIVITAI_HOSTS):
            vid = link.version_id or str(version.get('id') or '')
            if not vid.isdigit():
                raise DownloadError('Civitai did not say what to download for that model.')
            url = f'https://{link.host}/api/download/models/{vid}'
        exact = pick
        if version.get('name'):
            notes.append(f'Version: {version["name"]}' + ('' if link.version_id else ' (the newest one)'))
    primary = _on_host(url, link.host)
    target = Target([primary, _on_host(url, _other_civitai(link.host))], notes=notes)
    if exact:
        target.name = str(exact.get('name') or '')
        target.sha256 = str((exact.get('hashes') or {}).get('SHA256') or '').lower()
        target.area = _area_for(model_type, exact.get('type', ''))
    else:
        target.area = _area_for(model_type, '')
    return target


def disposition_name(headers) -> str:
    value = headers.get('Content-Disposition') or ''
    if not value:
        return ''
    msg = email.message.Message()
    msg['Content-Disposition'] = value
    name = msg.get_filename() or ''
    try:                                    # storage servers often send raw UTF-8 in the plain form
        name = name.encode('latin-1').decode('utf-8')
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return name


def final_name(resp_headers, final_url: str, target: Target) -> str:
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(final_url).query))
    signed = ''
    if query.get('response-content-disposition'):
        signed = disposition_name({'Content-Disposition': query['response-content-disposition']})
    path_name = urllib.parse.unquote(urllib.parse.urlsplit(final_url).path.rsplit('/', 1)[-1])
    for cand in (disposition_name(resp_headers), signed, target.name, path_name):
        if cand and cand.lower().endswith(MODEL_SUFFIXES):
            return guards.safe_filename(cand, default='model.safetensors')
    shown = disposition_name(resp_headers) or target.name or path_name or 'the file'
    raise DownloadError(f'"{guards.safe_filename(shown, default="file")[:80]}" is not a model file '
                        f'({", ".join(MODEL_SUFFIXES)}).')


# ── Downloading ─────────────────────────────────────────────────────────
_RUNNING = threading.Lock()
_CANCEL: Optional[guards.CancelToken] = None


def cancel_current() -> bool:
    tok = _CANCEL
    if tok is None:
        return False
    tok.cancel()
    return True


def is_busy() -> bool:
    return _RUNNING.locked()


def staging_dir(data_dir) -> Path:
    return Path(data_dir) / 'input' / STAGING


def discard_partials(data_dir) -> tuple:
    """Delete unfinished downloads -> (files, bytes). Refused while a download is running."""
    if not _RUNNING.acquire(blocking=False):
        raise DownloadError('A download is running. Stop it first.')
    try:
        count = size = 0
        folder = staging_dir(data_dir)
        if folder.is_dir() and not folder.is_symlink():
            for f in folder.iterdir():
                if f.is_file() and not f.is_symlink():
                    n = f.stat().st_size
                    if guards.unlink_quiet(f, attempts=3) is not False and not f.exists():
                        if f.suffix != '.json':
                            count, size = count + 1, size + n
        return count, size
    finally:
        _RUNNING.release()


def _total_size(resp: Response, have: int) -> int:
    rng = resp.headers.get('Content-Range') or ''
    m = re.search(r'/(\d+)\s*$', rng)
    if m:
        return int(m.group(1))
    length = resp.headers.get('Content-Length') or ''
    if length.isdigit():
        return int(length) + (have if resp.status == 206 else 0)
    return 0


def _open_file(target: Target, keys: Keys, transport, part: Path, meta: Path, url: str):
    """Start (or resume) the transfer on one address -> (response, final_url, bytes already on disk)."""
    have = part.stat().st_size if part.is_file() else 0
    saved = {}
    if have:
        try:
            saved = json.loads(meta.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            have = 0
    extra = {}
    if have:
        extra['Range'] = f'bytes={have}-'
        etag = saved.get('etag', '')
        if etag and not etag.startswith('W/'):
            extra['If-Range'] = etag
    resp, final = fetch(url, keys, transport, extra)
    _raise_for_status(resp, final, _host(url), keys)
    if resp.status == 416:                          # nothing left to ask for: complete, or the file changed
        resp.close()
        if saved.get('total') == have:
            return None, final, have
        guards.unlink_quiet(part, attempts=3)
        return _open_file(target, keys, transport, part, meta, url)
    if resp.status == 206:
        m = re.match(r'bytes\s+(\d+)-', resp.headers.get('Content-Range') or '')
        total = _total_size(resp, have)
        if not m or int(m.group(1)) != have or (saved.get('total') and total and total != saved['total']):
            resp.close()                            # not the same file as the part on disk: start over
            guards.unlink_quiet(part, attempts=3)
            return _open_file(target, keys, transport, part, meta, url)
    else:
        have = 0
    ctype = (resp.headers.get('Content-Type') or '').lower()
    if ctype.startswith('text/html'):
        resp.close()
        raise DownloadError('The link opened a web page, not a file. If it needs a login, add the API key.',
                            retry_other_host=True)
    return resp, final, have


def download(text: str, data_dir, folders: dict, keys: Keys, choose_area: str = '',
             classify: Optional[Callable] = None, transport=urllib_transport) -> Iterator[dict]:
    """Generator. `folders` maps area -> folder. Yields {'stage': 'info'|'progress'|'done', ...}.
    Raises DownloadError (and guards.InsufficientResourceError / OperationCancelled). A stopped or broken
    download keeps its partial file, and the same link carries on from there."""
    global _CANCEL
    link = parse_link(text)
    keys = Keys(clean_key(keys.civitai), clean_key(keys.hf))
    if link.token:
        if link.kind == 'civitai' and not keys.civitai:
            keys.civitai = clean_key(link.token)
        elif link.kind == 'hf' and not keys.hf:
            keys.hf = clean_key(link.token)
    if not _RUNNING.acquire(blocking=False):
        raise DownloadError('Another download is already running. Wait for it, or press Stop.')
    token = _CANCEL = guards.CancelToken()
    try:
        yield {'stage': 'info', 'text': f'Asking {link.host} about the file…'}
        target = resolve(link, keys, transport)
        for note in target.notes:
            yield {'stage': 'info', 'text': note}
        token.check()

        staging = staging_dir(data_dir)
        staging.mkdir(parents=True, exist_ok=True)
        # the partial is tied to the file asked for, not to the signed address (which changes every time)
        key = hashlib.sha256((target.sha256 or _on_host(target.urls[0], 'x')
                              if link.kind == 'civitai' else target.urls[0]).encode('utf-8')).hexdigest()[:24]
        part, meta = staging / f'{key}.part', staging / f'{key}.json'

        opened, first = None, None
        for url in target.urls:
            try:
                opened = _open_file(target, keys, transport, part, meta, url)
                break
            except DownloadError as e:
                first = first or e
                if not e.retry_other_host:
                    raise
                if url != target.urls[-1]:
                    yield {'stage': 'info', 'text': f'{_host(url)} refused; trying {_host(target.urls[-1])}…'}
        if opened is None:
            raise first
        resp, final_url, have = opened

        try:
            saved = json.loads(meta.read_text(encoding='utf-8')) if resp is None else {}
            name = saved.get('name') or final_name(resp.headers if resp else {}, final_url, target)
            total = have if resp is None else _total_size(resp, have)
            area = choose_area or target.area
            suffix = Path(name).suffix.lower()

            if area in folders:                     # already in the library?
                same = Path(folders[area]) / name
                if total and same.is_file() and same.stat().st_size == total and (
                        not target.sha256 or _sha256(same, token) == target.sha256):
                    guards.unlink_quiet(part, attempts=2)
                    guards.unlink_quiet(meta, attempts=2)
                    yield {'stage': 'done', 'path': same, 'area': area, 'already': True, 'size': total}
                    return

            if total:
                guards.check_disk_space(staging, total - have, f'downloading {name}', margin=1.05, announce=False)
            if resp is not None:
                meta.write_text(json.dumps({'name': name, 'total': total,
                                            'etag': resp.headers.get('ETag') or ''}), encoding='utf-8')
            digest = hashlib.sha256()
            if target.sha256 and have:
                yield {'stage': 'info', 'text': 'Checking the part already downloaded…'}
                with open(part, 'rb') as f:
                    for block in iter(lambda: f.read(CHUNK), b''):
                        token.check()
                        digest.update(block)
            if have and resp is not None:
                yield {'stage': 'info', 'text': f'Carrying on from {have / 1e9:.2f} GB.'}

            done, start, last = have, time.monotonic(), 0.0
            if resp is not None:
                with open(part, 'ab' if have else 'wb') as out:
                    while True:
                        token.check()
                        try:
                            block = resp.read(CHUNK)
                        except Exception as e:      # reset, timeout, truncated transfer
                            raise DownloadError(f'The connection dropped ({type(e).__name__}). '
                                                'Press Download again to carry on.') from None
                        if not block:
                            break
                        out.write(block)
                        done += len(block)
                        if target.sha256:
                            digest.update(block)
                        now = time.monotonic()
                        if now - last >= 0.5:
                            last = now
                            yield {'stage': 'progress', 'name': name, 'done': done, 'total': total,
                                   'speed': (done - have) / max(now - start, 1e-3)}
                            if not total:
                                guards.check_disk_space(staging, 512 * 1024 * 1024, f'downloading {name}',
                                                        margin=1.0, announce=False)
        finally:
            if resp is not None:
                resp.close()

        try:
            import devicecare
            devicecare.CARE.record_write(done - have)
        except Exception:
            pass
        if total and done != total:
            if done > total:
                guards.unlink_quiet(part, attempts=3)
            raise DownloadError(f'The download stopped early ({done / 1e9:.2f} of {total / 1e9:.2f} GB). '
                                'Press Download again to carry on.')
        if target.sha256:
            got = digest.hexdigest() if resp is not None else _sha256(part, token)
            if got != target.sha256:
                guards.unlink_quiet(part, attempts=3)
                raise DownloadError('The file does not match the checksum Civitai published, so it was thrown away. '
                                    'Try again.')
        if suffix == '.safetensors':
            try:
                guards.read_safetensors_header(part)
            except Exception:
                guards.unlink_quiet(part, attempts=3)
                raise DownloadError('What arrived is not a valid .safetensors file, so it was thrown away.') from None

        named = staging / name
        guards.replace_with_retry(part, named)
        guards.unlink_quiet(meta, attempts=2)
        if area not in folders:
            area = classify(named) if classify else 'ckpt'
        dest = guards.atomic_copy_into(named, folders[area], delete_source=True)
        yield {'stage': 'done', 'path': dest, 'area': area, 'already': False, 'size': done,
               'verified': bool(target.sha256), 'pickle': suffix in PICKLE_SUFFIXES}
    finally:
        _CANCEL = None
        _RUNNING.release()


def _sha256(path: Path, token) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            token.check()
            h.update(block)
    return h.hexdigest()
