"""
Model Breeder — app lock (passcode / password / numpad pattern).  Design: docs/APP_LOCK_DESIGN.md

* ``AppLock``  — configuration file, scrypt hashing, sessions and the brute-force limiter. Pure Python (no Gradio), so it is
  unit-testable with a fake clock.
* ``LockGate`` — ASGI middleware installed once at launch. When a lock is configured it refuses *every* HTTP/WebSocket request
  that has no valid session — the Gradio app and its API are never reachable without unlocking, so there is nothing to bypass
  in the browser. It re-reads the lock state on each request, so enabling/disabling needs no restart.
* ``lock_page_html`` / ``head_html`` — the self-contained lock screen and the in-app helpers (numbered pad widget, Lock button
  support, idle auto-lock).

The secret itself is never stored, logged or echoed; only a salted scrypt hash is kept.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import http.cookies
import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import i18n

logger = logging.getLogger('model_breeder.security')

FILE_NAME = 'security.json'
COOKIE = 'mb_session'
METHODS = ('passcode', 'password', 'pattern')
METHOD_LABELS = {'passcode': 'Passcode', 'password': 'Password', 'pattern': 'Pattern'}
IDLE_CHOICES = {'Never': 0, '5 minutes': 5, '15 minutes': 15, '30 minutes': 30, '1 hour': 60}
PASSCODE_RE = re.compile(r'^[0-9]{4,16}$')
PATTERN_RE = re.compile(r'^[1-9]{4,9}$')
PASSWORD_MIN, PASSWORD_MAX = 6, 128
SESSION_TTL_S = 12 * 3600
MAX_SESSIONS = 50
MAX_BODY = 4096
# Lock-out: after every FAILS_PER_STEP consecutive misses the client waits BASE_DELAY_S, doubling, capped.
FAILS_PER_STEP, BASE_DELAY_S, MAX_DELAY_S = 5, 30, 3600
KDF_SCRYPT = {'name': 'scrypt', 'n': 2 ** 14, 'r': 8, 'p': 1}
KDF_PBKDF2 = {'name': 'pbkdf2', 'iterations': 600_000}
DAMAGED = 'damaged'


# ───────────────────────────── secrets: validation + hashing ─────────────────────────────
def normalise(method: str, secret) -> str:
    s = '' if secret is None else str(secret)
    if method == 'password':
        return unicodedata.normalize('NFC', s)
    return s.strip()


def validate_secret(method: str, secret) -> Optional[str]:
    """None if acceptable, else a short message for the person choosing it."""
    s = normalise(method, secret)
    if method == 'passcode':
        if not PASSCODE_RE.match(s):
            return 'A passcode must be 4 to 16 digits (0-9).'
        if len(set(s)) == 1:
            return 'That passcode is too easy to guess (all the same digit).'
    elif method == 'password':
        if not PASSWORD_MIN <= len(s) <= PASSWORD_MAX:
            return f'A password must be {PASSWORD_MIN} to {PASSWORD_MAX} characters.'
    elif method == 'pattern':
        if not PATTERN_RE.match(s) or len(set(s)) != len(s):
            return 'A pattern must connect 4 to 9 different numbers (1-9), each used once.'
    else:
        return 'Choose Passcode, Password or Pattern.'
    return None


def _kdf(secret: str, salt: bytes, params: dict) -> bytes:
    data = secret.encode('utf-8')
    if params.get('name') == 'scrypt':
        return hashlib.scrypt(data, salt=salt, n=int(params['n']), r=int(params['r']), p=int(params['p']),
                              maxmem=128 * 1024 * 1024, dklen=32)
    return hashlib.pbkdf2_hmac('sha256', data, salt, int(params['iterations']), dklen=32)


def _default_kdf() -> dict:
    try:
        hashlib.scrypt(b'x', salt=b'x' * 8, n=2 ** 4, r=8, p=1)
        return dict(KDF_SCRYPT)
    except (AttributeError, ValueError, OSError):      # OpenSSL built without scrypt
        return dict(KDF_PBKDF2)


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode('ascii')


# ───────────────────────────── AppLock ─────────────────────────────
class AppLock:
    """State of the lock for one data folder. Thread-safe."""

    def __init__(self, data_dir, clock: Callable[[], float] = time.monotonic):
        self.path = Path(data_dir) / FILE_NAME
        self._clock = clock
        self._mu = threading.RLock()
        self._cfg: Optional[dict] = None
        self._sig = None                        # (mtime_ns, size) of the file when it was parsed
        self._sessions: dict = {}               # token -> expiry (clock seconds)
        self._fails: dict = {}                  # client -> [consecutive failures, blocked_until]

    # ---- configuration file ------------------------------------------------
    def _load(self) -> Optional[dict]:
        """Current config, or None when there is no lock. A damaged file never means 'open': it yields a config
        with method DAMAGED that nothing can satisfy (the lock page then explains how to reset)."""
        with self._mu:
            try:
                st = self.path.stat()
            except FileNotFoundError:
                self._cfg, self._sig = None, None
                return None
            except OSError:
                return self._cfg
            sig = (st.st_mtime_ns, st.st_size)
            if sig == self._sig:
                return self._cfg
            try:
                cfg = json.loads(self.path.read_text(encoding='utf-8'))
                ok = (isinstance(cfg, dict) and cfg.get('method') in METHODS and isinstance(cfg.get('kdf'), dict)
                      and base64.b64decode(cfg['salt'], validate=True) and base64.b64decode(cfg['hash'], validate=True)
                      and cfg['kdf'].get('name') in ('scrypt', 'pbkdf2'))
                if not ok:
                    raise ValueError('unexpected structure')
                idle = cfg.get('idle_minutes', 0)
                cfg['idle_minutes'] = idle if isinstance(idle, int) and 0 <= idle <= 1440 else 0
            except Exception as e:
                logger.error('%s is damaged (%s) — the app stays LOCKED. Run "python app.py --reset-lock" to remove it.',
                             self.path, e)
                cfg = {'method': DAMAGED, 'idle_minutes': 0}
            self._cfg, self._sig = cfg, sig
            return cfg

    def _write(self, cfg: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix='.security_', suffix='.tmp')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(cfg, f, indent=1)
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @property
    def enabled(self) -> bool:
        return self._load() is not None

    @property
    def method(self) -> Optional[str]:
        c = self._load()
        return c['method'] if c else None

    @property
    def idle_minutes(self) -> int:
        c = self._load()
        return int(c.get('idle_minutes', 0)) if c else 0

    def status(self, authed: bool = False) -> dict:
        c = self._load()
        return {'enabled': c is not None, 'method': c['method'] if c else None,
                'idle_minutes': int(c.get('idle_minutes', 0)) if c else 0, 'authed': bool(authed)}

    # ---- secret checks -----------------------------------------------------
    def _matches(self, cfg: dict, secret) -> bool:
        if cfg.get('method') == DAMAGED:
            return False
        s = normalise(cfg['method'], secret)
        try:
            want = base64.b64decode(cfg['hash'])
            got = _kdf(s, base64.b64decode(cfg['salt']), cfg['kdf'])
        except Exception:
            return False
        return hmac.compare_digest(want, got)

    def check_secret(self, secret) -> bool:
        """Is this the current secret? (No rate limit: callers are already signed in.)"""
        c = self._load()
        return bool(c) and self._matches(c, secret)

    def configure(self, method: str, new_secret, current_secret=None, idle_minutes: Optional[int] = None) -> str:
        """Enable, change method/secret, or change auto-lock time. Raises ValueError with a message for the person.
        With a lock already set, `current_secret` must be right. An empty `new_secret` keeps the existing secret
        (only valid when the method is unchanged)."""
        with self._mu:
            cur = self._load()
            if cur is not None:
                if cur['method'] == DAMAGED:
                    raise ValueError('The lock file is damaged. Run  python app.py --reset-lock  and set it up again.')
                self._require_current(cur, current_secret)
            if method not in METHODS:
                raise ValueError('Choose Passcode, Password or Pattern.')
            idle = int(idle_minutes) if idle_minutes is not None else (cur.get('idle_minutes', 0) if cur else 0)
            if not 0 <= idle <= 1440:
                raise ValueError('Auto-lock time is out of range.')
            keep = (cur is not None and cur['method'] == method and not normalise(method, new_secret))
            if keep:
                cfg = dict(cur)
                cfg['idle_minutes'] = idle
                self._write(cfg)
                self._cfg = self._sig = None
                return 'Auto-lock time saved.'
            err = validate_secret(method, new_secret)
            if err:
                raise ValueError(err)
            kdf = _default_kdf()
            salt = secrets.token_bytes(16)
            cfg = {'version': 1, 'method': method, 'kdf': kdf, 'salt': _b64(salt),
                   'hash': _b64(_kdf(normalise(method, new_secret), salt, kdf)), 'idle_minutes': idle,
                   'created': datetime.now(timezone.utc).isoformat()}
            try:
                self._write(cfg)
            except OSError as e:
                raise ValueError(f'Could not save the lock: {e.strerror or e}. Is the data folder writable?') from e
            self._cfg = self._sig = None
            self._sessions.clear()                  # everybody signs in again with the new secret
            self._fails.clear()
            return f'{METHOD_LABELS[method]} lock saved.'

    def disable(self, current_secret) -> str:
        with self._mu:
            cur = self._load()
            if cur is None:
                return 'The lock was already off.'
            if cur['method'] == DAMAGED:
                raise ValueError('The lock file is damaged. Run  python app.py --reset-lock  to remove it.')
            self._require_current(cur, current_secret)
            self.reset()
            return 'Lock turned off.'

    def _require_current(self, cur: dict, current_secret) -> None:
        if not normalise(cur['method'], current_secret):
            raise ValueError(f'Enter your current {METHOD_LABELS[cur["method"]].lower()} first.')
        if not self._matches(cur, current_secret):
            raise ValueError(f'That is not your current {METHOD_LABELS[cur["method"]].lower()}.')

    def reset(self) -> None:
        """Remove the lock completely (used by --reset-lock and by disable())."""
        with self._mu:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            self._cfg = self._sig = None
            self._sessions.clear()
            self._fails.clear()

    # ---- sessions + brute-force limiter ---------------------------------------
    def _purge(self) -> None:
        now = self._clock()
        for t in [t for t, exp in self._sessions.items() if exp <= now]:
            del self._sessions[t]
        for k in [k for k, (n, until) in self._fails.items() if n == 0 or (until <= now and n % FAILS_PER_STEP == 0
                                                                            and now - until > 2 * MAX_DELAY_S)]:
            del self._fails[k]

    def retry_after(self, client: str) -> int:
        with self._mu:
            rec = self._fails.get(client)
            if not rec:
                return 0
            return max(0, int(rec[1] - self._clock() + 0.999))

    def verify(self, secret, client: str = '?', issue: bool = True):
        """-> (ok, retry_after_seconds, token_or_None). Counts failures per client and enforces the lock-out.
        issue=False only checks the secret (same limiter) without opening a session."""
        with self._mu:
            cfg = self._load()
            if cfg is None:
                return True, 0, None
            wait = self.retry_after(client)
            if wait:
                return False, wait, None
        ok = self._matches(cfg, secret) if len(str(secret or '')) <= 1024 else False   # hash outside the mutex
        with self._mu:
            now = self._clock()
            if ok:
                self._fails.pop(client, None)
                return True, 0, (self.new_session() if issue else None)
            rec = self._fails.setdefault(client, [0, 0.0])
            rec[0] += 1
            if rec[0] % FAILS_PER_STEP == 0:
                step = rec[0] // FAILS_PER_STEP
                rec[1] = now + min(MAX_DELAY_S, BASE_DELAY_S * 2 ** (step - 1))
            logger.warning('failed unlock attempt %d from %s', rec[0], client)
            return False, max(0, int(rec[1] - now + 0.999)), None

    def new_session(self) -> str:
        """Open a session (used after a successful unlock, and for the owner who has just changed the lock)."""
        with self._mu:
            self._purge()
            while len(self._sessions) >= MAX_SESSIONS:
                self._sessions.pop(min(self._sessions, key=self._sessions.get))
            token = secrets.token_urlsafe(32)
            self._sessions[token] = self._clock() + SESSION_TTL_S
            return token

    def apply(self, method: str, secret, secret2, current, idle_minutes, client: str = '?'):
        """Everything the Settings form does, in one call: -> (message, new_session_token_or_None).
        method is 'off' or one of METHODS. Raises ValueError with a message for the person.
        The current secret (when a lock exists) goes through the same brute-force limiter as the lock screen."""
        cur = self._load()
        if cur is not None and cur['method'] != DAMAGED:
            if not normalise(cur['method'], current):
                raise ValueError(f'Enter your current {METHOD_LABELS[cur["method"]].lower()} first.')
            ok, wait, _ = self.verify(current, client, issue=False)
            if wait:
                raise ValueError(f'Too many wrong tries. Try again in {wait} seconds.')
            if not ok:
                raise ValueError(f'That is not your current {METHOD_LABELS[cur["method"]].lower()}.')
        if method == 'off':
            return self.disable(current), None
        if method not in METHODS:
            raise ValueError('Choose Off, Passcode, Password or Pattern.')
        if normalise(method, secret) != normalise(method, secret2):
            raise ValueError('The two entries are different. Enter the same ' + METHOD_LABELS[method].lower() + ' twice.')
        try:
            idle = int(idle_minutes or 0)
        except (TypeError, ValueError):
            raise ValueError('Auto-lock time is out of range.') from None
        msg = self.configure(method, secret, current, idle)
        return msg, self.new_session()          # the owner who just set it stays signed in

    def check_token(self, token: Optional[str]) -> bool:
        if not token:
            return False
        with self._mu:
            exp = self._sessions.get(token)
            if exp is None:
                return False
            if exp <= self._clock():
                del self._sessions[token]
                return False
            return True

    def revoke(self, token: Optional[str]) -> None:
        with self._mu:
            self._sessions.pop(token or '', None)


# ───────────────────────────── ASGI gate ─────────────────────────────
def _headers(scope) -> dict:
    return {k.decode('latin-1').lower(): v.decode('latin-1') for k, v in scope.get('headers', [])}


def _cookie_token(hdrs: dict) -> Optional[str]:
    raw = hdrs.get('cookie')
    if not raw:
        return None
    try:
        jar = http.cookies.SimpleCookie()
        jar.load(raw)
        m = jar.get(COOKIE)
        return m.value if m else None
    except http.cookies.CookieError:
        return None


class LockGate:
    """Pure-ASGI middleware (no buffering, so Gradio's streaming responses are untouched)."""

    def __init__(self, app, lock: AppLock):
        self.app, self.lock = app, lock

    async def __call__(self, scope, receive, send):
        kind = scope['type']
        if kind not in ('http', 'websocket'):
            return await self.app(scope, receive, send)
        hdrs = _headers(scope)
        root = scope.get('root_path', '') or ''
        path = scope.get('path', '')
        if root and path.startswith(root):
            path = path[len(root):]
        if not self.lock.enabled:
            if kind == 'http' and path == '/mb-lock/status' and scope['method'] == 'GET':
                return await _json(send, 200, self.lock.status())      # lets the page's scripts ask without a 404
            if kind == 'http' and path == '/mb-lock/configure':        # first-time setup happens while the lock is off
                return await self._own_routes(scope, receive, send, path, hdrs, False, root)
            return await self.app(scope, receive, send)
        if kind == 'http' and path == '/gradio_api/startup-events' and _is_local_probe(scope, hdrs):
            return await self.app(scope, receive, send)            # Gradio's own start-up self-check (no cookie, loopback only)
        authed = self.lock.check_token(_cookie_token(hdrs))
        if kind == 'http' and path.startswith('/mb-lock/'):
            return await self._own_routes(scope, receive, send, path, hdrs, authed, root)
        if authed:
            return await self.app(scope, receive, send)
        if kind == 'websocket':
            return await send({'type': 'websocket.close', 'code': 4401})
        if scope['method'] == 'GET' and 'text/html' in hdrs.get('accept', ''):
            return await _respond(send, 200, lock_page_html(self.lock.status(), root).encode('utf-8'),
                                  'text/html; charset=utf-8', _PAGE_HEADERS)
        return await _json(send, 401, {'detail': 'locked'})

    async def _own_routes(self, scope, receive, send, path, hdrs, authed, root):
        method = scope['method']
        if path == '/mb-lock/status' and method == 'GET':
            return await _json(send, 200, self.lock.status(authed))
        if method != 'POST' or path not in ('/mb-lock/verify', '/mb-lock/logout', '/mb-lock/configure'):
            return await _json(send, 404, {'detail': 'not found'})
        # A cross-site page cannot send this header/content-type without a CORS pre-flight, which we never allow.
        if hdrs.get('x-mb-lock') != '1' or 'application/json' not in hdrs.get('content-type', ''):
            return await _json(send, 400, {'detail': 'bad request'})
        secure = scope.get('scheme') == 'https' or hdrs.get('x-forwarded-proto', '').split(',')[0].strip() == 'https'
        if path == '/mb-lock/logout':
            self.lock.revoke(_cookie_token(hdrs))
            return await _json(send, 200, {'ok': True}, [_set_cookie('', secure, clear=True)])
        body = await _read_body(receive)
        if body is None:
            return await _json(send, 413, {'detail': 'too large'})
        client = (scope.get('client') or ('?', 0))[0]
        if path == '/mb-lock/configure':
            return await self._configure(send, body, authed, client, secure)
        try:
            secret = json.loads(body or b'{}').get('secret', '')
            if not isinstance(secret, str):
                raise ValueError
        except Exception:
            return await _json(send, 400, {'detail': 'bad request'})
        ok, wait, token = await asyncio.get_running_loop().run_in_executor(None, self.lock.verify, secret, client)
        if ok:
            extra = [_set_cookie(token, secure)] if token else []
            return await _json(send, 200, {'ok': True}, extra)
        return await _json(send, 429 if wait else 401, {'ok': False, 'retry_after': wait},
                           [(b'retry-after', str(wait).encode())] if wait else [])


    async def _configure(self, send, body, authed, client, secure):
        """Settings -> Security 'Save'. Needs a signed-in session (or no lock yet). Handled here rather than as a Gradio
        event so the browser can be given a fresh session cookie in the same response: the owner who just enabled the
        lock is not thrown out by their own change."""
        if self.lock.enabled and not authed:
            return await _json(send, 401, {'ok': False, 'message': 'Sign in first.'})
        try:
            d = json.loads(body or b'{}')
            fields = [d.get(k, '') for k in ('method', 'secret', 'secret2', 'current')]
            if not isinstance(d, dict) or any(not isinstance(f, str) for f in fields) or not isinstance(d.get('idle', 0), int):
                raise ValueError
        except Exception:
            return await _json(send, 400, {'ok': False, 'message': 'Bad request.'})
        loop = asyncio.get_running_loop()
        try:
            msg, token = await loop.run_in_executor(None, lambda: self.lock.apply(fields[0], fields[1], fields[2],
                                                                                   fields[3], d.get('idle', 0), client))
        except ValueError as e:
            return await _json(send, 200, {'ok': False, 'message': str(e), 'status': self.lock.status(authed)})
        extra = [_set_cookie(token, secure)] if token else [_set_cookie('', secure, clear=True)]
        return await _json(send, 200, {'ok': True, 'message': msg, 'status': self.lock.status(bool(token))}, extra)


_PAGE_HEADERS = [(b'x-content-type-options', b'nosniff'),
                 (b'referrer-policy', b'no-referrer'),
                 (b'content-security-policy', b"default-src 'none'; style-src 'unsafe-inline'; "
                                              b"script-src 'unsafe-inline'; connect-src 'self'; img-src data:")]


def _is_local_probe(scope, hdrs) -> bool:
    """True only for a direct loopback request with no proxy headers (Gradio calling itself while it launches).
    Anything arriving through a tunnel or reverse proxy carries forwarding headers and is NOT exempt."""
    host = (scope.get('client') or ('', 0))[0]
    if host not in ('127.0.0.1', '::1', 'localhost'):
        return False
    return not any(h in hdrs for h in ('x-forwarded-for', 'x-forwarded-host', 'x-real-ip', 'forwarded'))


def _set_cookie(token: str, secure: bool, clear: bool = False):
    v = f'{COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax' + ('; Secure' if secure else '')
    if clear:
        v += '; Max-Age=0'
    return (b'set-cookie', v.encode('latin-1'))


async def _read_body(receive) -> Optional[bytes]:
    chunks, size = [], 0
    while True:
        msg = await receive()
        if msg['type'] != 'http.request':
            return b''.join(chunks)
        size += len(msg.get('body', b''))
        if size > MAX_BODY:
            return None
        chunks.append(msg.get('body', b''))
        if not msg.get('more_body'):
            return b''.join(chunks)


async def _respond(send, status, body: bytes, ctype: str, extra=()):
    await send({'type': 'http.response.start', 'status': status,
                'headers': [(b'content-type', ctype.encode()), (b'content-length', str(len(body)).encode()),
                            (b'cache-control', b'no-store'), *extra]})
    await send({'type': 'http.response.body', 'body': body})


async def _json(send, status, obj, extra=()):
    await _respond(send, status, json.dumps(obj).encode(), 'application/json', extra)


# ───────────────────────────── browser side ─────────────────────────────
# The numbered pad is used on the lock screen and in Settings. Layout = a numeric keypad (7 8 9 / 4 5 6 / 1 2 3).
PAD_CSS = """
.mb-pad{--p-line:var(--mb-accent,#4F46E5);position:relative;display:inline-block;max-width:100%;outline:none;user-select:none;
  -webkit-user-select:none;touch-action:none}
.mb-pad-grid{display:grid;grid-template-columns:repeat(3,64px);gap:22px;padding:14px;border-radius:18px;
  background:var(--mb-surface-2,#F3F4F8);border:1px solid var(--mb-border,#E3E6EE)}
.mb-pad-node{width:64px;height:64px;border-radius:50%;border:2px solid var(--mb-border-strong,#CDD2DE);background:var(--mb-surface,#fff);
  color:var(--mb-text,#0F1424);font:700 20px/1 system-ui,sans-serif;cursor:pointer;padding:0;position:relative;z-index:2;
  transition:background .15s,border-color .15s,color .15s,transform .15s}
.mb-pad-node:hover{border-color:var(--p-line)}
.mb-pad-node:focus-visible{outline:2px solid var(--p-line);outline-offset:2px}
.mb-pad-node.on{background:var(--p-line);border-color:var(--p-line);color:#fff;transform:scale(1.06)}
.mb-pad.err .mb-pad-node.on{background:var(--mb-bad,#E5484D);border-color:var(--mb-bad,#E5484D)}
.mb-pad-svg{position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none;z-index:1}
.mb-pad-svg polyline{fill:none;stroke:var(--p-line);stroke-width:5;stroke-linecap:round;stroke-linejoin:round;opacity:.55}
.mb-pad.err .mb-pad-svg polyline{stroke:var(--mb-bad,#E5484D)}
.mb-pad-seq{margin-top:8px;min-height:20px;text-align:center;font:600 13px/1.4 system-ui,sans-serif;color:var(--mb-text-2,#4A5268);
  letter-spacing:.06em}
.mb-pad.off{opacity:.5;pointer-events:none}
@media (max-width:420px){.mb-pad-grid{grid-template-columns:repeat(3,56px);gap:16px}.mb-pad-node{width:56px;height:56px}}
.mb-pad .mb-pad-node{border-radius:50% !important;width:64px !important;height:64px !important;min-width:0 !important;box-shadow:none !important;
  background:var(--mb-surface,#fff) !important;border:2px solid var(--mb-border-strong,#CDD2DE) !important;color:var(--mb-text,#0F1424) !important}
.mb-pad .mb-pad-node.on{background:var(--p-line) !important;border-color:var(--p-line) !important;color:#fff !important;transform:scale(1.06)}
.mb-pad.err .mb-pad-node.on{background:var(--mb-bad,#E5484D) !important;border-color:var(--mb-bad,#E5484D) !important}
.mb-pad-host{background:transparent !important;border:0 !important;padding:0 !important}
.mb-pad .mb-pad-seq{background:transparent !important}
@media (max-width:420px){.mb-pad .mb-pad-node{width:56px !important;height:56px !important}}
.mb-sec-grp,.mb-sec-grp>.styler,.mb-sec-grp .block{background:transparent !important;box-shadow:none !important}
button.mb-lock-btn{display:none !important}
html[data-mb-lock="on"] button.mb-lock-btn{display:inline-flex !important}
"""

PAD_JS = r"""
(function(){
  if(window.mbPad) return;
  var ORDER=[7,8,9,4,5,6,1,2,3], MID={'1-3':2,'4-6':5,'7-9':8,'1-7':4,'2-8':5,'3-9':6,'1-9':5,'3-7':5}, reg={};
  function between(a,b){ return MID[Math.min(a,b)+'-'+Math.max(a,b)]; }
  function mount(host, o){
    if(host.__mbPad) return host.__mbPad;          // never mount twice (the scan() would otherwise replace the markup)
    o=o||{}; var min=o.min||4, seq=[], drag=false, ptr=null;
    host.classList.add('mb-pad'); host.setAttribute('tabindex','0'); host.setAttribute('role','group');
    host.setAttribute('aria-label','Pattern pad. Numbers are laid out like a numeric keypad. Type the digits 1 to 9 to enter a pattern.');
    host.innerHTML='<svg class="mb-pad-svg" aria-hidden="true"><polyline points=""/></svg><div class="mb-pad-grid"></div><div class="mb-pad-seq" aria-live="polite"></div>';
    var grid=host.querySelector('.mb-pad-grid'), line=host.querySelector('polyline'), out=host.querySelector('.mb-pad-seq'), nodes={};
    ORDER.forEach(function(n){ var b=document.createElement('button'); b.type='button'; b.className='mb-pad-node'; b.textContent=n;
      b.setAttribute('data-n',n); b.setAttribute('aria-label','Number '+n); grid.appendChild(b); nodes[n]=b; });
    function center(n){ var r=nodes[n].getBoundingClientRect(), h=host.getBoundingClientRect(); return [r.left-h.left+r.width/2, r.top-h.top+r.height/2]; }
    function draw(extra){
      var pts=seq.map(function(n){ return center(n).join(','); }); if(extra) pts.push(extra.join(','));
      line.setAttribute('points', pts.join(' '));
      ORDER.forEach(function(n){ nodes[n].classList.toggle('on', seq.indexOf(n)>=0); });
      out.textContent=seq.length?seq.join(' → '):(o.hint||'');
      if(o.onChange) o.onChange(seq.join(''));
    }
    function add(n, viaDrag){
      if(seq.indexOf(n)>=0) return false;
      if(viaDrag&&seq.length){ var m=between(seq[seq.length-1],n); if(m&&seq.indexOf(m)<0) seq.push(m); }
      seq.push(n); return true;
    }
    function hit(x,y){
      for(var i=0;i<ORDER.length;i++){ var r=nodes[ORDER[i]].getBoundingClientRect(), cx=r.left+r.width/2, cy=r.top+r.height/2;
        if(Math.hypot(x-cx,y-cy)<=r.width*0.44) return ORDER[i]; }
      return null;
    }
    host.addEventListener('pointerdown',function(e){
      var n=hit(e.clientX,e.clientY); if(n===null) return;
      host.classList.remove('err'); if(o.fresh!==false && seq.length && !drag && o.restartOnTouch){ seq=[]; }
      drag=true; ptr=e.pointerId; try{host.setPointerCapture(e.pointerId);}catch(x){}
      add(n,true); draw(); e.preventDefault();
    });
    host.addEventListener('pointermove',function(e){
      if(!drag||e.pointerId!==ptr) return;
      var n=hit(e.clientX,e.clientY); if(n!==null) add(n,true);
      var h=host.getBoundingClientRect(); draw([e.clientX-h.left,e.clientY-h.top]);
    });
    function up(e){
      if(!drag||(e&&e.pointerId!==ptr)) return; drag=false; draw();
      if(o.submitOnRelease&&o.onDone){
        if(seq.length>=min) o.onDone(seq.join(''));
        else if(seq.length){ host.classList.add('err'); out.textContent='Use at least '+min+' numbers'; setTimeout(function(){ if(!drag){ seq=[]; host.classList.remove('err'); draw(); } },700); }
      }
    }
    host.addEventListener('pointerup',up); host.addEventListener('pointercancel',up);
    host.addEventListener('click',function(e){            // keyboard (Enter/Space on a focused dot): e.detail===0
      var b=e.target.closest&&e.target.closest('.mb-pad-node'); if(b&&e.detail===0){ add(+b.getAttribute('data-n'),false); draw(); }
    });
    host.addEventListener('keydown',function(e){
      if(e.key>='1'&&e.key<='9'){ host.classList.remove('err'); add(+e.key,false); draw(); e.preventDefault(); }
      else if(e.key==='Backspace'){ seq.pop(); host.classList.remove('err'); draw(); e.preventDefault(); }
      else if(e.key==='Escape'){ seq=[]; host.classList.remove('err'); draw(); }
      else if(e.key==='Enter'&&o.onDone&&seq.length>=min){ o.onDone(seq.join('')); e.preventDefault(); }
    });
    var api={ get:function(){return seq.join('');}, clear:function(){seq=[];host.classList.remove('err');draw();},
      error:function(){host.classList.add('err');}, disable:function(v){host.classList.toggle('off',!!v);}, host:host, min:min };
    draw(); host.__mbPad=api; host.setAttribute('data-ready','1'); return api;
  }
  function scan(){
    var els=document.querySelectorAll('.mb-pad-host:not([data-ready])');
    for(var i=0;i<els.length;i++){ var h=els[i]; h.setAttribute('data-ready','1');
      reg[h.id||('pad'+i)]=mount(h,{min:4,hint:'Draw or type 4 to 9 different numbers'}); }
  }
  window.mbPad={ mount:mount, scan:scan, get:function(id){ var p=reg[id]; return (p&&document.body.contains(p.host))?p.get():''; },
    clear:function(id){ var p=reg[id]; if(p) p.clear(); } };
  if(window.MutationObserver){
    var t=0; new MutationObserver(function(){ clearTimeout(t); t=setTimeout(scan,60); })
      .observe(document.documentElement,{childList:true,subtree:true});
  }
  document.addEventListener('DOMContentLoaded',scan);
})();
"""

LOCK_JS = r"""
(function(){
  if(window.mbLock) return;
  var idleMs=0,last=Date.now(),timer=0;
  function base(){ try{ var r=(window.gradio_config&&window.gradio_config.root)||''; return r.replace(/\/$/,''); }catch(e){ return ''; } }
  function post(p){ return fetch(base()+p,{method:'POST',credentials:'same-origin',
    headers:{'Content-Type':'application/json','X-MB-Lock':'1'},body:'{}'}); }
  function lockNow(){ post('/mb-lock/logout').catch(function(){}).then(function(){ location.reload(); }); }
  function busy(){ return !!document.querySelector('.mb-prog-running'); }
  function tick(){ if(idleMs>0&&Date.now()-last>idleMs&&!busy()) lockNow(); }
  ['pointerdown','keydown','wheel','touchstart','mousemove'].forEach(function(ev){
    addEventListener(ev,function(){ last=Date.now(); },{passive:true,capture:true}); });
  document.addEventListener('visibilitychange',function(){ if(!document.hidden) tick(); });
  function refresh(){
    fetch(base()+'/mb-lock/status',{credentials:'same-origin'}).then(function(r){return r.json();}).then(function(s){
      var on=!!(s&&s.enabled&&s.authed); document.documentElement.toggleAttribute('data-mb-lock',false);
      if(on) document.documentElement.setAttribute('data-mb-lock','on'); else document.documentElement.removeAttribute('data-mb-lock');
      window.__mbLockMethod=s&&s.method; idleMs=on?(s.idle_minutes||0)*60000:0; last=Date.now();
      if(idleMs&&!timer) timer=setInterval(tick,10000);
    }).catch(function(){});
  }
  var KEYS={'Off':'off','Passcode':'passcode','Password':'password','Pattern':'pattern'}, IDLE=__IDLE__;
  function esc(t){ var d=document.createElement('div'); d.textContent=t; return d.innerHTML; }
  function note(ok,t){ return '<div class="mb-notice mb-notice-'+(ok?'ok':'bad')+'">'+esc(t)+'</div>'; }
  // Settings -> Security "Save": v = [method, code, code2, pw, pw2, pat, pat2, curText, curPat, idleLabel]
  // Returns the values for the form's output boxes: [message html, code, code2, pw, pw2, curText]
  function apply(v){
    var m=KEYS[v[0]]||'off', sec='', sec2='';
    if(m==='passcode'){ sec=v[1]; sec2=v[2]; } else if(m==='password'){ sec=v[3]; sec2=v[4]; } else if(m==='pattern'){ sec=v[5]; sec2=v[6]; }
    var cur=(window.__mbLockMethod==='pattern')?v[8]:v[7];
    return fetch(base()+'/mb-lock/configure',{method:'POST',credentials:'same-origin',
      headers:{'Content-Type':'application/json','X-MB-Lock':'1'},
      body:JSON.stringify({method:m,secret:sec||'',secret2:sec2||'',current:cur||'',idle:IDLE[v[9]]||0})})
    .then(function(r){ if(!r.ok) throw new Error('http '+r.status); return r.json(); })
    .then(function(j){ setTimeout(refresh,50); window.__mbLastOk=!!j.ok;
      if(!j.ok) return [note(false,j.message||'Not saved'),v[1],v[2],v[3],v[4],v[7]];   // keep what was typed
      return [note(true,j.message||'Done'),'','','','','']; })
    .catch(function(){ window.__mbLastOk=false; return [note(false,'Could not reach the app.'),v[1],v[2],v[3],v[4],v[7]]; });
  }
  window.mbLock={lockNow:lockNow,refresh:refresh,apply:apply};
  refresh();
  addEventListener('load',refresh);
})();
"""


def head_html() -> str:
    lock_js = LOCK_JS.replace('__IDLE__', json.dumps(IDLE_CHOICES))
    return f'<style id="mb-lock-css">{PAD_CSS}</style><script id="mb-lock-js">{PAD_JS}{lock_js}</script>'


_PAGE_CSS = """
:root{--mb-bg:#F4F5F8;--mb-surface:#fff;--mb-surface-2:#F3F4F8;--mb-border:#E3E6EE;--mb-border-strong:#CDD2DE;--mb-text:#0F1424;
--mb-text-2:#4A5268;--mb-text-3:#8A92A6;--mb-accent:#4F46E5;--mb-bad:#E5484D;--mb-ok:#12A150}
html.dark{--mb-bg:#0B0D13;--mb-surface:#12151D;--mb-surface-2:#181C26;--mb-border:#232837;--mb-border-strong:#343B4F;
--mb-text:#EEF0F6;--mb-text-2:#A3ACC2;--mb-text-3:#6B7389;--mb-accent:#6366F1}
*{box-sizing:border-box}html,body{height:100%;margin:0}
body{background:var(--mb-bg);color:var(--mb-text);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;display:flex;
align-items:center;justify-content:center;padding:16px}
.card{width:100%;max-width:380px;background:var(--mb-surface);border:1px solid var(--mb-border);border-radius:20px;padding:28px 24px;
box-shadow:0 18px 40px -12px rgba(15,20,36,.18);text-align:center}
.logo{width:46px;height:46px;border-radius:13px;margin:0 auto 12px;display:flex;align-items:center;justify-content:center;color:#fff;
background:linear-gradient(135deg,var(--mb-accent),color-mix(in srgb,var(--mb-accent) 60%,#fff))}
h1{font-size:19px;margin:0 0 4px}p.sub{margin:0 0 18px;color:var(--mb-text-3);font-size:13px}
input.secret{width:100%;height:46px;border-radius:12px;border:1px solid var(--mb-border-strong);background:var(--mb-surface-2);
color:var(--mb-text);font-size:16px;padding:0 14px;text-align:center;letter-spacing:.2em;outline:none}
input.secret.text{letter-spacing:normal}input.secret:focus{border-color:var(--mb-accent);box-shadow:0 0 0 3px color-mix(in srgb,var(--mb-accent) 25%,transparent)}
.dots{display:flex;gap:10px;justify-content:center;min-height:18px;margin:0 0 14px}
.dots i{width:13px;height:13px;border-radius:50%;background:var(--mb-border-strong)}.dots i.f{background:var(--mb-accent)}
.keys{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:0 auto 14px;max-width:270px}
.keys button{height:54px;border-radius:14px;border:1px solid var(--mb-border);background:var(--mb-surface-2);color:var(--mb-text);
font:650 20px system-ui,sans-serif;cursor:pointer}.keys button:hover{border-color:var(--mb-accent)}
.keys button:active{background:color-mix(in srgb,var(--mb-accent) 18%,var(--mb-surface-2))}
.go{width:100%;height:46px;border-radius:12px;border:0;background:var(--mb-accent);color:#fff;font:650 15px system-ui,sans-serif;
cursor:pointer;margin-top:12px}.go:disabled{opacity:.5;cursor:default}
.msg{min-height:20px;margin-top:10px;font-size:13px;color:var(--mb-bad)}.msg.ok{color:var(--mb-ok)}
.pad-wrap{display:flex;justify-content:center;margin-bottom:4px}
.show{background:none;border:0;color:var(--mb-text-3);font-size:12px;cursor:pointer;margin-top:6px}
.note{font-size:12px;color:var(--mb-text-3);margin-top:14px}
"""

_PAGE_JS = r"""
(function(){
  var S=__STATUS__, ROOT=__ROOT__, method=S.method, busy=false, secret='';
  try{ var st=JSON.parse(localStorage.getItem('mb-settings-v1')||'null');
    var dark=st&&st.theme==='Dark'||((!st||st.theme==='System')&&matchMedia('(prefers-color-scheme: dark)').matches);
    document.documentElement.classList.toggle('dark',!!dark);
    var A={Indigo:'#4F46E5',Violet:'#7C3AED',Blue:'#2563EB',Teal:'#0D9488',Emerald:'#059669',Rose:'#E11D48',Amber:'#D97706'};
    var c=st&&(st.accent==='Custom'?st.custom_accent:A[st.accent]); if(c&&/^#[0-9a-fA-F]{6}$/.test(c)) document.documentElement.style.setProperty('--mb-accent',c);
  }catch(e){}
  var $=function(id){return document.getElementById(id);}, msg=$('msg'), go=$('go'), cd=0;
  function say(t,ok){ msg.textContent=t||''; msg.className='msg'+(ok?' ok':''); }
  function countdown(n){
    clearInterval(cd); if(go) go.disabled=true;
    function t(){ if(n<=0){ clearInterval(cd); say(''); if(go) go.disabled=false; return; }
      say('Too many wrong tries. Try again in '+(n>=60?Math.ceil(n/60)+' min':n+' s')+'.'); n--; }
    t(); cd=setInterval(t,1000);
  }
  function submit(val){
    if(busy||!val) return; busy=true; if(go) go.disabled=true; say('');
    fetch(ROOT+'/mb-lock/verify',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json','X-MB-Lock':'1'},
      body:JSON.stringify({secret:val})}).then(function(r){ return r.json().then(function(j){ return [r.status,j]; }); })
    .then(function(a){
      busy=false;
      if(a[1].ok){ say('Unlocked',true); location.reload(); return; }
      reset(true); if(a[1].retry_after) countdown(a[1].retry_after); else { say('Wrong '+method+'. Try again.'); if(go) go.disabled=false; }
    }).catch(function(){ busy=false; if(go) go.disabled=false; say('Could not reach the app. Is it still running?'); });
  }
  var pad=null;
  function reset(fail){
    secret=''; var d=$('dots'); if(d) draw();
    var i=$('secret'); if(i){ i.value=''; i.focus(); }
    if(pad){ if(fail) pad.error(); setTimeout(function(){ pad.clear(); },fail?700:0); }
  }
  function draw(){ var d=$('dots'); if(!d) return; var h=''; for(var i=0;i<Math.max(4,secret.length);i++) h+='<i class="'+(i<secret.length?'f':'')+'"></i>'; d.innerHTML=h; }
  if(method==='passcode'){
    draw();
    document.querySelectorAll('.keys button').forEach(function(b){ b.addEventListener('click',function(){
      var k=b.getAttribute('data-k');
      if(k==='<') secret=secret.slice(0,-1); else if(k==='ok'){ submit(secret); return; } else if(secret.length<16) secret+=k; draw(); }); });
    addEventListener('keydown',function(e){
      if(e.key>='0'&&e.key<='9'&&secret.length<16){ secret+=e.key; draw(); }
      else if(e.key==='Backspace'){ secret=secret.slice(0,-1); draw(); }
      else if(e.key==='Enter') submit(secret); });
  } else if(method==='password'){
    var inp=$('secret'); inp.focus();
    inp.addEventListener('keydown',function(e){ if(e.key==='Enter') submit(inp.value); });
    go.addEventListener('click',function(){ submit(inp.value); });
    $('show').addEventListener('click',function(){ inp.type=inp.type==='password'?'text':'password'; inp.classList.toggle('text',inp.type==='text'); });
  } else if(method==='pattern'){
    pad=window.mbPad.mount($('pad'),{min:4,submitOnRelease:true,onDone:function(v){ submit(v); },restartOnTouch:true,
      hint:'Draw your pattern, or type its numbers'});
    $('pad').focus(); go.addEventListener('click',function(){ submit(pad.get()); });
  }
})();
"""


def lock_page_html(status: dict, root: str = '') -> str:
    method = status.get('method')
    sub = {'passcode': 'Enter your passcode to continue.', 'password': 'Enter your password to continue.',
           'pattern': 'Draw your pattern on the numbered pad, or type its numbers.'}.get(method, '')
    if method == DAMAGED:
        body = ('<p class="sub">The lock settings file is damaged, so the app stays locked.</p>'
                '<p class="note">On the computer or notebook running Model Breeder, run<br><b>python app.py --reset-lock</b><br>'
                'then start the app again and set up the lock anew.</p>')
        js = ''
    else:
        if method == 'passcode':
            keys = ''.join(f'<button type="button" data-k="{k}">{k}</button>' for k in '123456789') + \
                   '<button type="button" data-k="&lt;" aria-label="Delete">⌫</button><button type="button" data-k="0">0</button>' \
                   '<button type="button" data-k="ok" aria-label="Unlock">✓</button>'
            ui = f'<div class="dots" id="dots"></div><div class="keys">{keys}</div>'
        elif method == 'password':
            ui = ('<input class="secret" id="secret" type="password" autocomplete="current-password" aria-label="Password" '
                  'placeholder="Password" maxlength="128"><button class="show" id="show" type="button">Show / hide</button>'
                  '<button class="go" id="go" type="button">Unlock</button>')
        else:
            ui = '<div class="pad-wrap"><div class="mb-pad-host" id="pad"></div></div><button class="go" id="go" type="button">Unlock</button>'
        body = f'<p class="sub">{sub}</p>{ui}<div class="msg" id="msg" role="alert"></div>'
        js = (f'<script>{PAD_JS}</script><script>' +
              _PAGE_JS.replace('__STATUS__', json.dumps({'method': method})).replace('__ROOT__', json.dumps(root)) + '</script>')
    logo = ('<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="1.8" '
            'stroke-linecap="round"><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>')
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="robots" content="noindex"><title>Model Breeder — locked</title>'
            f'<style>{_PAGE_CSS}{PAD_CSS}</style></head><body><main class="card"><div class="logo" aria-hidden="true">{logo}</div>'
            f'<h1>Model Breeder is locked</h1>{body}</main>{js}{i18n.lock_script()}<script>document.addEventListener("contextmenu",function(e){{e.preventDefault();}},true);</script></body></html>')
