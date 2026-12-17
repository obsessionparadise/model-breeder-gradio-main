"""In-app updater: download -> verify -> back up -> install -> (libraries) -> restart. Everything it reports is measured.

Nothing here is simulated: the progress bar is bytes actually received, files actually written, pip output actually printed.

Safety rules (each one is covered by tests/test_updater.py):
* only a zip from the project's GitHub release (updates.py picks the URL on the *server*; the browser never supplies one);
* the zip is CRC-checked, refused if any entry would land outside the app folder (zip-slip), is a link, or is absurdly large,
  must contain the app's key files, and every ``.py`` file in it must compile before a single file is replaced;
* your data (``model_breeder_data``), virtual environment, lock settings and ``webui-user.*`` are never touched;
* every file that is replaced is first copied to ``.update/backup-*``; if anything fails mid-install, all of them are put back;
* the old version keeps running until you press Restart.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import zlib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

import dialogs
import updates

STEPS = ['download', 'verify', 'backup', 'install', 'deps', 'restart']
WEIGHTS = {'download': 50, 'verify': 12, 'backup': 6, 'install': 22, 'deps': 10}   # share of the overall bar
MAX_ZIP_BYTES = 600 * 1024 * 1024
MAX_UNPACKED_BYTES = 2 * 1024 ** 3
MAX_FILES = 5000
REQUIRED = ('app.py', 'requirements.txt', 'dialogs.py', 'updates.py')
# Never overwritten, never created (relative to the app folder, POSIX style).
SKIP_PREFIXES = ('model_breeder_data/', 'venv/', '.venv/', '.git/', '.github/', '.update/', 'docs/screenshots/', '__pycache__/')
SKIP_NAMES = {'security.json', 'ui_settings.json'}
KEEP_IF_EXISTS = {'webui-user.bat', 'webui-user.sh'}          # the user's own launch settings
_START_CWD = os.getcwd()      # captured at import, before anything can change directory
CHUNK = 256 * 1024
DL_CHUNK = 64 * 1024          # small reads keep the progress bar smooth on slow links


class UpdateError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class Cancelled(Exception):
    pass


def human_bytes(n: float) -> str:
    n = float(n or 0)
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024 or unit == 'GB':
            return f'{n:.0f} {unit}' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1024
    return f'{n:.1f} GB'


def read_version(source: str) -> Optional[str]:
    m = re.search(r'''^APP_VERSION\s*=\s*['"]([^'"]+)['"]''', source, re.M)
    return m.group(1) if m else None


def is_skipped(rel: str) -> bool:
    """True for paths the updater must never write (user data, environments, caches)."""
    rel = rel.strip('/')
    parts = rel.split('/')
    return (any(rel.startswith(p) for p in SKIP_PREFIXES) or '__pycache__' in parts
            or parts[-1] in SKIP_NAMES or rel.endswith(('.pyc', '.pyo')))


class _NoDowngradeRedirect(urllib.request.HTTPRedirectHandler):
    """Release downloads redirect from github.com to GitHub's CDN. Follow that, but never to plain http."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith('https://'):
            raise urllib.error.URLError('refusing a non-https redirect')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Updater:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.work = self.root / '.update'
        self.busy_fn: Callable[[], bool] = lambda: False
        self.exit_fn: Callable[[], None] = lambda: None
        self.opener = urllib.request.build_opener(_NoDowngradeRedirect)
        self.pip_cmd = [sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt', '--disable-pip-version-check']
        self.in_colab = False
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: list = []
        self.reset()

    # ───────────── state (what the browser polls) ─────────────
    def reset(self):
        self.s = {'running': False, 'phase': 'idle', 'steps': [{'id': i, 'status': 'pending', 'detail': ''} for i in STEPS],
                  'percent': 0.0, 'bytes': {'done': 0, 'total': 0, 'speed': 0.0, 'eta': None},
                  'files': {'done': 0, 'total': 0}, 'current': '', 'log': [], 'error': None, 'can_cancel': False,
                  'restart': None, 'from': dialogs.APP_VERSION, 'to': '', 'started': 0.0, 'deps_needed': None,
                  'version': dialogs.APP_VERSION, 'pid': os.getpid(), 'tag': ''}
        self._frac = {k: 0.0 for k in WEIGHTS}
        self._samples = []
        self._cancel.clear()

    def snapshot(self) -> dict:
        with self._lock:
            out = json.loads(json.dumps(self.s))
        out['elapsed'] = round(time.time() - out['started'], 1) if out['started'] else 0
        return out

    def _log(self, line: str):
        with self._lock:
            self.s['log'].append(f'{time.strftime("%H:%M:%S")}  {line}')
            del self.s['log'][:-250]

    def _step(self, sid: str, status: str, detail: str = ''):
        with self._lock:
            for st in self.s['steps']:
                if st['id'] == sid:
                    st['status'] = status
                    if detail or status in ('running', 'done', 'skipped'):
                        st['detail'] = detail
            if status == 'running':
                self.s['phase'] = sid
            if status in ('done', 'skipped') and sid in self._frac:
                self._frac[sid] = 1.0
            self._recompute()

    def _progress(self, sid: str, frac: float):
        with self._lock:
            self._frac[sid] = max(0.0, min(1.0, frac))
            self._recompute()

    def _recompute(self):
        w = dict(WEIGHTS)
        if self.s['deps_needed'] is False:
            w['deps'] = 0
        total = sum(w.values())
        self.s['percent'] = round(100.0 * sum(w[k] * self._frac[k] for k in w) / total, 1)

    def _fail(self, code: str, message: str):
        with self._lock:
            self.s['error'] = {'code': code, 'message': message}
            self.s['phase'] = 'error'
            self.s['running'] = False
            self.s['can_cancel'] = False
            for st in self.s['steps']:
                if st['status'] == 'running':
                    st['status'] = 'error'
        self._log('FAILED: ' + message)

    # ───────────── control ─────────────
    def start(self) -> dict:
        with self._lock:
            if self.s['running']:
                return {'ok': False, 'code': 'running'}
            if self.s['phase'] in ('ready', 'restarting'):
                return {'ok': False, 'code': 'ready'}
        if self.busy_fn():
            return {'ok': False, 'code': 'busy'}
        self.reset()
        with self._lock:
            self.s.update(running=True, started=time.time(), phase='download')
        self._thread = threading.Thread(target=self._run, name='mb-updater', daemon=True)
        self._thread.start()
        return {'ok': True}

    def cancel(self) -> bool:
        with self._lock:
            ok = bool(self.s['running'] and self.s['can_cancel'])
        if ok:
            self._cancel.set()
        return ok

    def _check_cancel(self):
        if self._cancel.is_set():
            raise Cancelled()

    # ───────────── the job ─────────────
    def _run(self):
        backup_dir: Optional[Path] = None
        replaced: list = []
        created: list = []
        try:
            info = updates.check(use_cache=False)
            if info.get('status') != 'update' or not info.get('download'):
                raise UpdateError('no_update', 'No newer release is available right now.')
            with self._lock:
                self.s['to'], self.s['tag'] = info['latest'], info.get('tag') or info['latest']
            self._log(f'Update found: v{info["latest"]} (you have v{dialogs.APP_VERSION})')
            zpath = self._download(info['download'])
            members, new_version, new_reqs = self._verify(zpath)
            backup_dir, old_reqs = self._backup(members)
            self._install(zpath, members, backup_dir, replaced, created)
            self._deps(old_reqs, new_reqs, backup_dir, replaced, created)
            self._prune_backups()
            try:
                zpath.unlink()
            except OSError:
                pass
            with self._lock:
                self.s['restart'] = 'manual' if self.in_colab else 'ready'
                self.s['phase'] = 'ready'
                self.s['running'] = False
                self.s['percent'] = 100.0
                self.s['can_cancel'] = False
            self._step('restart', 'pending', 'Ready — press Restart to finish')
            self._log(f'Update to v{new_version or info["latest"]} installed. Restart to finish.')
        except Cancelled:
            self._rollback(replaced, created, backup_dir)
            with self._lock:
                self.s.update(phase='cancelled', running=False, can_cancel=False)
                for st in self.s['steps']:
                    if st['status'] == 'running':
                        st['status'] = 'pending'
            self._log('Cancelled. Nothing was changed.')
        except UpdateError as e:
            self._rollback(replaced, created, backup_dir)
            self._fail(e.code, e.message)
        except Exception as e:                                 # never leave the screen spinning
            self._rollback(replaced, created, backup_dir)
            self._fail('unexpected', f'{type(e).__name__}: {e}')

    # 1 ─ download
    def _download(self, url: str) -> Path:
        self.work.mkdir(parents=True, exist_ok=True)
        dest = self.work / 'download.zip'
        part = self.work / 'download.zip.part'
        self._step('download', 'running', 'Connecting…')
        with self._lock:
            self.s['can_cancel'] = True
        req = urllib.request.Request(url, headers={'User-Agent': 'ModelBreeder-updater', 'Accept': 'application/octet-stream'})
        try:
            resp = self.opener.open(req, timeout=20)
        except Exception as e:
            raise UpdateError('network', f'Could not download the update: {e}')
        total = int(resp.headers.get('Content-Length') or 0)
        if total > MAX_ZIP_BYTES:
            raise UpdateError('too_big', 'The update file is unexpectedly large; refusing to download it.')
        with self._lock:
            self.s['bytes'].update(done=0, total=total, speed=0.0, eta=None)
        self._log(f'Downloading {human_bytes(total) if total else "(size unknown)"}')
        done, t0 = 0, time.time()
        self._samples = [(t0, 0)]
        try:
            with open(part, 'wb') as f:
                while True:
                    self._check_cancel()
                    try:
                        chunk = resp.read(DL_CHUNK)
                    except Exception as e:
                        raise UpdateError('network', f'The download was interrupted: {e}')
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if done > MAX_ZIP_BYTES:
                        raise UpdateError('too_big', 'The update file is unexpectedly large; stopped.')
                    now = time.time()
                    self._samples.append((now, done))
                    self._samples = [x for x in self._samples if now - x[0] <= 3.0] or [(now, done)]
                    span = self._samples[-1][0] - self._samples[0][0]
                    speed = (self._samples[-1][1] - self._samples[0][1]) / span if span > 0.2 else 0.0
                    eta = ((total - done) / speed) if (total and speed > 0) else None
                    with self._lock:
                        self.s['bytes'].update(done=done, total=total, speed=speed, eta=eta)
                    self._progress('download', (done / total) if total else 0.0)
                    self._step_detail('download', f'{human_bytes(done)}' + (f' / {human_bytes(total)}' if total else ''))
        except BaseException:
            try:
                part.unlink()
            except OSError:
                pass
            raise
        finally:
            try:
                resp.close()
            except Exception:
                pass
        if total and done != total:
            try:
                part.unlink()
            except OSError:
                pass
            raise UpdateError('network', f'Download incomplete ({human_bytes(done)} of {human_bytes(total)}). Try again.')
        os.replace(part, dest)
        with self._lock:
            self.s['bytes'].update(done=done, total=done or total, speed=0.0, eta=0)
            self.s['can_cancel'] = False
        self._step('download', 'done', human_bytes(done))
        self._log(f'Downloaded {human_bytes(done)} in {time.time() - t0:.1f} s')
        return dest

    def _step_detail(self, sid: str, detail: str):
        with self._lock:
            for st in self.s['steps']:
                if st['id'] == sid:
                    st['detail'] = detail

    # 2 ─ verify
    def _verify(self, zpath: Path):
        self._step('verify', 'running', 'Opening the archive…')
        with self._lock:
            self.s['can_cancel'] = True
        if not zipfile.is_zipfile(zpath):
            raise UpdateError('bad_zip', 'The downloaded file is not a valid zip archive.')
        try:
            return self._verify_zip(zpath)
        except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError) as e:
            raise UpdateError('bad_zip', f'The downloaded archive is damaged ({e}). Nothing was changed.')

    def _verify_zip(self, zpath: Path):
        with zipfile.ZipFile(zpath) as z:
            infos = list(z.infolist())
            if len(infos) > MAX_FILES:
                raise UpdateError('bad_zip', 'The archive has too many files.')
            if sum(i.file_size for i in infos) > MAX_UNPACKED_BYTES:
                raise UpdateError('bad_zip', 'The archive would unpack to an unreasonable size.')
            names = [i.filename for i in infos if not i.is_dir()]
            prefix = self._root_prefix(names)
            members = []
            for i in infos:
                if i.is_dir():
                    continue
                name = i.filename
                if not name.startswith(prefix):
                    continue
                rel = name[len(prefix):]
                self._safe_rel(rel, i)
                if rel and not is_skipped(rel):
                    members.append((i, rel))
            if not members:
                raise UpdateError('bad_zip', 'The archive contains no application files.')
            have = {r for _, r in members}
            for need in REQUIRED:
                if need not in have:
                    raise UpdateError('bad_zip', f'The archive is not a Model Breeder release (missing {need}).')
            self._log(f'Archive OK: {len(members)} files to install')
            bad = None
            total = sum(i.file_size for i, _ in members) or 1
            seen = 0
            new_version, new_reqs = None, b''
            for n, (info, rel) in enumerate(members, 1):
                self._check_cancel()
                data = bytearray() if (rel.endswith('.py') or rel == 'requirements.txt') else None
                with z.open(info) as fh:                       # reading the whole member verifies its CRC-32
                    while True:
                        block = fh.read(CHUNK)
                        if not block:
                            break
                        seen += len(block)
                        if data is not None:
                            data += block
                        self._progress('verify', seen / total)
                if data is not None and rel.endswith('.py'):
                    try:
                        compile(bytes(data), rel, 'exec')
                    except (SyntaxError, ValueError) as e:
                        bad = f'{rel}: {e}'
                        break
                    if rel == 'dialogs.py':
                        new_version = read_version(bytes(data).decode('utf-8', 'replace'))
                if rel == 'requirements.txt':
                    new_reqs = bytes(data or b'')
                with self._lock:
                    self.s['files'].update(done=n, total=len(members))
                    self.s['current'] = rel
                self._step_detail('verify', f'{n} / {len(members)}')
            if bad:
                raise UpdateError('bad_code', f'The update contains a file that does not compile ({bad}). Nothing was changed.')
        with self._lock:
            self.s['can_cancel'] = False
        self._step('verify', 'done', f'{len(members)} files')
        self._log('Every file passed its checksum and compiles')
        return members, new_version, new_reqs

    @staticmethod
    def _root_prefix(names: list) -> str:
        if 'app.py' in names:
            return ''
        tops = {n.split('/', 1)[0] for n in names if '/' in n}
        for top in sorted(tops):
            if f'{top}/app.py' in names:
                return top + '/'
        raise UpdateError('bad_zip', 'The archive is not a Model Breeder release (no app.py found).')

    def _safe_rel(self, rel: str, info: zipfile.ZipInfo):
        p = PurePosixPath(rel)
        if rel.startswith(('/', '\\')) or '\\' in rel or p.is_absolute() or '..' in p.parts or (len(rel) > 1 and rel[1] == ':'):
            raise UpdateError('unsafe', f'The archive contains an unsafe path ({rel!r}). Nothing was changed.')
        mode = (info.external_attr >> 16) & 0xFFFF
        if stat.S_ISLNK(mode):
            raise UpdateError('unsafe', f'The archive contains a link ({rel!r}). Nothing was changed.')
        target = (self.root / rel).resolve()
        if self.root != target and self.root not in target.parents:
            raise UpdateError('unsafe', f'The archive would write outside the app folder ({rel!r}).')

    # 3 ─ back up
    def _backup(self, members):
        self._step('backup', 'running', '')
        stamp = time.strftime('%Y%m%d-%H%M%S')
        bdir = self.work / f'backup-v{dialogs.APP_VERSION}-{stamp}'
        old_reqs = b''
        todo = [(self.root / rel, rel) for _, rel in members if (self.root / rel).is_file()]
        for n, (src, rel) in enumerate(todo, 1):
            dst = bdir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            if rel == 'requirements.txt':
                old_reqs = src.read_bytes()
            self._progress('backup', n / max(1, len(todo)))
            with self._lock:
                self.s['current'] = rel
            self._step_detail('backup', f'{n} / {len(todo)}')
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / '_manifest.json').write_text(json.dumps({'version': dialogs.APP_VERSION, 'files': [r for _, r in todo]}), encoding='utf-8')
        self._step('backup', 'done', f'{len(todo)} files')
        self._log(f'Backed up {len(todo)} files to {bdir.relative_to(self.root)}')
        return bdir, old_reqs

    # 4 ─ install
    def _install(self, zpath: Path, members, backup_dir: Path, replaced: list, created: list):
        self._step('install', 'running', '')
        todo = [(i, r) for i, r in members if not (r in KEEP_IF_EXISTS and (self.root / r).exists())]
        with self._lock:
            self.s['files'].update(done=0, total=len(todo))
        with zipfile.ZipFile(zpath) as z:
            for n, (info, rel) in enumerate(todo, 1):
                target = self.root / rel
                existed = target.is_file()
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + '.mbnew')
                try:
                    with z.open(info) as src, open(tmp, 'wb') as out:
                        shutil.copyfileobj(src, out, CHUNK)
                    if rel.endswith(('.sh',)) or (info.external_attr >> 16) & 0o111:
                        try:
                            os.chmod(tmp, 0o755)
                        except OSError:
                            pass
                    (replaced if existed else created).append(rel)
                    os.replace(tmp, target)
                except OSError as e:
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    raise UpdateError('write_failed', f'Could not write {rel}: {e}. Your previous version was restored.')
                self._progress('install', n / max(1, len(todo)))
                with self._lock:
                    self.s['files'].update(done=n, total=len(todo))
                    self.s['current'] = rel
                self._step_detail('install', f'{n} / {len(todo)}')
        self._step('install', 'done', f'{len(todo)} files')
        self._log(f'Installed {len(todo)} files ({len(replaced)} replaced, {len(created)} new)')

    # 5 ─ libraries (only when requirements.txt changed)
    def _deps(self, old_reqs: bytes, new_reqs: bytes, backup_dir, replaced, created):
        need = bool(new_reqs) and hashlib.sha256(_norm(old_reqs)).digest() != hashlib.sha256(_norm(new_reqs)).digest()
        with self._lock:
            self.s['deps_needed'] = need
            self._recompute()
        if not need:
            self._step('deps', 'skipped', 'requirements unchanged')
            self._log('Libraries: requirements.txt unchanged, nothing to install')
            return
        self._step('deps', 'running', 'pip install -r requirements.txt')
        self._log('requirements.txt changed → installing libraries (this can take a few minutes)')
        try:
            proc = subprocess.Popen(self.pip_cmd, cwd=str(self.root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors='replace', bufsize=1)
        except OSError as e:
            raise UpdateError('pip_failed', f'Could not start pip: {e}. Your previous version was restored.')
        tail, n = [], 0
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            n += 1
            tail.append(line)
            del tail[:-8]
            self._log('pip: ' + line[:200])
            m = re.match(r'(Collecting|Downloading|Installing collected packages|Successfully installed|Requirement already satisfied:?)\s*(.*)', line)
            if m:
                self._step_detail('deps', (m.group(1) + ' ' + m.group(2))[:70])
            self._progress('deps', min(0.9, n / 60.0))
        proc.stdout.close()
        rc = proc.wait()
        if rc != 0:
            raise UpdateError('pip_failed', 'Installing the libraries failed (pip exit code %d): %s. Your previous version was restored.'
                              % (rc, ' | '.join(tail[-3:])[:300]))
        self._step('deps', 'done', 'libraries up to date')

    # rollback / housekeeping
    def _rollback(self, replaced: list, created: list, backup_dir: Optional[Path]):
        if not (replaced or created):
            return
        self._log('Restoring the previous version…')
        for rel in created:
            try:
                (self.root / rel).unlink()
            except OSError:
                pass
        for rel in replaced:
            if backup_dir is None:
                continue
            src = backup_dir / rel
            try:
                if src.is_file():
                    os.replace(shutil.copy2(src, (self.root / rel).with_name((self.root / rel).name + '.mbold')), self.root / rel)
            except OSError as e:
                self._log(f'Could not restore {rel}: {e} (a copy is in {backup_dir})')
        self._log('Previous version restored.')

    def _prune_backups(self, keep: int = 2):
        try:
            dirs = sorted([d for d in self.work.glob('backup-*') if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
            for d in dirs[keep:]:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass

    # 6 ─ restart (user pressed the button)
    def restart(self) -> dict:
        with self._lock:
            if self.s['phase'] != 'ready' or self.s['restart'] != 'ready':
                return {'ok': False, 'code': 'not_ready'}
            self.s['phase'] = 'restarting'
        self._step('restart', 'running', 'Starting the new version…')
        with self._lock:
            self.s['phase'] = 'restarting'
        self._log('Restarting')
        try:
            spawn_replacement(os.getpid(), restart_command(), _START_CWD if os.path.isdir(_START_CWD) else str(self.root))
        except Exception as e:
            self._fail('restart_failed', f'Could not start the new version automatically ({e}). Close this window and start Model Breeder again.')
            return {'ok': False, 'code': 'restart_failed'}
        threading.Timer(1.2, self.exit_fn).start()
        return {'ok': True}


def _norm(b: bytes) -> bytes:
    return b'\n'.join(line.strip() for line in b.replace(b'\r\n', b'\n').split(b'\n') if line.strip() and not line.strip().startswith(b'#'))


_HELPER = r'''
import os, subprocess, sys, time, json
pid, argv, cwd = int(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
def alive(p):
    try:
        import psutil
        return psutil.pid_exists(p)
    except Exception:
        try:
            os.kill(p, 0); return True
        except OSError:
            return False
end = time.time() + 45
while alive(pid) and time.time() < end:
    time.sleep(0.3)
time.sleep(0.8)
kw = {'cwd': cwd}
if os.name == 'nt':
    kw['creationflags'] = 0x00000010   # CREATE_NEW_CONSOLE: a fresh window with the log, as webui.bat gave you
else:
    kw['start_new_session'] = True
subprocess.Popen(argv, **kw)
'''


def restart_command() -> list:
    """The command that started this process, with the script path made absolute (a relative one would break after a chdir)."""
    argv0 = sys.argv[0] if sys.argv and sys.argv[0] else 'app.py'
    if not os.path.isabs(argv0):
        argv0 = os.path.abspath(os.path.join(_START_CWD, argv0))
    return [sys.executable, argv0] + list(sys.argv[1:])


def spawn_replacement(old_pid: int, argv: list, cwd: str):
    """Start a tiny detached helper that waits for this process to end (so the port is free) and then starts the app again."""
    kw = {'cwd': cwd}
    if os.name == 'nt':
        kw['creationflags'] = 0x00000008 | 0x00000200     # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kw['start_new_session'] = True
    subprocess.Popen([sys.executable, '-c', _HELPER, str(old_pid), json.dumps(argv), cwd],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)


# ───────────── ASGI routes ─────────────

class UpdaterRoutes:
    """GET /mb-update/progress, POST /mb-update/start | cancel | restart. Installed after the lock, so a locked app never answers.

    POSTs need ``X-MB-Update: 1`` and a JSON content type (a web page on another site cannot send both without a CORS
    pre-flight, which is never allowed) and are refused from other machines unless the same rule as Quit allows it."""

    def __init__(self, app, updater: 'Updater', allowed: Callable[[Optional[str]], tuple] = lambda host: (True, '')):
        self.app, self.u, self.allowed = app, updater, allowed

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        root = scope.get('root_path', '') or ''
        path = scope.get('path', '')
        if root and path.startswith(root):
            path = path[len(root):]
        if not path.startswith('/mb-update/') or path == '/mb-update/check':
            return await self.app(scope, receive, send)
        method = scope['method']
        if path == '/mb-update/progress' and method == 'GET':
            return await _send_json(send, 200, self.u.snapshot())
        if path in ('/mb-update/start', '/mb-update/cancel', '/mb-update/restart') and method == 'POST':
            hdrs = {k.decode('latin-1').lower(): v.decode('latin-1') for k, v in scope.get('headers', [])}
            if hdrs.get('x-mb-update') != '1' or 'application/json' not in hdrs.get('content-type', ''):
                return await _send_json(send, 400, {'ok': False, 'code': 'bad_request'})
            ok, why = self.allowed((scope.get('client') or (None, 0))[0])
            if not ok:
                return await _send_json(send, 403, {'ok': False, 'code': 'forbidden', 'message': why})
            if path == '/mb-update/start':
                res = await asyncio.to_thread(self.u.start)
            elif path == '/mb-update/cancel':
                res = {'ok': self.u.cancel()}
            else:
                res = await asyncio.to_thread(self.u.restart)
            return await _send_json(send, 200, res)
        return await _send_json(send, 404, {'detail': 'not found'})


async def _send_json(send, status: int, obj):
    body = json.dumps(obj).encode('utf-8')
    await send({'type': 'http.response.start', 'status': status,
                'headers': [(b'content-type', b'application/json; charset=utf-8'), (b'cache-control', b'no-store'),
                            (b'x-content-type-options', b'nosniff')]})
    await send({'type': 'http.response.body', 'body': body})


UPDATER: Optional[Updater] = None


def configure(root, busy: Callable[[], bool], exit_fn: Callable[[], None], in_colab: bool = False) -> Updater:
    global UPDATER
    UPDATER = Updater(Path(root))
    UPDATER.busy_fn, UPDATER.exit_fn, UPDATER.in_colab = busy, exit_fn, in_colab
    return UPDATER


# ───────────── the full-screen "Updating" window (browser side) ─────────────
UPDATER_CSS = r"""
.mb-upd-screen { position: fixed; inset: 0; z-index: 100000; display: grid; place-items: center; padding: 16px;
  background: color-mix(in srgb, var(--mb-bg, #F4F5F8) 82%, transparent); -webkit-backdrop-filter: blur(10px) saturate(1.1); backdrop-filter: blur(10px) saturate(1.1);
  animation: mbUpdFade .25s ease both; }
.mb-upd-screen.closing { animation: mbUpdFade .2s ease reverse both; }
@keyframes mbUpdFade { from { opacity: 0; } to { opacity: 1; } }
@keyframes mbUpdPop { from { opacity: 0; transform: translateY(14px) scale(.97); } to { opacity: 1; transform: none; } }
@keyframes mbUpdSpin { to { transform: rotate(360deg); } }
@keyframes mbUpdShine { from { background-position: 200% 0; } to { background-position: -200% 0; } }
@keyframes mbUpdTick { 0% { transform: scale(.4); opacity: 0; } 70% { transform: scale(1.15); } 100% { transform: scale(1); opacity: 1; } }
.mb-upd-card { width: min(560px, 100%); max-height: calc(100vh - 32px); overflow: auto; border-radius: 22px; padding: 24px 26px 20px;
  background: var(--mb-surface, #fff); border: 1px solid var(--mb-border, #E3E6EE); color: var(--mb-text, #0F1424);
  box-shadow: 0 30px 80px -24px rgba(0,0,0,.55), 0 0 0 1px color-mix(in srgb, var(--mb-accent, #4F46E5) 10%, transparent);
  animation: mbUpdPop .32s cubic-bezier(.22,1,.36,1) both; }
.mb-upd-head { display: flex; align-items: center; gap: 14px; margin-bottom: 14px; }
.mb-upd-logo { width: 46px; height: 46px; border-radius: 14px; display: grid; place-items: center; color: #fff; flex: none;
  background: linear-gradient(135deg, var(--mb-accent-2, #8B7BFF), var(--mb-accent, #4F46E5)); box-shadow: 0 8px 22px -8px var(--mb-accent, #4F46E5); }
.mb-upd-title { font-size: 19px; font-weight: 750; letter-spacing: -.02em; line-height: 1.2; margin: 0; }
.mb-upd-ver { display: flex; gap: 6px; align-items: center; margin-top: 5px; font-size: 12px; color: var(--mb-text-3, #6B7287); flex-wrap: wrap; }
.mb-upd-ver b { font-weight: 650; padding: 2px 9px; border-radius: 999px; background: var(--mb-accent-soft, #EEF0FF); color: var(--mb-accent-text, #3730A3); }
.mb-upd-headline { font-size: 14px; font-weight: 650; margin: 4px 0 10px; min-height: 20px; }
.mb-upd-headline.ok { color: var(--mb-ok, #12A150); } .mb-upd-headline.bad { color: var(--mb-bad, #E5484D); }
.mb-upd-bar { position: relative; height: 12px; border-radius: 999px; overflow: hidden; background: var(--mb-surface-3, #E9EBF1); }
.mb-upd-bar > i { position: absolute; inset: 0 auto 0 0; width: 0%; border-radius: inherit; transition: width .35s cubic-bezier(.22,1,.36,1);
  background: linear-gradient(90deg, var(--mb-accent, #4F46E5), var(--mb-accent-2, #8B7BFF), var(--mb-accent, #4F46E5)); background-size: 200% 100%; }
.mb-upd-bar.live > i { animation: mbUpdShine 1.8s linear infinite; }
.mb-upd-bar.bad > i { background: var(--mb-bad, #E5484D); animation: none; }
.mb-upd-bar.ok > i { background: var(--mb-ok, #12A150); animation: none; }
.mb-upd-pct { display: flex; justify-content: space-between; gap: 10px; font-size: 12.5px; color: var(--mb-text-3, #6B7287); margin: 7px 0 12px; font-variant-numeric: tabular-nums; flex-wrap: wrap; }
.mb-upd-pct strong { color: var(--mb-text, #0F1424); font-size: 13px; }
.mb-upd-steps { list-style: none; margin: 4px 0 12px; padding: 0; display: grid; gap: 2px; }
.mb-upd-steps li { display: grid; grid-template-columns: 24px 1fr auto; align-items: center; gap: 10px; padding: 7px 4px; font-size: 13.5px; border-radius: 10px; transition: background .2s, opacity .2s; }
.mb-upd-steps li.running { background: var(--mb-accent-soft, #EEF0FF); }
.mb-upd-steps li.pending { opacity: .55; }
.mb-upd-steps .d { font-size: 12px; color: var(--mb-text-3, #6B7287); font-variant-numeric: tabular-nums; text-align: right; max-width: 230px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mb-upd-ic { width: 20px; height: 20px; border-radius: 50%; display: grid; place-items: center; font-size: 11px; font-weight: 800; box-sizing: border-box; }
.mb-upd-steps li.pending .mb-upd-ic { border: 2px solid var(--mb-border-strong, #CDD2DE); }
.mb-upd-steps li.running .mb-upd-ic { border: 2.5px solid color-mix(in srgb, var(--mb-accent, #4F46E5) 25%, transparent); border-top-color: var(--mb-accent, #4F46E5); animation: mbUpdSpin .8s linear infinite; }
.mb-upd-steps li.done .mb-upd-ic { background: var(--mb-accent, #4F46E5); color: #fff; animation: mbUpdTick .3s ease both; }
.mb-upd-steps li.skipped .mb-upd-ic { background: var(--mb-surface-3, #E9EBF1); color: var(--mb-text-3, #6B7287); }
.mb-upd-steps li.error .mb-upd-ic { background: var(--mb-bad, #E5484D); color: #fff; }
.mb-upd-log { margin: 6px 0 0; padding: 10px 12px; border-radius: 12px; border: 1px solid var(--mb-border, #E3E6EE); background: var(--mb-surface-2, #F6F7FA);
  font: 11.5px/1.5 var(--font-mono, ui-monospace, Consolas, monospace); color: var(--mb-text-2, #3A4157); height: 150px; overflow: auto; white-space: pre-wrap; word-break: break-all; }
.mb-upd-link { background: none; border: 0; padding: 4px 0; font: inherit; font-size: 12.5px; color: var(--mb-accent-text, #3730A3); cursor: pointer; text-decoration: underline; text-underline-offset: 3px; }
.mb-upd-err { margin: 8px 0 0; padding: 10px 12px; border-radius: 12px; font-size: 12.5px; line-height: 1.5; word-break: break-word;
  background: var(--mb-bad-soft, #FDECEC); color: var(--mb-bad-text, #A8242A); }
.mb-upd-foot { display: flex; justify-content: flex-end; gap: 10px; margin-top: 14px; flex-wrap: wrap; }
.mb-upd-note { font-size: 12px; color: var(--mb-text-3, #6B7287); margin-top: 10px; text-align: center; }
@media (max-width: 520px) { .mb-upd-card { padding: 18px 16px; } .mb-upd-steps .d { max-width: 120px; } }
"""

UPDATER_JS = r"""
(function(){
  if(window.mbUpdater) return;
  var U=null, timer=null, oldPid=null, fromV='', showLog=false, restarting=0, tRestart=0, lastLog=0;
  function base(){ try{ return ((window.gradio_config&&window.gradio_config.root)||'').replace(/\/$/,''); }catch(e){ return ''; } }
  function esc(s){ return String(s==null?'':s).replace(/[&<>"']/g,function(c){ return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }
  function fmtB(n){ n=+n||0; var u=['B','KB','MB','GB'],i=0; while(n>=1024&&i<3){ n/=1024; i++; } return (i===0?n.toFixed(0):n.toFixed(1))+' '+u[i]; }
  function fmtT(s){ s=Math.max(0,Math.round(s)); return s<60 ? s+' s' : Math.floor(s/60)+' min '+(s%60)+' s'; }
  function fill(t){ var a=[].slice.call(arguments,1); return t.replace(/\{\}/g,function(){ return a.length?a.shift():''; }); }
  var T={title:'Updating Model Breeder', sub:'Keep this window open. Your models and settings are not touched.',
    steps:{download:'Download',verify:'Verify',backup:'Back up',install:'Install',deps:'Update libraries',restart:'Restart'},
    head:{download:'Downloading the update',verify:'Checking every file',backup:'Backing up your current version',install:'Installing the new files',
      deps:'Updating libraries',ready:'Update installed. Restart to finish.',manual:'Update installed. Stop and start Model Breeder again to finish.',
      restarting:'Restarting Model Breeder…',error:'The update could not be completed.',cancelled:'Update cancelled. Nothing was changed.',idle:'Starting…'},
    of:'{} of {}', per:'{}/s', left:'{} left', files:'{} of {} files', cancel:'Cancel', restart:'Restart now', close:'Close',
    showlog:'Show details', hidelog:'Hide details', wait:'Waiting for the app to come back… {} s',
    lost:"Couldn't reconnect. Start Model Breeder again, then reload this page.", busy:'A job is running. Wait for it to finish or press Stop, then try again.',
    forbid:'Updating is disabled because this app is reachable from other machines without a login.', failnet:'Could not reach the app.'};
  function api(path,post){
    var o={credentials:'same-origin',cache:'no-store'}; if(post){ o.method='POST'; o.headers={'Content-Type':'application/json','X-MB-Update':'1'}; o.body='{}'; }
    return fetch(base()+path,o).then(function(r){ return r.json().then(function(j){ j._status=r.status; return j; }); });
  }
  function build(from,to){
    var el=document.createElement('div'); el.className='mb-upd-screen'; el.id='mb-upd-screen'; el.setAttribute('role','dialog'); el.setAttribute('aria-modal','true'); el.setAttribute('aria-labelledby','mb-upd-t');
    var rows=['download','verify','backup','install','deps','restart'].map(function(k){ return '<li data-s="'+k+'" class="pending"><span class="mb-upd-ic"></span><span>'+esc(T.steps[k])+'</span><span class="d"></span></li>'; }).join('');
    el.innerHTML='<div class="mb-upd-card"><div class="mb-upd-head"><div class="mb-upd-logo"><svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M5 20h14"/></svg></div>'
      +'<div><h2 class="mb-upd-title" id="mb-upd-t">'+esc(T.title)+'</h2><div class="mb-upd-ver"><b>v'+esc(from)+'</b><span>→</span><b id="mb-upd-to">v'+esc(to||'…')+'</b></div></div></div>'
      +'<div class="mb-upd-headline" id="mb-upd-h" aria-live="polite"></div>'
      +'<div class="mb-upd-bar live" id="mb-upd-bar" role="progressbar" aria-valuemin="0" aria-valuemax="100"><i></i></div>'
      +'<div class="mb-upd-pct"><strong id="mb-upd-pct">0%</strong><span id="mb-upd-b1"></span><span id="mb-upd-b2"></span><span id="mb-upd-b3"></span></div>'
      +'<ul class="mb-upd-steps" id="mb-upd-steps">'+rows+'</ul>'
      +'<div class="mb-upd-err" id="mb-upd-err" hidden></div>'
      +'<button type="button" class="mb-upd-link" id="mb-upd-logbtn">'+esc(T.showlog)+'</button><pre class="mb-upd-log" id="mb-upd-log" data-no-i18n="1" hidden></pre>'
      +'<div class="mb-upd-foot"><button type="button" class="mb-modal-btn" id="mb-upd-cancel" hidden>'+esc(T.cancel)+'</button>'
      +'<button type="button" class="mb-modal-btn" id="mb-upd-close" hidden>'+esc(T.close)+'</button>'
      +'<button type="button" class="mb-modal-btn primary" id="mb-upd-restart" hidden>'+esc(T.restart)+'</button></div>'
      +'<div class="mb-upd-note">'+esc(T.sub)+'</div></div>';
    document.body.appendChild(el); document.documentElement.setAttribute('data-mb-dialog','1');
    var q=function(id){ return el.querySelector('#'+id); };
    q('mb-upd-logbtn').addEventListener('click',function(){ showLog=!showLog; q('mb-upd-log').hidden=!showLog; this.textContent=showLog?T.hidelog:T.showlog; });
    q('mb-upd-cancel').addEventListener('click',function(){ this.disabled=true; api('/mb-update/cancel',true); });
    q('mb-upd-close').addEventListener('click',close);
    q('mb-upd-restart').addEventListener('click',function(){ this.disabled=true; restarting=1; tRestart=Date.now(); oldPid=(U&&U.pid)||oldPid; stop(); timer=setInterval(poll,500);
      set('mb-upd-h',fill(T.wait,0));
      api('/mb-update/restart',true).then(function(r){ if(!r.ok){ restarting=0; render({phase:'error',error:{message:'Restart failed ('+(r.code||'')+')'},steps:U.steps,percent:100,bytes:U.bytes,files:U.files,log:U.log}); } }).catch(function(){}); });
    el.addEventListener('keydown',function(e){ if(e.key==='Tab'){ var f=[].slice.call(el.querySelectorAll('button:not([hidden]):not(:disabled)')); if(!f.length) return; var a=f[0],z=f[f.length-1];
      if(e.shiftKey&&document.activeElement===a){ e.preventDefault(); z.focus(); } else if(!e.shiftKey&&document.activeElement===z){ e.preventDefault(); a.focus(); } } });
    return el;
  }
  function close(){ stop(); var el=document.getElementById('mb-upd-screen'); if(!el) return; el.classList.add('closing'); setTimeout(function(){ if(el.parentNode) el.parentNode.removeChild(el);
    if(!document.querySelector('.mb-modal-backdrop')) document.documentElement.removeAttribute('data-mb-dialog'); },200); }
  function stop(){ if(timer){ clearInterval(timer); timer=null; } }
  function set(id,t){ var e=document.getElementById(id); if(e&&e.textContent!==t) e.textContent=t; }
  function render(s){
    var el=document.getElementById('mb-upd-screen'); if(!el) return; U=s;
    var phase=s.phase, bad=phase==='error', ok=(phase==='ready'||phase==='restarting');
    var headKey=bad?'error':(phase==='ready'&&s.restart==='manual'?'manual':phase);
    var h=document.getElementById('mb-upd-h'); var ht=T.head[headKey]||T.head.idle; if(h.textContent!==ht) h.textContent=ht; h.className='mb-upd-headline'+(bad?' bad':(ok?' ok':''));
    if(s.to) set('mb-upd-to','v'+s.to);
    var pct=Math.max(0,Math.min(100,s.percent||0)); var bar=document.getElementById('mb-upd-bar'); bar.firstElementChild.style.width=pct+'%'; bar.setAttribute('aria-valuenow',Math.round(pct));
    bar.className='mb-upd-bar'+(bad?' bad':(phase==='ready'?' ok':(s.running||phase==='restarting'?' live':''))); set('mb-upd-pct',pct.toFixed(0)+'%');
    var b=s.bytes||{}, running=s.phase==='download'&&s.running;
    set('mb-upd-b1',running&&b.total?fill(T.of,fmtB(b.done),fmtB(b.total)):(running?fmtB(b.done):(s.phase==='install'||s.phase==='verify'||s.phase==='backup')&&s.files&&s.files.total?fill(T.files,s.files.done,s.files.total):''));
    set('mb-upd-b2',running&&b.speed>0?fill(T.per,fmtB(b.speed)):''); set('mb-upd-b3',running&&b.eta!=null&&b.speed>0?fill(T.left,fmtT(b.eta)):'');
    [].forEach.call(document.querySelectorAll('#mb-upd-steps li'),function(li){
      var st=(s.steps||[]).filter(function(x){ return x.id===li.getAttribute('data-s'); })[0]; if(!st) return;
      var cls=st.status==='skipped'?'skipped':st.status; if(li.className!==cls) li.className=cls;
      var ic=li.firstElementChild; var g=st.status==='done'?'✓':(st.status==='error'?'✕':(st.status==='skipped'?'–':'')); if(ic.textContent!==g) ic.textContent=g;
      var d=li.lastElementChild, dt=(st.status==='pending'&&st.id!=='restart')?'':(st.detail||''); if(d.textContent!==dt) d.textContent=dt; });
    var er=document.getElementById('mb-upd-err'); if(s.error){ er.hidden=false; er.textContent=s.error.message||''; } else er.hidden=true;
    var log=document.getElementById('mb-upd-log'); if(showLog&&s.log&&s.log.length!==lastLog){ var atEnd=(log.scrollHeight-log.scrollTop-log.clientHeight)<30; log.textContent=s.log.join('\n'); lastLog=s.log.length; if(atEnd) log.scrollTop=log.scrollHeight; }
    document.getElementById('mb-upd-cancel').hidden=!(s.running&&s.can_cancel);
    var finished=bad||phase==='cancelled'||(phase==='ready'&&s.restart==='manual');
    document.getElementById('mb-upd-close').hidden=!finished;
    var rs=document.getElementById('mb-upd-restart'); rs.hidden=!(phase==='ready'&&s.restart==='ready'); 
    if(finished&&!el.__focused){ el.__focused=1; var f=bad?document.getElementById('mb-upd-close'):rs; try{ f.focus(); }catch(e){} }
    if(!rs.hidden&&!el.__rfocus){ el.__rfocus=1; try{ rs.focus(); }catch(e){} }
    if(finished||phase==='ready') { if(timer&&!restarting) stop(); }
  }
  function poll(){
    api('/mb-update/progress').then(function(s){
      if(restarting){ if(s.pid&&oldPid&&s.pid!==oldPid){ stop(); location.reload(); return; } 
        set('mb-upd-h',fill(T.wait,Math.round((Date.now()-tRestart)/1000))); return; }
      render(s);
    }).catch(function(){
      if(restarting){ var sec=Math.round((Date.now()-tRestart)/1000); if(sec>150){ stop(); var h=document.getElementById('mb-upd-h'); if(h){ h.textContent=T.lost; h.className='mb-upd-headline bad'; }
          var c=document.getElementById('mb-upd-close'); if(c) c.hidden=false; } else set('mb-upd-h',fill(T.wait,sec)); }
    });
  }
  function begin(info){
    info=info||{}; fromV=info.from||''; showLog=false; restarting=0; lastLog=0;
    if(document.getElementById('mb-upd-screen')) return;
    build(fromV,info.to); var el=document.getElementById('mb-upd-screen');
    api('/mb-update/start',true).then(function(r){
      if(!r.ok && r.code==='busy'){ render({phase:'error',running:false,percent:0,steps:[],error:{message:T.busy}}); return; }
      if(r._status===403){ render({phase:'error',running:false,percent:0,steps:[],error:{message:r.message||T.forbid}}); return; }
      stop(); poll(); timer=setInterval(poll,300);
    }).catch(function(){ render({phase:'error',running:false,percent:0,steps:[],error:{message:T.failnet}}); });
  }
  window.mbUpdater={start:begin,close:close};
  // If a page is reloaded in the middle of an update, pick the screen up again instead of showing nothing.
  fetch(base()+'/mb-update/progress',{credentials:'same-origin',cache:'no-store'}).then(function(r){ return r.json(); }).then(function(s){
    if(s&&s.running){ build(s.from,s.to); showLog=false; timer=setInterval(poll,300); poll(); }
  }).catch(function(){});
})();
"""


def head_html() -> str:
    js = UPDATER_JS.replace('</', '<\\/')
    return f'<style id="mb-updater-css">{UPDATER_CSS}</style><script id="mb-updater-js">{js}</script>'
