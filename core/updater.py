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
import urllib.parse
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
REQUIRED = ('app.py', 'requirements.txt', 'core/dialogs.py', 'core/updates.py')
# Never overwritten, never created (relative to the app folder, POSIX style).
SKIP_PREFIXES = ('model_breeder_data/', 'venv/', '.venv/', '.git/', '.github/', '.update/', 'docs/screenshots/', '__pycache__/')
SKIP_NAMES = {'security.json', 'ui_settings.json', 'api_keys.json'}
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
        self.lock_fn: Callable[[], bool] = lambda: False          # is the app lock on?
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
                    if rel == 'core/dialogs.py':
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
    def restart(self, local_client: bool = False) -> dict:
        with self._lock:
            if self.s['phase'] != 'ready' or self.s['restart'] != 'ready':
                return {'ok': False, 'code': 'not_ready'}
        if self.busy_fn():                                     # a job started during the update must not be killed
            return {'ok': False, 'code': 'busy'}
        # A new browser tab only makes sense when the browser is on this computer, and not behind the lock screen.
        new_tab = bool(local_client and not self.in_colab and not self.lock_fn())
        with self._lock:
            if self.s['phase'] != 'ready':
                return {'ok': False, 'code': 'not_ready'}
            self.s['phase'] = 'restarting'
        self._step('restart', 'running', 'Starting the new version…')
        with self._lock:
            self.s['phase'] = 'restarting'
        self._log('Restarting')
        try:
            spawn_replacement(os.getpid(), restart_command(), _START_CWD if os.path.isdir(_START_CWD) else str(self.root),
                              {'MB_UPDATED': self.s['to'] or '1', 'MB_UPDATE_TAB': '1' if new_tab else '0'})
        except Exception as e:
            self._fail('restart_failed', f'Could not start the new version automatically ({e}). Close this window and start Model Breeder again.')
            return {'ok': False, 'code': 'restart_failed'}
        threading.Timer(1.2, self.exit_fn).start()
        return {'ok': True, 'new_tab': True} if new_tab else {'ok': True}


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


def spawn_replacement(old_pid: int, argv: list, cwd: str, extra_env: Optional[dict] = None):
    """Start a tiny detached helper that waits for this process to end (so the port is free) and then starts the app again."""
    kw = {'cwd': cwd, 'env': {**os.environ, **(extra_env or {})}}
    if os.name == 'nt':
        kw['creationflags'] = 0x00000008 | 0x00000200     # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kw['start_new_session'] = True
    subprocess.Popen([sys.executable, '-c', _HELPER, str(old_pid), json.dumps(argv), cwd],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)


# ───────────── ASGI routes ─────────────

def open_after_update(get_url: Callable[[], Optional[str]], version: str, opener: Callable = None,
                      timeout: float = 180.0, sleep: Callable = time.sleep) -> bool:
    """In the restarted app: wait until it answers, then open it in a new browser tab, marked so the page shows
    "Finishing update". Runs in a background thread. Returns True if a tab was asked for."""
    import webbrowser
    opener = opener or webbrowser.open
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        url = get_url()
        if url:
            url = url.replace('//0.0.0.0', '//127.0.0.1').rstrip('/')
            try:
                local.open(url + '/mb-update/progress', timeout=3).close()
                opener(f'{url}/?mb_updated={urllib.parse.quote(version)}')
                return True
            except Exception:
                pass
        sleep(0.4)
    return False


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
        if not path.startswith('/mb-update/') or path in ('/mb-update/check', '/mb-update/releases'):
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
                local = (scope.get('client') or ('', 0))[0] in ('127.0.0.1', '::1')
                res = await asyncio.to_thread(self.u.restart, local)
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
# v3.0: one line of status text that rolls upward, above two thin strands that wind around each other (the app's DNA)
# and fill from left to right. The restart is automatic; see restart() and open_after_update() for the tab hand-over.
UPDATER_CSS = r"""
.mb-upd-screen { position: fixed; inset: 0; z-index: 2147483600; display: flex; flex-direction: column; align-items: center;
  justify-content: center; gap: 20px; padding: 24px; text-align: center; color: var(--mb-text, #0F1424);
  background: var(--mb-bg, #F4F5F8); animation: mbUpdFade .25s ease both; }
html.dark .mb-upd-screen { background: var(--mb-bg, #0B0E17); color: var(--mb-text, #E8EAF2); }
.mb-upd-screen.closing { animation: mbUpdFade .45s ease reverse both; }
@keyframes mbUpdFade { from { opacity: 0; } to { opacity: 1; } }
.mb-upd-roll { position: relative; width: min(640px, 100%); height: 38px; overflow: hidden; }
.mb-upd-line { position: absolute; inset: 0; font-size: 21px; font-weight: 700; letter-spacing: -.01em; line-height: 38px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; transition: transform .45s cubic-bezier(.22,1,.36,1), opacity .45s; }
.mb-upd-line.in { transform: translateY(100%); opacity: 0; }
.mb-upd-line.out { transform: translateY(-100%); opacity: 0; }
.mb-upd-dna { width: min(560px, 100%); height: 56px; display: block; overflow: visible; }
.mb-upd-dna path { fill: none; stroke-width: 3; stroke-linecap: round; }
.mb-upd-dna .bg { stroke: color-mix(in srgb, currentColor 14%, transparent); }
.mb-upd-dna .a { stroke: url(#mbUpdGradA); }
.mb-upd-dna .b { stroke: url(#mbUpdGradB); }
.mb-upd-dna .rungs { stroke: color-mix(in srgb, var(--mb-accent, #4F46E5) 30%, transparent); stroke-width: 1.5; }
.mb-upd-screen.bad .mb-upd-dna .a, .mb-upd-screen.bad .mb-upd-dna .b { stroke: #E5484D; }
.mb-upd-sub { font-size: 13px; opacity: .65; max-width: 520px; line-height: 1.5; min-height: 20px; font-variant-numeric: tabular-nums; }
.mb-upd-screen.bad .mb-upd-sub { opacity: 1; color: #E5484D; }
.mb-upd-foot { display: flex; gap: 10px; justify-content: center; min-height: 36px; }
@media (max-width: 520px) { .mb-upd-line { font-size: 17px; } }
"""

UPDATER_JS = r"""
(function(){
  if(window.mbUpdater) return;
  var VER=__VERSION__;
  var U=null, timer=null, oldPid=null, fromV='', toV='', restarting=0, tRestart=0, newTab=false, chan=null, tabReady=false, handed=false;
  var queue=[], shownText='', rollT=null, shownPct=0, targetPct=0, raf=0, waiters=[];
  var T={download:'Downloading update', directory:'Updating the directory', restarting:'Restarting', opening:'Opening the updated app',
    finishing:'Finishing update', completed:'Update completed', starting:'Starting Model Breeder', failed:'Update failed',
    cancelled:'Update cancelled', manual:'Update installed', idle:'Preparing update',
    keep:'Keep this tab open. Your models and settings are not touched.', unchanged:'Nothing was changed.',
    manualSub:'Stop and start Model Breeder again to finish.', done:'The update is open in the new tab. You can close this one.',
    lost:"Couldn't reconnect. Start Model Breeder again, then reload this page.", busy:'A job is running. Wait for it to finish or press Stop, then try again.',
    forbid:'Updating is disabled because this app is reachable from other machines without a login.', failnet:'Could not reach the app.',
    cancel:'Cancel', close:'Close', restart:'Restart now', of:'{} of {}'};
  function base(){ try{ return ((window.gradio_config&&window.gradio_config.root)||'').replace(/\/$/,''); }catch(e){ return ''; } }
  function fmtB(n){ n=+n||0; var u=['B','KB','MB','GB'],i=0; while(n>=1024&&i<3){ n/=1024; i++; } return (i===0?n.toFixed(0):n.toFixed(1))+' '+u[i]; }
  function fill(t){ var a=[].slice.call(arguments,1); return t.replace(/\{\}/g,function(){ return a.length?a.shift():''; }); }
  function calm(){ try{ if(window.mbSettings&&window.mbSettings.get().reduce_motion) return true; }catch(e){}
    return !!(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches); }
  function api(path,post){
    var o={credentials:'same-origin',cache:'no-store'}; if(post){ o.method='POST'; o.headers={'Content-Type':'application/json','X-MB-Update':'1'}; o.body='{}'; }
    return fetch(base()+path,o).then(function(r){ return r.json().then(function(j){ j._status=r.status; return j; }); });
  }
  function el(){ return document.getElementById('mb-upd-screen'); }
  function q(id){ var e=el(); return e?e.querySelector('#'+id):null; }

  // ── the two strands ──
  var W=560, MID=28, AMP=17, WAVES=3.5;
  function strand(phase,t){ var d='', i, x; for(i=0;i<=112;i++){ x=W*i/112;
    var k=Math.sin(Math.PI*i/112);                                    // the strands meet at both ends and open in the middle
    var y=MID+Math.sin(i/112*WAVES*2*Math.PI+phase+t)*AMP*(0.35+0.65*k);
    d+=(i?'L':'M')+x.toFixed(1)+' '+y.toFixed(1); } return d; }
  function rungs(t){ var d='', i; for(i=4;i<112;i+=8){ var x=W*i/112, k=Math.sin(Math.PI*i/112), s=Math.sin(i/112*WAVES*2*Math.PI+t)*AMP*(0.35+0.65*k);
    d+='M'+x.toFixed(1)+' '+(MID+s*0.8).toFixed(1)+'L'+x.toFixed(1)+' '+(MID-s*0.8).toFixed(1); } return d; }
  function draw(now){
    var e=el(); if(!e){ raf=0; return; }
    var t=calm()?0:-(now||0)/420, a=strand(0,t), b=strand(Math.PI,t);
    [].forEach.call(e.querySelectorAll('.a,.bg.one'),function(p){ p.setAttribute('d',a); });
    [].forEach.call(e.querySelectorAll('.b,.bg.two'),function(p){ p.setAttribute('d',b); });
    q('mb-upd-rungs').setAttribute('d',rungs(t));
    shownPct+=(targetPct-shownPct)*(calm()?1:0.08); if(Math.abs(targetPct-shownPct)<0.05) shownPct=targetPct;
    q('mb-upd-clip').setAttribute('width',(W*shownPct/100+(shownPct>0?2:0)).toFixed(1));
    raf=requestAnimationFrame(draw);
  }
  function progress(pct){ targetPct=Math.max(targetPct,Math.min(100,pct||0)); var bar=q('mb-upd-bar'); if(bar) bar.setAttribute('aria-valuenow',Math.round(targetPct)); }

  // ── rolling text: every line stays long enough to be read ──
  function say(text){
    if(text===(queue.length?queue[queue.length-1]:shownText)) return;
    queue.push(text); if(!rollT) roll();
  }
  function roll(){
    var host=q('mb-upd-roll'); if(!host||!queue.length){ rollT=null; waiters.splice(0).forEach(function(f){ f(); }); return; }
    var text=queue.shift(); shownText=text;
    [].forEach.call(host.children,function(o){ o.classList.remove('in'); o.classList.add('out'); setTimeout(function(){ if(o.parentNode) o.parentNode.removeChild(o); },480); });
    var line=document.createElement('div'); line.className='mb-upd-line in'; line.textContent=text; host.appendChild(line);
    void line.offsetWidth; line.classList.remove('in');
    rollT=setTimeout(roll,950);
  }
  function whenSaid(fn){ if(!rollT&&!queue.length) fn(); else waiters.push(fn); }
  function sub(t){ var e=q('mb-upd-sub'); if(e&&e.textContent!==t) e.textContent=t; }
  function button(id,show){ var b=q(id); if(b) b.hidden=!show; }

  function build(){
    queue=[]; shownText=''; clearTimeout(rollT); rollT=null; waiters=[]; shownPct=0; targetPct=0;
    var e=document.createElement('div'); e.className='mb-upd-screen'; e.id='mb-upd-screen'; e.setAttribute('role','dialog'); e.setAttribute('aria-modal','true'); e.setAttribute('aria-label','Updating Model Breeder');
    var grad=function(id,x,y){ return '<linearGradient id="'+id+'" x1="0" y1="0" x2="560" y2="0" gradientUnits="userSpaceOnUse">'
      +'<stop offset="0" style="stop-color:var(--mb-accent,#4F46E5)"/><stop offset=".5" style="stop-color:var('+x+','+y+')"/><stop offset="1" style="stop-color:var(--mb-accent,#4F46E5)"/></linearGradient>'; };
    e.innerHTML='<div class="mb-upd-roll" id="mb-upd-roll" aria-live="polite"></div>'
      +'<svg class="mb-upd-dna" id="mb-upd-bar" viewBox="0 0 560 56" preserveAspectRatio="none" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">'
      +'<defs>'+grad('mbUpdGradA','--mb-accent-2','#8B7BFF')+grad('mbUpdGradB','--mb-upd-mate','#22B8CF')
      +'<clipPath id="mbUpdCut"><rect id="mb-upd-clip" x="0" y="-10" width="0" height="80"/></clipPath></defs>'
      +'<path class="rungs" id="mb-upd-rungs"/><path class="bg one"/><path class="bg two"/>'
      +'<g clip-path="url(#mbUpdCut)"><path class="a"/><path class="b"/></g></svg>'
      +'<div class="mb-upd-sub" id="mb-upd-sub"></div>'
      +'<div class="mb-upd-foot"><button type="button" class="mb-modal-btn" id="mb-upd-cancel" hidden></button>'
      +'<button type="button" class="mb-modal-btn" id="mb-upd-close" hidden></button>'
      +'<button type="button" class="mb-modal-btn primary" id="mb-upd-restart" hidden></button></div>';
    document.body.appendChild(e); document.documentElement.setAttribute('data-mb-dialog','1');
    q('mb-upd-cancel').textContent=T.cancel; q('mb-upd-close').textContent=T.close; q('mb-upd-restart').textContent=T.restart;
    q('mb-upd-cancel').addEventListener('click',function(){ this.disabled=true; api('/mb-update/cancel',true); });
    q('mb-upd-close').addEventListener('click',close);
    q('mb-upd-restart').addEventListener('click',function(){ this.hidden=true; restart(); });
    if(!raf) raf=requestAnimationFrame(draw);
  }
  function close(){ stop(); var e=el(); if(!e) return; e.classList.add('closing'); setTimeout(function(){ if(e.parentNode) e.parentNode.removeChild(e);
    if(!document.querySelector('.mb-modal-backdrop')) document.documentElement.removeAttribute('data-mb-dialog'); },430); }
  function stop(){ if(timer){ clearInterval(timer); timer=null; } }
  function failed(title,message){
    stop(); restarting=0; holdGradio(false); if(!el()) return; say(title); sub(message||''); el().classList.add(title===T.failed?'bad':'quiet');
    button('mb-upd-cancel',false); button('mb-upd-close',true); try{ q('mb-upd-close').focus(); }catch(e){}
  }

  // ── restart and tab hand-over ──
  // Gradio reloads a page by itself as soon as a restarted server answers, which would take the hand-over away from us.
  // While restarting, only our own progress requests get through; everything else looks like "still offline".
  var realFetch=null;
  function holdGradio(on){
    if(on&&!realFetch){ realFetch=window.fetch; window.fetch=function(u){
      if(String((u&&u.url)||u).indexOf('/mb-update/')<0) return Promise.reject(new TypeError('updating'));
      return realFetch.apply(window,arguments); }; }
    else if(!on&&realFetch){ window.fetch=realFetch; realFetch=null; }
  }
  function listen(){
    if(chan||!window.BroadcastChannel) return;
    try{ chan=new BroadcastChannel('mb-update'); chan.onmessage=function(m){ if(m&&m.data==='ready'){ tabReady=true; if(restarting) handOver(); } }; }catch(e){}
  }
  function handOver(){                                  // the new tab is up: close this one if the browser lets us
    if(handed) return; handed=true; stop(); progress(100); say(T.completed); sub('');
    whenSaid(function(){ try{ window.close(); }catch(e){} setTimeout(function(){ sub(T.done); },700); });
  }
  function reloadUpdated(){
    stop(); var u=new URL(location.href); u.searchParams.set('mb_updated',toV||'1'); location.replace(u.toString());
  }
  function restart(){
    restarting=1; tRestart=Date.now(); oldPid=(U&&U.pid)||oldPid; tabReady=false; handed=false; listen(); stop();
    say(T.restarting); sub(T.keep); holdGradio(true);
    api('/mb-update/restart',true).then(function(r){
      if(!r.ok){ restarting=0; holdGradio(false); if(r.code==='busy'){ sub(T.busy); button('mb-upd-restart',true); } else failed(T.failed,r.message||r.code||''); return; }
      newTab=!!r.new_tab; timer=setInterval(poll,500);
    }).catch(function(){ timer=setInterval(poll,500); });
  }
  var upSince=0;
  function serverIsBack(){
    if(!newTab){ reloadUpdated(); return; }
    say(T.opening); if(tabReady){ handOver(); return; }
    if(!upSince) upSince=Date.now();
    else if(Date.now()-upSince>20000) reloadUpdated();           // no new tab showed up: carry on in this one
  }
  function render(s){
    if(!el()) return; U=s; if(s.to) toV=s.to;
    var p=s.phase;
    progress((s.percent||0)*0.9);                                  // the last tenth is the restart
    if(p==='error'){ failed(T.failed,(s.error&&s.error.message)||''); return; }
    if(p==='cancelled'){ failed(T.cancelled,T.unchanged); return; }
    button('mb-upd-cancel',!!(s.running&&s.can_cancel));
    if(p==='download'||p==='verify'){
      say(T.download); var b=s.bytes||{};
      sub(p==='download'&&b.total?fill(T.of,fmtB(b.done),fmtB(b.total)):T.keep);
    } else if(p==='backup'||p==='install'||p==='deps'){ say(T.directory); sub(T.keep); }
    else if(p==='ready'){
      say(T.directory); progress(92);
      if(s.restart==='manual'){ say(T.manual); progress(100); sub(T.manualSub); stop(); button('mb-upd-close',true); }
      else if(s.restart==='ready'&&!restarting) restart();
    } else say(T.idle);
  }
  function poll(){
    api('/mb-update/progress').then(function(s){
      if(restarting){
        if(s._status===401||(s.pid&&oldPid&&s.pid!==oldPid)) serverIsBack();      // 401: the new app is up and locked
        else if(tabReady) handOver();
        return; }
      render(s);
    }).catch(function(){
      if(!restarting) return;
      progress(95); if(tabReady) handOver();
      else if(Date.now()-tRestart>150000) failed(T.failed,T.lost);
    });
  }
  function begin(info){
    info=info||{}; fromV=info.from||''; toV=info.to||''; restarting=0; upSince=0; oldPid=null;
    if(el()) return;
    build(); say(T.download); sub(T.keep); listen();
    api('/mb-update/start',true).then(function(r){
      if(!r.ok && r.code==='busy'){ failed(T.failed,T.busy); return; }
      if(r._status===403){ failed(T.failed,r.message||T.forbid); return; }
      stop(); poll(); timer=setInterval(poll,300);
    }).catch(function(){ failed(T.failed,T.failnet); });
  }

  // ── the other side of the restart: the page that opens (or reloads) after an update ──
  function appReady(){ return !!document.getElementById('mb-tab-merge-button'); }
  function welcome(){
    var u=new URL(location.href), v=u.searchParams.get('mb_updated'); if(!v) return false;
    u.searchParams.delete('mb_updated'); try{ history.replaceState(history.state,'',u.toString()); }catch(e){}
    if(v!==VER) return false;
    build(); say(T.finishing); sub('v'+VER); progress(55);
    try{ var c=new BroadcastChannel('mb-update'), n=0, it=setInterval(function(){ c.postMessage('ready'); if(++n>5){ clearInterval(it); c.close(); } },400); c.postMessage('ready'); }catch(e){}
    var t0=Date.now(), wait=setInterval(function(){
      if(!appReady()&&Date.now()-t0<60000){ progress(55+Math.min(30,(Date.now()-t0)/200)); return; }
      clearInterval(wait); progress(100); say(T.completed); say(T.starting);
      whenSaid(close);
    },300);
    return true;
  }
  window.mbUpdater={start:begin,close:close};
  function boot(){
    if(welcome()) return;
    // If a page is reloaded in the middle of an update, pick the screen up again instead of showing nothing.
    fetch(base()+'/mb-update/progress',{credentials:'same-origin',cache:'no-store'}).then(function(r){ return r.json(); }).then(function(s){
      if(s&&s.running){ toV=s.to; build(); listen(); timer=setInterval(poll,300); poll(); }
    }).catch(function(){});
  }
  if(document.body) boot(); else document.addEventListener('DOMContentLoaded',boot);
})();
"""


def head_html() -> str:
    js = UPDATER_JS.replace('__VERSION__', json.dumps(dialogs.APP_VERSION)).replace('</', '<\\/')
    return f'<style id="mb-updater-css">{UPDATER_CSS}</style><script id="mb-updater-js">{js}</script>'
