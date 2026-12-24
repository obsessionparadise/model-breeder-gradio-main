"""updater.py against a real local HTTP server and real zip files (no mocks of the download, zip or file handling)."""
import asyncio
import http.server
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import dialogs
import updater
import updates

OLD_APP = "print('old app')\n"
NEW_APP = "print('new app')\n"
DIALOGS_NEW = "APP_VERSION = '9.9'\n"


def make_zip(files: dict, prefix='model-breeder-9.9/', extra=None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(prefix + name, data)
        for name, data, attr in (extra or []):
            zi = zipfile.ZipInfo(prefix + name)
            zi.external_attr = attr
            z.writestr(zi, data)
    return buf.getvalue()


GOOD = {'app.py': NEW_APP, 'core/dialogs.py': DIALOGS_NEW, 'core/updates.py': 'X = 1\n', 'requirements.txt': 'numpy\n',
        'core/new_module.py': 'Y = 2\n', 'model_breeder_data/models/evil.txt': 'must not be written\n',
        'webui-user.sh': '# new default\n', 'README.md': 'new readme\n'}


class Server:
    """Serves one payload; `delay` slows it down so progress and cancel can be observed for real."""
    def __init__(self, payload: bytes, delay=0.0, chunk=16 * 1024):
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header('Content-Length', str(len(outer.payload)))
                self.end_headers()
                try:
                    for i in range(0, len(outer.payload), outer.chunk):
                        self.wfile.write(outer.payload[i:i + outer.chunk])
                        if outer.delay:
                            time.sleep(outer.delay)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *a):
                pass
        self.payload, self.delay, self.chunk = payload, delay, chunk
        self.httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
        self.url = f'http://127.0.0.1:{self.httpd.server_address[1]}/release.zip'
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / 'app'
        (self.root / 'model_breeder_data' / 'models').mkdir(parents=True)
        (self.root / 'model_breeder_data' / 'models' / 'my.safetensors').write_text('MY MODEL')
        (self.root / 'app.py').write_text(OLD_APP)
        (self.root / 'core').mkdir()
        (self.root / 'core' / 'dialogs.py').write_text("APP_VERSION = '1.0'\n")
        (self.root / 'core' / 'updates.py').write_text('X = 0\n')
        (self.root / 'requirements.txt').write_text('numpy\n')
        (self.root / 'webui-user.sh').write_text('# my settings\n')
        self.servers = []
        self.u = updater.Updater(self.root)
        self.u.opener = __import__('urllib.request').request.build_opener()          # plain http is fine for localhost
        self.u.pip_cmd = [sys.executable, '-c', 'print("Collecting foo"); print("Successfully installed foo")']

    def tearDown(self):
        for s in self.servers:
            s.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def serve(self, payload, delay=0.0, chunk=16 * 1024):
        s = Server(payload, delay, chunk)
        self.servers.append(s)
        patcher = mock.patch.object(updates, 'check', return_value={'status': 'update', 'latest': '9.9', 'tag': 'v9.9', 'download': s.url,
                                                                    'current': '1.0'})
        patcher.start()
        self.addCleanup(patcher.stop)
        return s

    def run_update(self, timeout=30):
        self.assertTrue(self.u.start()['ok'])
        end = time.time() + timeout
        while self.u.snapshot()['running'] and time.time() < end:
            time.sleep(0.02)
        return self.u.snapshot()

    def read(self, rel):
        return (self.root / rel).read_text()

    def assertUntouched(self):
        self.assertEqual(self.read('app.py'), OLD_APP)
        self.assertEqual(self.read('core/updates.py'), 'X = 0\n')
        self.assertFalse((self.root / 'core' / 'new_module.py').exists())
        self.assertEqual(self.read('model_breeder_data/models/my.safetensors'), 'MY MODEL')


class HappyPathTests(Base):
    def test_full_update_with_real_download(self):
        z = make_zip(GOOD)
        self.serve(z)
        s = self.run_update()
        self.assertEqual(s['phase'], 'ready', s['error'])
        self.assertEqual(s['restart'], 'ready')
        self.assertEqual(s['percent'], 100.0)
        self.assertEqual(s['bytes']['done'], len(z))                  # measured, equals the real file size
        self.assertEqual(s['to'], '9.9')
        self.assertEqual(self.read('app.py'), NEW_APP)
        self.assertEqual(self.read('core/new_module.py'), 'Y = 2\n')
        self.assertEqual(self.read('README.md'), 'new readme\n')
        statuses = {st['id']: st['status'] for st in s['steps']}
        self.assertEqual([statuses[k] for k in ('download', 'verify', 'backup', 'install')], ['done'] * 4)
        self.assertEqual(statuses['deps'], 'skipped')                 # requirements.txt did not change
        self.assertTrue(any('Installed' in line for line in s['log']))

    def test_user_data_and_launch_settings_are_never_touched(self):
        self.serve(make_zip(GOOD))
        self.run_update()
        self.assertEqual(self.read('model_breeder_data/models/my.safetensors'), 'MY MODEL')
        self.assertFalse((self.root / 'model_breeder_data' / 'models' / 'evil.txt').exists())
        self.assertEqual(self.read('webui-user.sh'), '# my settings\n')

    def test_backup_holds_the_old_files(self):
        self.serve(make_zip(GOOD))
        self.run_update()
        backups = list((self.root / '.update').glob('backup-*'))
        self.assertEqual(len(backups), 1)
        self.assertEqual((backups[0] / 'app.py').read_text(), OLD_APP)
        self.assertEqual(json.loads((backups[0] / '_manifest.json').read_text())['version'], dialogs.APP_VERSION)

    def test_zip_without_top_folder_works_too(self):
        self.serve(make_zip(GOOD, prefix=''))
        self.assertEqual(self.run_update()['phase'], 'ready')
        self.assertEqual(self.read('app.py'), NEW_APP)

    def test_libraries_installed_only_when_requirements_change(self):
        files = dict(GOOD, **{'requirements.txt': 'numpy\ntorch>=2.5\n'})
        self.serve(make_zip(files))
        s = self.run_update()
        self.assertEqual(s['phase'], 'ready', s['error'])
        deps = [x for x in s['steps'] if x['id'] == 'deps'][0]
        self.assertEqual(deps['status'], 'done')
        self.assertTrue(any(line.endswith('pip: Collecting foo') for line in s['log']))     # real subprocess output

    def test_failed_pip_restores_everything(self):
        files = dict(GOOD, **{'requirements.txt': 'numpy\nbrokenpkg\n'})
        self.serve(make_zip(files))
        self.u.pip_cmd = [sys.executable, '-c', 'import sys; print("ERROR: no matching distribution"); sys.exit(1)']
        s = self.run_update()
        self.assertEqual(s['phase'], 'error')
        self.assertEqual(s['error']['code'], 'pip_failed')
        self.assertIn('no matching distribution', s['error']['message'])
        self.assertUntouched()
        self.assertEqual(self.read('requirements.txt'), 'numpy\n')


class RejectionTests(Base):
    def check_rejected(self, payload, code):
        self.serve(payload)
        s = self.run_update()
        self.assertEqual(s['phase'], 'error')
        self.assertEqual(s['error']['code'], code, s['error'])
        self.assertUntouched()
        return s

    def test_zip_slip_is_refused(self):
        z = make_zip(GOOD, extra=[('../../escape.txt', 'x', 0)])
        self.check_rejected(z, 'unsafe')
        self.assertFalse((self.tmp / 'escape.txt').exists())

    def test_absolute_and_backslash_paths_are_refused(self):
        self.check_rejected(make_zip(GOOD, prefix='', extra=[('/etc/x', 'x', 0)]), 'unsafe')

    def test_symlink_entries_are_refused(self):
        self.check_rejected(make_zip(GOOD, extra=[('link', 'app.py', (stat.S_IFLNK | 0o777) << 16)]), 'unsafe')

    def test_corrupt_archive_is_refused(self):
        z = bytearray(make_zip({k: v * 200 for k, v in GOOD.items()}))
        z[200:230] = b'\x00' * 30                                     # damage compressed data
        s = self.check_rejected(bytes(z), 'bad_zip')
        self.assertIn('damaged', s['error']['message'])

    def test_damage_in_the_middle_of_the_compressed_data_is_refused(self):
        z = bytearray(make_zip({**GOOD, 'big.txt': os.urandom(20000).hex()}))
        z[3000:3040] = b'\x00' * 40
        s = self.check_rejected(bytes(z), 'bad_zip')
        self.assertIn('damaged', s['error']['message'])

    def test_not_a_zip(self):
        self.check_rejected(b'<html>404</html>', 'bad_zip')

    def test_wrong_project(self):
        self.check_rejected(make_zip({'readme.txt': 'hi'}), 'bad_zip')

    def test_broken_python_is_refused_before_anything_is_replaced(self):
        self.check_rejected(make_zip(dict(GOOD, **{'core/new_module.py': 'def (:\n'})), 'bad_code')

    def test_busy_app_is_not_updated(self):
        self.serve(make_zip(GOOD))
        self.u.busy_fn = lambda: True
        self.assertEqual(self.u.start(), {'ok': False, 'code': 'busy'})
        self.assertUntouched()

    def test_no_newer_release(self):
        with mock.patch.object(updates, 'check', return_value={'status': 'current'}):
            s = self.run_update()
        self.assertEqual(s['error']['code'], 'no_update')

    def test_network_failure_reports_cleanly(self):
        with mock.patch.object(updates, 'check', return_value={'status': 'update', 'latest': '9.9', 'tag': 'v9.9',
                                                               'download': 'http://127.0.0.1:9/none.zip'}):
            s = self.run_update()
        self.assertEqual(s['error']['code'], 'network')
        self.assertUntouched()


class RollbackAndCancelTests(Base):
    def test_failure_in_the_middle_of_install_puts_every_file_back(self):
        self.serve(make_zip(GOOD))
        real = os.replace
        calls = {'n': 0}

        def flaky(src, dst):
            if str(dst).startswith(str(self.root)) and str(src).endswith('.mbnew'):
                calls['n'] += 1
                if calls['n'] == 3:
                    raise OSError('disk full')
            return real(src, dst)
        with mock.patch('os.replace', flaky):
            s = self.run_update()
        self.assertEqual(s['error']['code'], 'write_failed')
        self.assertIn('disk full', s['error']['message'])
        self.assertUntouched()
        self.assertEqual(list(self.root.rglob('*.mbnew')), [])         # no half-written leftovers

    def test_cancel_while_downloading_changes_nothing(self):
        z = make_zip({**GOOD, 'big.bin': os.urandom(600_000).hex()})
        self.serve(z, delay=0.03, chunk=16 * 1024)
        self.assertTrue(self.u.start()['ok'])
        seen = []
        t0 = time.time()
        while time.time() - t0 < 15:
            s = self.u.snapshot()
            if s['bytes']['done'] > 0 and (not seen or s['bytes']['done'] != seen[-1][0]):
                seen.append((s['bytes']['done'], s['percent'], s['bytes']['speed']))
            if len(seen) >= 4:
                break
            time.sleep(0.05)
        self.assertGreaterEqual(len(seen), 4, 'download progress was never observed')
        self.assertTrue(self.u.cancel())
        end = time.time() + 15
        while self.u.snapshot()['running'] and time.time() < end:
            time.sleep(0.05)
        s = self.u.snapshot()
        self.assertEqual(s['phase'], 'cancelled')
        self.assertUntouched()
        self.assertFalse(list((self.root / '.update').glob('*.part')))
        # the numbers were real and grew as bytes arrived
        self.assertEqual([x[0] for x in seen], sorted(x[0] for x in seen))
        self.assertGreater(seen[-1][0], seen[0][0])
        self.assertTrue(any(x[2] > 0 for x in seen))                   # a measured speed

    def test_progress_moves_through_every_phase_in_order(self):
        self.serve(make_zip({**GOOD, 'big.bin': os.urandom(200_000).hex()}), delay=0.02, chunk=16 * 1024)
        self.assertTrue(self.u.start()['ok'])
        phases, pcts = [], []
        while True:
            s = self.u.snapshot()
            if not phases or phases[-1] != s['phase']:
                phases.append(s['phase'])
            pcts.append(s['percent'])
            if not s['running']:
                break
            time.sleep(0.01)
        self.assertEqual(phases[0], 'download')
        self.assertEqual(phases[-1], 'ready')
        self.assertEqual(pcts, sorted(pcts))                           # the bar never goes backwards
        self.assertGreater(len([p for p in pcts if 0 < p < 100]), 3)   # and really moved in between


class RestartAndRouteTests(Base):
    def test_restart_only_when_ready_and_spawns_a_replacement(self):
        self.assertEqual(self.u.restart(), {'ok': False, 'code': 'not_ready'})
        self.serve(make_zip(GOOD))
        self.run_update()
        exits = []
        self.u.exit_fn = lambda: exits.append(1)
        with mock.patch.object(updater, 'spawn_replacement') as sp, mock.patch.object(updater.threading, 'Timer') as timer:
            self.assertEqual(self.u.restart(), {'ok': True})
        sp.assert_called_once()
        self.assertEqual(sp.call_args[0][0], os.getpid())
        self.assertEqual(sp.call_args[0][1][0], sys.executable)
        timer.assert_called_once()
        self.assertEqual(self.u.snapshot()['phase'], 'restarting')

    def test_colab_never_auto_restarts(self):
        self.u.in_colab = True
        self.serve(make_zip(GOOD))
        s = self.run_update()
        self.assertEqual(s['restart'], 'manual')
        self.assertEqual(self.u.restart(), {'ok': False, 'code': 'not_ready'})

    def _call(self, routes, method, path, headers=()):
        sent = []

        async def inner(scope, receive, send):
            sent.append(('inner', scope['path']))

        async def send(m):
            sent.append(m)
        scope = {'type': 'http', 'method': method, 'path': path, 'headers': [(k.encode(), v.encode()) for k, v in headers],
                 'client': ('127.0.0.1', 5)}
        asyncio.run(routes(inner)(scope, None, send)) if callable(routes) else None
        return sent

    def test_routes_enforce_header_and_policy(self):
        def make(allowed):
            return lambda inner: updater.UpdaterRoutes(inner, self.u, allowed)
        ok = (('x-mb-update', '1'), ('content-type', 'application/json'))
        sent = self._call(make(lambda h: (True, '')), 'POST', '/mb-update/start', ())
        self.assertEqual(sent[0]['status'], 400)                                       # no CSRF header
        sent = self._call(make(lambda h: (False, 'nope')), 'POST', '/mb-update/start', ok)
        self.assertEqual(sent[0]['status'], 403)                                       # exposed app
        sent = self._call(make(lambda h: (True, '')), 'GET', '/mb-update/progress')
        self.assertEqual(sent[0]['status'], 200)
        self.assertIn('steps', json.loads(sent[1]['body']))
        sent = self._call(make(lambda h: (True, '')), 'GET', '/somewhere/else')
        self.assertEqual(sent, [('inner', '/somewhere/else')])
        sent = self._call(make(lambda h: (True, '')), 'GET', '/mb-update/check')
        self.assertEqual(sent, [('inner', '/mb-update/check')])                         # left to updates.UpdateRoute


class HelperTests(unittest.TestCase):
    def test_skip_rules(self):
        for p in ('model_breeder_data/x.bin', 'venv/lib/a.py', '.git/config', 'security.json', 'a/__pycache__/b.pyc', 'x.pyc', '.update/y'):
            self.assertTrue(updater.is_skipped(p), p)
        for p in ('app.py', 'core/engine.py', 'docs/README.md', 'core/i18n_data.txt'):
            self.assertFalse(updater.is_skipped(p), p)

    def test_restart_command_is_absolute_even_for_a_relative_start(self):
        with mock.patch.object(sys, 'argv', ['sub/app.py', '--port', '7860']), mock.patch.object(updater, '_START_CWD', '/work'):
            cmd = updater.restart_command()
        self.assertEqual(cmd, [sys.executable, os.path.abspath('/work/sub/app.py'), '--port', '7860'])

    def test_read_version_and_bytes(self):
        self.assertEqual(updater.read_version("x=1\nAPP_VERSION = '2.1'\n"), '2.1')
        self.assertIsNone(updater.read_version('nothing'))
        self.assertEqual(updater.human_bytes(1536), '1.5 KB')
        self.assertEqual(updater.human_bytes(12), '12 B')

    def test_requirements_compare_ignores_comments_and_line_endings(self):
        self.assertEqual(updater._norm(b'# c\r\nnumpy\r\n\r\n'), updater._norm(b'numpy\n'))

    def test_browser_part_is_wired(self):
        h = updater.head_html()
        self.assertIn('mbUpdater', h)
        self.assertEqual(h.lower().count('</script'), 1)
        self.assertIn('/mb-update/progress', h)
        with open(Path(__file__).resolve().parent.parent / 'app.py', encoding='utf-8') as f:
            src = f.read()
        self.assertLess(src.index('security.LockGate'), src.index('updater.UpdaterRoutes'))


if __name__ == '__main__':
    unittest.main()
