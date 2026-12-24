import os, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent.parent / 'tools'))
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
import launcher


class LauncherTests(unittest.TestCase):
    def test_split_args_windows_keeps_backslashes_and_strips_quotes(self):
        self.assertEqual(launcher.split_args('--port 7861 --auth "me:p w"', windows=True),
                         ['--port', '7861', '--auth', 'me:p w'])
        self.assertEqual(launcher.split_args(r'--x D:\models\a', windows=True), ['--x', r'D:\models\a'])
        self.assertEqual(launcher.split_args('', windows=True), [])
        self.assertEqual(launcher.split_args('--a "b c"', windows=False), ['--a', 'b c'])

    def test_flags(self):
        own, rest = launcher.split_launcher_flags(['--reinstall', '--port', '1', '--skip-venv'])
        self.assertEqual(own, {'--reinstall', '--skip-venv'}); self.assertEqual(rest, ['--port', '1'])

    def test_fingerprint_changes_with_inputs(self):
        f = launcher.requirements_fingerprint
        base = f('a', 'idx', True)
        self.assertEqual(base, f('a', 'idx', True))
        self.assertNotEqual(base, f('b', 'idx', True))
        self.assertNotEqual(base, f('a', 'idx2', True))
        self.assertNotEqual(base, f('a', 'idx', False))

    def test_cuda_decision(self):
        w = launcher.want_cuda_torch
        self.assertTrue(w(True, 'https://x/cu128')); self.assertFalse(w(False, 'https://x/cu128'))
        self.assertFalse(w(True, 'cpu')); self.assertFalse(w(True, ''))


class VenvBootstrap(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.env = mock.patch.dict(os.environ, {'VENV_DIR': str(self.tmp / 'v'), 'USE_VENV': '1'})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_already_inside_a_venv_just_continues(self):
        with mock.patch.object(launcher, 'in_venv', return_value=True):
            self.assertIsNone(launcher.bootstrap_venv(set()))

    def test_venv_can_be_switched_off(self):
        with mock.patch.object(launcher, 'in_venv', return_value=False):
            self.assertIsNone(launcher.bootstrap_venv({'--skip-venv'}))
            with mock.patch.dict(os.environ, {'USE_VENV': '0'}):
                self.assertIsNone(launcher.bootstrap_venv(set()))

    def test_creates_the_venv_then_reruns_itself_inside_it(self):
        calls = []
        py = launcher.venv_python_path(self.tmp / 'v')

        def fake_call(cmd, **kw):
            calls.append(cmd)
            if cmd[1:3] == ['-m', 'venv']:
                py.parent.mkdir(parents=True); py.write_text('')
            return 0
        with mock.patch.object(launcher, 'in_venv', return_value=False), \
             mock.patch.object(launcher.subprocess, 'call', side_effect=fake_call), \
             mock.patch.object(sys, 'argv', ['launcher.py', '--reinstall']):
            rc = launcher.bootstrap_venv(set())
        self.assertEqual(rc, 0)
        self.assertEqual(calls[0][1:3], ['-m', 'venv'])                     # 1. created
        self.assertEqual(calls[1][:3], [str(py), '-c', 'import sys'])        # 2. health-checked
        self.assertEqual(calls[2][0], str(py)); self.assertEqual(calls[2][-1], '--reinstall')   # 3. re-run inside, args kept

    def test_a_broken_venv_gets_a_clear_message_not_a_crash(self):
        py = launcher.venv_python_path(self.tmp / 'v'); py.parent.mkdir(parents=True); py.write_text('')
        said = []
        with mock.patch.object(launcher, 'in_venv', return_value=False), \
             mock.patch.object(launcher.subprocess, 'call', return_value=1), mock.patch.object(launcher, 'say', said.append):
            self.assertEqual(launcher.bootstrap_venv(set()), 1)
        self.assertTrue(any('broken' in m for m in said)); self.assertTrue(any('Delete' in m for m in said))

    def test_failure_to_create_is_reported(self):
        said = []
        with mock.patch.object(launcher, 'in_venv', return_value=False), \
             mock.patch.object(launcher.subprocess, 'call', return_value=1), mock.patch.object(launcher, 'say', said.append):
            self.assertEqual(launcher.bootstrap_venv(set()), 1)
        self.assertTrue(any('could not create' in m for m in said))

    def test_really_creates_a_venv_and_runs_python_inside_it(self):
        """No mocks: builds a real virtual environment and checks the interpreter inside it works."""
        with mock.patch.object(launcher, 'in_venv', return_value=False):
            rc = launcher.bootstrap_venv(set(), run=False)
        self.assertEqual(rc, 0)
        py = launcher.venv_python_path(self.tmp / 'v')
        self.assertTrue(py.exists())
        out = subprocess.run([str(py), '-c', 'import sys; print(sys.prefix != sys.base_prefix)'],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), 'True')


if __name__ == '__main__':
    unittest.main()
