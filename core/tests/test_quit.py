"""Quit-app button: policy, confirmation handling and the process exit (os._exit is always mocked)."""
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import app


def _req(host):
    return SimpleNamespace(client=SimpleNamespace(host=host))


class QuitPolicy(unittest.TestCase):
    def setUp(self):
        self._saved = dict(app._QUIT_POLICY)
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        os.environ.pop('MODEL_BREEDER_ALLOW_QUIT', None)

    def tearDown(self):
        app._QUIT_POLICY.clear(); app._QUIT_POLICY.update(self._saved)
        self._env.stop()

    def test_local_only_app_allows_loopback(self):
        app._QUIT_POLICY.update(exposed=False, auth=False)
        self.assertTrue(app.quit_allowed('127.0.0.1')[0])
        self.assertTrue(app.quit_allowed('::1')[0])

    def test_local_only_app_refuses_a_foreign_client(self):
        app._QUIT_POLICY.update(exposed=False, auth=False)
        self.assertFalse(app.quit_allowed('192.168.1.50')[0])

    def test_exposed_without_login_is_refused_even_from_loopback(self):
        # a gradio.live / reverse-proxy visitor also arrives from 127.0.0.1
        app._QUIT_POLICY.update(exposed=True, auth=False)
        ok, why = app.quit_allowed('127.0.0.1')
        self.assertFalse(ok); self.assertIn('--auth', why)

    def test_exposed_with_login_is_allowed(self):
        app._QUIT_POLICY.update(exposed=True, auth=True)
        self.assertTrue(app.quit_allowed('8.8.8.8')[0])

    def test_env_override(self):
        app._QUIT_POLICY.update(exposed=True, auth=False)
        with mock.patch.dict(os.environ, {'MODEL_BREEDER_ALLOW_QUIT': '1'}):
            self.assertTrue(app.quit_allowed('8.8.8.8')[0])

    def test_default_policy_is_the_safe_one(self):
        with open('app.py', encoding='utf-8') as f:
            self.assertIn("_QUIT_POLICY = {'exposed': True, 'auth': False}", f.read())


class QuitHandler(unittest.TestCase):
    def setUp(self):
        self._saved = dict(app._QUIT_POLICY)
        app._QUIT_POLICY.update(exposed=False, auth=False)
        os.environ.pop('MODEL_BREEDER_ALLOW_QUIT', None)

    def tearDown(self):
        app._QUIT_POLICY.clear(); app._QUIT_POLICY.update(self._saved)

    def test_cancelled_dialog_does_nothing(self):
        with mock.patch.object(app.threading, 'Timer') as timer:
            for v in ('', 'false', False, None):
                app.quit_app(v, _req('127.0.0.1'))
        timer.assert_not_called()

    def test_refused_client_does_not_schedule_exit(self):
        with mock.patch.object(app.threading, 'Timer') as timer, mock.patch.object(app, '_toast') as toast:
            app.quit_app('true', _req('10.0.0.9'))
        timer.assert_not_called(); toast.assert_called_once()

    def test_confirmed_quit_cancels_job_and_schedules_exit(self):
        with mock.patch.object(app.threading, 'Timer') as timer, \
             mock.patch.object(app.guards.JOB_LOCK, 'cancel_current') as cancel:
            html_out, timer_update = app.quit_app('true', _req('127.0.0.1'))
        cancel.assert_called_once()
        timer.assert_called_once()
        self.assertEqual(timer.call_args.args[0], app.QUIT_DELAY_S)
        self.assertIs(timer.call_args.args[1], app._terminate_process)
        timer.return_value.start.assert_called_once()
        self.assertIn('stopped', html_out)

    def test_terminate_frees_gpu_then_exits(self):
        with mock.patch.object(app.guards, 'release_gpu_memory') as rel, \
             mock.patch.object(app.os, '_exit') as ex:
            app._terminate_process()
        rel.assert_called_once(); ex.assert_called_once_with(0)

    def test_terminate_exits_even_if_cleanup_fails(self):
        with mock.patch.object(app.guards, 'release_gpu_memory', side_effect=RuntimeError('boom')), \
             mock.patch.object(app.os, '_exit') as ex:
            app._terminate_process()
        ex.assert_called_once_with(0)


class QuitWiring(unittest.TestCase):
    def test_main_sets_the_policy_and_buttons_exist(self):
        with open('app.py', encoding='utf-8') as f:
            src = f.read()
        self.assertIn('_QUIT_POLICY.update(exposed=', src)
        self.assertIn("elem_id='mb-quit'", src)
        self.assertIn("mbDialog.confirm(", src)
        self.assertIn("title: 'Quit Model Breeder?'", src)


if __name__ == '__main__':
    unittest.main()
