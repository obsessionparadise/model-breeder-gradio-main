"""v3.0: automatic restart hand-over, the notification sound setting, and the hub handlers in the app."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dialogs  # noqa: E402
import settings  # noqa: E402
import sound_js  # noqa: E402
import updater  # noqa: E402


class Restart(unittest.TestCase):
    def ready(self, root):
        u = updater.Updater(Path(root))
        u.s.update(phase='ready', restart='ready', to='3.1')
        u.exit_fn = lambda: None
        return u

    def test_new_tab_only_for_a_local_unlocked_browser(self):
        for local, locked, colab, want in ((True, False, False, '1'), (False, False, False, '0'),
                                           (True, True, False, '0'), (True, False, True, '0')):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(updater, 'spawn_replacement') as sp, \
                    mock.patch.object(updater.threading, 'Timer'):
                u = self.ready(d)
                u.lock_fn, u.in_colab = (lambda: locked), colab
                self.assertTrue(u.restart(local)['ok'])
                self.assertEqual(sp.call_args[0][3], {'MB_UPDATED': '3.1', 'MB_UPDATE_TAB': want})

    def test_a_running_job_blocks_the_restart(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(updater, 'spawn_replacement') as sp:
            u = self.ready(d)
            u.busy_fn = lambda: True
            self.assertEqual(u.restart(True), {'ok': False, 'code': 'busy'})
            sp.assert_not_called()
            self.assertEqual(u.snapshot()['phase'], 'ready')

    def test_open_after_update(self):
        opened = []

        class Ok:
            def open(self, url, timeout=0):
                return mock.MagicMock()

        with mock.patch.object(updater.urllib.request, 'build_opener', return_value=Ok()):
            self.assertTrue(updater.open_after_update(lambda: 'http://0.0.0.0:7860/', '3.0', opened.append,
                                                      sleep=lambda s: None))
        self.assertEqual(opened, ['http://127.0.0.1:7860/?mb_updated=3.0'])
        self.assertFalse(updater.open_after_update(lambda: None, '3.0', opened.append, timeout=0.01,
                                                   sleep=lambda s: None))

    def test_screen_script(self):
        h = updater.head_html()
        for part in ('mb_updated', 'BroadcastChannel', 'holdGradio', 'mb-upd-dna', f'var VER="{dialogs.APP_VERSION}"'):
            self.assertIn(part, h)
        self.assertEqual(h.lower().count('</script'), 1)


class Sound(unittest.TestCase):
    def test_setting(self):
        s = settings.sanitize({})
        self.assertEqual((s['sound'], s['volume']), (True, 'Normal'))
        s = settings.sanitize({'sound': False, 'volume': 'Deafening'})
        self.assertEqual((s['sound'], s['volume']), (False, 'Normal'))
        self.assertEqual(sound_js.head_html().count('</script'), 1)


class HubHandlers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        with mock.patch.dict(os.environ, {'MODEL_BREEDER_DIR': cls.tmp.name}):
            import app
        cls.app = app

    def test_keys_are_never_sent_back(self):
        app = self.app
        with tempfile.TemporaryDirectory() as d, mock.patch.object(app, 'DATA_DIR', Path(d)):
            status, civ, hf, notice = app.hub_save_keys('supersecretkey1234', '')
            self.assertEqual((civ, hf), ('', ''))
            self.assertIn('1234', status)
            self.assertNotIn('supersecret', status + notice)
            app.hub_forget_keys()
            self.assertIn('not saved', app.hub_keys_status())

    def test_download_reports_errors_as_text(self):
        out = list(self.app.hub_download('https://huggingface.co/a/b', 'Auto-detect (recommended)', '', ''))
        self.assertEqual(len(out), 1)
        self.assertIn('one file', out[0][1])
        self.assertIn('Nothing is downloading', self.app.hub_stop())


if __name__ == '__main__':
    unittest.main()
