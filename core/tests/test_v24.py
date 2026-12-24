"""v2.4: Low-RAM mode, update window without the empty details box, no gap under the live stage, health legend."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import app
import devicecare
import engine
import guards
import memtrim


class PrefsTests(unittest.TestCase):
    def test_defaults_and_sanitising(self):
        d = devicecare.sanitize_prefs({})
        self.assertFalse(d['low_ram'])
        self.assertEqual(d['idle_min'], 10)
        p = devicecare.sanitize_prefs({'low_ram': True, 'idle_min': 'After 30 minutes'})
        self.assertTrue(p['low_ram'])
        self.assertEqual(p['idle_min'], 30)
        bad = devicecare.sanitize_prefs({'low_ram': 'yes', 'idle_min': 'soon'})
        self.assertFalse(bad['low_ram'])
        self.assertEqual(bad['idle_min'], 10)

    def test_invalid_value_keeps_previous_setting(self):
        care = devicecare.Care()
        care.configure(Path(tempfile.mkdtemp()))
        care.set_prefs(low_ram=True, idle_min=5)
        care.set_prefs(low_ram='maybe', idle_min='never ever')
        self.assertTrue(care.prefs['low_ram'])
        self.assertEqual(care.prefs['idle_min'], 5)


class MemtrimTests(unittest.TestCase):
    def setUp(self):
        memtrim._STATE.update(last_trim=0.0, last_activity=time.monotonic(), trims=0, freed=0, idle_unloads=0)

    def _prefs(self, **kw):
        base = dict(devicecare.DEFAULT_PREFS)
        base.update(kw)
        return mock.patch.object(devicecare, 'CARE', mock.Mock(prefs=base))

    def test_off_by_default_does_nothing(self):
        with self._prefs(low_ram=False):
            memtrim.maybe_trim()
            memtrim.on_job_end('x')
        self.assertEqual(memtrim.stats()['trims'], 0)

    def test_on_trims_but_is_rate_limited(self):
        with self._prefs(low_ram=True), mock.patch.object(memtrim, '_os_trim', return_value=True) as ot:
            memtrim.maybe_trim()
            memtrim.maybe_trim()                    # within MIN_GAP_S -> skipped
            self.assertEqual(ot.call_count, 1)
            memtrim.on_job_end('merge')             # end of a job always trims
            self.assertEqual(ot.call_count, 2)

    def test_job_end_hook_runs_after_the_lock_is_released(self):
        seen = []
        lock = guards.JobLock()
        with mock.patch.object(guards, 'JOB_END_HOOKS', [lambda n: seen.append((n, lock.busy))]):
            with lock.acquire('demo'):
                pass
        self.assertEqual(seen, [('demo', False)])

    def test_failing_hook_never_breaks_a_job(self):
        lock = guards.JobLock()
        with mock.patch.object(guards, 'JOB_END_HOOKS', [lambda n: 1 / 0]):
            with lock.acquire('demo'):
                pass
        self.assertFalse(lock.busy)

    def test_idle_due(self):
        with self._prefs(low_ram=True, idle_min=5):
            self.assertFalse(memtrim.idle_due())
            memtrim._STATE['last_activity'] = time.monotonic() - 301
            self.assertTrue(memtrim.idle_due())
        with self._prefs(low_ram=True, idle_min=0):
            self.assertFalse(memtrim.idle_due())          # "Never"
        with self._prefs(low_ram=False, idle_min=5):
            self.assertFalse(memtrim.idle_due())

    def test_trim_returns_memory_on_linux(self):
        import sys
        if not sys.platform.startswith('linux') or memtrim.rss_bytes() is None:
            self.skipTest('needs Linux + psutil')
        blob = [bytearray(1024) for _ in range(200000)]      # ~200 MB of small blocks
        del blob
        r = memtrim.trim(force=True)
        self.assertTrue(r['ran'])
        self.assertLessEqual(r['after'], r['before'])

    def test_unload_idle_models_skips_empty_and_unloads_loaded(self):
        loaded = mock.Mock(pipe=object())
        empty = mock.Mock(pipe=None)
        with mock.patch.object(app, '_SESSIONS', {'a': loaded, 'b': empty}):
            n = app._unload_idle_models()
        self.assertEqual(n, 1)
        loaded.unload.assert_called_once()
        empty.unload.assert_not_called()

    def test_settings_handlers(self):
        care = mock.Mock(prefs=dict(devicecare.DEFAULT_PREFS))
        with mock.patch.object(devicecare, 'CARE', care):
            upd = app.on_mem(True, 'After 5 minutes')
            care.set_prefs.assert_called_with(low_ram=True, idle_min=5)
            self.assertTrue(upd['visible'])
            care.prefs.update(low_ram=True, idle_min=30)
            on, drop = app.load_mem()
            self.assertTrue(on)
            self.assertEqual(drop['value'], 'After 30 minutes')


class SmallFixTests(unittest.TestCase):
    def test_update_window_has_no_empty_details_box(self):
        import updater
        src = Path(updater.__file__).read_text(encoding='utf-8')
        self.assertNotIn('mb-upd-logbtn', src)
        self.assertNotIn('Show details', src)

    def test_empty_gallery_hidden_only_while_running(self):
        self.assertFalse(app._gallery_update([], True)['visible'])
        self.assertTrue(app._gallery_update([], False)['visible'])
        self.assertTrue(app._gallery_update([('x', 'y')], True)['visible'])

    def test_health_report_explains_the_percentages(self):
        rep = {'rows': [{'block': 'IN00', 'status': 'ok', 'vs_min': 1.01}], 'zeroed': [], 'flagged': 0}
        out = engine.format_health_markdown(rep)
        self.assertIn('101%', out)
        self.assertIn('About 100% is healthy', out)
        self.assertIn('Size vs weaker parent', out)

    def test_memory_card_is_built(self):
        demo = app.build_app()
        labels = [getattr(b, 'label', None) for b in demo.blocks.values()]
        self.assertIn('Reduce heavy RAM use', labels)


if __name__ == '__main__':
    unittest.main()
