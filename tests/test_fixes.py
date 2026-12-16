"""Regression tests for the second audit round (leaks, stuck jobs, Windows paths, GPU probe, ...)."""
import os, tempfile, threading, time, unittest
from pathlib import Path
from unittest import mock

_TMP = tempfile.mkdtemp(prefix='mb_fix_')
os.environ.setdefault('MODEL_BREEDER_DIR', _TMP)

import torch
from safetensors.torch import save_file

import engine, guards
from tests._helpers import make_ckpt, noop


class JobLockEscapeHatch(unittest.TestCase):
    def test_force_release_frees_a_stuck_job_and_ignores_its_late_release(self):
        lock, gate, started = guards.JobLock(), threading.Event(), threading.Event()

        def stuck():                              # ignores cancellation, like a hung download
            with lock.acquire('stuck'):
                started.set(); gate.wait(10)
        t = threading.Thread(target=stuck, daemon=True); t.start(); started.wait(2)
        self.assertTrue(lock.busy)
        self.assertIsNone(lock.cancel_pending_seconds())
        lock._token = guards.CancelToken(); lock.cancel_current()
        time.sleep(0.05); self.assertGreater(lock.cancel_pending_seconds(), 0)
        self.assertTrue(lock.force_release()); self.assertFalse(lock.busy)
        with lock.acquire('new job'):             # the app is usable again...
            self.assertTrue(lock.busy)
            gate.set(); t.join(2)                 # ...and the abandoned worker finishing late must NOT release it
            self.assertTrue(lock.busy, 'late release of an abandoned job freed the NEW job\'s lock')
        self.assertFalse(lock.busy)

    def test_force_release_on_idle_lock_is_a_noop(self):
        self.assertFalse(guards.JobLock().force_release())

    def test_elapsed(self):
        lock = guards.JobLock()
        self.assertIsNone(lock.elapsed)
        with lock.acquire('x'):
            self.assertGreaterEqual(lock.elapsed, 0)


class WindowsLongPaths(unittest.TestCase):
    def test_risk_only_on_windows_without_long_paths_and_with_long_cache(self):
        long_cache = 'C:\\Users\\a-very-long-user-name\\AppData\\Local\\some\\deeply\\nested\\folders\\for\\huggingface\\model\\cache\\location\\on\\this\\machine\\hub'
        r = guards.windows_long_path_risk(long_cache, 'Tongyi-MAI/Z-Image-Turbo', os_name='nt', long_paths_enabled=False)
        self.assertIsNotNone(r); self.assertIn('HF_HOME', r[1])
        self.assertIsNone(guards.windows_long_path_risk(long_cache, None, os_name='nt', long_paths_enabled=True))
        self.assertIsNone(guards.windows_long_path_risk('C:\\hf', None, os_name='nt', long_paths_enabled=False))
        self.assertIsNone(guards.windows_long_path_risk(long_cache, None, os_name='posix'))


class GpuProbeDoesNotStartCuda(unittest.TestCase):
    def test_status_uses_nvidia_smi_not_torch_until_cuda_is_initialised(self):
        guards._SMI.update(t=-100.0, val=None)
        with mock.patch.object(torch.cuda, 'is_initialized', return_value=False), \
             mock.patch.object(torch.cuda, 'mem_get_info', side_effect=AssertionError('CUDA context created!')), \
             mock.patch.object(torch.cuda, 'get_device_name', side_effect=AssertionError('CUDA context created!')), \
             mock.patch.object(guards.shutil, 'which', return_value=None):
            guards.gpu_status()                     # must not raise: torch.cuda.* never touched

    def test_status_parses_nvidia_smi(self):
        guards._SMI.update(t=-100.0, val=None)
        fake = mock.Mock(returncode=0, stdout='NVIDIA GeForce RTX 4070, 11000, 12282\n')
        with mock.patch.object(torch.cuda, 'is_initialized', return_value=False), \
             mock.patch.object(guards.shutil, 'which', return_value='nvidia-smi'), \
             mock.patch.object(guards.subprocess, 'run', return_value=fake):
            st = guards.gpu_status()
        self.assertEqual(st['name'], 'NVIDIA GeForce RTX 4070'); self.assertEqual(st['total'], 12282 * 1024 ** 2)
        guards._SMI.update(t=-100.0, val=None)


class HeaderCacheIsSmall(unittest.TestCase):
    def test_cache_holds_a_classification_not_key_lists(self):
        d = Path(tempfile.mkdtemp())
        sd = {f'model.diffusion_model.input_blocks.{i}.1.transformer_blocks.{j}.attn1.to_q.weight': torch.zeros(1)
              for i in range(100) for j in range(12)}
        for i in range(20):
            save_file(sd, str(d / f'm{i}.safetensors'))
        engine._classify_cached.cache_clear()
        import tracemalloc
        tracemalloc.start()
        for f in d.glob('*.safetensors'):
            engine.is_lora_file(f); engine.is_vae_file(f)
        held, _ = tracemalloc.get_traced_memory(); tracemalloc.stop()
        self.assertLess(held, 200_000, f'cache holds {held} bytes for 20 files')
        self.assertEqual(len(engine.peek_keys(d / 'm0.safetensors')), 1200)        # peek_keys still works, uncached


class OptionalPreflight(unittest.TestCase):
    def test_quick_mode_skips_the_input_scan_but_the_output_is_still_checked(self):
        d = Path(tempfile.mkdtemp())
        make_ckpt(d / 'a.safetensors', 1); make_ckpt(d / 'b.safetensors', 2)
        for pre, expect_skip in ((True, False), (False, True)):
            logs = []
            engine.merge_checkpoints(d / 'a.safetensors', d / 'b.safetensors', None, 0.5, 0, d / f'o{pre}.safetensors',
                                     True, None, [1.0] * 20, noop, logs.append, preflight=pre)
            self.assertEqual(any('pre-scan skipped' in l for l in logs), expect_skip)
            self.assertTrue(any('Post-flight' in l for l in logs))
            self.assertTrue((d / f'o{pre}.safetensors').exists())


class AppLevelFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app
        cls.app = app

    def test_gradio_cache_lives_inside_the_workspace(self):
        self.assertTrue(str(self.app._CACHE_DIR).startswith(str(self.app.DATA_DIR)))
        self.assertEqual(os.environ['GRADIO_TEMP_DIR'], str(self.app._CACHE_DIR))

    def test_stale_cache_is_purged(self):
        app = self.app
        old, new = app._CACHE_DIR / 'old_dir', app._CACHE_DIR / 'new.png'
        old.mkdir(); (old / 'x').write_bytes(b'1'); new.write_bytes(b'1')
        os.utime(old, (time.time() - 3 * 86400,) * 2)
        self.assertGreaterEqual(app._purge_old_cache(), 1)
        self.assertFalse(old.exists()); self.assertTrue(new.exists())

    def test_closing_a_tab_frees_its_model(self):
        app = self.app
        s = engine.ImageGenSession(); s.pipe = object(); s.kind = 'diffusers_repo'
        app._SESSIONS['hash-1'] = s
        app._on_tab_closed(mock.Mock(session_hash='hash-1'))
        for _ in range(60):
            if s.pipe is None: break
            time.sleep(0.05)
        self.assertIsNone(s.pipe, 'model still resident after its tab closed')
        self.assertNotIn('hash-1', app._SESSIONS)

    def test_unload_waits_for_a_running_job_instead_of_pulling_the_model_out(self):
        app = self.app
        s = engine.ImageGenSession(); s.pipe = object(); s.kind = 'diffusers_repo'
        with guards.JOB_LOCK.acquire('busy generating'):
            app._unload_when_idle(s)
            time.sleep(1.4)
            self.assertIsNotNone(s.pipe, 'unloaded while a job held the lock')
        for _ in range(80):
            if s.pipe is None: break
            time.sleep(0.05)
        self.assertIsNone(s.pipe)

    def test_stop_escalates_to_force_release(self):
        app = self.app
        toasts = []
        gate, started = threading.Event(), threading.Event()

        def stuck():
            with guards.JOB_LOCK.acquire('hung', guards.CancelToken()):
                started.set(); gate.wait(15)
        t = threading.Thread(target=stuck, daemon=True); t.start(); started.wait(2)
        with mock.patch.object(app, '_toast', side_effect=lambda k, m: toasts.append((k, m))), \
             mock.patch.object(app, 'FORCE_AFTER_S', 0.2):
            app.stop_job()                               # 1st press: polite cancel
            self.assertTrue(guards.JOB_LOCK.busy)
            time.sleep(0.4)
            app.stop_job()                               # 2nd press: job ignored it -> force
        self.assertFalse(guards.JOB_LOCK.busy)
        self.assertTrue(any('abandoned' in m for _, m in toasts))
        gate.set(); t.join(2)

    def test_skipped_lora_modules_raise_a_visible_warning(self):
        app = self.app
        toasts = []
        log = 'Mapped 5 LoRA op(s), skipped 2 unmatched module(s)\n⚠ 2 LoRA module(s) did not match this checkpoint and were NOT applied (e.g. x).\n✓ Bake done: o.safetensors (1 MB)  ·  2 LoRA module(s) skipped'

        @app._progress_adapter(prog_idx=1, log_idx=0, btn_idx=3, run_label='Baking…', idle_label='Bake')
        def fake():
            yield log, 100, None, {'interactive': True}
        with mock.patch.object(app, '_toast', side_effect=lambda k, m: toasts.append((k, m))):
            list(fake())
        self.assertTrue(any(k == 'warn' and 'did not match' in m for k, m in toasts), toasts)

    def test_status_chips_show_elapsed_and_stuck_hint(self):
        import ui_parts
        with guards.JOB_LOCK.acquire('Checkpoint merge', guards.CancelToken()):
            self.assertIn('Working · Checkpoint merge', ui_parts.status_chips_html())
            guards.JOB_LOCK.cancel_current()
            self.assertIn('Stopping', ui_parts.status_chips_html())
            guards.JOB_LOCK._cancel_at -= 10
            self.assertIn('press Stop again', ui_parts.status_chips_html())


class RealDiffusersGeneration(unittest.TestCase):
    """Runs only where diffusers + transformers are importable (skipped otherwise)."""
    def test_generation_through_a_real_pipeline(self):
        try:
            import diffusers, transformers  # noqa: F401
            import doctor
        except Exception as e:
            self.skipTest(f'diffusers/transformers not usable here: {e}')
        with tempfile.TemporaryDirectory() as td:
            pipe = doctor._tiny_pipeline(Path(td))
            s = engine.ImageGenSession()
            s.pipe, s.kind, s.arch, s.device, s.dtype = pipe, 'legacy_single_file', 'sd15', 'cpu', torch.float32
            previews = []
            imgs = [i for _k, i, _n, _s in s.generate_stream('a b', 'c', 3, 5.0, 64, 64, 1, 1, 1, 'Euler a',
                                                           lambda p: None, noop, preview_cb=lambda im, i: previews.append(im))]
            self.assertEqual(len(imgs), 1); self.assertEqual(imgs[0].size, (64, 64)); self.assertTrue(previews)


if __name__ == '__main__':
    unittest.main()
