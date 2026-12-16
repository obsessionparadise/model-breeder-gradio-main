"""Generator speed/memory modes. The planning logic is pure, so it is verified here without a GPU;
the load path is exercised with a fake CUDA environment and a fake pipeline."""
import unittest
from unittest import mock

import torch

import engine
from tests._helpers import noop

GB = 1024 ** 3


def plan(mode, need, largest, free, total, device='cuda'):
    return engine.plan_memory_strategy(mode, device, int(need * GB), int(largest * GB),
                                       None if free is None else int(free * GB),
                                       None if total is None else int(total * GB))


class Planner(unittest.TestCase):
    def test_auto_keeps_everything_on_gpu_when_it_fits(self):
        p = plan(engine.PERF_AUTO, 6, 4, 24, 24)
        self.assertEqual(p['offload'], 'none')
        self.assertFalse(p['attention_slicing'])
        self.assertTrue(p['fast_kernels'])

    def test_auto_offloads_only_when_needed_and_escalates(self):
        self.assertEqual(plan(engine.PERF_AUTO, 10, 5, 8, 8)['offload'], 'model')        # parts fit
        self.assertEqual(plan(engine.PERF_AUTO, 30, 24, 12, 12)['offload'], 'sequential')  # one part does not
        self.assertEqual(plan(engine.PERF_AUTO, 10, 5, 8, 8)['fast_kernels'], False)

    def test_every_mode_refuses_to_oom(self):
        for mode in engine.PERF_MODES:
            self.assertNotEqual(plan(mode, 30, 24, 12, 12)['offload'], 'none', mode)

    def test_low_and_lowest_vram(self):
        self.assertEqual(plan(engine.PERF_LOW, 4, 2, 24, 24)['offload'], 'model')
        self.assertEqual(plan(engine.PERF_LOW, 30, 24, 12, 12)['offload'], 'sequential')
        self.assertEqual(plan(engine.PERF_LOWEST, 4, 2, 24, 24)['offload'], 'sequential')
        self.assertTrue(plan(engine.PERF_LOW, 4, 2, 10, 10)['attention_slicing'])     # small card
        self.assertFalse(plan(engine.PERF_LOW, 4, 2, 24, 24)['attention_slicing'])

    def test_fastest_never_slices_attention(self):
        self.assertFalse(plan(engine.PERF_SPEED, 4, 2, 6, 6)['attention_slicing'])
        self.assertTrue(plan(engine.PERF_AUTO, 4, 2, 6, 6)['attention_slicing'])

    def test_cpu_and_unknown_inputs(self):
        self.assertEqual(plan(engine.PERF_SPEED, 4, 2, None, None, device='cpu'),
                         {'offload': 'none', 'attention_slicing': True, 'fast_kernels': False})
        self.assertEqual(plan('nonsense', 4, 2, None, None)['offload'], 'none')       # unknown mode -> Auto
        self.assertEqual(plan(engine.PERF_AUTO, 0, 0, 8, 8)['offload'], 'none')       # unknown size


class _Pipe:
    """Fake diffusers pipeline recording which memory hooks were used."""
    def __init__(self, fail=()):
        self.calls, self.fail = [], set(fail)
        self.unet = torch.nn.Linear(4, 4)
        self.vae = torch.nn.Linear(4, 4)
        self.components = {'unet': self.unet, 'vae': self.vae}

    def _rec(self, name):
        if name in self.fail:
            raise RuntimeError(f'{name} unsupported')
        self.calls.append(name)

    def to(self, dev): self._rec(f'to:{dev}'); return self
    def enable_model_cpu_offload(self): self._rec('model')
    def enable_sequential_cpu_offload(self): self._rec('sequential')
    def enable_attention_slicing(self): self._rec('slicing')


class LoadPath(unittest.TestCase):
    def load(self, pipe, mode, free_gb, total_gb):
        s = engine.ImageGenSession()
        logs = []
        with mock.patch.object(engine, 'detect_device', return_value=('cuda', torch.float16, 'FakeGPU')), \
             mock.patch.object(engine.guards, 'vram_info', return_value=(int(free_gb * GB), int(total_gb * GB))), \
             mock.patch.object(engine, '_pipeline_param_bytes', return_value=int(6 * GB)), \
             mock.patch.object(engine, '_largest_component_bytes', return_value=int(4 * GB)), \
             mock.patch.object(engine, 'detect_pipeline_arch', return_value='sd15'), \
             mock.patch.object(engine, 'set_scheduler'), \
             mock.patch.object(engine, '_enable_vae_savers'), \
             mock.patch.object(engine, '_apply_fast_kernels') as fk, \
             mock.patch.object(engine.guards, 'require_ram'), \
             mock.patch('diffusers.StableDiffusionPipeline.from_single_file', return_value=pipe, create=True):
            import tempfile, pathlib
            with tempfile.TemporaryDirectory() as td:
                f = pathlib.Path(td) / 'm.safetensors'
                f.write_bytes(b'x')
                s.load(str(f), 'Euler a', logs.append, arch_key='sd15', perf_mode=mode)
        return s, logs, fk

    def setUp(self):
        try:
            import diffusers  # noqa: F401
        except Exception as e:
            self.skipTest(f'diffusers not usable: {e}')

    def test_auto_resident_uses_fast_kernels(self):
        pipe = _Pipe()
        s, logs, fk = self.load(pipe, engine.PERF_AUTO, 24, 24)
        self.assertEqual(s.offload_kind, 'none')
        self.assertIn('to:cuda', pipe.calls)
        fk.assert_called_once()
        self.assertNotIn('offload', logs[-1])

    def test_lowest_uses_sequential_offload_and_reports_it(self):
        pipe = _Pipe()
        s, logs, fk = self.load(pipe, engine.PERF_LOWEST, 24, 24)
        self.assertEqual((s.offload_kind, s.offloaded), ('sequential', True))
        self.assertNotIn('to:cuda', pipe.calls)         # offload hooks own device placement
        fk.assert_not_called()
        self.assertTrue(logs[-1].startswith('✓') and 'sequential offload' in logs[-1])

    def test_failed_sequential_falls_back_to_model_offload_then_plain(self):
        s, _l, _f = self.load(_Pipe(fail={'sequential'}), engine.PERF_LOWEST, 24, 24)
        self.assertEqual(s.offload_kind, 'model')
        pipe = _Pipe(fail={'sequential', 'model'})
        s, logs, _f = self.load(pipe, engine.PERF_LOWEST, 24, 24)
        self.assertEqual(s.offload_kind, 'none')
        self.assertIn('to:cuda', pipe.calls)            # plain GPU load as the last resort
        self.assertTrue(any('unavailable' in l for l in logs))

    def test_unload_resets_state_and_bad_mode_is_auto(self):
        s, _l, _f = self.load(_Pipe(), 'garbage', 24, 24)
        self.assertEqual(s.perf_mode, engine.PERF_AUTO)
        s.unload()
        self.assertEqual(s.offload_kind, 'none')


if __name__ == '__main__':
    unittest.main()
