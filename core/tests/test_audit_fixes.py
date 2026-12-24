"""Regression tests for the full-audit round (see AUDIT.md)."""
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
_TMP = tempfile.mkdtemp()
os.environ.setdefault('MODEL_BREEDER_DIR', _TMP)
import engine  # noqa: E402
import guards  # noqa: E402

noop = lambda *a, **k: None  # noqa: E731


def raw_file(path, header, data=b'', declared_len=None):
    h = header if isinstance(header, bytes) else json.dumps(header).encode()
    Path(path).write_bytes(struct.pack('<Q', len(h) if declared_len is None else declared_len) + h + data)
    return Path(path)


class HeaderValidation(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def test_good_file_still_reads(self):
        save_file({'w': torch.zeros(4, 4)}, str(self.d / 'ok.safetensors'))
        self.assertIn('w', engine.sf_header(self.d / 'ok.safetensors'))

    def test_damaged_headers_give_value_errors(self):
        ent = lambda **kw: {'w': {'dtype': 'F16', 'shape': [4], 'data_offsets': [0, 8], **kw}}  # noqa: E731
        cases = {
            'neg_shape': (ent(shape=[-2, 4]), b'\0' * 16),
            'str_shape': (ent(shape=['a']), b'\0' * 8),
            'bad_offsets': (ent(data_offsets=[10, 2]), b'\0' * 16),
            'short_offsets': (ent(data_offsets=[0]), b'\0' * 16),
            'no_dtype': ({'w': {'shape': [4], 'data_offsets': [0, 8]}}, b'\0' * 8),
            'entry_not_dict': ({'w': 5}, b''),
            'meta_not_text': ({'__metadata__': {'a': 1}, **ent()}, b'\0' * 8),
        }
        for name, (hdr, data) in cases.items():
            p = raw_file(self.d / f'{name}.safetensors', hdr, data)
            with self.assertRaises(ValueError, msg=name):
                engine.sf_header(p)
            for op in (lambda: engine.convert_checkpoint_fp16(p, self.d / 'o.safetensors', noop, noop),
                       lambda: engine.quantize_checkpoint(p, self.d / 'o.safetensors', 'fp8_e4m3', noop, noop)):
                with self.assertRaises(ValueError, msg=name):
                    op()
            self.assertFalse((self.d / 'o.safetensors').exists())

    def test_truncated_file_is_named_as_such(self):
        p = raw_file(self.d / 't.safetensors', {'w': {'dtype': 'F32', 'shape': [8192], 'data_offsets': [0, 32768]}}, b'\0' * 10)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            engine.sf_header(p)

    def test_hostile_header_length_never_reaches_memory(self):
        save_file({'k': torch.zeros(4, 4)}, str(self.d / 'a.safetensors'))
        bad = raw_file(self.d / 'b.safetensors', b'{}', b'', declared_len=2 ** 62)
        for fn in (lambda: engine.blend_checkpoints(self.d / 'a.safetensors', bad, [0.5] * 20, self.d / 'o.safetensors',
                                                   True, noop, noop),
                   lambda: engine.bake_vae(bad, self.d / 'a.safetensors', self.d / 'o.safetensors', True, False, noop, noop),
                   lambda: engine.bake_lora_stage(bad, [(self.d / 'a.safetensors', 1.0)], [1.0] * 20,
                                                  self.d / 'o.safetensors', True, noop, noop)):
            with self.assertRaises((ValueError, RuntimeError)):
                fn()
        self.assertEqual(list(self.d.glob('o.*')), [])


class BlendAndMergeReporting(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)
        k = 'model.diffusion_model.input_blocks.1.1.proj.weight'
        self.k = k
        a = torch.randn(8, 8)
        a[0, 0] = float('nan')
        save_file({k: a, 'model.diffusion_model.only_a.weight': torch.randn(4, 4)}, str(self.d / 'a.safetensors'))
        save_file({k: torch.randn(8, 8)}, str(self.d / 'b.safetensors'))

    def tearDown(self):
        self._t.cleanup()

    def test_blend_sanitises_nan_on_copy_paths(self):
        # weight 0 -> the tensor is copied from A; a NaN there used to fail the job at post-flight
        out = self.d / 'o.safetensors'
        engine.blend_checkpoints(self.d / 'a.safetensors', self.d / 'b.safetensors', [0.0] * 20, out, True, noop, noop)
        from safetensors import safe_open
        with safe_open(str(out), 'pt') as f:
            for name in f.keys():
                self.assertTrue(torch.isfinite(f.get_tensor(name).float()).all(), name)

    def test_merge_reports_shape_mismatch_and_missing_c(self):
        k = self.k
        save_file({k: torch.randn(6, 6)}, str(self.d / 'm.safetensors'))
        save_file({k: torch.randn(8, 8)}, str(self.d / 'ok.safetensors'))
        logs = []
        engine.merge_checkpoints(self.d / 'ok.safetensors', self.d / 'm.safetensors', None, 0.5, 0, self.d / 'o1.safetensors',
                                 True, None, [1.0] * 20, noop, logs.append, preflight=False)
        self.assertTrue(any('different shape' in x for x in logs), logs)
        logs = []
        engine.merge_checkpoints(self.d / 'ok.safetensors', self.d / 'ok.safetensors', self.d / 'ok.safetensors', 0.5, 1,
                                 self.d / 'o2.safetensors', True, None, [1.0] * 20, noop, logs.append, preflight=False)
        self.assertFalse(any('not in Model C' in x for x in logs), logs)       # present in C -> no warning
        save_file({'other.weight': torch.randn(8, 8)}, str(self.d / 'c.safetensors'))
        logs = []
        engine.merge_checkpoints(self.d / 'ok.safetensors', self.d / 'b.safetensors', self.d / 'c.safetensors', 0.5, 1,
                                 self.d / 'o3.safetensors', True, None, [1.0] * 20, noop, logs.append, preflight=False)
        self.assertTrue(any('not in Model C' in x for x in logs), logs)

    def test_ties_without_c_is_not_warned_about(self):
        save_file({self.k: torch.randn(8, 8)}, str(self.d / 'ok.safetensors'))
        logs = []
        engine.merge_checkpoints(self.d / 'ok.safetensors', self.d / 'b.safetensors', None, 0.5, 8, self.d / 'o.safetensors',
                                 True, None, [1.0] * 20, noop, logs.append, beta=0.2, preflight=False)
        self.assertFalse(any('not in Model C' in x for x in logs), logs)


class FriendlyErrors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app
        cls.app = app

    def test_missing_file_is_short_and_has_no_path(self):
        e = FileNotFoundError(2, 'No such file or directory', str(self.app.DATA_DIR / 'input' / 'gone.safetensors'))
        msg = self.app._format_error(e)
        self.assertIn('gone.safetensors', msg)
        self.assertNotIn(str(self.app.DATA_DIR), msg)
        self.assertNotIn('Traceback', msg)

    def test_damaged_file_errors_are_friendly(self):
        from safetensors import SafetensorError
        for e in (SafetensorError('bad header'), json.JSONDecodeError('x', 'y', 0), struct.error('short')):
            msg = self.app._format_error(e)
            self.assertIn('not a valid or complete safetensors file', msg)
            self.assertNotIn('Traceback', msg)

    def test_workspace_path_is_scrubbed_everywhere(self):
        msg = self.app._format_error(ValueError(f'Bad thing at {self.app.DATA_DIR}/x'))
        self.assertNotIn(str(self.app.DATA_DIR), msg)
        try:
            raise KeyError(str(self.app.DATA_DIR))
        except KeyError as ke:
            self.assertNotIn(str(self.app.DATA_DIR), self.app._format_error(ke))

    def test_as_int_never_raises(self):
        for v in (None, '', 'x', float('inf'), float('nan'), -float('inf')):
            self.assertEqual(self.app._as_int(v, 7), 7)
        self.assertEqual(self.app._as_int('42'), 42)
        self.assertEqual(self.app._as_int(3.9), 3)

    def test_unknown_merge_label_is_a_clear_message(self):
        out = list(self.app.do_merge('a.safetensors', 'b.safetensors', '(none)', 'nonsense', 0.5, 0.2, '', 'epsilon',
                                     'epsilon', '(none)', '', True, False, '', False, '', 0))
        self.assertIn('merge method', out[-1][0])
        self.assertNotIn('Traceback', out[-1][0])

    def test_metadata_reader_hides_path(self):
        self.assertNotIn(str(self.app.DATA_DIR), self.app.do_read_metadata('nope.safetensors'))

    def test_stale_vae_bake_is_friendly(self):
        out = list(self.app.do_vae_bake('nope.safetensors', 'nope.safetensors', False, '', True))
        text = out[-1][0]
        self.assertNotIn('Traceback', text)
        self.assertNotIn(str(self.app.DATA_DIR), text)


class SessionRelease(unittest.TestCase):
    def test_failed_load_leaves_no_half_built_pipeline(self):
        s = engine.ImageGenSession()

        def half_load(*a, **k):
            s.pipe = object()                       # a new pipeline was started, then something failed
            raise ValueError('boom')

        with mock.patch.object(s, '_load_inner', half_load), self.assertRaises(ValueError):
            s.load('/x.safetensors', 'Euler', noop, arch_key='auto')
        self.assertIsNone(s.pipe)

    def test_load_refused_early_keeps_the_loaded_model(self):
        s = engine.ImageGenSession()
        loaded = s.pipe = object()
        with self.assertRaises(ValueError):
            s.load('/definitely/not/here.safetensors', 'Euler', noop, arch_key='auto')
        self.assertIs(s.pipe, loaded)


if __name__ == '__main__':
    unittest.main()
