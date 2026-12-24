"""v2.7: slider with an emptied number box."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app


class SliderNone(unittest.TestCase):
    def test_none_becomes_default(self):
        s = app.MBSlider(-2, 2, value=1.0, step=0.05)
        self.assertEqual(s.get_block_name(), 'slider')
        self.assertEqual(s.preprocess(None), 1.0)
        self.assertEqual(s.preprocess(0.5), 0.5)
        self.assertEqual(app.MBSlider(0, 1, step=0.1).preprocess(None), 0)
        with self.assertRaises(Exception):
            s.preprocess(9)


if __name__ == '__main__':
    unittest.main()


class Icons(unittest.TestCase):
    def test_every_target_has_an_icon_and_the_ids_exist(self):
        import icons
        src = (Path(app.__file__)).read_text(encoding='utf-8')
        for sel, name in icons.TARGETS.items():
            self.assertIn(name, icons.ICONS, sel)
            self.assertTrue(icons.data_uri(name).startswith('data:image/svg+xml,'))
            if sel.startswith('#'):
                self.assertIn(f"elem_id='{sel[1:].replace('-button', '')}'", src, sel)
        css = icons.css()
        self.assertIn('mask:url("data:image/svg+xml', css)
        self.assertNotIn('#000"', css.replace('stroke%3D%22%23000%22', ''))     # colours are encoded, not raw

    def test_shortcuts_message_off_windows(self):
        import os
        if os.name != 'nt':
            self.assertIn('Windows feature', app.do_make_shortcuts(False))


class QuantDit(unittest.TestCase):
    def test_sensitive_tensors_stay_full_precision(self):
        import tempfile
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import engine
        from test_dit_merge import make
        for a, pre in (('krea2', ''), ('zimage', ''), ('anima', 'net.')):
            with tempfile.TemporaryDirectory() as t:
                make(Path(t) / 'm.safetensors', a, 1, pre)
                hdr = engine.sf_header(Path(t) / 'm.safetensors')
                plan = engine.quant_plan(hdr, 'fp8_e4m3', True)
                for k, v in plan.items():
                    if engine._dit_sensitive(k) or 'norm' in k:
                        self.assertFalse(v, (a, k))
                # and without the protection the same file would have some of them quantized or at least eligible
                free = engine.quant_plan(hdr, 'fp8_e4m3', False)
                self.assertTrue(sum(free.values()) >= sum(plan.values()))


class GeneratorRefusesDit(unittest.TestCase):
    def test_single_file_dit_gets_a_plain_message(self):
        import tempfile
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import engine
        from test_dit_merge import make
        with tempfile.TemporaryDirectory() as t:
            make(Path(t) / 'k.safetensors', 'krea2', 1, '')
            sess = engine.ImageGenSession()
            with self.assertRaisesRegex(ValueError, 'Krea 2 file'):
                sess.load(str(Path(t) / 'k.safetensors'), 'Euler', lambda m: None)
