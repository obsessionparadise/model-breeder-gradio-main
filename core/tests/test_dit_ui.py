"""v2.6: the architecture notice under the checkpoint pickers."""
import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app
from test_dit_merge import make


class ArchNotice(unittest.TestCase):
    def test_notice(self):
        with tempfile.TemporaryDirectory() as t:
            old = app.CHECKPOINTS_DIR
            app.CHECKPOINTS_DIR = Path(t)
            try:
                make(Path(t) / 'k.safetensors', 'krea2', 1, '')
                make(Path(t) / 'k2.safetensors', 'krea2', 2, '')
                make(Path(t) / 'z.safetensors', 'zimage', 1, '')
                self.assertIn('Krea 2', app.arch_notice_html('k.safetensors', 'k2.safetensors', '(none)'))
                self.assertIn('BF16', app.arch_notice_html('k.safetensors'))
                self.assertIn('cannot be merged', app.arch_notice_html('k.safetensors', 'z.safetensors'))
                self.assertEqual(app.arch_notice_html(None, '(none)', 'nope.safetensors'), '')
            finally:
                app.CHECKPOINTS_DIR = old


if __name__ == '__main__':
    unittest.main()
