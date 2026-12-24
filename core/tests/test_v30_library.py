"""v3.0 Library: bin icons on file rows, one-click delete goes through the same guarded path."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app
import ui_parts as ui


class Bins(unittest.TestCase):
    def test_rows_carry_escaped_bin_buttons_only_when_the_area_is_known(self):
        h = ui.library_html([('T', 'h', [('a"<b>.safetensors', 5)], 1, 'ckpt')])
        self.assertIn('class="mb-file-del"', h)
        self.assertIn('data-item="ckpt|a&quot;&lt;b&gt;.safetensors"', h)
        self.assertNotIn('mb-file-del', ui.library_html([('T', 'h', [('a', 1)])]))

    def test_one_click_delete_removes_only_listed_plain_files(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / 'in').mkdir()
            f = Path(t) / 'in' / 'x.safetensors'
            f.write_bytes(b'1')
            outside = Path(t) / 'keep.safetensors'
            outside.write_bytes(b'1')
            old = app.LIB_AREAS['ckpt']
            app.LIB_AREAS['ckpt'] = ('Checkpoints', f.parent)
            try:
                for bad in ('', 'ckpt|../keep.safetensors', 'nope|x.safetensors', 'ckpt|/etc/passwd'):
                    app.delete_one_library_file(bad)
                self.assertTrue(f.exists() and outside.exists())
                app.delete_one_library_file('ckpt|x.safetensors')
                self.assertFalse(f.exists())
                self.assertTrue(outside.exists())
            finally:
                app.LIB_AREAS['ckpt'] = old


if __name__ == '__main__':
    unittest.main()
