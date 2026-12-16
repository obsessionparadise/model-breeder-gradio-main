"""Library → delete files: confirmation required, path-safe, never leaves the workspace folders."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import app
import dialogs


class LibraryDeleteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.dirs = {k: root / k for k in app.LIB_AREAS}
        for d in self.dirs.values():
            d.mkdir()
        patched = {k: (v[0], self.dirs[k]) for k, v in app.LIB_AREAS.items()}
        p = mock.patch.dict(app.LIB_AREAS, patched, clear=True)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)
        # library_view reads its own folders; the notice text is what these tests check
        q = mock.patch.object(app, 'library_view', return_value='<lib/>')
        q.start()
        self.addCleanup(q.stop)

    def make(self, area, name, data=b'x' * 10):
        f = self.dirs[area] / name
        f.write_bytes(data)
        return f

    def test_needs_confirmation(self):
        f = self.make('ckpt', 'a.safetensors')
        for c in ('', 'no', None, 'true'):
            app.delete_library_files(['ckpt|a.safetensors'], c)
        self.assertTrue(f.exists())

    def test_deletes_confirmed_files_and_reports(self):
        a, b = self.make('ckpt', 'a.safetensors'), self.make('lora', 'l.safetensors')
        keep = self.make('ckpt', 'keep.safetensors')
        lib, notice, upd = app.delete_library_files(['ckpt|a.safetensors', 'lora|l.safetensors'], 'yes')
        self.assertFalse(a.exists() or b.exists())
        self.assertTrue(keep.exists())
        self.assertIn('Deleted 2 files', notice)
        self.assertEqual(upd['value'], [])
        self.assertNotIn('ckpt|a.safetensors', [v for _l, v in upd['choices']])

    def test_rejects_traversal_and_foreign_paths(self):
        outside = Path(self.tmp.name) / 'outside.txt'
        outside.write_text('secret')
        for bad in ('ckpt|../outside.txt', 'ckpt|..\\outside.txt', f'ckpt|{outside}', 'nope|a', 'ckpt|', 'ckpt|.hidden',
                    'ckpt|README.md', '../x', 'ckpt|sub/a.safetensors', 'ckpt'):
            self.assertIsNone(app._resolve_lib_item(bad), bad)
        app.delete_library_files(['ckpt|../outside.txt'], 'yes')
        self.assertTrue(outside.exists())

    def test_never_follows_symlinks_or_touches_folders(self):
        target = Path(self.tmp.name) / 'target.bin'
        target.write_bytes(b'z')
        link = self.dirs['ckpt'] / 'link.safetensors'
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError):
            self.skipTest('symlinks unavailable')
        self.assertIsNone(app._resolve_lib_item('ckpt|link.safetensors'))
        (self.dirs['ckpt'] / 'folder').mkdir()
        self.assertIsNone(app._resolve_lib_item('ckpt|folder'))
        self.assertTrue(target.exists())

    def test_refuses_while_a_job_runs(self):
        f = self.make('ckpt', 'a.safetensors')
        with mock.patch.object(app.guards.JOB_LOCK.__class__, 'busy', new_callable=mock.PropertyMock, return_value=True):
            _lib, notice, _u = app.delete_library_files(['ckpt|a.safetensors'], 'yes')
        self.assertTrue(f.exists())
        self.assertIn('job is running', notice)

    def test_empty_selection_and_failures_are_reported(self):
        _l, notice, _u = app.delete_library_files([], 'yes')
        self.assertIn('Choose at least one', notice)
        f = self.make('ckpt', 'locked.safetensors')
        with mock.patch.object(Path, 'unlink', side_effect=PermissionError):
            _l, notice, _u = app.delete_library_files(['ckpt|locked.safetensors'], 'yes')
        self.assertIn('in use', notice)
        self.assertTrue(f.exists())

    def test_picker_lists_newest_first_with_sizes(self):
        self.make('ckpt', 'old.safetensors', b'1' * 2048)
        new = self.make('ckpt', 'new.safetensors')
        os.utime(self.dirs['ckpt'] / 'old.safetensors', (1, 1))
        labels = [l for l, _v in app.lib_delete_choices()]
        self.assertIn('new.safetensors', labels[0])
        self.assertTrue(any('old.safetensors' in l and 'MB' in l for l in labels))


class DialogTests(unittest.TestCase):
    def test_about_payload_is_complete_and_json_safe(self):
        import json
        a = dialogs.about_payload('C:\\data')
        for k in ('name', 'version', 'features', 'tips', 'system', 'footer', 'close', 'title', 'summary'):
            self.assertTrue(a[k], k)
        head = dialogs.head_html('C:\\data')
        self.assertNotIn('</script><', head.replace('</script>', '', 1).replace('</style>', ''))
        self.assertIn('window.mbDialog', head)
        json.dumps(a)

    def test_quit_uses_the_in_app_dialog_not_the_browser_one(self):
        src = Path(app.__file__).read_text(encoding='utf-8')
        self.assertIn('window.mbDialog.confirm', src)
        self.assertNotIn("js=\"() => confirm(", src)


if __name__ == '__main__':
    unittest.main()
