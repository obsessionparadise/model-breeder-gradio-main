"""v2.5: folder layout, system check, icons/shortcuts, Settings -> Updates (releases list)."""
import asyncio
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CORE = Path(__file__).resolve().parent.parent
REPO = CORE.parent
sys.path.insert(0, str(REPO / 'tools'))

import check_system as cs
import dialogs
import paths
import relpage
import updates


def rel(tag, **kw):
    d = {'tag_name': tag, 'name': tag, 'body': f'- notes of {tag}', 'draft': False, 'prerelease': False,
         'html_url': f'https://github.com/o/r/releases/tag/{tag}', 'zipball_url': f'https://api.github.com/repos/o/r/zipball/{tag}',
         'assets': [], 'published_at': '2026-12-17T10:00:00Z'}
    d.update(kw)
    return d


class LayoutTests(unittest.TestCase):
    def test_top_folder_only_holds_the_expected_files(self):
        allowed_py = {'app.py', 'dialogs.py', 'updates.py'}                 # shim + two stubs the old updater insists on
        for p in REPO.iterdir():
            if p.is_file() and p.suffix == '.py':
                self.assertIn(p.name, allowed_py, f'{p.name} belongs in core/ or tools/')
        for d in ('core', 'tools', 'docs', 'assets'):
            self.assertTrue((REPO / d).is_dir(), d)
        for f in ('webui.bat', 'webui.sh', 'check-system.bat', 'check-system.sh', 'requirements.txt', 'README.md', 'CHANGELOG.md'):
            self.assertTrue((REPO / f).is_file(), f)

    def test_root_stub_version_matches_core(self):
        stub = (REPO / 'dialogs.py').read_text(encoding='utf-8')
        self.assertEqual(re.search(r"APP_VERSION = '([^']+)'", stub).group(1), dialogs.APP_VERSION)
        self.assertNotIn('import', stub.replace('# ', ''))
        self.assertLess(len((REPO / 'updates.py').read_text(encoding='utf-8')), 600)

    def test_root_shim_forwards_to_core(self):
        src = (REPO / 'app.py').read_text(encoding='utf-8')
        self.assertIn("'core'", src); self.assertIn('run_path', src)
        r = subprocess.run([sys.executable, str(REPO / 'app.py'), '--help'], capture_output=True, text=True, timeout=120, cwd=tempfile.gettempdir())
        self.assertEqual(r.returncode, 0, r.stderr[-400:])
        self.assertIn('--port', r.stdout)

    def test_paths(self):
        self.assertEqual(paths.APP_ROOT, REPO); self.assertEqual(paths.CORE_DIR, CORE)
        self.assertEqual(paths.DEFAULT_DATA_DIR, REPO / 'model_breeder_data')

    def test_migration_removes_only_replaced_files(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / 'core' / 'tests').mkdir(parents=True); (root / 'tools').mkdir(); (root / 'docs').mkdir()
            (root / 'tests').mkdir(); (root / 'tests' / 'test_old.py').write_text('x')
            (root / 'core' / 'tests' / 'test_a.py').write_text('x')
            for n in ('engine.py', 'theme.py'):
                (root / n).write_text('old'); (root / 'core' / n).write_text('new')
            (root / 'boot.py').write_text('old')                           # no replacement in core/ -> must stay
            (root / 'launcher.py').write_text('old'); (root / 'tools' / 'launcher.py').write_text('new')
            (root / 'AUDIT.md').write_text('a'); (root / 'docs' / 'AUDIT.md').write_text('a')
            (root / 'app.py').write_text('shim'); (root / 'dialogs.py').write_text('stub'); (root / 'README.md').write_text('r')
            (root / 'model_breeder_data').mkdir(); (root / 'model_breeder_data' / 'engine.py').write_text('mine')
            out = paths.migrate_old_layout(root)
            self.assertCountEqual(out, ['engine.py', 'theme.py', 'launcher.py', 'tests/', 'AUDIT.md'])
            self.assertTrue((root / 'boot.py').exists())
            for keep in ('app.py', 'dialogs.py', 'README.md'):
                self.assertTrue((root / keep).exists(), keep)
            self.assertEqual((root / 'model_breeder_data' / 'engine.py').read_text(), 'mine')
            self.assertEqual(paths.migrate_old_layout(root), [])           # second run: nothing left to do

    def test_no_module_left_in_both_places(self):
        for p in (REPO).glob('*.py'):
            if p.name not in ('app.py', 'dialogs.py', 'updates.py'):
                self.fail(p.name)

    def test_workflow_runs_tests_from_core(self):
        y = (REPO / '.github' / 'workflows' / 'tests.yml').read_text(encoding='utf-8')
        self.assertIn('working-directory: core', y)

    def test_shell_launcher_uses_new_paths(self):
        sh = (REPO / 'webui.sh').read_text(encoding='utf-8')
        for frag in ('core/app.py', 'core/setup_workspace.py', 'core/doctor.py', 'tools/check_system.py', '--skip-check'):
            self.assertIn(frag, sh)
        self.assertNotRegex(sh, r'"\$PYTHON" app\.py')


class SystemCheckTests(unittest.TestCase):
    def test_python_rules(self):
        self.assertEqual(cs.check_python((3, 10, 1), True)[0].level, cs.FAIL)
        self.assertEqual(cs.check_python((3, 12, 4), True)[0].level, cs.OK)
        self.assertEqual(cs.check_python((3, 12, 4), False)[-1].level, cs.FAIL)
        self.assertEqual(cs.check_python((3, 14, 0), True)[0].level, cs.WARN)

    def test_disk_and_ram_thresholds(self):
        g = cs.GB
        self.assertEqual(cs.check_disk(Path('.'), 'd', free_bytes=2 * g).level, cs.FAIL)
        self.assertEqual(cs.check_disk(Path('.'), 'd', free_bytes=10 * g).level, cs.WARN)
        self.assertEqual(cs.check_disk(Path('.'), 'd', free_bytes=80 * g).level, cs.OK)
        self.assertEqual(cs.check_ram(2 * g).level, cs.FAIL)
        self.assertEqual(cs.check_ram(6 * g).level, cs.WARN)
        self.assertEqual(cs.check_ram(32 * g).level, cs.OK)
        self.assertEqual(cs.check_ram(None).level, cs.INFO)

    def test_os_rejects_32bit(self):
        self.assertEqual(cs.check_os('Linux', '6', 'i686').level, cs.FAIL)
        self.assertEqual(cs.check_os('Windows', '11', 'AMD64').level, cs.OK)

    def test_network_failure_blocks_only_when_installing(self):
        down = lambda url: 'no route'
        self.assertTrue(any(c.level == cs.FAIL for c in cs.check_network(False, probe=down, installing=True)))
        self.assertFalse(any(c.level == cs.FAIL for c in cs.check_network(False, probe=down, installing=False)))

    def test_verdict_and_gate_exit_code(self):
        fail = [cs.Check(cs.FAIL, 'x', 'bad', 'fix')]
        self.assertEqual(cs.verdict(fail)[0], 'fail')
        self.assertEqual(cs.verdict([cs.Check(cs.WARN, 'x')])[0], 'warn')
        self.assertEqual(cs.verdict([cs.Check(cs.OK, 'x')])[0], 'ok')
        with mock.patch.object(cs, 'run_checks', return_value=fail):
            self.assertEqual(cs.main(['--gate']), 2)
        with mock.patch.object(cs, 'run_checks', return_value=[cs.Check(cs.OK, 'x')]):
            self.assertEqual(cs.main(['--gate']), 0)

    def test_runs_standalone_without_third_party_libraries(self):
        r = subprocess.run([sys.executable, '-I', str(REPO / 'tools' / 'check_system.py'), '--offline'], capture_output=True, text=True, timeout=60)
        self.assertIn(r.returncode, (0, 2), r.stderr)
        self.assertIn('Python', r.stdout)

    def test_launcher_gates_the_first_install(self):
        import launcher
        self.assertIn('--check', launcher.split_launcher_flags(['--check'])[0])
        self.assertIn('--skip-check', launcher.split_launcher_flags(['--skip-check'])[0])
        self.assertIn('--shortcuts', launcher.split_launcher_flags(['--shortcuts'])[0])
        self.assertFalse(launcher.needs_first_install_check({'--skip-check'}))


class IconTests(unittest.TestCase):
    def test_icons_are_real_multisize_ico_files(self):
        from PIL import Image
        for n in ('model-breeder', 'check-system', 'settings'):
            raw = (REPO / 'assets' / f'{n}.ico').read_bytes()
            self.assertEqual(raw[:4], b'\x00\x00\x01\x00', n)
            self.assertIn((256, 256), Image.open(REPO / 'assets' / f'{n}.ico').info['sizes'])
            self.assertIn((16, 16), Image.open(REPO / 'assets' / f'{n}.ico').info['sizes'])

    def test_shortcut_script_points_at_existing_files(self):
        ps = (REPO / 'tools' / 'make_shortcuts.ps1').read_text(encoding='utf-8')
        for f in re.findall(r"'([\w-]+\.ico)'", ps):
            self.assertTrue((REPO / 'assets' / f).is_file(), f)
        for f in ('webui.bat', 'check-system.bat'):
            self.assertIn(f, ps)
            self.assertTrue((REPO / f).is_file())
        self.assertIn('IconLocation', ps)


class ReleasesTests(unittest.TestCase):
    def fetch_pages(self, pages):
        calls = []

        def f(url):
            calls.append(url)
            n = int(re.search(r'&page=(\d+)', url).group(1))
            return 200, pages[n - 1] if n <= len(pages) else []
        return f, calls

    def test_lists_everything_newest_first_and_marks_installed(self):
        data = [rel('v2.1', prerelease=True), rel('v2.5'), rel('v2.3'), rel('v2.4'), rel('nightly'), rel('v2.9', draft=True)]
        f, _ = self.fetch_pages([data])
        out = updates.releases('2.4', 'o/r', fetch=f, use_cache=False)
        self.assertEqual([r['version'] for r in out['releases']], ['2.5', '2.4', '2.3', '2.1'])
        self.assertEqual(out['latest']['version'], '2.5'); self.assertTrue(out['update']); self.assertEqual(out['source'], 'github')
        self.assertEqual([r['installed'] for r in out['releases']], [False, True, False, False])
        self.assertTrue(out['releases'][-1]['prerelease'])
        self.assertEqual(out['releases'][0]['notes'], '- notes of v2.5')

    def test_up_to_date_has_no_update(self):
        f, _ = self.fetch_pages([[rel('v2.5'), rel('v2.4')]])
        out = updates.releases('2.5', 'o/r', fetch=f, use_cache=False)
        self.assertFalse(out['update'])

    def test_follows_pagination(self):
        p1 = [rel(f'v1.{i}') for i in range(100)]
        f, calls = self.fetch_pages([p1, [rel('v2.0')]])
        out = updates.releases('2.0', 'o/r', fetch=f, use_cache=False)
        self.assertEqual(len(out['releases']), 101); self.assertEqual(len(calls), 2)

    def test_offline_falls_back_to_the_local_changelog(self):
        def boom(url):
            raise OSError('down')
        log = '# Changelog\n\n## 2.5\n- **New** thing\n\n## 2.1 \u2014 first public release (beta)\n- first\n'
        out = updates.releases('2.5', 'o/r', fetch=boom, use_cache=False, changelog=lambda: log)
        self.assertEqual(out['status'], 'offline'); self.assertEqual(out['source'], 'local'); self.assertFalse(out['update'])
        self.assertEqual([r['version'] for r in out['releases']], ['2.5', '2.1'])
        self.assertTrue(out['releases'][1]['prerelease']); self.assertTrue(out['releases'][0]['installed'])
        self.assertIn('New', out['releases'][0]['notes'])

    def test_rate_limit_is_reported_and_not_cached(self):
        updates._cache.clear()
        out = updates.releases('2.5', 'o/r', fetch=lambda u: (403, None), changelog=lambda: '## 2.5\n- x\n')
        self.assertEqual(out['status'], 'rate'); self.assertEqual(out['source'], 'local')
        self.assertFalse(any(k[0] == 'all' for k in updates._cache))

    def test_real_changelog_covers_every_version_since_the_first(self):
        vers = [r['version'] for r in updates.parse_changelog((REPO / 'CHANGELOG.md').read_text(encoding='utf-8'), dialogs.APP_VERSION)]
        for v in ('2.1', '2.2', '2.3', '2.4', dialogs.APP_VERSION):
            self.assertIn(v, vers)
        self.assertEqual(vers[0], dialogs.APP_VERSION)

    def test_unsafe_links_are_dropped(self):
        e = updates._entry(rel('v3.0', html_url='javascript:alert(1)', zipball_url='http://evil/x'), '2.5')
        self.assertEqual(e['page'], ''); self.assertEqual(e['download'], '')

    def _call(self, path, query=b''):
        sent = []

        async def app(scope, receive, send):
            sent.append('inner')

        async def send(m):
            sent.append(m)
        asyncio.run(updates.UpdateRoute(app)({'type': 'http', 'path': path, 'method': 'GET', 'query_string': query}, None, send))
        return sent

    def test_route_serves_releases_and_fresh_bypasses_cache(self):
        with mock.patch.object(updates, 'releases', return_value={'status': 'ok'}) as m:
            sent = self._call('/mb-update/releases', b'fresh=1')
            self.assertEqual(json.loads(sent[1]['body']), {'status': 'ok'})
            self.assertFalse(m.call_args[0][3])                                   # use_cache False
            self._call('/mb-update/releases')
            self.assertTrue(m.call_args[0][3])

    def test_updater_routes_leave_releases_to_updates_route(self):
        import updater
        sent = []

        async def inner(scope, receive, send):
            sent.append(scope['path'])

        async def send(m):
            pass
        r = updater.UpdaterRoutes(inner, mock.Mock())
        asyncio.run(r({'type': 'http', 'path': '/mb-update/releases', 'method': 'GET'}, None, send))
        self.assertEqual(sent, ['/mb-update/releases'])


class UpdatesPageTests(unittest.TestCase):
    def test_about_no_longer_has_the_updater(self):
        self.assertNotIn('mb-upd-btn', dialogs.DIALOG_JS)
        self.assertNotIn('/mb-update/check', dialogs.DIALOG_JS)
        self.assertIn('mb-upd-open', dialogs.DIALOG_JS)

    def test_settings_has_general_and_updates_sub_tabs(self):
        src = (CORE / 'app.py').read_text(encoding='utf-8')
        self.assertIn("gr.Tab('General', elem_id='mb-set-tab-general')", src); self.assertIn("gr.Tab('Updates', elem_id='mb-set-tab-updates')", src)
        self.assertIn("elem_id='mb-tab-settings'", src); self.assertIn('mb-rel-host', src)
        self.assertLess(src.index('security.LockGate'), src.index('updates.UpdateRoute'))
        self.assertIn('relpage.head_html', src)

    def test_page_script_is_safe_and_wired(self):
        h = relpage.head_html('2.5')
        self.assertEqual(h.lower().count('</script'), 1)
        self.assertIn('/mb-update/releases', h); self.assertNotIn('innerHTML', relpage.JS)
        self.assertIn("'https://github.com/'", relpage.JS)

    def test_all_page_strings_are_translated(self):
        import i18n
        t = i18n.table()
        for k in list(relpage.TEXT.values()) + list(dialogs.about_payload()['u'].values()) + [
                'General', 'Loading releases…',
                'The newest version, and every release since the first one. Click a version to read its notes.']:
            self.assertIn(i18n.norm(k), t, k)


if __name__ == '__main__':
    unittest.main()
