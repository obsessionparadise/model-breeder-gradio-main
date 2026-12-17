"""Update check (updates.py) and its About-window wiring."""
import asyncio
import json
import unittest
from unittest import mock

import dialogs
import updates


def rel(tag, **kw):
    d = {'tag_name': tag, 'name': tag, 'body': 'notes', 'draft': False, 'prerelease': False,
         'html_url': f'https://github.com/o/r/releases/tag/{tag}', 'zipball_url': f'https://api.github.com/repos/o/r/zipball/{tag}',
         'assets': [], 'published_at': '2026-12-17T10:00:00Z'}
    d.update(kw)
    return d


def run_check(releases, code=200, current='2.0'):
    return updates.check(current, 'o/r', fetch=lambda url: (code, releases), use_cache=False)


class VersionTests(unittest.TestCase):
    def test_parse_and_compare(self):
        self.assertEqual(updates.parse_version('v2.0'), (2, 0, 0, 1))
        self.assertIsNone(updates.parse_version('nightly'))
        self.assertTrue(updates.is_newer('v2.1', '2.0'))
        self.assertTrue(updates.is_newer('2.0.1', '2.0'))
        self.assertFalse(updates.is_newer('v2.0', '2.0'))
        self.assertFalse(updates.is_newer('v1.9', '2.0'))
        self.assertFalse(updates.is_newer('v2.0-beta', '2.0'))      # a beta never counts as newer than its own release
        self.assertTrue(updates.is_newer('v2.0', '2.0-beta'))
        self.assertFalse(updates.is_newer('garbage', '2.0'))


class CheckTests(unittest.TestCase):
    def test_update_found_with_asset_zip(self):
        out = run_check([rel('v2.1', assets=[{'name': 'mb.zip', 'browser_download_url': 'https://github.com/o/r/releases/download/v2.1/mb.zip'}])])
        self.assertEqual(out['status'], 'update')
        self.assertEqual(out['latest'], '2.1')
        self.assertTrue(out['download'].endswith('/mb.zip'))

    def test_falls_back_to_source_zip(self):
        self.assertIn('/zipball/v2.1', run_check([rel('v2.1')])['download'])

    def test_up_to_date_and_prerelease_counts(self):
        self.assertEqual(run_check([rel('v2.0', prerelease=True)])['status'], 'current')
        self.assertEqual(run_check([rel('v2.2', prerelease=True), rel('v2.0')])['status'], 'update')

    def test_drafts_ignored_and_newest_wins(self):
        out = run_check([rel('v3.0', draft=True), rel('v2.1'), rel('v2.5')])
        self.assertEqual(out['latest'], '2.5')

    def test_none_when_no_releases(self):
        self.assertEqual(run_check([])['status'], 'none')
        self.assertEqual(run_check(None, code=404)['status'], 'none')

    def test_errors_never_raise(self):
        self.assertEqual(run_check(None, code=403)['reason'], 'rate')
        self.assertEqual(run_check(None, code=500)['reason'], 'offline')

        def boom(url):
            raise OSError('no network')
        self.assertEqual(updates.check('2.0', 'o/r', fetch=boom, use_cache=False)['reason'], 'offline')

    def test_foreign_links_are_dropped(self):
        out = run_check([rel('v2.1', html_url='https://evil.example/x', zipball_url='http://github.com/x',
                             assets=[{'name': 'a.zip', 'browser_download_url': 'https://evil.example/a.zip'}])])
        self.assertEqual(out['download'], '')
        self.assertEqual(out['page'], '')

    def test_result_is_cached(self):
        updates._cache.clear()
        calls = []

        def fetch(url):
            calls.append(url)
            return 200, [rel('v2.0')]
        updates.check('2.0', 'o/r', fetch=fetch)
        updates.check('2.0', 'o/r', fetch=fetch)
        self.assertEqual(len(calls), 1)
        updates._cache.clear()


class RouteAndUiTests(unittest.TestCase):
    def _call(self, path, method='GET'):
        sent = []

        async def app(scope, receive, send):
            sent.append(('inner', scope['path']))

        async def send(msg):
            sent.append(msg)
        asyncio.run(updates.UpdateRoute(app)({'type': 'http', 'path': path, 'method': method}, None, send))
        return sent

    def test_route_answers_json_and_passes_other_paths(self):
        with mock.patch.object(updates, 'check', return_value={'status': 'current'}):
            sent = self._call('/mb-update/check')
        self.assertEqual(sent[0]['status'], 200)
        self.assertEqual(json.loads(sent[1]['body']), {'status': 'current'})
        self.assertEqual(self._call('/other'), [('inner', '/other')])
        self.assertEqual(self._call('/mb-update/check', 'POST')[0]['status'], 405)

    def test_about_has_update_section_and_app_installs_route_after_lock(self):
        p = dialogs.about_payload()
        for k in ('h', 'check', 'checking', 'current', 'available', 'now', 'download', 'notes', 'how', 'offline', 'rate', 'none'):
            self.assertIn(k, p['u'])
        with open('app.py', encoding='utf-8') as f:
            src = f.read()
        self.assertLess(src.index('security.LockGate'), src.index('updates.UpdateRoute'))

    def test_update_strings_are_translated(self):
        import i18n
        t = i18n.table()
        for k in dialogs.about_payload()['u'].values():
            self.assertIn(i18n.norm(k.replace('{}', '{}')), t, k)


if __name__ == '__main__':
    unittest.main()
