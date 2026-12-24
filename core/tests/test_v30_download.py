"""v3.0 download hub: link parsing, key handling across Civitai's two domains and storage redirects, resume,
checks. Real sites cannot be reached from the tests, so a fake transport plays them; one test uses a real local
HTTP server to exercise the real network code."""
import email.message
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import downloader as dl  # noqa: E402


def st_bytes(n=4096, fill=b'\x01'):
    head = json.dumps({'w': {'dtype': 'U8', 'shape': [n], 'data_offsets': [0, n]}}).encode()
    return struct.pack('<Q', len(head)) + head + fill * n


BLOB = st_bytes(3 * 1024 * 1024 + 7)
SHA = hashlib.sha256(BLOB).hexdigest()


def reply(status, body=b'', **headers):
    m = email.message.Message()
    for k, v in headers.items():
        m[k.replace('_', '-')] = v
    return dl.Response(status, m, io.BytesIO(body))


def ranged(data, headers, **extra):
    rng = headers.get('Range')
    if rng:
        start = int(rng.split('=')[1].rstrip('-'))
        return reply(206, data[start:], Content_Range=f'bytes {start}-{len(data) - 1}/{len(data)}',
                     Content_Length=str(len(data) - start), **extra)
    return reply(200, data, Content_Length=str(len(data)), **extra)


class Civitai:
    """civitai.com refuses (as for a mature model), civitai.red serves; the file sits on a signed storage URL."""

    def __init__(self, data=BLOB, com_status=404):
        self.data, self.com_status, self.calls = data, com_status, []

    def __call__(self, url, headers):
        self.calls.append((url, headers))
        host = dl._host(url)
        if host == 'storage.example':
            if 'Authorization' in headers:
                return reply(400, b'Only one auth mechanism allowed')
            return ranged(self.data, headers, ETag='"abc"',
                          Content_Disposition='attachment; filename="nice model.safetensors"')
        if host == 'civitai.com':
            return reply(self.com_status)
        if headers.get('Authorization') != 'Bearer KEY123':
            return reply(401)
        if '/api/v1/models/' in url:
            return reply(200, json.dumps({'type': 'LORA', 'modelVersions': [{'id': 77, 'name': 'v2', 'files': [
                {'name': 'nice model.safetensors', 'primary': True, 'type': 'Model',
                 'downloadUrl': 'https://civitai.com/api/download/models/77',
                 'hashes': {'SHA256': hashlib.sha256(self.data).hexdigest().upper()}}]}]}).encode())
        if '/api/download/models/77' in url:
            return reply(307, Location='https://storage.example/f/xyz?sig=1')
        return reply(404)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        self.folders = {a: self.data / 'input' / a for a in ('ckpt', 'lora', 'vae', 'other')}
        dl.TRUSTED_LOCAL.add('storage.example')

    def tearDown(self):
        dl.TRUSTED_LOCAL.discard('storage.example')
        self.tmp.cleanup()

    def run_dl(self, link, transport, keys=None, **kw):
        return list(dl.download(link, self.data, self.folders, keys or dl.Keys(), transport=transport, **kw))


class Links(unittest.TestCase):
    def test_forms(self):
        a = dl.parse_link('https://civitai.red/models/123/some-name?modelVersionId=456')
        self.assertEqual((a.kind, a.host, a.model_id, a.version_id), ('civitai', 'civitai.red', '123', '456'))
        b = dl.parse_link('www.civitai.green/api/download/models/9?type=Model&token=SECRET')
        self.assertEqual((b.host, b.version_id, b.token), ('civitai.com', '9', 'SECRET'))
        self.assertNotIn('SECRET', b.url)
        c = dl.parse_link('https://huggingface.co/org/repo/blob/main/sub/a.safetensors?download=true')
        self.assertIn('/org/repo/resolve/main/sub/a.safetensors', c.url)
        self.assertEqual(dl.parse_link('https://civitai.com.evil.example/models/1').kind, 'direct')

    def test_refused(self):
        for bad in ('', 'ftp://x/y', 'https://huggingface.co/org/repo', 'https://civitai.com/images/5',
                    'https://u:p@civitai.com/models/1', 'two links'):
            with self.assertRaises(dl.DownloadError):
                dl.parse_link(bad)

    def test_local_and_http_refused(self):
        for bad in ('https://127.0.0.1/a.safetensors', 'https://10.0.0.5/a.safetensors', 'http://example.com/a',
                    'https://localhost/a.safetensors', 'https://169.254.169.254/x'):
            with self.assertRaises(dl.DownloadError):
                dl.check_address(bad)

    def test_keys_only_for_their_site(self):
        k = dl.Keys('C', 'H')
        self.assertEqual(dl.auth_headers('https://civitai.red/x', k), {'Authorization': 'Bearer C'})
        self.assertEqual(dl.auth_headers('https://huggingface.co/x', k), {'Authorization': 'Bearer H'})
        for url in ('https://cdn-lfs.huggingface.co/x', 'https://civitai.com.evil.example/x',
                    'https://image.civitai.com/x', 'http://civitai.com/x'):
            self.assertEqual(dl.auth_headers(url, k), {}, url)
        with self.assertRaises(dl.DownloadError):
            dl.clean_key('abc\r\nX-Evil: 1')

    def test_key_store(self):
        with tempfile.TemporaryDirectory() as d:
            dl.save_keys(d, 'aaa', '')
            dl.save_keys(d, '', 'bbb')
            k = dl.load_keys(d)
            self.assertEqual((k.civitai, k.hf), ('aaa', 'bbb'))
            if os.name == 'posix':
                self.assertEqual((Path(d) / dl.KEYS_FILE).stat().st_mode & 0o077, 0)
            dl.forget_keys(d)
            self.assertEqual(dl.load_keys(d).civitai, '')


class Downloads(Base):
    def test_model_page_falls_back_and_never_sends_key_to_storage(self):
        site = Civitai()
        ev = self.run_dl('https://civitai.com/models/5', site, dl.Keys(civitai='KEY123'))
        done = ev[-1]
        self.assertEqual(done['stage'], 'done')
        self.assertEqual(done['path'], self.folders['lora'] / 'nice model.safetensors')
        self.assertEqual(done['path'].read_bytes(), BLOB)
        self.assertTrue(done['verified'])
        for url, h in site.calls:
            if 'storage.example' in url:
                self.assertNotIn('Authorization', h)
        self.assertEqual(list(dl.staging_dir(self.data).iterdir()), [])
        # second time: already there, no transfer
        again = self.run_dl('https://civitai.red/models/5', site, dl.Keys(civitai='KEY123'))[-1]
        self.assertTrue(again['already'])

    def test_missing_key_says_so(self):
        with self.assertRaises(dl.DownloadError) as c:
            self.run_dl('https://civitai.red/models/5', Civitai(com_status=401))
        self.assertIn('API key', str(c.exception))
        with self.assertRaises(dl.DownloadError) as c:
            self.run_dl('https://civitai.red/api/download/models/77', Civitai(com_status=401), dl.Keys(civitai='WRONG'))
        self.assertIn('refused your API key', str(c.exception))
        self.assertNotIn('WRONG', str(c.exception))

    def test_token_inside_link(self):
        ev = self.run_dl('https://civitai.red/api/download/models/77?token=KEY123', Civitai())
        self.assertEqual(ev[-1]['stage'], 'done')

    def test_resume_after_drop_and_stop(self):
        class Drop(io.BytesIO):
            def read(self, n=-1):
                if self.tell() >= 1024 * 1024:
                    raise ConnectionResetError()
                return super().read(n)

        ranges, fail = [], [True]

        def transport(url, headers):
            ranges.append(headers.get('Range'))
            r = ranged(BLOB, headers, ETag='"e1"')
            if fail[0]:
                r.stream = Drop(BLOB)
            return r

        url = 'https://storage.example/w.safetensors'
        with self.assertRaises(dl.DownloadError):
            self.run_dl(url, transport)
        self.assertEqual(len(list(dl.staging_dir(self.data).glob('*.part'))), 1)
        fail[0] = False
        done = self.run_dl(url, transport)[-1]
        self.assertEqual(ranges[-1], f'bytes={1024 * 1024}-')
        self.assertEqual(done['path'].read_bytes(), BLOB)

        # Stop keeps the part; Discard removes it
        gen = dl.download('https://storage.example/z.safetensors', self.data, self.folders, dl.Keys(),
                          transport=lambda u, h: ranged(BLOB, h))
        with self.assertRaises(dl.guards.OperationCancelled):
            for e in gen:
                if e['stage'] == 'progress':
                    self.assertTrue(dl.cancel_current())
        self.assertFalse(dl.is_busy())
        files, size = dl.discard_partials(self.data)
        self.assertEqual(files, 1)
        self.assertGreater(size, 0)

    def test_bad_content_rejected(self):
        page = lambda u, h: reply(200, b'<html>login</html>', Content_Type='text/html; charset=utf-8')
        junk = lambda u, h: reply(200, b'not a model at all', Content_Length='18')
        short = lambda u, h: reply(200, BLOB[:100], Content_Length=str(len(BLOB)))
        for transport, words in ((page, 'web page'), (junk, 'not a valid'), (short, 'stopped early')):
            dl.discard_partials(self.data)
            with self.assertRaises(dl.DownloadError) as c:
                self.run_dl('https://storage.example/a.safetensors', transport)
            self.assertIn(words, str(c.exception))
        with self.assertRaises(dl.DownloadError):
            self.run_dl('https://storage.example/setup.exe', junk)

    def test_checksum_mismatch(self):
        site = Civitai()
        real = site.__call__

        def tamper(url, headers):
            r = real(url, headers)
            if 'storage.example' in url:
                r = reply(200, st_bytes(100), Content_Disposition='attachment; filename="x.safetensors"')
            return r

        with self.assertRaises(dl.DownloadError) as c:
            self.run_dl('https://civitai.red/models/5', tamper, dl.Keys(civitai='KEY123'))
        self.assertIn('checksum', str(c.exception))
        self.assertFalse((self.folders['lora'] / 'x.safetensors').exists())

    def test_hostile_name_stays_inside(self):
        t = lambda u, h: reply(200, st_bytes(10), Content_Disposition='attachment; filename="../../evil.safetensors"')
        done = self.run_dl('https://storage.example/a', t, classify=lambda p: 'vae')[-1]
        self.assertEqual(done['path'], self.folders['vae'] / 'evil.safetensors')


class RealNetworkCode(Base):
    def test_local_server_redirect_and_range(self):
        seen = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                seen.append((self.path, self.headers.get('Authorization'), self.headers.get('User-Agent')))
                if self.path == '/start.safetensors':
                    self.send_response(302)
                    self.send_header('Location', '/file.safetensors')
                    self.end_headers()
                    return
                if self.path == '/no':
                    self.send_response(403)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header('Content-Length', str(len(BLOB)))
                self.end_headers()
                self.wfile.write(BLOB)

        srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        dl.TRUSTED_LOCAL.add('127.0.0.1')
        try:
            base = f'http://127.0.0.1:{srv.server_port}'
            with mock.patch.dict(os.environ, {'NO_PROXY': '127.0.0.1', 'no_proxy': '127.0.0.1'}):
                done = self.run_dl(base + '/start.safetensors', dl.urllib_transport, dl.Keys('A', 'B'),
                                   classify=lambda p: 'ckpt')[-1]
                self.assertEqual(done['path'].read_bytes(), BLOB)
                with self.assertRaises(dl.DownloadError):
                    self.run_dl(base + '/no', dl.urllib_transport)
        finally:
            dl.TRUSTED_LOCAL.discard('127.0.0.1')
            srv.shutdown()
            srv.server_close()
        self.assertTrue(all(auth is None for _, auth, _ in seen))
        self.assertIn('ModelBreeder', seen[0][2])


if __name__ == '__main__':
    unittest.main()
