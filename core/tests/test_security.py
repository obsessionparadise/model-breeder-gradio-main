"""App lock: secrets, config file, limiter, sessions, ASGI gate, lock page."""
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import security  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class SecretRules(unittest.TestCase):
    def test_passcode(self):
        self.assertIsNone(security.validate_secret('passcode', '4827'))
        self.assertIsNone(security.validate_secret('passcode', '0042'))
        for bad in ('123', 'abcd', '1111', '12345678901234567', '', None, '12 34'):
            self.assertIsNotNone(security.validate_secret('passcode', bad), bad)

    def test_password(self):
        self.assertIsNone(security.validate_secret('password', 'correct horse'))
        self.assertIsNotNone(security.validate_secret('password', 'short'))
        self.assertIsNotNone(security.validate_secret('password', 'x' * 129))

    def test_pattern_uses_numpad_digits_once_each(self):
        self.assertIsNone(security.validate_secret('pattern', '14789'))
        for bad in ('123', '1231', '1230', 'abcd', '1234567890', '12 45'):
            self.assertIsNotNone(security.validate_secret('pattern', bad), bad)

    def test_unknown_method(self):
        self.assertIsNotNone(security.validate_secret('face', 'x'))


class Lock(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.lock = security.AppLock(self._t.name, clock=self.clock)

    def tearDown(self):
        self._t.cleanup()

    def test_off_by_default(self):
        self.assertFalse(self.lock.enabled)
        self.assertEqual(self.lock.verify('x')[:2], (True, 0))

    def test_enable_verify_and_hash_only_on_disk(self):
        self.lock.configure('password', 'my secret pw')
        self.assertTrue(self.lock.enabled)
        self.assertEqual(self.lock.method, 'password')
        raw = self.lock.path.read_text()
        self.assertNotIn('my secret pw', raw)
        if os.name == 'posix':
            self.assertEqual(stat.S_IMODE(self.lock.path.stat().st_mode), 0o600)
        ok, _w, tok = self.lock.verify('my secret pw', 'c1')
        self.assertTrue(ok)
        self.assertTrue(self.lock.check_token(tok))
        self.assertFalse(self.lock.verify('nope nope', 'c1')[0])

    def test_pattern_roundtrip(self):
        self.lock.configure('pattern', '7415963')
        self.assertTrue(self.lock.verify('7415963', 'c')[0])
        self.assertFalse(self.lock.verify('7415962', 'c')[0])

    def test_same_secret_gets_different_salt(self):
        self.lock.configure('passcode', '2468')
        h1 = json.loads(self.lock.path.read_text())['hash']
        self.lock.configure('passcode', '2468', current_secret='2468')
        self.assertNotEqual(h1, json.loads(self.lock.path.read_text())['hash'])

    def test_change_needs_current_secret(self):
        self.lock.configure('passcode', '2468')
        with self.assertRaisesRegex(ValueError, 'current'):
            self.lock.configure('password', 'brand new pw')
        with self.assertRaisesRegex(ValueError, 'not your current'):
            self.lock.configure('password', 'brand new pw', current_secret='0000')
        self.lock.configure('password', 'brand new pw', current_secret='2468')
        self.assertEqual(self.lock.method, 'password')
        self.assertTrue(self.lock.verify('brand new pw', 'c')[0])
        self.assertFalse(self.lock.verify('2468', 'c')[0])

    def test_invalid_new_secret_keeps_old_lock(self):
        self.lock.configure('passcode', '2468')
        with self.assertRaises(ValueError):
            self.lock.configure('passcode', '12', current_secret='2468')
        self.assertTrue(self.lock.verify('2468', 'c')[0])

    def test_idle_only_change_keeps_secret(self):
        self.lock.configure('passcode', '2468', idle_minutes=0)
        self.lock.configure('passcode', '', current_secret='2468', idle_minutes=15)
        self.assertEqual(self.lock.idle_minutes, 15)
        self.assertTrue(self.lock.verify('2468', 'c')[0])

    def test_changing_method_requires_a_new_secret(self):
        self.lock.configure('passcode', '2468')
        with self.assertRaises(ValueError):
            self.lock.configure('password', '', current_secret='2468')

    def test_disable_needs_current_and_removes_file(self):
        self.lock.configure('passcode', '2468')
        with self.assertRaises(ValueError):
            self.lock.disable('1357')
        self.lock.disable('2468')
        self.assertFalse(self.lock.enabled)
        self.assertFalse(self.lock.path.exists())

    def test_change_signs_everyone_out(self):
        self.lock.configure('passcode', '2468')
        tok = self.lock.verify('2468', 'c')[2]
        self.lock.configure('passcode', '1357', current_secret='2468')
        self.assertFalse(self.lock.check_token(tok))

    def test_lockout_escalates_and_success_resets(self):
        self.lock.configure('passcode', '2468')
        for _ in range(4):
            self.assertEqual(self.lock.verify('0000', 'a')[1], 0)
        ok, wait, _ = self.lock.verify('0000', 'a')                  # 5th miss -> 30 s
        self.assertEqual((ok, wait), (False, security.BASE_DELAY_S))
        ok, wait, _ = self.lock.verify('2468', 'a')                  # right secret, but still locked out
        self.assertFalse(ok)
        self.assertGreater(wait, 0)
        self.clock.t += 31
        for _ in range(5):
            last = self.lock.verify('0000', 'a')
        self.assertEqual(last[1], security.BASE_DELAY_S * 2)         # doubled
        self.clock.t += 61
        self.assertTrue(self.lock.verify('2468', 'a')[0])
        self.assertEqual(self.lock.retry_after('a'), 0)

    def test_lockout_is_per_client_and_capped(self):
        self.lock.configure('passcode', '2468')
        for _ in range(5):
            self.lock.verify('0000', 'attacker')
        self.assertTrue(self.lock.verify('2468', 'owner')[0])
        for _ in range(200):
            self.clock.t += security.MAX_DELAY_S + 1
            r = self.lock.verify('0000', 'attacker')
        self.assertLessEqual(r[1], security.MAX_DELAY_S)

    def test_session_expires_and_can_be_revoked(self):
        self.lock.configure('passcode', '2468')
        tok = self.lock.verify('2468', 'c')[2]
        self.assertTrue(self.lock.check_token(tok))
        self.lock.revoke(tok)
        self.assertFalse(self.lock.check_token(tok))
        tok = self.lock.verify('2468', 'c')[2]
        self.clock.t += security.SESSION_TTL_S + 1
        self.assertFalse(self.lock.check_token(tok))

    def test_session_cap(self):
        self.lock.configure('passcode', '2468')
        toks = [self.lock.verify('2468', f'c{i}')[2] for i in range(security.MAX_SESSIONS + 5)]
        self.assertLessEqual(len(self.lock._sessions), security.MAX_SESSIONS)
        self.assertTrue(self.lock.check_token(toks[-1]))

    def test_oversized_secret_is_rejected_cheaply(self):
        self.lock.configure('password', 'a decent password')
        self.assertFalse(self.lock.verify('x' * 5000, 'c')[0])

    def test_damaged_file_fails_closed(self):
        self.lock.path.write_text('{ not json')
        self.assertTrue(self.lock.enabled)
        self.assertEqual(self.lock.method, security.DAMAGED)
        self.assertFalse(self.lock.verify('anything', 'c')[0])
        with self.assertRaises(ValueError):
            self.lock.configure('passcode', '2468')
        self.lock.reset()
        self.assertFalse(self.lock.enabled)

    def test_tampered_structure_fails_closed(self):
        self.lock.configure('passcode', '2468')
        cfg = json.loads(self.lock.path.read_text())
        cfg['hash'] = '!!!notbase64'
        self.lock.path.write_text(json.dumps(cfg))
        self.assertEqual(self.lock.method, security.DAMAGED)

    def test_external_reset_is_noticed(self):
        self.lock.configure('passcode', '2468')
        self.assertTrue(self.lock.enabled)
        self.lock.path.unlink()
        self.assertFalse(self.lock.enabled)

    def test_unicode_password_is_normalised(self):
        self.lock.configure('password', 'café secret')            # precomposed e-acute
        self.assertTrue(self.lock.verify('café secret', 'c')[0])  # decomposed form of the same text

    def test_unwritable_folder_gives_a_message(self):
        if os.name != 'posix' or os.geteuid() == 0:
            self.skipTest('needs a non-root POSIX user')
        d = Path(self._t.name) / 'ro'
        d.mkdir()
        d.chmod(0o500)
        try:
            with self.assertRaisesRegex(ValueError, 'Could not save'):
                security.AppLock(d).configure('passcode', '2468')
        finally:
            d.chmod(0o700)


class Page(unittest.TestCase):
    def test_each_method_renders_only_its_own_input(self):
        p = security.lock_page_html({'method': 'pattern'})
        self.assertIn('id="pad"', p)
        self.assertNotIn('data-k="1"', p)
        self.assertIn('data-k="7"', security.lock_page_html({'method': 'passcode'}))
        self.assertIn('type="password"', security.lock_page_html({'method': 'password'}))

    def test_damaged_page_explains_reset(self):
        p = security.lock_page_html({'method': security.DAMAGED})
        self.assertIn('--reset-lock', p)
        self.assertNotIn('id="pad"', p)

    def test_page_is_self_contained(self):
        for m in security.METHODS:
            p = security.lock_page_html({'method': m})
            self.assertNotIn('http://', p)
            self.assertNotIn('https://', p)
            self.assertNotIn('<script src', p)

    def test_pad_layout_is_numpad(self):
        self.assertIn('ORDER=[7,8,9,4,5,6,1,2,3]', security.PAD_JS)


class Gate(unittest.TestCase):
    def setUp(self):
        from starlette.applications import Starlette
        from starlette.middleware import Middleware
        from starlette.responses import PlainTextResponse
        from starlette.routing import Route, WebSocketRoute
        from starlette.testclient import TestClient
        self._t = tempfile.TemporaryDirectory()
        self.lock = security.AppLock(self._t.name)

        async def home(request):
            return PlainTextResponse('SECRET APP')

        async def ws(websocket):
            await websocket.accept()
            await websocket.send_text('hi')
            await websocket.close()
        app = Starlette(routes=[Route('/', home), Route('/api', home, methods=['GET', 'POST']), WebSocketRoute('/ws', ws)],
                        middleware=[Middleware(security.LockGate, lock=self.lock)])
        self.client = TestClient(app)
        self.H = {'x-mb-lock': '1', 'content-type': 'application/json'}

    def tearDown(self):
        self._t.cleanup()

    def unlock(self, secret):
        return self.client.post('/mb-lock/verify', content=json.dumps({'secret': secret}), headers=self.H)

    def test_transparent_when_disabled(self):
        self.assertEqual(self.client.get('/').text, 'SECRET APP')
        self.assertFalse(self.client.get('/mb-lock/status').json()['enabled'])

    def test_locked_page_api_and_websocket(self):
        self.lock.configure('passcode', '2468')
        r = self.client.get('/', headers={'accept': 'text/html'})
        self.assertEqual(r.status_code, 200)
        self.assertIn('Model Breeder is locked', r.text)
        self.assertNotIn('SECRET APP', r.text)
        self.assertEqual(r.headers['cache-control'], 'no-store')
        self.assertEqual(self.client.get('/api').status_code, 401)
        self.assertEqual(self.client.post('/api', json={}).status_code, 401)
        self.assertEqual(self.client.get('/', headers={'accept': '*/*'}).status_code, 401)
        with self.assertRaises(Exception):
            with self.client.websocket_connect('/ws'):
                pass

    def test_unlock_flow_cookie_and_logout(self):
        self.lock.configure('passcode', '2468')
        bad = self.unlock('1111')
        self.assertEqual(bad.status_code, 401)
        ok = self.unlock('2468')
        self.assertEqual(ok.status_code, 200)
        cookie = ok.headers['set-cookie']
        self.assertIn('HttpOnly', cookie)
        self.assertIn('SameSite=Lax', cookie)
        self.assertEqual(self.client.get('/').text, 'SECRET APP')
        with self.client.websocket_connect('/ws') as ws:
            self.assertEqual(ws.receive_text(), 'hi')
        self.assertTrue(self.client.get('/mb-lock/status').json()['authed'])
        self.client.post('/mb-lock/logout', content='{}', headers=self.H)
        self.assertEqual(self.client.get('/api').status_code, 401)

    def test_verify_requires_custom_header_and_json(self):
        self.lock.configure('passcode', '2468')
        r = self.client.post('/mb-lock/verify', content=json.dumps({'secret': '2468'}),
                             headers={'content-type': 'text/plain'})
        self.assertEqual(r.status_code, 400)
        r = self.client.post('/mb-lock/verify', content=json.dumps({'secret': '2468'}),
                             headers={'content-type': 'application/json'})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.client.get('/api').status_code, 401)

    def test_bad_bodies(self):
        self.lock.configure('passcode', '2468')
        for body in ('not json', '[]', '{"secret": 5}', '{"secret": null}'):
            self.assertEqual(self.client.post('/mb-lock/verify', content=body, headers=self.H).status_code, 400, body)
        self.assertEqual(self.client.post('/mb-lock/verify', content='x' * 10000, headers=self.H).status_code, 413)

    def test_lockout_returns_429_with_retry_after(self):
        self.lock.configure('passcode', '2468')
        for _ in range(4):
            self.unlock('0000')
        r = self.unlock('0000')
        self.assertEqual(r.status_code, 429)
        self.assertEqual(int(r.headers['retry-after']), security.BASE_DELAY_S)
        self.assertEqual(self.unlock('2468').status_code, 429)         # even the right secret waits

    def test_forged_cookie_is_refused(self):
        self.lock.configure('passcode', '2468')
        self.client.cookies.set('mb_session', 'forged-token')
        self.assertEqual(self.client.get('/api').status_code, 401)

    def test_enabling_and_disabling_takes_effect_without_restart(self):
        self.assertEqual(self.client.get('/api').status_code, 200)
        self.lock.configure('password', 'a decent password')
        self.assertEqual(self.client.get('/api').status_code, 401)
        self.lock.disable('a decent password')
        self.assertEqual(self.client.get('/api').status_code, 200)

    # ---- Settings -> Security "Save" goes through /mb-lock/configure
    def configure(self, **kw):
        body = {'method': '', 'secret': '', 'secret2': '', 'current': '', 'idle': 0}
        body.update(kw)
        return self.client.post('/mb-lock/configure', content=json.dumps(body), headers=self.H)

    def test_configure_first_time_signs_the_owner_in(self):
        r = self.configure(method='passcode', secret='482916', secret2='482916')
        self.assertTrue(r.json()['ok'], r.text)
        self.assertIn('mb_session', r.headers.get('set-cookie', ''))
        self.assertIn('HttpOnly', r.headers['set-cookie'])
        self.assertEqual(self.client.get('/api').status_code, 200)          # owner stays in
        fresh = type(self.client)(self.client.app)                          # a different browser is locked out
        self.assertEqual(fresh.get('/api').status_code, 401)

    def test_configure_rejects_mismatch_and_weak_secrets(self):
        self.assertFalse(self.configure(method='passcode', secret='482916', secret2='482917').json()['ok'])
        self.assertFalse(self.configure(method='passcode', secret='1111', secret2='1111').json()['ok'])
        self.assertFalse(self.lock.enabled)

    def test_configure_needs_csrf_header_and_a_session_once_locked(self):
        r = self.client.post('/mb-lock/configure', content='{}', headers={'content-type': 'application/json'})
        self.assertEqual(r.status_code, 400)
        self.lock.configure('passcode', '2468')
        self.assertEqual(self.configure(method='off').status_code, 401)     # not signed in
        self.assertTrue(self.lock.enabled)

    def test_configure_change_and_turn_off_need_the_current_secret(self):
        self.configure(method='passcode', secret='482916', secret2='482916')
        r = self.configure(method='off').json()
        self.assertFalse(r['ok']); self.assertTrue(self.lock.enabled)
        r = self.configure(method='off', current='000000').json()
        self.assertFalse(r['ok']); self.assertTrue(self.lock.enabled)
        r = self.configure(method='pattern', secret='7896', secret2='7896', current='482916').json()
        self.assertTrue(r['ok'], r); self.assertEqual(self.lock.method, 'pattern')
        r = self.configure(method='off', current='7896').json()
        self.assertTrue(r['ok'], r); self.assertFalse(self.lock.enabled)

    def test_configure_current_secret_is_rate_limited(self):
        self.configure(method='passcode', secret='482916', secret2='482916')
        for _ in range(security.FAILS_PER_STEP):
            self.configure(method='off', current='000000')
        msg = self.configure(method='off', current='482916').json()
        self.assertFalse(msg['ok']); self.assertIn('Too many', msg['message'])
        self.assertTrue(self.lock.enabled)

    def test_configure_bad_bodies(self):
        for body in ('not json', json.dumps({'method': 5}), json.dumps({'method': 'off', 'idle': 'x'})):
            r = self.client.post('/mb-lock/configure', content=body, headers=self.H)
            self.assertEqual(r.status_code, 400)


    def test_gradio_startup_probe_passes_only_from_direct_loopback(self):
        from starlette.routing import Route
        self.lock.configure('passcode', '2468')
        async def ok(request):
            from starlette.responses import PlainTextResponse
            return PlainTextResponse('ok')
        self.client.app.router.routes.append(Route('/gradio_api/startup-events', ok))
        self.client.app.middleware_stack = None
        direct = type(self.client)(self.client.app, client=('127.0.0.1', 5000))
        self.assertEqual(direct.get('/gradio_api/startup-events').status_code, 200)
        self.assertEqual(direct.get('/gradio_api/startup-events', headers={'x-forwarded-for': '1.2.3.4'}).status_code, 401)
        remote = type(self.client)(self.client.app, client=('203.0.113.9', 5000))
        self.assertEqual(remote.get('/gradio_api/startup-events').status_code, 401)
        self.assertEqual(direct.get('/api').status_code, 401)              # nothing else is exempt

    def test_unknown_lock_routes(self):
        self.lock.configure('passcode', '2468')
        self.assertEqual(self.client.get('/mb-lock/anything').status_code, 404)
        self.assertEqual(self.client.get('/mb-lock/verify').status_code, 404)


if __name__ == '__main__':
    unittest.main()
