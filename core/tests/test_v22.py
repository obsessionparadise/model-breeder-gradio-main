"""v2.2: DNA brand mark, boot log + splash, resource modes, Device Care."""
import asyncio
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent

import boot
import brand
import devicecare
import guards
import resources
import settings
import splash


# ───────────────────────────── brand mark ─────────────────────────────
class BrandTests(unittest.TestCase):
    def test_svg_is_valid_xml_with_expected_structure(self):
        root = ET.fromstring(brand.dna_svg(40, 'x'))
        self.assertTrue(root.tag.endswith('svg'))
        self.assertEqual(root.get('viewBox'), '0 0 48 48')
        self.assertEqual(root.get('width'), '40')
        self.assertIn('currentColor', root.get('stroke'))

    def test_strands_are_mirror_images_and_each_point_symmetric(self):
        for t in [i / 40 for i in range(41)]:
            x0, y0 = brand.strand_point(0, t)
            x1, y1 = brand.strand_point(1, t)
            self.assertAlmostEqual(x0 + x1, 2 * brand.CX, places=9)          # mirror across the centre line
            self.assertAlmostEqual(y0, y1, places=9)
            xr, yr = brand.strand_point(0, 1 - t)                              # turn 180 degrees: same strand
            self.assertAlmostEqual(xr, 2 * brand.CX - x0, places=9)
            self.assertAlmostEqual(yr, brand.TOP + brand.BOTTOM - y0, places=9)

    def test_helix_is_centred_with_equal_margins_inside_the_box(self):
        pts = [p for s in (0, 1) for p in brand.strand_points(s)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        half = brand.STROKE / 2
        self.assertAlmostEqual((min(xs) + max(xs)) / 2, brand.CX, places=6)
        self.assertAlmostEqual(min(ys) - half, brand.VIEW - (max(ys) + half), places=6)       # same margin top and bottom
        self.assertGreaterEqual(min(xs) - half, 0)
        self.assertLessEqual(max(xs) + half, brand.VIEW)

    def test_three_crossings_with_alternating_front_strand(self):
        cr = brand.crossings()
        self.assertEqual(len(cr), 3)
        for c in cr:
            a, b = brand.strand_point(0, c['t']), brand.strand_point(1, c['t'])
            self.assertAlmostEqual(a[0], b[0], places=6)                        # the strands really meet there
        self.assertEqual([c['front'] for c in cr], [1, 0, 1])
        for c in cr:                                                           # the front strand is the nearer one
            self.assertGreater(brand.depth(c['front'], c['t']), 0.99)

    def test_rungs_connect_the_strands_and_skip_crossings(self):
        rs = brand.rungs()
        self.assertGreaterEqual(len(rs), 6)
        for r in rs:
            self.assertGreater(abs(r['x0'] - r['x1']), 2 * brand.AMP * brand.MIN_RUNG_SIN - 1e-9)
            self.assertAlmostEqual(r['x0'], brand.strand_point(0, r['t'])[0], places=9)
            self.assertAlmostEqual(r['x1'], brand.strand_point(1, r['t'])[0], places=9)
        ys = [r['y'] for r in rs]
        self.assertEqual(ys, sorted(ys))

    def test_mask_ids_are_unique_per_uid_and_sanitised(self):
        a, b = brand.dna_svg(24, 'one'), brand.dna_svg(24, 'two')
        self.assertIn('id="mbdna-one"', a); self.assertIn('url(#mbdna-one)', a)
        self.assertIn('id="mbdna-two"', b)
        evil = brand.dna_svg(24, '"><script>')
        self.assertNotIn('<script', evil)
        ET.fromstring(evil)

    def test_animated_variant_adds_hooks_only_when_asked(self):
        self.assertNotIn('dna-s', brand.dna_svg(24, 'p'))
        self.assertIn('dna-s', brand.dna_svg(24, 'q', brand.STROKE, True)); self.assertIn('dna-r', brand.dna_svg(24, 'q', brand.STROKE, True))

    def test_used_in_header_about_and_splash(self):
        import dialogs, ui_parts
        self.assertIn('mbdna-hd', ui_parts.brand_html()); self.assertIn('mbdna-about', dialogs._LOGO_SVG)
        self.assertIn('mb-dna mb-dna-running', splash.head_html({}))


# ───────────────────────────── boot log + splash ─────────────────────────────
class BootTests(unittest.TestCase):
    def setUp(self):
        self.t = [0.0]
        self.log = boot.BootLog(clock=lambda: self.t[0])

    def test_step_records_measured_duration(self):
        with self.log.step('a', 'Doing A'):
            self.t[0] += 0.25
        s = self.log.snapshot(include_warmup=False)['steps'][0]
        self.assertEqual((s['id'], s['state'], s['ms']), ('a', 'done', 250))

    def test_exception_marks_failed_and_propagates(self):
        with self.assertRaises(ValueError):
            with self.log.step('b', 'B'):
                raise ValueError('boom')
        self.assertEqual(self.log.snapshot(include_warmup=False)['steps'][0]['state'], 'fail')

    def test_running_skipped_and_server(self):
        self.log.begin('c', 'C')
        self.log.skip('d', 'D', 'because')
        st = self.log.snapshot(include_warmup=False)
        self.assertEqual([s['state'] for s in st['steps']], ['run', 'skip', 'run'])      # last = the web server, not up yet
        self.assertFalse(st['server_up'])
        self.log.server_started()
        self.assertTrue(self.log.snapshot(include_warmup=False)['server_up'])
        self.assertEqual(self.log.snapshot(include_warmup=False)['steps'][-1]['state'], 'done')

    def test_no_paths_or_secrets_in_the_log(self):
        with self.log.step('w', 'Preparing the workspace'):
            pass
        blob = json.dumps(self.log.snapshot())
        self.assertNotIn(str(ROOT), blob)

    def test_warmup_steps_are_mirrored(self):
        import warmup
        old = dict(warmup.STATE)
        try:
            warmup._set(state='running', steps=['system probes'])
            st = [s['state'] for s in boot._warm_steps()]
            self.assertEqual(st, ['done', 'run', 'wait'])
            warmup._set(state='done', steps=['system probes', 'diffusers', 'pipelines'])
            self.assertEqual({s['state'] for s in boot._warm_steps()}, {'done'})
            warmup._set(state='skipped', steps=[])
            self.assertEqual([s['state'] for s in boot._warm_steps()], ['skip'])
            warmup._set(state='idle', steps=[])
            self.assertEqual(boot._warm_steps(), [])
        finally:
            warmup.STATE.clear(); warmup.STATE.update(old)

    def _call(self, path, method='GET', log=None):
        sent = []

        async def inner(scope, receive, send):
            await send({'type': 'http.response.start', 'status': 204, 'headers': []})
            await send({'type': 'http.response.body', 'body': b''})

        async def send(m):
            sent.append(m)

        mw = boot.BootRoute(inner, log or self.log)
        asyncio.run(mw({'type': 'http', 'path': path, 'method': method, 'root_path': ''}, None, send))
        return sent

    def test_route_serves_json_and_passes_other_paths_through(self):
        sent = self._call('/mb-boot/status')
        self.assertEqual(sent[0]['status'], 200)
        data = json.loads(sent[1]['body'])
        self.assertIn('steps', data)
        self.assertEqual(self._call('/anything')[0]['status'], 204)
        self.assertEqual(self._call('/mb-boot/status', 'POST')[0]['status'], 405)

    def test_first_request_marks_server_up(self):
        self.assertFalse(self.log.snapshot(False)['server_up'])
        self._call('/gradio_api/info')
        self.assertTrue(self.log.snapshot(False)['server_up'])


class SplashV22Tests(unittest.TestCase):
    def setUp(self):
        self.h = splash.head_html({})

    def test_rolling_title_above_the_dna_bar_and_no_logo(self):
        self.assertLess(self.h.index('class="sp-roll"'), self.h.index('class="sp-barrow"'))
        self.assertIn("BRAND='Model Breeder'", self.h)
        self.assertIn('mb-dna', self.h)
        for gone in ('sp-logo', 'sp-brand', 'sp-list'):
            self.assertNotIn(gone, self.h)

    def test_reads_the_real_boot_log_and_has_no_leftover_placeholders(self):
        self.assertIn('/mb-boot/status', self.h)
        self.assertNotRegex(self.h, r'__[A-Z]+__')
        self.assertIn(f'v{__import__("dialogs").APP_VERSION}', self.h)

    def test_progress_is_derived_from_real_steps_not_a_timer(self):
        self.assertIn("grp[g][0]++", self.h)
        self.assertNotIn('Math.random', self.h)

    def test_small_screens_stack_and_reduced_motion_respected(self):
        self.assertIn('@media (max-width:520px)', self.h)
        self.assertIn('prefers-reduced-motion:reduce', self.h)

    @unittest.skipUnless(shutil.which('node'), 'node not installed')
    def test_javascript_is_valid(self):
        js = re.search(r'<script id="mb-splash-js">(.*)</script>', self.h, re.S).group(1)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 's.js'; p.write_text(js, encoding='utf-8')
            r = subprocess.run(['node', '--check', str(p)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_app_records_boot_steps_and_installs_route(self):
        src = (ROOT / 'app.py').read_text(encoding='utf-8')
        for key in ('workspace', 'gradio', 'torch', 'env', 'clean', 'settings', 'ui'):
            self.assertIn(f"BOOT.step('{key}'", src)
        self.assertIn('Middleware(boot.BootRoute)', src)
        self.assertLess(src.index('Middleware(security.LockGate'), src.index('Middleware(boot.BootRoute)'))   # a locked app answers nothing


# ───────────────────────────── resource modes ─────────────────────────────
class ResourceTests(unittest.TestCase):
    def test_four_modes_with_distinct_accents(self):
        self.assertEqual(resources.ORDER, ['eco', 'balanced', 'turbo', 'extreme'])
        accents = [resources.MODES[k]['accent'] for k in resources.ORDER]
        self.assertEqual(len(set(accents)), 4)
        for a in accents:
            self.assertRegex(a, r'^#[0-9A-F]{6}$')

    def test_key_and_label_lookup_is_forgiving(self):
        self.assertEqual(resources.key_for('Eco'), 'eco'); self.assertEqual(resources.key_for('TURBO'), 'turbo')
        self.assertEqual(resources.key_for('nonsense'), 'balanced'); self.assertEqual(resources.key_for(None), 'balanced')
        self.assertEqual(resources.label_for('extreme'), 'Extreme')

    def test_threads_are_ordered_and_bounded_for_any_cpu_count(self):
        for n in (1, 2, 3, 4, 6, 8, 16, 64):
            with mock.patch('resources.os.cpu_count', return_value=n):
                t = [resources.threads(k) for k in resources.ORDER]
                self.assertEqual(t, sorted(t), n)
                self.assertTrue(all(1 <= x <= n for x in t), (n, t))
                self.assertEqual(resources.threads('turbo'), n)
                self.assertLessEqual(resources.threads('balanced'), resources.physical_cores())
                g = resources.threads('balanced', for_generation=True)
                self.assertTrue(g <= max(1, n - 1) or n == 1)
                self.assertEqual(resources.threads('extreme', for_generation=True), n)

    def test_other_knobs_increase_with_the_mode(self):
        sync = [resources.sync_bytes(k) for k in resources.ORDER]
        self.assertEqual(sync, sorted(sync)); self.assertEqual(resources.sync_bytes('balanced'), 200 * 1024 * 1024)   # as before v2.2
        self.assertGreater(resources.poll_seconds('eco'), resources.poll_seconds('balanced'))
        self.assertEqual(resources.poll_seconds('balanced'), 1.0)
        self.assertFalse(resources.animations_enabled('eco')); self.assertTrue(resources.animations_enabled('turbo'))

    def test_apply_sets_torch_threads_and_cudnn(self):
        fake = SimpleNamespace(set_num_threads=mock.Mock(), backends=SimpleNamespace(cudnn=SimpleNamespace(benchmark=False)))
        with mock.patch('resources.os.cpu_count', return_value=8):
            rep = resources.apply('extreme', psutil_mod=None, torch_mod=fake, os_name='posix')
        fake.set_num_threads.assert_called_once_with(8)
        self.assertTrue(fake.backends.cudnn.benchmark)
        self.assertEqual(rep['mode'], 'extreme'); self.assertEqual(resources.current(), 'extreme')
        with mock.patch('resources.os.cpu_count', return_value=8), mock.patch('resources.physical_cores', return_value=8):
            resources.apply('eco', psutil_mod=None, torch_mod=fake, os_name='posix')
        fake.set_num_threads.assert_called_with(2)
        self.assertFalse(fake.backends.cudnn.benchmark)
        resources.apply('balanced', psutil_mod=None, torch_mod=fake, os_name='posix')

    def test_windows_priority_is_set_and_restored(self):
        ps = SimpleNamespace(BELOW_NORMAL_PRIORITY_CLASS=1, NORMAL_PRIORITY_CLASS=2, ABOVE_NORMAL_PRIORITY_CLASS=3,
                             IOPRIO_LOW=10, IOPRIO_NORMAL=20)
        proc = mock.Mock(); ps.Process = lambda: proc
        resources.apply('eco', psutil_mod=ps, torch_mod=SimpleNamespace(set_num_threads=lambda n: None), os_name='nt')
        proc.nice.assert_called_with(1); proc.ionice.assert_called_with(10)
        resources.apply('balanced', psutil_mod=ps, torch_mod=SimpleNamespace(set_num_threads=lambda n: None), os_name='nt')
        proc.nice.assert_called_with(2); proc.ionice.assert_called_with(20)
        resources.apply('extreme', psutil_mod=ps, torch_mod=SimpleNamespace(set_num_threads=lambda n: None), os_name='nt')
        proc.nice.assert_called_with(3)

    def test_priority_is_left_alone_off_windows_and_failures_never_raise(self):
        proc = mock.Mock(); ps = SimpleNamespace(Process=lambda: proc)
        rep = resources.apply('eco', psutil_mod=ps, torch_mod=SimpleNamespace(set_num_threads=lambda n: None), os_name='posix')
        proc.nice.assert_not_called(); self.assertTrue(rep['priority'].startswith('unchanged'))
        boom = mock.Mock(); boom.nice.side_effect = PermissionError()
        ps2 = SimpleNamespace(Process=lambda: boom, BELOW_NORMAL_PRIORITY_CLASS=1, NORMAL_PRIORITY_CLASS=2,
                              ABOVE_NORMAL_PRIORITY_CLASS=3, IOPRIO_LOW=1, IOPRIO_NORMAL=2)
        rep = resources.apply('turbo', psutil_mod=ps2, torch_mod=None, os_name='nt')
        self.assertTrue(rep['priority'].startswith('unchanged'))
        resources.apply('balanced', psutil_mod=None, torch_mod=SimpleNamespace(set_num_threads=lambda n: None), os_name='posix')

    def test_job_start_hook_sets_threads_in_the_worker_thread(self):
        fake = SimpleNamespace(set_num_threads=mock.Mock())
        with mock.patch.dict(sys.modules, {'torch': fake}):
            resources.on_job_start('Merge')
        fake.set_num_threads.assert_called_once_with(resources.threads())

    def test_job_lock_runs_registered_hooks_and_survives_a_bad_hook(self):
        calls = []
        lock = guards.JobLock()
        good = lambda name: calls.append(name)
        bad = lambda name: 1 / 0
        guards.JOB_START_HOOKS[:] = [bad, good]
        try:
            with lock.acquire('Merge'):
                pass
        finally:
            guards.JOB_START_HOOKS[:] = []
        self.assertEqual(calls, ['Merge'])

    def test_info_card_is_escaped_html_for_each_mode(self):
        for k in resources.ORDER:
            h = resources.info_html(k)
            ET.fromstring(f'<root>{h}</root>')
            self.assertIn(resources.MODES[k]['label'], h)

    def test_engine_uses_the_mode_for_threads_and_flush(self):
        src = (ROOT / 'engine.py').read_text(encoding='utf-8')
        self.assertIn('resources.threads(for_generation=True)', src)
        self.assertIn('resources.sync_bytes()', src)


class ModeSettingsTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        d = settings.sanitize({})
        self.assertEqual((d['res_mode'], d['mode_accent']), ('balanced', True))
        self.assertEqual(settings.sanitize({'res_mode': 'ludicrous'})['res_mode'], 'balanced')
        self.assertEqual(settings.sanitize({'res_mode': 'turbo', 'mode_accent': False})['res_mode'], 'turbo')
        self.assertTrue(settings.sanitize({'mode_accent': 'yes'})['mode_accent'])

    def test_upgrade_keeps_a_chosen_accent_and_adds_new_header_items(self):
        d = settings.sanitize({'accent': 'Rose', 'header': list(settings._LEGACY_HEADER)})
        self.assertFalse(d['mode_accent'])
        self.assertIn('Disk activity', d['header']); self.assertIn('Resource mode', d['header'])
        d = settings.sanitize({'accent': 'Rose', 'mode_accent': True})
        self.assertTrue(d['mode_accent'])
        partial = settings.sanitize({'header': ['Status', 'RAM']})
        self.assertEqual(partial['header'], ['Status', 'RAM'])          # a deliberate choice is respected

    def test_patch_changes_only_what_is_asked(self):
        with tempfile.TemporaryDirectory() as d:
            settings.save(d, {'theme': 'Dark', 'accent': 'Teal'})
            out = settings.patch(d, res_mode='extreme')
            self.assertEqual((out['theme'], out['accent'], out['res_mode']), ('Dark', 'Teal', 'extreme'))
            self.assertEqual(settings.load(d)['res_mode'], 'extreme')

    def test_page_script_has_the_mode_accent_and_form_slot(self):
        js = settings.head_html()
        self.assertIn('MODEACC', js); self.assertIn('setMode:function', js)
        self.assertIn('S.mode_accent,S.sound,S.volume]', js)                                # 13th form value
        for k, v in resources.ACCENTS.items():
            self.assertIn(v, js)

    @unittest.skipUnless(shutil.which('node'), 'node not installed')
    def test_page_script_runs_and_applies_the_mode_colour(self):
        js = re.search(r'<script id="mb-settings-js">(.*?)</script>', settings.head_html(), re.S).group(1)
        harness = r"""
        const store={}; global.localStorage={getItem:k=>store[k]??null,setItem:(k,v)=>{store[k]=v},removeItem:k=>{delete store[k]}};
        const els={}; const mk=()=>({classList:{add(){},remove(){},toggle(){},contains(){return false}},style:{},setAttribute(a,b){this[a]=b},appendChild(e){els[e.id]=e}});
        global.document={documentElement:mk(),body:mk(),head:mk(),getElementById:id=>els[id]||null,createElement:t=>mk(),addEventListener(){}};
        global.MutationObserver=class{observe(){}}; global.window=global; global.matchMedia=()=>({matches:false,addEventListener(){}}); global.addEventListener=()=>{};
        """ + js + r"""
        const css=()=>els['mb-user-style'].textContent;
        const form=window.mbSettings.toForm(); if(form.length!==15) throw new Error('form length '+form.length);
        if(!/--mb-accent:#4F46E5/.test(css())) throw new Error('default accent');
        window.mbSettings.setMode('extreme'); if(!/--mb-accent:#E11D48/.test(css())) throw new Error('extreme accent');
        window.mbSettings.setMode('eco'); if(!/--mb-accent:#059669/.test(css())) throw new Error('eco accent');
        if(!/animation-duration:\.001ms/.test(css())) throw new Error('eco reduces motion');
        const f=window.mbSettings.toForm(); f[12]=false; window.mbSettings.fromForm(f);
        if(!/--mb-accent:#4F46E5/.test(css())) throw new Error('own accent when mode colour is off');
        if(window.mbSettings.getMode()!=='eco') throw new Error('mode kept across form changes');
        window.mbSettings.setMode('bogus'); if(window.mbSettings.getMode()!=='eco') throw new Error('bad mode accepted');
        console.log('ok');
        """
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'h.js'; p.write_text(harness, encoding='utf-8')
            r = subprocess.run(['node', str(p)], capture_output=True, text=True, timeout=30)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, 'ok'), r.stderr)


# ───────────────────────────── Device Care ─────────────────────────────
class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class PacerTests(unittest.TestCase):
    def test_average_speed_never_exceeds_the_limit(self):
        clk = FakeClock()
        p = devicecare.Pacer(clk, clk.sleep)
        limit, chunk, total = 50e6, 8 * 1024 * 1024, 0
        start = clk()
        for _ in range(40):
            p.wait(chunk, lambda: limit)
            total += chunk
        elapsed = clk() - start + chunk / limit          # the last slice is "in flight" for chunk/limit seconds
        self.assertLessEqual(total / elapsed, limit * 1.001)
        self.assertGreater(total / elapsed, limit * 0.9)

    def test_no_credit_builds_up_during_idle_time(self):
        clk = FakeClock()
        p = devicecare.Pacer(clk, clk.sleep)
        p.wait(8e6, lambda: 10e6)
        clk.t += 30                                      # a long pause (e.g. a slow tensor computation)
        before = clk()
        p.wait(8e6, lambda: 10e6); p.wait(8e6, lambda: 10e6); p.wait(8e6, lambda: 10e6)
        self.assertGreaterEqual(clk() - before, 2 * 0.8 - 0.01)      # the burst after the pause is still paced

    def test_zero_limit_is_free_and_a_limit_removed_mid_wait_returns(self):
        clk = FakeClock()
        p = devicecare.Pacer(clk, clk.sleep)
        p.wait(10 ** 9, lambda: 0); self.assertEqual(clk.t, 1000.0)
        lim = iter([1e6, 1e6, 0, 0, 0, 0])
        p.wait(8e6, lambda: next(lim, 0)); p.wait(8e6, lambda: next(lim, 0))
        self.assertLess(clk.t - 1000.0, 8)


class IOMonitorTests(unittest.TestCase):
    def test_rates_from_counters(self):
        clk = FakeClock(); vals = iter([(0, 0), (100e6, 20e6), (100e6 + 218e6, 20e6 + 5e6)])

        class Proc:
            def io_counters(self):
                w, r = next(vals)
                return SimpleNamespace(write_bytes=int(w), read_bytes=int(r))

        m = devicecare.IOMonitor(lambda: Proc(), clk, min_interval=0.5)
        self.assertTrue(m.sample()['ok'])
        clk.t += 1.0; s = m.sample()
        self.assertAlmostEqual(s['w_bps'], 100e6, delta=1); self.assertAlmostEqual(s['r_bps'], 20e6, delta=1)
        clk.t += 1.0; s = m.sample()
        self.assertAlmostEqual(s['w_bps'] / 1e6, 218, delta=0.01)
        self.assertEqual(s['w_total'], int(318e6))

    def test_rapid_calls_share_one_measurement(self):
        clk = FakeClock(); calls = []

        class Proc:
            def io_counters(self):
                calls.append(1)
                return SimpleNamespace(write_bytes=0, read_bytes=0)

        m = devicecare.IOMonitor(lambda: Proc(), clk)
        m.sample(); clk.t += 0.1; m.sample(); m.sample()
        self.assertEqual(len(calls), 1)

    def test_unsupported_platform_is_reported_not_raised(self):
        class Proc:
            def io_counters(self):
                raise AttributeError('no io_counters on this OS')

        s = devicecare.IOMonitor(lambda: Proc(), FakeClock()).sample()
        self.assertFalse(s['ok'])


class LedgerTests(unittest.TestCase):
    def test_counts_persist_and_roll_per_day(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'dc.json'; day = ['2026-12-17']
            led = devicecare.Ledger(p, lambda: day[0])
            led.add(5_000_000); led.add(1_000_000); day[0] = '2026-12-18'; led.add(2_000_000)
            self.assertEqual((led.today(), led.total, led.session), (2_000_000, 8_000_000, 8_000_000))
            self.assertTrue(led.flush({'pace': 'gentle'}))
            again = devicecare.Ledger(p, lambda: '2026-12-18')
            self.assertEqual((again.total, again.today(), again.session), (8_000_000, 2_000_000, 0))
            week = again.last_days(7)
            self.assertEqual(len(week), 7); self.assertEqual(week[-1], ('2026-12-18', 2_000_000)); self.assertEqual(week[-2], ('2026-12-17', 6_000_000))
            self.assertEqual(json.loads(p.read_text())['prefs'], {'pace': 'gentle'})

    def test_old_days_are_pruned_and_corrupt_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'dc.json'
            led = devicecare.Ledger(p, lambda: '2027-01-01')
            led.days = {f'2026-{m:02d}-{dd:02d}': 1 for m in range(1, 13) for dd in range(1, 29)}
            led.flush()
            self.assertEqual(len(devicecare.Ledger(p).days), devicecare.KEEP_DAYS)
            p.write_text('{not json', encoding='utf-8')
            self.assertEqual(devicecare.Ledger(p).total, 0)

    def test_writing_the_log_is_throttled(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'dc.json'; clk = FakeClock()
            led = devicecare.Ledger(p, clock=clk)
            led.add(10_000); self.assertFalse(p.exists())                 # small writes do not hit the disk every time
            clk.t += devicecare.FLUSH_SECONDS + 1; led.add(10_000); self.assertTrue(p.exists())


class CareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.care = devicecare.Care(); self.care.configure(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_prefs_are_validated_and_persisted(self):
        self.care.set_prefs(pace='Gentle (120 MB/s)', budget_gb=25, pace_custom_mbps=9999, track=False)
        p = self.care.prefs
        self.assertEqual((p['pace'], p['budget_gb'], p['track']), ('gentle', 25.0, False))
        self.assertEqual(p['pace_custom_mbps'], 80)                        # out of range -> unchanged
        again = devicecare.Care(); again.configure(self.tmp.name)
        self.assertEqual(again.prefs, p)
        self.care.set_prefs(pace='whatever', budget_gb=-5)
        self.assertEqual((self.care.prefs['pace'], self.care.prefs['budget_gb']), ('gentle', 25.0))

    def test_pace_speeds(self):
        self.assertEqual(self.care.pace_bps(), 0); self.assertFalse(self.care.paced())
        self.care.set_prefs(pace='gentle'); self.assertEqual(self.care.pace_bps(), 120e6)
        self.care.set_prefs(pace='protective'); self.assertEqual(self.care.pace_bps(), 50e6)
        self.care.set_prefs(pace='custom', pace_custom_mbps=33); self.assertEqual(self.care.pace_bps(), 33e6)

    def test_plan_text_and_budget_warning(self):
        t = self.care.plan(6.2e9, 'the merged checkpoint')
        self.assertIn('6.20 GB', t); self.assertNotIn('budget', t)
        self.care.set_prefs(budget_gb=10); self.care.ledger.add(5e9)
        self.assertIn('passes your daily budget', self.care.plan(6.2e9, 'x'))
        self.assertIn('daily budget', self.care.plan_note())
        self.care.set_prefs(pace='protective'); self.assertIn('paced at 50 MB/s', self.care.plan(1e9, 'x'))
        self.care.finish_job(); self.assertEqual(self.care.plan_note(), '')

    def test_tracking_can_be_turned_off(self):
        self.care.set_prefs(track=False); self.care.record_write(10 ** 6)
        self.assertEqual(self.care.ledger.total, 0); self.assertIsNone(self.care.live())

    def test_uploads_do_not_leave_a_stale_announcement(self):
        with mock.patch.object(devicecare, 'CARE', self.care):
            guards.check_disk_space(self.tmp.name, 3e6, 'uploading x', announce=False)
        self.assertEqual(self.care.plan_note(), '')

    def test_announcement_expires_after_the_job(self):
        self.care.plan(1e9, 'x')
        self.care._plan['t'] -= 500
        self.assertEqual(self.care.plan_note(), '')

    def test_check_disk_space_announces_the_write(self):
        with mock.patch.object(devicecare, 'CARE', self.care):
            guards.check_disk_space(self.tmp.name, 3e6, 'the test file')
        self.assertIn('3.00 MB', self.care.plan_note())

    def test_card_html_is_well_formed_and_flags_problems(self):
        self.care.set_prefs(budget_gb=0.001); self.care.ledger.add(5_000_000)
        st = self.care.status(); st['ram_low'] = True; st['plan'] = 'Disk write: <b>x</b>'
        h = devicecare.html_card(st)
        ET.fromstring(f'<root>{h}</root>')
        self.assertIn('budget has been reached', h); self.assertIn('Free RAM is low', h)
        self.assertNotIn('<b>x</b>', h)                                    # text is escaped
        self.assertEqual(h.count('mb-care-bar"'), 7)

    def test_human_sizes(self):
        self.assertEqual(devicecare.human(0), '0 B'); self.assertEqual(devicecare.human(1500), '2 KB')
        self.assertEqual(devicecare.human(2.5e9), '2.50 GB'); self.assertEqual(devicecare.human(25e9), '25.0 GB')
        self.assertEqual(devicecare.human(None), '—')


class DurableWriterTests(unittest.TestCase):
    """The pacing/ledger hooks must never change the bytes that reach the file."""

    def setUp(self):
        import engine
        self.engine = engine
        self.tmp = tempfile.TemporaryDirectory()
        self.care = devicecare.Care(); self.care.configure(self.tmp.name)
        self.clk = FakeClock(); self.care.pacer = devicecare.Pacer(self.clk, self.clk.sleep)
        self.patch = mock.patch.object(devicecare, 'CARE', self.care); self.patch.start()
        self.payload = os.urandom(20 * 1024 * 1024 + 123)

    def tearDown(self):
        self.patch.stop(); self.tmp.cleanup()

    def _write(self, pieces):
        p = Path(self.tmp.name) / 'out.bin'
        with open(p, 'wb') as raw:
            w = self.engine._DurableWriter(raw)
            for piece in pieces:
                w.write(piece)
            w.final_sync()
        return p

    def test_unpaced_output_is_identical_and_counted(self):
        p = self._write([self.payload[:7], self.payload[7:]])
        self.assertEqual(p.read_bytes(), self.payload)
        self.assertEqual(self.care.ledger.total, len(self.payload))
        self.assertEqual(self.clk.t, 1000.0)                                # no sleeping when pacing is off
        self.assertTrue((Path(self.tmp.name) / devicecare.FILE_NAME).exists())     # final_sync wrote the log

    def test_paced_output_is_identical_and_really_slower(self):
        self.care.set_prefs(pace='custom', pace_custom_mbps=20)
        p = self._write([self.payload[:5000], self.payload[5000:]])
        self.assertEqual(p.read_bytes(), self.payload)
        self.assertEqual(self.care.ledger.total, len(self.payload))
        self.assertGreaterEqual(self.clk.t - 1000.0, (len(self.payload) - 8 * 1024 * 1024) / 20e6 - 0.5)

    def test_memoryview_and_bytearray_inputs(self):
        self.care.set_prefs(pace='custom', pace_custom_mbps=500)
        p = self._write([memoryview(self.payload), bytearray(b'tail')])
        self.assertEqual(p.read_bytes(), self.payload + b'tail')

    def test_flush_cadence_follows_the_mode(self):
        import engine
        with tempfile.TemporaryFile() as f, mock.patch('engine.os.fsync') as fs:
            resources.apply('eco', psutil_mod=None, torch_mod=SimpleNamespace(set_num_threads=lambda n: None), os_name='posix')
            try:
                w = engine._DurableWriter(f)
                for _ in range(3):
                    w.write(b'x' * (30 * 1024 * 1024))
                self.assertEqual(fs.call_count, 1)                          # Eco: every 64 MB -> once in 90 MB
            finally:
                resources.apply('balanced', psutil_mod=None, torch_mod=SimpleNamespace(set_num_threads=lambda n: None), os_name='posix')
        with tempfile.TemporaryFile() as f, mock.patch('engine.os.fsync') as fs:
            w = engine._DurableWriter(f)
            for _ in range(3):
                w.write(b'x' * (30 * 1024 * 1024))
            self.assertEqual(fs.call_count, 0)                              # Balanced: 200 MB unchanged

    def test_real_safetensors_merge_output_is_unchanged_by_pacing(self):
        """A full _stream_safetensors write, paced vs unpaced, must produce the same file."""
        import torch
        specs = [('a', 'F16', [4, 4]), ('b', 'F32', [3]), ('c', 'F16', [2, 8])]
        tens = {k: torch.arange(math.prod(s), dtype=torch.float16 if d == 'F16' else torch.float32).reshape(s) for k, d, s in specs}
        outs = []
        for pace in ('off', 'custom'):
            self.care.set_prefs(pace=pace, pace_custom_mbps=5)
            p = Path(self.tmp.name) / f'{pace}.safetensors'
            self.engine._stream_safetensors(p, specs, {'format': 'pt'}, lambda k: tens[k], lambda pct: None, lambda m: None)
            outs.append(p.read_bytes())
        self.assertEqual(outs[0], outs[1])
        from safetensors import safe_open
        with safe_open(str(Path(self.tmp.name) / 'custom.safetensors'), 'pt') as f:
            self.assertEqual(sorted(f.keys()), ['a', 'b', 'c'])


class UiWiringTests(unittest.TestCase):
    def test_header_has_disk_and_mode_controls_and_settings_cards(self):
        src = (ROOT / 'app.py').read_text(encoding='utf-8')
        for needle in ("elem_id='mb-resmode'", "elem_id='mb-set-resmode'", "_title('Device Care'", "_title('Resource mode'",
                       'devicecare.CARE.configure(DATA_DIR)', 'guards.JOB_START_HOOKS.append(resources.on_job_start)',
                       "data['res_mode'] = resources.current()"):
            self.assertIn(needle, src)
        self.assertLess(src.index("_title('Resource mode'"), src.index("_title('Appearance'"))

    def test_disk_chip_shows_only_when_there_is_activity(self):
        import ui_parts
        quiet = {'ok': True, 'w_bps': 0.0, 'r_bps': 0.0, 'w_total': 0, 'r_total': 0}
        busy = {'ok': True, 'w_bps': 218e6, 'r_bps': 40e6, 'w_total': 1, 'r_total': 1}
        c = devicecare.Care()
        with mock.patch.object(devicecare, 'CARE', c):
            with mock.patch.object(c, 'live', return_value=quiet):
                self.assertEqual(ui_parts._disk_chips(False), [])
                self.assertEqual(len(ui_parts._disk_chips(True)), 1)       # always visible while a job runs
            with mock.patch.object(c, 'live', return_value=busy):
                chips = ui_parts._disk_chips(False)
                self.assertIn('Disk W 218 · R 40 MB/s', chips[0])
            with mock.patch.object(c, 'live', return_value=None):
                self.assertEqual(ui_parts._disk_chips(True), [])

    def test_low_ram_chip(self):
        import ui_parts
        c = devicecare.Care()
        with mock.patch.object(devicecare, 'CARE', c), mock.patch.object(c, 'live', return_value=None), \
                mock.patch.object(c, 'ram_low', return_value=True):
            self.assertIn('Low RAM', ''.join(ui_parts._disk_chips(True)))
            self.assertEqual(ui_parts._disk_chips(False), [])


if __name__ == '__main__':
    unittest.main()
