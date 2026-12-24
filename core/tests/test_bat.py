"""Static checks + a flow emulator for webui.bat / webui-user.bat.

cmd.exe cannot run here, so these tests guard against the mistakes that actually break batch files:
  * a stray ')' inside a ( ... ) block ends the block early -> "was unexpected at this time"
    (this exact mistake once shipped: "(or 3.11)" inside an echo)  => multi-line blocks are forbidden
  * LF-only line endings, non-ASCII bytes, & | < > ^ in comments, unquoted paths in echo
  * goto / call targets that do not exist
and an emulator of the small batch subset used runs the control flow through every scenario."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BAT_FILES = ['webui.bat', 'webui-user.bat', 'check-system.bat']


def lines_of(name):
    return (ROOT / name).read_bytes().decode('ascii').split('\r\n')


def strip_quoted(s):
    return re.sub(r'"[^"]*"', '""', s)


class BatStaticChecks(unittest.TestCase):
    def test_crlf_and_pure_ascii(self):
        for name in BAT_FILES:
            raw = (ROOT / name).read_bytes()
            raw.decode('ascii')                                   # raises on any non-ASCII byte
            self.assertNotIn(b'\x00', raw)
            self.assertEqual(raw.count(b'\n'), raw.count(b'\r\n'), f'{name}: lone LF line endings')

    def test_no_multiline_blocks_and_no_stray_parens_at_line_start(self):
        for name in BAT_FILES:
            for n, line in enumerate(lines_of(name), 1):
                s = strip_quoted(line).rstrip()
                self.assertFalse(s.endswith('(') and not s.endswith('^('),
                                 f'{name}:{n}: multi-line ( block ) - one stray ")" inside it breaks the whole script: {line!r}')
                self.assertFalse(s.lstrip().startswith(')'), f'{name}:{n}: line starts with ")"')

    def test_comments_contain_no_command_separators(self):
        for name in BAT_FILES:
            for n, line in enumerate(lines_of(name), 1):
                if re.match(r'\s*(rem\b|::)', line, re.I):
                    self.assertIsNone(re.search(r'[&|<>^]', line), f'{name}:{n}: special character in a comment: {line!r}')

    def test_paths_are_quoted_when_echoed(self):
        for name in BAT_FILES:
            for n, line in enumerate(lines_of(name), 1):
                if re.match(r'\s*echo\b', line, re.I):
                    for var in ('%CD%', '%~dp0'):
                        if var in line:
                            self.assertIn('"' + var + '"', line, f'{name}:{n}: {var} must be quoted ("C:\\R&D" would break echo)')

    def test_goto_and_call_targets_exist(self):
        for name in BAT_FILES:
            ls = lines_of(name)
            labels = {l.strip()[1:].split()[0].lower() for l in ls if re.match(r'\s*:[^:\s]', l)}
            for n, l in enumerate(ls, 1):
                for m in re.finditer(r'\b(?:goto|call)\s+:(\w+)', l, re.I):
                    if m.group(1).lower() != 'eof':
                        self.assertIn(m.group(1).lower(), labels, f'{name}:{n}: unknown label {m.group(1)}')

    def test_user_settings_file_only_sets_variables(self):
        for n, line in enumerate(lines_of('webui-user.bat'), 1):
            s = line.strip()
            if not s or re.match(r'(rem\b|::)', s, re.I) or s.lower() == '@echo off':
                continue
            self.assertRegex(s, r'^set "?[A-Za-z_]\w*=', f'webui-user.bat:{n}: only "set" lines belong here: {line!r}')

    def test_python_floor_matches_the_launcher(self):
        text = '\n'.join(lines_of('webui.bat'))
        self.assertIn('sys.version_info >= (3, 11)', text)
        self.assertIn('sys.version_info < (3, 11)', (ROOT / 'tools' / 'launcher.py').read_text(encoding='utf-8'))

    def test_hands_over_to_the_launcher_with_all_arguments(self):
        self.assertTrue(any(re.match(r'%PYTHON%\s+tools\\launcher\.py\s+%\*', l.strip()) for l in lines_of('webui.bat')))


# ───────────────────────────── emulator for the subset used ─────────────────────────────
class Emu:
    """Runs webui.bat's control flow. `runner(cmdline) -> exit code` stands in for external programs."""
    def __init__(self, name, files, runner, env=None, args=''):
        self.ls = lines_of(name)
        self.files, self.runner, self.args = set(files), runner, args
        self.env = {k.lower(): v for k, v in (env or {}).items()}
        self.env['errorlevel'] = '0'
        self.out, self.pauses, self.ran = [], 0, []
        self.labels = {l.strip()[1:].split()[0].lower(): i for i, l in enumerate(self.ls) if re.match(r'\s*:[^:\s]', l)}

    def expand(self, s):
        s = s.replace('%*', self.args).replace('%CD%', 'C:\\app')
        return re.sub(r'%(\w+)%', lambda m: self.env.get(m.group(1).lower(), ''), s)

    def run(self, user_env=None):
        pc, stack, steps = 0, [], 0
        while pc < len(self.ls):
            steps += 1
            self.assertion = steps < 2000
            if steps > 2000:
                raise RuntimeError('infinite loop in batch flow')
            line = self.ls[pc].strip()
            pc += 1
            if not line or line.startswith(':') or re.match(r'(rem\b|@echo|setlocal|chcp|cd\s)', line, re.I):
                continue
            res = self.exec(line, user_env)
            if res is None:
                continue
            kind, val = res
            if kind == 'goto':
                if val == 'eof':
                    if stack: pc = stack.pop()
                    else: return int(self.env['errorlevel'])
                else: pc = self.labels[val]
            elif kind == 'call':
                stack.append(pc); pc = self.labels[val]
            elif kind == 'exit':
                self.env['errorlevel'] = str(val)
                if stack: pc = stack.pop()
                else: return val
        return int(self.env['errorlevel'])

    def exec(self, line, user_env):
        l = re.sub(r'\s*\d?>+\s*nul(\s+2>&1)?', '', line, flags=re.I)
        m = re.match(r'if\s+(not\s+)?(exist|defined|errorlevel)\s+("?[^"\s]+"?)\s+(.*)$', l, re.I)
        if m:
            neg, kind, arg, rest = bool(m.group(1)), m.group(2).lower(), m.group(3).strip('"'), m.group(4)
            if kind == 'exist':
                cond = arg in self.files
            elif kind == 'defined':
                cond = bool(self.env.get(arg.lower()))
            else:
                cond = int(self.env['errorlevel']) >= int(arg)
            return self.exec(rest, user_env) if cond != neg else None
        m = re.match(r'if\s+"([^"]*)"=="([^"]*)"\s+(.*)$', self.expand(l), re.I)
        if m:
            return self.exec(m.group(3), user_env) if m.group(1) == m.group(2) else None
        m = re.match(r'goto\s+:(\w+)', l, re.I)
        if m: return ('goto', m.group(1).lower())
        m = re.match(r'call\s+:(\w+)', l, re.I)
        if m: return ('call', m.group(1).lower())
        if re.match(r'call\s+"webui-user\.bat"', l, re.I):
            for k, v in (user_env or {}).items(): self.env[k.lower()] = v
            return None
        m = re.match(r'exit\s+/b\s+(\S+)', self.expand(l), re.I)
        if m: return ('exit', int(m.group(1)))
        m = re.match(r'set\s+"?(\w+)=([^"]*)"?\s*$', l, re.I)
        if m:
            if m.group(2): self.env[m.group(1).lower()] = self.expand(m.group(2))
            else: self.env.pop(m.group(1).lower(), None)
            return None
        if re.match(r'echo\b', l, re.I):
            self.out.append(self.expand(l[4:].lstrip('. ') if l.lower().startswith('echo.') else l[5:]))
            return None
        if l.lower() == 'pause':
            self.pauses += 1
            return None
        cmd = self.expand(l)
        self.ran.append(cmd)
        self.env['errorlevel'] = str(self.runner(cmd))
        return None


def python_world(available, launcher_rc=0):
    """available: python commands that exist and are >= 3.11"""
    def runner(cmd):
        if 'launcher.py' in cmd:
            return launcher_rc
        head = cmd.split(' -c ')[0].strip()
        return 0 if head in available else 9009                  # 9009 = "not recognized", like cmd.exe
    return runner


ALL = ['tools\\launcher.py', 'tools\\check_system.py', 'core\\app.py', 'requirements.txt', 'core\\setup_workspace.py', 'webui-user.bat']


class BatFlow(unittest.TestCase):
    def go(self, available, files=ALL, launcher_rc=0, user_env=None, args=''):
        e = Emu('webui.bat', files, python_world(available, launcher_rc), args=args)
        rc = e.run(user_env)
        return rc, e

    def test_uses_py_launcher_first_and_passes_all_arguments(self):
        rc, e = self.go({'py -3', 'python'}, args='--reinstall --port 7861')
        self.assertEqual(rc, 0); self.assertEqual(e.pauses, 0)
        self.assertEqual(e.ran[-1], 'py -3 tools\\launcher.py --reinstall --port 7861')

    def test_falls_back_to_python_then_python3(self):
        self.assertEqual(self.go({'python'})[1].ran[-1], 'python tools\\launcher.py ')
        self.assertEqual(self.go({'python3'})[1].ran[-1], 'python3 tools\\launcher.py ')

    def test_no_suitable_python_explains_and_pauses(self):
        rc, e = self.go(set())
        self.assertEqual(rc, 1); self.assertEqual(e.pauses, 1)
        self.assertTrue(any('3.11 or newer was not found' in o for o in e.out))
        self.assertFalse(any('launcher.py' in c for c in e.ran), 'must not start the launcher without Python')

    def test_user_defined_python_is_validated_and_used(self):
        rc, e = self.go({'C:\\py\\python.exe'}, user_env={'PYTHON': 'C:\\py\\python.exe'})
        self.assertEqual(rc, 0); self.assertTrue(e.ran[-1].startswith('C:\\py\\python.exe tools\\launcher.py'))
        rc, e = self.go({'py -3'}, user_env={'PYTHON': 'C:\\broken\\python.exe'})
        self.assertEqual(rc, 1); self.assertTrue(any('not a working Python' in o for o in e.out))

    def test_incomplete_folder_is_reported(self):
        for missing in ('tools\\launcher.py', 'core\\app.py', 'requirements.txt', 'core\\setup_workspace.py'):
            rc, e = self.go({'py -3'}, files=[f for f in ALL if f != missing])
            self.assertEqual(rc, 1, missing); self.assertTrue(any('not a complete' in o for o in e.out))

    def test_launcher_failure_shows_its_code_pauses_and_propagates(self):
        rc, e = self.go({'py -3'}, launcher_rc=3)
        self.assertEqual(rc, 3); self.assertEqual(e.pauses, 1)
        self.assertTrue(any('error code 3' in o for o in e.out)); self.assertTrue(any('--doctor' in o for o in e.out))

    def test_success_does_not_pause(self):
        rc, e = self.go({'py -3'}, launcher_rc=0)
        self.assertEqual((rc, e.pauses), (0, 0))

    def test_the_try_python_subroutine_is_never_fallen_into(self):
        # reaching :have_python / :no_python must never execute :try_python's exit by fall-through
        rc, e = self.go({'python'})
        self.assertEqual(sum('-c' in c for c in e.ran), 3)          # py -3 (fail), python (ok), then validation


if __name__ == '__main__':
    unittest.main()
