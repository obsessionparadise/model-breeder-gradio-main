"""
Model Breeder — system check (runs BEFORE anything is downloaded)
==================================================================
Standard library only, so it works on a bare Python before the virtual environment exists.
It never downloads or installs anything and changes nothing on your PC (it only creates and deletes one tiny
test file to prove the folder is writable, and makes a few short web requests to see whether the sites that
the installer needs can be reached).

    check-system.bat               (Windows)       ./check-system.sh   (Linux / macOS)
    python tools/check_system.py [--gate] [--offline] [--json] [--save]

--gate      short output for the launcher: only problems; exit code 2 if installing cannot work
--offline   skip the network checks
--json      machine-readable result
--save      also write the report to model_breeder_data/logs/system_check.txt

Exit codes: 0 = fine (maybe with warnings), 2 = at least one blocking problem.
"""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional

ROOT = Path(__file__).resolve().parent.parent

OK, INFO, WARN, FAIL = 'ok', 'info', 'warn', 'fail'
TAGS = {OK: '[ OK ]', INFO: '[INFO]', WARN: '[WARN]', FAIL: '[FAIL]'}

MIN_PY, NEW_PY = (3, 11), (3, 14)
GB = 1024 ** 3
FREE_FAIL_GB, FREE_WARN_GB = 6, 15          # first install: PyTorch + libraries are several GB
RAM_FAIL_GB, RAM_WARN_GB = 3, 8
# NVIDIA driver needed by each PyTorch CUDA build (Windows / Linux minimum, rounded up)
DRIVER_FOR_CUDA = {'cu128': 570, 'cu126': 560, 'cu124': 550, 'cu121': 530, 'cu118': 520}
DEFAULT_TORCH_INDEX = 'https://download.pytorch.org/whl/cu128'


class Check:
    __slots__ = ('level', 'title', 'detail', 'fix')

    def __init__(self, level: str, title: str, detail: str = '', fix: str = ''):
        self.level, self.title, self.detail, self.fix = level, title, detail, fix

    def as_dict(self) -> dict:
        return {'level': self.level, 'title': self.title, 'detail': self.detail, 'fix': self.fix}


# ─────────────────────────────────────────────────────────────────────────
# Probes (small, replaceable in tests)
# ─────────────────────────────────────────────────────────────────────────
def total_ram_bytes() -> Optional[int]:
    try:
        if os.name == 'nt':
            import ctypes

            class MEM(ctypes.Structure):
                _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                            ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                            ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                            ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                            ('sullAvailExtendedVirtual', ctypes.c_ulonglong)]
            m = MEM()
            m.dwLength = ctypes.sizeof(MEM)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return int(m.ullTotalPhys)
            return None
        if sys.platform.startswith('linux'):
            for line in Path('/proc/meminfo').read_text().splitlines():
                if line.startswith('MemTotal:'):
                    return int(line.split()[1]) * 1024
        if sys.platform == 'darwin':
            return int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True, timeout=5).stdout.strip())
    except Exception:
        return None
    return None


def nvidia_gpus() -> Optional[List[dict]]:
    """[{'name','vram_mb','driver'}] from nvidia-smi, [] if the tool exists but reports no GPU, None if there is no tool."""
    exe = shutil.which('nvidia-smi')
    if not exe:
        for cand in (r'C:\Windows\System32\nvidia-smi.exe', r'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'):
            if Path(cand).exists():
                exe = cand
                break
    if not exe:
        return None
    try:
        r = subprocess.run([exe, '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=20)
    except Exception:
        return []
    out = []
    if r.returncode == 0:
        for line in (r.stdout or '').splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 3:
                try:
                    out.append({'name': parts[0], 'vram_mb': int(float(parts[1])), 'driver': parts[2]})
                except ValueError:
                    continue
    return out


def reachable(url: str, timeout: float = 6.0) -> Optional[str]:
    """None when the site answers (any HTTP status), otherwise a short reason. Certificates are verified."""
    req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'ModelBreeder-system-check'})
    try:
        urllib.request.urlopen(req, timeout=timeout).close()
        return None
    except urllib.error.HTTPError:
        return None                                   # the server answered, so the connection works
    except urllib.error.URLError as e:
        return str(getattr(e, 'reason', e))[:120]
    except Exception as e:
        return f'{type(e).__name__}: {e}'[:120]


def vc_runtime_present() -> Optional[bool]:
    if os.name != 'nt':
        return None
    try:
        import ctypes
        for dll in ('vcruntime140.dll', 'msvcp140.dll'):
            ctypes.WinDLL(dll)
        return True
    except OSError:
        return False
    except Exception:
        return None


def long_paths_enabled() -> Optional[bool]:
    if os.name != 'nt':
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\FileSystem') as k:
            return bool(winreg.QueryValueEx(k, 'LongPathsEnabled')[0])
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────
# Individual checks (pure functions of their inputs)
# ─────────────────────────────────────────────────────────────────────────
def check_os(system: str = None, release: str = None, machine: str = None) -> Check:
    system, release, machine = system or platform.system(), release or platform.release(), machine or platform.machine()
    desc = f'{system} {release} ({machine})'
    if machine.lower() in ('x86', 'i386', 'i686'):
        return Check(FAIL, 'Operating system', f'{desc} is 32-bit.', 'PyTorch needs a 64-bit operating system.')
    if system == 'Windows' and release in ('7', '8', 'Vista', 'XP', '8.1'):
        return Check(FAIL, 'Operating system', f'{desc} is too old.', 'Use Windows 10 or Windows 11.')
    return Check(OK, 'Operating system', desc)


def check_python(version=None, is64: bool = None, executable: str = None) -> List[Check]:
    v = tuple(version or sys.version_info[:3])
    is64 = (sys.maxsize > 2 ** 32) if is64 is None else is64
    out = []
    text = f'{v[0]}.{v[1]}.{v[2]} ({"64" if is64 else "32"}-bit) at {executable or sys.executable}'
    if v[:2] < MIN_PY:
        out.append(Check(FAIL, 'Python', f'{text} is too old.',
                         'Install 64-bit Python 3.12 from https://www.python.org/downloads/ and tick "Add python.exe to PATH".'))
    elif v[:2] >= NEW_PY:
        out.append(Check(WARN, 'Python', f'{text} is very new.',
                         'If installing PyTorch fails, use Python 3.12 (3.11 also works).'))
    else:
        out.append(Check(OK, 'Python', text))
    if not is64:
        out.append(Check(FAIL, 'Python bitness', 'This is a 32-bit Python.', 'Install the 64-bit version of Python.'))
    return out


def check_python_modules(has_venv: bool = None, has_ensurepip: bool = None) -> Check:
    if has_venv is None:
        has_venv = importlib.util.find_spec('venv') is not None
    if has_ensurepip is None:
        has_ensurepip = importlib.util.find_spec('ensurepip') is not None
    if has_venv and has_ensurepip:
        return Check(OK, 'Python venv and pip', 'Available.')
    return Check(FAIL, 'Python venv and pip', 'The venv or pip part of Python is missing.',
                 'Reinstall Python from python.org (keep "pip" ticked), or on Linux run: sudo apt install python3-venv python3-pip')


def check_folder(root: Path, writable: Callable[[Path], bool] = None) -> List[Check]:
    p = str(root)
    low = p.lower().replace('/', '\\')
    out = []
    if any(m in low for m in ('.zip\\', '\\temp\\temp1_', '\\rar$', '\\appdata\\local\\temp\\')):
        out.append(Check(FAIL, 'Install folder', f'{p}\nIt looks like you are running Model Breeder from inside a zip file or a temporary folder.',
                         'Extract the WHOLE zip (right-click, Extract All) to a normal folder such as C:\\ModelBreeder, then start it from there.'))
    elif any(m in low for m in ('\\program files', '\\windows\\')):
        out.append(Check(WARN, 'Install folder', f'{p}\nProgram Files is protected; the app may be unable to write its files there.',
                         'Move the folder to something like C:\\ModelBreeder.'))
    elif any(m in low for m in ('\\onedrive', '\\dropbox', '\\icloud', '\\google drive', '\\googledrive')):
        out.append(Check(WARN, 'Install folder', f'{p}\nThis folder is synced to the cloud. Sync tools lock files and upload multi-GB models.',
                         'Move it outside OneDrive / Dropbox, or set MODEL_BREEDER_DIR in webui-user.bat to a plain folder.'))
    else:
        out.append(Check(OK, 'Install folder', p))
    if not p.isascii():
        out.append(Check(WARN, 'Folder name characters', 'The path contains non-English characters.',
                         'Some libraries struggle with them. A folder like C:\\ModelBreeder is safest.'))
    if len(p) > 90:
        out.append(Check(WARN, 'Folder path length', f'{len(p)} characters is long.', 'Use a shorter folder such as C:\\ModelBreeder.'))
    w = writable or _can_write
    if not w(root):
        out.append(Check(FAIL, 'Write permission', f'Cannot create files in {p}.',
                         'Pick a folder you own (for example in Documents or on drive C:\\ModelBreeder), not a protected one.'))
    else:
        out.append(Check(OK, 'Write permission', 'The folder is writable.'))
    return out


def _can_write(folder: Path) -> bool:
    try:
        with tempfile.NamedTemporaryFile(dir=str(folder), prefix='.mb_write_test_', delete=True) as f:
            f.write(b'x')
        return True
    except OSError:
        return False


def check_disk(path: Path, label: str, free_bytes: Optional[int] = None, fail_gb=FREE_FAIL_GB, warn_gb=FREE_WARN_GB,
               what: str = 'the first installation (PyTorch and the libraries are several GB)') -> Check:
    if free_bytes is None:
        try:
            probe = path
            while not probe.exists() and probe.parent != probe:
                probe = probe.parent
            free_bytes = shutil.disk_usage(str(probe)).free
        except OSError:
            return Check(WARN, label, 'Could not read the free space.')
    gb = free_bytes / GB
    if gb < fail_gb:
        return Check(FAIL, label, f'Only {gb:.1f} GB free; {fail_gb} GB is the minimum for {what}.',
                     'Free some space on this drive, or move the folder to a bigger drive.')
    if gb < warn_gb:
        return Check(WARN, label, f'{gb:.1f} GB free. Enough to install, but models are 2-25 GB each.',
                     'Set MODEL_BREEDER_DIR in webui-user.bat to a folder on a drive with more room.')
    return Check(OK, label, f'{gb:.0f} GB free.')


def check_ram(total: Optional[int]) -> Check:
    if total is None:
        return Check(INFO, 'Memory (RAM)', 'Could not be read.')
    gb = total / GB
    if gb < RAM_FAIL_GB:
        return Check(FAIL, 'Memory (RAM)', f'{gb:.1f} GB installed.', f'At least {RAM_FAIL_GB} GB are needed to run the program at all (8 GB or more is comfortable).')
    if gb < RAM_WARN_GB:
        return Check(WARN, 'Memory (RAM)', f'{gb:.1f} GB installed.',
                     'It will work for merging (files are processed piece by piece), but close other programs and tick Settings -> Memory -> "Reduce heavy RAM use".')
    return Check(OK, 'Memory (RAM)', f'{gb:.0f} GB installed.')


def _driver_major(text: str) -> Optional[int]:
    try:
        return int(str(text).strip().split('.')[0])
    except ValueError:
        return None


def check_gpu(gpus: Optional[list], torch_index: str = None) -> List[Check]:
    index = (torch_index if torch_index is not None else os.environ.get('TORCH_INDEX_URL', DEFAULT_TORCH_INDEX)).strip()
    tag = index.rstrip('/').rsplit('/', 1)[-1].lower()
    if gpus is None:
        return [Check(INFO, 'Graphics card', 'No NVIDIA graphics card (or no nvidia-smi) found.',
                      'The program runs in CPU mode: merging and baking work normally; generating pictures is much slower. '
                      '(AMD and Intel cards are not used by the PyTorch build this installer picks.)')]
    if not gpus:
        return [Check(WARN, 'Graphics card', 'nvidia-smi is installed but reports no usable GPU.',
                      'Update or reinstall the NVIDIA driver, then run this check again.')]
    out = []
    for g in gpus:
        gb = g['vram_mb'] / 1024
        line = f"{g['name']} - {gb:.0f} GB video memory - driver {g['driver']}"
        if gb < 4:
            out.append(Check(WARN, 'Graphics card', line, 'Less than 4 GB of video memory: use Generate -> Speed / memory -> Lowest VRAM.'))
        else:
            out.append(Check(OK, 'Graphics card', line))
        need = DRIVER_FOR_CUDA.get(tag)
        major = _driver_major(g['driver'])
        if need and major is not None and major < need:
            out.append(Check(WARN, 'NVIDIA driver', f"Driver {g['driver']} is older than the {need} needed by the {tag.upper()} PyTorch build.",
                             'Update the NVIDIA driver (nvidia.com/drivers), or set TORCH_INDEX_URL to an older build in webui-user.bat '
                             '(cu126 needs 560+, cu124 needs 550+).'))
        break                                        # the first card is the one the app uses
    return out


def check_windows_extras(vc: Optional[bool], long_paths: Optional[bool], path_len: int) -> List[Check]:
    out = []
    if vc is False:
        out.append(Check(WARN, 'Visual C++ runtime', 'The Microsoft Visual C++ runtime was not found.',
                         'PyTorch needs it. Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe'))
    elif vc is True:
        out.append(Check(OK, 'Visual C++ runtime', 'Installed.'))
    if long_paths is False and path_len > 60:
        out.append(Check(WARN, 'Windows long paths', 'Long paths are switched off in Windows and your folder path is fairly long.',
                         'Use a shorter folder (C:\\ModelBreeder) or enable long paths (search "Enable Win32 long paths").'))
    return out


def check_network(need_torch: bool, probe: Callable[[str], Optional[str]] = reachable, installing: bool = True) -> List[Check]:
    level = FAIL if installing else WARN
    out = []
    targets = [('https://pypi.org/simple/', 'Python packages (pypi.org)', level, 'Needed to install the libraries.')]
    if need_torch:
        targets.append(('https://download.pytorch.org/whl/', 'PyTorch downloads (download.pytorch.org)', level,
                        'Needed to install the CUDA build of PyTorch.'))
    targets.append(('https://huggingface.co/', 'Hugging Face (huggingface.co)', INFO, 'Only needed to download models such as Z-Image or Krea 2.'))
    targets.append(('https://api.github.com/', 'GitHub (update check)', INFO, 'Only needed for About / Settings -> Updates.'))
    for url, label, lvl, why in targets:
        err = probe(url)
        if err is None:
            out.append(Check(OK, label, 'Reachable.'))
        else:
            fix = 'Check your internet connection, VPN, proxy or firewall (allow python.exe).' if lvl != INFO else 'Optional.'
            out.append(Check(lvl, label, f'Cannot connect ({err}). {why}', fix))
    return out


def _same_volume(a: Path, b: Path) -> bool:
    try:
        if os.name == 'nt':
            return os.path.splitdrive(str(a.resolve()))[0].lower() == os.path.splitdrive(str(b.resolve()))[0].lower()
        probe = b
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        return os.stat(str(a)).st_dev == os.stat(str(probe)).st_dev
    except OSError:
        return True


# ─────────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────────
def run_checks(root: Path = ROOT, offline: bool = False, installing: bool = None) -> List[Check]:
    root = Path(root)
    if installing is None:
        installing = not (root / 'venv').exists()
    res: List[Check] = [check_os()]
    res += check_python()
    res.append(check_python_modules())
    res += check_folder(root)
    res.append(check_disk(root, 'Free disk space (install drive)'))
    data = Path(os.environ.get('MODEL_BREEDER_DIR') or (root / 'model_breeder_data'))
    same_drive = _same_volume(root, data)
    if not same_drive:
        res.append(check_disk(data, 'Free disk space (your model folder)', fail_gb=1, warn_gb=20, what='your models'))
    res.append(check_ram(total_ram_bytes()))
    gpus = nvidia_gpus()
    res += check_gpu(gpus)
    res += check_windows_extras(vc_runtime_present(), long_paths_enabled(), len(str(root)))
    if not offline:
        index = os.environ.get('TORCH_INDEX_URL', DEFAULT_TORCH_INDEX).strip().lower()
        need_torch = bool(gpus) and index not in ('', 'cpu', 'none', '0')
        res += check_network(need_torch, installing=installing)
    else:
        res.append(Check(INFO, 'Internet', 'Skipped (--offline).'))
    return res


def verdict(results: List[Check]) -> tuple:
    fails = [c for c in results if c.level == FAIL]
    warns = [c for c in results if c.level == WARN]
    if fails:
        return 'fail', f'{len(fails)} problem(s) must be fixed before installing.'
    if warns:
        return 'warn', f'Ready to install, with {len(warns)} thing(s) worth a look.'
    return 'ok', 'Your PC is ready. Nothing needs fixing.'


def format_report(results: List[Check], gate: bool = False) -> str:
    lines = []
    if not gate:
        lines += ['Model Breeder - system check', '=' * 60, '']
    for c in results:
        if gate and c.level in (OK, INFO):
            continue
        lines.append(f'{TAGS[c.level]} {c.title}')
        for ln in c.detail.splitlines():
            lines.append(f'        {ln}')
        if c.fix and c.level in (WARN, FAIL):
            lines.append(f'        -> {c.fix}')
    kind, text = verdict(results)
    if lines:
        lines.append('')
    lines.append(('RESULT: ' if not gate else '') + text)
    return '\n'.join(lines)


def main(argv: list) -> int:
    gate, offline = '--gate' in argv, '--offline' in argv
    res = run_checks(offline=offline)
    if '--json' in argv:
        print(json.dumps({'verdict': verdict(res)[0], 'checks': [c.as_dict() for c in res]}, indent=2))
    else:
        text = format_report(res, gate=gate)
        try:
            print(text)
        except UnicodeEncodeError:
            print(text.encode('ascii', 'replace').decode('ascii'))
        if '--save' in argv:
            try:
                logs = ROOT / 'model_breeder_data' / 'logs'
                logs.mkdir(parents=True, exist_ok=True)
                (logs / 'system_check.txt').write_text(format_report(res), encoding='utf-8')
                print(f'\nSaved to {logs / "system_check.txt"}')
            except OSError:
                pass
    return 2 if verdict(res)[0] == 'fail' else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
