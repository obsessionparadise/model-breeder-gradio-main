"""
Model Breeder — launcher bootstrap (runs INSIDE the virtual environment)
==========================================================================
webui.bat creates/activates the venv and then runs this file. Keeping the
real logic in Python (not batch) means it is testable and behaves the same
on every OS. Standard library only — it must run before anything is installed.

What it does, in order:
  0. creates the virtual environment (./venv, first run only) and re-runs itself inside it
  1. checks the Python version / bitness
  2. installs dependencies, but only when something changed:
       * on a machine with an NVIDIA GPU it installs the CUDA build of PyTorch
         (a plain `pip install torch` on Windows silently gives a CPU-only build,
         which makes image generation 10-50x slower);
       * then `pip install -r requirements.txt`
  3. creates the workspace folders
  4. starts app.py with your COMMANDLINE_ARGS

Flags handled here (everything else is passed through to app.py):
  --reinstall      force a dependency reinstall
  --skip-install   don't touch pip at all
  --test           run the self-test suite instead of the app
  --doctor         check this machine (GPU, versions, disk, a real tiny generation) and say what to fix
  --check          system requirements check (nothing is downloaded); also runs automatically before the first install
  --skip-check     do not run that automatic check
  --shortcuts      (re)create the icon shortcuts (Windows); --desktop-shortcut adds one on the Desktop
Environment (set in webui-user.bat):
  COMMANDLINE_ARGS   extra arguments for app.py
  USE_VENV, VENV_DIR use the current Python instead of a venv (USE_VENV=0) / name the venv folder
  TORCH_INDEX_URL    PyTorch wheel index (default .../whl/cu128); "cpu" = never install CUDA torch
"""
from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # the main folder (this file lives in tools/)
CORE = ROOT / 'core'                                # the program itself
TOOLS = ROOT / 'tools'
DEFAULT_TORCH_INDEX = 'https://download.pytorch.org/whl/cu128'
LAUNCHER_REV = '3'   # bump to force one reinstall for everybody after a launcher change


def say(msg: str = '') -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested in tests/test_launcher.py)
# ---------------------------------------------------------------------------
def split_args(text: str, windows: bool = None) -> list:
    """Split a COMMANDLINE_ARGS string the way a shell user would expect.
    On Windows, backslashes in paths must survive (posix=False), and the
    surrounding double quotes that mode keeps are removed."""
    windows = (os.name == 'nt') if windows is None else windows
    text = (text or '').strip()
    if not text:
        return []
    parts = shlex.split(text, posix=not windows)
    if windows:
        parts = [p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in '"\'' else p for p in parts]
    return parts


def split_launcher_flags(argv: list) -> tuple:
    """-> (own_flags:set, passthrough:list)"""
    own = {'--reinstall', '--skip-install', '--test', '--skip-venv', '--doctor', '--check', '--skip-check',
           '--shortcuts', '--desktop-shortcut'}
    flags = {a for a in argv if a in own}
    return flags, [a for a in argv if a not in own]


def requirements_fingerprint(req_text: str, torch_index: str, has_gpu: bool) -> str:
    h = hashlib.sha256()
    for part in (req_text, torch_index, str(has_gpu), LAUNCHER_REV):
        h.update(part.encode('utf-8'))
        h.update(b'\0')
    return h.hexdigest()


def want_cuda_torch(has_gpu: bool, torch_index: str) -> bool:
    return bool(has_gpu) and torch_index.strip().lower() not in ('', 'cpu', 'none', '0')


# ---------------------------------------------------------------------------
# Environment probes
# ---------------------------------------------------------------------------
def find_nvidia_smi() -> str | None:
    found = shutil.which('nvidia-smi')
    if found:
        return found
    for cand in (r'C:\Windows\System32\nvidia-smi.exe',
                 r'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'):
        if Path(cand).exists():
            return cand
    return None


def has_nvidia_gpu() -> bool:
    exe = find_nvidia_smi()
    if not exe:
        return False
    try:
        r = subprocess.run([exe, '-L'], capture_output=True, text=True, timeout=20)
        return r.returncode == 0 and 'GPU' in (r.stdout or '')
    except Exception:
        return False


def torch_state() -> tuple | None:
    """(version, cuda_available) of the torch installed in THIS interpreter, or None."""
    code = 'import torch; print(torch.__version__, torch.cuda.is_available())'
    try:
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=180)
    except Exception:
        return None
    if r.returncode != 0:
        return None
    try:
        ver, cuda = r.stdout.strip().split()[-2:]
        return ver, cuda == 'True'
    except ValueError:
        return None


def pip(*args: str) -> int:
    return subprocess.call([sys.executable, '-m', 'pip', *args])


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def in_venv() -> bool:
    return sys.prefix != getattr(sys, 'base_prefix', sys.prefix)


def venv_python_path(venv_dir: Path) -> Path:
    return venv_dir / ('Scripts' if os.name == 'nt' else 'bin') / ('python.exe' if os.name == 'nt' else 'python')


def bootstrap_venv(flags: set, run: bool = True):
    """First run: create ./venv. Then re-run THIS launcher with the venv's Python.
    Returns the child's exit code, 1 on a venv problem, or None when this process should simply continue
    (already inside a venv, or the venv was switched off with USE_VENV=0 / --skip-venv).
    This used to live in webui.bat; in Python it is testable and cannot be broken by a stray parenthesis."""
    use_venv = os.environ.get('USE_VENV', '1').strip().lower() not in ('0', 'false', 'no')
    if not use_venv or '--skip-venv' in flags or in_venv():
        return None
    venv_dir = Path(os.environ.get('VENV_DIR') or 'venv')
    if not venv_dir.is_absolute():
        venv_dir = ROOT / venv_dir
    py = venv_python_path(venv_dir)
    if not py.exists():
        say(f'Creating virtual environment in {venv_dir} ...')
        rc = subprocess.call([sys.executable, '-m', 'venv', str(venv_dir)])
        if rc != 0 or not py.exists():
            say('ERROR: could not create the virtual environment.')
            say('       Check that Python was installed with its standard library and pip (the python.org installer does this),')
            say('       or set USE_VENV=0 in webui-user.bat to use your current Python instead.')
            return 1
    ok = subprocess.call([str(py), '-c', 'import sys'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    if not ok:
        say(f'ERROR: the virtual environment in {venv_dir} is broken (this usually happens after a Python upgrade).')
        say(f'       Delete the "{venv_dir.name}" folder and run webui.bat again.')
        return 1
    say(f'Virtual environment: {venv_dir}')
    if not run:
        return 0
    try:
        return subprocess.call([str(py), str(Path(__file__).resolve()), *sys.argv[1:]])
    except KeyboardInterrupt:
        return 0


def check_python() -> None:
    say(f'Python:  {sys.version.split()[0]} ({"64" if sys.maxsize > 2 ** 32 else "32"}-bit) at {sys.executable}')
    if sys.version_info < (3, 11):
        say(f'ERROR: Python 3.11 or newer is required (this is {sys.version.split()[0]}).')
        say('       The current diffusers release needs 3.11+; on 3.10 pip would silently install an OLD diffusers')
        say('       that cannot load the newer model types. Install Python 3.12 from python.org and delete the venv folder.')
        sys.exit(1)
    if sys.maxsize <= 2 ** 32:
        say('ERROR: this is a 32-bit Python. PyTorch needs 64-bit Python — install the 64-bit version.')
        sys.exit(1)
    if sys.version_info >= (3, 14):
        say(f'NOTE: Python {sys.version_info.major}.{sys.version_info.minor} is very new; if installing '
            f'PyTorch fails below, use Python 3.11 or 3.12 instead.')


def ensure_dependencies(force: bool) -> None:
    req_file = ROOT / 'requirements.txt'
    if not req_file.exists():
        say('ERROR: requirements.txt is missing — this is not a complete Model Breeder folder.')
        sys.exit(1)
    torch_index = os.environ.get('TORCH_INDEX_URL', DEFAULT_TORCH_INDEX).strip()
    gpu = has_nvidia_gpu()
    fp = requirements_fingerprint(req_file.read_text(encoding='utf-8'), torch_index, gpu)
    marker = Path(sys.prefix) / '.mb_requirements_hash'
    try:
        old = marker.read_text(encoding='utf-8').strip()
    except OSError:
        old = ''
    if fp == old and not force:
        say('Dependencies already up to date - skipping install.  (webui.bat --reinstall forces it)')
        return

    say('Installing/updating dependencies (the first time this downloads several GB)...')
    pip('install', '--upgrade', 'pip', '--quiet')

    if want_cuda_torch(gpu, torch_index):
        st = torch_state()
        if st is None or not st[1]:
            say(f'NVIDIA GPU detected -> installing the CUDA build of PyTorch from {torch_index}')
            rc = pip('install', 'torch', '--index-url', torch_index)
            if rc != 0:
                say('WARNING: the CUDA PyTorch install failed (wrong index for your CUDA/driver, or no network).')
                say('         Continuing with the default PyTorch; set TORCH_INDEX_URL in webui-user.bat to')
                say('         e.g. https://download.pytorch.org/whl/cu126 and run webui.bat --reinstall.')
    elif gpu:
        say('TORCH_INDEX_URL=cpu -> not installing the CUDA build of PyTorch.')
    else:
        say('No NVIDIA GPU detected -> using the CPU build of PyTorch (image generation will be slow;')
        say('merging and baking are unaffected).')

    rc = pip('install', '-r', str(req_file))
    if rc != 0:
        say('ERROR: dependency installation failed - see the pip output above.')
        say('       Common causes: no internet, a very new/old Python (use 3.11 or 3.12), or a full disk.')
        sys.exit(1)

    st = torch_state()
    if st is None:
        say('WARNING: PyTorch could not be imported after installation.')
    else:
        say(f'PyTorch {st[0]} - CUDA available: {st[1]}')
        if gpu and not st[1]:
            say('WARNING: an NVIDIA GPU was found but PyTorch cannot use it (CPU build installed, or the driver')
            say('         is too old for this CUDA version). Update your NVIDIA driver, or pick another')
            say('         TORCH_INDEX_URL (cu126 / cu124) in webui-user.bat, then run webui.bat --reinstall.')
    try:
        marker.write_text(fp, encoding='utf-8')
    except OSError:
        pass


def run_tests() -> int:
    say('Running self-tests...')
    return subprocess.call([sys.executable, '-m', 'unittest', 'discover', '-s', str(CORE / 'tests'), '-v'], cwd=str(CORE))


def run_system_check(gate: bool) -> int:
    """tools/check_system.py in a child process (pure standard library). 0 = fine, 2 = something blocks the install."""
    script = TOOLS / 'check_system.py'
    if not script.exists():
        return 0
    args = [sys.executable, str(script)] + (['--gate'] if gate else ['--save'])
    try:
        return subprocess.call(args, cwd=str(ROOT))
    except OSError:
        return 0


def needs_first_install_check(flags: set) -> bool:
    """The automatic check runs only when something is about to be downloaded: no venv yet, or --reinstall."""
    if '--skip-check' in flags or '--skip-install' in flags:
        return False
    if '--reinstall' in flags:
        return True
    use_venv = os.environ.get('USE_VENV', '1').strip().lower() not in ('0', 'false', 'no')
    if not use_venv or '--skip-venv' in flags or in_venv():
        return False
    venv_dir = Path(os.environ.get('VENV_DIR') or 'venv')
    if not venv_dir.is_absolute():
        venv_dir = ROOT / venv_dir
    return not venv_python_path(venv_dir).exists()


def make_shortcuts(desktop: bool = False) -> int:
    """Windows only: icon shortcuts next to the launchers (a .bat file cannot carry an icon itself, a shortcut can)."""
    if os.name != 'nt':
        say('Shortcuts with icons are a Windows feature; nothing to do on this system.')
        return 0
    script = TOOLS / 'make_shortcuts.ps1'
    if not script.exists():
        return 0
    cmd = ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(script), '-Root', str(ROOT)]
    if desktop:
        cmd.append('-Desktop')
    try:
        return subprocess.call(cmd)
    except OSError:
        return 1


def main(argv: list) -> int:
    flags, passthrough = split_launcher_flags(argv)
    check_python()
    if '--check' in flags:
        return run_system_check(gate=False)
    if '--shortcuts' in flags or '--desktop-shortcut' in flags:
        return make_shortcuts(desktop='--desktop-shortcut' in flags)
    if needs_first_install_check(flags):
        say('Checking this PC before anything is downloaded...')
        if run_system_check(gate=True) == 2:
            say('')
            say('Installation stopped: fix the problem(s) above and start again.')
            say('(Run check-system.bat for the full report, or add --skip-check to ignore this check.)')
            return 1
    child_rc = bootstrap_venv(flags)
    if child_rc is not None:
        return child_rc
    os.chdir(ROOT)
    os.environ.setdefault('PYTHONUTF8', '1')
    os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')

    first_run = not (Path(sys.prefix) / '.mb_requirements_hash').exists()
    if '--skip-install' not in flags:
        ensure_dependencies(force='--reinstall' in flags)
        # Icon shortcuts next to the launchers: on the first install, and once more for people who arrived through an
        # in-app update (the update replaces files but never ran the first-install step).
        sc_marker = Path(sys.prefix) / '.mb_shortcuts_v27'
        if os.name == 'nt' and (first_run or not sc_marker.exists()):
            if (ROOT / 'Model Breeder.lnk').exists() or make_shortcuts() == 0:
                try:
                    sc_marker.write_text('2.7', encoding='utf-8')
                except OSError:
                    pass

    if '--test' in flags:
        return run_tests()

    if '--doctor' in flags:
        return subprocess.call([sys.executable, str(CORE / 'doctor.py')], cwd=str(ROOT))

    sys.path.insert(0, str(CORE))
    from setup_workspace import setup_workspace
    setup_workspace()

    app_args = split_args(os.environ.get('COMMANDLINE_ARGS', '')) + passthrough
    say('############################################################')
    say('  Launching - close this window, or press Ctrl+C, to stop')
    say('############################################################')
    try:
        return subprocess.call([sys.executable, str(CORE / 'app.py'), *app_args])
    except KeyboardInterrupt:
        return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
