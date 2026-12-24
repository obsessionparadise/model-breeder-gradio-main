"""Where things are (v2.5 folder layout).

    <APP_ROOT>/            launchers (webui.bat ...), README, requirements.txt, model_breeder_data/ (your files)
        core/              the program itself (this folder)
        tools/             launcher.py, check_system.py, shortcut maker
        docs/, assets/     manual, screenshots, icons
"""
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent
APP_ROOT = CORE_DIR.parent
TOOLS_DIR = APP_ROOT / 'tools'
DOCS_DIR = APP_ROOT / 'docs'
ASSETS_DIR = APP_ROOT / 'assets'
DEFAULT_DATA_DIR = APP_ROOT / 'model_breeder_data'

# Files of the pre-2.5 (flat) layout that sit in APP_ROOT after an in-app update from 2.4 or older and are now
# replaced by the copies in core/ (removed once at start-up by migrate_old_layout; never anything else).
OLD_FLAT_FILES = ('boot.py', 'brand.py', 'devicecare.py', 'doctor.py', 'engine.py', 'guards.py', 'i18n.py',
                  'i18n_data.txt', 'imagemeta.py', 'launcher.py', 'memtrim.py', 'resources.py', 'security.py',
                  'settings.py', 'setup_workspace.py', 'splash.py', 'theme.py', 'ui_parts.py', 'updater.py',
                  'warmup.py')


def migrate_old_layout(root: Path = None) -> list:
    """After an in-app update from version 2.4 or older the new files are installed next to the old flat ones.
    Remove the stale copies (only files whose replacement exists in the new place). Never touches user data.
    Returns the names removed. Never raises."""
    import shutil
    root = Path(root or APP_ROOT)
    removed = []
    try:
        for name in OLD_FLAT_FILES:
            new = (root / 'tools' / name) if name == 'launcher.py' else (root / 'core' / name)
            old = root / name
            if old.is_file() and not old.is_symlink() and new.is_file():
                old.unlink()
                removed.append(name)
        old_tests = root / 'tests'
        if old_tests.is_dir() and not old_tests.is_symlink() and (root / 'core' / 'tests').is_dir() \
                and any(old_tests.glob('test_*.py')):
            shutil.rmtree(old_tests, ignore_errors=True)
            removed.append('tests/')
        for name in ('AUDIT.md', 'CRITIQUE.md'):
            old = root / name
            if old.is_file() and (root / 'docs' / name).is_file():
                old.unlink()
                removed.append(name)
    except OSError:
        pass
    return removed
