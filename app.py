"""Model Breeder - start here.

The program itself lives in the core/ folder (since version 2.5). This small file only forwards to it, so the
old command  `python app.py`  and every shortcut or notebook that uses it keep working.
"""
import runpy
import sys
from pathlib import Path

_CORE = Path(__file__).resolve().parent / 'core'
sys.path.insert(0, str(_CORE))                       # core/ first: the program's modules are found there
sys.argv[0] = str(_CORE / 'app.py')
runpy.run_path(str(_CORE / 'app.py'), run_name='__main__')
