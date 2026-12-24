#!/usr/bin/env bash
# Model Breeder - system check (nothing is downloaded or changed). Run it any time.
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${python_cmd:-python3}"
[[ -f webui-user.sh ]] && source webui-user.sh && PYTHON="${python_cmd:-python3}"
exec "$PYTHON" tools/check_system.py --save "$@"
