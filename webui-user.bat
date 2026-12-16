@echo off
rem ===========================================================================
rem Model Breeder - your settings (Windows)
rem
rem Edit this file to customize how webui.bat starts the app. webui.bat reads
rem it on every run, so you never need to touch webui.bat itself.
rem Lines starting with "rem" or "::" are comments - remove the word "rem" to
rem activate a setting.
rem ===========================================================================

rem Arguments for app.py. Common ones:
rem   --share              public gradio.live link (use together with --auth)
rem   --listen             let other devices on your network connect (use with --auth)
rem   --auth user:pass     require a login
rem   --port 7861          use a specific port (default: first free port from 7860)
rem   --inbrowser          open the browser automatically
rem   --allow-unsafe-ckpt  allow old .ckpt pickle files that fail safe loading (trusted files only!)
set COMMANDLINE_ARGS=--inbrowser

rem Python to use. Leave unset to auto-detect. Examples:   set PYTHON=py -3.12
rem   or a full path - WITH the quotes when it contains spaces:   set PYTHON="C:\Program Files\Python312\python.exe"
rem set PYTHON=

rem Set USE_VENV=0 to install into your current Python instead of a ./venv folder.
rem set USE_VENV=0
rem set VENV_DIR=venv

rem ---- GPU -----------------------------------------------------------------
rem On NVIDIA machines the CUDA build of PyTorch is installed automatically from
rem this wheel index. If your driver is older, try cu126 or cu124, then run
rem webui.bat --reinstall.   Use "cpu" to never install the CUDA build.
rem set TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126

rem ---- Storage ---------------------------------------------------------------
rem Keep models on a big drive (and OUTSIDE OneDrive):
rem set MODEL_BREEDER_DIR=D:\ModelBreeder
rem Hugging Face downloads (Z-Image / Krea 2 are 10-25 GB):
rem set HF_HOME=D:\hf_cache

rem ---- Hugging Face login, for gated models such as Krea 2 -----------------------
rem set HF_TOKEN=hf_xxxxxxxxxxxxxxxx

rem ---- Optional ------------------------------------------------------------------
rem Load the Roboto web fonts from Google (default: off, no internet request):
rem set MODEL_BREEDER_WEBFONTS=1
