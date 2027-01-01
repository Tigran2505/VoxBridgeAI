@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" goto check
if not exist "%LocalAppData%\Programs\Python\Python311\python.exe" goto trylauncher
"%LocalAppData%\Programs\Python\Python311\python.exe" -m venv .venv
if errorlevel 1 goto fail
goto install
:trylauncher
py -3.11 -m venv .venv
if errorlevel 1 goto fail
goto install
:check
".venv\Scripts\python.exe" -B -c "from importlib.util import find_spec; raise SystemExit(0 if all(find_spec(n) for n in ('aiogram','aiohttp','dotenv','imageio_ffmpeg','yt_dlp','yt_dlp_ejs','sherpa_onnx','numpy','msgpack')) else 1)"
if not errorlevel 1 goto launch
:install
".venv\Scripts\python.exe" -m ensurepip --upgrade
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
:launch
if /i "%~1"=="--cinema" goto cinema
if /i "%~1"=="--economy" goto economy
if /i "%~1"=="--clip" goto clip
".venv\Scripts\python.exe" -B setup_bot.py
if errorlevel 1 goto fail
exit /b 0
:cinema
".venv\Scripts\python.exe" -B -c "import onnxruntime" 2>nul
if errorlevel 1 ".venv\Scripts\python.exe" -m pip install onnxruntime==1.32.0
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -B -u bot.py --cinema
if errorlevel 1 goto fail
exit /b 0
:clip
".venv\Scripts\python.exe" -B clip_tool.py
if errorlevel 1 goto fail
exit /b 0
:economy
".venv\Scripts\python.exe" -B eco_config.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo Setup stopped. Check Python 3.11, dependencies and internet access. See START-HERE.html.
pause
exit /b 1
