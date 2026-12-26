@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo  Eye-Tracking Focus Trainer - setup
echo  Working folder: %CD%
echo ============================================================
echo.

REM --- find a usable Python ---------------------------------------------
set PY=
for %%V in (3.11 3.12 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set PY=py -%%V
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,9)<=sys.version_info[:2]<=(3,12) else 1)" >nul 2>&1 && set PY=python
)
if not defined PY (
  echo ERROR: No suitable Python found.
  echo Install Python 3.11 ^(64-bit^) from python.org and TICK "Add python.exe to PATH".
  pause
  exit /b 1
)
echo Using: %PY%
%PY% --version

REM --- create the venv ---------------------------------------------------
if exist venv\Scripts\activate.bat (
  echo Virtual environment already exists.
) else (
  echo Creating virtual environment...
  %PY% -m venv venv
)

if not exist venv\Scripts\activate.bat (
  echo.
  echo ERROR: venv was not created. Common cause: Python installed from the
  echo Microsoft Store, which sandboxes venv creation. Reinstall Python from
  echo python.org instead.
  pause
  exit /b 1
)

call venv\Scripts\activate.bat
echo Installing packages ^(a few minutes^)...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Package install failed - see the error above.
  pause
  exit /b 1
)

echo.
echo Running the setup check...
echo.
python check_setup.py
