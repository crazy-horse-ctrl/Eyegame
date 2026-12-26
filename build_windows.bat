@echo off
REM ============================================================
REM  Builds EyeFocusTrainer.exe
REM  Run this from the folder that contains eye_focus_trainer.py
REM  with your virtual environment ACTIVATED.
REM ============================================================

echo Cleaning old builds...
rmdir /s /q build 2>nul
rmdir /s /q dist 2>nul
del EyeFocusTrainer.spec 2>nul

echo Building... (this takes 3-10 minutes the first time)

pyinstaller ^
  --noconfirm ^
  --clean ^
  --name EyeFocusTrainer ^
  --windowed ^
  --collect-all mediapipe ^
  --collect-all cv2 ^
  --collect-data pygame ^
  --hidden-import numpy ^
  eye_focus_trainer.py

echo.
if exist "dist\EyeFocusTrainer\EyeFocusTrainer.exe" (
  echo BUILD OK
  echo Your app is at:  dist\EyeFocusTrainer\EyeFocusTrainer.exe
  echo Ship the WHOLE "dist\EyeFocusTrainer" folder, not just the .exe.
) else (
  echo BUILD FAILED - scroll up for the error.
)
pause
