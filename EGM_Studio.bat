@echo off
chcp 65001 >nul
title EGM Studio
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python topilmadi. https://www.python.org/downloads/ saytidan Python 3.10+ ni o'rnating
  echo va o'rnatishda "Add python.exe to PATH" belgisini qo'ying.
  pause
  exit /b 1
)
python -c "import numpy, scipy, pandas, sklearn" >nul 2>nul
if errorlevel 1 (
  echo Kerakli paketlar o'rnatilmoqda, bu bir marta bajariladi...
  python -m pip install -r requirements.txt
)
echo EGM Studio ishga tushmoqda. Brauzer o'zi ochiladi. To'xtatish uchun bu oynani yoping.
python -m egm.app
pause
