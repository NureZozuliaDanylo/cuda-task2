@echo off
rem Shows the saved results one screen at a time, for screenshots (run run_all.bat first).
rem   show_results.bat        all screens one by one
rem   show_results.bat ex2    one screen: system, build, ex0, ex1, ex2, ex3, ex4
setlocal
cd /d "%~dp0"
mode con cols=90 lines=60 >nul 2>nul
if not "%~1"=="" (
    call :show %~1
    exit /b
)
for %%n in (system build ex0 ex1 ex2 ex3 ex4) do call :show %%n
cls
powershell -NoProfile -Command "Compress-Archive -Path results\* -DestinationPath results.zip -Force"
echo results.zip updated (results and screenshots). Send this file.
pause
exit /b

:show
if not exist results\%1.txt exit /b
cls
type results\%1.txt
echo.
echo Screenshot this window (Win+Shift+S) to results\screenshots\%1.png, then press a key.
pause >nul
exit /b
