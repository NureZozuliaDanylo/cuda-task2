@echo off
rem Builds (if CUDA Toolkit is installed) or takes ready executables, runs all examples
rem and saves everything to results\ and results.zip.
rem   run_all.bat             build from source if possible, otherwise use bin\
rem   run_all.bat prebuilt    use the ready executables from bin\ without building
setlocal
cd /d "%~dp0"
if not exist results\screenshots mkdir results\screenshots
del /q results\*.txt results\*.csv results\*.bmp results.zip 2>nul

echo Keep the laptop plugged in and close games, browsers and other heavy programs.
echo.

rem ================================================================ system information
echo Collecting system information...
set "SYS=results\system.txt"
echo === System ===> %SYS%
powershell -NoProfile -Command "$o = Get-CimInstance Win32_OperatingSystem; $c = Get-CimInstance Win32_Processor | Select-Object -First 1; $m = Get-CimInstance Win32_ComputerSystem; 'OS:    ' + ($o.Caption -replace '[^\x20-\x7E]', '').Trim() + ' (build ' + $o.BuildNumber + ')'; 'CPU:   ' + $c.Name.Trim(); 'Cores: ' + $c.NumberOfCores + ' cores, ' + $c.NumberOfLogicalProcessors + ' threads'; 'RAM:   ' + [math]::Round($m.TotalPhysicalMemory / 1GB) + ' GB'" >> %SYS%
echo.>> %SYS%
echo === GPU (nvidia-smi) ===>> %SYS%
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> %SYS% 2>&1
echo.>> %SYS%
echo === Visual Studio ===>> %SYS%
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" "%VSWHERE%" -latest -products * -property displayName >> %SYS%
if exist "%VSWHERE%" "%VSWHERE%" -latest -products * -property catalog_productDisplayVersion >> %SYS%
echo.>> %SYS%
echo === CUDA compiler ===>> %SYS%
set "NVCC="
if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
if not defined NVCC for /f "delims=" %%i in ('where nvcc 2^>nul') do if not defined NVCC set "NVCC=%%i"
if defined NVCC ("%NVCC%" --version >> %SYS%) else (echo nvcc is not installed>> %SYS%)

rem ================================================================ executables
set "BIN="
if /i "%~1"=="prebuilt" goto :prebuilt
if not defined NVCC goto :prebuilt
echo Building from source, this takes about a minute...
call "%~dp0build.bat" build > results\build.txt 2>&1
if errorlevel 1 (
    type results\build.txt
    echo Build FAILED, the ready executables from bin\ will be used. Send results\build.txt.
    goto :prebuilt
)
type results\build.txt
build\ex0_info.exe --check >nul 2>&1
if not errorlevel 1 (set "BIN=build" & goto :run)
echo The built version cannot use this GPU, trying the ready executables...

:prebuilt
for %%d in (bin\cuda13 bin\cuda12) do if not defined BIN (
    %%d\ex0_info.exe --check >nul 2>&1 && set "BIN=%%d"
)
if not defined BIN (
    echo WARNING: no supported NVIDIA GPU, only CPU and OpenMP variants will run.
    set "BIN=bin\cuda12"
)

:run
echo.>> %SYS%
echo Executables: %BIN%>> %SYS%
echo.
echo Using executables from %BIN%\. The whole run takes 2-5 minutes.
set "FAILED="
call :one ex0_info ex0
call :one ex1_saxpy ex1
call :one ex2_matrix ex2
call :one ex3_mandelbrot ex3
call :one ex4_histogram ex4

powershell -NoProfile -Command "Compress-Archive -Path results\* -DestinationPath results.zip -Force"
echo.
if defined FAILED echo SOME EXAMPLES FAILED: %FAILED%
echo Done. Results: results\ and results.zip
echo Next: show_results.bat (screenshots), then send results.zip.
if not defined NOPAUSE pause
exit /b 0

:one
echo.
echo ===== %1 (running, please wait) =====
%BIN%\%1.exe results > results\%2.txt 2>&1
if errorlevel 1 set "FAILED=%FAILED% %1"
type results\%2.txt
exit /b 0
