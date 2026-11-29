@echo off
rem Builds all examples from source with nvcc (CUDA Toolkit 12.x or 13.x + Visual Studio C++ tools).
rem   build.bat [output folder]      default: build
rem The toolkit is taken from CUDA_PATH (set by the CUDA installer) or from PATH.
setlocal
cd /d "%~dp0"
rem English compiler messages, so that the saved build log stays readable
set "VSLANG=1033"
set "OUT=%~1"
if not defined OUT set "OUT=build"

rem ---- CUDA compiler
set "NVCC="
if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
if not defined NVCC for /f "delims=" %%i in ('where nvcc 2^>nul') do if not defined NVCC set "NVCC=%%i"
if not defined NVCC (echo ERROR: nvcc not found. Install CUDA Toolkit. & exit /b 1)

rem ---- Visual Studio C++ compiler
where cl >nul 2>nul
if not errorlevel 1 goto :have_cl
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (echo ERROR: Visual Studio not found. & exit /b 1)
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (echo ERROR: Visual Studio C++ tools not found. & exit /b 1)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
:have_cl

rem ---- target GPUs: CUDA 13 dropped everything older than Turing (sm_75)
set "ARCH=-gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120"
"%NVCC%" --version | findstr /c:"release 12." >nul
if not errorlevel 1 set "ARCH=-Wno-deprecated-gpu-targets -gencode arch=compute_61,code=sm_61 -gencode arch=compute_70,code=sm_70 %ARCH%"

"%NVCC%" --version
if not exist "%OUT%" mkdir "%OUT%"

for %%e in (ex0_info ex1_saxpy ex2_matrix ex3_mandelbrot ex4_histogram) do (
    echo ----- %%e
    "%NVCC%" -std=c++17 -O3 %ARCH% -Xcompiler "/O2 /MT /openmp /EHsc /utf-8 /nologo" -Xlinker /NOIMPLIB -Xlinker /NOEXP -o "%OUT%\%%e.exe" "src\%%e\main.cu"
    if errorlevel 1 (echo ERROR: build of %%e failed & exit /b 1)
)

rem ---- OpenMP runtime next to the executables, so they also run on a PC without Visual Studio
if defined VCToolsRedistDir for /d %%d in ("%VCToolsRedistDir%x64\Microsoft.VC*.OpenMP") do copy /y "%%d\vcomp140.dll" "%OUT%\" >nul
del /q "%OUT%\*.exp" "%OUT%\*.lib" 2>nul
echo Build finished: %OUT%\
exit /b 0
