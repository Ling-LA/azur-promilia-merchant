@echo off
setlocal
set "MERCHANT_ENTRY=%~dpn0.pyw"
set "MERCHANT_PROBE=%~dp0merchant\runtime.py"
set "MERCHANT_MODE=--setup"
if exist "%~dp0data\runtime\environment.json" if not "%MERCHANT_SETUP_NEEDED%"=="1" (
    set "MERCHANT_MODE="
    if "%MERCHANT_UPDATED%"=="1" set "MERCHANT_MODE=--updated"
)
if not defined MERCHANT_PYTHON goto discover
call :try_python "%MERCHANT_PYTHON%"
if not errorlevel 1 exit /b 0
:discover
call :try_python "%~dp0data\runtime\venv\Scripts\python.exe"
if not errorlevel 1 exit /b 0
call :try_python "%LocalAppData%\Programs\Python\Python314\python.exe"
if not errorlevel 1 exit /b 0
where.exe pyw.exe >nul 2>&1
if errorlevel 1 goto path_python
py.exe -3 "%MERCHANT_PROBE%" --compatible >nul 2>&1
if errorlevel 1 goto path_python
start "" /b pyw.exe -3 "%MERCHANT_ENTRY%" %MERCHANT_MODE%
exit /b 0
:path_python
for /f "delims=" %%P in ('where.exe python.exe 2^>nul ^| findstr.exe /v /i "WindowsApps"') do (
    call :try_python "%%P"
    if not errorlevel 1 exit /b 0
)
if exist "%~dp0tools\install_python.ps1" (
    "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -STA -ExecutionPolicy RemoteSigned -File "%~dp0tools\install_python.ps1"
    if errorlevel 2 exit /b 1
    if not errorlevel 1 goto installed
)
where.exe winget.exe >nul 2>&1
if errorlevel 1 goto missing_winget
echo Installing Python for the current user with Windows Package Manager...
winget.exe install --exact --id Python.Python.3.14 --source winget --scope user --architecture x64 --silent --accept-source-agreements --accept-package-agreements --disable-interactivity
if errorlevel 1 goto setup_error
:installed
call :try_python "%LocalAppData%\Programs\Python\Python314\python.exe"
if not errorlevel 1 exit /b 0
:setup_error
echo Python setup could not complete. Check the package manager output and retry.
if not defined MERCHANT_WINDOWLESS pause
exit /b 1
:missing_winget
echo Windows Package Manager is required to install Python automatically.
echo Install App Installer and open this file again.
start "" "https://apps.microsoft.com/detail/9NBLGGH4NNS1"
if not defined MERCHANT_WINDOWLESS pause
exit /b 1
:try_python
if not exist "%~1" exit /b 1
if not exist "%~dp1pythonw.exe" exit /b 1
"%~1" "%MERCHANT_PROBE%" --compatible >nul 2>&1
if errorlevel 1 exit /b 1
start "" /b "%~dp1pythonw.exe" "%MERCHANT_ENTRY%" %MERCHANT_MODE%
exit /b 0
