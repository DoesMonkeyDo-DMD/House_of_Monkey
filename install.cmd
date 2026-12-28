@echo off
rem Installs the libraries of House of Monkey into the folder "library" beside this file.
rem Needs internet once: about 400 MB. This script deletes nothing.
setlocal
cd /d "%~dp0"
call :work
set "CODE=%errorlevel%"
echo.
pause
exit /b %CODE%

:work
if exist library\ready.txt goto check
if exist library (
  echo The folder "library" is not complete. Delete it and start install.cmd again.
  exit /b 1
)
rem Windows allows 260 characters in a path: this folder may not be deep, and the download folder is short.
set "HERE=%~dp0"
if not "%HERE:~120,1%"=="" (
  echo The path of this folder is too long. Move it to a short place, for example C:\House_of_Monkey, and try again.
  exit /b 1
)
set "URL=https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-win-64"
set "SUM=6435d25936a58e4c23c83429f5e9d925405929725a10107aa2c6b38527eadb79"
set "GET=%LOCALAPPDATA%\hom_download"
if not exist "%GET%" mkdir "%GET%" || goto failed
echo Getting the installer micromamba ...
curl.exe -fL --retry 3 -o "%GET%\micromamba.exe" "%URL%" || goto failed
certutil -hashfile "%GET%\micromamba.exe" SHA256 | findstr /i "%SUM%" >nul || (
  echo The downloaded file is damaged or was changed. Nothing was installed.
  exit /b 1
)
set "MAMBA_ROOT_PREFIX=%GET%"
set "CONDA_PKGS_DIRS=%GET%\p"
echo Installing the libraries, this takes some minutes ...
"%GET%\micromamba.exe" create -y --no-rc -p "%~dp0library" -f install\windows.yml || goto failed
echo complete> library\ready.txt
echo.
echo The download folder is no longer needed. You may delete it: %GET%
echo.
:check
call "%~dp0monkey.cmd" check
exit /b %errorlevel%
:failed
echo Installation failed. Check the internet connection, delete the folder "library" if it exists, and try again.
exit /b 1
