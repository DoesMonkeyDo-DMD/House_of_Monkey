@echo off
rem monkey baboon job.inp     monkey caesar job.inp     monkey hanuman job.inp     monkey check
setlocal
set "LIB=%~dp0library"
if not exist "%LIB%\python.exe" (
  echo The libraries are missing. Start install.cmd first.
  exit /b 1
)
set "PATH=%LIB%;%LIB%\Library\mingw-w64\bin;%LIB%\Library\usr\bin;%LIB%\Library\bin;%LIB%\Scripts;%PATH%"
set "PYTHONPATH=%~dp0."
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
"%LIB%\python.exe" -m house_of_monkey %*
exit /b %errorlevel%
