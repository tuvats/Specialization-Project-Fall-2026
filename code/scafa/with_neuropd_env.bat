@echo off
REM Runs a command with the old NeuroPDdecoder conda environment's Python
REM (Python 3.8 + scikit-learn 0.23.2), needed to unpickle the authors'
REM classifier-64bit.pkl files - modern scikit-learn cannot load them.
REM
REM Usage:
REM   code\scafa\with_neuropd_env.bat code\scafa\inspect_pretrained_classifier.py [args...]
REM   code\scafa\with_neuropd_env.bat -c "import sklearn; print(sklearn.__version__)"

setlocal
set "ENV_DIR=%~dp0..\..\data\ActivityDependentDBS_DATA_CODE\2_CODE\DECODER\conda_env\NeuroPDdecoder"

if not exist "%ENV_DIR%\python.exe" (
    echo Could not find %ENV_DIR%\python.exe
    echo Extract conda_env\NeuroPDdecoder.zip first.
    exit /b 1
)

set "PATH=%ENV_DIR%;%ENV_DIR%\Library\mingw-w64\bin;%ENV_DIR%\Library\usr\bin;%ENV_DIR%\Library\bin;%ENV_DIR%\Scripts;%ENV_DIR%\bin;%PATH%"

"%ENV_DIR%\python.exe" %*

endlocal
