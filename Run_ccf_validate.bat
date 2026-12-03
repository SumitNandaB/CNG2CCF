@echo off
REM CNG2CCF validator. Checks every converted neuron: InputSource, InputCNG and OutputCCF
REM (next to this file) after Run_CNG2CCF.bat. No SWC file is changed.
REM Reports: Validation\results.csv, Validation\summary.json and Validation\details\
REM Stop any time with Ctrl+C; running this file again continues where it stopped.
setlocal
cd /d "%~dp0"
where py >nul 2>nul && (set "PY=py") || (set "PY=python")
"%PY%" -m pip install --quiet --disable-pip-version-check numpy scipy
"%PY%" ccf_validate.py --input . --source-folder InputSource --cng-folder InputCNG --ccf-folder OutputCCF --out Validation
pause
