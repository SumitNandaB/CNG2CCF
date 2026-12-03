@echo off
REM CNG2CCF converter. Put the Source SWC files in InputSource and the CNG SWC files in
REM InputCNG (next to this file), then double-click this file.
REM Results: OutputCCF (micrometers) and, when the Source is not in micrometers,
REM OutputCCF_OriginalResolution. Full log: OutputCCF\conversion_log.txt
REM Options can be added to the python line, for example --resume or --scale 1000
REM (see README.md).
setlocal
cd /d "%~dp0"
where py >nul 2>nul && (set "PY=py") || (set "PY=python")
"%PY%" -m pip install --quiet --disable-pip-version-check numpy scipy
"%PY%" CNG2CCF_SWC_conversion_Updated.py
pause
