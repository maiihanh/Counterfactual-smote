@echo off
rem Nested CV (nguong mac dinh, chinh nguong, PR-AUC) tren pima + indian_liver. Chay lai duoc neu bi ngat.
cd /d "%~dp0.."
set PYTHONUTF8=1
set PY=.venv\Scripts\python.exe
%PY% reproduction\nested_cv.py >> results\logs\nested_proba.log 2>&1 || exit /b 1
%PY% reproduction\nested_cv.py --cf >> results\logs\nested_cf_proba.log 2>&1 || exit /b 1
%PY% reproduction\aggregate_nested.py > results\logs\aggregate_nested.log 2>&1
