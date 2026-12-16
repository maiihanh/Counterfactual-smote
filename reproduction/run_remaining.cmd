@echo off
rem Chay tiep cac task con thieu: bo nho truoc, Parkinsons va Arcene sau, roi tong hop. Chay lai duoc neu bi ngat.
cd /d "%~dp0.."
set PYTHONUTF8=1
set PY=.venv\Scripts\python.exe
set LOG=results\logs\main_resume3.log
%PY% reproduction\run_experiment.py --n-jobs 9 --datasets breast_wisconsin_diag breast_wisconsin_prog breast_coimbra pima hepatitis_c indian_liver >> %LOG% 2>&1 || exit /b 1
%PY% reproduction\run_experiment.py --n-jobs 9 --datasets parkinsons >> %LOG% 2>&1 || exit /b 1
%PY% reproduction\run_experiment.py --n-jobs 9 --datasets arcene >> %LOG% 2>&1 || exit /b 1
%PY% reproduction\aggregate.py > results\logs\aggregate.log 2>&1
