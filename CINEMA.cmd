@echo off
setlocal
cd /d "%~dp0"
set "SALES_ENABLED=0"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
call START.cmd --cinema
