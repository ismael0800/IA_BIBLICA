@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo   CanticosGPT - Iniciando API (8000) e Painel MLflow (5000)
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERRO] Ambiente virtual .venv nao encontrado nesta pasta.
    pause
    exit /b 1
)

echo [1/3] Iniciando API FastAPI na porta 8000...
start "CanticosGPT - API (Porta 8000)" cmd /k "cd /d "%~dp0" && .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000"

echo [2/3] Iniciando Painel MLflow na porta 5000...
start "CanticosGPT - MLflow (Porta 5000)" cmd /k "cd /d "%~dp0" && .\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000"

echo [3/3] Aguardando servidores subirem (5 segundos)...
timeout /t 5 /nobreak >nul

echo Abrindo navegador com a API e o MLflow...
start "" "http://127.0.0.1:8000/"
start "" "http://127.0.0.1:5000/"

echo.
echo Tudo pronto! Pode minimizar as janelas dos servidores, mas nao as feche durante a apresentacao.
timeout /t 3 /nobreak >nul
