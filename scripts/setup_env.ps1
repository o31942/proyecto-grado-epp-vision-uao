# Script de configuración reproducible del entorno local en Windows (PowerShell)
# Uso: .\scripts\setup_env.ps1 [-Full]
param(
    [switch]$Full
)

$ErrorActionPreference = "Stop"
Write-Host "=== Configurando entorno virtual para Proyecto de Grado (EPP Vision - UAO) ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    Write-Host "Creando entorno virtual .venv..."
    python -m venv .venv
}

Write-Host "Actualizando pip..."
.\.venv\Scripts\python.exe -m pip install --upgrade pip

if ($Full) {
    Write-Host "Instalando todas las dependencias (vision, ultralytics, streamlit, fastapi, dev)..."
    .\.venv\Scripts\pip.exe install -e ".[all]"
} else {
    Write-Host "Instalando dependencias base y de desarrollo (sin descarga pesada de PyTorch/Ultralytics)..."
    .\.venv\Scripts\pip.exe install -e ".[dev]"
    Write-Host "Nota: Para habilitar entrenamiento/inferencia YOLO y dashboard Streamlit ejecuta: .\scripts\setup_env.ps1 -Full" -ForegroundColor Yellow
}

Write-Host "Verificando pruebas unitarias..." -ForegroundColor Green
.\.venv\Scripts\pytest.exe

Write-Host "=== Entorno configurado correctamente ===" -ForegroundColor Green
