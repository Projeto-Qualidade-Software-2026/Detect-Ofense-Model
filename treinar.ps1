# Treina UM modelo (GPU por padrao) e salva log, relatorio e graficos.
#
# Uso (PowerShell, dentro de C:\Github\detect-ofense-model):
#   powershell -ExecutionPolicy Bypass -File .\treinar.ps1
#   powershell -ExecutionPolicy Bypass -File .\treinar.ps1 -Config configs\baseline.yaml
#   powershell -ExecutionPolicy Bypass -File .\treinar.ps1 -Config configs\neural.yaml -Device cpu
#
# Na primeira vez ele cria o ambiente (.venv) e instala tudo sozinho (~2,5 GB por causa do PyTorch).

param(
    [string]$Config = "configs\neural.yaml",
    [string]$Device = "cuda",
    [int]$Epochs = 0
)

Set-Location $PSScriptRoot
. "$PSScriptRoot\scripts\ambiente.ps1"

Enable-Ambiente
Impedir-Suspensao
$ok = Invoke-Treino -Config $Config -Device $Device -Epochs $Epochs
Liberar-Suspensao

if ($ok) {
    Write-Host "`n>> Pronto. Pode avisar o Claude: os relatorios estao em reports\" -ForegroundColor Green
} else {
    Write-Host "`n>> Deu erro. Avise o Claude: o log esta na pasta logs\" -ForegroundColor Red
    exit 1
}
