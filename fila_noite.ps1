# Roda uma FILA de treinos em sequencia (para deixar rodando de noite).
#
#   powershell -ExecutionPolicy Bypass -File .\fila_noite.ps1
#
# A fila fica em configs\fila.txt (um treino por linha: <config> [device] [epocas];
# use "pretrain" no lugar do config para o pre-treino do transformer).
# O Claude pode editar esse arquivo para planejar os experimentos da noite.
# Cada linha concluida (OK ou ERRO) e registrada em logs\fila_status.txt e nao roda de novo;
# para repetir uma tarefa, apague a linha dela do status.
# O PC nao entra em suspensao enquanto a fila roda.

Set-Location $PSScriptRoot
. "$PSScriptRoot\scripts\ambiente.ps1"

$fila = "configs\fila.txt"
$status = "logs\fila_status.txt"
New-Item -ItemType Directory -Force logs | Out-Null
if (-not (Test-Path $status)) { New-Item -ItemType File $status | Out-Null }

Enable-Ambiente
Impedir-Suspensao
try {
    # Rele a fila a cada tarefa: o Claude pode editar configs\fila.txt durante a noite
    # (ex.: adicionar um experimento depois de ver o resultado do anterior).
    while ($true) {
        $feitas = @(Get-Content $status | Where-Object { $_ -match "\tOK$|\tERRO$" } | ForEach-Object { ($_ -split "\t")[1] })
        $proxima = Get-Content $fila | ForEach-Object { $_.Trim() } |
            Where-Object { $_ -and -not $_.StartsWith("#") -and ($feitas -notcontains $_) } | Select-Object -First 1
        if (-not $proxima) { break }
        $p = $proxima -split "\s+"
        $dev = if ($p.Length -gt 1) { $p[1] } else { "cuda" }
        $ep = if ($p.Length -gt 2) { [int]$p[2] } else { 0 }
        Add-Content $status "$(Get-Date -Format s)`tINICIO`t$proxima"
        $ok = Invoke-Treino -Config $p[0] -Device $dev -Epochs $ep
        $res = if ($ok) { "OK" } else { "ERRO" }
        Add-Content $status "$(Get-Date -Format s)`t$proxima`t$res"
    }
    Add-Content $status "$(Get-Date -Format s)`tFILA_CONCLUIDA"
    & $PY scripts\compare.py | Tee-Object -FilePath "logs\comparacao_final.txt"
    # Regua "limpa": amostra do teste relida as cegas (o teste oficial herdou ruido das fontes)
    if (Test-Path "data\avaliacao\teste_limpo.csv") {
        & $PY scripts\avalia_limpo.py --todos 2>&1 | Tee-Object -FilePath "logs\avaliacao_limpa.txt"
    }
} finally {
    Liberar-Suspensao
}
Write-Host "`n>> Fila concluida. Resumo em logs\comparacao_final.txt" -ForegroundColor Green
