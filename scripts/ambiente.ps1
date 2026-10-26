# Funcoes compartilhadas por treinar.ps1 e fila_noite.ps1 (nao execute direto).
# Obs.: usamos ErrorActionPreference=Continue porque o Python escreve avisos no stderr,
# e no Windows PowerShell isso viraria erro fatal. Checamos $LASTEXITCODE no lugar.
$ErrorActionPreference = "Continue"

function Test-Py([string[]]$cmd) {
    try {
        if ($cmd.Length -gt 1) { & $cmd[0] $cmd[1] -c "import sys" *> $null } else { & $cmd[0] -c "import sys" *> $null }
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

function New-Venv {
    foreach ($cand in @(@("py", "-3.12"), @("py", "-3.11"), @("py", "-3.13"), @("python"))) {
        if (Test-Py $cand) {
            Write-Host ">> Criando ambiente .venv com: $($cand -join ' ')" -ForegroundColor Cyan
            if ($cand.Length -gt 1) { & $cand[0] $cand[1] -m venv .venv } else { & $cand[0] -m venv .venv }
            return
        }
    }
    throw "Python 3.11+ nao encontrado. Instale em https://www.python.org/downloads/ (marque 'Add python.exe to PATH')."
}

function Enable-Ambiente {
    if (-not (Test-Path ".venv\Scripts\python.exe")) { New-Venv }
    $global:PY = (Resolve-Path ".venv\Scripts\python.exe").Path

    & $PY -c "import torch" *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Host ">> Instalando PyTorch com CUDA (download grande, so na primeira vez) ..." -ForegroundColor Cyan
        & $PY -m pip install --upgrade pip
        & $PY -m pip install torch --index-url https://download.pytorch.org/whl/cu126
    }
    & $PY -c "import fastapi, sklearn, tokenizers, matplotlib, pyarrow, openpyxl" *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Host ">> Instalando dependencias ..." -ForegroundColor Cyan
        & $PY -m pip install -r requirements.txt
    }
    $gpu = & $PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NENHUMA (vai usar CPU)')"
    Write-Host ">> GPU: $gpu" -ForegroundColor Yellow

    if (-not (Test-Path "data\moderacao\train.csv")) {
        Write-Host ">> Montando o dataset de moderacao (4 rotulos) ..." -ForegroundColor Cyan
        & $PY scripts\build_moderacao.py | Out-Host
    }
}

# Impede o Windows de dormir enquanto o treino roda (volta ao normal no fim).
try {
    Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);' -ErrorAction Stop
} catch {}
function Impedir-Suspensao { try { [Win32.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null } catch {} }
function Liberar-Suspensao { try { [Win32.Power]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null } catch {} }

# Roda um treino (ou o pre-treino, se Config = "pretrain" ou "pretrain:<config>"; ou o professor BERTimbau, "professor:<config>") e grava o log. Retorna $true se deu certo.
function Invoke-Treino([string]$Config, [string]$Device = "cuda", [int]$Epochs = 0) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    New-Item -ItemType Directory -Force logs | Out-Null
    if ($Config -eq "pretrain") {
        $nome = "pretrain"
        $a = @("-u", "scripts\pretrain.py", "--device", $Device)
    } elseif ($Config.StartsWith("pretrain:")) {
        # "pretrain:configs\v3\transformer.yaml" = pre-treino com o config indicado
        $cfgPre = $Config.Substring(9)
        $nome = "pretrain_" + [IO.Path]::GetFileNameWithoutExtension($cfgPre)
        $a = @("-u", "scripts\pretrain.py", "--config", $cfgPre, "--device", $Device)
    } elseif ($Config.StartsWith("w2v:")) {
        # "w2v:configs\data_moderacao_v7.yaml" = word2vec (CPU) com tweets + treino + textos crus das fontes
        $cfgW = $Config.Substring(4)
        $nome = "w2v_" + [IO.Path]::GetFileNameWithoutExtension($cfgW)
        $a = @("-u", "scripts\treina_embeddings.py", "--data", $cfgW)
    } elseif ($Config.StartsWith("professor:")) {
        # "professor:configs\v5\professor.yaml" = ajuste fino do BERTimbau + rotulos suaves para destilacao
        $cfgProf = $Config.Substring(10)
        $nome = "professor_" + [IO.Path]::GetFileNameWithoutExtension($cfgProf)
        $a = @("-u", "scripts\professor_bertimbau.py", "--config", $cfgProf)
    } else {
        $nome = [IO.Path]::GetFileNameWithoutExtension($Config)
        $a = @("-u", "scripts\train.py", "--config", $Config, "--device", $Device)
    }
    if ($Epochs -gt 0) { $a += @("--epochs", "$Epochs") }
    $log = "logs\treino_${nome}_$stamp.log"
    Write-Host "`n>> Rodando $Config em $Device (log: $log)`n" -ForegroundColor Cyan
    # UTF-8 de ponta a ponta (sem isso os acentos saem quebrados no log: "valida?o")
    $env:PYTHONIOENCODING = "utf-8"
    $env:PYTHONUTF8 = "1"
    try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}
    & $PY @a 2>&1 | ForEach-Object { $l = "$_"; Add-Content -LiteralPath $log -Value $l -Encoding UTF8; $l } | Out-Host
    return ($LASTEXITCODE -eq 0)
}
