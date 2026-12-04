<#
Agenda os sinais da carteira (fase 3) no Agendador de Tarefas do Windows.

Três tarefas, escondidas (sem console), sem senha e sem administrador:
- `cripto sinais`, 2 min depois de 01, 09, 12, 15, 17, 18 e 21 UTC, convertido para o fuso
  deste computador (22:02, 06:02, 09:02, 12:02, 14:02, 15:02 e 18:02 em Brasília). As
  decisões saem em 22h, 06h e 14h; nos outros horários a tarefa só atualiza;
- `cripto relatorio`, 30 min antes de cada rebalanceamento (00:30, 08:30 e 16:30 UTC =
  21:30, 05:30 e 13:30 em Brasília): o relatório do ciclo e a memória de lições;
- `cripto janela --iniciar`, 1 min depois de você entrar no Windows: abre a janela da
  carteira já analisando. Depois de reiniciar, o Windows reabre a janela antiga sem o
  programa por trás; a nova a fecha ao abrir.

Só roda com você logado no Windows. Se o computador estiver desligado, dormindo ou sem
login na hora, roda assim que você voltar: a decisão sai marcada como atrasada e os
rebalanceamentos perdidos são reconstruídos. A saída vai para data/journal/sinais.log,
data/journal/relatorio.log e data/journal/janela.log.

    powershell -ExecutionPolicy Bypass -File scripts/cripto/agendar_sinais.ps1
    powershell -ExecutionPolicy Bypass -File scripts/cripto/agendar_sinais.ps1 -Remover
#>
param([switch]$Remover)

$ErrorActionPreference = "Stop"
$TaskName = "neural-finance sinais cripto"
$ReportTaskName = "neural-finance relatorio cripto"
$WindowTaskName = "neural-finance janela cripto"
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path

if ($Remover) {
    foreach ($name in $TaskName, $ReportTaskName, $WindowTaskName) {
        if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
            Unregister-ScheduledTask -TaskName $name -Confirm:$false
            Write-Output "Tarefa removida: $name"
        }
    }
    return
}

$Uv = (Get-Command uv).Source
New-Item -ItemType Directory -Force (Join-Path $Repo "data\journal") | Out-Null

# Interactive: roda com o seu usuário quando você está logado (rodar deslogado exigiria
# administrador para registrar).
$Principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive -RunLevel Limited

# Ação que roda `cripto <acao>` sem console, com a saída no log.
function New-CriptoAction($Action, $Log) {
    # A saída vai para o log em UTF-8: sem isso o Python usa cp1252 e quebra nos acentos.
    $Command = "set `"PYTHONIOENCODING=utf-8`" && cd /d `"$Repo`" && " +
        "`"$Uv`" run python scripts\iniciar.py cripto $Action >> `"$Log`" 2>&1"
    # conhost --headless: roda sem abrir janela de console
    New-ScheduledTaskAction -Execute "conhost.exe" `
        -Argument "--headless cmd.exe /c $Command" -WorkingDirectory $Repo
}

# Registra uma tarefa que roda `cripto <acao>` todo dia nos horários UTC dados (hora:minuto).
function Register-CriptoTask($Name, $Action, $LogName, $Hours, $Minute, $Description) {
    $Log = Join-Path $Repo "data\journal\$LogName"
    $Act = New-CriptoAction $Action $Log

    # Horários em UTC convertidos para o fuso local (o Brasil não tem horário de verão).
    $Triggers = foreach ($hour in $Hours) {
        $utc = [DateTime]::SpecifyKind(
            [DateTime]::UtcNow.Date.AddHours($hour).AddMinutes($Minute), "Utc")
        New-ScheduledTaskTrigger -Daily -At $utc.ToLocalTime()
    }

    $Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

    Register-ScheduledTask -TaskName $Name -Action $Act -Trigger $Triggers `
        -Settings $Settings -Principal $Principal -Force `
        -Description "$Description Log: $Log" | Out-Null

    $Info = Get-ScheduledTaskInfo -TaskName $Name
    Write-Output "Tarefa agendada: $Name"
    Write-Output "Horarios: $(($Triggers | ForEach-Object { ([DateTime]$_.StartBoundary).ToString('HH:mm') }) -join ', ') (hora local)"
    Write-Output "Proxima execucao: $($Info.NextRunTime)"
    Write-Output "Log: $Log"
}

# Sinais: 2 min depois das horas abaixo (UTC). As decisões saem em 01, 09 e 17 (22h, 06h e
# 14h em Brasília); as outras só atualizam. Em Brasília: 06, 09, 12, 14, 15, 18 e 22.
Register-CriptoTask $TaskName "sinais" "sinais.log" @(1, 9, 12, 15, 17, 18, 21) 2 `
    "neural-finance: sinais em papel da carteira de perpetuos (fase 3)."
# Relatório: 30 min antes de cada rebalanceamento (00:30, 08:30 e 16:30 UTC).
Register-CriptoTask $ReportTaskName "relatorio" "relatorio.log" @(0, 8, 16) 30 `
    "neural-finance: relatorio de fim de ciclo e memoria de licoes."

# Janela: 1 min depois de entrar no Windows (dá tempo de o Windows reabrir a janela antiga,
# que a nova fecha ao abrir). Sem limite de tempo: fica até você fechar.
$WindowLog = Join-Path $Repo "data\journal\janela.log"
$WindowTrigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$WindowTrigger.Delay = "PT1M"
$WindowSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName $WindowTaskName -Action (New-CriptoAction "janela --iniciar" $WindowLog) `
    -Trigger $WindowTrigger -Settings $WindowSettings -Principal $Principal -Force `
    -Description "neural-finance: abre a janela da carteira cripto ao entrar no Windows. Log: $WindowLog" |
    Out-Null
Write-Output "Tarefa agendada: $WindowTaskName"
Write-Output "Quando: 1 min depois de entrar no Windows"
Write-Output "Log: $WindowLog"
