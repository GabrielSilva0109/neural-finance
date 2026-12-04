<#
Agenda os sinais da carteira (fase 3) no Agendador de Tarefas do Windows.

Roda `cripto sinais` 2 min depois de cada rebalanceamento (01, 09 e 17 UTC), convertido
para o fuso deste computador (22:02, 06:02 e 14:02 em Brasília). Roda também às 12, 15,
18 e 21 UTC (09:02, 12:02, 15:02 e 18:02 em Brasília); essas execuções só atualizam o
cache, tomam a decisão que tiver faltado e põem no log as quantidades no preço da hora.
Roda escondido, sem janela, e não pede senha nem administrador.

Só roda com você logado no Windows. Se o computador estiver desligado, dormindo ou sem
login na hora, roda assim que você voltar: a decisão sai marcada como atrasada e os
rebalanceamentos perdidos são reconstruídos. A saída vai para data/journal/sinais.log.

    powershell -ExecutionPolicy Bypass -File scripts/cripto/agendar_sinais.ps1
    powershell -ExecutionPolicy Bypass -File scripts/cripto/agendar_sinais.ps1 -Remover
#>
param([switch]$Remover)

$ErrorActionPreference = "Stop"
$TaskName = "neural-finance sinais cripto"
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path

if ($Remover) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "Tarefa removida: $TaskName"
    return
}

$Uv = (Get-Command uv).Source
$Log = Join-Path $Repo "data\journal\sinais.log"
New-Item -ItemType Directory -Force (Split-Path $Log) | Out-Null

# A saída vai para o log em UTF-8: sem isso o Python usa cp1252 e quebra nos acentos.
$Command = "set `"PYTHONIOENCODING=utf-8`" && cd /d `"$Repo`" && " +
    "`"$Uv`" run python scripts\iniciar.py cripto sinais >> `"$Log`" 2>&1"
# conhost --headless: roda sem abrir janela de console
$Action = New-ScheduledTaskAction -Execute "conhost.exe" -Argument "--headless cmd.exe /c $Command" `
    -WorkingDirectory $Repo

# Horários em UTC convertidos para o fuso local (o Brasil não tem horário de verão).
# Decide às 01, 09 e 17; as outras horas só atualizam.
$Triggers = foreach ($hour in 1, 9, 12, 15, 17, 18, 21) {
    $utc = [DateTime]::SpecifyKind([DateTime]::UtcNow.Date.AddHours($hour).AddMinutes(2), "Utc")
    New-ScheduledTaskTrigger -Daily -At $utc.ToLocalTime()
}

$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

# Interactive: roda com o seu usuário quando você está logado (rodar deslogado exigiria
# administrador para registrar).
$Principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Triggers `
    -Settings $Settings -Principal $Principal -Force `
    -Description "neural-finance: sinais em papel da carteira de perpetuos (fase 3). Log: $Log" |
    Out-Null

$Info = Get-ScheduledTaskInfo -TaskName $TaskName
Write-Output "Tarefa agendada: $TaskName"
Write-Output "Horarios: $(($Triggers | ForEach-Object { ([DateTime]$_.StartBoundary).ToString('HH:mm') }) -join ', ') (hora local)"
Write-Output "Proxima execucao: $($Info.NextRunTime)"
Write-Output "Log: $Log"
