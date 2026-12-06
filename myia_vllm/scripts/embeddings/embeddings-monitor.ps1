#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Monitoring du service d'embeddings

.DESCRIPTION
    Script consolidé pour monitorer le service:
    - snapshot: Affiche un instantané de l'état actuel
    - watch: Monitoring temps réel (raffraîchissement continu)
    - log: Logging continu vers fichier CSV
    - qdrant: Vérifie les collections Qdrant

.EXAMPLE
    .\embeddings-monitor.ps1 snapshot
    .\embeddings-monitor.ps1 watch -Interval 3
    .\embeddings-monitor.ps1 log -Duration 60
    .\embeddings-monitor.ps1 qdrant
#>

param(
    [Parameter(Position=0)]
    [ValidateSet("snapshot", "watch", "log", "qdrant")]
    [string]$Action = "snapshot",

    [int]$Interval = 2,
    [int]$Duration = 0,
    [string]$OutputFile = ""
)

# Charger le module utils
. $PSScriptRoot\embeddings-utils.ps1

$config = Load-Config

function Show-Snapshot {
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"

    Write-Header "SNAPSHOT - $timestamp"

    # GPU
    Write-Section "GPU"
    $gpu = Get-GPUStats

    if ($gpu.Success) {
        $tempIcon = if ($gpu.Temperature -gt 80) { "🔥" } elseif ($gpu.Temperature -gt 70) { "⚠️ " } else { "✓ " }
        $gpuIcon = if ($gpu.GPUUtil -gt 90) { "⚠️ " } elseif ($gpu.GPUUtil -gt 50) { "→ " } else { "✓ " }

        Write-Host "  $tempIcon Température:  $($gpu.Temperature)°C"
        Write-Host "  $gpuIcon GPU Usage:    $($gpu.GPUUtil)%"
        Write-Host "     VRAM:         $($gpu.MemUtil)% ($($gpu.MemUsed) / $($gpu.MemTotal) MB)"
        Write-Host "     Power:        $($gpu.PowerDraw)W"
    } else {
        Write-Warning "GPU non disponible"
    }

    # Requêtes vLLM
    Write-Section "Requêtes vLLM"
    $containerStatus = Get-ContainerStatus -ContainerName $config.Container

    if ($containerStatus.Running) {
        $last10s = (docker logs $config.Container --tail 100 --since 10s 2>$null | Select-String "POST /v1/embeddings" | Measure-Object).Count
        $last60s = (docker logs $config.Container --tail 500 --since 60s 2>$null | Select-String "POST /v1/embeddings" | Measure-Object).Count

        $rate10s = [math]::Round($last10s / 10, 2)
        $rate60s = [math]::Round($last60s / 60, 2)

        Write-Host "  Dernières 10s:  $last10s requêtes ($rate10s req/s)"
        Write-Host "  Dernières 60s:  $last60s requêtes ($rate60s req/s)"
    } else {
        Write-Warning "Container non actif"
    }

    # Qdrant local
    Write-Section "Qdrant Local"
    try {
        $collections = Invoke-RestMethod -Uri "http://localhost:6333/collections" -TimeoutSec 2 -ErrorAction Stop

        if ($collections.result.collections.Count -eq 0) {
            Write-Host "  Aucune collection" -ForegroundColor DarkGray
        } else {
            foreach ($col in $collections.result.collections) {
                Write-Host "  📦 $($col.name.PadRight(35)) $($col.points_count.ToString('N0').PadLeft(10)) points"
            }
        }
    } catch {
        Write-Warning "Qdrant local non accessible"
    }
}

function Watch-Monitor {
    Write-Header "MONITORING TEMPS RÉEL"
    Write-Info "Intervalle: ${Interval}s | Ctrl+C pour arrêter"
    Write-Host ""

    while ($true) {
        Clear-Host
        Show-Snapshot
        Write-Host ""
        Write-Host "  Rafraîchissement: ${Interval}s | Ctrl+C pour arrêter" -ForegroundColor DarkGray
        Start-Sleep -Seconds $Interval
    }
}

function Log-Metrics {
    # Créer le dossier logs
    $logsDir = Join-Path $SCRIPT:ExecRoot "logs"
    if (-not (Test-Path $logsDir)) {
        New-Item -ItemType Directory -Path $logsDir | Out-Null
    }

    # Générer le nom de fichier
    if ([string]::IsNullOrEmpty($OutputFile)) {
        $timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
        $OutputFile = Join-Path $logsDir "metrics_$timestamp.csv"
    }

    Write-Header "LOGGING MÉTRIQUES"
    Write-Info "Fichier:    $OutputFile"
    Write-Info "Intervalle: ${Interval}s"

    if ($Duration -gt 0) {
        Write-Info "Durée:      ${Duration} minutes"
    } else {
        Write-Info "Durée:      Infinie (Ctrl+C pour arrêter)"
    }

    Write-Host ""

    # Créer le CSV avec en-têtes
    "Timestamp,GPUTemp,GPUUtil,VRAMUtil,VRAMUsedMB,PowerW,RequestRate,QdrantPoints" | Out-File -FilePath $OutputFile -Encoding utf8

    $startTime = Get-Date
    $samples = 0

    Write-Info "Démarrage du logging..."
    Write-Host ""

    while ($true) {
        # Vérifier la durée
        if ($Duration -gt 0) {
            $elapsed = (Get-Date) - $startTime
            if ($elapsed.TotalMinutes -ge $Duration) {
                Write-Host ""
                Write-Success "Durée maximale atteinte. $samples échantillons collectés."
                Write-Info "Fichier: $OutputFile"
                break
            }
        }

        # Collecter les métriques
        $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        $gpu = Get-GPUStats
        $rate = Get-VLLMRequestRate -ContainerName $config.Container -Seconds $Interval

        # Qdrant local
        try {
            $collections = Invoke-RestMethod -Uri "http://localhost:6333/collections" -TimeoutSec 1 -ErrorAction Stop
            $totalPoints = ($collections.result.collections | ForEach-Object { $_.points_count } | Measure-Object -Sum).Sum
        } catch {
            $totalPoints = 0
        }

        # Écrire dans le CSV
        $line = "$timestamp,$($gpu.Temperature),$($gpu.GPUUtil),$($gpu.MemUtil),$($gpu.MemUsed),$($gpu.PowerDraw),$rate,$totalPoints"
        $line | Out-File -FilePath $OutputFile -Append -Encoding utf8

        $samples++

        # Afficher
        $tempColor = if ($gpu.Temperature -gt 75) { "Red" } else { "Green" }
        $rateColor = if ($rate -gt 20) { "Green" } else { "Yellow" }

        Write-Host "[$timestamp] " -ForegroundColor DarkGray -NoNewline
        Write-Host "Sample #$($samples.ToString('D4')) | " -ForegroundColor White -NoNewline
        Write-Host "GPU: $($gpu.Temperature)°C $($gpu.GPUUtil)% | " -ForegroundColor $tempColor -NoNewline
        Write-Host "Req: $rate/s | " -ForegroundColor $rateColor -NoNewline
        Write-Host "Points: $($totalPoints.ToString('N0'))" -ForegroundColor Cyan

        Start-Sleep -Seconds $Interval
    }
}

function Show-QdrantStatus {
    Write-Header "QDRANT PRODUCTION"

    Write-Info "URL: $($config.QdrantUrl)"
    Write-Host ""

    $headers = @{ 'api-key' = $config.QdrantApiKey }

    try {
        $collections = Invoke-RestMethod -Uri "$($config.QdrantUrl)/collections" -Headers $headers -TimeoutSec 10

        if ($collections.result.collections.Count -eq 0) {
            Write-Warning "Aucune collection trouvée"
        } else {
            $totalPoints = 0

            foreach ($col in $collections.result.collections) {
                try {
                    $colDetails = Invoke-RestMethod -Uri "$($config.QdrantUrl)/collections/$($col.name)" -Headers $headers -TimeoutSec 5
                    $points = $colDetails.result.points_count
                    $totalPoints += $points

                    Write-Host "  📦 $($col.name.PadRight(45)) $($points.ToString('N0').PadLeft(15)) points" -ForegroundColor Green
                } catch {
                    Write-Host "  📦 $($col.name.PadRight(45)) {'Erreur'.PadLeft(15)}" -ForegroundColor Red
                }
            }

            Write-Host ""
            Write-Host "  📊 TOTAL: $($totalPoints.ToString('N0')) points indexés" -ForegroundColor Yellow
        }
    } catch {
        Write-Error "Erreur de connexion: $_"
    }
}

# Exécution
switch ($Action) {
    "snapshot" { Show-Snapshot }
    "watch"    { Watch-Monitor }
    "log"      { Log-Metrics }
    "qdrant"   { Show-QdrantStatus }
}
