#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Gestion du service d'embeddings vLLM Qwen3-4B AWQ

.DESCRIPTION
    Script consolidé pour gérer le cycle de vie du service:
    - start: Démarrer le service
    - stop: Arrêter le service
    - status: Vérifier l'état
    - logs: Voir les logs
    - restart: Redémarrer

.EXAMPLE
    .\embeddings-service.ps1 start
    .\embeddings-service.ps1 status
    .\embeddings-service.ps1 logs -Tail 50
    .\embeddings-service.ps1 stop
#>

param(
    [Parameter(Position=0)]
    [ValidateSet("start", "stop", "status", "logs", "restart")]
    [string]$Action = "status",

    [int]$Tail = 100,
    [switch]$Follow
)

# Charger le module utils
. $PSScriptRoot\embeddings-utils.ps1

$config = Load-Config

function Start-EmbeddingService {
    Write-Header "DÉMARRAGE SERVICE EMBEDDINGS"

    # Vérifier Docker
    Write-Section "Vérifications"
    $dockerInfo = docker info 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Docker n'est pas en cours d'exécution"
        exit 1
    }
    Write-Success "Docker OK"

    # Vérifier le fichier compose
    $composePath = Join-Path $SCRIPT:ExecRoot $config.ComposeFile
    if (-not (Test-Path $composePath)) {
        Write-Error "Fichier compose introuvable: $($config.ComposeFile)"
        exit 1
    }
    Write-Success "Compose file: $($config.ComposeFile)"

    # Vérifier le token HF
    if (-not $config.HfToken) {
        Write-Warning "HUGGING_FACE_HUB_TOKEN non défini"
    }

    # Arrêter le conteneur existant
    Write-Section "Nettoyage"
    docker-compose -f $composePath down 2>$null
    Write-Info "Conteneur existant arrêté"

    # Démarrer le service
    Write-Section "Démarrage"
    Write-Info "Modèle: $($config.Model)"
    Write-Info "Port: $($config.Port)"
    Write-Info "Container: $($config.Container)"
    Write-Host ""

    docker-compose -f $composePath up -d

    if ($LASTEXITCODE -ne 0) {
        Write-Error "Échec du démarrage"
        docker-compose -f $composePath logs --tail 20
        exit 1
    }

    Write-Success "Conteneur démarré"

    # Attendre que le service soit prêt
    Write-Section "Attente du service"
    Write-Info "Attente du démarrage (peut prendre 2-5 min)..."

    $maxRetries = 60
    $retry = 0
    $ready = $false

    while (-not $ready -and $retry -lt $maxRetries) {
        $retry++
        Start-Sleep -Seconds 5

        $health = Test-EmbeddingHealth -Config $config
        if ($health.Healthy) {
            $ready = $true
            Write-Success "Service prêt!"
        } else {
            Write-Host "." -NoNewline
        }

        if ($retry -eq 24) {
            Write-Host ""
            Write-Warning "Service toujours pas prêt après 2 min. Logs récents:"
            docker logs $config.Container --tail 10
        }
    }

    Write-Host ""

    if (-not $ready) {
        Write-Error "Le service n'a pas démarré dans le délai imparti"
        docker logs $config.Container --tail 30
        exit 1
    }

    # Validation
    Write-Section "Validation"

    # Test embedding
    $testResult = Invoke-EmbeddingRequest -Config $config -Inputs @("Test de validation") -Timeout 30

    if ($testResult.Success) {
        Write-Success "Embedding OK: $($testResult.Dimensions) dimensions, $($testResult.ResponseTime)ms"
    } else {
        Write-Warning "Test embedding échoué: $($testResult.Error)"
    }

    # Résumé
    Write-Header "SERVICE EN COURS D'EXÉCUTION"
    Write-Info "URL:      $($config.BaseUrl)"
    Write-Info "Health:   $($config.BaseUrl)/health"
    Write-Info "Models:   $($config.BaseUrl)/v1/models"
    Write-Info "Embed:    $($config.EmbeddingsUrl)"
    Write-Host ""
    Write-Info "Logs:     .\embeddings-service.ps1 logs -Follow"
    Write-Info "Status:   .\embeddings-service.ps1 status"
}

function Stop-EmbeddingService {
    Write-Header "ARRÊT SERVICE EMBEDDINGS"

    $composePath = Join-Path $SCRIPT:ExecRoot $config.ComposeFile

    Write-Info "Arrêt du conteneur $($config.Container)..."
    docker-compose -f $composePath down

    if ($LASTEXITCODE -eq 0) {
        Write-Success "Service arrêté"
    } else {
        Write-Warning "Problème lors de l'arrêt"
    }

    # Nettoyage optionnel
    Write-Info "Nettoyage des ressources orphelines..."
    docker network prune -f 2>$null | Out-Null
}

function Get-EmbeddingServiceStatus {
    Write-Header "STATUS SERVICE EMBEDDINGS"

    # Container
    $containerStatus = Get-ContainerStatus -ContainerName $config.Container

    Write-Section "Container"
    Write-Info "Nom:      $($config.Container)"
    if ($containerStatus.Running) {
        Write-Success "Status:   Running"
    } else {
        Write-Warning "Status:   $($containerStatus.Status)"
    }

    # Health API
    Write-Section "API vLLM"
    $health = Test-EmbeddingHealth -Config $config

    if ($health.Healthy) {
        Write-Success "Health:   OK"
        Write-Info "URL:      $($config.BaseUrl)"

        # Modèle
        try {
            $models = Invoke-RestMethod -Uri "$($config.BaseUrl)/v1/models" -TimeoutSec 5
            Write-Info "Modèle:   $($models.data[0].id)"
        } catch {}
    } else {
        Write-Error "Health:   $($health.Error)"
    }

    # GPU
    Write-Section "GPU"
    $gpu = Get-GPUStats

    if ($gpu.Success) {
        $tempIcon = if ($gpu.Temperature -gt 80) { "🔥" } elseif ($gpu.Temperature -gt 70) { "⚠️" } else { "✓" }
        Write-Info "$tempIcon Température: $($gpu.Temperature)°C"
        Write-Info "  GPU Usage:   $($gpu.GPUUtil)%"
        Write-Info "  VRAM Usage:  $($gpu.MemUtil)% ($($gpu.MemUsed) / $($gpu.MemTotal) MB)"
        Write-Info "  Power:       $($gpu.PowerDraw)W"
    } else {
        Write-Warning "GPU stats non disponibles"
    }

    # Requêtes
    if ($containerStatus.Running) {
        Write-Section "Requêtes (10 dernières sec)"
        $rate = Get-VLLMRequestRate -ContainerName $config.Container -Seconds 10
        Write-Info "Rate: $rate req/s"
    }
}

function Show-EmbeddingServiceLogs {
    $composePath = Join-Path $SCRIPT:ExecRoot $config.ComposeFile

    if ($Follow) {
        Write-Info "Suivi des logs (Ctrl+C pour arrêter)..."
        docker-compose -f $composePath logs -f --tail $Tail
    } else {
        docker-compose -f $composePath logs --tail $Tail
    }
}

function Restart-EmbeddingService {
    Write-Header "REDÉMARRAGE SERVICE EMBEDDINGS"

    Stop-EmbeddingService
    Write-Host ""
    Start-Sleep -Seconds 2
    Start-EmbeddingService
}

# Exécution
switch ($Action) {
    "start"   { Start-EmbeddingService }
    "stop"    { Stop-EmbeddingService }
    "status"  { Get-EmbeddingServiceStatus }
    "logs"    { Show-EmbeddingServiceLogs }
    "restart" { Restart-EmbeddingService }
}
