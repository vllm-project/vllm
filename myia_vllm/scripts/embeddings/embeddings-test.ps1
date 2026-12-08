#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Tests du service d'embeddings

.DESCRIPTION
    Script consolidé pour tester le service:
    - health: Vérifier la santé du service
    - embedding: Test d'un embedding simple
    - batch: Test d'embeddings en batch
    - stress: Test de charge simple

.EXAMPLE
    .\embeddings-test.ps1 health
    .\embeddings-test.ps1 embedding -Text "Ceci est un test"
    .\embeddings-test.ps1 batch -Count 10
    .\embeddings-test.ps1 stress -Duration 30
#>

param(
    [Parameter(Position=0)]
    [ValidateSet("health", "embedding", "batch", "stress")]
    [string]$Action = "health",

    [string]$Text = "Ceci est un test d'embedding",
    [int]$Count = 5,
    [int]$Duration = 30,
    [int]$BatchSize = 10
)

# Charger le module utils
. $PSScriptRoot\embeddings-utils.ps1

$config = Load-Config

function Test-Health {
    Write-Header "TEST HEALTH"

    Write-Section "Container"
    $containerStatus = Get-ContainerStatus -ContainerName $config.Container

    if ($containerStatus.Running) {
        Write-Success "Container: $($config.Container) - Running"
    } else {
        Write-Error "Container: $($config.Container) - $($containerStatus.Status)"
        return $false
    }

    Write-Section "API Health"
    $health = Test-EmbeddingHealth -Config $config

    if ($health.Healthy) {
        Write-Success "Health endpoint: OK"
        Write-Info "URL: $($config.BaseUrl)/health"
    } else {
        Write-Error "Health endpoint: $($health.Error)"
        return $false
    }

    Write-Section "Models"
    try {
        $models = Invoke-RestMethod -Uri "$($config.BaseUrl)/v1/models" -TimeoutSec 5
        foreach ($model in $models.data) {
            Write-Info "Model: $($model.id)"
        }
    } catch {
        Write-Warning "Impossible de récupérer les modèles: $_"
    }

    return $true
}

function Test-SingleEmbedding {
    param([string]$InputText)

    Write-Header "TEST EMBEDDING SIMPLE"

    Write-Info "Texte: '$InputText'"
    Write-Info "URL: $($config.EmbeddingsUrl)"
    Write-Host ""

    $result = Invoke-EmbeddingRequest -Config $config -Inputs @($InputText) -Timeout 60

    if ($result.Success) {
        Write-Success "Embedding généré avec succès"
        Write-Info "Dimensions: $($result.Dimensions)"
        Write-Info "Tokens: $($result.Tokens)"
        Write-Info "Temps de réponse: $($result.ResponseTime)ms"

        # Afficher les 10 premières valeurs
        $embedding = $result.Data.data[0].embedding
        Write-Info "Premières valeurs: $($embedding[0..9] -join ', ')..."
    } else {
        Write-Error "Erreur: $($result.Error)"
        return $false
    }

    return $true
}

function Test-BatchEmbedding {
    param([int]$BatchCount)

    Write-Header "TEST EMBEDDING BATCH"

    # Générer des textes variés
    $texts = @()
    for ($i = 1; $i -le $BatchCount; $i++) {
        $texts += "Texte de test numéro $i pour vérifier le fonctionnement des embeddings batch."
    }

    Write-Info "Nombre de textes: $BatchCount"
    Write-Info "URL: $($config.EmbeddingsUrl)"
    Write-Host ""

    $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    $result = Invoke-EmbeddingRequest -Config $config -Inputs $texts -Timeout 120
    $stopwatch.Stop()

    if ($result.Success) {
        Write-Success "Embeddings générés avec succès"
        Write-Info "Count: $($result.Count) / $($BatchCount)"
        Write-Info "Dimensions: $($result.Dimensions)"
        Write-Info "Tokens total: $($result.Tokens)"
        Write-Info "Temps total: $($stopwatch.ElapsedMilliseconds)ms"
        Write-Info "Temps moyen par texte: $([math]::Round($stopwatch.ElapsedMilliseconds / $BatchCount, 2))ms"
        Write-Info "Débit: $([math]::Round($BatchCount / ($stopwatch.ElapsedMilliseconds / 1000), 2)) texts/sec"
    } else {
        Write-Error "Erreur: $($result.Error)"
        return $false
    }

    return $true
}

function Test-Stress {
    param([int]$TestDuration)

    Write-Header "TEST DE CHARGE"

    Write-Info "Durée: ${TestDuration}s"
    Write-Info "Batch size: $BatchSize"
    Write-Info "URL: $($config.EmbeddingsUrl)"
    Write-Host ""

    # Textes de test
    $texts = @()
    for ($i = 1; $i -le $BatchSize; $i++) {
        $texts += "Texte de stress test numéro $i pour vérifier la résistance du service."
    }

    $startTime = Get-Date
    $endTime = $startTime.AddSeconds($TestDuration)
    $requests = 0
    $successes = 0
    $failures = 0
    $totalLatency = 0
    $latencies = @()

    Write-Info "Démarrage du test de charge..."
    Write-Host ""

    while ((Get-Date) -lt $endTime) {
        $reqStart = Get-Date
        $result = Invoke-EmbeddingRequest -Config $config -Inputs $texts -Timeout 60
        $reqEnd = Get-Date
        $latency = ($reqEnd - $reqStart).TotalMilliseconds

        $requests++
        $latencies += $latency
        $totalLatency += $latency

        if ($result.Success) {
            $successes++
            $status = "✓"
            $color = "Green"
        } else {
            $failures++
            $status = "✗"
            $color = "Red"
        }

        $elapsed = [math]::Round(((Get-Date) - $startTime).TotalSeconds, 1)
        $avgLatency = [math]::Round($totalLatency / $requests, 0)

        Write-Host "[$elapsed/${TestDuration}s] " -ForegroundColor DarkGray -NoNewline
        Write-Host "$status Req #$requests | " -ForegroundColor $color -NoNewline
        Write-Host "Latence: $([math]::Round($latency, 0))ms (avg: ${avgLatency}ms) | " -ForegroundColor White -NoNewline
        Write-Host "Succès: $successes | Échecs: $failures" -ForegroundColor $(if ($failures -eq 0) { "Green" } else { "Yellow" })
    }

    # Statistiques finales
    Write-Host ""
    Write-Section "RÉSULTATS"

    $totalTime = [math]::Round(((Get-Date) - $startTime).TotalSeconds, 2)
    $avgLatency = [math]::Round($totalLatency / $requests, 2)
    $throughput = [math]::Round($requests / $totalTime, 2)
    $successRate = [math]::Round(($successes / $requests) * 100, 1)

    Write-Info "Durée totale: ${totalTime}s"
    Write-Info "Requêtes totales: $requests"
    Write-Info "Succès: $successes ($successRate%)"
    Write-Info "Échecs: $failures"
    Write-Info "Latence moyenne: ${avgLatency}ms"
    Write-Info "Throughput: $throughput req/s"

    if ($latencies.Count -gt 0) {
        $sortedLatencies = $latencies | Sort-Object
        $p50 = $sortedLatencies[[math]::Floor($sortedLatencies.Count * 0.5)]
        $p95 = $sortedLatencies[[math]::Floor($sortedLatencies.Count * 0.95)]
        $p99 = $sortedLatencies[[math]::Floor($sortedLatencies.Count * 0.99)]

        Write-Info "Latence P50: $([math]::Round($p50, 0))ms"
        Write-Info "Latence P95: $([math]::Round($p95, 0))ms"
        Write-Info "Latence P99: $([math]::Round($p99, 0))ms"
    }

    return ($failures -eq 0)
}

# Exécution
switch ($Action) {
    "health"    { Test-Health }
    "embedding" { Test-SingleEmbedding -InputText $Text }
    "batch"     { Test-BatchEmbedding -BatchCount $Count }
    "stress"    { Test-Stress -TestDuration $Duration }
}
