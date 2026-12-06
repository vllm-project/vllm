#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Module utilitaire pour les scripts d'embeddings

.DESCRIPTION
    Fonctions partagées pour:
    - Chargement configuration .env
    - Couleurs et affichage
    - Appels API vLLM et Qdrant
    - Statistiques GPU

.EXAMPLE
    . .\scripts\embeddings-utils.ps1
    $config = Load-Config
    Test-EmbeddingHealth -Config $config
#>

# Configuration par défaut
$SCRIPT:DEFAULT_CONFIG = @{
    Port = 8004
    Container = "qwen3_4b_awq_embedding_server"
    ComposeFile = "docker-compose.qwen3-4b-awq.yml"
    Model = "qwen3-4b-awq-embedding"
    QdrantUrl = "https://qdrant.myia.io"
    QdrantApiKey = ""
}

# Racine d'exécution : contient .env, le fichier compose et logs\. Depuis le fork,
# la définir par la variable d'environnement EMBEDDINGS_ROOT.
$SCRIPT:ExecRoot = if ($env:EMBEDDINGS_ROOT) { $env:EMBEDDINGS_ROOT } else { Split-Path $PSScriptRoot -Parent }

function Load-Config {
    <#
    .SYNOPSIS
        Charge la configuration depuis le fichier .env
    #>
    $config = $SCRIPT:DEFAULT_CONFIG.Clone()

    $envFile = Join-Path $SCRIPT:ExecRoot ".env"
    if (Test-Path $envFile) {
        Get-Content $envFile | ForEach-Object {
            if ($_ -match '^(?!#)([^=]+)=(.*)') {
                $key = $Matches[1].Trim()
                $value = $Matches[2].Trim()

                switch ($key) {
                    "PORT" { $config.Port = [int]$value }
                    "VLLM_API_KEY" { $config.ApiKey = $value }
                    "VLLM_MODEL" { $config.Model = $value }
                    "QDRANT_URL" { $config.QdrantUrl = $value }
                    "QDRANT_API_KEY" { $config.QdrantApiKey = $value }
                    "HUGGING_FACE_HUB_TOKEN" { $config.HfToken = $value }
                }
            }
        }
    }

    # URLs dérivées
    $config.BaseUrl = "http://localhost:$($config.Port)"
    $config.EmbeddingsUrl = "$($config.BaseUrl)/v1/embeddings"

    return $config
}

function Write-Header {
    param([string]$Title)

    Write-Host ""
    Write-Host "═══════════════════════════════════════════════════════════════════════" -ForegroundColor Cyan
    Write-Host "  $Title" -ForegroundColor Cyan
    Write-Host "═══════════════════════════════════════════════════════════════════════" -ForegroundColor Cyan
    Write-Host ""
}

function Write-Section {
    param([string]$Title)

    Write-Host ""
    Write-Host "┌─ $Title $('─' * (60 - $Title.Length))" -ForegroundColor Yellow
}

function Write-Success {
    param([string]$Message)
    Write-Host "✅ $Message" -ForegroundColor Green
}

function Write-Error {
    param([string]$Message)
    Write-Host "❌ $Message" -ForegroundColor Red
}

function Write-Warning {
    param([string]$Message)
    Write-Host "⚠️  $Message" -ForegroundColor Yellow
}

function Write-Info {
    param([string]$Message)
    Write-Host "ℹ️  $Message" -ForegroundColor White
}

function Get-GPUStats {
    <#
    .SYNOPSIS
        Récupère les statistiques GPU via nvidia-smi
    #>
    try {
        $gpuInfo = nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv,noheader,nounits 2>$null
        if ($gpuInfo) {
            $stats = $gpuInfo -split ','
            return @{
                Temperature = [int]$stats[0]
                GPUUtil = [int]$stats[1]
                MemUtil = [int]$stats[2]
                MemUsed = [int]$stats[3]
                MemTotal = [int]$stats[4]
                PowerDraw = [float]$stats[5]
                Success = $true
            }
        }
    } catch {}

    return @{ Success = $false }
}

function Test-EmbeddingHealth {
    param($Config)

    try {
        $response = Invoke-RestMethod -Uri "$($Config.BaseUrl)/health" -TimeoutSec 5 -ErrorAction Stop
        return @{ Healthy = $true; Response = $response }
    } catch {
        return @{ Healthy = $false; Error = $_.Exception.Message }
    }
}

function Invoke-EmbeddingRequest {
    param(
        $Config,
        [string[]]$Inputs,
        [int]$Timeout = 60
    )

    $headers = @{
        'Content-Type' = 'application/json'
        'Authorization' = "Bearer $($Config.ApiKey)"
    }

    $body = @{
        input = $Inputs
        model = $Config.Model
    } | ConvertTo-Json -Depth 2

    try {
        $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
        $response = Invoke-RestMethod -Uri $Config.EmbeddingsUrl -Method Post -Headers $headers -Body $body -TimeoutSec $Timeout
        $stopwatch.Stop()

        return @{
            Success = $true
            Dimensions = $response.data[0].embedding.Count
            Count = $response.data.Count
            ResponseTime = $stopwatch.ElapsedMilliseconds
            Tokens = $response.usage.total_tokens
            Data = $response
        }
    } catch {
        return @{
            Success = $false
            Error = $_.Exception.Message
        }
    }
}

function Get-QdrantCollections {
    param($Config)

    $headers = @{ 'api-key' = $Config.QdrantApiKey }

    try {
        $response = Invoke-RestMethod -Uri "$($Config.QdrantUrl)/collections" -Headers $headers -TimeoutSec 10
        return @{
            Success = $true
            Collections = $response.result.collections
        }
    } catch {
        return @{ Success = $false; Error = $_.Exception.Message }
    }
}

function Get-ContainerStatus {
    param([string]$ContainerName)

    try {
        $status = docker inspect $ContainerName --format '{{.State.Status}}' 2>$null
        if ($LASTEXITCODE -eq 0) {
            return @{ Running = ($status -eq "running"); Status = $status }
        }
    } catch {}

    return @{ Running = $false; Status = "not found" }
}

function Get-VLLMRequestRate {
    param(
        [string]$ContainerName,
        [int]$Seconds = 10
    )

    try {
        $logs = docker logs $ContainerName --tail 200 --since "${Seconds}s" 2>$null | Select-String "POST /v1/embeddings"
        $count = ($logs | Measure-Object).Count
        return [math]::Round($count / $Seconds, 2)
    } catch {
        return 0
    }
}

# Note: Export-ModuleMember n'est pas utilisé car ce script est "dot-sourced"
# (via . $PSScriptRoot\embeddings-utils.ps1) et non importé comme module.
# Toutes les fonctions sont automatiquement disponibles dans le scope appelant.
