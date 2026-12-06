<#
.SYNOPSIS
    Launch the po-2026 seat's local model service: Mellum 2.1 12B A2.5B Thinking AWQ.

.DESCRIPTION
    Reproducible launcher for the seat's local model, loopback only, no API key.

    It replaces the ad-hoc `docker run` of 2026-11-30 (container
    `po2026-mellum-awq-eval`). That run's exact configuration is preserved here so
    the container can be recreated without loss: image `vllm/vllm-openai:v0.23.0`,
    model bind-mounted read-only from HF snapshot
    `27089ca421c27c0b6289c1317c10ec974a8254d7`, `--reasoning-parser qwen3`,
    `--enable-auto-tool-choice --tool-call-parser hermes`.

    Changes made on 2026-12-03, after a full tool round-trip passed end to end
    (generation / tool_calls / continuation read in full before any assertion):

      --max-model-len 16384 -> 131072   The model declares 131072 and vLLM reported
                                        247,436 KV tokens at the old setting, so
                                        16384 was a configuration choice, not a
                                        hardware limit. 8-16K could not hold an
                                        agentic conversation.
      --max-num-batched-tokens 8192     Pins the profiling forward. Without it,
                                        raising the context shrinks the KV cache.
      --max-num-seqs 1 -> 4
      --enable-prefix-caching           Agent loops replay a long stable prefix.
      restart policy -> unless-stopped  The eval container had `policy=no`, so it
                                        would not come back after a Docker restart.
      container renamed ...-eval -> po2026-mellum-awq

    KV dtype stays fp16: this GPU is SM 8.6 (Ampere), and fp8 KV needs SM 8.9+.
    Measured KV at gpu-util 0.80: 276,171 tokens, i.e. 2.11 concurrent full-context
    requests at 131,072. Boot times measured on 2026-12-03: 4 min 37 s on the first
    recreate and just over 8 min on the second (published) recreate - hence the
    600 s readiness default (the first 480 s default reported ready=False on an
    engine that was only slow to boot, not failing).

    THINKING IS NOT OPTIONAL FOR QUALITY. On po-2025's 120-item mechanical corpus,
    same corpus and seed: thinking off scores 82/120, thinking on scores 120/120
    (38 items won, 0 lost; the off-arm failures are instruction failures such as
    writing the working instead of "only the number"). Cost: median latency
    0.17 s -> 0.91 s. Keep thinking on by default and budget >= 4096 completion
    tokens (one item used 3,907). The exception is long prompts: at 101,711 tokens
    thinking consumed all of max_tokens=2048 and returned no content, so consumers
    pass chat_template_kwargs {"enable_thinking": false} there. Full tables and the
    one-pass caveat: myia_vllm/docs/seats/po2026-local-model.md.

    HEALTHCHECK: probes /health every 30 s. It has NOT been verified whether v0.23's
    /health performs a generation, so treat it as API-server liveness only; the
    seat's vigilance cycle runs a real generation and remains authoritative. No
    healthcheck can be attached to a running container with `docker update` (the
    flag does not exist on Docker 29.9.3): it takes effect at the next recreate.

    TOOL-CONTINUATION TURNS (2026-12-05, corrected 2026-12-06): with the model's stock chat
    template, thinking enabled (the default) and a tool result as the last message, Mellum
    answers without opening a think block - no <think>, no </think>. Qwen3ReasoningParser
    reads a missing </think> as a truncated output and files the whole answer under
    `reasoning`, so the response carries an EMPTY `content` (measured: 56 of 56 runs at
    temperature 0, 0.6 and 1.0; on po-2025's 91-item bench, 39 of the 60 tool items end this
    way). TWO layers are needed, and the second is the one clients feel:

    - the TEMPLATE (one added condition) makes the model answer plainly instead of leaving
      the think block open: -ChatTemplate defaults to scripts/deploy/mellum/chat_template.jinja,
      a copy of the snapshot's template with that single line changed, and the tool-turn
      prompt it produces is byte-identical to the stock prompt with `enable_thinking: false`.
    - the MIDDLEWARE (myia_vllm/middleware/mellum_tool_turn.py, `--middleware` + PYTHONPATH)
      sends `enable_thinking: false` on a tool turn, which is the parser's documented
      "everything is content" signal. Without it the non-streaming path still files the whole
      answer under `reasoning` - the template alone leaves `content` empty (measured 2026-12-06:
      same prompt, same seed, same 24-token answer, empty `content` with the flag on). The
      streaming path is unaffected either way (it detects `prompt_is_reasoning_end` from the
      prompt's last tokens). -Middleware '' starts without it.

    Measured on the tools section, seeds 42-45: mean 4.0/15 stock, 11.5/15 with the flag forced
    on tool turns; the remaining failures are capability, not empty content.

    SECURITY: defaults to 127.0.0.1 (loopback only). Publishing for the fleet
    (Claudish hub / sk-agent harnesses on other seats) is an explicit, guarded
    gesture: -BindAddress 0.0.0.0 -EnvFile <file>, where the env file carries
    VLLM_API_KEY. The launcher refuses a non-loopback binding without a key, and
    the recreate must be announced on the `global` dashboard beforehand (fleet
    rule: announce any engine window). Bearer auth is enforced by vLLM on
    /v1/*; /health stays open for liveness probes. Measured on 2026-12-03:
    200 + dims with key, 401 without. The key lives OUTSIDE the repo
    (C:\Production\vllm-po2026\mellum.env), is never committed, and is
    distributed by DM attachment only (fingerprint sha256[:12] on dashboards).

.EXAMPLE
    .\start-mellum-po2026.ps1 -RemoveExisting
    Recreates the service with the current parameters (loopback, no key).

.EXAMPLE
    .\start-mellum-po2026.ps1 -RemoveExisting -BindAddress 0.0.0.0 -EnvFile C:\Production\vllm-po2026\mellum.env
    Recreates the service published on all interfaces with bearer auth.
#>
param(
    [string]$ModelDir = 'C:\Users\jsboi\.cache\huggingface\hub\models--cyankiwi--Mellum2.1-12B-A2.5B-Thinking-AWQ-INT4\snapshots\27089ca421c27c0b6289c1317c10ec974a8254d7',
    [string]$ContainerName = 'po2026-mellum-awq',
    [int]$Port = 5027,
    [string]$BindAddress = '127.0.0.1',
    [string]$EnvFile = '',
    [string]$ModelPathInContainer = '/model',
    [string]$ChatTemplate = (Join-Path $PSScriptRoot 'mellum\chat_template.jinja'),
    [string]$Middleware = 'mellum_tool_turn.ToolTurnThinkingOff',
    [string]$MiddlewareDir = (Join-Path $PSScriptRoot '..\..\middleware'),
    [int]$MaxModelLen = 131072,
    [int]$MaxNumSeqs = 4,
    [int]$MaxNumBatchedTokens = 8192,
    [string]$KvDtype = 'auto',
    [double]$GpuUtil = 0.80,
    [string]$Image = 'vllm/vllm-openai:v0.23.0',
    [int]$ReadyTimeoutSeconds = 600,
    [string[]]$LegacyContainerNames = @('po2026-mellum-awq-eval'),
    [switch]$RemoveExisting
)

$ErrorActionPreference = 'Stop'
$UtcNow = { (Get-Date).ToUniversalTime().ToString('o') }

# --- preflight -------------------------------------------------------------
if (-not (Test-Path $ModelDir)) { throw "model directory not found: $ModelDir" }
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'docker not on PATH' }
# The chat template is a startup argument, not a runtime setting: a missing file would
# only surface as a boot failure, so it is refused here.
if ($ChatTemplate -and -not (Test-Path $ChatTemplate)) {
    throw "ChatTemplate not found: $ChatTemplate (pass -ChatTemplate '' to start the model's stock template)"
}
# The tool-turn middleware is a startup argument too (vLLM imports it while building the
# app): a wrong path is a boot failure, so it is refused here.
if ($Middleware -and -not (Test-Path (Join-Path $MiddlewareDir 'mellum_tool_turn.py'))) {
    throw "middleware file not found under ${MiddlewareDir} (pass -Middleware '' to start without it)"
}

# SECURITY GUARD (2026-12-03): an interface other than loopback is only allowed
# with an API key. Fleet rule: never expose an unauthenticated model on the network.
if ($BindAddress -ne '127.0.0.1') {
    if (-not $EnvFile) { throw "BindAddress '$BindAddress' requires -EnvFile carrying VLLM_API_KEY - never expose an unauthenticated model." }
    if (-not (Test-Path $EnvFile)) { throw "EnvFile not found: $EnvFile" }
    $hasKey = @(Get-Content $EnvFile | Where-Object { $_ -match '^VLLM_API_KEY=.+' }).Count -gt 0
    if (-not $hasKey) { throw "EnvFile $EnvFile has no VLLM_API_KEY line - never expose an unauthenticated model." }
} elseif ($EnvFile -and -not (Test-Path $EnvFile)) {
    throw "EnvFile not found: $EnvFile"
}

$cap = (nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim()
Write-Output "GPU compute_cap=$cap  (fp8 KV needs 8.9+; requested kv-cache-dtype=$KvDtype)"

$existing = @(docker ps -a --filter "name=^/$ContainerName$" --format '{{.Names}}')
$legacy = @()
foreach ($n in $LegacyContainerNames) {
    $legacy += @(docker ps -a --filter "name=^/$n$" --format '{{.Names}}')
}
$legacy = @($legacy | Where-Object { $_ -and $_ -ne $ContainerName })

if (($existing -or $legacy) -and -not $RemoveExisting) {
    throw ("container(s) already present: " + (@($existing) + @($legacy) -join ', ') +
        ". Re-run with -RemoveExisting to recreate, or 'docker start $ContainerName'.")
}

if ($RemoveExisting) {
    foreach ($n in @($legacy) + @($existing)) {
        if (-not $n) { continue }
        # Its full configuration is preserved in this script's header and parameters;
        # the model weights live outside the container (read-only bind mount).
        Write-Output "removing container $n (config preserved in this launcher)"
        docker rm -f $n | Out-Null
    }
}

# A previous instance holding the port would make `docker run` fail to bind, and a
# naive readiness poll would then read THAT container's /health and report success
# on a container that is only `created`. Measured 2026-12-03.
$holders = @(docker ps --filter "publish=$Port" --format '{{.Names}} {{.Ports}}')
if ($holders) {
    throw ("port $Port is still published by: " + ($holders -join ' | ') +
        ". Stop it first; this launcher will not remove a container it does not own.")
}

# --- run -------------------------------------------------------------------
# NOTE: the command list is assembled as an explicit array. Never put '#' comment
# lines inside a backslash-continued shell command: the continuation swallows the
# comment and terminates the command line.
$vllmArgs = @(
    '--model', $ModelPathInContainer,
    '--served-model-name', 'po2026-mellum-awq', 'mellum-12b',
    '--max-model-len', "$MaxModelLen",
    '--max-num-batched-tokens', "$MaxNumBatchedTokens",
    '--max-num-seqs', "$MaxNumSeqs",
    '--gpu-memory-utilization', "$GpuUtil",
    '--kv-cache-dtype', $KvDtype,
    '--enable-prefix-caching',
    '--reasoning-parser', 'qwen3',
    '--enable-auto-tool-choice',
    '--tool-call-parser', 'hermes'
)
if ($ChatTemplate) { $vllmArgs += @('--chat-template', '/chat_template.jinja') }
if ($Middleware) { $vllmArgs += @('--middleware', $Middleware) }

# Assembled as one array: `--env-file` is only appended when an EnvFile is given, so
# no empty/null argument can reach `docker run` (a $null splat element would be passed
# as an empty string and break the image reference).
$dockerArgs = @(
    'run', '-d', '--name', $ContainerName,
    '--restart', 'unless-stopped',
    '--health-cmd', 'curl -f -s http://127.0.0.1:8000/health || exit 1',
    '--health-interval', '30s', '--health-timeout', '10s', '--health-retries', '3',
    '--health-start-period', '420s',
    '--gpus', 'all',
    '-p', "${BindAddress}:${Port}:8000",
    '-v', "${ModelDir}:/model:ro"
)
if ($ChatTemplate) { $dockerArgs += @('-v', "${ChatTemplate}:/chat_template.jinja:ro") }
if ($Middleware) { $dockerArgs += @('-v', "${MiddlewareDir}:/middleware:ro", '-e', 'PYTHONPATH=/middleware') }
if ($EnvFile) { $dockerArgs += @('--env-file', $EnvFile) }
$dockerArgs += @($Image) + $vllmArgs

$runOut = docker @dockerArgs 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "docker run failed for ${ContainerName}: $($runOut -join ' ')"
}
Write-Output "started $ContainerName id=$($runOut | Select-Object -First 1) at $(& $UtcNow)"

# --- readiness -------------------------------------------------------------
# Readiness is only trusted when THIS container is running and answers. A /health
# 200 by itself proves nothing about which engine produced it.
$deadline = (Get-Date).AddSeconds($ReadyTimeoutSeconds)
$ready = $false
while ((Get-Date) -lt $deadline) {
    $st = (docker inspect $ContainerName --format '{{.State.Status}}' 2>$null)
    if ($st -ne 'running') {
        Write-Output "container state is '$st' - not polling /health"
        docker logs --tail 40 $ContainerName 2>&1
        exit 2
    }
    try {
        $h = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3
        if ([int]$h.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
    Start-Sleep -Seconds 6
}

$state = docker inspect $ContainerName --format 'status={{.State.Status}} policy={{.HostConfig.RestartPolicy.Name}}'
Write-Output "ready=$ready at $(& $UtcNow)  $state"

# Read the capacity actually allocated, from the engine's own boot log.
# Native stderr (warnings such as "[transformers] Unrecognized keys ...") must not
# terminate the script under $ErrorActionPreference='Stop': under PS 5.1 a stderr
# line piped through 2>&1 becomes an ErrorRecord and would throw here, on a boot
# that actually succeeded (measured 2026-12-03, exit 1 with a healthy engine).
$ErrorActionPreference = 'Continue'
docker logs --tail 800 $ContainerName 2>&1 |
    Select-String -Pattern 'KV cache size|Maximum concurrency|Available KV cache memory|error|Error|Traceback' |
    ForEach-Object { $_.Line }

if (-not $ready) {
    Write-Output 'NOT READY - last 40 log lines:'
    docker logs --tail 40 $ContainerName 2>&1
    exit 2
}
Write-Output "READY http://127.0.0.1:$Port/v1"
