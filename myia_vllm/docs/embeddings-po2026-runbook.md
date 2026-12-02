# Runbook embeddings po-2026 (Qwen3-4B AWQ) — leçons, pièges, recovery

Siège : po-2026, service d'embeddings de la flotte (Roo Code indexation + OWUI RAG ×7).
**Siège migré sur po-2023 le 14/10/2026** (panne matérielle de po-2026) ; le reste de ce
document vaut pour le siège courant — le profil et les chemins sont inchangés.
Profil : `myia_vllm/configs/docker/profiles/embeddings-qwen3-4b-awq-po2026.yml`.
Issue de rattachement : jsboige/vllm#71. Tout chiffre ci-dessous est **mesuré** au siège.

## Pièges vLLM v0.23.0 — runner pooling (appris en crash-loop, 30/09)

1. **`cudagraph_mode: FULL` interdit avec pooling** : vLLM override silencieusement en
   PIECEWISE puis assert au boot. Ne pas le poser.
2. **PIECEWISE exige la compilation** : `mode: NONE` (pas de compile) + PIECEWISE =
   crash au boot. Les défauts (compile AOT + PIECEWISE) sont le seul combo valide.
3. Le champ s'appelle **`mode`** (pas `level`) pour les options compilation.
4. `gpu-memory-utilization 0.75` + profiling des graphs ≡ **0.72 effectif** (les graphs
   consomment ~0,4 GiB hors pool). Passer à 0.7798 pour un KV équivalent à 0.75 nominal.
5. **`--enforce-eager` retiré (30/09)** : les OOM torch.compile de 2026-04 (16 Go VRAM,
   pré-RAM-64Go) ne se reproduisent plus. Gain mesuré : warm 142-250 ms → 15-17 ms (~x10),
   VRAM 12,2 → 6,7 Go. Ne pas le remettre sans re-tester ces OOM.

## Chaîne & non-régression

- Public : `https://embeddings.myia.io` (IIS ARR po-2023) → sidecar `:8004` → vLLM `:8005`.
- **Contrat stable** : `qwen3-4b-awq-embedding`, dims 2560, URL publique — tout changement
  = réindexation flotte (6,2M+ pts). Vérif post-restart : POST réel via l'edge public doit
  rendre `dims: 2560`.
- Cohérence v0.21↔v0.23 vérifiée à l'upgrade : cos = 0.999998 sur 4 textes de référence.

## Recovery éprouvé

| Symptôme | Geste | Preuve/leçon |
| --- | --- | --- |
| Docker daemon down (HTTP 000 + GPU 0 MiB) | Kill Docker Desktop + `wsl --shutdown` + relance, attendre ~160 s | [[docker-daemon-crash-detection]] siège |
| Sidecar lent/wedge (« SLOW-not-dead », `/health` 200 mais inférence lente) | `docker restart embedding-proxy-logger` | Angle mort n°9 : un health 200 ne prouve rien, toujours tester un POST réel |
| Pull Docker Hub 401/403 | Workaround **skopeo en conteneur détaché** via socket Docker (`MSYS_NO_PATHCONV=1`), image injectée au store local | Keyring Docker Desktop HS (non touché) ; procédure éprouvée 30/09 (image 29,8 Go) |
| Surchauffe | Gouverneur `gpu-thermal-governor.ps1` (schtask /5 min) : cap 1600 MHz à 88 °C×2, restore à 78 °C×3 | Validé en charge réelle (2 caps productifs 28-29/09 + flush 01/10 sans cap) |
| **Installation du pilote NVIDIA → moteur mort, redémarrage impossible** | **Reboot Windows** (reco) ou `wsl --shutdown` + relance Docker | **Pont CDI stale** : `no driver store paths found` — voir section dédiée (incident 07-08/10, 11 h+) |

## Installation du pilote NVIDIA → pont CDI stale (incident 07-08/10/2026, 11 h+)

**Ne JAMAIS toucher au système pendant une installation de pilote** (ni restart de conteneur,
ni kill — le GPU disparaît du device tree en cours d'install, toute action est futile et peut
perturber l'installeur). Le gouverneur gère RAM/thermique indépendamment.

**Déroulé mesuré** : NVIDIA App 18:50:36 → GPU retiré du device tree (`nvlddmkm` STOPPED exit 31,
`nvidia-smi` absent) → EngineCore vLLM crash `EngineDeadError` à 18:56 → l'APIServer parent
s'arrête PROPREMENT ensuite (`Application shutdown complete` — c'est une **conséquence**, pas
un arrêt volontaire) → conteneur `exited`.

**Piège d'interprétation** : `RestartPolicy=unless-stopped` + `RestartCount=0` + logs d'arrêt
propres font croire à un **arrêt explicite** (lu ainsi par au moins deux lanes pendant l'incident).
Faux : chaque tentative de relance échoue sur le pont CDI **avant** toute incrémentation du
compteur. `RestartCount=0` ne prouve pas un arrêt volontaire.

**Blocage** : le pilote revient, le GPU est sain, mais le redémarrage du conteneur échoue de
façon **déterministe** :

```text
failed to create automatic CDI modifier: failed to generate CDI spec for mode "auto":
failed to create discoverer for WSL driver: no driver store paths found
```

Le CDI Docker/WSL référence l'ancien pilote ; il ne se reconstruit qu'au **restart de la VM WSL**.

**Reprise** : reboot Windows (le conteneur `unless-stopped` remonte seul), OU GO user explicite
pour `wsl --shutdown` + relance Docker (~160 s — **coupe les co-locataires** du parc :
claudish-proxy, myia-mcp-proxy, qdrant_local, hermes… d'où le GO et non le geste unilatéral).

**Validation obligatoire** (angle mort n°9) : warm <0,5 s ×2 **ET** POST réel public avec
**dims 2560** — jamais un `/health` seul (le sidecar rend 500 en 7 ms pendant tout l'incident,
ce qui est fidèle mais ne dit rien de la reprise).

**Effet flotte** : `roosync_search` (semantic) et `codebase_search` tombent en text-fallback
(`embedding_api_error` / `embedding_unreachable`) — la recherche sémantique de TOUTE la flotte
dépend de ce moteur, pas seulement l'indexation Zoo.

## Gouverneur thermique (mutualisable laptop GPU)

- Undervolt persistant au boot : schtask `GPU-Undervolt-Cap` → `nvidia-smi -lgc 210,1800`
  (RTX 3080 Ti Laptop : 86-87 °C → 68 °C max, 117 W vs 150 W, latences inchangées).
- Gouverneur : see `myia_vllm/scripts/gpu-thermal-governor.ps1`. Heartbeat horaire dans
  `logs/gpu-governor.log` (silence = tâche morte). Rollback : `schtasks /Delete /TN GPU-Thermal-Governor /F`.
- Garde RAM anti-freeze incluse : <1,5 Go libres + instance RSM >4 Go → kill (doctrine 09-07 :
  ne jamais proposer la fermeture des fenêtres VS Code).

## Garde de vivacité (livrée 29/10/2026, PR #275)

Un garde-fou **autonome** qui prouve la chaîne par une **vraie requête** et relance le
seul conteneur impliqué. Ni lui ni le vigie 5 h ne dépendent d'une session ouverte.

| | |
| --- | --- |
| Script | `myia_vllm/scripts/monitoring/embedding_liveness_guard.py` |
| **Copie d'exécution** | `D:\Production\Embeddings\bin\embedding_liveness_guard.py` — **hors dépôt** |
| Enregistrement | `myia_vllm/scripts/monitoring/register_liveness_guard.ps1` (tâche utilisateur `/IT`, 5 min, sans élévation, dry-run `-WhatIf` obligatoire) |
| Journal | `D:\Production\Embeddings\logs\liveness-guard.jsonl` (une ligne par passe) |

**Preuve exigée** : POST réel `:8004` avec la clé → HTTP 200 + `model == qwen3-4b-awq-embedding`
**+ 2560 dims**. `:8005` en localisation seule. Whisper (`whisper-webui`) **au niveau HTTP
seulement** — il est épinglé GPU 1, qui est le GPU d'une autre lane : jamais de transcription.

**Rails** : jamais de restart d'un conteneur de moins de 5 min (leçon watchdog v5) ; skip si
Docker Desktop est arrêté délibérément ; cap 2 restarts/conteneur/h ; **401/403 = alerte, pas
de restart** (un restart ne répare pas une clé fausse).

### Schéma du journal (une ligne JSON par passe)

| champ | sens |
| --- | --- |
| `ts` | début de passe, UTC |
| `verdict` | `OK`, `DEGRADED`, `ENGINE_DOWN`, `SKIP_ENGINE_STOPPED`, `NO_KEY` — c'est le champ à lire (il n'y a pas de champ `ok`) |
| `checks` | une entrée par sonde : `engine` (le CLI `docker version`), `embeddings` (`path` = `sidecar` ou `engine`), `whisper` |
| `actions` | ce que la passe a fait, ou a refusé de faire et pourquoi (`SKIP …` ; `would …` en dry-run) |
| `failures` | les checks en échec, `check:erreur` |
| `engine_version` | version du moteur Docker, quand le CLI a répondu |
| `duration_s` | durée totale de la passe |
| `timings_ms` | issue #655 : la même durée, décomposée par instrument — dans le journal dès que la copie d'exécution l'écrit |

`duration_s` seul ne dit pas **quel instrument** a pris le temps d'une passe lente.
`timings_ms` le dit. Une clé n'y figure que si l'instrument a servi : `docker_version_ms`
(le CLI `docker version`, jusqu'à 45 s), `embeddings_ms` (tous les POST, essais compris),
`whisper_ms`, `restart_ms` (un `docker restart` avec son attente de santé),
`desktop_restart_ms`, `tasklist_ms`, `sleep_ms` (les pauses délibérées) et `other_ms`
(toujours présent : le reste, pour que le total fasse `duration_s`). Diagnostic seul :
aucune décision de la garde ne lit ces valeurs, et un lecteur qui les ignore est inchangé.

```powershell
# quel instrument a ralenti les passes de plus de 20 s (300 lignes = environ 24 h)
Get-Content 'D:\Production\Embeddings\logs\liveness-guard.jsonl' -Tail 300 |
  ForEach-Object { $_ | ConvertFrom-Json } |
  Where-Object { $_.duration_s -gt 20 } |
  Select-Object ts, verdict, duration_s,
    @{n='docker_version_ms';e={$_.timings_ms.docker_version_ms}},
    @{n='embeddings_ms';e={$_.timings_ms.embeddings_ms}},
    @{n='whisper_ms';e={$_.timings_ms.whisper_ms}}
```

### ⚠️ Une tâche planifiée ne s'exécute JAMAIS depuis le worktree git

**Incident du 29/10/2026 : la garde est morte 4 h 17 sans un seul signe.** Elle pointait vers
`myia_vllm/scripts/monitoring/embedding_liveness_guard.py` **dans le dépôt**, et un simple
`git checkout main` a retiré le fichier du disque. Chaque passe échouait en
`LastTaskResult=2` (`ERROR_FILE_NOT_FOUND`) **pendant que `Get-ScheduledTask` affichait
`Ready`** — la forme la plus mauvaise pour un moniteur : la tâche a l'air armée et ne rend
que du silence.

**Règle** : un dépôt est une source, pas un emplacement d'exécution. L'enregistrement
installe une **copie vérifiée par SHA256** hors dépôt et pointe la tâche dessus.

**Vérifier la vivacité de la garde** (et non pas son existence) :

```powershell
Get-ScheduledTaskInfo -TaskName 'Embeddings Liveness Guard' |
  Select-Object LastRunTime, LastTaskResult, NextRunTime
Get-Content 'D:\Production\Embeddings\logs\liveness-guard.jsonl' -Tail 1
```

`LastTaskResult = 0` **et** une ligne datée il y a moins de 10 min = garde vivante. Une tâche
`Ready` avec `LastTaskResult = 2` est **morte** — c'est exactement le piège ci-dessus.

### ⚠️ `schtasks /create` garde les DÉFAUTS WINDOWS PORTABLE — ils disarmèrent la garde

**Incident du 30/10/2026, 2ᵉ mort silencieuse en une nuit, causes distinctes.** `schtasks
/create` n'écrit que le déclencheur : il laisse en place les **défauts d'un portable
Windows**, qui ont désarmé la garde **deux fois** :

| défaut | valeur par défaut | effet mesuré |
| --- | --- | --- |
| `DisallowStartIfOnBatteries` / `StopIfGoingOnBatteries` | **True** | passage sur batterie à 04:37Z ⇒ **chaque tir refusé en silence** (`LastTaskResult=0x800710E0`) |
| `ExecutionTimeLimit` | **PT72H** | une passe bloquée (famine mémoire) reste `State=Running` ; avec `MultipleInstances=IgnoreNew` **tous les tirs suivants sont refusés**, et rien ne tue l'instance |

Le premier correctif (batteries seules) **n'a rien changé au code de retour** — c'est ce code
inchangé qui a révélé la seconde cause.

**Règle** : après `schtasks /create`, poser et **relire** ces trois réglages, sinon le
prochain enregistrement les réintroduit silencieusement :

```powershell
$task = Get-ScheduledTask -TaskName $TaskName
$task.Settings.DisallowStartIfOnBatteries = $false
$task.Settings.StopIfGoingOnBatteries     = $false
$task.Settings.ExecutionTimeLimit         = 'PT10M'
Set-ScheduledTask -TaskName $TaskName -Settings $task.Settings
```

`Get-ScheduledTask` affichant `Ready` **ne prouve rien** : les deux pannes ci-dessus sont
invisibles à qui ne regarde que l'état de la tâche. Vivacité = `LastTaskResult = 0` **et**
une ligne de journal récente (voir la commande ci-dessus).

### ⚠️ Le flash de console (flicker #75) — l'action de la tâche doit rester derrière le lanceur masqué

Une action `python.exe`/`powershell.exe` nue sur une tâche `/IT` **ouvre une console à
chaque tir** (12 flashs/h mesurés pour une garde /5 min) — `-WindowStyle Hidden` ne
supprime pas le flash (conhost s'affiche AVANT que le style s'applique). Le correctif
flotte (`roo-extensions scripts/scheduling/harden-hidden-tasks.ps1`) route l'action via
`wscript.exe //B` + un VBS qui passe `SW_HIDE` au `CreateProcess` ; le VBS vit dans
`C:\ProgramData\claude-hidden-launchers\`, l'action d'origine est sauvegardée en
`.orig.json` (rollback exact), et le VBS **propage le code de sortie** (sans ça, wscript
rend 0 et un `LastTaskResult` menteur masque une garde morte — incident 26/10).

**Piège** : `schtasks /create /f` **réécrit l'action en python.exe nu** — ré-enregistrer
la garde sans re-durcir fait revenir le flash en silence. `register_liveness_guard.ps1`
appelle donc le script flotte juste après la création (idempotent : une tâche déjà
durcie est « non éligible » et juste auditée). Durci la première fois le 30/10 19:02Z
par la lane Maintenance ; re-branché dans l'enregistreur le 31/10 (PR suivante).

**COROLLAIRE mesuré** : la ligne de commande est **figée dans le VBS** — si le chemin
du runtime bouge (migration, renommage), le VBS pointe dans le vide alors que l'action
de tâche reste cohérente ; seul l'audit du script flotte le voit. Le déplacer = passer
`harden-hidden-tasks.ps1` à nouveau.

## Mémoire host (SPOF n°4/5, résolu 05/10)

Mécanisme des gels : `vmmemWSL` ballonnait (22,4 Go RAM / 35,3 Go commit) → pagefile-thrash
→ host gelé ~13,5 h (04/10). `autoMemoryReclaim=gradual` actif mais insuffisant seul.
**Levier appliqué 05/10 (GO user)** : `.wslconfig` `memory` 24→16 Go (swap 32 Go inchangé →
plafond commit VM 48 Go = levier résiduel, touche la remediation Mathlib → arbitrage seul).
Backup pré-cap au siège. Post-cap mesuré : vmmemWSL 4,3 Go.

## Sidecar capture (attribution de trafic)

Toujours en container (jamais `python` host : firewall → ARR 503 collant ~19 min).
Commande complète dans le profil compose. Logs `embedding_requests.jsonl` : hash sha256
par input → détecte les boucles de réindexation (incident 250 Go : 49,8 % de doublons).
`MAX_LOG=100000` (la flotte tire ~235 req/min).

## Disque (2026-10-06, jsboige/Maintenance#70)

- Image v0.21.0 purgée (48,4 Go) après migration du sidecar sur v0.23.0 (le sidecar
  tournait SUR l'image v0.21 — dépendance à vérifier avant toute purge d'image).
- L'espace hôte C: n'est restitué qu'à la compaction du VHDX docker_data
  (arrêt Docker + `Optimize-VHD` élevé) — à fenêtrer si besoin.
