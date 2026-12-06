# Migration du code embeddings dans `myia_vllm` — plan (Q-P2026-1)

**Décision user** : 2026-12-06 03:45Z (arbitrage en bloc relayé sur le dashboard `global`) —
« all our embeddings code moves into the vllm fork `myia_vllm` ».
**Porteur** : lane `myia-po-2026:Embeddings`. **État** : inventaire fait, plan ci-dessous,
exécution par phases.

## Principe

Un seul foyer pour le code qui **produit** et **surveille** le service d'embeddings de la
flotte : `jsboige/vllm`, sous `myia_vllm/`. Les dépôts d'exécution (`C:\Production\Embeddings`
sur po-2026, `D:\Production\Embeddings` sur po-2023) ne gardent que ce qui tourne : compose,
`.env`, volumes, logs. Aucun secret, aucun volume, aucun vendor ne migre.

Le contrat stable ne bouge pas : `https://embeddings.myia.io`, `qwen3-4b-awq-embedding`,
dims 2560 (`configs/docker/profiles/embeddings-qwen3-4b-awq-po2026.yml`, en-tête).

## Inventaire et destination

| # | Source | Cible dans `myia_vllm` | État mesuré | Action |
|---|---|---|---|---|
| 1 | `C:\Production\Embeddings\docker-compose.qwen3-4b-awq.yml` (7 342 o) | `configs/docker/profiles/embeddings-qwen3-4b-awq-po2026.yml` (11 039 o) | la cible existe et porte le commentaire de contrat ; **parité service à vérifier champ par champ** (image, command, healthcheck, réseau sidecar) | P2 : diff sémantique, porter tout champ manquant |
| 2 | `scripts\embedding-proxy-logger.py` (5 417 o) | `scripts/embedding-proxy-logger.py` (7 669 o) | **la cible est EN AVANCE** : ajoute `TCPConnector` et la reprise sur `ServerDisconnectedError` ; le fix wedge du 06/10 est des deux côtés | P2 : adopter la version du fork sur le dépôt prod au prochain recreate du sidecar |
| 3 | `scripts\gpu-thermal-governor.ps1` (4 454 o) | `scripts/gpu-thermal-governor.ps1` (4 802 o) | écart = **3 lignes de commentaire** (hôte-dépendance po-2026/po-2023) | clos : le fork est la référence |
| 4 | `.claude\skills\surveillance-embeddings\SKILL.md` (11 450 o) | `.claude/skills/surveillance-embeddings/SKILL.md` (10 130 o) | **divergence 109/107 lignes** : la copie prod est la vigie historique 12 h, la copie fork est la spec du siège | P1 : garder la spec du fork, vérifier que la copie prod n'a rien d'unique, puis la remplacer par un pointeur |
| 5 | `scripts\embedding-batching-proxy.py` (11 352 o) | `scripts/embeddings/embedding-batching-proxy.py` | pas d'équivalent dans le fork ; **consommateurs à vérifier avant de porter** (aucun conteneur ne le monte aujourd'hui dans le compose) | P1 : porter si un consommateur existe, sinon archiver avec la preuve |
| 6 | `scripts\embeddings-monitor.ps1`, `embeddings-service.ps1`, `embeddings-test.ps1`, `embeddings-utils.ps1` | `scripts/embeddings/` | pas d'équivalent | P1 : porter tel quel, vérifier les chemins codés en dur |
| 7 | `scripts\benchmark_embeddings.py`, `benchmark-escalated.py`, `benchmark-proxy-compare.py`, `test_qwen3_4b_qdrant.py` | `scripts/testing/embeddings/` | pas d'équivalent | P1 : porter, aligner sur les runners existants |
| 8 | `scripts\README.md` (11 333 o) | `scripts/embeddings/README.md` | pas d'équivalent | P1 : porter après 5-7, corriger les chemins |
| 9 | roo-extensions `scripts/monitoring/check-embeddings.ps1`, `embeddings-alert.ps1`, `embeddings-verdict.ps1` + 3 tests unitaires | `scripts/monitoring/embeddings-alert/` | vivent dans le harnais flotte, pas dans le dépôt embeddings | P3 : porter avec les tests, laisser un pointeur dans roo-extensions (dépôt d'un autre workspace : geste annoncé, jamais appliqué sans accord) |

**Hors périmètre (mesuré, ne migre pas)** : `.env` et `.env.bak*` (secrets ; restent hors
dépôt), `models/`, `logs/`, `outputs/`, `docker-archives/` (29,8 Go d'images), `.shared-state/`,
`ArcticInference/` (clone vendor), `embedding_requests.jsonl` (données de production).

## Méthode (règle de consolidation)

Pour chaque fichier : (1) lire la source **et** la cible, (2) comparer par `git diff --no-index`,
(3) porter en citant les lignes conservées, (4) vérifier par empreinte sha256 avant/après et par
les tests quand ils existent, (5) **archiver seulement après vérification**. Aucune suppression
dans le dépôt source avant la phase 4.

## Phases

- **P1 — outils (≈1 h)** : lignes 4-8. Un commit par famille (monitoring, benchmarks, README).
  Vérification : `python -I -m pytest` sur les tests portés, `pwsh -NoProfile -File` sur les
  scripts d'exploitation à blanc.
- **P2 — parité de service (≈30 min, fenêtre non requise pour le diff)** : lignes 1-2. Le diff se
  fait hors fenêtre ; l'adoption de la version fork du sidecar ne s'applique qu'au prochain
  recreate (annoncé), pas pendant ce cycle.
- **P3 — scripts roo-extensions (≈1 h)** : ligne 9, avec accord de la lane propriétaire.
- **P4 — clôture (≈15 min)** : le dépôt `jsboige/Embeddings` reçoit un README qui pointe vers le
  fork ; les fichiers migrés y sont archivés avec leur empreinte. `C:\Production\Embeddings` sur
  po-2026 ne garde que compose + `.env` + volumes (la pile est arrêtée depuis le 06/12, Q-P2026-5).

## Ce qui prouve que c'est fini

- Chaque ligne 1-9 a une destination dans `myia_vllm` OU une preuve écrite de non-pertinence.
- `git -C C:\Production\Embeddings status` propre et son dernier commit dit où le code vit.
- La vigie du siège continue de passer sans changement de contrat (dims 2560, 401 sans clé).
