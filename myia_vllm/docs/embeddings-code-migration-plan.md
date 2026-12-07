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
| 1 | `C:\Production\Embeddings\docker-compose.qwen3-4b-awq.yml` (7 342 o) | `configs/docker/profiles/embeddings-qwen3-4b-awq-po2026.yml` (12 081 o) | **P2 mesuré le 07/12** (feuilles YAML comparées : 42 dans la source, 30 dans la cible) : toutes les autres feuilles du serveur sont identiques (image, healthcheck, ports, volumes, montures). La cible est en avance : `--api-key` n'est plus sur la ligne de commande (la clé vient de l'environnement, donc plus lisible dans `Cmd`), `+ --disable-log-stats`, `+ CUDA_DEVICE_ORDER=PCI_BUS_ID`, GPU épinglée par `device_ids` au lieu de `count: all`, `+ mem_limit` / `memswap_limit` 8g et `pids_limit` 512. Deux feuilles de la source ne sont pas portées : `PATH` (celui de l'image s'applique) et le **service `qdrant-local`** avec son volume — voir ci-dessous | **clos côté fork (07/12)** : rien à porter ; le Qdrant local est un point de décision, pas un champ |
| 2 | `scripts\embedding-proxy-logger.py` (5 417 o, empreinte `88901006cf13`) | `scripts/embedding-proxy-logger.py` (**13 406 o**, empreinte `2639e0a10533`, au 07/12) | à l'inventaire (7 669 o) la cible était en avance (`TCPConnector`, reprise sur `ServerDisconnectedError`) ; **l'écart a grandi depuis** : le fichier du fork a reçu trois commits de la lane `myia-po-2023:vllm` entre le 04 et le 06/12 — numérotation des requêtes gardée au-delà de `MAX_LOG` (`4f0c895fed`), relais limité aux chemins autorisés et 404 ailleurs (`34c863d61f`), échange d'une clé déléguée contre celle du moteur (`288c319a92`) — dont le dernier **change le chemin d'authentification**. « Adopter au prochain recreate » ne décrit plus le geste : c'est l'évolution courante de son propriétaire | P2 : **corrigé le 07/12** — question en forme fermée posée à `myia-po-2023:vllm` (dashboard `vllm` de po-2023) : la version déployée là-bas est-elle déjà celle du fork ? Oui ⇒ ligne close ; non ⇒ c'est un changement à part, à valider avec lui |
| 3 | `scripts\gpu-thermal-governor.ps1` (4 454 o) | `scripts/gpu-thermal-governor.ps1` (4 802 o) | écart = **3 lignes de commentaire** (hôte-dépendance po-2026/po-2023) | clos : le fork est la référence |
| 4 | `.claude\skills\surveillance-embeddings\SKILL.md` (11 450 o) | `.claude/skills/surveillance-embeddings/SKILL.md` (10 130 o) | **divergence 109/107 lignes** : la copie prod est la vigie historique 12 h, la copie fork est la spec du siège | P1 : garder la spec du fork, vérifier que la copie prod n'a rien d'unique, puis la remplacer par un pointeur |
| 5 | `scripts\embedding-batching-proxy.py` (11 352 o) | `scripts/embeddings/embedding-batching-proxy.py` | aucun conteneur ne le monte sur po-2026 (compose lu le 06/12) ; porté quand même, octet pour octet (sha256 `3ceb6cc83ccc`) — rien à perdre à le garder dans le foyer unique | **P1 fait 06/12** |
| 6 | `scripts\embeddings-monitor.ps1`, `embeddings-service.ps1`, `embeddings-test.ps1`, `embeddings-utils.ps1` | `scripts/embeddings/` | portés. Trois écarts volontaires, pas un de plus : défaut `QdrantApiKey` vidé (utils l.26), racine d'exécution `$SCRIPT:ExecRoot` lue de `EMBEDDINGS_ROOT` à la place des chemins `..` (utils, service ×3, monitor). Vérifié : 0 erreur d'analyse en PowerShell 5.1 et 7, `status` / `snapshot` / `qdrant` joués à blanc depuis le fork, 4 tests | **P1 fait 06/12** |
| 7 | `scripts\benchmark_embeddings.py`, `benchmark-escalated.py`, `benchmark-proxy-compare.py`, `test_qwen3_4b_qdrant.py` | `scripts/testing/embeddings/` | portés octet pour octet (aucun chemin codé en dur, clés par variable d'environnement) | **P1 fait 06/12** |
| 8 | `scripts\README.md` (11 333 o) | `scripts/embeddings/README.md` | réécrit court (ce qui diffère, comment lancer depuis le fork, pièges) ; l'original reste dans le dépôt source jusqu'à P4 | **P1 fait 06/12** |
| 9 | roo-extensions `scripts/monitoring/check-embeddings.ps1`, `embeddings-alert.ps1`, `embeddings-verdict.ps1` + 3 tests unitaires | `scripts/monitoring/embeddings-alert/` | vivent dans le harnais flotte, pas dans le dépôt embeddings | P3 : porter avec les tests, laisser un pointeur dans roo-extensions (dépôt d'un autre workspace : geste annoncé, jamais appliqué sans accord) |

**Hors périmètre (mesuré, ne migre pas)** : `.env` et `.env.bak*` (secrets ; restent hors
dépôt), `models/`, `logs/`, `outputs/`, `docker-archives/` (29,8 Go d'images), `.shared-state/`,
`ArcticInference/` (clone vendor), `embedding_requests.jsonl` (données de production).

**Inventaire complété le 06/12 (mesuré, HEAD `e1749334a678`)** — le tableau ci-dessus ne
couvrait que les scripts vivants. Reste à destinationner, lignes 10 à 13 :
`scripts/_archives/` (17 ps1) et `_archives/` (4 ps1 + 3 md) ; `docker-archives/`
(20 sauvegardes yml suivies par git) ; `Documentation/`, `MIGRATION_GUIDE.md`,
`MIGRATION_ROO_QWEN3_4B.md`, `README.md`, `CLAUDE.md`, `.claude/skills/` ; `models/config.json`
et les fichiers de tokenizer. Les archives iraient sous `myia_vllm/archives/embeddings/`,
après passage du balayage de secrets.

**Secret trouvé pendant l'inventaire (06/12).** Une clé Qdrant (empreinte
`822964295691`) est en clair dans quatre fichiers suivis du dépôt source :
`scripts/embeddings-utils.ps1:26`, `scripts/_archives/check-qdrant-production.ps1:11`,
`scripts/_archives/consolidated-setup.ps1:17` et neuf lignes d'une note de
`Documentation/`. Dépôt privé. **Valeur morte** : 401 sur les deux routes, alors que la clé en
service (empreinte `2f8fb08673e9`) rend 200 — et elle n'est dans aucun fichier suivi des
dépôts `Embeddings`, `vllm`, `roo-extensions`. La copie dans le fork ne la porte pas ; toute
archive copiée doit être nettoyée avant.

**Le Qdrant local de po-2026 (mesuré le 07/12, pendant le diff de la ligne 1).** La source porte un
second service, `qdrant-local` (`qdrant/qdrant:latest`, port 6333, volume `qdrant_storage`) ; le
profil du fork ne le porte pas. Ce n'est pas un vestige jamais servi : le conteneur `qdrant_local`
existe sur po-2026, créé il y a trois mois, **arrêté (code 143) depuis douze jours**, et son volume
`embeddings_qdrant_storage` pèse **1,394 Go** (`docker system df -v`, 07/12 16:1xZ). Ni son contenu
ni ses consommateurs ne sont identifiés. Décisions prises : **rien n'est porté** (le profil du fork
démarrera le serveur seul) et **rien n'est supprimé**. Point ouvert, à trancher avec le secours à
froid : si le secours repart depuis le profil du fork, il n'a pas de Qdrant local ; s'il repart
depuis le compose du dépôt d'exécution, il l'a.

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
