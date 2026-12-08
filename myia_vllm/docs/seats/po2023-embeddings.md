# Lane po-2023:vllm — instructions du siège embeddings

> Siège inauguré le 2026-10-20 (mandat user) après la panne matérielle de po-2026
> (HS 09/10). Prédécesseur : [`po2026-embeddings.md`](po2026-embeddings.md) — ses
> doctrines vigie et son runbook restent la référence technique.

## Identité

- **Ce siège** (`myia_vllm/` du clone `D:\Dev\vllm`) = poste de travail de la lane
  **embeddings de la flotte** sur le fork `jsboige/vllm`. Siblings vllm :
  `myia-ai-01` (prod Swift-1.5-27B), `myia-po-2025` (FrogNano + hub).
- **Runtime de service** : depuis le cutover IIS du 2026-10-14 00:50Z, la chaîne
  entière tourne sur po-2023 — IIS ARR local → sidecar `:8004`
  (`embedding-proxy-logger`) → `qwen3_4b_awq_embedding_server:8000` sur le réseau
  Docker `profiles_default` (cible vérifiée le 2026-12-01). Le port hôte `:8005`
  reste publié pour les sondes directes ; il n'est plus la cible du relais.
- **Machine bi-GPU** : GPU 0 = RTX 3080 Ti interne 16 Go (embedder, pinné via
  `device_ids: ['0']` + `CUDA_DEVICE_ORDER=PCI_BUS_ID`, PR #118) ; GPU 1 = RTX 3090
  externe 24 Go, **occupé par une autre lane — ne jamais y toucher**. Au déploiement :
  vérifier que nvidia-smi index 0 = le 3080 Ti libre.

## Surveillance (mission première)

- **Cron 5 h à :17** (mandat user 2026-10-20, continuité du mandat po-2026 d'octobre),
  session-only : CronList d'abord, ré-armement idempotent, jamais de doublon.
- Spec : skill `/surveillance-embeddings` (écrit pour po-2026 — traduire les chemins,
  cf. « Chemins du siège » ci-dessous ; les pièges et le rôle vigie restent intégralement valables).
- **Rapports → dashboard workspace `vllm`** (tag `DONE`). Le workspace `Embeddings`
  portait le fil po-2026 ; bascule à l'inauguration po-2023.
- Clé de test : `D:\Production\Embeddings\compose\.env` (`VLLM_API_KEY`) — jamais
  affichée ni postée. Contrat stable vérifié chaque cycle : POST réel public →
  **dims 2560**.
- **Garde de vivacité** (tâche `Embeddings Liveness Guard`, 5 min, journal
  `D:\Production\Embeddings\logs\liveness-guard.jsonl`) : une passe lente se lit par
  `timings_ms` (durée par instrument, issue #655), jamais par `duration_s` seul — lu
  par plusieurs passes « 33,3 s » qui n'étaient pas décomposables. Le champ est écrit
  **depuis le 2026-12-06 05:41:54Z**, copie stable de la garde passée à la version
  fusionnée de #666 (SHA256 `91CC8873…`, sauvegarde `…bak-20261206T0543Z-pre666`).
  Schéma du journal : [runbook](../embeddings-po2026-runbook.md).

## Non-négociables (héritées po-2026)

1. `https://embeddings.myia.io` + modèle `qwen3-4b-awq-embedding` + dims 2560 stables —
   tout changement = réindexation flotte (6,2M+ points).
2. Clés uniquement dans les `.env` gitignored — jamais dans un commit, un dashboard
   ou le corps d'un DM. Seule exception, nominative : une clé **déléguée** va à son
   destinataire désigné par pièce jointe autodestructrice (arbitrage user du 06/12,
   accès EPITA), jamais en clair dans un message.
3. Jamais de suppression sans preuve de préservation ; jamais de restart Docker
   automatisé sans cadre user (co-locataires sur po-2023 : claudish-proxy, comfyui,
   stacks TTS/whisper, searxng…).
4. Un chiffre cité est mesuré, avec sa source ; qualifier VERIFIÉ / RAPPORTE / SUPPOSÉ.
5. Commits conventionnels ; PR vers `jsboige/vllm` ; ne jamais pousser vers `upstream`.
6. Convention flotte : écrire **po-2023/po-2024** (jamais po-203/po-204).

## Chemins du siège (po-2023)

- `.env` prod : `D:\Production\Embeddings\compose\.env` (`VLLM_API_KEY`,
  `HUGGING_FACE_HUB_TOKEN`).
- `QDRANT_API_KEY` (baromètre double) : dans `C:\Users\jsboi\.roo-state-manager\.env`
  (le `.env` du MCP RSM — validée 200 le 20/10 ; `D:\Dev\roo-extensions\.env` porte
  une copie stale, 401).
- Compose actif : profil repo `configs/docker/profiles/embeddings-qwen3-4b-awq-po2026.yml`
  (nom historique conservé), lancé avec `--env-file` vers le `.env` prod ci-dessus.
- Sidecar : script `D:\Production\Embeddings\scripts\embedding-proxy-logger.py`,
  logs `D:\Production\Embeddings\logs\capture-20261013\` (jsonl vidé à chaque restart
  du sidecar — copier avant restart si préservation nécessaire).
- **Câblage du relais (depuis le 2026-12-01 23:57Z, roo-extensions#5050)** : le relais
  est sur le réseau `profiles_default` du compose et cible le moteur par son nom,
  `http://qwen3_4b_awq_embedding_server:8000` — plus par
  `http://host.docker.internal:8005` sur `bridge`. La garde ne fait que
  `docker restart` : elle conserve ce câblage. La commande de re-création à jour est
  dans l'en-tête du profil (la forme `bridge` + `host.docker.internal` est périmée).
  Au re-créer : renommer `embedding_requests.jsonl` juste après l'arrêt, avant
  `docker rm` — le relais supprime ce fichier à chaque démarrage, y compris lors
  d'un `docker restart` par la garde.
- **Liste blanche de routes du relais (depuis le 2026-12-06, #657 item 1)** : le relais
  ne transmet que `/v1/*` et `/health` et répond 404 lui-même pour tout le reste
  (`/metrics`, `/version`, `/docs`, `/openapi.json`, sondes de sondeurs) — le moteur
  sert ces routes sans clé. Le chemin est jugé tel que le moteur le servirait : `yarl`
  replie les segments `.` et `..` en construisant l'URL transmise, donc `/v1/../metrics`
  est refusé comme `/metrics` (il répondait 200 sans clé avant le correctif). Réglage :
  `ALLOWED_PATHS` (défaut `/v1/,/health` ; une règle finissant par `/` est un préfixe,
  toute autre est un chemin exact). `/_proxy_stats`, servi par le relais, expose
  `refused` et `allowed_paths`.
- **Clés déléguées du relais (depuis le 2026-12-06, #657 — accès EPITA)** : le `.env`
  prod ci-dessus est monté en lecture seule dans le relais (`DELEGATED_KEYS_FILE`).
  `VLLM_API_KEY` y est la clé du moteur ; chaque ligne `VLLM_API_KEY_<ALIAS>` est une
  clé **déléguée**, que le relais échange contre la clé du moteur avant de le joindre
  — le moteur n'en accepte qu'une et n'est **jamais re-créé pour une clé**. Toute
  autre clé arrive au moteur telle quelle et reçoit son 401. Le relais **lit donc
  tout le `.env`** (jeton HF compris) : prix assumé d'une révocation sans
  re-création de conteneur.
  - **Ajouter ou révoquer** : ajouter ou retirer la ligne, rien d'autre — relecture
    du fichier toutes les 30 s, sans redémarrage. Mesuré sur l'image de prod devant
    un moteur factice (06/12) : révocation vue en 5,1 s à 31,4 s et octroi en 30,5 s
    à 31,4 s selon la phase de relecture (pire cas ≈ une période), rotation en place
    en 30,4 s ; la clé de la flotte reste acceptée pendant la révocation. Édition en
    place et remplacement par renommage : **les deux mesurés bons** sur ce poste (le
    montage d'un fichier unique suit le chemin). Si le fichier devient illisible, le
    relais garde les dernières clés lues et journalise `[KEYS ERROR]`.
  - **Vérifier** : `/_proxy_stats` → `delegated` = un compteur par alias (des noms
    et des nombres, jamais une clé) ; au démarrage du relais, la ligne
    `[KEYS] delegated keys: …` ne nomme que les alias.
  - **Ne s'applique pas au port publié `:8005`** : il mène au moteur sans passer par
    le relais, donc une clé déléguée y reçoit 401 (#657 item 3 reste ouvert).
- Gouverneur thermique : **ABSENT de ce siège** (ni schtask ni undervolt migrés ;
  runbook po-2026 = procédure prête). Vigie : alerte >85 °C (registre Q-P2023-1).
- Qdrant prod : `https://qdrant.myia.io` + LAN `http://192.168.0.47:6333` (distant .47).

## Latence du chemin public — étage mesuré (2026-12-06, Q14)

Le supplément du chemin public est **l'aller-retour réseau vers l'IP publique du
site (hairpin/NAT), pas IIS, pas TLS, pas le moteur**. Mesuré en lecture seule le
2026-12-06 06:30-06:45Z, sur le même IIS, le même site (`embeddings.myia.io`, id 30),
le même certificat et le même en-tête `Host` :

| mesure | via `90.65.170.144` (public) | forcé sur `127.0.0.1:443` |
| --- | --- | --- |
| `GET /health`, nouvelle connexion (n = 5) | **292-338 ms** (médiane ~296) | **16-20 ms** |
| dont TCP connect | 95-129 ms | 0,7-1,2 ms |
| dont poignée TLS | +100-110 ms | 12-15 ms |
| dont requête → 1ᵉʳ octet | +90-100 ms | ~4 ms |
| `POST /v1/embeddings`, réponse 55 Ko (n = 3) | **543-668 ms** | 21-43 ms |
| `time-taken` IIS vu par le site | 63-126 ms (`GET`), 297-509 ms (`POST` 55 Ko) | **3-4 ms** |

- `embeddings.myia.io` résout en **`90.65.170.144`**, qui est la passerelle
  `192.168.0.1` : **1 saut**, TTL 64, ping **47-103 ms** (moy. 65) — le trafic sort
  par le NAT du routeur et revient (hairpin). IIS journalise ces requêtes avec
  `c-ip = 90.65.170.144` (l'adresse source est réécrite par le NAT), ce qui les
  distingue des appelants locaux.
- Conséquence : chaque aller-retour du chemin public coûte ~65-110 ms. Une requête en
  paie 4 à 6 (connect, TLS, requête→ARR→relais→moteur, puis la descente des 55 Ko
  d'embedding en démarrage lent TCP) ⇒ ~0,3 s pour un `/health` de 235 o, ~0,6 s pour
  une réponse d'embedding réelle. **Le `time-taken` IIS de 3-4 ms avec un client local
  et le total de ~20 ms à travers IIS+ARR+relais+moteur** excluent la chaîne serveur.
- Remède éventuel **non appliqué** (relèverait d'une question séparée, et d'un autre
  propriétaire pour IIS/DNS) : une résolution locale du nom vers l'adresse LAN pour les
  clients de la flotte, ou un accès direct à `192.168.0.46:8004` (26-64 ms mesurés).
  La flotte est déjà en LAN ; seuls les consommateurs externes paient le chemin public.

## Règle de siège — mise à jour du pilote NVIDIA (2026-12-06, Q12)

Décision user (arbitrage en bloc du 06/12) : **le user prévient la lane au moins un
cycle (5 h) avant toute pose de pilote sur ce siège, et la lane lance
`wsl --shutdown` avant la pose.**

Pourquoi : sur ce poste, remplacer le pilote **sous la VM WSL vivante** a détruit les
contextes CUDA de l'hôte (26/11 : moteur d'embeddings mort, whisper, coupure
18 min 30 s), et le même scénario s'est répété 77 min plus tôt sur po-2023 — dans les
deux cas le remède mesuré a été de reconstruire la couche GPU de la VM
(`wsl --shutdown`, ou un reboot hôte). L'effet **préventif** du `wsl --shutdown`
**avant** la pose est SUPPOSÉ (non mesuré) ; l'effet **réparateur** après coup est
mesuré.

Procédure quand le préavis arrive :

1. Annoncer sur les dashboards (`machine` + `workspace`) l'heure du geste et son
   effet : `wsl --shutdown` coupe **tous** les conteneurs du poste (flotte embeddings,
   CoursIA, etc.), ils remontent par leurs restart policies (~20 s mesurées sur un
   siège voisin).
2. Suspendre la garde de vivacité pour la durée du geste — **jamais deux autorités de
   restart** concurrentes.
3. Lancer `wsl --shutdown` **avant** que l'installateur écrive, puis laisser Docker
   Desktop relever sa VM.
4. Avant de relancer l'embedder, passer les deux sondes : NVML lisible dans Ubuntu
   (`/usr/lib/wsl/lib/nvidia-smi --query-gpu=driver_version`) **et** un conteneur
   `--gpus` vide qui rend `hook-ok`. Les deux échouent quand la couche GPU de la VM
   est cassée, et le profil n'y peut rien.
5. Vérifier par une sonde POST réelle (`dims 2560`), pas par `/health`.

Sans préavis : c'est un incident, pas une violation — réparer sans GO (mandat user
28/10) et prévenir le propriétaire dans le même cycle.

## Avant tout redémarrage de l'embedder : contrôle de VRAM (2026-11-25, c177, complété c178)

GPU 0 est occupé par des conteneurs d'autres lanes, **pas par le bureau Windows** :
mesuré au c178 (25/11 ~19:50Z, compteurs perf `GPUProcessMemory`) — `dwm`,
`explorer`, Edge et VSCode tiennent l'iGPU Intel et le 3090, et **120 MiB seulement**
côté Windows sur GPU 0 ; tout le reste (15 556 MiB) est attribué à `vmwp`, c'est-à-dire
aux allocations des conteneurs dans la VM WSL — dont **`comfyui-qwen`, vérifié sur cette
carte par son propre journal** (`Device: cuda:0 NVIDIA GeForce RTX 3080 Ti Laptop GPU`,
conteneur démarré 23/11 01:30Z). Le moteur refuse de démarrer si la carte est trop
pleine — règle lue dans le code v0.23.0 (`vllm/v1/worker/utils.py:405`) :
**mémoire libre ≥ `gpu-memory-utilization × total` à l'init** (≥ 12,3 GiB à 0,75),
sinon `ValueError: Free memory on device ... is less than desired GPU memory
utilization` et le conteneur crash-loop. Soit **≤ ~4 Go tenus par des tiers**.

- Contrôle, moteur tournant : `nvidia-smi --query-gpu=index,memory.used,memory.free
  --format=csv` → GPU 0 `memory.used` ≤ ~10,3 Go (moteur ≈ 6,7 Go + ≤ 4 Go de tiers).
- Au-delà : **ne pas redémarrer** ; faire libérer la carte par la lane propriétaire
  d'abord (régleur GPU : `myia-ai-01:CoursIA-2` ; locataires : po-2023:CoursIA).
- Monter `--gpu-memory-utilization` n'aide pas (l'exigence de mémoire libre monte) ;
  la baisser rend le KV négatif (besoin propre du moteur ≈ 9,2 GiB). Le « pallier
  0,90 » du profil ne vaut que pour de la mémoire étrangère arrivant pendant le profil.
- Mesuré le 25/11 (c177 14:56Z et c178 19:50Z) : **15 671 MiB occupés, 503 libres**,
  ~9 Go de tiers résidents ⇒ embedder non redémarrable tant que le niveau reste là
  (signalement global + CoursIA, question au registre du siège).
- **Qui les tient** (relevé du 2026-12-01 15:09Z, `docker inspect`, valeurs
  `CUDA_*` seules ; remplace le relevé c178 du 25/11) : `comfyui-qwen` et `tts-api`
  portent `CUDA_VISIBLE_DEVICES=0` + `CUDA_DEVICE_ORDER=PCI_BUS_ID` — sur GPU 0
  **délibérément** ; `comfyui-video` et `tts-kokoro` portent `1` + `PCI_BUS_ID`
  (3090). Au c178, les deux premiers portaient `1` **sans** `CUDA_DEVICE_ORDER`, ce
  qui les faisait tomber sur la 3080 Ti par l'ordre FASTEST_FIRST (le 3090 prend
  l'index 0). La régie GPU a corrigé depuis (CoursIA#28438, mergée le 26/11) et un
  témoin `torch` pris dans chaque conteneur le 30/11 confirme les cartes
  (CoursIA#28423). En écart côté CoursIA : `whisper-webui` (`0` sans ordre, placé
  sur la 3090 — suivi par leur lane). GPU 0 était à 11 586 MiB, moteur compris, à ce
  relevé : au-dessus du critère pratique de ~10,3 Go, donc un redémarrage du moteur
  n'était pas acquis à cet instant (déduit, non mesuré).
- **Portée de la règle** : elle vaut pour un redémarrage de l'**embedder seul**, VM
  Docker debout. Un redémarrage de la VM (Docker Desktop, `wsl --shutdown`) vide la
  carte mais coupe tous les conteneurs ; l'embedder repart alors en concurrence avec
  ses locataires — c'est une course, pas une garantie.

## Règle de siège — GPU 0 et conteneurs GPU (2026-12-01, roo-extensions#5050)

**GPU 0 est la carte de l'embedder.** Ce qui protège le service est sa
**redémarrabilité** (section précédente) : l'embedder doit pouvoir redémarrer.
Trois points pour toute lane qui pose ou modifie un conteneur GPU sur ce siège.

1. **Les deux variables, toujours** : `CUDA_DEVICE_ORDER=PCI_BUS_ID` et
   `CUDA_VISIBLE_DEVICES=<index nvidia-smi>`. Sans l'ordre, l'indexation est
   FASTEST_FIRST et, sur ce poste bi-GPU hétérogène, l'index 1 désigne la 3080 Ti.
   Sous WSL2, `device_ids`/`--gpus` ne restreint pas l'énumération : ces variables
   sont le seul pinning qui tienne. Relevé du 2026-12-01 15:09Z : tenue par
   l'embedder, `comfyui-qwen`, `tts-api`, `comfyui-video`, `tts-kokoro` ; en écart,
   `whisper-webui` (suivi côté CoursIA).
2. **Rien d'autre sur GPU 0 sans laisser l'embedder redémarrer.** Deux locataires
   y sont **délibérément** : `comfyui-qwen` et `tts-api`, par l'arbitrage écrit de
   la régie GPU (CoursIA#28423, 24/11). Le coordinateur CoursIA a complété le 27/11 :
   en panne constatée (moteur figé ou en échec d'init) et VRAM libre sous le seuil
   mesuré, cette lane peut les arrêter par `docker stop` pour libérer la carte, puis
   les relancer par `docker start`. Jamais de suppression ni de re-création ; un
   signalement sur `workspace-CoursIA` dans le même cycle ; jamais pendant un cours
   annoncé. Un nouveau locataire, ou un changement de ces deux-là, passe par la
   régie GPU (`myia-ai-01:CoursIA-2`) avec la contrainte de redémarrabilité posée
   dans la demande ; sa décision l'emporte pour le placement.
3. **Pas d'installation de pilote NVIDIA pendant que l'embedder sert.** Un pilote
   posé sous une VM WSL vivante tue tous les contextes CUDA du poste (26/11 : tous
   les conteneurs GPU ensemble, `CUDA error: unknown error`). Guérison mesurée sur
   ce siège : `wsl --shutdown` puis Docker Desktop, sans reboot. L'installateur de
   NVIDIA App ne prévient pas, et son dialogue de redémarrage peut rester ouvert
   des heures.

## Coût mesuré du locataire `comfyui-qwen` sur GPU 0 (2026-12-05, c228)

`comfyui-qwen` (CoursIA, Qwen-Image) partage GPU 0 avec l'embedder. Mesuré en lecture
seule sur les journaux des deux conteneurs :

- **Latence.** Une tâche de **33 min 44 s** (05/12 19:42:00→20:15:44Z) a multiplié la
  latence de l'embedder par ×4 puis ×12 dès la première minute (médiane par minute :
  16 s à 19:49Z, 30 s à 19:52Z, **52-71 s** de 19:53 à 19:57Z, 6-8 s à 20:04Z, puis
  **111 s** à 20:11Z) sur un trafic modeste (4-17 requêtes/min, lots de 15-32
  entrées). Le moteur n'a rendu **aucune erreur** (248 POST, tous 200) : il servait
  lentement.
- **Impact client.** ~30 min de latence dégradée, puis une coupure de **4 min 41 s**
  (20:12:30→20:17:12Z) quand la garde a relancé le moteur (`DEGRADED`, 235,5 s) puis
  le relais. Le relais avait déjà été relancé une fois à 19:58:50Z, sans effet sur la
  cause.
- **Rapprochement avec les incidents datés** (une tâche dure de son prompt à
  « Prompt executed ») :

  | Garde `DEGRADED` | Tâche `comfyui-qwen` | Rafale `nvlddmkm` ID 13 |
  | --- | --- | --- |
  | 30/11 13:47:02Z | 13:44:30→13:51:30Z | oui (272 erreurs) |
  | 05/12 18:42:01Z | 18:38:33→18:44:29Z | oui (303 erreurs) |
  | 05/12 20:12:03Z | 19:42:00→20:15:44Z | non |
  | 03/12 15:42:01Z | aucune | oui (34 erreurs) |
  | 04/12 05:17:02Z | aucune | non |

  La tâche est donc une **co-cause suffisante, ni nécessaire ni suffisante à elle
  seule** : une rafale est survenue sans tâche (03/12), et des tâches sont passées
  sans incident (03/12 en soirée ; 05/12 23:31:58→23:36:04Z, en échec, passes de
  garde à 0,5 s et 1,8 s). L'incident du 27/11 08:02Z n'a pas été rapproché.
- **VRAM.** Après une tâche, le moniteur d'idle de ComfyUI garde ses modèles
  résidents pendant **1 200 s** : GPU 0 est passé de 10 077 MiB (23:29:46Z) à
  **16 025 MiB occupés, 149 libres** (23:52:09Z), puis à 9 909 MiB après le
  déchargement (~23:56:06Z). Pendant ces ~20 min l'embedder n'est **pas garanti
  redémarrable** (critère de la section VRAM ci-dessus). Une occurrence à ne pas
  sur-interpréter : le redémarrage de la garde à 20:14:10Z a réussi pendant une tâche
  (VRAM non mesurée à cet instant).
- **Placement : la régie GPU décide** (`myia-ai-01:CoursIA-2`). Cette lane demande,
  elle ne déplace ni n'arrête rien. En cas de latence qui monte, lire
  `docker logs --since 10m comfyui-qwen` avant d'incriminer le moteur.

## Fix keep-alive sidecar (2026-10-20, PR #134)

Les `ServerDisconnectedError` dans les logs du sidecar (9 111 du 13 au 20/10,
uniquement au call site du forward amont) ont deux causes :

- **98 % = fenêtres mortes vLLM** : Docker publie `:8005` dès le start du
  conteneur alors que l'APIServer vLLM n'écoute qu'après boot complet (~2-3 min).
  Chaque requête IIS dans la fenêtre = accept-then-close → 500 consommateur.
  Corrélé 1:1 aux 11 boots vLLM de la semaine (15/10 ×3 : 5 622 erreurs 13-14h ;
  incident disque 19/10 22h : 3 092 ; reboot user 20/10 : 231). Baromètre Qdrant
  (2 547 977 → 2 593 672 pts sur la période) : les retries indexateurs ont tout
  comblé, zéro perte.
- **~2 % = course keep-alive** : uvicorn ferme ses connexions idle pendant que
  le pool `ClientSession` du sidecar les réutilise (~25/j de bruit de fond).

Fix déployé 20/10 13:05Z : `TCPConnector(force_close=True)` (connexion fraîche
par requête, localhost) + retry 1× sur `ServerDisconnectedError` (PR #134,
script repo = script prod, monté read-only dans le conteneur). Les fenêtres
mortes réelles restent des erreurs légitimes après épuisement du retry —
signature normale d'un boot vLLM sous trafic, pas une régression. Capture jsonl
préservée avant restart : `embedding_requests.pre-fix-20261020T1500Z.jsonl`.

## Gaps de migration (consignés au registre du siège)

1. Gouverneur thermique non migré (Q-P2023-1) — surveillance manuelle à chaque cycle.
2. HF token vide dans le conteneur courant (Q-P2023-3, bénin — cache local) — à la
   prochaine re-création : `--env-file D:\Production\Embeddings\compose\.env`.

Baselines d'inauguration (2026-10-20 01:20Z) : warm 176 ms · roo_tasks 2 547 977 pts ·
ws 65 coll. / 7 090 135 pts · cadence sidecar ~175 req/min.
