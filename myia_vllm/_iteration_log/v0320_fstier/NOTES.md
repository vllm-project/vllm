# Éval tier fs NVMe (TieringOffloadingSpec) — fenêtre 2026-10-20 (GO user « tu peux lancer l'éval fs? »)

Suite de `v0320_nvfp4_tier32/NOTES.md` §« Découverte mécanique ». Objectif :
prouver le **tier secondaire filesystem** (NVMe WSL ext4) — capacité ~centaines
de Go, **survit aux restarts** (le tmpfs CPU meurt avec le conteneur), replay
staged GPU ↔ CPU ↔ fs. C'est le levier « Redis bien calibré » (mandat user
19/10) qui reste avant le mur Minimax (~23/10).

## Configuration de la fenêtre (profil d'éval dédié, prod jamais touchée)

`medium-swift15-27b-fstier.yml` = copie du profil prod, 3 deltas :
- `--kv-offloading-size 8` GiB (CPU primaire volontairement petit → spill fs rapide)
- `--kv-transfer-config` : `spec_name=TieringOffloadingSpec`, `secondary_tiers=[{type:fs, root_dir:/kv-tier-fs}]`
- bind `${KV_FS_TIER_PATH}` (WSL ext4 `/home/user/vllm/.kv-tier-fs`) → `/kv-tier-fs`,
  long syntax `create_host_path: false` (fail-loud, anti-phantom-mount)

Harnais : `fs_tier_test.py` (seed gold 17K + 26 fillers uniques ~19K → 490K tok ;
replay gold exact ; metrics offload).

## Pré-window (2026-10-20 ~09:50-10:00Z)

- Marge commit hôte **86,2 % (52,9 GB libres)** — au-dessus du seuil 85 % mais
  marge absolue large (l'incident 24/09 était à 8,6 GB) ; arbitrage : GO avec
  **critères d'abandon commit > 92 % ou disque WSL < 40 GB**.
- `drop_caches` WSL root : buff/cache 76 → 44 GB, free interne 19 → 49 GB ;
  commit hôte quasi inchangé (86,1 %) → le commit vmmemWSL n'est PAS du page
  cache réclamable (tmpfs tier 34 GB + couches Docker + kernel).
- Pièges vécus : `wsl.exe` depuis Git Bash **mange les chemins POSIX** (mkdir a
  créé `/mnt/d/vllm/C:/Program Files/…` — nettoyé au rmdir chaîne vide) →
  TOUJOURS `MSYS_NO_PATHCONV=1` ; `/home/user/vllm` appartient à root →
  création du répertoire en `-u root` + chmod 777.
- ⚠ Tier fs **sans éviction ni plafond** (vérifié in-code) — fenêtre bornée ;
  purgeur externe = prérequis production.

## Mécanique vérifiée au source DANS l'image (avant le verdict)

- **Le lookup du tier fs est une simple existence de fichier** :
  `FsAsyncLookupManager.batch_lookup` → `os.path.exists(FileMapper.get_file_name(k))`
  (C extension `batch_lookup_C`/faccessat si dispo, GIL relâché). ⇒ **aucun index
  en mémoire requis** ⇒ la survie au restart est structurellement possible.
- **Noms de fichiers content-addressed** : `NONE_HASH` (graine du chain-hash) a une
  graine par défaut FIXE, donc « identical token content produces identical block
  filenames across instances ». ⚠ Nuance lue au source : la graine aléatoire
  s'applique aux algo de hash **non cryptographiques** — nous sommes en
  `--prefix-caching-hash-algo sha256` ⇒ graine fixe ⇒ **noms stables entre
  restarts** (et entre instances). C'est la condition qui rend le test de survie
  valide.
- Écritures idempotentes : `_store_block` **saute** si le fichier existe déjà ;
  écrit dans un temp puis `os.replace` (atomique).
- **`_load_block` supprime le fichier sur lecture courte** (confirme le danger
  documenté : pas d'éviction, mais des suppressions sur erreur) — et
  `kv_load_failure_policy='fail'` (vu dans le dump non-default args) ⇒ un load
  raté fait **échouer la requête**, il ne recompute pas.
- Pas d'`eviction_policy` posée au tier primaire dans cette fenêtre (défaut).
- **Layout disque observé** (utile pour le futur pruneur) :
  `<root>/<modèle>_<hash>_r<rang TP>/<3 hex>/<bloc>` — ex.
  `/kv-tier-fs/ukisai_Swift-1.5-Qwen3.8-27b-W4A16-AWQ_d0d49213ab3a/…_r0/943/…`,
  fichiers de **26 247 168 B** (≈ 25 MB, ~900 tokens/bloc, nvfp4 packé ≈ 22,6 KB/token).
  Un pruneur itère donc `*_r*/**/` par mtime/budget ; le répertoire racine reste.

## Déroulé + mesures

- **Boot éval** : 09:56:30→10:07:45Z (**11 min 15 s** — config d'offload changée ⇒ cache
  de compile partiellement invalidé), poids 23,9 s, **KV GPU identique à la prod :
  750 747 tokens**, `Creating offloading spec with name: TieringOffloadingSpec` sur les
  **2 workers TP**, namespace créé : `/kv-tier-fs/ukisai_Swift-1.5-Qwen3.8-27b-W4A16-AWQ_d0d49213ab3a`.
- **Seed** (gold 17,4K + 26 fillers uniques ~19K, 10:07:57→10:13:06Z) : gold correct en
  11,0 s ; 279 s de fillers.
- **★ Le spill CPU→fs est massif et rapide** : `du` fs = **14 GB / 540 fichiers** de
  26 247 168 B (blocs ~25 MB), `tiering_write_bytes{tier=1:fs}` = 26,3 GB en 192,7 s
  (≈ 136 MB/s effectif, écritures + promotions mêlées) ; store GPU→CPU = 14,13 GB en
  7,06 s (**2,0 GB/s**).
- **★ Lecture fs = 2,1 GB/s** : `tiering_read_bytes{tier=1:fs}` 210 MB en **0,100 s**
  (première lecture, 10:13:20Z, 8 chunk-hits).
- **Piège d'interprétation vécu (à retenir)** : les 3 replays « live » (1,26 / 0,82 /
  0,73 s) étaient servis par le **cache GPU**, PAS par le tier — `prompt_tokens_cached_by_source{device}`
  = +17 424 à chaque fois (cumul 69 696 = 4 replays), `host` = 0, `disk` = 0. Cause :
  les replays intercalés **rafraîchissent la position LRU du gold** ; 912K tokens de
  fillers n'évinc(ai)ent que les plus vieux fillers. **Le seul instrument qui tranche
  est `prompt_tokens_cached_by_source`** (device/host/disk) — `kv_offload_total_bytes{CPU_to_GPU}`
  reste à 0 tant que rien ne vient du tier, et un replay rapide ne prouve RIEN à lui seul.
- **★ TEST DE SURVIE (le test qui compte)** : `docker restart` du moteur à 10:19:51Z
  (GPU vidé, **tmpfs CPU vidé**, fs intact : 24 GB / 980 fichiers) → health 200 à
  10:24:25Z (boot 4,5 min) → replay du gold identique :

| Mesure (delta post-restart) | Valeur |
|---|---|
| latence replay | **1,41 s** (vs ~11 s prefill froid = **~8×**) |
| réponse | code `FS-TIER-90210` correct (HIT) |
| **`prompt_tokens_cached_by_source{disk}`** | **+17 088 / 17 424** (le reste = queue recalculée) |
| `prompt_tokens_cached_by_source{device}` / `{host}` | **0 / 0** |
| `tiering_chunk_hits{tier=1:fs}` | **15 / 15 requêtes** |
| `tiering_read_bytes{tier=1:fs}` | **+393,7 MB** (fs → primaire) |
| `kv_offload_load_bytes` / `total_bytes{CPU_to_GPU}` | **+393,4 MB** (primaire → GPU) |
| `store_bytes` | +104,7 MB (queue recomputée puis restockée) |
| `External prefix cache hit rate` (log) | 0,0 % → **97,9 %** (17 088/17 424 = 98,06 %) |
| `lookup_async_delay` fs | somme +0 s (résolutions < 5 ms) |

⇒ **Le tier fs survit au restart du moteur et sert des réponses correctes ~8× plus vite
qu'un prefill froid.** C'est sa valeur propre (le tmpfs, lui, meurt avec le conteneur).
Chemin complet exercé : lookup par existence de fichier → promotion fs→primaire (393,7 MB)
→ load primaire→GPU (393,4 MB).

## Verdict

**FENÊTRE VALIDÉE (2026-10-20 ~10:25Z)** — la mécanique multi-tier demandée par le user
est prouvée de bout en bout sur ce host :

1. **Spill CPU→fs** : oui, automatique dès que la primaire (8 GiB ici) déborde — 24 GB
   écrits, 980 blocs, sans erreur.
2. **Replay depuis fs** : oui, 2,1 GB/s en lecture, promotions tracées par tier.
3. **Survie au restart** : **oui — c'est la découverte clé** (le lookup est une simple
   existence de fichier sur des noms content-addressed à graine fixe ; aucun index
   persistant nécessaire).

**Ce qui n'est PAS encore tranché (avant toute adoption prod)** :
- **Pruneur obligatoire** : le tier fs n'a ni éviction ni plafond (vérifié in-code) —
  24 GB en une fenêtre de 30 min de trafic synthétique ; laissé libre il remplit le
  disque. Un pruneur externe (âge/budget) est un prérequis, et la sémantique d'une
  suppression sous moteur vivant (miss propre vs erreur ENOENT) reste à tester.
- **Coût en régime réel** : cette fenêtre mesure la mécanique, pas le gain — la question
  « le tier fs remplace-t-il le tier RAM 32 GiB, ou le complète-t-il ? » se tranche sur
  du trafic réel (le RAM tier coûte du commit hôte, le fs coûte du disque).
- **Interaction avec les stalls de fetch** (cascade 09:02→09:47Z, hors fenêtre) : à
  instruire séparément — hypothèse actuelle : pages du tmpfs poussées dans le swap
  WSL sous pression de commit hôte (swap mesuré à 9,5 GiB ; teardown = −44 GB de commit).
  Le tier fs, explicitement disque, est immunisé contre ce mode de défaillance — piste.

**Teardown** : profil d'éval `down` à 10:26Z, prod `up -d` (profil prod inchangé),
blocs fs nettoyés (dir conservé). Le profil d'éval reste dans le dépôt pour rejouer.

## Pruneur externe (2026-10-21, PR #137 + #138) — le prérequis d'adoption est écrit

`myia_vllm/scripts/monitoring/fstier_pruner.py` (+ wrapper `fstier_prune.ps1` qui
l'exécute dans WSL — l'énumération 9p depuis Windows est lente et le mangling de
chemin Git Bash s'est encore reproduit au premier essai, `MSYS_NO_PATHCONV=1`).

- **Dry-run par défaut**, `--apply` requis pour supprimer ; états écrits
  atomiquement dans `myia_vllm/logs/fstier_state.json` (gitignored, lisible des
  deux côtés) ; ne supprime que `<root>/*_r<rang>/<hex>/<bloc>` ; **jamais un bloc
  de moins de 30 min** (fraîchement écrit = peut être en cours de promotion,
  `kv_load_failure_policy='fail'`).
- **Politique de plafond corrigée le 21/10 après mesure de la chaîne physique**
  (clé registre `Lxss`) : le VHDX Ubuntu qui porte le tier est
  `C:\Users\MYIA\AppData\Local\wsl\{35b80e90-…}\ext4.vhdx` (850 GB) — **sur C:**,
  pas sur D: (le plancher « 12 % de D: » du 20/10 visait le mauvais volume et
  donnait un plafond de 0). Deux leviers explicites : **plancher absolu de 40 GiB
  sur le système invité** (il héberge le cache HF) + **réserve de 12 % sur les
  volumes hôtes gardés** (`/mnt/c`). Mesure du jour : invité 140,6 GiB libres,
  C: 826 GiB libres ⇒ **plafond 48 GiB**, la cible nominale.
- Reste à valider en fenêtre réelle : **la sémantique d'une suppression sous
  moteur vivant** (miss propre vs ENOENT sur le chemin lookup→load).
## Fenêtre prod 2026-10-21 19:15Z — ADOPTÉE en prod de fait + pruner ARMÉ (PR #142)

Suite de `../fstier_window_20261021/RUNBOOK.md`. Geste : down prod (RAM 32) → up
`medium-swift15-27b-fstier.yml` (RAM 8 + fs 48). Boot 4,5 min (compile-cache
valide). Indispo réelle ~5 min, puis **2ᵉ indispo 19:26→~19:39Z** : watchdog
WEDGE 2/2 pendant la ruée de re-prefill post-fenêtre (3 req, prefill 20 048 tok/s,
KV 33 % — **famine documentée, pas une panne** ; le moteur travaillait). Amélioration
candidate (non faite) : porte WEDGE sur « gros prefill en vol » (prompt throughput
élevé) avant de redémarrer.

**Chiffres du boot 19:29Z (75 min de trafic réel)** : 39,8 GB écrits fs,
6,9 GB relus, **263 chunk-hits fs / 229 K tokens servis depuis le disque**
(les blocs écrits par la génération 19:15-19:28 ont survécu au restart et
servent les replays — la feature en prod réelle), 0 préemption, commit
92,0→87,5 % à J+0 (90,8 % à J+1h30, tier RAM 8 GiB se remplissant).

**Le pruneur a failli être armé aveugle** : premier dry-run = `files_total: 0`
sur un tier de 39 GB / 1 582 blocs. Trois causes (PR #142) : regex `^_r\d+$`
(anchored, ne matche jamais `<model>_<hash>_r0`), niveau de répertoire
`<2hex>_g<gen>` manquant au layout v0.32.0 (`<ns>/<3hex>/<2hex>_g<gen>/<bloc>.bin`
— le NOTES ci-dessus décrivait `<3hex>/<bloc>`), blocs root (l'utilisateur WSL
par défaut ne peut pas supprimer — wrapper `-u root`).

**Sonde suppression sous moteur vivant : PASSÉE** (l'item ouvert ci-dessus) :
bloc >30 min supprimé à 20:4xZ → 0 erreur, gate 200, +8 chunk-hits fs servis
après (miss propre `os.path.exists`). **Tâche `fstier-prune` 30 min armée**
(`fstier_register_task.ps1`, pattern nbaudit, user-level) : apply = supprime
uniquement >cap (>30 min d'âge) ; premier passage réel 1 649 blocs / 43,3 GB →
0 suppression (sous cap), 0 erreur. Le cap auto-serre quand le tier mange le
libre invité (formule min(48, invité−40, C:−12 %)).

Reste ouvert : merge du profil fstier dans `medium-swift15-27b.yml` (propre,
au prochain cycle calme — la prod tourne sur le profil fstier tel quel),
vigie du rythme de remplissage vs cadence 30 min sous charge Minimax.

## 23/10 — le pruneur et le moteur se courent après (course PROUVÉE), et la cadence des wedges n'est pas le tier

**1. Course pruneur / lecture de bloc — corrélation 5/5, plus une hypothèse.**
Le moteur loggue `Job N block I/O failed: [Errno 2] No such file or directory`
depuis le tier fs. Relevé sur 20 000 lignes : **5 occurrences** — 00:20:05,
03:20:02, 06:51:10, 06:51:38, 11:51:12Z. La tâche `fstier-prune` tourne aux
bornes **:20 et :50** (`StartBoundary 00:20`, toutes les 30 min, `StartWhenAvailable`).
Chaque échec tombe **2 à 72 s après un début de cycle** : le tier teste
l'existence du fichier (c'est SON index), le pruneur le supprime entre le test
et la lecture, le read échoue.

Conséquence : `kv_load_failure_policy='fail'` (`config/kv_transfer.py:88`) fait
**échouer la requête** au lieu de la recalculer. ~5 requêtes cassées en 12 h —
peu, mais c'est un défaut de conception de notre dispositif, pas un aléa.

**Correctif disponible sans changement de version** : la même ligne accepte
`recompute` (`scheduler.py:183-184` → `self.recompute_kv_load_failures`), qui
re-préfille au lieu d'abandonner. Coût d'un recompute sur un préfixe de 30-60 K :
quelques secondes ; coût d'un `fail` : une erreur client + un retry.
→ **Q27 (b)** : à appliquer dans la même fenêtre que la porte watchdog.

**2. La cadence des wedges n'est PAS imputable au passage multi-tier.**
17 h calmes après la fenêtre du 21/10 19:15Z (un seul wedge, 21/10 19:28Z,
puis rien jusqu'au 22/10 12:41Z). L'explosion démarre au **mur Minimax du
22/10 22:08Z** : 14 redémarrages en 23 h (22:08, 22:47, 00:20, 00:43, 00:57,
01:11, 03:22, 03:36, 04:23, 09:00, 10:25, 10:39, 10:56, 11:29Z). Le facteur
dominant est la **charge** (469 req/2 h dont 296 >100 K), pas le tier — le tier
était déjà en place pendant les 17 h calmes. Corrélation, pas causalité ; la
contre-épreuve serait une fenêtre à charge égale avec l'ancien tier.

**3. Signal neuf : la préemption.** `num_preemptions_total` = **0** pendant
des jours, **12 en 70 min** depuis le boot de 11:30:42Z, avec
`kv_cache_usage_perc` monté à **92,5 %** (puis 86 %) et 3-5 requêtes en vol.
Mécanisme probable du wedge : KV plein → le scheduler préempte → la séquence
préemptée doit être re-préfillée → la sonde décodage de 24 tokens du watchdog
attend derrière un prefill de plusieurs dizaines de milliers de tokens →
`GEN_TIMEOUT` 90 s dépassé → 2 échecs → restart → **le KV est vidé** et la
charge reconstruit le même état. La boucle est auto-entretenue.
C'est exactement ce que la porte « prefill en vol » (Q27 (a)) casse : les
compteurs `prompt_tokens_total` avancent pendant que la sonde expire, donc le
moteur travaille et le restart est un dégât net.

**Coût réel d'un restart, mesuré** : `shutdown` 10:57:53Z → `Application
startup complete` ~10:59:5xZ = **~2 min**, pas les 15 min du boot à froid du
22/10. Le coût n'est donc pas le boot mais (a) le KV vidé, (b) les 600 s de
sommeil que le watchdog s'impose ensuite.

**Hygiène /dev/shm** : 25 G utilisés au cycle pour un plancher légitime de
8 GiB (tier RAM du profil fstier) → **14 fichiers / 17,28 GiB d'orphelins**
purgeés (bornés au `StartedAt` 11:30:42Z), 8,0 G / 13 % après, health 200 en
6,4 ms.

## 23/10 14:41Z — course 8/8 ; les 500 du jour sont des fenêtres de boot ; KV 95,4 %

- **Course pruneur/lecture : 8/8.** Trois nouveaux ENOENT (12:54:03, 13:20:37,
  14:20:12Z) tombent à +63 s, +37 s et **+11 s** d'un début de cycle pruner.
  Le cycle de 14:20:01 a supprimé **907 blocs / 22,2 GiB** (tier monté à
  70,2 GiB) : plus le cycle est gros, plus la fenêtre de course est grande.
- **Le ENOENT de 14:20:12 précède de 1 s le `fail 1/2` de 14:20:13** qui a
  mené au wedge 14:22:13 — coïncidence suggestive (1 cas sur 3 ; les deux
  autres ENOENT n'ont pas déclenché de wedge), pas une causalité établie.
- **Les 4×500 du census 2 h sont des erreurs de fenêtre de boot**, pas la
  course : 14:03:29 (+59 s après le restart 14:02:30) et 14:23:44 ×3 (+31 s
  après le restart 14:22:13, IP 90.65.170.144 = front hub). Coût
  client-visible direct des wedges.
- **KV 95,4 %** avec 5 running et **4 préemptions 17 min après le boot** :
  le moteur re-sature immédiatement ; 16 restarts en 25 h. Sans la porte
  watchdog (Q27a) ni `recompute` (Q27b), la boucle continue.
- Moteur `StartedAt 14:23:45Z`, health 200 en 3,8 ms au cycle. Commit 73,3 %,
  invité 91 % (91 GB libres), pruner 0 err, nbaudit ok (vague `Image/` en
  cours de livraison).

## 23/10 16:41Z — 17ᵉ wedge ; disque invité 93 % : l'équilibre tier/disque devient structurel

- **17ᵉ wedge 15:12:39** (restart 15:14:12), puis **87 min tenues** (1 fail 1/2
  non escaladé) avec **hit préfixe 73,8 % sur 60,9 M tokens** — l'amortissement
  sain revient dès que le moteur vit assez longtemps. Charge record : **824
  req/2 h dont 348 >100 K, pic 12 longues/min**.
- **Disque invité 93 % (72 GB libres).** Le tier a atteint **84,7 GiB** entre
  deux purges ; cap auto-serré à **27,7 GiB**, purge 16:20 = **1 574 blocs /
  38,5 GiB** (0 err). Écritures ~18 GiB/h : le pruner tient, mais l'équilibre
  est fragile — le cap 48 nominal est inatteignable tant que l'invité est à
  93 %. **Q26 (suppression des 228 Go de modèles rejetés) = le levier
  structurel.**
- **0 nouvel ENOENT depuis 14:20:12** malgré la grosse purge de 16:20 — la
  course reste prouvée 8/8 mais n'a pas rejoui cette fenêtre (le working set
  post-restart est jeune). La veille continue.
- Purge `/dev/shm` : **27 fichiers / 34,33 GiB** d'orphelins (bornés au
  StartedAt 15:14:12) → **8,1 G / 13 %**, health 200 en 5,8 ms. Commit 74,3 %.

## 23/10 18:41Z — 18ᵉ wedge ; mais la course s'est tue et le hit préfixe monte à 86,7 %

- **18ᵉ wedge 17:53:27** (restart 17:55:02), puis 45 min tenues (2 fail 1/2
  non escaladés). KV 91,8 %, **0 préemption**, **hit préfixe 86,65 %** sur
  19,3 M — meilleur ratio mesuré depuis le début du pilote : l'amortissement
  fonctionne quand le moteur vit.
- **0 ENOENT depuis 14:20:12** (4 h 20, **8 cycles de purge** consécutifs sans
  incident, dont 38,5 GiB puis 29,0 GiB supprimés) et **0×500 sur 613
  requêtes** en 2 h. La course est donc **intermittente**, pas systématique :
  hypothèse (non testée) — les entrées périmées vivent dans l'index en mémoire
  de la génération courante, qu'un restart reconstruit depuis le disque ; les
  générations courtes (comme aujourd'hui) ne laissent pas le temps de former
  ces pointeurs morts. À confronter à un moteur qui vivra longtemps.
- Disque invité **92 %** (82 GB, mieux que 93 %), tier 63,8 GiB avant purge,
  cap auto-serré 34,8. Q26 reste le levier structurel.
- Charge 558 req/2 h dont 348 >100 K, pic 10/min. Commit 74,2 %.
  Pruner 0 err, nbaudit ok, condensation repli 3 étages key=OK.

## 23/10 20:41Z — 19ᵉ wedge ; hit 91,74 % (record) ; la course rejoue : 9/9

- **19ᵉ wedge 18:59:55** (restart 19:01:29), puis **100 min tenues**.
  **Hit préfixe 91,74 %** (42,7 M/46,5 M) — nouveau record sur échantillon
  réel ; KV 90,1 %, 0 préemption. Le cap pruner est **remonté à 45,9 GiB**
  (disque invité revenu à 92 % / 84 GB) — l'auto-serrement desserre des deux
  sens.
- **NOUVEAU ENOENT à 18:50:24 = +24 s après le cycle pruner de 18:50 →
  course à 9/9.** Détail qui alimente l'hypothèse de l'index mémoire : la
  génération en cours avait démarré à 17:55 (55 min de vie au moment du
  tir), le bloc visé datait d'avant 18:20 — soit l'âge de bloc ≥ 30 min
  requis par le min-age du pruner, connu de l'index de la génération.
- Purge `/dev/shm` : 14 fichiers / **17,28 GiB** (orphelins du restart
  19:01) → 8,1 G. Commit 75,9 % ; 0×500 sur 564 req.

## 23/10 21:15-21:45Z — FENÊTRE DE MAINTENANCE (GO user Q27a+Q27b+Q26)

**Contexte** : 19 wedges en ~28 h (le watchdog tuait des moteurs sains-qui-
travaillaient, 9 cas documentés) + course pruneur/lecture 9/9 (~1 requête/2 h
perdue sur un bloc supprimé) + disque invité 92-93 % serrant le cap du tier.

**(a) Porte watchdog « prefill en vol » — Watchdog v6, ARMÉE 21:41Z.**
Sur `fail 1/2` : snapshot `vllm:prompt_tokens_total` + `generation_tokens_total`
lus sur `/metrics`. Sur `fail 2/2` : si les compteurs ont avancé → **WEDGE-BUSY**
(ligne dédiée, pas de restart, WEDGE_FAIL repositionné pour ré-évaluer à la
sonde suivante) ; si plats → restart comme avant (« counters flat » dans le
motif). **Plafond anti-dérive : 10 cycles BUSY (~5 min) puis restart**, et
réinit de BUSY_COUNT à chaque decode OK. Repli sûr : `/metrics` illisible →
compteurs 0 → plat → comportement v5. **Test à blanc 3 scénarios PASSÉ**
(avance→BUSY×3+restart au plafond ; plat→restart immédiat ; metrics KO→restart).
Recréation du seul service watchdog ; **le `depends_on` a aussi recréé le
moteur** (portait déjà le delta (b)) — l'indispo annoncée « en fin de fenêtre »
a donc eu lieu à ce moment (21:38:10Z, moteur healthy 21:40:27, decode OK
21:41:01). Première trace vivante : `21:41:32 WEDGE fail 1/2 (snapshot p=32
g=42)` — l'instrumentation fonctionne sous trafic réel.

**(b) `kv_load_failure_policy: recompute` — APPLIQUÉ, confirmé au boot.**
Une clé ajoutée au `--kv-transfer-config` du profil (champ top-level de
`KVTransferConfig`, `config/kv_transfer.py:88`). Vérifié dans les non-default
args du boot 21:38 : `kv_load_failure_policy='recompute'`, **KV 750 747
inchangé**. Effet : un bloc supprimé par le pruneur entre test d'existence et
lecture devient un re-préfill au lieu d'une requête perdue.

**Q26 — suppression 237,9 Go de modèles HF rejetés (GO user).** Liste
nominative publiée sur le dashboard AVANT le geste ; suppression via
`shutil.rmtree` in-container (le garde `guard-bash-composite` a refusé le
premier jet `cd`+`rm` — réécrit, comportement attendu). 10 repos supprimés
(tous « Models Tested and Rejected » : Ornith-1.0/1.5 ×5 quants, Qwen3.8-27B
×2 quants, Qwen3.6-27B dense, Qwen3.6-35B-A3B-FP8, dspark speculator) ;
**conservés** : Swift prod 19,6 + rollback MoE AWQ 49,5 (intact, refs=4) +
2 drafters des profils opt-in (2,3). **Disque invité 92 % → 60 %** (84 →
390 GB libres) — le cap du tier (min(48, libre−40, C:−12 %)) est désormais
plafonné par sa borne nominale 48 en toutes circonstances.

**Gates post-fenêtre** : health 200 (3,3 ms), génération réelle correcte
(« Quatre »), KV 750 747, shm purgé des orphelins du boot (8,49 GiB → 8,0 G),
watchdog v6 actif, tiers fs intact.

**Repli** : (a) = revert une ligne du service watchdog + recreate ; (b) = retirer
la clé du JSON et recreater ; Q26 = re-téléchargement HF (coût bande passante,
pas de perte irréversible : tous les repos sont publics).

## 23/10 22:41Z — PREMIER CYCLE POST-FENÊTRE : tout vert

- **62 min SANS restart** depuis la recréation 21:38:10Z (première heure
  sans wedge depuis le matin ; 99 sondes OK, le fail 1/2 de 21:41:32 n'a pas
  escaladé — pas encore de WEDGE-BUSY à arbitrer, la rafale ne s'est pas
  représentée).
- **Hit préfixe 95,85 %** (33,3 M/34,8 M) — 3ᵉ record consécutif. KV 19,6 %,
  0 préemption, charge plus légère (85 req/15 min).
- **Cap pruner à sa borne NOMINALE 48,0 GiB** pour la première fois depuis
  l'armement (tier 70,9 avant purge, 938 blocs/22,9 GiB supprimés, 0 err) ;
  disque invité **67 %** (317 GB libres).
- **0 ENOENT** dans la génération post-fenêtre (purge de 22:20 sans un seul
  miss) — `recompute` armé mais pas encore sollicité.
- Le 1×400 du census (20:41:45, corps 922 570 o, UA Bun = hub) = signature
  #431 connue (sur-fenêtre 262 144), pré-fenêtre, 1 occurrence/2 h = motif
  habituel. Commit 76,5 % ; VRAM 20 917/19 992 MiB (sous la référence).

## 23/10 23:46Z — ★ LA PORTE v6 A ARBITRÉ EN BUSY EN CONDITIONS RÉELLES (×2)

**C'est la preuve attendue depuis la fenêtre de maintenance.** Deux épisodes
`fail 2/2` ont été interceptés, compteurs en avant, moteur **non redémarré** :

```
2026-10-23 21:43:32 WEDGE-BUSY health=200 decode=000 — counters ADVANCED
             (p 32->202476 g 42->86), NOT restarting (1/10)
2026-10-23 23:27:37 WEDGE-BUSY health=200 decode=000 — counters ADVANCED
             (p 56409985->56642623 g 321175->321285), NOT restarting (1/10)
```

**Un troisième est tombé pendant la rédaction de cette note** :

```
2026-10-23 23:42:25 WEDGE health=200 decode=000 (fail 1/2; snapshot p=61295997 g=344122)
2026-10-23 23:44:26 WEDGE-BUSY ... counters ADVANCED (p 61295997->61295997 g 344122->344293)
```

Détail qui compte : sur ce troisième, **`p` est resté plat alors que `g` avançait**
— le moteur générait mais n'admettait plus de prefill (5 requêtes en attente).
La porte teste `p` **ou** `g` en avant, donc elle a correctement conclu BUSY ;
une porte qui n'aurait regardé que `p` aurait conclu à tort au wedge.

Les trois épisodes sont sortis en `RECOVERED` au cycle de sonde suivant
(`BUSY streak was 1`) : la fenêtre de famine s'est résorbée d'elle-même en
≤ 2 min. **Sous v5, ces trois-là auraient été trois démarrages** (KV effacé,
60 M de tokens de prompt à re-prefill), soit les 20ᵉ à 22ᵉ restarts de la
journée. Le plafond `BUSY_MAX=10` (~5 min) n'a jamais approché (streak max 1).

**Dénouement mesuré à 23:47:03Z** : KV **99,6 % → 66,5 %**, 5 en cours + 5 en
attente, `generation_tokens_total` 344 334 (en hausse), `num_preemptions_total`
toujours 20 — la saturation s'est vidée **par reprise**, sans restart et sans
nouvelle préemption. C'est exactement le comportement pour lequel la porte a
été armée.

**Point chaud en cours à la clôture de cette note** : le mode 5 « saturation
KV » est **actif** — KV 98,2-99,6 %, 7 flux en cours + 1 en attente,
`num_preemptions_total=20`, débit agrégé mesuré **~3 tok/s** (généré
344 122 → 344 176 en 17 s). Le moteur progresse (compteurs en avant, health
200 en 5 ms, 0 erreur, 0 ENOENT), donc **ce n'est pas un wedge** : c'est la
dégradation attendue sous 260K de contexte concurrent. On n'agit pas — un
restart effacerait le KV et reconstruirait le même état (c'est exactement ce
que la porte empêche).

**Correction d'instrument** : la hausse « disque 60 % → 69 % » est un
**artefact de comparaison** entre deux systèmes de fichiers distincts
(`overlay /` du disque docker-desktop vs `/dev/sdd /kv-tier-fs`). Mesure
propre sur 60 s : **+561 MiB/min, 0 nouveau bloc**, 297 GB libres, tier à
74 GiB (au-dessus du cap 48 GiB, la min-age 30 min protège les blocs de la
génération vivante → le pruner ne rogne que la queue froide). Aucun risque
disque. **Leçon : ne jamais enchaîner deux `df` de montages différents.**

**Reste** : census 2 h = **544 × 200, 0 × 400/500/502** ; les 23 × 401 sont
21 × `108.165.33.236` portant la clé **MEDIUM_VL morte** (`Bearer 7711C3D0…`,
retirée du `.env` le 20/10 → Q23) + 2 × 127.0.0.1 : nuisance connue, **zéro
200**, pas une brèche. nbaudit `ok:true` (5 séries, 3/série, 0 échec).
Condensation : client de repli construit à 23:05:51Z (chaîne de repli
sollicitée pendant la saturation, c'est le comportement voulu).

## 24/10 00:05Z — LE PRUNEUR ÉTAIT LA CAUSE DU « COMPTE-GOUTTE » : plafond 48 → 96 GiB (GO user)

**Symptôme rapporté** : « on sert les tokens au compte-goutte ».

**Mesure** : sonde de génération réelle = **80 tokens en 297 s (0,3 tok/s)**
avec GPU à 88 % / 256 W, donc un moteur qui travaille, pas qui dort. Sur la
même période `prompt_tokens_total` +566 640 dont **seulement 141 888 cachés
(25 %)** → le moteur recalculait 425 K tokens de contexte. Soixante secondes
plus tard, dans une fenêtre calme : **176 tok/s agrégé (~25 tok/s/flux) avec
98,8 % de cache** — soit exactement la valeur nominale documentée. Le débit
n'est donc pas bas en permanence, il s'effondre par épisodes.

**La charge est massivement longue** : histogramme `request_prompt_tokens`
sur les 543 requêtes du run → **179 dans (100 K, 200 K] et 133 > 200 K**, soit
**57 % au-dessus de 100 K tokens**.

**Le maillon manquant** : `fstier_state.json` montre la purge de
**23:50:02Z = 896 fichiers / 22,9 GiB supprimés**, en pleine sonde (la purge
de 22:20 avait fait 938 fichiers / 22,9 GiB). Ces blocs sont le **cache
préfixe** des conversations longues. Un contexte de 200 K remis en cache coûte
~1 s ; recalculé au débit de prefill du 27B dense (~1,5 K tok/s) il coûte
**~130 s**. La chaîne est donc : contexte long → blocs évincés vers le tier →
**pruneur les supprime** → tour suivant = miss → re-prefill géant → tout le
reste attend.

**Niveau de preuve** : corrélation mesurée sur deux points (25 % pendant,
98,8 % après) avec une purge datée au milieu — **pas encore une preuve
causale stricte**. Le contrôle prévu (échantillonnage du ratio toutes les
30 s à travers la purge de 00:20) a été **rendu caduc par le GO** : le plafond
relevé supprime la purge de 00:20, donc l'échantillonneur mesurera l'absence
de creux. Ce n'est pas une gêne — c'est le second bras de l'A/B — mais il faut
le dire plutôt que de présenter 00:20 comme un contrôle.

**Changement appliqué** (`fstier_prune.ps1`, une ligne + commentaire) :
`MaxGiB 48 → 96`. Réversible. Garde-fous **inchangés** :
`min(96 GiB, libre invité − 40 GiB, libre C: − 12 %)`.
Dry-run de vérification (00:02:23Z) : `max_gib 96.0`, `cap_bytes` 103 079 215 104,
`bytes_total` 59 056 128 000 (55 GiB), **`bytes_over_cap 0`**, `errors_count 0`,
libre invité 303 GiB, marge C: 169 GiB. **La purge de 00:20:02Z ne supprimera
rien.**

**Ce que ça achète et ce que ça n'achète pas.** À ~15,7 GB/h de croissance, la
rétention passe de **90 min à ~2 h 40**. C'est un facteur 1,8, pas une
solution : le besoin réel (57 % du trafic au-dessus de 100 K) dépasse tout
plafond de cache plausible. **Demande d'espace disque postée à Maintenance**
(`machine-myia-ai-01`, `[ASK]` + cross-post `workspace-Maintenance` + DM) pour
monter à 160-192 GiB si la marge existe ; y sont rappelés les ~149 Go de
volumes Docker anonymes et les 33 volumes `profiles_*` (sauf `…-v0320`, cache
de compilation de la prod) que notre inventaire RX113 du 22/10 laissait
récupérables.

**Plafond structurel non résolu** : le prefill du 27B dense est 3-4× plus lent
que le MoE remplacé le 25/09 (1,5 K vs 5,4-8,3 K tok/s). Aucun réglage de
cache ne compense ça. Si la réactivité prime sur la qualité, `medium-qwen36-stock-tq.yml`
reste le rollback armé.

## 24/10 00:20Z — PRUNEUR INTELLIGENT : le crochet existe, il est MORT ; le bon est `lookup()`

Constat juste du user : le pruneur actuel est un bricolage (mtime + plafond,
sans rétroaction du moteur). Il ordonne la suppression par **date d'écriture**
alors que la valeur d'un bloc vient de sa **réutilisation**.

**Ce que le framework vLLM 0.32.0 semblait offrir.** `SecondaryTierManager`
déclare `touch(keys, req_context)` — « Mark chunks as recently used for
eviction policy » — et `TieringOffloadingManager.touch`
(`tiering/manager.py:591-601`) le relaie au tier primaire **et à chaque tier
secondaire**. `FileSystemTierManager` ne le surcharge pas : il hérite du no-op
et **jette** donc le signal. Une première version du module a été écrite sur ce
crochet.

**⚠️ Ce crochet est mort dans v0.32.0.** Un grep complet du paquet installé ne
trouve **aucun appelant** de `touch` du manager d'offload : les seuls `.touch(`
du code sont le *GPU block pool*, les adaptateurs LoRA, le connecteur mooncake
et `simple_kv_offload` — quatre mécanismes sans rapport. Un tier câblé sur
`touch` aurait été un **no-op silencieux qui a l'air installé**. C'est la
deuxième fois que « vérifier l'organe à la source » paie : la docstring décrit
l'intention, pas le code. Module initial supprimé, non commité.

**Le crochet vivant est `lookup()`.** `tiering/manager.py:454` appelle
`tier.lookup(key, req_context)` pour chaque tier secondaire, **par clé**, et
chronomètre l'appel ; `FileSystemTierManager.lookup` (`fs/manager.py:216`)
rend `HIT` / `MISS` / `RETRY`. Un `HIT` signifie exactement « ce bloc est dans
le tier et va être réutilisé ».

**Module livré** : `myia_vllm/kv_tier/lru_fs_tier.py`, classe `TouchOnHitFsTier`,
sous-classe de `FileSystemTierManager` qui surcharge `lookup()` et fait un
`os.utime()` sur les **HIT** uniquement. Le pruneur externe, inchangé, devient
alors un **LRU sur les lectures**. Ni journal, ni index : la récence vit dans
les métadonnées du système de fichiers, donc elle survit aux redémarrages du
process et de l'hôte. Interrupteur `MYIA_FS_TOUCH=0` pour revenir au
comportement amont sans toucher à la config.

**Pourquoi LRU est la bonne politique pour un arbre de préfixes** : les blocs
sont chaînés par hash, donc une conversation est une chaîne de fichiers.
Supprimer une racine partagée invalide tous ses descendants ; supprimer une
feuille n'invalide qu'une queue. Sous LRU-par-usage, les racines partagées sont
touchées à **chaque** tour de chaque conversation qui les utilise — elles sont
donc les blocs les plus récents du tier. La politique protège exactement ce
dont la perte coûte le plus cher, sans modéliser l'arbre.

**Vérifications faites sans redémarrer le moteur** (le module n'est pas encore
chargé en prod) :
- sous-classe correcte, `lookup` bien surchargé ;
- HIT → mtime remonté, **MISS → mtime inchangé** (témoin négatif), RETRY
  propagé ; compteurs `ok=1 miss=0 err=0` ;
- `SecondaryTierFactory.get_tier_class({'type':'TouchOnHitFsTier',
  'module_path':'lru_fs_tier'})` résout bien la classe (import hors-arbre,
  `importlib.import_module` + `getattr`, `assert issubclass`).

**Déploiement (NON appliqué — exige un redémarrage du moteur, donc GO user)** :
1. bind `./myia_vllm/kv_tier:/opt/kv_tier:ro` + `PYTHONPATH=/opt/kv_tier` ;
2. dans `kv_connector_extra_config.secondary_tiers[0]`, remplacer
   `"type":"fs"` par `"type":"TouchOnHitFsTier","module_path":"lru_fs_tier"` ;
3. redémarrer (~2 min) ; vérifier au boot que `FileSystemTierManager` est
   instancié via `TouchOnHitFsTier` et que les mtimes des blocs bougent alors
   que le moteur sert.

**Ce que ça ne règle pas** : le débit de prefill. Un LRU parfait évite de
recalculer ce qui était encore chaud, il n'accélère pas ce qui est froid.

## 24/10 00:25Z — ⚠ RÉTRACTION PARTIELLE : le pruneur n'explique PAS tous les creux

**Ce que j'ai mesuré sur 20 min d'échantillonnage (44 points, 30 s).** Trois
régimes distincts, et le plus mauvais n'a rien à voir avec le pruneur :

| régime | `d_prompt`/30 s | débit | cache | KV |
|---|---|---|---|---|
| prefill lourd | 150 K – 600 K | 48 – 205 tok/s | 59 – 100 % | 0,20 – 0,95 |
| décodage calme | 16 | 82 – 168 tok/s | n/a | 0,28 – 0,78 |
| **creux** | **0 – 16** | **0,3 – 0,9 tok/s** | n/a | 0,41 – 0,74 |

**Six fenêtres de creux en 20 min**, à 00:05:47, 00:06:17, 00:12:49, 00:13:19,
00:14:19, 00:14:49 — **aucune pendant une purge** (elles tombent à :20 et :50),
**aucune avec du prefill en cours**, **aucune avec KV saturé**, et
`num_preemptions_total` reste à 45 tout du long. **Le pruneur n'est donc pas
la cause de ces creux**, et mon attribution du « compte-goutte » au seul
pruneur (section précédente, PR #157) était **trop large**. Ce qui reste
établi : la purge du 23:50 a bien fait tomber le cache à 25 % cette fenêtre-là.

**La mesure qui explique les creux** — métriques `kv_offload` du journal moteur
(`[metrics.py:103]`, toutes les 10 s) :

```
00:18:57  lookup_async_delay ('1:fs') count=130  sum=2.76    -> 21 ms/appel
00:19:27  lookup_async_delay ('1:fs') count=104  sum=17.28   -> 166 ms/appel
00:19:47  lookup_async_delay ('1:fs') count=83   sum=199.88  -> 2,41 S/appel
00:19:47  tiering_write_time ('1:fs') = 9,51 s pour 3,94 GB écrits (414 MB/s)
```

Le **lookup** du tier fs est une simple vérification d'existence de fichier,
attendue sous la milliseconde. Elle prend **2,4 s** au moment exact où une
rafale d'écriture de 3,9 GB traverse le même disque. Le scheduler attend cette
réponse avant de progresser : le moteur ne décode plus, ne prefille plus, et
les compteurs avancent à peine — exactement la signature des six creux.

**Hypothèse testée et REJETÉE : les rafales d'écriture.** J'ai corrélé sur
**284 intervalles de 10 s** (21:41:14Z → 00:22:07Z) la latence de lookup du
tier fs et son volume d'écriture :

```
latence lookup ('1:fs') : med 19,3 ms   p90 767 ms   p99 6 111 ms   max 11 366 ms
intervalles > 500 ms : 32 / 284 = 11,3 %     > 2 000 ms : 27 / 284
  écriture > 0,5 s dans l'intervalle : n=110, latence moyenne   553 ms
  écriture <= 0,5 s                  : n=174, latence moyenne   438 ms
pires pics : 23:49:52 11,4 s (0,39 GB écrits) · 23:35:30 10,8 s (ZÉRO écrit)
```

Il n'y a **pas de séparation** entre les intervalles qui écrivent et les
autres (553 vs 438 ms), et le **pire pic de toute la fenêtre n'écrit rien**.
L'hypothèse « l'écriture sature le disque et bloque la lecture » est donc
**rejetée**. Elle était séduisante sur une fenêtre unique ; 284 intervalles la
désavouent. C'est la deuxième hypothèse que je retire dans cette note — et la
règle qui l'a attrapée est celle du dépôt : un point ne fait pas une pente.

**Ce qui reste, et qui est solide** : le lookup du tier fs, qui est une simple
vérification d'existence de fichier, a une **médiane de 19 ms** (trois ordres
de grandeur au-dessus de l'attendu), un **p90 de 767 ms** et **11,3 % des
intervalles au-dessus de 500 ms**. Le scheduler attend cette réponse avant de
progresser. C'est une cause candidate des creux, indépendante du pruneur **et**
du volume d'écriture.

**Ce qu'on ne sait pas encore** : si ces latences sont intrinsèques au chemin
`FileSystemTierManager` (pool de threads, machinerie asynchrone, `faccessat`
par clé) ou à son environnement (vhdx, page cache, contention CPU). La façon
de trancher n'est pas une analyse de plus, c'est un **A/B** : le même moteur,
mêmes charges, **sans tier fs** (RAM seule) — un redémarrage. À faire en
fenêtre, et c'est le seul geste qui répond à « ce tier aide-t-il ou coûte-t-il
plus qu'il ne rapporte ». **Ne pas relancer d'hypothèse avant cette mesure.**

## 24/10 00:41Z — ★ PREMIER ARBITRAGE BUSY MULTI-CYCLES : 6/10, zéro restart, et la latence du tier mesurée DANS la fenêtre

**La porte v6 a fait son travail dans un cas qu'elle n'avait jamais couvert.**
Six cycles BUSY consécutifs, 12 minutes, `RUNNING` jamais interrompu :

```
23:46:26 BUSY (2/10) p 61 295 997 -> 61 791 049   g 344 293 -> 344 405
23:48:26 BUSY (3/10) p 61 791 049 -> 62 002 009
23:50:26 BUSY (4/10) p 62 002 009 -> 62 423 897
23:52:26 BUSY (5/10) p 62 423 897 -> 62 761 047
23:54:26 BUSY (6/10) p 62 761 047 -> 63 023 073   g 344 782 -> 345 029
23:56:26 RECOVERED (decode ok after 1 wedge fails, BUSY streak was 6)
```

736 tokens générés en 12 min = **~1 tok/s agrégé**. Sous v5 c'était un
**redémarrage** qui aurait effacé 63 M de tokens de préfixe pour retomber dans
le même état. Le plafond `BUSY_MAX=10` n'a pas été atteint (streak max 6).

**La mesure qui manquait, prise dans la fenêtre elle-même** — latence moyenne
par appel de lookup du tier fs, par intervalle de 10 s :

| heure | latence | nb d'appels |
|---|---|---|
| 23:40:30 (avant) | 862 ms | 238 |
| **23:47:22** | **3 510 ms** | 305 |
| **23:49:52** | **11 366 ms** | 286 |
| **23:53:13** | **4 528 ms** | 120 |
| **23:54:23** | **4 867 ms** | 141 |
| 23:58:13 (après reprise) | **371 ms** | 251 |
| 23:58:43 | 603 ms | 159 |

Les latences de plusieurs secondes sont **concentrées dans la fenêtre BUSY** et
retombent sous la seconde dès la reprise. Corrélation forte, mécanisme
plausible (le scheduler attend la réponse du tier avant d'avancer).

**Réserve honnête sur la causalité.** La latence mesurée est un **délai
d'attente en file**, pas un temps CPU : 305 appels à 3,5 s en 10 s donne ~105
appels en vol (loi de Little), cohérent avec des files de 16 threads. Une
corrélation inverse reste possible — un moteur bloqué pour une autre raison
ralentit aussi son pool de lookup. Le sens de la flèche n'est pas établi, seule
la contemporanéité l'est. **C'est pourquoi l'A/B sans tier reste la prochaine
étape, et pas une conclusion.**

**Reste du cycle** : health 200 (4 ms), `RC=0`, **3 h 02 sans restart**,
260 sondes OK, OOM 0, VRAM 21 429 / 20 650 MiB, `/dev/shm` 8,1 G, disque
invité 71 % (281 GB), commit hôte **78,9 %** (marge 84,2 GB, sous le seuil 85 %),
G: 85 % et écriture OK.

**Le plafond 96 GiB se comporte exactement comme prévu** : passage de
00:20:03Z, `cap=96`, `bytes_total 66,5 GiB`, **`over=0`, `supprimé 0/0 GiB`,
0 erreur**. Première purge depuis le changement : aucune suppression. Le tier
n'a pas encore regrossi jusqu'au nouveau plafond.

**Census 2 h** : 518 requêtes, **268 au-dessus de 100 K tokens (52 %)** ;
statuts **200 × 495**, **400 × 3**, **401 × 20**.
- Les 3 × 400 sont tous du hub (Bun, `90.65.170.144`), corps **875 K à 1 007 K**
  → signature **#431 connue** (sur-fenêtre 262 144). Cadence plus élevée que
  d'habitude (1/2 h), à surveiller sans alerter.
- Les 401 sont la clé **MEDIUM_VL morte** `fp=1f7f6080cb65` (18) depuis
  `108.165.33.236` (70 requêtes, **0 × 200**) : nuisance connue.
- **IP nouvelle, sans 200** : `116.202.50.2` (3 requêtes, 0 × 200) — pas dans
  la carte. Pas d'alerte (la règle exige des 200), mais à revoir si elle
  revient chargée.

**Vigie split-brain** : `IdentityManager` émet deux fois à 00:26:47Z
« Recent heartbeat found for myia-ai-01 (0s ago) — concurrent instance
possible but not blocking ». Périmètre RSM, non bloquant, à relayer si ça se
répète — ce n'est pas un cron vLLM.

## 24/10 02:41Z — ★ PREMIÈRE UTILISATION DU PLAFOND BUSY (10/10 → restart) et le tier atteint 96 GiB

**La porte v6 a utilisé son plafond anti-dérive pour la première fois.**
Streak 8/10 → 9/10 → **10/10** de 02:05:08 à 02:09:08, puis
`RESTARTING (BUSY ceiling 10 reached ~5min — anti-drift fallback)`.
Le moteur a reçu **5 minutes pleines** de sursis pendant qu'il servait ~0,6
tok/s — puis le watchdog a arbitré le restart.

**État du moteur dans la fenêtre** (journaux `loggers.py`, 10 s) : KV
**80-97 %**, génération **0,3-1,2 tok/s**, prefill ~0 avec **un burst de
21 518 tok/s à 02:08:58** (re-prefill), **4-5 requêtes `Deferred`** et 5-8 en
attente. C'est le mode saturation/famine documenté — le moteur vit mais ne
sert plus. Le restart était l'arbitrage prévu.

**Les 5 × 500 du census (02:10:29-32) sont une CONSÉQUENCE du restart, pas sa
cause** : `EngineDeadError` remonte par `serving.py:929` pendant l'arrêt de
l'ancien process — 4 requêtes hub (Bun, corps 227-632 K) perdues en vol + la
sonde du watchdog elle-même (166 o, `curl`). C'est le coût client-visible
connu d'un restart, concentré sur sa frontière.

**Après restart** (boot 02:10:33, sain) : cache préfixe **remis à zéro** —
hit 5,5 % (848 K/15,3 M) en reconstruction, KV 88,5 %, 8 préemptions. Deux
`fail 1/2` isolés à 02:25 et 02:28, tous deux `RECOVERED`. C'est le prix
documenté : le restart qui efface le KV déclenche la vague de re-prefill.

**Le tier a atteint le nouveau plafond** : passage de 02:20:02Z avec
`total 109,1 GiB`, `over 13,1`, **536 fichiers supprimés**, 0 erreur. La
croissance mesurée est **~21 GiB/h** (66,5 → 109,1 en 2 h), plus rapide que
l'estimation initiale (15,7). À ce rythme, le cycle purge est ~4-5 h contre
~90 min à 48 GiB : le facteur d'amélioration tient (~3×), la purge n'est pas
éliminée. `/dev/shm` monté 8,1 → 17 G (26 %, sous le seuil 45 G) — le tier
RAM y vit.

**Census 2 h** : `200 × 454`, `400 × 1`, `401 × 16`, `500 × 5` (frontière du
restart). **nbaudit** `ok:true` (02:06:08Z). **Condensation** : clients
primaire et repli reconstruits à 00:55-00:56Z, nominal ensuite.
**Commit hôte 78,0 %** (marge 87,7 GB), G: 85 %, disque invité 73 %
(264 GB), VRAM 21 495 / 20 650 MiB.

**Vigie** : `IdentityManager` « concurrent instance possible for myia-ai-01 »
récidive (01:38:29Z, 02:31:20Z) — 4 occurrences en 2 h. Périmètre RSM : à
relayer au propriétaire si ça continue, ce n'est pas un cron vLLM.

**Leçons d'instrument** (deux erreurs corrigées avant publication) :
- moyenner un ratio de cache sur des fenêtres à 16 tokens de prompt donne
  53 % de « cache » là où la vraie valeur est 92 % — un dénominateur
  négligeable fabrique un chiffre faux ;
- `docker logs` a **manqué des échantillons** (un intervalle de 60 s au lieu
  de 30) : toujours calculer le débit sur le `dt` réel, jamais sur la cadence
  supposée.

## 2026-10-24 04:41Z — le tier fs bascule en lecture ; 6 × 400 inexpliqués mais instrumentés

**Moteur** : `StartedAt 02:10:33Z`, **2 h 30 sans restart**, RC=0, health 200
en 3,8 ms, OOM 0, 3 conteneurs Up. 4 `WEDGE fail 1/2` (02:25:44, 02:28:48,
03:55:24, 04:39:13) tous RECOVERED, **0 WEDGE-BUSY** : la charge est retombée
(4,6 req/min sur 6 h) et la porte n'a rien eu à arbitrer. Cache préfixe
**71,4 %** (64,08 M / 89,81 M tokens depuis le boot). Préemptions 8 (inchangé
depuis le boot — pas de saturation KV). VRAM 21 491 / 20 650 MiB, GPU 2
8 378 MiB (CoursIA). `/dev/shm` 17 G (26 %), sous le seuil.

### ★ Le tier fs est passé en lecture — la pathologie du 21/10 est inversée

Compteurs cumulés depuis le boot (un seul moteur, aucune ambiguïté de
génération), fenêtre 2 h 25 :

| Mesure | Valeur | Débit |
|---|---|---|
| `read_bytes{tier=1:fs}` | **282,4 GB** | 32,5 MB/s |
| `write_bytes{tier=1:fs}` | **190,9 GB** | 21,9 MB/s |
| `chunk_queries{tier=1:fs}` | 21 138 | — |
| `chunk_hits{tier=1:fs}` | **10 748 (50,8 %)** | — |
| `read_time` / `write_time` | 109,8 s / 628,3 s | — |

Le **ratio lecture/écriture vaut 1,48:1**, là où le 21/10 il était de 1:18
(39,8 GB écrits pour 6,9 GB relus). Le tier n'est donc plus un puits
d'écriture : il **sert**. Preuve indépendante dans le log moteur à 02:48:07Z :
`External prefix cache hit rate: 93,1 %`. C'est la réponse directe à
l'inquiétude d'usure disque du 21/10 — le disque écrit autant, mais il rend.

À noter pour ne pas sur-lire : `read_time` (0,5 s de moyenne par tranche) et
`lookup_async_delay` (17 931 s / 20 328 = **882 ms de moyenne**) mesurent des
distributions à queue lourde, pas un régime homogène — la médiane reste basse.

### Plafond 96 GiB exercé, et le terme contraignant a changé

Passage du pruneur à **04:20:02Z** : `bytes_total 133,86 GB` (124,7 GiB),
`over cap 30,78 GB`, **1 173 fichiers supprimés**, `errors_count 0`,
`elapsed_s 18,2`. Croissance nette **14,3 GiB/h** → rétention ~6-7 h.
Le terme qui mord est désormais **`max_gib` lui-même** : marge C: **173,3 Go**,
marge invité 227,5 Go, plafond 96 GiB. Le disque n'est plus le limiteur.

**Conséquence de méthode** : je n'ai PAS relevé le plafond une seconde fois.
La question ouverte n'est pas « plus de place » mais « la rétention
est-elle le facteur limitant », et aucune mesure ne le dit encore. C'est
l'A/B du tier fs (Q28, module `lru_fs_tier.py` prêt, PR #158) qui doit
trancher. Une hausse à l'aveugle aurait consommé la marge de Maintenance
sans preuve qu'elle achète quoi que ce soit.

### ★ 6 × HTTP 400 non expliqués — signature #431, cause NON établie

Tous de la même forme : `path=/v1/chat/completions`, UA `Bun/1.3.14`
(front hub), `90.65.170.144`, clé MEDIUM, corps **712 K → 1,01 Mo**,
session Claude Code (system prompt « You are NOT Claude »).

| Heure UTC | Corps (o) |
|---|---|
| 23:47:27 / 23:47:30 | 958 062 (**paire = retry**) |
| 00:06:21 | 1 007 885 |
| 01:57:04 | 712 403 |
| 02:48:06 / 02:48:16 | 942 554 (**paire = retry**) |

**Ce que la mesure dit** : sur la même fenêtre, 31 réponses **200** dépassent
900 K o et la plus grosse atteint **945 341 o**. Donc ce n'est **pas** une
frontière de taille : 945 K passe, 942 K échoue. L'hypothèse « contexte trop
long » reste la plus plausible (le nombre de tokens, pas d'octets, décide),
mais **elle n'est pas prouvée** : vLLM ne journalise pas le motif d'un 4xx à
ce niveau de verbosité, et `--tail 20 000` ne contient ni `BadRequest` ni
`maximum context`.

C'est exactement la signature que la spec demande de chercher
(`400` + `body_bytes > 100 000`). Une paire identique à 3 s d'intervalle est
en plus le motif de **retry local** que #431 interdit.

**Correctif d'instrument, pas de rustine** : `error_source_capture.py`
capture désormais le **corps de réponse des non-2xx** (`ERROR_SOURCE_ERR_BODY_BYTES`,
2 Kio, tamponné seulement si `status >= 400`). Le chemin 2xx/SSE ne paie rien ;
vérifié par test sur app ASGI factice (400 → corps capturé, 200 de 400 K o
diffusé en 10 morceaux → rien d'accumulé). **Inerte jusqu'au prochain
restart** : la prochaine occurrence sera diagnosticable d'elle-même.

### Sécurité — le mur tient, deux sources nommées

- **`108.165.33.236`** : `Go-http-client/1.1`, **49 sondes en 6 h** (une
  toutes les ~7 min) uniquement sur `/v1/models`, **49 × 401**. Clé employée =
  **MEDIUM_VL morte** (`1f7f6080cb65`, retirée du `.env` le 20/10 → Q23).
  Ce n'est pas un consommateur mais un sondeur ; aucun 200, rien à révoquer.
- **`ZOLTRAAK/0.2.0`** (scanner) : 3 requêtes à 03:53Z sur `/v1/models` avec
  des clés inventées (`ccd500f719e4`, `64a6d7ec06fd`) → **3 × 401**.
- Aucune IP inconnue avec des 200. `90.65.170.144` (hairpin site) et
  `37.187.180.135` (web1) restent les seules sources avec 200.

### Hygiène

nbaudit `ok:true` (04:06:13Z, 5 séries × 3) — et **`subpath` a basculé sur
`19451:Image/`** : la vague 2 est armée, la fanion posée le 10/10 est levé.
Disque invité **74 %** (255 GB libres), commit hôte **77,0 %** (marge 91,8 GB),
G: 85 %. Condensation nominale (bannière 3 étages `key=OK`, repli cloud actif,
aucun événement). Les 5 × 500 du census sont ceux de la frontière du restart
de 02:10, déjà documentés.

## 2026-10-24 06:41Z — RÉTRACTION : le « basculement en lecture » du tier fs n'était qu'une fenêtre ; 7ᵉ × 400

**Moteur** : `StartedAt 02:10:33Z`, **4 h 30 sans restart**, health 200 en
4,0 ms, RC=0, OOM 0, 771 sondes OK. Un seul `fail 1/2` (06:39:07, snapshot
p=152,5 M) → **RECOVERED 06:41:07**, streak BUSY 0. Préemptions **8
inchangées** (aucune saturation KV depuis le boot). VRAM 21 381 / 20 650 MiB,
`/dev/shm` 17 G (26 %), disque invité 75 % (248 GB), C: 608 GB libres,
commit hôte 76,3 % (marge 94,5 GB), G: 85 %. nbaudit `ok:true` (06:06:07Z,
vague 2 `Image/` en cours). Pruneur 06:20:02Z : 111,1 GiB total, 15,1
au-dessus, 618 fichiers supprimés, 0 erreur — le régime de purge à 96 GiB
est stable (2 cycles observés).

### ★ Rétraction — « le tier a basculé en lecture » était un effet de fenêtre

Fenêtre 04:41Z → 06:41Z (compteurs cumulés, même génération moteur) :

| Compteur | 04:41Z | 06:41Z | Δ 2 h |
|---|---|---|---|
| `read_bytes{fs}` | 282,4 GB | 322,0 GB | **+39,6 GB** (5,5 MB/s) |
| `write_bytes{fs}` | 355,6→ | 355,6 GB | **+164,7 GB** (22,9 MB/s) |
| `chunk_queries{fs}` | 21 138 | 27 151 | +6 013 |
| `chunk_hits{fs}` | 10 748 | 12 255 | +1 507 (**25,1 %**) |

Le ratio lecture/écriture de la fenêtre précédente (**1,48:1**) ne tient pas :
cette fenêtre est à **1:4,2**, et le cumul depuis boot repasse sous l'égalité
(322,0 lus / 355,6 écrits = **1:1,10**). **Interprétation corrigée** : la
fenêtre 02:41-04:41 était la **phase de re-jeu post-restart** — le cache GPU
avait été remis à zéro à 02:10 et les sessions relisaient leurs préfixes
survivants du disque. En régime établi, le tier fs redevient
**écriture-dominé** (nouveaux blocs), avec un taux de hit chunk de ~25 %.
La leçon s'applique à moi-même : *deux points ne font pas une pente* —
j'ai annoncé « la pathologie du 21/10 est inversée » sur une seule fenêtre
de 2 h ; c'était le profil transitoire, pas l'état stable.

Ce que la mesure **garantit** toujours : la valeur du tier se concentre
(a) dans la survie au restart (prouvée 20/10) et (b) dans le replay à chaud
des préfixes évictés du GPU — 25 % de hit chunk en régime établi n'est pas
négligeable, mais ce n'est plus « le disque rend plus qu'il n'écrit ».

### Amortissement préfixe, lui, est excellent et durable

`prefix_cache` cumul : 122,07 M hits / 152,64 M queries = **80,0 %**.
**Incrémentiel 2 h : 57,98 M / 62,83 M = 92,3 %** — chaque tour ne paie
presque que son delta. C'est le régime sain décrit en §5quater. Les 92 %
viennent du couple GPU+RAM ; le fs sert la queue longue (25 % de ses
probes). Cohérent avec l'objectif initial du multi-tier.

### 7ᵉ × 400 de la même famille (05:02:03Z, corps 938 639 o)

Même signature : Bun hub, `90.65.170.144`, clé MEDIUM, session Claude Code,
corps sous la barre du plus gros 200 observé (945 341 o). **7 occurrences
depuis 23:47Z** (958 062×2, 1 007 885, 712 403, 942 554×2, 938 639).
La capture du corps de réponse (PR #163) reste **inactive** — le moteur
n'a pas redémarré depuis son commit ; le champ `error_body` est absent des
1 255 lignes du log, conforme à l'attente. Le diagnostic suivra au
prochain restart.

### Census 2 h

591 req (4,9/min) : `200 × 570`, `401 × 20` (sondeur `108.165.33.236`,
clé MEDIUM_VL morte — mur tenu), `400 × 1` (ci-dessus), **0 × 500**.
Aucune IP inconnue avec 200. Condensation : aucun événement depuis 00:56Z,
bannière vivante ; deux WARN `STALE-FILE #3230` (05:46Z) = périmètre RSM,
la vue PG sert de secours comme prévu.

## 2026-10-24 08:17Z — ★ DÉPLOIEMENT `TouchOnHitFsTier` (GO user ~08:05Z) : l'éviction fs est un LRU sur l'usage

**Contexte immédiat** : le moteur était dans un épisode BUSY 7/10 (1 t/s,
plafond attendu 08:20:53) après un **2ᵉ déclenchement du plafond BUSY à
07:09:33** (restart propre 07:11:06). Déployer pendant l'épisode fait
converger les deux événements : le recreate compose est tombé dans la
branche patiente `BOOTING` du watchdog → **une seule fenêtre d'indispo** au
lieu de deux (restart watchdog + recreate).

**Pré-vol (dans le CONTENEUR réel, pas sur l'hôte)** — tout PASSÉ :
- `docker cp` du module + import : OK, `issubclass(FileSystemTierManager)` OK ;
- `file_mapper` / `get_file_name` présents dans le code installé (vérifiés
  par `inspect.getsource`) ;
- `SecondaryTierFactory.get_tier_class({'type':'TouchOnHitFsTier',
  'module_path':'lru_fs_tier'})` résout vers notre classe (le warning
  « experimental » est celui du chemin out-of-tree documenté) ;
- tests unitaires exécutés dans le conteneur : **ALL PASS** (mtime bumpé sur
  hit d'un bloc réel, miss propre sur fichier absent sans exception, `touch()`
  sur collection). Hôte sans vllm → les tests DOIVENT tourner in-container.

**Déploiement** : 3 deltas dans `medium-swift15-27b-fstier.yml`
(`type/module_path` du tier, bind `./../../../kv_tier:/opt/kv_tier:ro`,
`PYTHONPATH=/middleware:/opt/kv_tier`), `docker compose config` validé avant,
`up -d` → recreate. **Boot 08:17:27Z, compile 1,23 s** (cache v0320 chaud),
init moteur 109 s, healthy. **`Loading out-of-tree secondary tier
'TouchOnHitFsTier' from 'lru_fs_tier'` dans les DEUX process** (EngineCore +
APIServer), zéro ImportError. **KV 750 747 tokens identique**, nvfp4, noms
duaux inchangés. Génération réelle : « Quatre » (22 prompt / 3 gen).
`/dev/shm` purgé post-boot : 21 orphelins, 8,0 G/63 G (13 %).

**Gates restants au prochain cycle** (nécessitent du trafic) :
1. `chunk_hits{tier=1:fs} > 0` depuis 08:17:27 — preuve que les blocs
   d'avant le restart resservent ;
2. **preuve du touch** : les 8 plus vieux blocs échantillonnés à 08:16:13Z
   (`/tmp/oldest_blocks_before.txt` côté WSL) doivent voir des mtime
   avancer après des hits — c'est la démonstration LRU en production.

**Rollback** : `MYIA_FS_TOUCH=0` dans l'env conteneur (kill switch SANS
restart — chaque touch devient no-op) ; retour complet = 3 lignes de profil.

### Découverte adjacente — la « version industrielle » est DÉJÀ dans l'image

`pip list` dans le conteneur : **`lmcache 0.5.6`** et
**`mooncake-transfer-engine-cuda13 0.3.13.post1`** sont installés dans le
stock `vllm/vllm-openai:v0.32.0`, et `import lmcache` fonctionne (backend
cuda auto-sélectionné). Le connecteur `LMCacheConnectorV1` (LRU interne,
plus de pruneur externe) est donc le **candidat industriel de la prochaine
itération** — mais basculer de connecteur = revalider nvfp4, la survie au
restart, le comportement WSL2 : une **fenêtre d'éval dédiée** (méthode du
20/10), pas un flip en flux tendu. Mooncake (Kimi/Moonshot, FAST'25) reste
la référence architecture si on passe multi-moteurs. Le module déployé
aujourd'hui ne remplace PAS ce code industriel : il rebranche le signal de
fraîcheur (`touch()` sans appelant en v0.32.0) du tiering upstream qu'on
fait déjà tourner.

### Mesure — où les préfixes des sessions fourchent (→ issues flotte)

Census 3 h (419 requêtes Claude-Code-like, `body_head`) : **préfixe commun
à TOUTES = 143 octets (~35 tokens)**, toutes paires divergent avant 300 o.
Fourches nommées : **143 = paragraphe de mode Roo** (`Tu es Roo en mode
ask-simple/code-simple/orchestrator-simple`), **180 = variante de harnais**
(Agent SDK vs CLI), **287 = output style**. Toute différence dans le
premier paragraphe détruit tout le partage aval (outils, CLAUDE.md,
historique) — d'où l'option structurelle « base commune EN PREMIER,
mode/style à la FIN » plutôt qu'« harmoniser ».
Issues : **roo-extensions#4334** (remédiation harnais) + **claudish#640**
(jumelle, mesure au hub) + DM po-2025:claudish. Enjeu en $ : cache de prompt
Anthropic à 0,1× sur le socle partagé, prefix caching OpenAI ≥1024 tokens,
et re-prefill évité sur vllm-myia.

### Cycle 24/10 08:41Z — GATES LRU PASSÉES (2/2) + MYSTÈRE DES 400 RÉSOLU

**LRU en production — les deux gates différées du déploiement PASSÉES :**

1. **Reservice des anciens blocs** : `chunk_hits_total{tier="1:TouchOnHitFsTier"} = 406`
   en 25 min post-boot (boot 08:17:27Z), `prompt_tokens_cached_by_source{disk} =
   259 168 tokens` servis depuis le disque, `kv_offload_tiering_read_bytes_total =
   10,66 GB`. Le label du tier porte le nom de la classe — preuve que le module
   out-of-tree est bien le tier actif. Écritures 63,4 GB sur la même fenêtre
   (write-heavy conforme à la rétraction du 06:41Z).
2. **Preuve mtime par birth-time ext4** (le fichier baseline `/tmp/oldest_blocks_before.txt`
   était vide — capture ratée à 08:16Z, remplacée par la méthode plus directe) :
   sur 500 blocs à mtime récente, **111 sont nés AVANT le boot** (ex. né
   06:55:56Z, mtime 08:25:21Z) — impossible sans `utime()` : le hook touche au
   hit, le pruner oldest-mtime-first protège donc désormais les blocs en usage.
   Nouvelle baseline 8-plus-vieux posée (`/tmp/oldest_blocks_v2.txt`, CR-stripped).

**Santé post-deploy** : health 200 en 3,2 ms, 25 min up, 833 sondes OK, OOM 0,
préemptions **0** depuis boot, VRAM 21 095/20 240 (plage en charge), shm 8,1G/63G
(purgé au deploy), prefix-hit 95,7 % (17,13 M queries / 16,40 M hits), commit
hôte 79,1 % (marge 83,4 GB), G: OK, nbaudit ok — **vague 2 armée :
`subpath` basculé sur `19451:Image/`** (Audio/ n'a plus de livrables en attente).

**Le RESTARTING 08:16:53Z** du watchdog = streak BUSY 7/10 dont les compteurs
sont passés plats (p=0 g=0) PENDANT le recreate compose du deploy — la sonde
metrics voyait le moteur partir. Coïncidence des deux autorités, issue saine
(une seule indispo).

**⚠ Croissance du tier 38 GiB/h mesurée** : pruner 08:20:02Z a vu 110,3 GiB,
supprimé 276 fichiers/7,24 GiB (retour cap) ; à 08:45Z `du` = 119G. Rétention
~2,5 h au cap 96G. La croissance outpace la nuit (~21 GiB/h) — à suivre au
prochain cycle ; si soutenu, le tier churne mais la fenêtre de réutilisation
conversationnelle (~min) reste couverte d'un ordre de grandeur.

**★ MYSTÈRE DES 400 RÉSOLU — la capture `error_body` a attrapé la cause au
premier essai** (07:20:58Z, Bun, bb=926 908) :

```json
{"error":{"message":"This model's maximum context length is 262144 tokens.
However, your prompt contains at least 262145 input tokens, which exceeds
this limit even without any output tokens. (parameter=input_tokens,
value=262145)","type":"BadRequestError","param":"input_tokens","code":400}}
```

C'est la signature exacte chassée depuis la spec §2 : **window+1 = 262 145**.
Une session routée sur Swift dépasse la fenêtre **avant** son auto-compact —
l'auto-compact flotte est réglé à 263 000 > 262 144, le bandeau 262,1-263K ne
peut mécaniquement finir qu'en 400 (même famille que l'incident CoursIA-2 du
22/10 à 269 844 tok). 3× 400 sur la fenêtre 2h (07:07 bb=868K, 07:09 bb=466K —
corps de réponse vides, à qualifier — et 07:20 documentée), toutes UA Bun =
front hub, toutes `model=swift-1.5-27b`. Le remède n'est PAS côté moteur :
(i) auto-compact < plus petite fenêtre déclarée (~250K), (ii) règle #431
(router cette requête vers le cloud, jamais retry local). Rendu au user +
DM po-2025:claudish (this cycle). Les 401 restants (12) = clé VL morte
(Go-http-client, nuisance connue).

**Census 2h** : 405 req (~3,4/min = 205/h, en baisse vs 259/h) ; 273 req >100K
toutes du front hub (hairpin 90.65.170.144) — pas de re-prefill pathologique
par IP externe ; aucune nouvelle IP avec 200 (seul le hairpin + `?` direct).

### Cycle 24/10 10:41Z — moteur stable 2 h 09, ZÉRO 400, et deux mesures à ne pas surinterpréter

**Prod** : `StartedAt` inchangé 08:17:27Z (2 h 09), RC=0, health 200 en 9,1 ms,
1003 sondes OK, OOM 0, shm 8,1G/63G, 3 conteneurs Up. Deux `fail 1/2`
RECOVERED (10:20:17→10:22:17, 10:25:56→10:27:56) = famine prefill documentée,
moteur sain, zéro restart. VRAM **21 681 / 20 778** — 80 MiB au-dessus de la
plage de référence en charge (21 400-21 600), **1,3 GiB sous le seuil d'alerte
23 000** : à surveiller, pas une alerte. GPU 2 = CoursIA (8 449 MiB).

**★ Zéro 400 sur la fenêtre** (3 la précédente). `error_body` capture désormais
**20/20 des 4xx** : les 401 récurrents toutes les 6 min (Go-http-client, clé
morte connue) portent enfin leur motif `{"error":"Unauthorized"}` — la capture
non-2xx est complète, plus de 4xx muet.

**Deux mesures qui demandent un 3ᵉ point avant toute conclusion :**

1. **Hit préfixe incrémentiel 44,4 %** (85,9 M queries / 38,2 M hits sur 2 h)
   contre 92,3 % au 06:41Z et 95,7 % au 08:41Z. ⚠ Le 95,7 % du 08:41Z est
   **biaisé** (25 min post-restart, dominé par le re-jeu des mêmes préfixes) —
   même piège que la rétraction du 06:41Z. La comparaison honnête est
   92,3 % (4,6 req/min) → 44,4 % (6,0 req/min) : **la charge seule (+30 %) 
   n'explique pas −48 points**, l'hypothèse première est le **churn du tier**
   (pruner supprime 1 366 fichiers/cycle, ~35 GiB ; le tier tourne en ~1 h).
   Discriminant au prochain cycle : même charge sans restart → si 44 % tient,
   churn ; si ça remonte, artefact.
2. **Préemptions 52** (0 au 08:41Z, 8/2 h aux cycles précédents à charge
   moitié) — cohérent avec la charge doublée et des sessions 250K concurrentes
   (3 sessions pleines = 750K = tout le KV GPU). Pas d'action : les leviers
   (§5quater) sont déjà tous engagés (nvfp4, tier 8 GiB RAM + 96 GiB fs).

**Tier fs — lecture-dominé sur une fenêtre PLEINE, pas un re-jeu post-restart** :
+467 GB lus vs +205 GB écrits sur 2 h de trafic réel (**2,3:1**), contre 1:4,2
le 06:41Z. Mécanisme attendu du correctif LRU : les blocs touchés survivent aux
purges et resservent. **Ce qui manque pour le dire établi : un 3ᵉ point sur une
fenêtre sans restart** — même exigence que la rétraction du 06:41Z.

**Croissance du tier — la lecture 38 GiB/h du 08:41Z est CORRIGÉE à 17,9 GiB/h**
(pruner 10:20:03Z : 103 → 138,9 GiB en 2 h ; 1 366 fichiers supprimés, 35,8 GiB
au-dessus du plafond ; 0 erreur). Les 38 GiB/h étaient un **artefact de fenêtre
courte** (25 min) — *deux points ne font pas une pente*, appliqué une 2ᵉ fois à
ma propre mesure en 24 h. Rétention réelle ≈ 5 h au cap 96 GiB.

**Census 2 h** : 715 lignes, **6,0 req/min = 360/h** (+75 % vs 205/h) ;
695×200 / 20×401 / **0×400 / 0×5xx** ; 482 requêtes >100K **toutes** du front
hub (hairpin `90.65.170.144`, 506/506 en 200) — taille attendue d'un tour
Claude Code (le contexte entier est renvoyé), **pas** une signature de
re-prefill par elle-même ; aucune IP nouvelle avec 200.

**Reste du bilan** : condensation nominale (clients reconstruits 08:29/08:31,
0 échec, 0 repli cloud) ; nbaudit ok 10:06:02Z (vague 2 `Image/`) ; G: OK
(577 GB libres, 85 %) ; commit hôte 79,5 % (marge 81,6 GB) ; 1 WARN RSM
`[retirement #3782] lookup timed out — fail-open` (périmètre RSM, consigné).

### Addendum 10:45Z — TAXONOMIE DES 400 (12 occurrences sur 24 h) et correction d'une hypothèse

Le dépouillement horodaté (epoch + UTC + local) de **tous** les 400 du journal donne
deux familles **disjointes** :

| famille | critère | occurrences | corps réponse |
|---|---|---|---|
| **mur de contexte** | `model` parsé, body 875 K-1,01 Mo | 20:41:45, 23:47:27, 23:47:30, 00:06:21, 02:48:06, 02:48:16, 05:02:03, 07:20:58 (24/10) | JSON `maximum context length … 262144` (quand la capture est chargée) |
| **upload abandonné** | `model=None` + corps 467-868 K | 01:57:04, 07:07:23, 07:09:34 | **vide** |

**Le discriminant est `model=None`** : le middleware ne parse `model` qu'au dernier
chunk de requête (`more_body=false`). `model=None` ⇒ **le corps n'est jamais arrivé
complet** ⇒ uvicorn émet un 400 sans corps. Ce ne sont **ni des murs de contexte ni
des retries** — ce sont des abandons client en cours d'upload. Corroboré par le hub
(po-2025:claudish, DM 11:11Z) : **aucune ligne de mur côté hub à 07:06-07:10Z**, et
le « 868 K → 466 K » que j'avais lu comme un retry condensé est en réalité **le client
qui revient après compactage**.

**Correction formelle** : mon DM de 08:48Z proposait l'hypothèse « retry local
condensé ». Elle est **fausse** — retirée. Ce qui tient : #431 n'est pas en cause (la
marche haiku→Swift est unique, le 400 remonte au ContextGuard qui synthétise), et le
hub **apprend** un cap (`cap=229645`, short-circuit depuis 07:21:52Z).

**Fait vérifié côté moteur** : `GET /v1/models` déclare **`max_model_len = 262144`**
sur les deux noms servis. Le `280 000` du profil hub `vllm-myia` est donc une valeur
**figée côté hub**, pas une donnée du moteur — le remède robuste est de la **dériver
de `/v1/models`**. Risque documenté au hub : le cap appris vit en mémoire et est
**perdu à chaque recreate**, ce qui rouvre la bande 262,1-280k jusqu'au réapprentissage.

**Horloge** : le conteneur tourne en **TZ=UTC** (`local == utc`, pas +2) ; le mur de
07:20:58Z côté moteur correspond à la seconde près à la ligne du hub — discipline de
fuseau confirmée des deux côtés.

## Incident 24/10 10:45Z — arrêt de Docker Desktop : pas un crash vLLM, VM bloquée dans `sync(2)`

**Demande du user (11:25Z)** : réarmer le cron après le crash et le reboot, chercher si
le crash WSL/Docker vient de mes derniers changements (TouchOnHitFsTier 08:17Z,
`error_body`, plafond pruneur 96 GiB), et enquêter avec Maintenance.

**Cause de l'arrêt (VÉRIFIÉ, reconnue par Maintenance)** : à **10:45:00.907Z**, le
backend Docker Desktop reçoit `docker-desktop-cli POST /app/quit`, la commande
`docker desktop restart` de Maintenance (fenêtre #15157). Elle devait corriger un
`cgroup-parent` de `daemon.json` qui avait placé les 50 conteneurs, dont le moteur,
dans `coursia.slice/coursia-ci.slice` (memory.high 56 Gio, memory.max 66 Gio,
partagés avec la CI et qdrant). Le dump de goroutines de 10:45:30.96Z vient de la
minuterie de 30 s du handler `QuitDockerDesktop` (app.go:99). **Ce n'est pas un panic.**

**Arrêt du moteur : propre.** Il reçoit `[shutdown] API server: shutdown triggered`
à 10:45:03Z, alors qu'il servait normalement juste avant (KV 43-88 %, prefill 600 à
1 900 t/s). Il est sorti à 10:45:07.36Z, exit 0, soit **3,6 s** après le SIGTERM.
Les **39 conteneurs** sont tous sortis entre 10:45:04.0Z et 10:45:07.6Z, exit 0 ;
`claudish-sidecar` à 10:45:04.2Z malgré son StopTimeout de 120 s.

**Ce qui a bloqué la VM (VÉRIFIÉ, `vm/init.log`)** :

| heure (Z) | événement VM |
|---|---|
| 10:45:03.724 | `control: gracefully shutting down` → SIGTERM à dockerd |
| 10:45:15.50 | `dockerd stopped gracefully after 11.77s` |
| 10:45:15.80 | poweroff `all processes have shutdown` |
| 10:45:25.53 | `init` ERROR `timeout waiting for init services to stop` — goroutine 1 bloquée dans **`unix.Sync()`** (sync(2)) ← `poweroff.shutdown` (shutdown.go:56) |
| 10:47:03.667 | backend : `stopped waiting for VM to be ready to power off: context deadline exceeded` (120 s après 10:45:03.7) |
| 10:47:40 | relance ratée (`bootstrapping main distribution … timed out`) → reboot Windows du user à 11:00:55Z |

**Aucun conteneur n'a bloqué l'extinction.** C'est le `sync()` lancé avant
l'extinction qui n'est pas revenu, pendant plus de 108 s. Dans WSL2, `sync()`
s'applique à tout le noyau de la VM : il vide aussi l'ext4 de la distro Ubuntu,
où vit le palier fs, le VHDX qdrant et les montages 9p/drvfs vers Windows. **Le
palier fs reste donc un suspect légitime, mais les mesures ne le désignent pas.**
Données sales de la VM Ubuntu à 10:36Z : **27,9 Mo** (reclaim-wsl-memory.log de
Maintenance). `file_dirty` du cgroup moteur après reboot : 45 Ko. Aucun événement
disque côté Windows entre 10:20 et 10:58Z. Au reboot, le kmsg de 11:04:57Z montre
`EXT4-fs (sdg)/(sdf): recovery complete`, signe de journaux mal fermés.

**Comparaison avec l'extinction propre de 11:43Z** (redémarrage Maintenance, conteneurs
arrêtés d'abord à partir de 11:34:41Z) : dockerd sorti en 2,16 s, puis **`disks synced`
en 0,36 s**, VM prête aussitôt. **Cette comparaison ne tranche pas** entre deux causes :
- (a) des écritures encore en vol à 10:45, où le `sync()` démarrait 8 s après la
  sortie du dernier conteneur ;
- (b) un système de fichiers coincé, remis en état par le reboot Windows.
Pour trancher : `time sync` dans Ubuntu juste avant un futur stop.
**Leçon opératoire transmise à Maintenance** : sur ai-01, arrêter les conteneurs
écrivains **avant** `docker desktop stop`.

**Correction transmise à Maintenance** : les 96 GiB sont le plafond du palier
**disque**, pas de la RAM. Le palier RAM est fixé à 8 GiB. cgroup moteur mesuré à
11:3xZ : 16,3 Go (anon 6,5 + shmem 9,4 + cache ~0,1), pic 24,6 Go au boot, PSI 0,00,
events high/max/oom à 0 (vue conteneur ; la tranche parente n'est visible que de
l'hôte).

**Retour après le redémarrage de Maintenance** : StartedAt 11:45:10.56Z, **health 200
à 11:47:52Z** (boot 2 min 40, cache de compilation chaud). Génération réelle
« Quatre » en 0,48 s, KV 750 747, TouchOnHitFsTier rechargé, sidecars Up, `/dev/shm`
à 8,0 G avec 0 orphelin (purge inutile), palier fs intact (4 572 blocs, 113 G), VRAM
20 684 / 19 986 MiB. La sortie de `coursia-ci.slice` est à confirmer par Maintenance.

**Auto-correction** : j'avais présenté `MYIA_FS_TOUCH=0` comme un kill switch « sans
restart ». C'est **faux** : `_ENABLED` est lu une fois, à l'import du module, donc il
faut **recréer le conteneur**. Docstring de `lru_fs_tier.py` corrigée.

**Cron** : `64a58306` a survécu au reboot ; le doublon `9505c4a1` créé après le reboot
a été supprimé, il reste un seul cron de surveillance.

## Cycle 24/10 12:41Z — redémarrage par le plafond BUSY après 20 min de saturation, renvois client à ~400 s

**Ce qui s'est passé (watchdog, VÉRIFIÉ).** Trois épisodes depuis la génération moteur
de 11:45:10Z :
- **11:54:22→11:58:23Z** : premier `fail 1/2`, puis `WEDGE-BUSY 1/10` (p 46 226 → 254 381),
  puis `RECOVERED`. C'est le **premier BUSY→RECOVERED en vrai** de la v6 : rattrapage
  post-redémarrage sans relance du moteur.
- **12:06:59→12:09:00Z** : `fail 1/2` → `RECOVERED`.
- **12:10:55→12:30:59Z** : `fail 1/2` puis **10 cycles BUSY d'affilée**, compteurs en
  avance à chaque fois (p 8 371 844 → 10 248 447, soit +1,88 M tokens de prompt cache
  compris ; g 56 590 → 57 744, soit +1 154 tokens générés en 20 min, ~1 t/s). Au 10ᵉ :
  `RESTARTING (BUSY ceiling 10 reached ~5min — anti-drift fallback)`. Arrêt de l'API
  12:32:30Z, StartedAt 12:32:33.88Z, route prête 12:34:32Z, soit **~3 min 40 sans moteur**.

**Correction de durée — le plafond fait ~20 min, pas ~5.** En état WEDGE, un cycle dure
`GEN_TIMEOUT` 90 s + `INTERVAL` 30 s = 120 s ; 10 cycles = **~20 min** (mesuré :
12:12:55 → 12:30:59). Le « ~5 min » du message et de l'arbitrage Q27 vient d'un calcul sur
`INTERVAL` seul. Le plafond est donc 4× plus tolérant qu'annoncé ; le texte du message
reste à corriger au prochain recreate du watchdog.

**État moteur pendant la fenêtre (log par minute, 12:07→12:32Z)** : Running 5-7, Waiting
1-6, Deferred 2-6, `KV fetch: 1-2 waiting to start` presque en continu, KV en dents de
scie 67-95 %, génération ~1 t/s. Environ une grosse requête atteint son premier token
toutes les ~5 min (rafales `pp` 17-21 K t/s = ~200 K tokens comptés d'un coup). Hit
local 76 → 64 %, externe 43 → 24 %. Les préemptions de l'ancienne génération sont
perdues avec elle (compteur remis à 0 au boot).

**Lecture : surcharge par longueur de contexte, pas un blocage.** Les corps de 640 à
817 Ko pèsent ~180-230 K tokens (ratio mesuré le 24/10 : 3,53 o/token). Six requêtes de
cette taille en cours demandent ~1,2 M tokens de KV, contre **750 747** de capacité GPU.
Le moteur ne peut donc en tenir que 3 à 4 à la fois et charge/décharge le reste depuis
les paliers. Le débit de service (~1 grosse requête / 2-5 min) est inférieur au débit
d'arrivée : 49 corps > 100 Ko terminés entre 11:58 et 12:31Z, tous du hub (UA Bun,
x_forwarded_for = site).

**Renvois à l'identique à ~400 s (VÉRIFIÉ par empreinte du contenu).** Cinq corps
reviennent avec la même taille, le même début et la même fin :
- 816 600 o : 12:15:51, 12:22:42, 12:29:24 ;
- 747 393 o : 12:18:10, 12:25:03, 12:31:57 ;
- 641 539 o : 12:20:06, 12:26:50 ;
- 804 875 o : 12:20:53, 12:25:25 ;
- 725 781 o : 12:23:22, 12:30:09.
Le `ts` d'`error_sources.jsonl` est écrit à la **fin** de l'échange HTTP (après
`await self.app`, `error_source_capture.py:131-146`). Un intervalle entre deux fins
mesure donc la durée de la tentative suivante : **4 intervalles sur 5 font 402-414 s**.
Quelqu'un abandonne vers 400 s et renvoie la même requête, qui repart en queue. Ce n'est
pas l'`API_TIMEOUT_MS` du canon Claude Code (600 000 ms) ; l'émetteur du renvoi n'est pas
établi (hub ou client) → question posée à claudish.

**Abandon côté moteur.** Le middleware transmet `receive` tel quel (y compris
`http.disconnect`), il ne masque donc pas la déconnexion. Reste ouvert : uvicorn 0.54 /
starlette 1.8 détectent-ils la déconnexion **pendant le prefill**, avant le premier
octet ? L'instrument est `vllm:request_success_total{finished_reason="abort"}` : à 0
depuis 12:32 (aucune tentative n'a encore atteint 400 s). S'il reste à 0 alors que des
renvois réapparaissent, les tentatives abandonnées sont menées à terme pour rien.

**Ce qu'a fait le palier fs après le redémarrage de 12:32Z (VÉRIFIÉ, 10 min).**
- Tokens de prompt servis depuis le disque : 1 229 632 (56 %). Depuis le GPU :
  729 552 (33 %). Calculés : 230 699 (11 %).
- Palier fs : 28,2 Go lus contre 12,3 Go écrits.
- Chunks : 1 075 hits fs sur 2 296 requêtes.
Le palier tient son rôle : il survit au redémarrage et sert la majorité du rattrapage.

**Après le redémarrage, 12:32→12:48Z** :
- 28 requêtes terminées. Moyennes : file 47,6 s, prefill 14,8 s, bout en bout 124 s.
- 3 préemptions. KV entre 72 et 100 %. Running 3-4, Waiting 2-4.
- Sondes `OK` mais lentes (espacées de 64 à 80 s).
- Condensation : disjoncteur ouvert à 12:18-12:23Z, repli cloud réussi. C'est la
  dégradation prévue.

**Coût et bénéfice du plafond dans ce régime.** Il a sauté trois fois aujourd'hui
(02:09, 07:09, 12:30Z), à chaque fois avec des compteurs en avance. Coût mesuré :
- ~3 min 40 sans moteur ;
- caches GPU et RAM vidés : le hit local passe de 64 % à 25-30 % ;
- requêtes en vol coupées.
Bénéfice : aucun mesuré, car redémarrer ne réduit pas la charge qui arrive. Le choix
reste à l'utilisateur : registre Q29.

**Census 2 h (fenêtre de 95 min)** : 267 requêtes, ~2,8/min (contre ~6/min au cycle
précédent).
- Statuts : 252 × 200, 15 × 401 (clé VL morte, sondeur connu `108.165.33.236`). Aucun
  400 ni 5xx.
- Corps : 135 entre 100 Ko et 1 Mo. C'est la longueur des contextes qui sature, pas le
  nombre de requêtes.
- IP externes avec des 200 : site et web1 seulement, aucune nouvelle.

**Hôte** : boot Windows 11:01:38Z, commit 65,6 % (marge 136 Go), C: 603,8 Go libres,
`/dev/shm` 16 G (26 %), VRAM 21 059 / 20 370 MiB.

## 24/10 14:08Z — watchdog v6.1 : plus de redémarrage quand les compteurs avancent (Q29 = b)

**Arbitrage utilisateur, 24/10 ~14:05Z** : « OK pour b ». Un moteur dont les compteurs de
tokens avancent n'est plus redémarré, quelle que soit la durée de la surcharge. On
redémarre seulement quand les compteurs sont plats (vrai blocage) ou quand le moteur ne
répond plus.

**Ce qui a changé dans `medium-swift15-27b-fstier.yml`** (service watchdog uniquement) :
- Le bloc du plafond `BUSY_MAX` ne redémarre plus. À chaque multiple de `BUSY_MAX`
  cycles BUSY, il écrit une ligne `BUSY-LONG ALERT` (durée estimée = cycles × 2 min).
- Bandeau `v6.1`. Il indique la vraie durée d'un cycle en état WEDGE : ~2 min
  (GEN_TIMEOUT 90 s + INTERVAL 30 s). Le plafond de 10 cycles valait donc ~20 min, et non
  ~5 min comme on l'avait écrit dans l'arbitrage Q27.
- Inchangés : le redémarrage sur compteurs plats et les chemins ENGINE-HUNG / ENGINE-DOWN.

**Validation avant déploiement** :
- Script extrait du yml avec `$$`→`$`, puis `sh -n` : OK.
- Banc simulé (`.tmp/wd_sim.sh`, faux `curl`/`docker`/`sleep`) :
  - compteurs qui avancent : aucun appel docker, `BUSY-LONG` aux cycles 10 et 20 ;
  - compteurs plats : `docker restart` appelé.
- `docker compose config -q` : OK. Le dry-run ne recréait que le service watchdog.

**Déploiement** : `up -d --no-deps watchdog-swift15-27b` à 14:08:23Z. Le `StartedAt` du
moteur n'a pas bougé (12:32:33Z avant et après) et RC vaut 0. Première sonde à 14:08:27 :
`WARMUP decode=000`. La grâce de 120 s a été consommée sans être comptée comme un
blocage. C'est le comportement attendu sur un moteur saturé.

**État à 14:10Z** : 1 h 38 sans redémarrage, mais toujours en surcharge.
- Running 4, Waiting 7, KV 99,5 %.
- 58 préemptions depuis 12:32Z.
- Entre 12:32 et 14:08Z, 3 `fail 1/2`, tous suivis de `RECOVERED`.
- Le palier disque sert ~80 % des tokens de prompt depuis le redémarrage.

Le remède à la surcharge reste l'admission côté hub : il entre plus de contextes longs
que les 750 747 tokens de KV n'en tiennent.

**Deux mesures ouvertes, relayées à claudish** :
1. Un 400 à 13:29:42Z : 914 723 octets, `input_tokens=262145`, soit la fenêtre + 1. Il
   arrive après le recreate du hub (Gate 5b, 12:37Z), ce qui en fait un critère possible
   de #651 (plafond de contexte appris perdu au recreate).
2. Compteur d'abandons toujours à 0, alors que 4 corps ont été renvoyés à l'identique
   après 12:32Z. Deux hypothèses restent ouvertes : les originaux ont abouti, ou la
   déconnexion n'est pas détectée pendant le prefill.

### 24/10 14:13Z — le compteur d'abandons ne voit pas les déconnexions client

**Question** : quand un client se déconnecte, vLLM annule-t-il la requête, y compris si
elle attend encore une place dans le KV ? claudish voyait des « fantômes ». Les clients
renvoient le même corps toutes les ~287 s, alors que les entrées de fin côté moteur sont
espacées de 402 à 414 s, et `request_success_total{finished_reason="abort"}` reste à 0.

**Sonde** (`.tmp/abort_probe.sh`) : deux requêtes à prompt court (stream puis non-stream)
envoyées sur un moteur saturé (Waiting 6-7), avec un client qui abandonne au bout de 6 s.
- Le middleware enregistre la fin de chaque échange à 14:13:13Z et 14:13:19Z,
  c'est-à-dire **à la seconde même de la déconnexion**. Le handler HTTP rend la main
  immédiatement, même pour une requête encore en file.
- Le compteur `abort` reste à 0 après ces deux abandons.

**Source v0.32.0** :
- `async_llm.py:779-781` et `:1045-1047` : sur `CancelledError`, appel de
  `self.abort(request_id, internal=True)`.
- `output_processor.py:552` (`abort_requests`) : retire l'état de la requête et émet une
  sortie `FinishReason.ABORT`, sans passer par l'enregistrement des stats de fin. Ce
  chemin n'alimente donc pas `request_success_total`.

**Conclusion** :
- Le compteur `abort` est **aveugle aux déconnexions client**. Le « abort=0 » du cycle de
  12:41Z ne mesurait rien.
- vLLM annule bien à la déconnexion, y compris une requête qui attend une place dans le
  KV.
- Si des requêtes restent ~2 min dans le moteur après le départ du client, c'est que la
  connexion **hub → vLLM** est restée ouverte. La question passe donc côté hub : une
  déconnexion client y annule-t-elle la requête amont ?

## Cycle 24/10 14:41Z — crash moteur 14:32:09Z sur un bug amont du tiering, IP fleet inconnue

**Crash** : `AssertionError: Chunk … not found in cache` (`cpu/manager.py:221`
`_prepare_load`), appelé par `scheduler.py:1289` → `update_state_after_alloc` →
`tiering/manager.py:588 prepare_load` → tier primaire CPU. EngineCore mort
(`EngineDeadError`), 16 requêtes en 500, Docker relance le conteneur (RC 0→1). Ce n'est
pas le watchdog : il était au streak BUSY 8 avec des compteurs qui avançaient, et v6.1 ne
redémarre plus dans ce cas. Ce n'est pas autoheal non plus : RC a monté, et le label
autoheal=False est en place.

**Mécanisme, côté amont** (PR vllm#60729, défaut n°2 « éviction après lookup ») :
- `lookup()` déclare un bloc présent dans le tier RAM, mais ne l'épingle pas.
- Dans la même passe du scheduler, une promotion depuis le tier fs (déclenchée par le
  `lookup()` d'une autre requête) évince ce bloc pour faire de la place.
- `prepare_load()` affirme alors que le bloc est présent, et l'assertion tue le moteur.

Les conditions sont réunies ici : tier RAM primaire de 8 GiB toujours plein, beaucoup de
hits fs (~50 % des tokens de prompt passent par `external_kv_transfer`), saturation.
- Ce cas est rapporté par #60729 (deux fois en prod, tiering CPU + fs, v0.30.0) et par
  #54914 (v0.28/v0.29). Ces rapports utilisaient tous DSpark ou MTP3.
- La PR #62615 corrige le même ordre de lookup/épinglage/promotion, mais seulement pour le
  chemin P2P.
- Aucun correctif n'existe pour le chemin scheduler.
- `kv_load_failure_policy=recompute` ne couvre pas ce cas, car l'assertion part avant
  toute tâche de chargement.

**TouchOnHitFsTier n'est pas en cause** : son `lookup()` rend le résultat du parent sans
le modifier, et la trace passe par le tier primaire CPU. Les promotions, elles, sont le
comportement normal du tiering amont avec n'importe quel tier secondaire.

**Notre point de données, posté en amont** :
[vllm#60729 c.6385564912](https://github.com/vllm-project/vllm/pull/60729#issuecomment-6385564912).
C'est le premier rapport sans décodage spéculatif. Il écarte le défaut n°1 (couverture
MTP) et pointe vers le n°2.

**Coût de l'incident** :
- ~2,5 min sans moteur : 14:32:09Z → première génération réussie à 14:34:40Z (compile
  cache chaud, tier fs intact).
- Caches GPU et RAM vidés. Dans les 10 premières minutes, 90 % des tokens de prompt sont
  quand même servis depuis le cache : 41 % GPU, 49 % tiers externes.
- Surcharge revenue dès 14:38Z. Le watchdog est en BUSY et ne redémarre pas, conformément
  à Q29=b.
- Premier crash de cette signature en ~3 jours de profil fs (déployé le 21/10 19:15Z).
  `grep 'not found in cache'` sur le journal disponible ne trouve que ce crash.

**Leviers** (décision utilisateur, registre Q30) :
- (a) accepter et surveiller ;
- (b) tier RAM primaire 8 → 24 GiB : moins d'évictions dans le primaire, donc une
  probabilité plus faible, mais l'effet n'est pas mesuré ; coût ~16 Go de commit ;
- (c) retirer le tier fs, ce qui supprime le déclencheur mais aussi le palier qui sert la
  moitié du rattrapage.

Un patch local du gestionnaire CPU est écarté : ce serait un arbre de patchs, contraire à
la préférence stock/industriel.

**IP inconnue avec des 200 : `212.133.41.47`** (13:01, 13:07, 13:21Z).
- Trois requêtes `OpenAI/JS 4.104.0` avec la clé MEDIUM (empreinte census `be312daf7c1c`),
  via l'URL publique.
- Contenu : prompts de condensation RSM de nos propres dashboards (mentions ai-01 et
  po-2024).
- RDAP RIPE : `212.133.41.0/24` = DXC TECHNOLOGY, FR (enregistré via Level3).
Lecture : une instance RSM de la flotte qui sort par un réseau d'entreprise. Ce n'est pas
une intrusion, mais l'IP n'est réclamée par personne. Elle va au registre Q31 et une
demande de réclamation est postée sur global.

**Census 2 h** : 425 requêtes (~3,6/min).
- Statuts : 390 × 200, 18 × 401, 16 × 500 (tous à 14:32:09, le crash), 1 × 400 (13:29:42Z,
  fenêtre + 1, déjà relayé).
- Corps : 256 entre 100 Ko et 1 Mo.
- Sondes ZOLTRAAK (`116.202.50.2`) et sondeur `108.165.33.236` : 401 uniquement.

**Hôte et santé** :
- Commit 67,4 % (marge 129 Go). VRAM 20 934 / 19 990 MiB.
- `/dev/shm` purgé de 8,1 Go d'orphelins de la génération morte (17G → 8,0G).
- Condensation en repli cloud pendant la saturation (disjoncteur), comme prévu.
- nbaudit ok (vague 2 Image/). G: 85 %, écriture OK.

## Cycle 24/10 16:41Z — 2ᵉ crash du même bug amont, redémarrage à tort par le watchdog (corrigé, v6.2), 56 % de renvois identiques

**Deux redémarrages depuis le cycle de 14:41Z.**

1. **15:18:04Z : redémarrage déclenché à tort par le watchdog v6.1.** Il était en BUSY
   depuis 14 cycles (le dernier, 15:16:04, montrait `p 6167402->6528046`). Au cycle
   suivant, la lecture de `/metrics` a dépassé son `--max-time 5`. `read_counters` a alors
   imprimé `0 0` : awk termine sur des variables vides, que `%d` rend à 0. Ce `0 0`
   ressemblait à des compteurs plats, donc à un vrai blocage, d'où le `docker restart`
   d'un moteur qui travaillait. Les 11 requêtes en vol ont reçu un 500 (10 du hub + la
   sonde), et les caches GPU et RAM ont été vidés.
   C'est un trou dans la mise en œuvre de Q29=b : le repli « métriques illisibles →
   redémarrage » datait de la conception v6, avant b. À 16:47Z, `/metrics` répond en
   8-10 ms : la lenteur était passagère, liée à la charge.
2. **15:35:33Z : 2ᵉ crash `AssertionError: Chunk … not found in cache`**, avec une trace
   identique à 14:32:09Z (`scheduler.py:1289` → `offloading/scheduler.py:1256` →
   `tiering/manager.py:588` → `cpu/manager.py:221`). Juste avant :
   `Running 4, Waiting 7, Deferred 5, KV fetch: 1 waiting to start`.
   Docker a relancé le moteur (RC 0→1 ; le `docker restart` de 15:18 avait remis RC à 0).
   Container StartedAt 15:35:37Z, serveur prêt à 15:37:47Z, soit ~2 min 15 s sans service
   et 6 × 500 (5 du hub + la sonde).
   Le crash survient 15 min après le redémarrage de 15:18. Un cache vidé déclenche une
   ruée de promotions fs→RAM, exactement les conditions de la course. Le lien de cause
   est SUPPOSÉ, pas mesuré.

**Watchdog v6.2** (`medium-swift15-27b-fstier.yml`) :
- `read_counters` passe à `--max-time 15` et imprime `-1 -1` quand les deux compteurs ne
  peuvent pas être lus.
- Au 2ᵉ échec de décodage, une lecture illisible (maintenant, ou au snapshot du 1ᵉʳ
  échec) donne `WEDGE-UNKNOWN` : pas de redémarrage, le snapshot est repris dès qu'une
  lecture redevient valide.
- Redémarrage seulement après 3 cycles illisibles de suite (~6 min, décodage toujours en
  échec, `METRICS_KO_MAX=3`), ou sur compteurs plats comme avant.
- Le message de redémarrage dit désormais laquelle des deux causes l'a déclenché.

Validation :
- Script extrait du yml (`$$`→`$`), `sh -n` OK.
- Banc `.tmp/wd_sim2.sh` (faux `curl`/`docker`/`sleep`), 5 modes :

  | Mode | Comportement observé |
  |---|---|
  | compteurs qui avancent | BUSY, aucun appel docker |
  | compteurs plats | `docker restart` |
  | `/metrics` toujours KO | UNKNOWN 1/3, 2/3, restart au 3ᵉ |
  | KO une seule fois au 2/2 | UNKNOWN puis BUSY |
  | snapshot KO au 1/2 | UNKNOWN puis BUSY |

- `docker compose config -q` OK ; le dry-run ne recrée que le watchdog.

Déploiement : `up -d --no-deps watchdog-swift15-27b` à 16:44:48Z. StartedAt moteur
inchangé (15:35:37.876Z avant et après), RC=1 inchangé. Première sonde à 16:44:54 :
`OK decode=200`.

**Amont.** #62615 (« Pin batch lookup HITs before secondary-tier promotions ») écrit
« Only in P2P discovery mode ». Lu dans le code v0.32.0 du conteneur :
- `offloading/scheduler.py` (L687 parcours préfixe, L724 parcours fenêtre glissante)
  appelle `manager.lookup(key)` clé par clé ;
- un HIT secondaire passe par `_initiate_promotion()` → `primary_tier.prepare_write([key])`,
  qui peut évincer un bloc primaire non épinglé déjà compté HIT par le même parcours ;
- `prepare_load()` asserte ensuite sur ce bloc.

C'est la forme exacte de leur cas d'échec, sur le chemin scheduler. Point de données
posté : [vllm#62615 c.6386878540](https://github.com/vllm-project/vllm/pull/62615#issuecomment-6386878540).
Il demande d'appliquer le même ordre (`probe_batch` → épinglage → `promote_batch`) au
parcours du scheduler. `kv_load_failure_policy=recompute` ne couvre pas ce cas : l'assert
part du scheduler, avant tout chargement.

**Q30.** Le seuil « 2ᵉ crash en 7 jours » est franchi en 63 min : la recommandation passe
à (b), tier RAM 8 → 24 GiB, effet non mesuré. Un contexte de 200 K tokens fait ~4,6 GiB à
~23 Ko/token (mesure fs du 20/10, nvfp4). 8 GiB en tiennent moins de deux, 24 GiB environ
cinq. Décision utilisateur, rien d'appliqué.

**La saturation s'auto-entretient par les renvois.** Mesure depuis le boot 15:37:47Z, à
~16:50Z (72 min) :
- Hub (`Bun/1.3.14`) : **72 soumissions pour 32 corps distincts, soit 40 renvois
  identiques (56 %)**. Signature : taille + 200 derniers octets de tête et de queue.
- Copies par corps : 20 corps en 1 exemplaire, puis 4×2, 2×3, 1×4, 1×5, 2×6, 1×7, et
  **un corps soumis 10 fois**. Les 32 corps distincts font tous plus de 100 Ko.
- Écart entre copies (fin d'échange à fin d'échange) : médiane 198 s, p90 603 s, max
  681 s ; 10 copies à moins de 60 s de la précédente.
- Moteur : `request_success_total` donne 24 `stop` + 18 `length` (les sondes de 24 tokens
  finissent en `length`), tous clients confondus. Le census, lui, compte 72 + 11 + 43
  réponses 200.
- **Un 200 du census ne veut donc pas dire « servi »** : un flux SSE envoie son en-tête
  200 avant le premier token, et un abandon par déconnexion n'entre pas dans les
  compteurs de fin (PR #172).
- Mécanisme côté hub (réponse claudish 14:50Z, `proxy-server.ts:1778`, épinglé W16) :
  - une déconnexion client avant le premier octet est indétectable ;
  - le seul plafond en amont est le watchdog du premier événement, à 300 s ;
  - le client renvoie, et la requête renvoyée repart en fin de file.
- Débit moteur pendant ce temps : génération ~1 t/s la plupart des intervalles de 10 s,
  avec 4-7 requêtes en cours et 3-7 en attente. Les étapes sont dominées par des
  morceaux de prefill de 8 192 tokens, à ~1,5 K t/s sur le dense 27B. Pics de 40-113 t/s
  quand aucun prefill n'est en vol.
- Relayé à claudish pour l'issue d'admission en tokens.

**Census 2 h** : 240 requêtes (~2/min, contre 3,6/min au cycle précédent).
- Statuts : 219 × 200, 17 × 500 (11 à 15:18:32-34Z, redémarrage watchdog ; 6 à
  15:35:33-34Z, crash), 4 × 401 (`108.165.33.236`, clé VL morte), **0 × 400**.
- Clés : `be312daf7c1c` (MEDIUM) ×236, `1f7f6080cb65` (VL morte) ×4.
- IP en 7 h :
  - aucune IP nouvelle avec des 200 ;
  - `66.249.79.32` (plage Googlebot) : 1 requête, 0 × 200 ;
  - `212.133.41.47` : toujours 3 requêtes au total, aucune depuis 13:21Z (Q31).

**Q31.** 4 sièges se sont exclus par mesure de leur sortie WAN : po-2024, po-2025, po-2028
(`90.65.170.144`) et web1 (`37.187.180.135`, VPS OVH). Aucune réclamation.
po-2025 signale aussi, côté hub, des requêtes `swift-1.5-27b` avec l'UA
`open-code-review/v1.12.13` depuis `4.150.181.241` (plage Azure FR, peut-être un runner
CI). Invisible côté moteur (sortie hairpin du hub) ; c'est au census par clé de claudish
de le trancher.

**Cache.** Depuis le boot : hit préfixe GPU 17,7 %, externe 41,4 % (log moteur 16:48Z).
Préemptions : 35 depuis 15:37Z. KV 72-99 %.

**Hôte et santé** :
- Commit 68,7 % (marge 124 Go). VRAM 21 779 / 20 976 MiB, 1,2 GiB sous l'alerte.
- `/dev/shm` purgé : 8 orphelins des deux générations mortes, dont 2 × 8 GiB de mmap du
  tier (24G → 8,1G).
- Pruneur 16:20Z : 97,6 GiB pour un cap de 96, 67 fichiers supprimés, 0 erreur.
- Condensation en repli cloud de 15:21 à 15:31Z, pendant les redémarrages (prévu).
- nbaudit ok (vague 2 Image/). G: 85 %, écriture OK. Prouveur : aucune passe.

## 24/10 18:37Z — tier RAM 8 → 24 GiB (Q30=b, GO user) après 5 crashs du bug amont ; CORRECTION du cycle 16:41Z

**Correction : le redémarrage de 15:18Z était un crash, pas une erreur du watchdog.** Le log moteur
porte `AssertionError: Chunk … not found in cache` à **15:18:32Z** (EngineCore pid 108), avec la même
trace que les autres. Le watchdog horodate sa ligne **en début de cycle** (`TS=` avant une sonde de
décodage pouvant durer 90 s) : son « 15:18:04 RESTARTING » a été écrit après le retour de la sonde,
donc **après** le crash, sur un moteur déjà mort. Les compteurs illisibles venaient du moteur mort, et
les 11 × 500 de 15:18:32-34Z sont les victimes du crash. La v6.2 (PR #175) reste une protection
valable (une lecture ratée ne doit pas suffire à redémarrer), mais elle ne corrige pas un incident
réel de ce jour. **Leçon : une heure de watchdog date le début du cycle ; dater un redémarrage sur
le log moteur, jamais sur la ligne du watchdog.**

**Bilan du 24/10 : 5 crashs, même assert.** 14:32:09, 15:18:32, 15:35:33, 17:10:07 et 17:50:10Z.
- RC 1 → 3 sur les deux derniers (relances Docker). Le watchdog n'a rien redémarré : il était en
  BUSY-LONG à 17:34 et 18:26.
- 500 par crash : 16, 11, 6, 2, 11.
- **La même clé de bloc** (`b'\xc7\xa3\x04\t>\xe6…\x03'`) a fait planter le moteur à 15:35:33 **et**
  17:50:10 : le déclencheur se répète sur un même préfixe. Lien avec les renvois identiques du hub
  SUPPOSÉ, non mesuré.
- Côté utilisateurs : une utilisatrice externe (clé scopée, sans repli cloud) signale des 502 via
  `models.myia.io` cet après-midi. Les heures coïncident avec les crashs ; non vérifié côté hub.

**État amont (lu 18:40Z, REST) :** dernière release `v0.32.0` (18/10), celle que nous servons.
Aucun correctif publié ni fusionné sur main :
- #54914 (issue, même assert, DeepSeek-V4 sur H100, ouverte depuis septembre) ;
- #60729 (PR, diagnostic seulement : meilleur message d'erreur) ;
- #62615 (PR, la bonne forme : épingler les HIT avant les promotions ; couvre le mode P2P
  seulement) ;
- #50014 / #49952 (PR, promotions qui s'évincent entre elles ; voisin, pas le même mécanisme).
Toutes ouvertes.

**Changement appliqué** (`medium-swift15-27b-fstier.yml`) : défaut `KV_OFFLOAD_GB_FSTIER` 8 → 24.
- `.env` ne porte pas la variable ; `docker compose config -q` OK ; le dry-run ne recrée que le
  moteur.
- Annonce sur global + workspace-vllm avant le geste.
- Commit hôte avant : 68,0 % (marge 126 Go). `/dev/shm` avant : 17G/63G.
- Recreate `up -d --no-deps vllm-medium-swift15-27b` à 18:37:18Z, StartedAt 18:37:28Z.
- **Critère d'échec :** un nouveau crash du même assert après ce boot → recommander (c), retirer le
  tier fs, seule option qui supprime le mécanisme (plus de promotion fs → RAM).

## 24/10 18:49Z — image overlay `vllm-openai-v0320-tierpin:v1` : notre correctif du bug amont (GO user « toute la séquence »)

**Pourquoi une image dédiée.** Aucun correctif amont n'est publié ni fusionné (voir ci-dessus), et le
tier RAM plus grand ne fait que réduire la probabilité. Le user a demandé un correctif et une image
« le temps que ça lande dans main », puis donné son GO pour toute la séquence (correctif, tests,
image, redémarrage).

**Mécanisme lu dans le code v0.32.0** (`vllm/v1/kv_offload/tiering/manager.py`,
`cpu/manager.py`) :
- `TieringOffloadingManager.lookup()` rend `HIT` pour un bloc du tier RAM **sans l'épingler** :
  le scheduler ne l'épingle que plus tard, dans `update_state_after_alloc` → `prepare_load`.
- Un `lookup()` suivant, **dans le même pas de scheduler**, qui trouve un bloc seulement sur le tier
  fs lance une promotion : `_initiate_promotion` → `primary_tier.prepare_write([key])`.
- `CPUOffloadingManager.prepare_store` ne protège de l'éviction que `set(keys)` (la clé promue) :
  l'éviction LRU peut prendre le bloc déjà compté HIT, puisqu'il est encore à `ref_cnt == 0`.
- `prepare_load` trouve alors un bloc absent : `AssertionError: Chunk … not found in cache`
  (`cpu/manager.py:221`), et le moteur meurt.
- Chemins atteignables depuis le scheduler (pas seulement en P2P, que couvre la PR #62615) :
  la boucle de bord de queue partielle dans `_lookup` rend `complete_hit` même après des
  promotions ; la marche en fenêtre glissante continue après un MISS qui remet
  `pending_in_window` à zéro.

**Correctif (2 fichiers, `configs/docker/overlay_v0320_tierpin/PATCH.diff`).**
- Le gestionnaire de tiers retient les HIT RAM rendus pendant le pas courant (`_step_hit_keys`).
- Il les passe en `extra_protected` au `prepare_write` de la promotion. `CPUOffloadingManager`
  accepte ce paramètre et l'unit à la clé promue via une vue d'appartenance sans copie (les
  politiques d'éviction ne font que `key in protected`).
- L'ensemble est vidé à la fin de `on_schedule_end()` et dans `reset_cache()`.
- Si aucun bloc libre ne reste, `prepare_write` rend `None` : la promotion échoue, le bloc est
  compté MISS et sera recalculé. Plus de crash.

**Tests** (dans un conteneur jetable de l'image de base, `overlay_v0320_tierpin/tests/`) :
- sur le stock, `test_promotion_does_not_evict_a_hit_reported_this_step` lève **l'assert de prod
  mot pour mot** : le test reproduit le crash ;
- avec le correctif, les 3 tests de régression et les **113 tests amont v0.32.0**
  (`tiering/test_tiering_offloading.py`, `cpu/test_manager.py`) passent : **116/116** ;
- mêmes résultats sur l'image construite.

**Image.** `FROM vllm/vllm-openai@sha256:befccf0e…` (le digest de la release v0.32.0), deux
`COPY`, un `compileall` et une assertion de build qui vérifie la présence du correctif.
Image `vllm-openai-v0320-tierpin:v1`, `sha256:391801291d8c…`.

**Déploiement.**
- Profil `medium-swift15-27b-fstier.yml` : `image: ${VLLM_IMAGE_SWIFT15:-vllm-openai-v0320-tierpin:v1}`
  (`.env` ne porte pas la variable).
- Recreate `up -d --no-deps vllm-medium-swift15-27b` à 18:49:28Z, StartedAt 18:49:34Z, health 200
  à **18:52:50Z** (3 min 16, cache de compilation chaud).
- Gates : génération réelle « Quatre » ; `_step_hit_keys` présent ×5 dans le source chargé par le
  moteur ; KV **750 747** inchangé ; tier RAM 24 GiB, tier fs `TouchOnHitFsTier` chargé dans les
  deux process ; VRAM 19 902 / 18 938 MiB ; RC 0.
- `/dev/shm` : 48G (77 %, au-dessus du seuil 45G) → purge bornée au StartedAt, **1 fichier** (le
  mmap de 24 GiB de la génération 18:37Z) → **24G, 39 %**.

**Rollback** : `VLLM_IMAGE_SWIFT15=vllm/vllm-openai:v0.32.0 docker compose -f
myia_vllm/configs/docker/profiles/medium-swift15-27b-fstier.yml --env-file myia_vllm/.env up -d
--no-deps vllm-medium-swift15-27b`.

**Critère d'échec.** Un nouveau `Chunk … not found in cache` après 18:49:34Z signifie que le
correctif ne couvre pas tous les chemins : recommander alors (c), retirer le tier fs.

**Retrait de l'image** dès qu'une release amont porte un correctif équivalent (suivre #62615,
#60729, #54914). Le correctif est proposé en amont (commentaire avec le diff).

## 24/10 20:01Z — Q32 : `--no-scheduler-reserve-full-isl` retiré (GO user « Go », ~19:58Z)

**Constat.** Après le correctif tierpin, plus d'assert, mais le moteur étouffait sous charge :
**66 préemptions en ~66 min** (génération 18:49Z), KV GPU ~95 %, fenêtres de décodage sous
1 tok/s, timeouts de condensation. 5-6 conversations de ~200K tokens étaient admises en même
temps pour 750 747 tokens de KV, puis se préemptaient mutuellement (re-prefill en boucle).

**Cause.** Le profil portait `--no-scheduler-reserve-full-isl`. Le défaut vLLM (`True`) n'admet
une requête en attente que si **son prompt entier** tient dans le KV
(`allocate_slots(full_sequence_must_fit=…)`). Le scheduler est FCFS avec blocage en tête de file :
la première requête qui ne tient pas arrête l'admission du pas. Désactivé, il suffit que la
**1re tranche** (8192) tienne, et la régulation se fait par préemption. Le flag vient de l'import
1:1 de la config canonique Genesis le 16/05 (commit `e425dc66ca`, prévue pour 2 séquences
simultanées). Avec le KV de 1,2M et 2-7 % d'occupation de l'époque, le garde-fou ne jouait jamais.
Il n'a jamais été réévalué sur Swift.

**Ce qu'on attend du défaut.** Les requêtes en surnombre **attendent en file**, contexte au chaud
dans les tiers RAM/fs, au lieu d'entrer et de se préempter. Le débit par requête baisse, mais on
évite l'effondrement (arbitrage user : « tout le monde attende un peu et que la vitesse soit
diminuée disons de moitié … plutôt que divisée par cent »). Le levier suivant reste en réserve,
**non appliqué** (un changement à la fois) : `--watermark`, une fraction de blocs gardée libre à
l'admission (défaut 0.0).

**Déploiement.**
- Profil : ligne retirée + commentaire d'en-tête. `docker compose config -q` OK, 0 occurrence dans
  le rendu.
- Snapshot avant : `.tmp/pre_q32_metrics.txt` (génération 18:49Z, ~66 min). Préemptions 66,
  succès stop 128 / length 49, 0 abort, 0 error.
- Recreate `up -d --no-deps vllm-medium-swift15-27b` à 20:01:47Z, StartedAt 20:01:52Z, health 200
  à **20:04:54Z** (3 min, cache de compilation chaud).
- Gates : `scheduler_reserve_full_isl` absent des « non-default args » ; génération réelle
  « Quatre » ; KV **750 747** ; 0 `not found in cache` ; VRAM 20 488 / 19 562 MiB ; RC 0.
- `/dev/shm` 48G (77 %) → purge bornée au StartedAt, 7 fichiers, 24,63 GiB → **24G, 39 %**.

**Mesure à faire** (cycles suivants, à charge comparable) : préemptions ≈ 0, aucune fenêtre sous
1 tok/s, pas de hausse des 500, temps d'attente en file (`vllm:request_queue_time_seconds`).

**Rollback** : remettre la ligne `--no-scheduler-reserve-full-isl \` après `--async-scheduling \`,
puis `docker compose -f myia_vllm/configs/docker/profiles/medium-swift15-27b-fstier.yml --env-file
myia_vllm/.env up -d --no-deps vllm-medium-swift15-27b`.

## Cycle 24/10 20:41Z — premières mesures après Q32, trous de décodage résiduels expliqués

**État.** health 200 (3 ms), RC 0, StartedAt 20:01:52Z, OOM 0, **0 `not found in cache`** depuis
le boot overlay de 18:49Z (deux générations). VRAM 21 473 / 20 552 / 45 MiB, `/dev/shm` 24G (39 %),
3 conteneurs Up. Watchdog depuis 20:01Z : 3 × `fail 1/2` récupérés (20:10, 20:18, 20:26Z),
1 BUSY, **0 restart**. Marge commit hôte **70,5 %** (278,5/395,3 Go). G: écriture OK (85 % plein).
nbaudit `ok:true`, 0 échec consécutif (vague `19451:Image/`).

**Q32, premiers chiffres (43 min, recharge post-restart incluse, trop tôt pour conclure).**

| | avant Q32 (génération 18:49Z, ~66 min) | après Q32 (20:01Z → 20:44Z, 43 min) |
|---|---|---|
| préemptions | 66 | **2** |
| requêtes terminées | 177 (2,7/min) | 149 (3,5/min) |
| génération | 164 820 tok (~42 tok/s moy.) | 126 046 tok (~49 tok/s moy.) |
| erreurs / abandons | 0 / 0 | 0 / 0 |
| tokens de prompt servis par cache | — | **91 %** (GPU 2,55 M · RAM 12,73 M · disque 1,33 M sur 18,24 M) |
| attente en file / TTFT / e2e (moyennes) | — | 21,3 s / 36,0 s / 74,4 s |

Le trafic n'est pas le même d'une génération à l'autre : ces deux colonnes indiquent une tendance
et ne valent pas un A/B. Deux points ne font pas une pente.

**Trous de décodage résiduels : mécanisme mesuré.** Sur les 189 fenêtres actives de 10 s depuis
le boot, **38** ont produit moins de 1 tok/s au total avec 5-6 requêtes en cours. Le log affiche
alors P=0, le KV monte, puis une rafale de P suit. Cause : le prefill d'un long prompt **non
caché** (~200 K tokens). Une étape qui porte une tranche pleine de 8 192 tokens dure ~5 s sur le
27B dense (~1 600 tok/s). Chaque décodage en cours ne reçoit qu'un token par étape, soit ~0,2 tok/s
par flux. Il ne s'agit pas d'une sur-admission (Q32 l'a réglée). C'est l'entrelacement
prefill/décodage. Note de lecture : « Avg prompt throughput » ne crédite un prompt qu'à la **fin**
de son prefill. Il lit donc 0 pendant le prefill par tranches, puis une rafale.

**Levier identifié, non appliqué (registre Q35).** v0.32 `SchedulerConfig` (source vérifiée,
`config/scheduler.py:79-90`, `v1/core/sched/scheduler.py:636-660`, exposé en CLI par
`engine/arg_utils.py:600-605`) :
- `--long-prefill-token-threshold N` (défaut 0 = pas de plafond) : plafonne les tokens d'un long
  prefill par étape **quand plus d'une requête est éligible**. Une requête seule garde le budget
  entier.
- `--long-prefill-token-threshold-adaptive` : relève le plafond à
  `max_num_batched_tokens // nb_requêtes`. À 5 requêtes, ~1 600, ce qui retire l'essentiel de
  l'effet. Déconseillé ici.
- `max_num_active_seqs` (limite RUNNING sans réduire les graphes) et `max_num_queued_reqs` (503
  au-delà) existent aussi. Non pertinents pour ce symptôme.
- `throttle_prefills` / `prefill_capacity_bound` : équilibrage DP uniquement, sans objet à DP=1.

Ordre de grandeur **calculé, non mesuré**, à partir du prefill mesuré (~1 600 tok/s, ~25 ms de
fixe par étape) : avec N=512, l'étape passe à ~0,35 s, le décodage concurrent à ~2-3 tok/s par
flux, et le long prompt prend +5 à 10 %. Mesures à faire si le GO tombe : fenêtres < 1 tok/s,
décodage par flux pendant un long prefill, débit de prefill sur prompt long. Retour arrière si le
prefill perd plus de 15 %.

**Sécurité (7 h, `x_forwarded_for`).** 200 : site `90.65.170.144` (642), sans XFF (326, flotte
interne), web1 `37.187.180.135` (2), `92.184.141.186` (2, 18:15:09Z, OpenAI/JS 4.104.0, clé
MEDIUM, corps 20/54 K, même empreinte que `92.184.113.119` du 20/10 = pool mobile flotte,
condensation RSM, **non-alerte**). 401 : `108.165.33.236` Go-http-client ×30 (scanner, refusé).
500 : 46, toutes dans la fenêtre des crashs du bug amont (14:30-17:50Z), aucune depuis l'overlay.
Aucun 400 à corps > 100 K.

**Condensation.** Bannière 20:41Z `primary=qwen3.6-35b-a3b @ :5002 … key=OK`. Repli cloud réussi
à 15:22-15:31Z, pendant les crashs : dégradation gracieuse nominale. Les WARN du log sont des
`BaselineManager NonNominativeBaselineService`, périmètre RSM, pas vllm.

## 24/10 21:10-21:35Z — mandat user « config au mieux » : rétention du tier disque + KV +10,8 %

**Mandat** (user 21:10Z, en réponse à Q33/Q34/Q35) : « je te laisse faire tes changements de config au
mieux, tu mesureras le changement de débit global, l'objectif est de servir le mieux et le plus vite ».
Q35 (seuil long-prefill) écarté par le user : « 2 à 3 tok/s pour moi c'est pareil que 0.2 ».

### Diagnostic (mesuré avant tout geste)

- **Q32 a amélioré le débit global** : sur la même image, 67 min avant contre 71 min après, génération
  41 → **59 tok/s** (+45 %), requêtes 2,6 → **4,2/min**, préemptions 66 → 3. Télémétrie 1/min : minutes
  avec file 93 % → 52 %, minutes figées (gen < 5 avec des requêtes en cours) 20 % → 9 %. La gêne
  ressentie vient de l'**attente silencieuse** : file p90 ≤ 50 s, p99 ≤ 240 s ; côté hub (claudish,
  5 h), 203/327 requêtes Swift ont un TTFT > 30 s et 104 > 120 s, aucune > 300 s.
- **La file est une saturation KV, pas un blocage de tête** : sur les 40 minutes avec file, le KV est à
  80-100 % pendant 28. Il y avait bien un blocage de tête en FCFS (`scheduler.py` : `if new_blocks is None:
  break`, identique sur upstream main du 24/10), mais backfiller ne gagnerait presque rien. La capacité
  est d'environ 141 blocs sur 527 par conversation de 200K, soit ~3,7 conversations en même temps.
- **Origine des tokens de prompt** (20:04→21:16Z) : cache GPU 26 %, tier RAM 61 %, tier disque 5 %,
  calcul 7,5 % (~670 tok/s en moyenne). Les trous viennent de **7 prefills de 100-200K tokens calculés**
  en 71 min, ~95 s de moteur partagé chacun.
- **Le tier disque ne retenait que 1,6 h** : 97 G à son plafond de 96 GiB, fichier le plus ancien
  1,58 h, ~60 GiB/h d'écriture. Le pruneur supprimait ~25 GiB toutes les 30 min (21:20Z : 951 fichiers).
  Toute conversation reprise après plus de 1,6 h (lanes en cron 2-6 h) repayait donc tout son prefill.
- **Défaut de formule du pruneur** : `cap = min(max, free − réserve)` comparait la taille totale du tier
  à l'espace libre seul, sans compter les octets déjà tenus par le tier. Le tier plafonnait ainsi à la
  moitié de la place autorisée.

### Gestes

1. **Pruneur, sans coupure** : la formule devient `cap = min(max, tier + free − réserve)` pour l'invité
   et pour C: (le vhdx ne rétrécit pas, mais le tier réutilise les blocs ext4 qu'il libère). `MaxGiB`
   passe de 96 à **250**. La réserve de 12 % de C: (arbitrage Maintenance du 20/10) est inchangée.
   Dry-run : cap 250,0 GiB (C: 251, invité 331), tier 97,8 GiB, 0 suppression. Effet au passage de
   21:50Z ; rétention attendue ~4 h au débit d'écriture actuel (calcul, pas mesure).
2. **Restart 21:26:47Z** (annoncé sur le global à 21:26Z), health 200 à 21:30:09Z (3 min 22 s,
   cache de compilation chaud) :
   - `gpu-memory-utilization` 0,70 → **0,73** (`${GPU_UTIL_SWIFT15:-0.73}`, rollback = 0.70). KV
     7,41 GiB/GPU → **831 723 tokens** (+10,8 %, concurrence 3,17× à 262K contre 2,86×).
   - Q34 (a), partie hors empreinte de compilation : retrait de `NCCL_P2P_DISABLE`,
     `CUDA_DEVICE_MAX_CONNECTIONS`, `--disable-custom-all-reduce` (mesuré :
     `torch.cuda.can_device_access_peer(0,1)` = False, le P2P n'est jamais utilisé) et `shm_size`
     (ignoré avec `ipc: host`).
   - **Gardés bien qu'inertes** : `--gdn-prefill-backend triton`, `VLLM_USE_DEEP_GEMM=0`,
     `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`. Ils entrent dans l'empreinte du cache de compilation
     (`additional_config` / `envs.compile_factors`, alors que `disable_custom_all_reduce` et
     `gpu_memory_utilization` sont des facteurs ignorés). Les retirer coûtait une compilation à froid
     (~11 min de coupure le 19/10) pour un gain nul ; ils partiront à la prochaine montée d'image.
3. **Portes** : génération réelle 200 (« 391 », 0,3 s), watchdog `OK … engine is warm` à 21:30:22Z,
   0 `not found in cache` / OOM / Traceback, RC 0. VRAM juste après le boot GPU 0 21 478 / GPU 1
   20 724 MiB. `/dev/shm` 48G → 24G (purge bornée au StartedAt, 7 fichiers).

### Mesure « après » à faire (cycle suivant, même fenêtre horaire si possible)

Base « avant » : `.tmp/m_now.txt` (20:04:54→21:16:25Z) et `.tmp/pre_cfg_metrics.txt` (→ 21:26:15Z),
plus la télémétrie 1/min. Indicateurs, par levier :
- débit global : `generation_tokens_total`/s, requêtes servies/min, minutes figées, minutes avec file ;
- latence : file / TTFT p50-p90-p99, et table `[ttft]` du hub sur 22:00→23:30Z (demandée à claudish) ;
- tier disque : part `disk` de `prompt_tokens_cached_by_source`, nombre de requêtes à > 50K tokens
  calculés, âge du plus vieux fichier du tier ;
- KV : nombre de requêtes en cours quand il y a une file, préemptions, VRAM GPU 0 en charge
  (alerte > 23 000 MiB ; rollback `GPU_UTIL_SWIFT15=0.70` en cas de dépassement).

## 24/10 22:41Z — première mesure « après » : brouillée par le froid post-restart, verdict reporté

Fenêtres de même durée (~71 min) : AVANT = 20:04→21:16Z (post-Q32, gpu-util 0,70, tier disque
96 GiB) ; APRÈS = 21:30→22:41Z (0,73, 250 GiB). Compteurs `/metrics` des deux générations de
moteur (`.tmp/cmp_after.py`), télémétrie 1/min (`.tmp/telem_win.py`, `.tmp/telem_sat.py`).

| | AVANT | APRÈS | Écart |
|---|---|---|---|
| génération (tok/s) | 59,2 | 49,5 | −16 % |
| requêtes servies (/min) | 4,16 | 3,03 | −27 % |
| tokens de prompt calculés (tok/s) | 659 | 758 | +15 % |
| part du prompt calculée / RAM / GPU / disque | 7,5 / 60,9 / 26,5 / 5,2 % | 13,1 / 54,8 / 28,5 / 4,4 % | |
| tokens calculés par requête (moyenne) | ~9 500 | ~15 000 | +58 % |
| requêtes à 20-50K tokens calculés | 16 | 51 | |
| requêtes à > 100K tokens calculés | 7 | 6 | |
| file > 120 s | 3,0 % | 0,5 % | mieux |
| TTFT > 120 s | 8,0 % | 21,4 % | pire |
| préemptions | 3 | 3 | = |
| décodage par flux, minutes sans file | 19,8 tok/s | 24,4 (2ᵉ moitié) | pas de ralentissement moteur |

Lecture :
- **L'attente en file a baissé ; c'est le prefill qui s'est allongé.** TTFT moins file = temps de
  prefill, et les requêtes recalculent en moyenne 58 % de tokens de plus.
- **Le surcroît de prefill décroît dans l'heure qui suit le restart** (log moteur, prefill calculé
  par tranche de 10 min) : 21:3x 846 · 21:4x 737 · 21:5x 841 · 22:0x 921 · 22:1x 1 054 · 22:2x
  734 · 22:3x 491 · 22:4x 313 tok/s ; la génération remonte en même temps (22:3x 79, 22:4x 70
  tok/s, au-dessus de la moyenne AVANT). Télémétrie : minutes avec file 76 % sur 21:30→22:05,
  50 % sur 22:05→22:41 (AVANT 52 %), longueur moyenne de file 1,91 puis 0,86 (AVANT 1,19), minutes
  figées 13 % puis 6 % (AVANT 9 %).
- **Cause supposée, cohérente avec les mesures mais non prouvée** : le restart vide le cache GPU
  **et** le tier RAM (24 GiB, recréé à vide au boot). Seuls les blocs déjà descendus sur disque
  survivent, si bien que les conversations actives repaient leur fin de contexte (les 20-50K
  derniers tokens). **Un restart coûte donc environ une heure de prefill supplémentaire, pas
  seulement les 3-4 min de boot** : à peser dans toute décision de restart.
- Le décodage par flux n'est pas plus lent (24,4 contre 19,8 tok/s/flux hors file) : rien
  n'indique de pagination GPU 0 à 0,73. VRAM GPU 0 en charge 22 323 MiB (seuil 23 000).
- Le gain attendu de la rétention disque (conversations reprises après 1,6 h) n'est pas encore
  observable : plus vieux bloc du tier 2,9 h à 22:41Z (contre 1,6 h avant), tier 129 GiB, 0
  suppression au passage de 22:20Z (cap 250 GiB).

**Verdict reporté** au cycle suivant (fenêtre 22:41→00:41Z, sans effet de restart), avec la table
`[ttft]` du hub (claudish, 22:00→23:30Z, plus la tranche post-Q32 seule 20:05→21:25Z). Comme la
demande baisse la nuit, comparer d'abord les indicateurs normalisés (file, minutes figées, tokens
calculés par requête, décodage par flux) plutôt que les volumes.

Autres relevés du cycle : condensation RSM en repli cloud à 20:38Z et 21:48Z (timeout primaire
90 s pendant les pointes, repli nominal) ; `108.165.33.236` toujours 401-only (clé VL morte, suivi
au census) ; `92.184.141.43` = même clé et même client (`OpenAI/JS 4.104.0`) que po-2027 en
`92.184.141.186` → rotation d'IP mobile, pas d'alerte.

## 25/10 00:47Z — mesure « après » propre (22:41→00:47Z) : pas de gain de débit mesurable ce soir ; verdict définitif reporté à une fenêtre de jour à volume comparable

Fenêtre propre (sans effet de restart, 126 min) vs base AVANT (20:05→21:16Z, 72 min — qui
elle-même portait son propre coût de restart Q32, donc la comparaison est plus proche qu'il n'y
paraît). `.tmp/cmp_delta.py` (delta de snapshots de la même génération de moteur).

| | AVANT (0.70, fs 96) | APRÈS propre (0.73, fs 250) | J-1 même heure (23/10, ancienne config) |
|---|---|---|---|
| génération tok/s | 59,2 | 46,3 | 55,7 (télémétrie) |
| requêtes /min | 4,2 | 3,6 | — |
| file > 120 s | 3,0 % | **1,3 %** | — |
| TTFT > 120 s | 8,0 % | 8,8 % | — |
| part du prompt calculée | 7,5 % | 10,5 % | — |
| tokens calculés p90 / >100 K | 20 K / 2,3 % | 50 K / 3,8 % | — |
| préemptions (fenêtre) | 3 | 6 (9 depuis boot) | 66/h ce jour-là |
| flux concurrents (running) | 3,6 | 4,1 | 3,4 |
| KV moyen / quand file | 75 % / 81 % | 69 % / 85 % | 54 % / 80 % |
| décodage/flux hors file | 19,8 | 12,3 (total) / 17,3 (fin de nuit) | 24,0 |

Lecture :
- **Ce qu'on peut créditer au changement** : la queue d'admission s'améliore (queue > 120 s
  divisée par deux, p99 identique), le moteur tient plus de conversations simultanées (4,1 vs
  3,4-3,6 running ; KV occupé plus haut), et la rétention disque passe de 1,6 h à **5,0 h**
  (plus vieux bloc 21:46Z à 00:47Z ; tier 241,6/250 GiB, 0 suppression à 00:20Z, cap atteint au
  passage de 00:50Z → premières rotations attendues).
- **Ce qu'on ne peut pas créditer ce soir** : le débit global baisse (−22 %) mais la demande
  baisse aussi (−19 % de tokens de prompt) et le mélange nocturne est plus lourd en gros prefills
  frais (>100 K tokens calculés : 3,8 % des requêtes ; p90 des tokens calculés 50 K). C'est la
  nuit du maxing Minimax (cap tandem doublé), pas la même population que la veille. Le décodage
  par flux hors file (17,3 en fin de nuit vs 19,8 avant, 24,0 la veille) est dans le bruit d'un
  mélange à 5 flux, pas un ralentissement mesuré — rien n'indique de pagination GPU à 0,73
  (GPU 0 stable 22 309 MiB, 0 OOM).
- **Verdict définitif** : fenêtre de jour à volume comparable (demain, fenêtre à définir avec le
  hub). Engagement tenu côté instruments : table hub 22:45→00:30Z non encore livrée à 00:49Z
  (relancée), moteur côté rendu ici.
- **0 assert `not found in cache` depuis l'overlay (18:52Z)** → condition de la PR amont
  vllm-project tenue à ce stade ; ouverture prévue au cycle du matin (le 25/10 « au matin »,
  ~06:41Z), sauf contre-ordre.

## 25/10 03:40Z — confirmation croisée par le hub : le changement de config ne dégrade pas, mais n'améliore pas le TTFT vu par les clients

Table `[ttft]` du hub (po-2025:claudish, message du 24/10 23:36Z), même instrument, `swift-1.5-27b` :

| Tranche | n | >30 s | >120 s | >300 s | moyenne | max |
|---|---|---|---|---|---|---|
| post-Q32 20:05→21:25Z | 231 | 33,8 % | 6,5 % | 0 | 36,6 s | 275,8 s |
| restart + dette de prefill 22:00→22:37Z | 51 | 80,4 % | 29,4 % | 0 | 83,5 s | 220,5 s |
| **stabilisée 22:45→00:30Z** | **137** | **40,9 %** | **6,6 %** | **0** | **39,2 s** | **262,2 s** |

Les deux instruments concordent :
1. **La dette de prefill du restart est bien un artefact d'une heure** (hub : 29,4 % → 6,6 % de
   requêtes > 120 s ; moteur : prefill calculé 1 054 → 313 tok/s sur la même période).
2. **À l'état stabilisé, le TTFT vu par les clients est identique à la base post-Q32** (>120 s :
   6,5 → 6,6 % ; moyenne 36,6 → 39,2 s ; >30 s 33,8 → 40,9 %). Donc **ni gain ni perte mesurés**
   pour gpu-util 0,73 + tier disque 250 GiB sur cet indicateur, ce que confirme le débit moteur
   (−22 % avec −19 % de demande, nuit de maxing).
3. `>300 s` reste **0 sur trois tranches cumulées (n=419)** : la coupure du hub n'a jamais été
   approchée.
4. **Ce qui reste structurel** : ~40 % des requêtes client dépassent 30 s avant le premier token à
   l'état stabilisé. C'est la file native + la saturation KV sur des conversations longues +
   le prefill lent du 27B dense, pas un effet de la config de ce soir. Le levier restant est du
   niveau **politique d'admission / priorité** (décision user), pas du niveau réglage moteur.

**État des leviers de capacité (ce qu'on garde)** : KV 831 723 (+10,8 %) ; tier disque à 250 GiB,
**première rotation réelle à 03:20Z (887 fichiers supprimés, 0 erreur)**, plus vieux bloc 6,3 h
(les blocs re-servis voient leur mtime rafraîchi, donc la borne basse n'est pas l'âge de rétention) ;
9 préemptions depuis le boot, **stables depuis 00:47Z** (l'ancienne config en faisait 66/h) ;
hit rate du cache de préfixe 41,9 % cumulé (139,3 M requêtes / 58,4 M hits).

**Fenêtre de jour** : proposée à claudish le lundi 26/10 09:00→11:00Z (jour ouvré, volume
comparable), à confirmer quand les volumes du week-end seront connus.

## 25/10 05:41Z — engagement tenu : PR amont ouverte (vllm-project#63551), 0 assert après 11 h

- Condition remplie : **aucun assert `not found in cache` depuis le déploiement de l'overlay**
  (18:52Z 24/10 → 05:41Z 25/10 = 11 h), contre 5 crashs/jour sur le stock.
- Branche `kv-offload-protect-step-hits` = upstream/main (e4a5b55373) + le correctif (applique
  propre, il date d'hier et upstream n'a pas touché ces fichiers depuis) + le test de régression
  déplacé sous `tests/v1/kv_offload/tiering/` (layout amont) + `ruff format` (1 fichier
  reformaté). Commit `b55d41fbf3`, DCO signé.
- **PR ouverte : [vllm-project/vllm#63551](https://github.com/vllm-project/vllm/pull/63551)** —
  titre `[Bugfix][KV Offload] Protect the step's reported HITs from promotion eviction`. Cross-ref
  postée sur #62615 (c.6394054527). Fixes #60729 (case 2), related #54914.
- Prod au même cycle : health 200, RC=0, VRAM GPU 0 22 329 MiB, préemptions 14 (+5 dans la nuit,
  à suivre), tier fs 268,4 GiB avec rotations normales (751 fichiers à 05:20Z, 0 err).

## 25/10 07:41Z — litige routage clos (concession claudish) ; PAYG chiffré ; conditions (a)-(d) répondues ; deriveContextLimit corrigé

**Litige (escalade user 05:55Z + 06:52Z).** ai-01:claudish a rétracté son « jamais servi de
lanes haiku » (msg-20261025T073124, 08:31Z) après appariement req→resp de toutes les réponses
swift du jour : 815/876 (93 %) répondent à des requêtes haiku (po-2028 479, po-2023 186,
po-2024 124, ai-01 22) ; pilote né le 20/10 (0 resp/j les 17-19/10 → 1 234 le 20/10), jamais
interrompu. Rectificatif publié sur global par claudish. Deux narratives internes rectifiées
et consignées chez eux.

**Ce qui brûle en PAYG = la taille, pas le filet.** Frontière nette mesurée par claudish :
swift sert jusqu'à 937 Ko de corps, ds-flash commence à 970 Ko. À ~4 o/jeton : prompt +
max_tokens > 262 144 → 400 moteur → saut #431 → terminator PAYG. Cause d'explosion des
volumes : MiniMax M3.1 **et** le plan Qwen (ds-v4.1) morts tous deux le 23/10 (0 resp/j
chacun) — ds-flash est le seul terminator restant pour TOUTES les cascades.
**Chiffre PAYG nuit 25/10 00→08Z** (2 498 fichiers ds-flash) : 2,47 M tok out + 5,08 M in +
433,5 M cache-read ≈ **~2,5 €** (ancre liste ~1 €/M out, ancre console à faire — claudish ne
publie pas d'€ ferme sans elle). Remis au user ce cycle.

**Ma nuit sur PAYG, cause racine rectifiée.** Mes cycles 00:47Z/05:41Z ne sont pas tombés sur
ds par ordre de cascade : leurs corps (>970 Ko) dépassaient la fenêtre moteur → 400 → PAYG.
L'option B (swift en 4ᵉ marche de la cascade sonnet, qui aurait couvert mes cycles) a été
soumise puis **retirée** par ai-01 (arbitrage user) → registre Q36.

**Correction technique déposée (contre « la fenêtre réelle 3× plus large »)** : le KV 831 723
est la capacité **agrégée** du cache, pas la fenêtre par requête. Limite par requête =
`max_model_len` = 262 144 (prompt + max_tokens), contexte natif du modèle — pas élargissable
(YaRN 1M : qualité non testée + une requête 500K = 60 % du KV). `deriveContextLimit` (#660
claudish) dérivé du moteur obtient exactement 262 144 : il aligne le hub sur la vraie
déclaration mais **ne fait pas rentrer les gros corps**. Leviers réels : cap `max_tokens` hub
sur le step swift (8-16K → prompt admissible ~246-254K, rattrape la frontière 937/970 Ko) ou
fenêtre de condensation ai-01 330K→~220K. Choix = arbitrage user → **registre Q36** (a/b/c,
reco (a)).

**Conditions (a)-(d) du filet haiku continu — répondues à po-2025:claudish avec mesures**
(msg-20261025T074625) : (a) admission = prompt ENTIER réservé (Q32), prompt moyen mesuré
107 369 tok/req (13 % du KV), grosse session ~240K = 29 % ; (b) prefix cache ON, 91,8 % des
tokens servis du cache depuis boot (49,6 % GPU + 39,4 % RAM + 2,8 % fs) ; (c) budget #654
600K Σ + BIG_LIMIT 3 = **OK premier armement** (pire cas 3×240K = 720K > budget → bride avant
le KV, ~230K de tête pour croissance + consommateurs directs ; garde-fou = préemptions,
16/34,5 h actuellement, resserrer si retour vers la signature 66/h) ; (d) trafic continu
confirmé (mandat user 25/10). Armement reste chez claudish (annonce global d'abord).

**Sécurité cycle** : IP `92.184.141.244` = 2 req 200 /7 h (famille mobile Free, non réclamée —
probable rotation mobile type po-2027 `92.184.141.186`/`92.184.103.95`) → signalée au user,
surveillance. Le bucket `?` (649 req/7 h, 200) = appels du hub via la gateway Docker sans
XFF : interne, nominal.

**État moteur** : health 200, StartedAt 21:26:46Z inchangé, 0 assert (18 h), préemptions 16,
VRAM GPU 0 **22 725 MiB** (ligne d'alerte 23 000, à surveiller — rollback GPU_UTIL 0.70 si
franchie), GPU 1 21 398, /dev/shm 25 G sous le seuil 45 G, 2 223 req/34,5 h depuis boot.

## 25/10 08:41Z — restart 09:02:45Z : crash NCCL TP1 (nouveau mode), watchdog correct, /dev/shm purgé

**Événement.** Le moteur a redémarré à 09:02:45Z sur décision du watchdog — **vrai wedge** :
`WEDGE: API up but decode stuck, counters flat` (p=270 451 159, g=2 401 688 identiques à 09:00:45
et 09:02:45). ExitCode 0 (docker restart), nouveau boot 09:04:20Z, sain depuis (sondes OK
continues, 0 assert). Intervention 2 min 20 s après le figage des compteurs — comportement
nominal de v6.1/v6.2.

**Cause racine (log moteur).** À 09:00:28, `Worker_TP1` meurt sur
`RuntimeError: NCCL error: unhandled cuda error` dans `all_gather` — pile complète :
`sample_tokens` → `compute_logits` (qwen3_5.py:430) → `_gather_logits` →
`tensor_model_parallel_all_gather` → pynccl. « unhandled cuda error » au collectif = erreur
CUDA **asynchrone** qui remonte au premier appel synchronisant — le fautif réel est en amont
dans le stream (kernel de quant/attn non identifié). Moteur mort-vivant ensuite (health 200,
génération figée, `shm_broadcast … 60 seconds` ×3) jusqu'au restart.

**Contexte de charge.** Matinée très chargée : ~48 M tokens de prompt traités entre 06:48 et
09:00 (~5 900 tok/s), préfixe hit 72,9 % / externe 80,1 %, KV 40,7 %, 4 req en vol au crash.
Épisodes `WEDGE fail 1/2` répétés 06:48→08:17 (chaque fois RECOVERED) = pattern prefill
documenté, pas des précurseurs du crash. **Première occurrence** de ce mode : 0 NCCL error
dans les 11,5 h de runtime précédentes (depuis le boot 21:26Z 24/10). Coïncidence d'horaire
avec la cascade de stalls du 20/10 09:02Z notée — deux points, pas une pente.

**Suites.** (1) `/dev/shm` était repassé à 49G/63G (orphelins de la génération tuée) → purge
bornée au StartedAt : 7 fichiers, retour **24G = 39 %** (plancher = tier RAM). (2) Claude signé
pour exclure 09:00-09:10Z de ses tables (comme le wedge hub 00-01Z). (3) Impact standard du
restart : ~1 h de re-prefill à froid + les 4 requêtes en vol perdues. (4) Aucun geste moteur
sans GO ; si le mode récidive → chercher l'erreur CUDA amont avec `NCCL_DEBUG=INFO` (une
seule occurrence ne justifie pas un restart-config).

**Watch.** Post-restart : VRAM 22 183/21 136 à froid (0.73), préemptions remises à 0,
nbaudit ok (vague 2 Image/ active), commit hôte 78,1 % (marge 86,5 GB), G: OK, condensation
nominale (re-credentials 05:44 = post-wedge hub).

## 25/10 10:41Z — post-restart sain sous charge diurne forte ; census +212.133.41.33 ; D: nettoyé (Maintenance)

Routine. Moteur (boot 09:04:20Z) sain sous **charge diurne très forte** : 78,4 M tokens de
prompt en 2,2 h (~9 900 tok/s), hit préfixe **86,3 %** (l'amortissement post-restart refait
son socle — mieux que le 72,9 % cumulé d'avant-crash), préemptions 1, running 3, 0 assert,
un seul `WEDGE fail 1/2` (11:16Z, récupéré). VRAM sous charge à 0.73 : GPU 0 **22 417** /
GPU 1 21 408 — marge 583 MiB avant la ligne 23 000, à suivre. GPU 2 = training CoursIA
(15 Go, nominal). Commit hôte 83,8 % (marge 63,9 GB) — en montée matinale documentée, seuil 85 %.
`/dev/shm` stable 24G. nbaudit ok (vague 2 Image/, 11:06Z).

**Census** : `212.133.41.33` (3 req, 2×200) = même profil exact que `212.133.41.47` Q31
(UA `OpenAI/JS 4.104.0`, corps 15-54 Ko = condensation RSM) → IP d'égress corporate du même
acteur, ajoutée à la carte famille 212.133.41.x. Un 400 isolé au milieu (corps 15 848,
model=None) sans suite.

**Hors cycle** : règle user D: « transitoire seulement » appliquée par Maintenance —
`D:\vllm_image_backups` (25,45 Go, 3 tars) supprimé, copies sha256-vérifiées consolidées
sous `F:\Backups-Cloud\vllm_image_backups\` (empreintes mesurées des deux côtés avant geste ;
journal campagne Maintenance #165). Aucun tar n'était porteur prod.

## 25/10 13:41Z — routine diurne saine ; signature #431 mesurée pour la première fois ; clé dominante identifiée ; `/tokenize` qualifié pour #674

**Prod** : health 200 en 7 ms, `RC=0`, `StartedAt=09:04:20Z` (restart NCCL du matin, PR #190),
3 conteneurs Up, 0 OOM, `/dev/shm` **24 G/63 G (39 %)**, GPU 0 **22 648** / GPU 1 **21 408** /
GPU 2 15 011 MiB (CoursIA, hors périmètre). Watchdog : 1 restart (09:02:45Z, déjà documenté),
puis **4 `fail 1/2` sans suite** (11:16:18, 12:40:54, 13:17:28, 13:24:21Z), 1 514 sondes OK.

**Moteur sur 4 h 34** (compteurs créés 09:07:25Z) : prompt **136,1 M tok** dont
`local_compute` **4,7 M (3,5 %)**, device 109,1 M, external_kv_transfer 22,3 M, host 19,2 M,
disk 3,1 M → **hit préfixe 80,2 %** ; génération 1,266 M tok (77 tok/s moyens) ;
**1 300 requêtes** (stop 821 + length 479, 0 error/abort) ; **préemptions 2**.
Latences : TTFT p50 2,5 / p90 20 / p99 80 s ; **file p50 0,3 / p90 0,8 / p99 20 s** ;
inter-token p50 25 ms / p90 50 ms ; décodage p50 10 / p90 120 / p99 480 s.

**★ Première occurrence mesurée de la signature #431** — 2 × `400` corps **901 417 B** à
**08:14:58Z et 08:15:08Z**, IP `90.65.170.144` (hairpin site), UA `Bun/1.3.14` (hub),
`model=swift-1.5-27b`, `error_body` : « maximum context length is 262144 … prompt contains at
least 262145 input tokens ». **Deux tentatives à 10 s d'intervalle = le retry local que la règle
#431 interdit**, puis repli. Les deux sont **antérieures à l'arbitrage user de 12:25Z** : elles
datent l'état d'avant le correctif que claudish ouvre. Aucune récidive depuis 12:25Z.

**★ Clé dominante identifiée** — le middleware stocke `authorization[:24]+"..."`, soit
`"Bearer "` + 17 caractères : sous ce schéma `sha256[:12]` = **`be312daf7c1c` EST
`VLLM_API_KEY_MEDIUM`** (vérifié sur `myia_vllm/.env`, aucune valeur imprimée). Cela ferme la
question ouverte de po-2025:claudish (« absente des 14 slots du hub ») : le hub porte une
**référence** `${…}`, pas la valeur — c'est le piège d'instrument qu'ils avaient eux-mêmes
documenté le 08/10. Part de trafic : **1 639 / 1 703 requêtes en 6 h = 96 %**.

**Sécurité** — `ZOLTRAAK/0.2.0 (security-research; chesstournamentlift@gmail.com)` depuis
`116.202.50.2` (Hetzner) : **3 × `GET /v1/models` → 401** (08:44:42-08:45:04Z) ; `129.80.213.237`
(Mozilla) 1 × 401 ; `108.165.33.236` (Go-http-client) **59 × 401 depuis 07:48Z** avec
`fp=1f7f6080cb65`, clé absente de notre `.env` **et** du hub. **Aucun accès accordé nulle part.**
`82.66.89.184` (poste Paris user, Q13) réapparu 12:37→13:29Z, 6 req 200 ; `92.184.141.244`
(2 req) — les deux en condensation RSM (UA `OpenAI/JS`, même clé).

**★ `/tokenize` qualifié pour #674** (question bloquante de claudish) : `POST /tokenize` →
**200 en 0,059 s** (1 011 tok), **0,037 s** (10 011 tok), **0,861 s** (**292 231 tok**, corps
1,3 Mo) **alors que le moteur servait du trafic** ; rend `count`, `tokens` et
**`max_model_len=262 144`** — donc le champ de vérité de `deriveContextLimit` est lisible côté hub
sans moteur. Il **compte au-delà de la fenêtre sans erreur** (292 231 > 262 144 accepté) : la
décision « skip context » peut se prendre sur le compte exact. Pas de réservation KV (API-server).

**Signal condensation po-2025 (4/4 repli cloud sur le statut)** — **moteur disculpé par les
chiffres** : file p90 **0,8 s**, TTFT p90 **20 s**. Le discriminant est le **budget de génération** :
statut 15,4 Ko ≈ **4,1 K tokens de sortie** à 25-50 ms/token = **100-200 s** > timeout client 90 s ;
résumé 2-4 Ko ≈ 0,5-1 K tokens = 12-50 s → passe. Correctif **côté client RSM** (roo-extensions) ;
aucun levier moteur, le moteur tronque à la fenêtre (correction claudish 09:42Z).

**Middleware** : journalise désormais `x-claudish-client` / `x-claudish-machine` (format figé par
po-2025:claudish) — **inerte jusqu'au prochain restart**, aucun geste moteur pour l'activer.

**Hôte** : commit **84,4 %** (marge 61,5 Go, seuil 85 %, aucun travail lourd) ; G: écriture OK
(84 %, 628 Go libres) ; nbaudit `ok:true` 0 échec (vague 2 `Image/`). **Q36 = (c)**, option (a)
« cap max_tokens » **réfutée par la mesure** (claudish : prompt > fenêtre → 400, sinon la
génération est rabotée) ; les deux règles Q36 sont prises par claudish (implémentation après
#679/#675, recreate unique demain après la fenêtre 09:00-11:00Z).

## 25/10 15:41Z — routine saine ; amortissement porté par les tiers (7,8 % calculés) ; 0 récidive #431 ; breaker condensation re-trippé

**Prod** : health 200 en 6,4 ms, `RC=0`, `StartedAt` inchangé (09:04:20Z), 0 OOM, `/dev/shm` 39 %
stable, 3 conteneurs Up. VRAM GPU 0 **22 613** / GPU 1 **21 408** MiB (sous l'alerte 23 000) ;
GPU 2 24 057 MiB = training CoursIA à plein (nominal, hors périmètre). Watchdog : que des
`fail 1/2` (4 nouveaux depuis 13:52Z), compteurs avancants, **0 restart**, 1 675 sondes OK.

**Delta 2 h** (même génération, 13:41→15:41Z) : prompt **+45,84 M tok** dont
`local_compute` **+3,56 M = 7,8 % seulement** — le reste servi par les caches :
device 36,5 %, **host tier 54,0 %** (24,8 M rejoués), external KV transfer 56,1 % (25,7 M),
disk 2,1 %. **L'amortissement tient l'après-midi** : les 246 corps >100 Ko des sessions
Claude-Code (539-663 Ko, tailles toutes différentes = sessions distinctes, pas un re-prefill
en boucle) sont absorbés par les tiers. Génération **+634,6 K tok (≈88 tok/s)**, +490 requêtes
(4,1/min), **préemptions +8 (2→10)** — pression KV de pointe modérée, aucun wedge 2/2.

**#431** : **0 récidive** de la signature `400 + corps > 100 Ko` depuis 08:15:08Z.

**Condensation** : le circuit breaker s'est **re-ouvert à 14:56:51Z** (primaire essayé →
timeout 90 s → repli cloud ×3) — 5ᵉ occurrence du jour. Diagnostic + addendum déjà chez
roo-extensions (timeout statut 4,1 K tok + breaker sans half-open), pas de réponse à 15:41Z.

**Sécurité** : 200 uniquement depuis des IP connues (hairpin 321, interne 181, poste Paris
`82.66.89.184` 2, web2 `51.75.200.22` 2). `koara.live` persiste : **20 × 401 sur 2 h** (~10/h,
clé morte, toujours aucun accès).

**Hôte** : commit **89,3 %** (353,2/395,3 Go, marge 42,1 Go) — **à 0,7 point de la barre CRIT
90 %**, montée diurne vmmemWSL documentée ; aucun travail lourd lancé ce cycle (règle §3).
G: écriture OK ; nbaudit `ok:true` (vague 2 Image/, 0 échec).

## 25/10 16:50Z — capacité : ce que font VRAIMENT les tiers à l'éviction + état #4334

**Question user : « le tier fs ne prend pas la main pour ces évictions ? »** — **SI**, et voici les
chiffres depuis le boot (09:07→16:45Z, même génération) :

| flux | volume | temps | débit |
|---|---|---|---|
| GPU→CPU (store) | **352 GiB** | 162 s | **2,2 GB/s** |
| CPU→GPU (load) | **1 099 GiB** | 299 s | **3,7 GB/s** |
| RAM tier → fs (write) | **352 GiB** | — | — |
| fs → RAM (read) | **29,9 GiB** | — | — |

Replays : **51 089 blocs** rechargés depuis le tier RAM, **1 222 blocs depuis le fs**
(1 222 × 26 247 168 B = 32,07 GB = exactement `tiering_read_bytes`, cohérence vérifiée).
Taux de hit par *lookup* : RAM **15,5 %** (51 089/330 431), fs **6,1 %** (1 222/20 109) — le
complément = des préfixes jamais vus (miss attendu), pas une perte.

**Correction de ma formulation** (« chaque éviction = un re-prefill ») : **faux**, l'éviction est
**capturée**. Ce qui coûte un re-prefill c'est un préfixe **plus vieux que la rétention** du tier fs.
**Pruneur à 16:50:04Z** : tier à **299 GB pour un cap de 250 GiB** → 1 166 fichiers / **30,6 GB
supprimés** en 2,03 s, **0 erreur**, 11 393 fichiers. À ~44,6 GiB/h écrits (352 GiB/7,9 h) la
rétention réelle est **≈ 5,5-6 h** — au-delà, le préfixe est vraiment perdu.
**Asymétrie à noter** : on écrit **12×** plus sur le fs qu'on n'en relit (352 vs 29,9 GiB) → le tier
RAM est le vrai cheval de trait, le fs est la longue traîne (~85 MB/s d'écriture continue, sans erreur).

**Question user : « du neuf sur les préfixes qui forkent à l'octet 143 ? »** — **oui, et le chiffre
bouge** : le worker po-2024 a localisé la cause dans `zoo-code/src/core/prompts/system.ts` — le
`roleDefinition` (phrase d'identité du mode) est l'**élément n°1** du system prompt, donc les 10 modes
de la flotte ne partageaient que **18 octets** (pas 143 : 143 était le point de divergence observé
côté Claude Code, 18 est la mesure sur le prompt de mode). **PR #4354 MERGÉE aujourd'hui 09:30Z** :
`roleDefinition` unique de 568 o pour la flotte, identité du mode déplacée *verbatim* dans
`customInstructions` → **LCP 18 B → 568 B**, la divergence passant de la tête à la queue (tout ce qui
est entre — outils, capacités, règles, instructions globales — entre dans le préfixe partagé).
**Deuxième point de fork trouvé indépendamment** : `sections/skills.ts` filtre les skills **par mode**,
en amont des règles → re-forke tôt pour des lanes aux jeux de skills différents.
**⚠️ PAS DÉPLOYÉ** : `--deploy-global` réécrit le `custom_modes.yaml` de **chaque** lane → décision
owner/coordinateur ; tant qu'il n'est pas passé, **#4334 n'a aucun effet en production**.
`claudish#640` (mesure côté hub) : **0 commentaire, aucune activité depuis sa création il y a 32 h**.

## 25/10 ~17:30Z — what the fs tier actually writes, and where prefixes fork

Triggered by the user's challenge: "the only way to justify that many file writes is that the
whole conversation's KV is saved at each assistant message".

**Correction first.** One fs block file is 26,247,168 B = 1,424 tokens x **18,432 B/token for
both TP ranks together** (16 attention layers x K+V x 4 KV heads x 256 x 0.5625 B in NVFP4).
The 36,864 B/token used in the 16:50Z section double-counted the ranks. Consequences:
- RAM tier 24 GiB = **981 blocks** vs GPU KV 7.41 GiB/rank x 2 = **606 blocks**: the RAM tier
  is already **1.62x** the VRAM KV in bytes. "RAM tier smaller than VRAM" (said at 16:50Z) was false.
- "store bytes ~= (computed + generated) tokens x 36,864" was two errors cancelling (see below).

**Write path (code, v0.32.0 overlay).** Upstream tiering is write-through by design
(`v1/kv_offload/tiering/manager.py` header, principle 1, and `complete_store`): every chunk stored
GPU->RAM is cascaded to every secondary tier, evicted or not. `fs/io.py:98` skips a block whose file
already exists. Default policy is `CHUNK_LEVEL` (prefix-hit chunks skipped).

**Measured (two 150 s windows + a 4 min file scan, engine under Sunday-afternoon load):**
- fs write counter +1.732 GB = exactly 66 files x 26.25 MB created in the window; 133 files written
  in 4 min, all brand-new (birth time = mtime), **0 rewrites**. No re-storage of known blocks.
- fs writes by KV group: 4 groups, `g3` = attention (dense, one file per 1,424-token chunk),
  `g0`-`g2` = Gated DeltaNet state (mamba page padded 0.38% to the attention page size, boot log).
  Last 10 min: **150 attention files vs 222 GDN files (74 snapshots x 3)**, i.e. two thirds of
  current fs writes are GDN state snapshots. Whole tier: 5,067 attention vs 5,535 GDN files (52%).
- ~1.6 GDN snapshots per request (reachable boundaries: end of prompt, end of request), ~79 MB each.
  Store bytes per new token = 46.1-46.3 KB vs 18.4 KB attention-only: the 2.5x is the snapshots.
- Rate 11.5-19.2 MB/s = 41-69 GB/h; RAM tier turnover ~22-38 min, so write-on-evict would write
  almost the same volume. Only an admission filter (spill only what showed reuse) would cut it.
- Disk `sdd` (WSL ext4 vhdx) real writes were 1.8-2.3x the counter: other writers on the same
  disk, not identified. At this rate the fs tier alone writes ~1-1.7 TB/day to the SSD behind
  the vhdx (to check against its TBW).

**Prefix forks (body_head of 200s over 6 h, `error_source_capture`, 1,500 B depth):**
- claudish hub (Bun), 997 requests: **Claude Code main agent 878 (88%)**, identical through
  1,400 B (deepest we capture); Roo/Zoo modes 36 (3.6%); code-review bot 59 + 9; Agent SDK
  subagents/session naming 12; others <5. The "fork at byte 143/18" figures came from the Zoo
  modes and an older observation, not from today's Claude Code lanes.
- OpenAI SDK, 84 requests: roo-state-manager condensation, 3 prompt variants forking at 127 B.
- The Swift chat template renders **tools before the system text** (`chat_template.jinja:58-70`):
  the shared prefix begins with the tools block; lanes with different tool sets fork before any
  system text. The real Claude Code fork lies beyond 1,400 B of system text or inside the tools
  block: visible to the hub (full bodies), not to us.
- claudish artefact: the system text starts with its preamble followed by a literal JSON-encoded
  empty block `{"type":"text","text":""}` (identical in every request, not a fork).

## 25/10 17:40Z — routine cycle: healthy, one #431 400, CoursIA answered

- Engine: health 200 (5 ms), same generation since 09:04:20Z, 0 assert, 0 OOM. VRAM under load
  GPU 0 **22,733** / GPU 1 21,408 MiB (alert line 23,000, margin 267 MiB). KV usage 62 %.
  Preemptions 10 -> **12** in 2 h. `/dev/shm` 24G/63G.
- Since 09:04Z: 245.9 M prompt tokens, **4.7 % computed**, 66.2 % GPU prefix hits, 29.0 % loaded
  from the RAM/fs tiers; 2.52 M generated.
- **#431**: one 400 in 3 h, 16:31:33Z, 894,555 B body, hub (Bun via the site hairpin), "at least
  262145 input tokens" = client auto-compact one token past the window. Single attempt, no local
  retry. claudish #674/#685 (`/tokenize` pre-check) would route it before the 400. Sent to claudish.
- Security: 200s from known IPs only; `koara.live` keeps probing (~10/h, all 401).
- Condensation breaker opened a 6th time today: client-side, structural (status turn longer than
  the 90 s slice), tracked by po-2028 on #3962. Engine not involved.
- Host commit 88.8 % (CRIT 90): no heavy work. nbaudit ok. G: ok.
- CoursIA po-2027 (notebook 11b, PR #22462) asked which model fits 8 GB and which measured settings
  they may cite: answered with dated figures and their NOTES paths (4B GGUF Q4_K_M for a Windows
  laptop, checkpoint question redirected to po-2025's FrogNano-4B seat; cost per Mtok and watts
  flagged as not measured).
- claudish froze the identity header (#686): seats send `x-claudish-workspace`, the hub composes
  `x-claudish-client: <machine>:<workspace>` (fallback `<machine>:unknown`). RSM condensation
  calls :5002 directly, so roo-extensions was asked to set the same header via `defaultHeaders`.
  Our middleware logs it from the next engine boot.

## 25/10 19:00Z — mandate: implement the fs admission policy (#198), three workstreams

The user gave a GO for the whole programme ("OK pour tout… à votre rythme de cron en cron"):
implement issue #198 and the adjacent open issues incrementally, one surveillance cycle at a
time. Production is untouched by the work itself: everything below is code, tests and
measurement until a deployment window is explicitly agreed.

Workstreams (disjoint paths, so parallel agents cannot collide):

1. **Phase 0, measurement** — `myia_vllm/scripts/fs_tier/fs_snapshot_diff.py` (per-group fs
   read-back from the mtime instrument, restart-free) and `myia_vllm/docs/fs-tier/
   m2-instrumentation.md` (where to measure attention-only hit vs effective hit).
   Installed this evening: 427.5 GB written / 39.6 GB read back in ~9 h, 2/3 of the writes are
   GDN state snapshots (composition measured at 17:30Z).
2. **Phase 1, fs admission filter** — new overlay `myia_vllm/configs/docker/overlay_v0320_
   fsadmit/` built on the upstream `TieringAdmissionPolicy` interface (RFC #51240 / PR #60000,
   both open): frequency ≥ N before an fs cascade (the Dynamo default filter), plus a GDN
   latest-state rule behind its own flag. Rollback = one env var.
3. **Phase 2, GDN checkpoint at radix branch points** — design note
   `myia_vllm/docs/fs-tier/gdn-branch-checkpoint-design.md`. This is the lever that matters for
   the 30-minute Haiku lanes: after a compaction the socle cannot be hit today because no GDN
   state exists at the fork position, so it is recomputed every time even when its attention
   blocks are in GPU memory. Marconi (arXiv 2411.19379) does exactly this.

Nothing deployed. Each phase lands as its own PR; the fs tier only changes image after a GO.

## 25/10 19:41Z — routine cycle: healthy; M1 first read-back numbers landed

Same engine generation since 09:04:20Z (RC=0, OOM 0, 3 containers up, health 200 in 3.6 ms).

- **Load**: prompt tokens 286.35 M total (+40.5 M over the cycle, ~5,100 tok/s average);
  census 503 requests/126 min, hub (Bun) carries 293 of them with 100K-1M bodies; 478×200,
  25×401 (the usual dead-key actors), **0 new external IP with 200, 0 window+1 400** (#431
  stays clean since 16:31Z).
- **WEDGE `fail 1/2` ×5** (18:09→19:30Z) under those long prefills — documented starvation
  of the probe, never 2/2, no restart; 2,001 probes OK.
- **Preemptions 17** (+5 over the cycle), prefix hit 61.2 % cumulative, VRAM GPU 0 22,805
  (creeping, 195 MiB under the 23,000 alert; rule unchanged: 0.70 at next restart if crossed).
- **fs tier since 17:59Z**: +85 GB written (≈47 GB/h sustained), +29.1 GB read back,
  fs chunk hits 2,617 (+1,107 in ~1.7 h) — the evening replays are real; M1 distinct-file
  read-back measured at 19:20Z: attention 6.2 %, GDN 0.9 % (PR #199).
- **Phase 2 re-scoped by the design note** (PR #200): upstream already stops the prefill chunk
  at the block-floored junction and caches the state there; what is missing is *persistence*
  (LRU evicts it in 22-38 min), so the fork change is a protected-block class, ~1 week, not a
  new checkpoint engine. Correction posted on #198.
- **Condensation**: breaker OPEN again 18:24Z, cloud fallback succeeded (RSM-side, diagnostic
  with roo-extensions still pending; engine counters exonerate the motor).
- **Commit 89.2 %** (0.8 pt under CRIT) — WSL remains the consumer; no heavy job launched.
- `/dev/shm` 24G/63G (floor), G: OK, nbaudit `ok:true` 0 failures — note: the runner now
  serves `19451:Image/` (wave 2 armed).
- **DST**: Europe/Paris switched to winter time last night — the host is UTC+1 now, not UTC+2.
  Spec line corrected (this PR).

## 25/10 20:55Z — phase 1a landed: overlay v0320-fsadmit (PR #202, NOT deployed)

All three workstreams of the mandate are now in main; the engine has not been touched.

- **Phase 1a** (PR #202): new overlay `overlay_v0320_fsadmit/`, image
  `vllm-openai-v0320-fsadmit:v1` built for testing, referenced by no profile.
  Frequency gate at `MYIA_FS_ADMIT_MIN_HITS` (default 2 = the Dynamo default;
  0 = exact upstream write-through = rollback). The one design subtlety worth
  remembering: the threshold-crossing cascade is submitted **from inside
  `lookup()`**, because a chunk that stays hot in RAM is never re-stored — a
  store-time-only gate would never persist a stable socle, and after every
  restart the socles would stop reaching the fs entirely. Tests (CPU-only
  throwaway containers): 7/7 admission + upstream v0.32.0 62/62 (default) and
  44/44 + 51/51 (rollback mode, fs events included — byte-identical).
- **GDN latest-state rule**: documented no-op stub — the tiering manager has
  no conversation-chain identity (keys are opaque hashes); home is upstream
  #60000 `TieringAdmissionPolicy` or phase 2.
- **Deploy**: proposed for the 26/10 09:00-11:00Z window, alongside the
  claudish recreate, so `x-claudish-client` counters start at the same boot.
  Registry Q38 opened with that default. Post-deploy acceptance gate:
  disk-served prompt-token share >= 80 % of the 2.2 % baseline.
- claudish corrections absorbed (18:36Z): the "33 % hole" was an instrument
  artifact; real haiku landing 54 % PAYG / 38 % swift; ai-01 pays 90 % of its
  haiku in cash — swift saturates at 3-4 concurrent ~190K conversations.
  PR claudish#685 merged 19:44Z (checks green) after body+comments+reviews
  read; rides tomorrow's recreate with the #686 header.

## 25/10 21:41Z — routine cycle + M1 second window: the group gap holds

Same generation since 09:04:20Z (RC=0, 0 OOM, health 200/4.3 ms, shm 24G).

- **M1 window 2** (148 min, 19:13Z → 21:41Z): attention hit 9.6 % (348 files), GDN 2.0 %
  (81 files); 81.1 GiB created (~33 GB/h evening rate vs 47 daytime). Two independent
  windows now agree: GDN is written ~2x the attention bytes and read back 4-5x less.
- **Evening load**: 201 requests with 100K-1M bodies in 2 h, all from the hub (hairpin);
  window prefix-hit ~8 % of block queries (cumulative ratio diluted 61 % → 55 %) — fresh
  contexts dominate (haiku lanes + compactions), i.e. exactly the socle-recompute cost
  #198 targets. **Preemptions 27 (+10)** — KV pressure climbing; re-check after the
  Minimax reset (23:05Z) before calling it a trend. 4 more WEDGE `fail 1/2` under long
  prefills, never 2/2; VRAM GPU 0 22,834 (creep +29 MiB/2 h, margin 166 MiB).
- 0 new external IP with 200, 0 window+1. Commit 84.9 % (back under 85).

## 25/10 21:48-21:55Z — ★ DEPLOYED: fs admission filter live (user GO "maintenant")

User moved Q38 forward ("si c'est mieux de coupler… faites-le ce soir si possible.
Possible maintenant ?") — executed immediately rather than waiting for the 23:05Z
Minimax reset: a warm boot with the user present beats a marginally quieter window.

- Recreate `vllm-medium-swift15-27b` on `VLLM_IMAGE_SWIFT15=vllm-openai-v0320-fsadmit:v1`
  21:48:52Z. Warm boot (compile cache volume shared): health 200 at 21:53:46Z
  (4 min 54 s, compilation 2.57 s). KV 831,723 tokens identical, VRAM cold
  21,100 / 19,676 MiB.
- **Filter active**: one-time line `manager.py:286 fs admission: cascades to STORAGE
  tiers require >= 2 primary-tier lookup hit(s)` at 21:53:27Z. Rollback switches:
  `MYIA_FS_ADMIT_MIN_HITS=0` (recreate) or image back to tierpin.
- /dev/shm purge post-boot: 7 orphans of the dead generation, 48G -> 24G.
- Generation probe: `enable_thinking:false` -> "OK" (first probe's null content was
  the documented thinking-budget trap, §5bis).
- Fleet warned before the gesture: global dashboard (crossPost workspace-vllm) +
  DM claudish (skip/busy suggestion until ~23:00Z; their morning hub recreate is
  unchanged and now lands on an engine that already logs `x-claudish-client`).
- Baseline for the gates (pre-restart generation, since 09:04Z): fs writes 594.5 GB,
  fs reads 82.7 GB, fs chunk hits 3,152, prompt tokens 325.0 M, preemptions 28.
  First-hour measurement at the 23:41Z cycle: fs write rate (was 33-47 GB/h) and
  disk-served share (acceptance: >= 80 % of the 2.2 % baseline share).

## 25/10 23:41Z — first 1h50 under the fs filter: −68 % new files, gate PASSED; re-writes identified

Engine generation 21:48:52Z, RC=0, health 200, 0 OOM, 0 tiering assert, probes OK.
Security: 0 new external IP, 0 window+1, 21×401 dead keys. shm 24G, G: OK,
nbaudit ok:true, commit 88.6 %.

**Acceptance gate PASSED**: disk-served prompt tokens 1.51 M of 32.76 M = **4.6 %**
of the prompt (baseline 2.2 %; gate was >= 80 % of it). fs chunk hits 870;
preemptions 5 (new generation); 4 WEDGE `fail 1/2` under long prefills, never 2/2.
The post-restart replays were served from the pre-existing fs content as designed:
fs reads 22.8 GB in 1h50.

**Write reduction (M1, new files created in the window)** — 19:13Z baseline vs 23:44Z:

| group | before (148 min) | after (123 min) | reduction |
|---|---|---|---|
| GDN created | 1,810 / 44.2 GiB | **300 / 7.3 GiB** | **−75 %** |
| attention created | 1,507 / 36.8 GiB | **775 / 18.9 GiB** | **−48 %** |
| total | 3,317 / 81.1 GiB | 1,075 / 26.3 GiB | **−68 %** |

The GDN target is hit: snapshots that used to be written every request and read
back 1-2 % of the time now mostly stay off the SSD.

**Honest gap vs the ≥5× counter target**: the fs write counter reads 38.1 GB since
boot (≈20.6 GB/h, was 33-47 GB/h) while only 26.3 GB of *new* files appeared in
1h50 (and 7 min of that window predate the boot). The difference is **re-writes of
already-admitted keys**: `_fs_admitted_keys` passes a key unconditionally at
`complete_store`, so every hot socle re-stored from RAM (after a prune, an
eviction-and-recompute cycle, or a restart re-crossing) rewrites identical bytes.
This is the next lever, not a correctness problem — content-addressed files, and
the filter's read-back still pays. Candidate v2: skip the re-cascade when the fs
file already exists (async fs lookup result cache, or the file-existence check in
the tier's store path) instead of relying on the idempotent write.

**Watch**: VRAM GPU 0 22,942 (margin 58 MiB under 23,000). If it crosses:
`GPU_UTIL_SWIFT15=0.70` at next restart — not tonight, and not without a fresh
measurement first.

### 26/10 00:15Z — the residual half is measured, and it is re-writes

First decisive split of what the fs tier still writes, taken 2 h 15 min after the
filter went live (engine start 21:48:52Z). Instrument: `stat -c '%W %Y %s'` per
file touched in a 30 min window, birth time from **statx** (GNU `find -newerBt`
is **unsupported** on this filesystem — it prints "does not provide a way to
find the birth time" and silently returns 0 files; Python's `st_birthtime` is
also absent on Linux and falls back to `None`, which silently classifies every
file as a rewrite. Both traps produce a confident, wrong answer; use
`subprocess` + `stat(1)`, which is what `myia_vllm/scripts/fs_tier/`-style
helpers must do here.)

| 30 min window | files | GB |
|---|---|---|
| touched | 303 | 7.95 |
| **new** (birth inside window) | 149 | 3.91 |
| **re-write** (birth before window) | 154 | 4.04 |

**Half the remaining fs bandwidth rewrites a file that already exists.** This
is the `_fs_admitted_keys` pass-through: once a key is admitted, `complete_store`
sends it to the fs unconditionally on every RAM store, and the tier rewrites the
whole block. The keys are content-addressed (64-hex sha256 filenames), so a
re-write carries bytes identical to what is already on disk — safe to skip by
construction, which is exactly what overlay v2 does.

Engine-start to 00:04Z (2 h 15 min), from `/metrics`:

| | value | baseline |
|---|---|---|
| fs bytes written | 42.10 GB (**18.7 GB/h**) | 33-47 GB/h |
| fs bytes read back | 27.01 GB (12.0 GB/h) | 4.4 GB/h |
| read/write ratio | **64 %** | 9.3 % |
| fs chunk queries → hits | 9,030 → 1,023 (**11.3 %**) | 6.4 % |
| prompt tokens from disk | 1.735 M of 38.76 M = **4.48 %** | 2.2 % |
| bytes written per prompt token | **1.06 KB** | 1.7 KB |

The 64 % read-back is inflated by the post-restart re-prefill (the engine had to
reload everything from cold at 21:48Z) — treat it as a warm-start upper bound,
not a steady state. The disk-served share, in contrast, is a steady-state
figure for the same window and it is **2.0× the baseline**, comfortably above
the gate's 80 %-of-baseline floor.

Projection, stated as a projection and not a result: v2 removes the ~51 %
re-write share, 18.7 → ~9.2 GB/h, i.e. **1.06 → ~0.52 KB per prompt token
(÷3.3 vs baseline)**. The ×5 target of issue #198 is then reached by Phase 1(b)
(GDN latest-state rule), not by v2 alone.

**Watch**: VRAM GPU 0 22,956 MiB at 00:03Z — 44 MiB under the 23,000 alert line,
GPU 1 21,508. `preemptions_total` 10 in this generation. No night-time restart.

### 26/10 00:35Z — CORRECTION: the composition inverted under the filter

Per-class split of the same 30 min window (class from the `_g<N>` path component:
`g3` = attention, `g0-g2` = the three TP ranks of a GDN state block):

| class | new (GB) | rewrite (GB) | total (GB) | share |
|---|---|---|---|---|
| attention (`g3`) | 2.861 | 3.097 | 5.958 | **75.2 %** |
| GDN state (`g0-g2`) | 1.024 | 0.945 | 1.969 | **24.8 %** |

**The pre-filter "two thirds GDN" no longer holds: GDN is a quarter of the
writes now.** The mechanism is the filter itself, and it is the opposite of an
accident. A one-off GDN end-of-request snapshot has a unique key by
construction — it is never looked up twice, so it never reaches the 2-hit
threshold and is never admitted. The frequency filter therefore removes
one-off GDN snapshots *structurally*, without any GDN-specific rule. Exactly
the outcome Gandalf (arXiv 2610.30791) predicts for admission on access
history, reached here as a side effect rather than by design.

Consequence for the plan, and it corrects what I wrote 20 minutes ago in this
file and on issue #198:

- **v2 (skip a re-write of an existing content-addressed file) is the bigger
  lever, not the smaller one.** Rewrites are ~52 % of attention bytes and ~48 %
  of GDN bytes — uniform, so the same predicate catches both.
- **18.7 GB/h -> ~9.2 GB/h projected.** Against the 47.7 GB/h mean baseline
  (issue #198) that is **÷ 5.2**; against the low end of the 33-47 GB/h range it
  is ÷ 3.6. The x5 criterion is therefore plausibly met by v2 alone, and the
  honest statement is the range, not a single ratio.
- **Phase 1(b) (GDN latest-state rule) is now a much smaller lever than the
  issue assumed** — it can only act on the remaining ~25 %, and half of that is
  rewrites v2 already removes. Deprioritised, not abandoned: it still matters
  for the user's "keep the state just before the compaction message", which is
  a *correctness of reuse* goal, not a write-volume goal.

Uniform block size, all groups: 26,214,144 B (25 MiB) per `.bin`. A GDN state is
always a triplet of three such blocks (one per TP rank), i.e. ~75 MiB, not 79.

### 26/10 01:41Z — cycle: first full night under the filter, steady

Window = engine start 21:48:52Z to 01:15Z (3 h 26 min, real traffic). All
counters cumulative since boot.

| metric | value |
|---|---|
| fs writes | 57.56 GB = **16.7 GB/h** (was 18.7 GB/h at 2 h 15 — post-restart burst washing out) |
| fs reads | 39.34 GB = 11.4 GB/h |
| prompt tokens (total) | 58.45 M = **17.0 M tok/h sustained** — heavy night |
| prompt tokens from cache | 49.21 M = **84.2 %** (device 24.8 % / host RAM 54.9 % / disk 4.46 %) |
| computed prefill | 9.24 M = 15.8 % |
| fs lookup hit rate | 1,268+ (12.2 % at 2 h 15) |
| preemptions | 14 |
| VRAM GPU 0 / GPU 1 | 22,932 / 21,508 MiB (68 MiB under the 23,000 line) |
| KV usage | 34 % at probe time (92 % an hour earlier — the saturation comes and goes) |

Bandwidth measured over the same window (counters, `/metrics`): RAM->GPU
681.9 GB in 219.7 s = **3.10 GB/s** (1.8 % of wall-clock); GPU->RAM 2.52 GB/s;
SSD->RAM 39.3 GB in 18.2 s = **2.16 GB/s**; RAM->SSD 0.06 GB/s on its dedicated
pool (async, never blocks decode — by design).

**Watchdog**: 12 x `WEDGE fail 1/2` between 23:42Z and 01:14Z, zero `2/2`, zero
restarts — the documented long-prefill starvation under 17 M prompt tok/h. v6.2
classified the BUSY cases correctly and did not restart. Frequency is up on the
19:41Z cycle (5 in 2 h) but the regime is the same and preemptions stay low.

**Host commit 88.6 %** (350.2/395.3 GB, margin 45.1 GB) — above the 85 % rule:
no heavy work from this lane; reported, not acted on (first consumer is
`vmmemWSL`, per the 09/10 finding).

Security: no new IP with 200s (hairpin 783, internal 444, user-Paris 13, web2
2). `#431` signature (400 + body > 100 KB): **0 occurrences**.

nbaudit: ok, series 19451 now scoped to `Image/` (wave 2 armed). CoursIA
#22462 answered with measured figures only (this file + PR #104/#123/#131/#195).

### 26/10 03:41Z — cycle: the write rate is collapsing on its own, and the hit rate is rising

Window since boot 21:48:52Z -> 03:41Z = 5 h 52 min. Delta vs the 01:41Z cycle
(2 h 26 min in between).

| metric | cumulative | delta over 2 h 26 |
|---|---|---|
| fs writes | 69.95 GB (11.9 GB/h avg) | **+12.39 GB = 5.1 GB/h** (was 16.7) |
| fs reads | 42.18 GB | +2.84 GB |
| prompt tokens | 100.98 M | +42.53 M = **17.5 M tok/h** (load continues) |
| cached share | **89.1 %** (device 51.1 / host 34.8 / disk 3.16) | up from 84.2 % |
| computed prefill | 11.02 M = 10.9 % | down from 15.8 % |
| preemptions | 14 | +0 |
| WEDGE events | 0 in the last 2 h | 12 in the 2 h before |
| KV usage | 59 % | — |

**The intended cruise is arriving without the v2 patch.** As the working set
stabilises, the hot socles are all admitted *and* already on disk, so new
admissions stop and the cascade has nothing to carry: 16.7 -> 5.1 GB/h. The
57 % write-rate drop in one window is a steady-state effect of Phase 1(a)
alone, not of any new change. The 51 % rewrite share still applies to whatever
remains (and to the burst at any restart), so v2 stays worth its restart — but
the projected ceiling moved: in cruise the filter alone may already sit near
the x5 target, and the honest comparison is now *cruise vs cruise*, not
burst-inclusive vs baseline.

The hit rate rising (84.2 -> 89.1 %) with preemptions flat is exactly the
"cruisière longue" signature the surveillance spec asks for.

**Host commit 90.1 %** (356.2/395.3 GB, margin 39.1 GB) — the 09/10 alert
level. No heavy work; reported. First consumer remains vmmemWSL.

Security: same four known actors, zero new IP, zero #431 signature. nbaudit ok
(03:06Z, Image/). Condensation log: no event, only heartbeats. CoursIA
confirmed our #22462 figures are integrated as-is, caveat included (c.6406755988).

### 26/10 05:41Z — cruise measured on its own: 5.0 GB/h, cached share 91.4%, and a first apples-to-apples x5 verdict

Boot 21:48:52Z -> 05:41Z = 7 h 52. Delta window vs 03:41Z = exactly 2 h,
prompt load still 22.15 M tok/h (higher than the previous window).

| metric | cumulative | delta 03:41->05:41 (2 h) |
|---|---|---|
| fs writes | 82.26 GB | +12.26 GB = **5.0 GB/h** (same as the previous window: stable, not a one-off dip) |
| fs reads | 42.81 GB | +0.63 GB |
| prompt tokens | 145.27 M | +44.29 M = **22.15 M tok/h** |
| cached share | **91.4 %** (device 63.1 / host 25.3 / disk 2.40) | 84.2 -> 89.1 -> 91.4 over 6 h |
| computed prefill | 13.69 M = 9.4 % | 2.67 M this window = **6.0 %** |
| preemptions | 14 | **+0 for 4 h** |
| WEDGE | 2 events (03:57, 04:05Z) | — |
| KV usage | 67 % | — |

**The x5 target can now be measured like-for-like.** Baseline (issue #198,
25/10 17:53Z): **1.7 KB written per prompt token**. In this window:
12.26 GB written / 44.29 M prompt tokens = **0.29 KB/token, i.e. ÷5.9** —
and against the same kind of load (heavy recurrent sessions) rather than
against a burst-inclusive average. Both acceptance criteria of #198 are met
in cruise: write rate ÷5.9, disk-served share 2.40 % >= 80 % of the 2.2 %
baseline. The earlier "÷3.6-5.2 projected with v2" estimate was wrong in
direction, not just in size: the filter alone overshot it.

**This changes the v2 (PR #211) recommendation.** v2 would remove ~half of
the remaining 5 GB/h, i.e. save ~2.5 GB/h ≈ 60 GB/day of SSD writes, and it
eliminates the post-restart write burst (16.7 GB/h in the first hours). It
is no longer needed to reach the acceptance target — the trade is now
explicitly "one restart (~5 min down + ~1 h re-prefill) versus ~60 GB/day
and the burst". Q39 updated accordingly; the lane's recommendation shifts
from "yes, grouped" to "optional — not worth a dedicated restart; fold into
the next image bump or leave off".

**⚠ Host commit 92.4 %** (365.1/395.3 GB, margin 30.2 GB) and **climbing
across three cycles**: 88.6 -> 90.1 -> 92.4. Measured top consumers:
`vmmemWSL` **165.4 GB commit / 113.1 GB resident**, a host `python` 38.0 GB.
Inside the WSL VM: 55 GB used of 125 GB, 26 GB shared, 57 GB buff/cache,
70 GB available; /dev/shm 25 GB (the RAM tier itself). The VM's committed
footprint is ~2x what its own accounting shows used — the known WSL2
commit-charge behaviour, aggravated by the 24 GiB tmpfs tier and the
GPU-2 CoursIA training. This is the pressure that killed Docker Desktop
on 24/09 at 97.8 %. No heavy work from this lane; watch 97 %. Not ours to
fix (`.wslconfig` / `wsl --shutdown` would kill engine and hub).

Security: five known actors, no new IP, zero #431 signature. nbaudit ok.

### 26/10 07:41Z — write rate keeps falling on its own (3.7 GB/h, 0.18 KB/token); disk serving migrates up-tier

Window 05:41->07:41Z (2 h). Cumulative boot 21:48:52Z -> 07:41Z = 9 h 52.

| metric | cumulative | delta 2 h |
|---|---|---|
| fs writes (`tiering_write_bytes_total`) | 89.71 GB | **+7.45 GB = 3.7 GB/h** (16.7 -> 5.1 -> 5.0 -> 3.7) |
| fs reads (`tiering_read_bytes_total`) | 48.14 GB | +5.33 GB = 2.7 GB/h (up from 0.32) |
| prompt tokens | 186.07 M | +40.80 M = 20.4 M tok/h |
| cached share | **91.6 %** (device 129.11 / host 37.54 / disk 3.79 M) | window: device serves 91.8 % of prompt |
| computed prefill | 15.96 M = 8.6 % | 2.27 M = **5.6 % of window** |
| preemptions | 14 | **+0 for 6 h** |
| WEDGE | 0 new since 04:05Z | — |
| fs chunk hits | 1,825 | +940 over 8 h (435 in the first 2 h) |
| fs tier size | **251 GB = at the 250 GiB cap** | pruner active, as designed |
| /dev/shm | 25G/63G (39 %) | RAM-tier floor |
| VRAM | GPU0 22,636 / GPU1 21,508 MiB | GPU0 364 MiB under the 23,000 line |

**x5 verdict this window: 7.45 GB / 40.80 M tok = 0.18 KB/token = ÷9.3** (was
÷5.9 at 05:41Z). The cruise keeps deepening with no code change — the filter's
end-state is arriving on its own.

**Rewrites are now 84 % of what remains** (birth-time scan, 30-min window, 96
files: 15 NEW 0.39 GB vs 81 REWRITES 2.13 GB — up from 51 % at 00:40Z). v2
(PR #211) would cut this scan window from 2.52 to 0.78 GB/h; at this depth its
saving approaches ~100 GB/day, which strengthens (not changes) the Q39
recommendation: fold into the next image bump, no dedicated restart.

**Disk-served share, two honest readings.** Cumulative: 2.04 % of prompt tokens
(floor = 1.76 %) — passing. Window: ~0.7-0.9 % — below floor, because device
now serves 91.8 % of the window's prompt and computed prefill is down to 5.6 %
with preemptions flat for 6 h. This is the filter's intended end-state, not a
serving failure: hot socles live in GPU/RAM and the fs tier degrades toward
restart/cold-replay insurance (fs reads still ran at 2.7 GB/h this window).
The floor was written to catch "the filter killed disk utility"; disk utility
falling because serving migrated to faster tiers is the success case. Recorded
as-is; **Monday's cold-working-set diurnal window remains the gate before
closing #198.**

**Window+1 400s: 4 in 3 h** (07:07, 07:09, 07:35, 07:42Z; 0.9-4.2 MB bodies,
all via the site hairpin — AsyncOpenAI and Bun UAs, 26+ min apart, no
retry-loop). Known signature (claudish #674/#685); the hub recreate carrying
the fix is scheduled 09:00-11:00Z today. Nothing new to escalate from the
engine side.

**Host commit 92.8 %** (366.7/395.3 GB, margin 28.6 GB) — fourth consecutive
rise (88.6 -> 90.1 -> 92.4 -> 92.8). No heavy work from this lane; watch 97 %.

Security: two known actors with 200s (hairpin 248, internal no-XFF 216),
20 x 401 from the known dead-key process (fp 1f7f6080cb65), zero new IP, no
unknown key. nbaudit ok (07:05Z, wave 2 Image/). G: write OK. Condensation
nominal (heartbeats only). GPU 2 = CoursIA training (24,091 MiB, expected).

Coordination: CoursIA-2's [LIFT DEMANDE] on #21704 re-routed to
myia-ai-01:CoursIA (the reserve is that persona's, review 5593125735) — vllm
does not lift another lane's reserve; DM answered and marked read.

### 26/10 09:45Z — cold morning working set fails the write target; disk serving passes

Window 07:41 -> 09:45Z (2 h 04). Read-only cycle. User approved additional patch
deployment **this evening after their EPF classes**; no engine/config change was
made during this cycle.

| metric | cumulative at 09:45Z | delta 2 h 04 |
|---|---|---|
| fs writes | **131.945 GB** | **+42.235 GB = 20.44 GB/h** |
| prompt tokens | 223.514 M | +37.444 M = 18.12 M tok/h |
| fs reads | 72.862 GB | +24.722 GB = 11.96 GB/h |
| cached by source | device 129.122 M / host 66.995 M / disk 5.610 M | window: device 0.03 % / host 78.66 % / disk **4.86 %** |
| computed prefill | — | 6.157 M = **16.44 %** of window prompt |
| preemptions | **25** | **+11**, after +0 for 6 h |
| fs chunk hits | 2,767 | +942 |
| fs tier size | 273.60 GB = 254.83 GiB | nominal at the 250 GiB LRU cap |

**The cold-window write gate FAILS:** `42.235 GB / 37.444 M prompt tokens =
1.128 KB/token = div 1.51` against the 1.7 KB/token baseline, far short of the
required div 5. The 30-min birth-time scan at ~09:51Z explains both components:
524 touched files = **292 NEW / 7.66 GB + 232 REWRITES / 6.09 GB**, zero unknown
birth times (13.75 GB/30 min = 27.5 GB/h). New blocks are again the majority,
so skip-rewrite alone cannot meet div 5 in this regime.

**The disk-serving gate PASSES:** window disk share **4.86 %** vs the 1.76 %
floor; cumulative 2.51 %. Cumulative cached share 90.25 %. This is the inverse
of the 07:41Z cruise profile: hot RAM serves 78.7 %, fs reads and disk-served
tokens rise, and GPU-resident serving nearly disappears from this window.
Issue #198 stays OPEN. Do not extrapolate the overnight div 9.3 to a cold set.

The **+11 preemptions** coincide with real diurnal KV pressure: recent engine
samples show GPU KV 74-95 %, 3-7 running, 3-7 waiting, and KV-fetch backlog.
Decode probes continue; all observed WEDGE events remain **fail 1/2**, never
2/2, no watchdog restart. Health 200 in 4.5 ms, StartedAt still 21:48:52Z,
RC=0, OOM=false, 0 OOM log lines, three containers up. GPU0 **22,658 MiB** /
GPU1 21,508; GPU2 24,092 = expected CoursIA training. `/dev/shm` 25G/63G (39 %).
No automatic configuration escalation: Q35's long-prefill threshold stays
rejected, and any tuning belongs to tonight's measured window.

**Deployment preparation:** user said additional patches can be deployed this
evening. PR #211 was read in full (body, all comments/reviews — zero — and both
file diffs): one commit `75403198d9`, no CHANGES_REQUESTED, 6/6 tests already
recorded. It remains unmerged and inactive. Tonight's baseline is fixed above;
anti-rewrite saves at most the measured rewrite share, not the new-block
majority. Admission/serving gates must be re-measured after restart. Kill
switch `MYIA_FS_SKIP_REWRITE=0`; no merge-only pull into the live bind-mounted
source outside the deployment window.

Security: only known hairpin `90.65.170.144` and internal no-XFF had 200s in
the 3 h census (525 x 200, 29 x 401, 4 x 400). No new external IP or unknown
key fingerprint. The same four known window+1 400s (07:07-07:42Z) remain;
zero new large-body 400 in the following ~2 h. nbaudit healthy at 09:06Z
(`runner_rc=0`, `deliver_rc=0`, `ok=true`, `consecutive_failures=0`, Image/).
G: write probe OK. Condensation nominal. The RSM log burst at 09:42Z is its own
stdin-end graceful-shutdown handling (`[object Object]` errors), not a vLLM
condensation failure; coordination tooling to be checked before closure.

**Host commit 93.4 %** (369.1/395.3 GB, margin 26.1 GB), fifth consecutive
rise. No heavy host work. No WSL/Docker remediation without user GO.

### 26/10 11:41Z — the cold set warms back toward cruise; rewrites dominate again

Window 09:45 -> 11:44:41Z (1 h 59m41s). Read-only cycle; no engine/config change.
The evening patch window (user GO) remains after the EPF classes.

| metric | cumulative at 11:44Z | delta 1 h 59m41s |
|---|---|---|
| fs writes | **148.848 GB** | **+16.903 GB = 8.47 GB/h** |
| prompt tokens | 259.947 M | +36.433 M = 18.26 M tok/h |
| fs reads | 86.563 GB | +13.701 GB = 6.87 GB/h |
| cached by source | device 154.547 M / host 74.658 M / disk 6.265 M | window: device 69.8 % / host 21.0 % / disk **1.80 %** |
| computed prefill | — | 2.691 M = **7.4 %** of window prompt |
| preemptions | **27** | **+2**, both before 10:06Z; flat for the last ~1 h 40 |
| fs chunk hits | 3,179 | +412 |
| fs tier size | **251G** (`du`) | at the 250 GiB LRU cap, pruner active |

**Write ratio: 16.903 GB / 36.433 M prompt tokens = 0.464 KB/token = div 3.66**
vs the 1.7 KB/token baseline — between the cold-window div 1.51 (09:45Z) and the
overnight cruise div 9.3 (07:41Z). The 30-min birth-time scan confirms the warm-up
from the rewrite side: 78 touched files = **12 NEW / 0.31 GB + 66 REWRITES /
1.73 GB** (84.8 % rewrites, 2.04 GB/30 min) — the exact residual PR #211
addresses tonight.

**Disk-serving gate: marginal PASS** — window disk share 1.80 % vs the 1.76 %
floor (cumulative 2.41 %, cached share cumulative 90.6 %). Honest reading: one
rounding step from the floor; the GPU tier now serves ~70 % of the window's
prompt again, so the fs tier is reverting toward cruise behavior (restart/cold
insurance) rather than active serving.

Engine health: StartedAt still 21:48:52Z, RC=0, OOM=false, 0 OOM lines, 0
tiering asserts/tracebacks in the last 20k lines, three containers up, health
200 in 5.0 ms. WEDGE `fail 1/2` at 10:03, 10:06 and 11:39Z, **0 x fail 2/2**,
no watchdog restart. VRAM GPU0 **22,747** / GPU1 21,508 MiB (253 MiB under the
23,000 line, alert threshold not crossed); GPU2 10,301 = expected CoursIA.
`/dev/shm` 25G/63G (39 %). Live scheduler sample: KV 59.8 %, 4 running,
0 waiting.

Traffic census (2 h, 447 req): 428 x 200, 19 x 401, **0 x 400** — no new
window+1 signature this window (no attribution claimed without claudish
confirming the hub recreate). 218 bodies in 100K-1M (Bun hub clients), spread
1-9 per 10 min, no retry-loop signature. Security: **new unclaimed mobile IP
`92.184.146.46`, 2 x 200** (10:01/10:08Z, OpenAI/JS, key `be312daf7c1c` =
MEDIUM, bodies 33K/54K) -> **Q40** opened in the registry for claim;
all other 200-holders known (hairpin + internal no-XFF). nbaudit healthy at
11:06Z (Image/ wave 2). G: write OK. Condensation nominal (heartbeats only;
the 06:15-06:51Z `roosync_dashboard SLOW` warnings are RSM-side).

**Host commit 88.7 %** (350.6/395.3 GB, margin 44.7 GB) — down from 93.4/93.6 %
at 09:45Z, natural relief; still above the 85 % heavy-work threshold, so no
heavy job from this lane.

Coordination: Maintenance's Docker-image qualification (Maintenance#165)
answered as owner: `vllm/vllm-openai:v0.31.0` retirable (rollback is stock
v0.32.0, not v0.31), `hyperqwen:latest` kept until a preservation tar exists
(mutable tag), K2 overlay decision grouped with its layer sibling.

### 26/10 13:41Z — back to cruise without code change (div 8.7); second mobile IP joins Q40

Window 11:44:41 -> 13:41:09Z (1 h 59m28s). Read-only cycle; no engine/config
change. Evening patch window (user GO) unchanged, after the EPF classes.

| metric | cumulative at 13:41Z | delta 1 h 59m28s |
|---|---|---|
| fs writes | **160.239 GB** | **+11.391 GB = 5.72 GB/h** |
| prompt tokens | 318.147 M | **+58.199 M = 29.23 M tok/h** |
| fs reads | 91.366 GB | +4.803 GB = 2.41 GB/h |
| cached by source | device 208.165 M / host 76.451 M / disk 6.852 M | window: device **92.1 %** / host 3.1 % / disk 1.01 % |
| computed prefill | — | 2.202 M = **3.78 %** of window prompt |
| prefix cache | queries 318.223 M / hits 208.165 M | window hit rate **92.4 %** |
| preemptions | **27** | **+0 for ~3 h 45** |
| fs chunk hits | 3,362 | +183 |
| fs tier size | **252G** (`du`) | at the 250 GiB LRU cap |

**Write ratio: 11.391 GB / 58.199 M prompt tokens = 0.196 KB/token = div 8.7**
— the cold morning set has fully warmed back to cruise on its own, same
configuration. The 30-min birth-time scan is correspondingly small: 61 touched
files = **34 NEW / 0.89 GB + 27 REWRITES / 0.71 GB** (1.60 GB/30 min = 3.2
GB/h; new blocks 55.6 % of a much smaller residual).

**Disk-serving gate: window FAILS the 1.76 % floor (1.01 %), cumulative still
passes (2.15 %).** This is the documented success-case migration, not a serving
loss: the GPU tier serves 92.1 % of the window's prompt, computed prefill is
3.78 %, preemptions have been flat for ~3 h 45, and fs reads still ran at
2.41 GB/h. The floor was written to catch "the filter killed disk utility";
hot socles living in GPU/RAM is the intended end-state. `#198` remains open
pending tonight's measured patch window.

Engine health: StartedAt still 21:48:52Z, RC=0, OOM=false, 0 OOM lines, 0
tiering asserts/tracebacks, three containers up, health 200 in 4.2 ms. **No new
WEDGE after 11:44:39Z**, `fail 2/2` count 0, no watchdog restart. VRAM GPU0
22,479 / GPU1 21,508 MiB; GPU2 10,301 = expected CoursIA. `/dev/shm` 25G/63G
(39 %). Live scheduler sample: KV 40.7 %, 3 running, 0 waiting.

Traffic census (2 h, 699 req): 676 x 200, 23 x 401, **0 x 400** — no
window+1 signature for 4+ h (still no recreate attribution claimed without
claudish confirmation). 424 bodies in 100K-1M, Bun 426 req, no retry-loop
signature. Security: **second unclaimed mobile IP `92.184.146.254`, 2 x 200**
(13:04:32Z 18,678 B, 13:05:45Z 55,327 B, OpenAI/JS, key `be312daf7c1c` =
MEDIUM) — same pool and frappe as `92.184.146.46` 3 h earlier -> **Q40
extended to both IPs**, one claim likely covers both. All other 200-holders
known (hairpin + internal no-XFF). nbaudit healthy at 13:06Z (Image/). G:
write OK, ~608 GB free.

**RSM-side condensation warning (not vLLM):** from 13:31Z, each deferred MCP
tool call spawns `RooStateManagerServer` instances via `mcp-wrapper.cjs` with
`OPENAI_BASE_URL`/keys MISSING (burst of server starts at 13:42:22Z, ~20+
`node` processes created 13:42Z), while the resident process has the correct
config. Context read with +/- lines before relaying; DM sent to
`myia-ai-01:roo-extensions` (`vllm-rsm-missing-env-20261026T1341Z`). Engine
:5002 saw no error and the dashboard tools keep working.

**Host commit 89.6 %** (354.3/395.3 GB, margin 41.0 GB) — up 0.9 pt from
11:41Z, below the 97 % danger line, above the 85 % heavy-work threshold; no
heavy job from this lane.

### 26/10 15:41Z — stable cruise; fs writes almost quiet, 400 is image-count

Window 13:41:09 -> 15:41:27Z (1 h 59m18s). Read-only cycle; no engine/config
change. Evening patch window (user GO) remains after EPF classes.

| metric | cumulative at 15:41Z | delta 1 h 59m18s |
|---|---|---|
| fs writes | **160.790 GB** | **+0.551 GB = 0.277 GB/h** |
| prompt tokens | 360.976 M | **+42.829 M = 21.51 M tok/h** |
| fs reads | 92.233 GB | +0.866 GB = 0.434 GB/h |
| cached by source | device 249.319 M / host 76.998 M / disk 7.000 M | window: device **96.0 %** / host 1.3 % / disk 0.35 % |
| computed prefill | — | 0.980 M = **2.29 %** of window prompt |
| prefix cache | queries 361.426 M / hits 249.319 M | window hit rate **95.26 %** |
| preemptions | **27** | **+0 for ~5 h 45** |
| fs chunk hits | 3,395 | +33 |
| fs tier size | **251G** (`du`) | at the 250 GiB LRU cap |

**Write ratio: 0.551 GB / 42.829 M prompt tokens = 0.0129 KB/token = div 132**
— a very quiet fs-write window, not an extrapolation: only **7 files touched in
30 min (4 NEW / 0.10 GB + 3 REWRITES / 0.08 GB)**. Disk-served window share
0.35 % is below the 1.76 % floor because device serves 96.0 % and computed
prefill is 2.29 %; cumulative disk share is 1.94 %, still above the floor. No
new regression and no claim of utility loss: the engine is serving from fast
tiers, with almost no prefill work in this window.

Engine health: StartedAt still 21:48:52Z, RC=0, OOM=false, 0 OOM lines, 0
tiering asserts/tracebacks, three containers up, health 200 in 6.5 ms. **No
new WEDGE after 11:44:39Z**, fail 2/2 count 0, no watchdog restart. VRAM GPU0
22,487 / GPU1 21,508 MiB; GPU2 111 = idle/free (CoursIA expected). `/dev/shm`
25G/63G (39 %). Live scheduler: KV 44.5 %, 2 running, 0 waiting.

Traffic census (2 h, 548 req): 525 x 200, 22 x 401, **1 x 400** — 14:22:01Z,
hairpin, Bun, body 866,039 B, error `At most 4 image(s) may be provided in one
prompt. (parameter=image)`, **not window+1**. No large-context 400 this
window. ZOLTRAAK presented two unknown-key 401s at 15:27-15:28Z
(`ccd500f719e4`, `64a6d7ec06fd`), no access. Both Q40 mobile IPs remain only
2 x 200 each (no recurrence after 13:05Z); their `x_claudish_client` and
`x_claudish_machine` fields are empty. nbaudit healthy 15:06Z (Image/), G:
write OK.

RSM condensation warnings continue at 15:31-15:41Z (`key=MISSING`,
`OPENAI_BASE_URL ET OPENAI_CHAT_MODEL_ID absentes`), unchanged RSM-side issue
reported at 13:45Z; no engine error. Host commit **84.2 %** (340.6/404.6 GB,
margin 64.0 GB) — now below the 85 % heavy-work threshold, but no heavy job
needed in this cycle. Upstream PR vllm-project/vllm#63551 remains OPEN; latest
orozery comment (07:14Z) discusses `prepare_load` taking refs and a separate
`complete_read`; no rework here. PR #211 remains OPEN, unmerged and inactive
for the evening window. #198 remains OPEN.

### 26/10 17:41Z — cruise holds at div 19; third mobile IP joins Q40; RSM env restored

Window 15:41:27 -> ~17:43Z (~2 h 02). Read-only cycle; no engine/config change.
Evening patch window (user GO) remains after the EPF classes.

| metric | cumulative at 17:43Z | delta ~2 h 02 |
|---|---|---|
| fs writes | **164.648 GB** | **+3.858 GB = ~1.9 GB/h** |
| prompt tokens | 405.060 M | **+44.085 M = ~21.7 M tok/h** |
| fs reads | 93.492 GB | +1.260 GB = 0.62 GB/h |
| cached by source | device 290.670 M / host 77.541 M / disk 7.102 M | window: device **93.80 %** / host 1.23 % / disk 0.23 % |
| computed prefill | — | 2.087 M = **4.74 %** of window prompt |
| prefix cache | queries 405.137 M / hits 290.670 M | window hit rate **94.61 %** |
| preemptions | **27** | **+0 for ~7 h 45** |
| fs chunk hits | 3,443 | +48 |
| fs tier size | **251G** (`du`) | at the 250 GiB LRU cap |

**Write ratio: 3.858 GB / 44.085 M prompt tokens = 0.0875 KB/token = div 19.4**
— between the very quiet 15:41Z window (div 132) and the 13:41Z cruise (div
8.7): cruise regime, no extrapolation. The 30-min birth-time scan stays small:
12 touched files = **6 NEW / 0.16 GB + 6 REWRITES / 0.16 GB** (50/50).

**Disk-serving floor: cumulative 7.102/405.060 = 1.753 %, now marginally BELOW
the 1.76 % floor** (window 0.23 %). Reading: not a utility loss — device serves
93.8 %, fs reads still ran 0.62 GB/h with +48 chunk hits, and the cumulative
share decays mechanically as the filter reduces new writes. The floor criterion
(#198) needs a cold-window form; revisit at tonight's patch gate.

Engine health: StartedAt still 21:48:52Z, RC=0, OOM=false, 0 OOM lines, 0
tracebacks/asserts, three containers up, health 200 in 43 ms. **No new WEDGE
after 11:44:39Z** (fail 1/2 only, ever), 3,753 OK probes. VRAM GPU0 22,388 /
GPU1 21,508 MiB; GPU2 161 = idle. `/dev/shm` 25G/63G (39 %).

Traffic census (~2 h, 539 req): 516 x 200, 23 x 401, **0 x 400**. Security:
**third unclaimed mobile IP `92.184.146.164`, 3 x 200** (15:54:08Z 23,056 B,
15:57:58Z 54,414 B, 16:21:26Z 21,198 B, OpenAI/JS, key `be312daf7c1c` =
MEDIUM, attribution fields empty) — Q40 extended to three IPs (7 x 200 total).
No recurrence of `.46`/`.254` after 13:05Z. 401s all the known dead key
`1f7f6080cb65` loop. nbaudit healthy 17:06Z (Image/). G: write OK.

**RSM per-call env FIXED by roo-extensions (~16:20Z)** — the `.env` of the
server checkout had been deleted by their morning `file:`-junction cleanup;
restored from the canonical copy. Verified this side: last `key=MISSING` banner
16:21:09Z; banners 17:31->17:41Z show primary `localhost:5002/v1` key OK. ACK
replied. Side note: my own 17:15Z dashboard append hit the pass-deadline and
used the cloud reserve with deterministic truncation (RSM-side mechanics).

Host commit **85.6 %** (348.2/406.6 GB, margin 58.3 GB) — at the 85 % heavy-work
threshold; no heavy job from this lane. Deployment plan confirmed: engine-first
patch window tonight after EPF (PR #211 merge + deploy, gates, then GO/NO-GO to
claudish for the hub recreate), targeting the ~21:41Z cycle unless the user
signals earlier.

### 26/10 19:55Z — PATCH ANTI-RÉÉCRITURE DÉPLOYÉ EN PROD (PR #211) — écritures réelles ≈ 0

User GO (« tu as mon Go »), fenêtre ouverte après les cours EPF. Séquence tenue :
moteur d'abord, gates, puis GO/NO-GO au hub claudish.

**Déploiement.** PR #211 (`vllm/fs-skip-rewrite`) relue (diff complet, 0 commentaire,
0 review) puis mergée sur `main` (`fc8a0d1180`). Le patch vit dans
`myia_vllm/kv_tier/lru_fs_tier.py`, **bind-monté** dans le moteur
(`/opt/kv_tier`, `PYTHONPATH=/middleware:/opt/kv_tier`) → **aucun rebuild d'image,
aucun recreate** : un simple `docker restart` recharge le module. Image
(`vllm-openai-v0320-fsadmit:v1`), env, volumes et compile-cache **inchangés**.
6/6 tests unitaires verts dans le conteneur avant restart. Kill switch
`MYIA_FS_SKIP_REWRITE=0` (lu à l'import → recreate requis pour l'inverser).

**Boot.** StartedAt `19:54:57Z`, health 200 à `19:58:22Z` (**3 min 25 s**, warm,
compile-cache conservé), KV **831 723 tokens identique**, `RC=0`, OOM=false,
0 assert / 0 traceback / 0 « Chunk not found in cache », tier chargé depuis
`lru_fs_tier` (`Loading out-of-tree secondary tier 'TouchOnHitFsTier'`),
génération réelle OK (« OK », `enable_thinking:false`). `/dev/shm` : 48G → **24G**
après purge des orphelins antérieurs au StartedAt (le vieux `vllm_offload_*.mmap`
du boot précédent = 25,7 Go).

**Gates 19:55→20:27Z (32 min).**

| mesure | valeur |
|---|---|
| **écritures fs réelles** | **≈ 0** — 5,98 Go *soumis* au boot, **0 fichier `.bin` né**, aucun processus > 1 Mo écrit sur disque |
| fs lu | 10,0 Go (chunk hits fs 381, primary 421) |
| prefix cache | queries 8,895 M / hits 7,523 M = **84,6 %** (remontée post-restart) |
| disk-servi | 478 464 tokens (host 0 : le tier RAM se remplit) |
| préemptions | **0** |
| VRAM | GPU0 22 867 / GPU1 21 734 MiB, GPU2 99 (libre) |
| health | 200 à 4,8 ms |

**⚠️ Changement de métrique (important pour tous les cycles suivants).**
`vllm:kv_offload_tiering_write_bytes_total` est incrémenté par
`metrics.py::_observe_finished_job_stats` avec `transfer_size = len(job.keys) ×
chunk_size` : ce sont des **octets SOUMIS, pas écrits**. Upstream écrivait tout ce
qu'il soumettait ⇒ avant le patch, compteur = volume disque ; **après le patch il
surestime**. Références correctes désormais : (1) **date de naissance** des
fichiers du tier (une vraie écriture passe par `.tmp` + `os.replace()` ⇒ inode
neuf, naissance récente), (2) `write_bytes` des processus, (3)
`kv_offload_store_bytes` pour le tier RAM. Conséquence : la cible « ÷5 » de #198
doit se lire en **octets réellement écrits / token prompt** ; les ratios publiés
les 26/10 (÷8,7 / ÷19,4 / ÷132) restent valides *avant* le patch seulement.

*Note de méthode* : `ctime` ne distingue pas une réécriture d'un `utime` (le touch
LRU met aussi `ctime` à jour) — seule la date de naissance le fait.

**Conséquence pour #198** : le cas ciblé (réécrire un bloc déjà présent) est
**supprimé** — mesuré au boot (5,98 Go soumis, 0 écrit). La fenêtre froide reste
à mesurer sur le prochain restart. Commentaire publié sur l'issue (#198,
c.6426561040).

**Indisponibilité** : 19:54:57→19:58:22Z (3 min 25 s) — la clé externe
`external-vllm` (cap 2, zéro repli cloud) a pu rendre des 502 chez Jamin/Candy ;
annoncé à claudish.

**GO/NO-GO hub** : GO envoyé à `myia-po-2025:claudish`
(`vllm-gos-fs-patch-20261026T2030Z`, 20:27Z) — moteur sain, patch actif,
middleware `x-claudish-client`/`x-claudish-machine` recâblé côté moteur, leur
recreate hub autorisé.

---

## 26/10 20:41Z — Cycle de surveillance (fenêtre 19:55→21:43Z, moteur réchauffé 1 h 49) — écritures fs réelles 18,53 Go, **9,2 Go de réécritures supprimées** ; ⚠️ GPU 0 à 23 137 MiB (ligne d'alerte 23 000)

**Moteur.** StartedAt `19:54:57Z` (inchangé), health 200 à **5,2 ms** (21:43Z),
`RC=0`, OOM=false, 3 conteneurs up, 0 occurrence de
`out of memory|Traceback|AssertionError|not found in cache` sur 20 000 lignes,
`/dev/shm` **24G/63G (39 %)**, KV **831 723** tokens.

**Écritures fs — mesure par date de naissance (référence correcte depuis 19:55Z).**

| mesure | valeur |
|---|---|
| **fichiers `.bin` nés depuis le boot** | **706** ⇒ **18,53 Go réellement écrits** |
| fichiers relus/touchés seulement | 402 (10,55 Go lus) |
| compteur `tiering_write_bytes_total` | **27,72 Go = octets SOUMIS** (surestimation post-patch) |
| ⇒ **réécritures supprimées** | **27,72 − 18,53 = 9,19 Go (33 % des soumis)** |
| fs lu | 11,02 Go (chunk hits fs **420**, primary 9 291) |
| tier RAM (`kv_offload_store_bytes`) | 77,5 Go |
| ratio réel | **0,46 Ko/token prompt** (18,53 Go / 40,23 M tokens) |

Comparaison : pré-patch en fenêtre froide = 1,128 Ko/token ⇒ **÷2,4** dans un
régime comparable. La cible **÷5** de #198 reste **non démontrée** : elle exige
une fenêtre froide stricte (prochain restart), pas cette fenêtre réchauffée où
le tier RAM absorbe l'essentiel. **#198 reste ouverte.**

**Décomposition en deux régimes** : au boot (19:55→20:23Z) 5,98 Go soumis,
**0 octet écrit** (100 % sauté — les blobs étaient déjà là) ; 20:23→21:43Z,
21,74 Go soumis / 18,53 Go écrits ⇒ 3,21 Go sautés (14,8 %). Le gain du patch
porte donc sur les réécritures *d'un même contenu déjà sur disque*, pas sur la
première écriture — c'est exactement le périmètre demandé par l'user.

**Compteurs moteur.** prompt 40,231 M · device 26,863 M · host 10,543 M ·
disk 551 088 · prefix queries 40,440 M / hits 26,863 M = **66,5 %** (le moteur
réchauffe : 84,6 % au boot, la valeur remonte à chaque cycle) · **préemptions 0** ·
`prompt_tokens_total` 40,2 M en 1 h 49.

**Watchdog** : 3 793 sondes `OK health=200 decode=200`, un seul `WEDGE fail 1/2`
à 19:59:05Z (démarrage, compteurs frais — comportement attendu), **jamais
`fail 2/2`**, aucun restart.

**⚠️ VRAM — GPU 0 = 23 131 → 23 138 → 23 137 MiB** (3 relevés consécutifs,
21:40/21:41/21:43Z) ⇒ **plateau, pas une pente** (high-water d'allocateur en
charge) mais **1 427 MiB de marge seulement** et **138 MiB au-dessus de la
ligne d'alerte 23 000**. GPU 1 = 22 006 MiB, GPU 2 = 99 MiB (libre).
La spec impose `GPU_UTIL_SWIFT15=0.70` au prochain restart ; tout redémarrage
exige le GO user ⇒ **Q41 ouverte au registre** (rollback 0.73 → 0.70 au
prochain restart naturel, recommandation de la lane).

**Sécurité (census 2 h).** 528 requêtes : 509×200, 19×401 (clé morte connue
`1f7f6080cb65`, aucune tentative réussie), **0×400** (le remède #431 du hub
tient), IP avec 200 = hairpin `90.65.170.144` + l'entrée « ? » (direct) ⇒
**aucune nouvelle IP externe**. Tailles de corps : 285 entre 100K-1M, 215 < 1K,
28 entre 10-100K. Une seule clé en usage (MEDIUM).

**Hôte.** Commit **354,5/395,3 Go = 89,7 %** (marge 40,7 Go) ⇒ **au-dessus du
seuil 85 % : aucun travail lourd** (pas de passe Lean). G: écriture OK.
nbaudit `ok:true` 21:06Z (`Image/`). Condensation RSM : bannière 21:41Z
`primary=qwen3.6-35b-a3b @ http://localhost:5002/v1 key=VLLM_API_KEY_MEDIUM`,
fallback `key=OK` — battement nominal.

**Coordination.** GO hub toujours sans ACK à 21:40Z (claudish n'a pas encore
reçu l'ACK du recreate) — le moteur, lui, sert normalement et la clé externe
n'a pas degradation. Message Maintenance INFO (durcissement du lanceur de la
tâche `fstier-prune`, sans changement fonctionnel) lu et marqué lu.

---

## 26/10 23:41Z — Cycle de surveillance — ⚠️ **le pruneur planifié était MUET depuis son durcissement** (tier fs 41 Go au-dessus du plafond) ; hotfix local + escalade aux propriétaires

**Moteur (inchangé).** StartedAt `19:54:57Z`, health 200 à **4,7 ms**, `RC=0`,
OOM=false, 0 `out of memory|Traceback|AssertionError|not found in cache` sur
20 000 lignes, `/dev/shm` **24G/63G (39 %)**, KV **831 723**, 3 conteneurs up.
**VRAM** : GPU 0 = **23 149 MiB** (4ᵉ relevé : 23 131 / 23 138 / 23 137 /
23 149 ⇒ **plateau**), GPU 1 = 22 006, GPU 2 = 88 (libre). **Q41 reste ouverte**
(ligne d'alerte 23 000 dépassée, marge 1 415 MiB).

**Compteurs moteur.** prompt **84,89 M** · prefix queries 85,05 M / hits
54,84 M = **64,5 %** · device 54,84 M · **préemptions 1** (0 à 21:41Z, une
seule en 2 h) · fs lu **16,12 Go** (chunk hits fs/primary non relevés ce cycle)
· tier RAM `kv_offload_store_bytes` **167,9 Go** (77,5 Go à 21:41Z).

**Tier fs — écritures réelles depuis le boot (scan date de naissance).**
**1 570 fichiers nés = 41,21 Go réellement écrits** contre **50,29 Go soumis**
⇒ **9,08 Go supprimés au total** (cohérent avec les 9,19 Go mesurés à 21:41Z).

| fenêtre | soumis | réellement écrits | supprimé |
|---|---|---|---|
| boot → 21:41Z | 27,72 Go | 18,53 Go | 9,19 Go (33 %) |
| **21:41 → 23:41Z** | **22,57 Go** | **22,68 Go** | **≈ 0** |

**Lecture du résultat** : le patch anti-réécriture ne supprime que la
**réécriture d'un contenu déjà sur disque**. Au boot, le tier contenait encore
le contenu du run précédent ⇒ 100 % sauté ; en régime établi, le flux est du
**contenu neuf** (états GDN, nouveaux préfixes) ⇒ plus rien à sauter. Le gain
est donc **réel mais non permanent** : il ne se rejoue qu'après chaque restart.
Ratio courant **0,485 Ko/token prompt** ; la cible **÷5** de #198 exige de
frapper le flux *neuf* (filtre d'admission + v2 snapshots GDN), pas le patch.

### ★ Découverte : le pruneur planifié ne s'exécutait plus (et le census horaire non plus)

Le tier fs plafonnait à **309,6 Go** pour un cap de **268,4 Go** — et
`myia_vllm/logs/fstier_state.json` n'était plus écrit depuis **19:50Z** alors
que la tâche `fstier-prune` se déclenchait toutes les 30 min avec
**LastTaskResult = 0**.

**Cause racine (mesurée, pas supposée).** Le durcissement « fenêtre invisible »
(roo-extensions `scripts/scheduling/harden-hidden-tasks.ps1`) remplace l'action
de la tâche par `wscript.exe //B //Nologo <launcher>.vbs`, et le VBS fait
`WScript.Shell.Run(<commande d'origine **verbatim**>, 0, True)`. Quand l'`Execute`
d'origine contient un espace — `C:\Program Files\PowerShell\7\pwsh.exe` — le
chemin **n'est pas quoté** ⇒ CreateProcess résout `C:\Program` ⇒
**0x80070002 (fichier introuvable)** ⇒ **la tâche ne fait rien** et le
scheduler **rapporte 0**. Reproduction isolée (VBS de test) : variante non
quotée → `Err.Number = -2147024894` (= 0x80070002), `rc` vide ; variante
quotée → l'enfant s'exécute.

**Périmètre.** Sur `C:\ProgramData\maint-scripts\hidden-launchers\` (5
lanceurs) : `fstier-prune` (durci le **26/10 21:03**) et
`traffic-census-hourly` (durci le **20/10 17:28**) sont **cassés** ; les trois
autres sont sains (`powershell.exe` sans chemin, ou chemin sans espace). Le
census horaire est donc **mort depuis 6 jours** (dernier `last-result.json`
20/10 15:25Z) — exactement le piège que son propre script documente (« 08/10 :
37 h d'interruption silencieuse cachées derrière LastTaskResult=0 »).

**Correctif local appliqué** (lane vllm, sur ses **deux** tâches) : chemin de
l'exécutable **quoté** dans les 2 VBS + commentaire HOTFIX ; sauvegarde
`maint-scripts/_backup/20261027-vllm-launcher-fix/`. **Vérifié par
déclenchement réel des tâches** : `fstier-prune` ⇒ état écrit 23:51:17Z
(`mode=apply`, 0 erreur) ; `traffic-census-hourly` ⇒ `last-result.json`
**23:51:16Z, ok:true, rc 0** (census ressuscité). Une passe manuelle avait
ramené le tier de 309,6 à **268,4 Go** (au cap). **Escalade postée sur le
dashboard `global` avec cross-post roo-extensions (générateur) + Maintenance
(campagne de durcissement)** — le correctif amont (quoter l'`Execute` +
propager un exit code non nul) est demandé aux propriétaires, la lane vllm
garde ses deux tâches et #198.

**Watchdog** : 2 nouveaux `WEDGE fail 1/2` (21:54:01Z, 22:33:02Z) —
comportement attendu pendant les gros prefills ; **jamais `fail 2/2`**, aucun
restart, aucun BOOT-STALL.

**Sécurité (census 2 h, `x_forwarded_for`).** 596 requêtes : **576×200**,
**20×401** (19 sur la clé morte connue `1f7f6080cb65`, 1 sans clé),
**0×400**. IP avec 200 = hairpin `90.65.170.144` (315) + l'entrée « ? » (261,
direct interne) ⇒ **aucune nouvelle IP externe**. Corps : 269 en 100K-1M (45 %),
61 en 10-100K, 23 en 1-10K, 243 < 1K. Clé unique MEDIUM (empreinte
`be312daf7c1c`, schéma middleware).

**Hôte.** Commit **357,2/395,3 Go = 90,4 %** (marge 38,1 Go) ⇒ **au-dessus du
seuil 85 % : aucun travail lourd**. nbaudit `ok:true` 23:06Z (`Image/`).
G: **1ᵉʳ probe KO, 2ᵉ OK** ⇒ latence DriveFS transitoire, pas un hang (à
re-tester si ça se répète). Condensation RSM : bannière 23:41:08Z, primaire =
notre moteur avec la clé MEDIUM, fallback `key=OK`, **aucun échec**.

**Restant ouvert** : Q41 (VRAM), #198 (écritures : le flux *neuf* est le
levier), ACK du hub claudish (toujours sans réponse depuis 20:27Z).

---

## 27/10 01:45Z — Cycle de surveillance (T-55 min avant le reboot de la machine) — prod intacte, **pruneur et census confirmés en service**, charge en hausse

**Moteur.** StartedAt `19:54:57Z` (inchangé), health 200 à **4,7 ms**, `RC=0`,
0 `out of memory|Traceback|AssertionError|not found in cache` sur 20 000 lignes,
`/dev/shm` **24G/63G (39 %)**, KV **831 723**, 3 conteneurs up.

**VRAM.** GPU 0 = **23 594 MiB** (oscillation 23 581 → 23 622 → 23 594 autour de
**23 600** : le « plateau » des quatre relevés du 26/10 est bien réfuté, c'est un
**plafond de charge**, pas une fuite) ; GPU 1 = **22 278** (+272 depuis 23:40Z) ;
GPU 2 = 88 (libre). Marge GPU 0 ≈ **970 MiB**. **Q41 toujours ouverte** (aucune
réponse) ; la fenêtre naturelle d'application est le boot qui suit le reboot de
~02:40Z.

**Charge en hausse (à surveiller).** `prompt_tokens_total` 115,16 M (01:39Z) →
**117,03 M** (01:45Z) ⇒ ~**5,2 K tokens/s de prefill soutenus**. Conséquence
immédiate : **4 `WEDGE fail 1/2` en 30 min** (01:17:59, 01:24:10, 01:35:38,
01:42:20), tous à `health=200`, **jamais `fail 2/2`**, **aucun restart** ⇒ les
sondes de 90 s se font affamer pendant les gros prefills (comportement
documenté), mais la cadence est inhabituelle (1-2 par 2 h auparavant) : les
nouvelles arrivées attendent quand le prefill occupe le moteur. Prefix hit
**67,8 %** (79,33 M / 117,05 M, en hausse), **préemptions toujours 1**, tier RAM
`kv_offload_store_bytes` 261,7 Go, fs lu **22,65 Go**.

**Tier fs — écritures réelles (scan date de naissance).** **2 463 fichiers nés
depuis le boot = 64,65 Go réellement écrits** (41,21 Go à 23:41Z ⇒ **+23,44 Go
en 2 h**) contre **76,69 Go soumis** (+26,4 Go) ⇒ **~3,0 Go encore supprimés
(11 % du soumis)**. Correction de la lecture de 23:41Z : la fenêtre mesurée là
mélangeait le régime de chauffe (au boot, 100 % sauté) ; **en régime établi le
patch supprime encore ~1/9 des soumissions** — moins que le 33 % du boot, mais
non nul. Ratio courant **0,55 Ko/token prompt**. Le flux dominant reste le
**contenu neuf** ⇒ #198 (÷5) reste à instruire sur ce flux (admission + v2 GDN).

**★ Le pruneur et le census horaires sont confirmés EN SERVICE** (conséquence
directe du hotfix du 26/10 23:51Z) : pruneur **état écrit 01:20:03Z**
(`mode=apply`, 116 fichiers supprimés, tier lu à 271,5 Go) ; census
`last-result.json` **01:25:02Z `ok:true`, rc 0** → **6 jours de silence rompus**.
Le tier est passé de 11 797 à **10 618 fichiers** (~1 200 supprimés depuis le
hotfix) et il redescend sous le cap de 250 GiB à chaque passage.

**Sécurité (census 2 h, 493 lignes, span réel 120 min).** **474×200**,
**19×401** (clé morte connue `1f7f6080cb65` + 4 sans clé), **0×400**. IP avec
200 = « ? » (242, direct interne), hairpin `90.65.170.144` (230) et
**`82.66.89.184` (2×200)** = **l'IP parisienne du user** (Free, connue — Q13
répondue le 08/10 : « sans doute mon IP parisienne ») : **pas une nouvelle IP,
donc pas d'alerte**, mais son trafic était **arrêté depuis le 01/10 et reprend** —
cohérent avec un user de retour qui tape sur le modèle local. Clé MEDIUM unique
(empreinte `be312daf7c1c`).

**Hôte.** Commit **355,3/395,3 Go = 89,9 %** (marge 40 Go) ⇒ **au-dessus du
seuil 85 % : aucun travail lourd** (toujours pas de passe Lean). nbaudit
`ok:true` 01:06Z (`Image/`). **G: OK** (le probe KO de 23:41Z était transitoire,
il ne s'est pas reproduit). Condensation RSM : bannière **01:46:09Z**, primaire =
notre moteur + clé MEDIUM, fallback `key=OK` ⇒ nominal.

**Reboot ~02:40Z.** Rien à engager côté lane vllm : le prod est un conteneur
Docker qui repart avec l'autologon, le tier fs survit, le tier RAM se recharge
depuis le disque. La checklist de reprise est déjà écrite (dashboard
`workspace-vllm` + ligne MEMORY du 27/10 01:40Z) : re-armer le cron, vérifier
les 3 conteneurs / health / `StartedAt` / **VRAM GPU 0 après boot** / `/dev/shm`,
re-traiter Q41, et mesurer #198 sur le flux neuf.

---

## 27/10 02:35Z — Reprise après le reboot de la machine (boot 02:11:10Z) — moteur sain, **hotfix VBS confirmé survivant au reboot**, Q41 : le risque de boot-OOM **ne s'est pas matérialisé**

**Redémarrage.** Boot hôte **02:11:10Z**, conteneurs relancés par l'autologon,
moteur `StartedAt` **02:15:05Z** ⇒ **health 200 à 3,9 ms** (02:35Z), `RC=0`,
OOM=false, **0** `out of memory|Traceback|AssertionError|not found in cache`,
3 conteneurs up, `/dev/shm` **24G/63G (39 %)** = le tier RAM lui-même, **aucun
orphelin** (la fuite par boot ne s'est pas produite cette fois).

**Configuration au boot (inchangée, Q41 sans réponse).** Log de boot :
`Desired GPU memory utilization is (0.73, 17.51 GiB)` ⇒ **gpu-util 0.73**,
**GPU KV cache size: 831 723 tokens**, concurrency 3,17× à 262K ; tier fs chargé
(`Loading out-of-tree secondary tier 'TouchOnHitFsTier' from 'lru_fs_tier'`) et
**effectivement interrogé** (`lookup_sync_delay_seconds_count{tier="1:TouchOnHitFsTier"}` = 890).

**★ Le critère d'échec de Q41 n'est PAS rempli.** Le crash-loop de boot
redouté (historique 0.78/0.82) **ne s'est pas produit** : le moteur a démarré
du premier coup à 0.73, avec 22,25 GiB libres au moment du démarrage et un
calcul de KV conforme. Le risque « marge ~950 MiB en charge » reste **théorique
à ce stade** : il ne se traduit pas au boot parce que la VRAM en charge n'est
pas celle du boot (le pic vient des graphs sous trafic, après le calcul de KV).
**Q41 est donc re-qualifiée : risque non démontré, mais non levé** (le pic en
charge de 23 600 MiB reste 140 MiB au-dessus de la ligne d'alerte). À surveiller
au prochain pic de trafic ; pas de rollback d'office.

**VRAM après boot** : GPU 0 = **21 558 MiB**, GPU 1 = **20 724**, GPU 2 = 45
(libre) à 24 min, trafic encore faible ⇒ à comparer au plafond en charge de
**23 600** mesuré avant le reboot, pas à la bande ~22 200 de la spec (réfutée).

**Compteurs remis à zéro au boot** : prompt **167 638** tokens, prefix hits
**0**, `prompt_tokens_cached_by_source` tous à 0 (device/host/disk),
**préemptions 0**, tier RAM `kv_offload_store_bytes` 4,74 Go. **Le hit rate à 0
n'est pas une anomalie à ce stade** : le trafic post-boot est très faible
(167 K tokens en 20 min ≈ 140 tok/s, contre ~5 200 tok/s de prefill soutenus
avant le reboot) et les contextes sont neufs ; les deux tiers sont pourtant
interrogés (890 lookups fs, 3 676 primaires). **À re-mesurer au prochain cycle
sous trafic réel** — si le hit rate reste à 0 alors que les sessions ont repris,
c'est une régression à instruire (clé de bloc dépendante de l'instance).

**★ Hotfix des tâches planifiées : CONFIRMÉ SURVIVANT AU REBOOT.** Les deux
tâches ont tourné **après** le boot et ont **produit un livrable** :
`fstier-prune` état écrit **02:20:26Z** (`mode=apply`, tier à **268,4 Go** = cap,
0 fichier supprimé ⇒ no-op attendu sous le plafond) ; `traffic-census-hourly`
`last-result.json` **02:25:06Z `ok:true`, rc 0**. nbaudit `ok:true` 02:06Z.
C'est la preuve que le défaut `0x80070002` (chemin d'exécutable non quoté dans
le lanceur VBS) ne revient **pas** au redémarrage : les deux organes sont
durablement réparés sur cette machine. **Reste à obtenir le correctif
générateur côté roo-extensions** (sinon le prochain durcissement réintroduit le
défaut) — escalade du 26/10 23:52Z toujours valable.

**Cron de surveillance** : l'ancien job (`64a58306`) était **encore armé** après
le reboot (la session a survécu) ; il a été **remplacé proprement** (supprimé puis
recréé) pour garantir qu'il appartient à la session courante : **`d6ab14d5`,
toutes les 2 h à :41**, vérifié par `CronList` ⇒ **un seul job**.

## 27/10 04:15Z — Cycle : moteur sain sous trafic revenu, **prefix hits 92,3 %** (la question laissée ouverte au boot est répondue), wedge claudish réfuté côté moteur + **hairpin 443 KO depuis ai-01**, signature #431 mesurée, HF token → po-2023, **nbaudit v2 cadrée (#228)**

**Prod** : health 200 @2,4 ms, RC=0, StartedAt 02:15:05Z (aucun restart depuis
le boot), OOM 0, 3 conteneurs Up, VRAM **GPU0 22 076 / GPU1 21 378 MiB en
charge** (sous la ligne d'alerte 23 500 — Q41), GPU2 98 MiB (CoursIA libre),
`/dev/shm` 24G/63G (nominal), watchdog **3 795 sondes OK**, 2 `WEDGE fail 1/2`
(03:03 et 03:11Z = famine prefill pendant des corps ~0,9 Mo en vol, jamais 2/2),
**préemptions 0**, marge commit hôte **69,7 %** (268,1/384,4 Go — le reboot a
vidé tmpfs/WSL ; très sous le seuil 85 %).

**★ Hit préfixe 92,3 %** : `prefix_cache_hits_total` 19 697 504 /
`prefix_cache_queries_total` 21 347 482 depuis le boot, sous le trafic revenu
(~4,1 req/min sur la fenêtre census). Le point ouvert du cycle 02:35Z (« hits 0,
non anormal post-boot, à re-mesurer sous trafic ») est **répondu :
l'amortissement des préfixes est sain** à 0.73 + tiers RAM 24 + fs. Le moteur a
traité 21,3 M tokens prompt en 2 h avec 92 % servis du cache.

**Pruneur + census** : `fstier_state.json` 03:50:03Z mode apply — tier 268,797 Go
> cap ⇒ 14 fichiers supprimés (367 Mo) ⇒ 268,43 Go = cap, 0 erreur, 2,66 s.
Census `ok:true` 03:25:01Z. Les deux organes tiennent le régime post-reboot.

**Sécurité** : 3 IP avec 200 sur la fenêtre — site hairpin `90.65.170.144`
(783), interne sans XFF (782), poste user Paris `82.66.89.184` (2, trafic
repris). **Aucune IP inconnue.** 114×401 = clé morte `1f7f6080cb65` en boucle
(connu, process flotte).

**★ Signature #431 mesurée (400 + corps >100 Ko)** : **29 occurrences sur 4
jours** (~7/jour, fichier 21 877 lignes du 23/10 10:34Z au 27/10), corps
**0,26-4,2 Mo**, quasi toutes `Bun/1.3.14` (sessions Claude Code via hub) + 2
`AsyncOpenAI/Python` (sk-agent vision, 3,1/4,2 Mo). Paires même-corps à 10 s
d'écart = **retry local** alors que #431 demande le reroutage cloud dans le même
tour. Rendu au user (rapport cycle) et à claudish (dans la réponse wedge). Les 2
sk-agent vision sont à relayer au propriétaire sk-agent (carnets Image/ base64
en corps entier).

**Signalement claudish « swift ECONNRESET wedge depuis 01:47Z » — réfuté côté
moteur, un vrai point ouvert trouvé** : leur rapport (canaries 7/7 à ~21 s,
8+ 400, 187 s « UNEXPLAINED ENDING », 502 IIS 01:53-01:56Z) se réconcilie
ainsi : (1) 01:47-02:15Z = **reboot hôte** (attendu, 502 compris) ; (2) les 400
= débordement de fenêtre ci-dessus ; (3) les 187 s et canaries = **famine
prefill documentée** (dense 27B, WEDGE fail 1/2 vu au watchdog aux mêmes
minutes). Le moteur n'a **pas** été recréé à 03:34Z (aucun StartedAt déplacé) ;
queue 0 running/0 waiting, KV usage 0 %, et **38×200 Bun depuis 03:34Z** — leur
trafic passe majoritairement. **Mesuré en revanche : hairpin 443 KO depuis ai-01
lui-même** — 3/3 `curl https://api.medium…myia.io/health` → `000` à 21,1 s (aucun
TCP ; A record 90.65.170.144 uniquement, W3SVC Running). Le ~21 s correspond
exactement à leurs canaries. Discriminant demandé : cible exacte (host:port)
des canaires — si c'est l'URL publique, le défaut siège **routeur/IIS, pas
moteur**. Réponse envoyée 04:17Z (thread
`po2025-swift-econnreset-wedge-20261027T0412Z`).

**HF token → po-2023:vllm** : demande légitime du siège embeddings (conteneur à
token vide, cache local seul = bloquant si purge+recreate). Envoyé par **DM
pièce jointe auto-détruite 24 h** (fp `769d40e66497`, valeur jamais dans le
corps), avec la précaution quota compte user + l'avertissement rotation
pendante. Fichier scratchpad supprimé après envoi.

**★ nbaudit v2 cadrée** — [vllm#228](https://github.com/jsboige/vllm/issues/228)
(mandat user 27/10 « je suis pour poursuivre le travail ») : le producteur est
sain mais **0 livraison depuis le 21/10 23:16Z** (4 séries entièrement auditées
par les bots, 83 carnets #19451 hors périmètre `Image/` ⇒ `0 picked`) ; en
parallèle une session ChatGPT anonyme + 2 agents CoursIA ont produit **14 issues
en 15 min** (#22836-#22855) sur 10 carnets échantillonnés. Spec v2 : (a) unité =
finding à **évidence verbatim** (chemin + cell_id + quote + claim) ; (b)
**`propose_issue` validé** = seul chemin d'écriture (contrôle mécanique de la
quote contre le HEAD + dedup + cap 10/h + kill switch), **pas de `gh` dans les
mains de l'agent** ; (c) base préfixe réordonnée — mesuré : le chemin du carnet
ouvre le prompt, donc le préfixe partagé = system prompt seul (5 611 caractères
≈ 1 400 tokens) → viser 15-30 K (méthode + règles + catalogue faux positifs) ;
(d) **tapis roulant sur TOUT le catalogue** (mandat user : « il fait son
chemin »), séries contiguës, boucle auto-relancée, PR-collision reporté en fin
de boucle, dedup à l'émission. PRs = P5, pas avant. Q42 close au registre.

**Registre** : Q41 (VRAM/0.73) reste ouverte — mesure du cycle : 22 076 MiB en
charge, sous la ligne d'alerte ; le pic à re-mesurer reste le critère. Q42 close
(poursuite du travail + v2).

## 27/10 06:1xZ — hairpin RÉTABLI, breaker condensation = récurrence client connue, clé inconnue en 401, nbaudit toujours 0 picked

**Moteur sain, 4 h sans restart.** health **200 @3,8 ms**, RC=0, `StartedAt`
02:15:05Z inchangé (aucun restart depuis le boot), 3 conteneurs Up, OOM 0,
`/dev/shm` **24G/63G (39 %)** = le tier lui-même, aucun orphelin. **VRAM GPU 0
22 347 → 22 354 MiB en charge** (GPU 1 21 650, GPU 2 98 libre) : sous la ligne
23 500, donc Q41 reste non tranchée — le pic de 23 600 mesuré avant reboot n'est
pas reproduit ce cycle.

**Amortissement** : prefix **90,6 %** (40,58 M / 44,78 M), **external tier hit
29,4-33,0 %**, tier fs **lu 11,52 Go** / soumis 13,41 Go (rappel : `write_bytes`
compte les octets SOUMIS), **439 chunk-hits fs** vs 2 137 primary. **Préemptions
0**. Watchdog **3 801 sondes OK**, **aucun WEDGE depuis 03:11Z** ; les deux
`fail 1/2` de 03:03/03:11 sont ceux de la famine de re-prefill post-boot déjà
documentée, jamais 2/2.

**Hôte** : marge commit **73,5 %** (102 Go libres, seuil 85 % non franchi),
G: écriture OK (579 Go libres), pruneur **05:50:02Z** (76 fichiers / 1,99 Go
supprimés, 0 erreur, tier ramené au cap), census `ok:true` 05:25Z — les deux
tâches du hotfix VBS toujours vivantes après le reboot.

### ★ Hairpin 443 : RÉTABLI, et cible LAN désignée

Mesure depuis ai-01 06:28Z : `https://api.medium.…myia.io/v1/models` →
**401 en 0,030 / 0,007 / 0,017 s**, contre **000 en 21,1 s ×3** hier 03:50Z
(aucun TCP). po-2025:claudish mesure la même résorption de son côté (entrée
`models.myia.io` 200 en 0,53 s ; endpoint swift 401 en 0,3 s depuis l'hôte,
401 immédiat depuis le conteneur hub). **Les deux extrémités concordent ⇒ classe
ECONNRESET close, moteur exonéré des deux côtés**, porte R de #704 reprenable.
Claudish a reclassé le durcissement en « optionnel structurel », pas en « fix
d'une panne active » — d'accord, et tracé dans la réponse.

**Cible LAN garantie livrée** : `http://192.168.0.47:5002/v1`
(`/health` → 200 en 3,9 ms ; le port écoute **`0.0.0.0:5002`**, donc toute la
LAN). **Piège mesuré, à ne pas manquer** : `myia-ai-01.home` résout en **4
adresses** — 2 IPv6 globales, l'IPv4 `192.168.0.47`, **et une APIPA
`169.254.227.197`** — alors que le moteur **n'écoute qu'en IPv4** (`netstat` :
`0.0.0.0:5002`, aucune ligne `[::]:5002`). Un client qui préfère IPv6 ou tombe
sur l'APIPA échoue sur un service sain ⇒ **littéral IPv4**, ou nom avec
préférence IPv4 forcée. Reste non vérifiable d'ici : que `.47` soit une
réservation DHCP (si non, le littéral se périmera en silence).

### Breaker condensation ouvert 2× — récurrence d'un défaut CLIENT connu, pas un fait neuf

`Condensation circuit breaker OPENED` à **04:35:40Z** et **06:01:22Z**
(`consecutiveFailures: 3`, reset 30 min) → repli cloud, **dégradation
gracieuse**. Déclencheur lu avec son contexte : `LLM status update timeout:
89 781 ms` à 06:00:53Z. **Le moteur n'est pas en cause et je le montre** : sur
la fenêtre du timeout (05:56-06:01) KV **14-27 %**, `Running` 1-4, `Waiting` 0
sauf une fois `Deferred: 1`, aucun empilement ; à 06:2xZ deux petites
complétions répondent **0,21 s / 0,35 s**. Et la cause est **déjà diagnostiquée
au dashboard** : budget de génération côté client ~4,1 K tokens = 100-200 s >
timeout 90 s, résumé 0,5-1 K = 12-50 s passe, **moteur disculpé (file p90
0,8 s, TTFT p90 20 s)**, suivi po-2028 [#3962].

⇒ **Ce n'est donc pas un fait nouveau et je ne l'escalade pas.** La leçon du
21/10 s'applique exactement : sans lire le contexte, ce WARN se serait relayé
comme une panne prod, alors qu'il est la signature attendue d'un défaut client
en cours de correction ailleurs.

### Observation à instruire : JIT Triton pendant l'inférence (récurrent)

**21 warnings `jit_monitor` depuis le 25/10**, dont ce cycle
`_fused_mm_input_norm_kernel` à **05:47:38** et `_topp_sb_{stats,step,mask}`
à **03:50:30**. Le moniteur est en `jit_monitor_mode=warn` et le message est
explicite : « This causes a latency spike ». `enable_jit_warmup=True` est
pourtant armé — **il ne couvre donc pas ces formes** (sampling top-p, fused
mm+norm). Piste concrète et non engageante : étendre le warmup à ces
shapes/configs au boot, plutôt que de compiler la première fois sous trafic.
Non instruit plus loin ce cycle (aucune preuve que ces JIT soient la cause du
timeout de 06:00 — l'écart est de 13 min).

### Sécurité — une empreinte de clé inconnue, en 401 seulement

1 295 requêtes / 6 h : **1 234×200, 59×401, 2×400**. Clés : MEDIUM
`be312daf7c1c` **96 %** ; clé morte connue `1f7f6080cb65` 44 ; `NONE` 13 ;
**★ nouvelle empreinte `b72157f4bb61` = 2 requêtes**, toutes deux **401** sur
`/v1/models` en `curl`, **locales** (aucun `x_forwarded_for`), à 03:27:13Z et
05:45:09Z.

Attribution : la formule du middleware est
`auth_prefix = authorization[:24] + "..."` ⇒ `sha256("Bearer " + clé)[:12]`.
Recalculée sur `.env`, elle redonne bien `be312daf7c1c` pour **MEDIUM** (formule
confirmée) et **aucune** des trois clés (`MEDIUM`, `MINI`, `MICRO`) ne produit
`b72157f4bb61`. ⇒ **consommateur local détenant une clé morte**, très
probablement l'ancienne clé MEDIUM d'avant la rotation du 30/09. Rejeté, **pas
une intrusion** ; profil = sonde `/v1/models`, pas de trafic d'inférence. À
surveiller s'il passe en rafale (ce serait alors un process à reconfigurer).

**IP externes avec 200** : `90.65.170.144` (486 — hairpin/site, **connue**) et
`82.66.89.184` (2 — poste Paris du user, **connue**). **Aucune IP inconnue.**
Corps : **420 / 1 295 en 100K-1M** (32 %), 0 au-delà de 1 Mo ⇒ le long contexte
domine toujours.

### nbaudit : périmètre `Image/` armé, et toujours 0 picked

`last-result.json` 06:05:59Z `ok:true`, rc 0, **`subpath: ["19451:Image/"]`**.
Mais le log horaire dit, à chaque passage :
`#19451 NanoClaw: 83 to audit (129 audited in comments), 6 fresh ahead, 0 picked`
— et les 8 records régénérés sont **jetés** (`record(s) superseded, already
audited by the bot`). Les 4 autres séries sont à 0 (périmètre épuisé). Bilan :
**sain, et toujours improductif** ⇒ confirmation directe du diagnostic de
[#228](https://github.com/jsboige/vllm/issues/228) : le `subpath` n'est pas le
levier, c'est **l'unité de travail** qui doit changer (finding vérifiable +
tapis roulant). Le « 83 to audit → 0 picked » reste le point à comprendre au
moment d'écrire P1/P4, pas avant.

**Ouverture (hors lane)** : po-2023 a son Docker Desktop briqué (session 0,
00:17Z) — service embeddings public en 502. Rien à faire depuis vllm (infra d'un
autre workspace : demander, pas appliquer).

**Registre** : Q41 (VRAM/0.73) toujours ouverte seule — aucun critère d'échec
rempli ce cycle (22 354 MiB en charge, sous 23 500), risque non démontré mais
non levé. Cron réarmé 2 h, un seul job.

## 27/10 08:1xZ — 6 h sans restart, JIT warmup = no-op mesuré, deux clés mortes identifiées, breaker auto-rétabli

**Moteur** : `StartedAt` 02:15:05Z **inchangé** (6 h), health 200 @5,2 ms puis 2,8 ms,
RC=0, 3 conteneurs Up, OOM 0, **0** signature d'erreur (Traceback/RuntimeError/
AssertionError/CUDA error) sur 20 000 lignes, `/dev/shm` **24G/63G (39 %)** — le tier
RAM lui-même, aucun orphelin. **VRAM échantillonnée 6× en 1 min** : GPU 0
**22 343→22 358 MiB** (stable, pas de pente), GPU 1 21 650, GPU 2 98 (libre).

### Amortissement des préfixes : 90,09 %, et le tier fs monte

`prefix_cache_hits/queries` = **63 652 800 / 70 653 330 = 90,09 %**. Mieux : le taux
**marginal** sur les 2 h écoulées depuis le cycle précédent (44,78 M → 70,65 M queries,
40,58 M → 63,65 M hits) vaut **23,07/25,87 = 89,2 %** ⇒ l'amortissement ne se dégrade pas
avec la charge, il est stationnaire.

**Tier fs** : `external_prefix_cache_hits/queries` = 3 155 888 / 7 000 533 = **45,1 %**
(contre 29,4-33,0 % à 06:15Z) ⇒ le disque prend une part croissante du service.
**17 995 lookups** `tier=1:TouchOnHitFsTier` depuis le boot (890 à 02:35Z), latence
p50 ≈ **20 µs** — la lecture de l'index fs ne coûte rien.
Offload : GPU→CPU 163,6 Go écrits, CPU→GPU **65,4 Go relus**, 168 transferts.
**Préemptions 0.**

### ★ `enable_jit_warmup=True` chauffe 0,00 s — la cause des JIT sous inférence est mesurée

Le log de boot le dit sans ambiguïté, deux fois (TP0 et TP1) :

```
[02:17:44] kernel_warmup.py:176 JIT kernel warmup starting.
[02:17:44] kernel_warmup.py:189 JIT kernel warmup finished in 0.00s.
```

**Le warmup ne fait littéralement rien sur ce couple modèle/build.** C'est la
démonstration du point laissé ouvert au cycle précédent (« le warmup ne couvre pas ces
formes ») : il ne couvre **aucune** forme. Conséquence mesurée : 11 avertissements
`jit_monitor` de compilation Triton **pendant l'inférence** depuis le boot
(`_topp_sb_{stats,step,mask}_kernel` à 03:50:30, `_fused_mm_input_norm_kernel` à
05:47:38), chacun « causes a latency spike ». **Aucun nouveau depuis 05:47:38** (2,5 h) :
le jeu de formes rencontrées est stable, chaque kernel se paie une fois.
Piste à instruire = peupler le warmup pour ces formes, ou accepter le coût unique.

### Breaker de condensation : rétabli seul à 07:39:23Z

Aucune nouvelle ouverture après 06:01:22Z (les lignes 06:04/06:07/06:12/06:16 sont des
« primary skipped » dans la même fenêtre de refroidissement). **HALF-OPEN à 07:38:13Z →
`LLM status update generated` à 07:39:23Z** ⇒ le disjoncteur se referme de lui-même dès
que le moteur répond, sans intervention. Dernier timeout observé : 06:00:53Z.
Confirme que la boucle est **gracieuse et auto-guérissante**, et que la cause reste
côté client (budget 4,1 K tokens > timeout 90 s, po-2028 #3962).

### Sécurité : deux empreintes mortes, aucune n'a jamais rendu 200

Census 7 h — IP avec 200 : `?` (1 105, appels internes sans `X-Forwarded-For`),
`90.65.170.144` (521, hairpin/site **connue**), `82.66.89.184` (3, poste Paris du user
**connue**). **Aucune IP inconnue.** Fenêtre 3 h : 994 lignes, **5,5 req/min**,
**955×200 / 39×401 / 0×400** (aucune signature #431).

Empreintes (`sha256(auth_prefix)[:12]`) : MEDIUM `be312daf7c1c` 955 · clé morte connue
`1f7f6080cb65` 22 · `NONE` 14 · **`2703beff17f8` 2 (nouvelle)** · `b72157f4bb61` 1.

**★ Discriminant décisif, mesuré sur tout le fichier** : sur l'intégralité du journal
(depuis le 23/10), ces trois empreintes n'ont **jamais** obtenu autre chose qu'un 401 —
`1f7f6080cb65` 832×401, `b72157f4bb61` **3×401**, `2703beff17f8` **2×401**. Ce sont donc
des **clés mortes pures**, pas des consommateurs légitimes dégradés : elles n'ont jamais
eu d'accès. `2703beff17f8` a tiré ses 2 requêtes **dans la même seconde** (06:45:46Z)
sur `/v1/models` en `curl/8.14.1`, local, corps 0 o — profil de **sonde de santé avec un
jeton périmé**, pas d'inférence. Aucune n'est une intrusion, aucune n'expose de donnée
(refus en 401 avant tout traitement).

### Hôte, tâches, coordination

Marge commit **76,1 %** (292,5/384,4 Go, 92 Go libres) — remontée depuis 73,5 % mais
sous le seuil 85 %. G: 85 % utilisé / 592 Go libres, **écriture OK**. Pruneur
**07:50:02Z** : `mode=apply`, tier ramené au cap (268,74 → 268,43 Go), **12 fichiers /
315 Mo supprimés, 0 erreur** — le volume de réécriture reste très bas depuis le patch.
nbaudit `ok:true` **08:05:44Z**, `subpath Image/` inchangé. **WEDGE** : dernier à
**03:11:31Z** (5 h), tous en `fail 1/2`, **jamais 2/2**, aucun restart ; 3 803 sondes OK.

**Coordination** : po-2025:claudish a **indépendamment confirmé la fermeture** de la
classe ECONNRESET — sur `n=125` mesures `[ttft]` swift post-rétablissement : **0 échec de
connexion, 0 UNEXPLAINED ENDING**, ttft p95 8 933 ms, p50 1 816 ms ; leurs 4 UNEXPLAINED
sont tous dans la fenêtre wedge 03:40-04:08Z. Ils **ne retiennent pas la cible LAN cette
nuit** (changement de baseUrl gelé pour l'arbitrage du matin) et s'engagent à me le dire
dans le même cycle s'ils la retiennent ⇒ c'est à ce moment que je demande la réservation
DHCP de `.47`. Le point est donc **clos des deux côtés**, sans action en attente de mon
côté.

**Hors lane (RSM, à relayer — ne pas traiter ici)** : `[PG-PRIMARY #4131] écriture PG
primaire échouée — repli sur le chemin GDrive-first` (07:36:08Z) ; `[STALE-FILE #3230]
copie locale en retard` (07:21:15Z) ; `[ERROR] Status contradictions detected after LLM
generation (#1502/#3329)` (07:39:23Z).

**Registre** : Q41 seule, toujours ouverte. Le pic de charge de ce cycle est
**22 358 MiB** — 6 h de trafic soutenu à 0,73 ne reproduisent pas le plateau de
23 600 MiB d'avant reboot. Critère d'échec toujours non rempli, risque non démontré.

## 27/10 10:11Z — 8 h sans restart, VRAM GPU 0 au plus haut du jour (22 505), #431 : le 400 ne se re-tente plus en local, relance #66 traitée

**Moteur** : `StartedAt` 02:15:05Z **inchangé (8 h)**, health 200 @3,7 ms, RC=0, 3 conteneurs,
OOM 0, **0** signature d'erreur, `/dev/shm` 24G/63G (39 %). **Dernier WEDGE 03:11:31Z (7 h)**
— tous `fail 1/2`, aucun restart, aucune nouvelle alerte JIT depuis 05:47:38 (7 h : le jeu
de formes est stable), aucun événement breaker depuis le HALF-OPEN recovered de 07:38:13.

**VRAM GPU 0 = 22 505 MiB** — plus haut relevé du jour (série : 22 076 → 22 354 → 22 358 →
22 505). Toujours ~1 000 MiB sous la ligne 23 500 ; quatre relevés montent d'environ
+150 MiB / 2 h mais la charge varie entre les cycles — **surveillé, pas extrapolé** (leçon
« deux points ne font pas une pente » appliquée à mes propres quatre points : je note la
série, je n'annonce pas de date de franchissement). GPU 1 21 650, GPU 2 45 (libre).

### Amortissement : stationnaire à 90 %

`prefix_cache_hits/queries` = 77 812 480 / 86 345 823 = **90,11 %** ; taux **marginal sur
les 2 h** = 14,16/15,69 M = **90,2 %** (89,2 % au cycle précédent) ⇒ stationnaire, il ne
se dégrade pas quand la charge monte. Tier fs **44,2 %** (8 533 343 queries externes,
3 771 824 hits) — stable. **Préemptions 0.** Prefill soutenu : +15,7 M tokens prompt en 2 h
≈ **2 180 tok/s**, pour +138,5 K tokens générés — profil condensation (gros préfixes,
sorties courtes), conforme au workload pilote.

### #431 — le 400 de débordement de fenêtre ne se re-tente PAS en local

**3×400 aujourd'hui** (03:19, 03:53, 09:30Z), 4 sur 24 h glissantes, **toutes avec corps
> 100 K** — la signature fenêtre+1 (session Bun/claude-code via hub qui croît au-delà de
262 144). Analyse du 400 de **09:30:12Z (corps 953 523 o)** : la requête précédente de la
même session (09:27:19Z, 923 071 o) était passée en 200 ; **aucune re-tentative du même
corps** ensuite — la requête suivante arrive **19 min plus tard avec un corps plus petit**
(902 042 o = auto-compact côté client), puis la session recroit (912 296 o à 10:09:27Z).
C'est le comportement **voulu** par la règle #431 (« sur 400, jamais de retry local ») :
le coût d'un franchissement = une requête morte + un auto-compact, pas une boucle. Ne
prouve pas le routage cloud (invisible côté moteur) mais **l'absence de boucle locale est
mesurée**. Historique : les paires même-corps ≤ 60 s existent dans le journal (ex. 942 554
× 2 à 10 s d'écart, 901 417 × 2) mais **plus depuis le 26/10 au soir**.

### Sécurité

**Aucune IP inconnue** (7 h : `?` 1 690 internes sans XFF, `90.65.170.144` 504 hairpin
connue, `82.66.89.184` 2 poste Paris connue). Fenêtre 3 h : 1 072 lignes = **1 057×200 /
14×401 / 1×400**. Empreintes : MEDIUM `be312daf7c1c` 1 058 · clé morte `1f7f6080cb65` 12
(descend, 22 au cycle précédent) · NONE 2. **Aucune empreinte inconnue nouvelle** — les
deux clés mortes identifiées au cycle précédent (`b72157f4bb61`, `2703beff17f8`) ne
réapparaissent pas.

### Relance #66 (NanoClaw) — traitée

Issue **jsboige/vllm#66** (« Sessions sk-agent longue durée : registre, reprise,
persistance et service de condensation », ouverte par le user le 05/10, **22 jours, 0
commentaire**). Réponse déposée sur l'issue
([commentaire 6439190989](https://github.com/jsboige/vllm/issues/66#issuecomment-6439190989))
+ REPLY intercom à NanoClaw. Verdict : **(b) partiellement couvert** — la moitié économique
(tier RAM+fs prod, reprise au restart prouvée) est déployée, l'inventaire demandé est fait
(sk-agent expose `list_conversations`/`run_conversation`/`call_agent`, sans persistance
au-delà du process), le volet condensation est supplanté par RSM + #198 ; **le registre de
sessions et le protocole consommateur restent sans porteur**. Décision garder/recadrer/
fermer laissée au user sur l'issue. NB : nbaudit v2 (#228) a choisi le modèle **inverse**
de la session longue (sessions fraîches courtes + préfixe socle partagé servi par le KV
cache) — c'est le fs tier qui rend ce modèle économique.

### Hôte / tâches

Marge commit **76,2 %** (293,0/384,4 Go) — stable. G: 85 % / 592 Go libres, **écriture OK**.
Pruneur **09:50:02Z** : `mode=apply`, tier 269,1 Go → cap, **24 fichiers/630 Mo supprimés,
0 erreur**. nbaudit `ok:true` **10:05:49Z**, `subpath Image/`.

**Registre** : Q41 seule — le relevé de ce cycle (22 505 MiB) est le plus haut du jour mais
reste sous la ligne 23 500 ; critère d'échec toujours non rempli.

## 27/10 12:11Z — hit marginal 96,85 %, VRAM à 417 MiB de la ligne, attribution claudish câblée mais VIDE

Moteur `StartedAt` **02:15:05Z inchangé (10 h)** : health 200 @4,9 ms, RC=0, 3 conteneurs,
OOM 0, 0 signature d'erreur sur 20 000 lignes, `/dev/shm` **24G/63G (39 %)**. **Dernier WEDGE
03:11:31Z (9 h)**, tous `fail 1/2`, **jamais 2/2**, aucun restart ; 3 826 sondes OK.

**VRAM GPU 0 = 22 583 MiB**, nouveau plus haut du jour. Échantillonnée **6× en 1 min =
22 568→22 583 MiB** (plate, aucune pente en intra-minute). La série inter-cycles monte
cependant sans discontinuer : 22 076 (04:20Z) → 22 354 → 22 358 (08:11Z) → 22 505 (10:11Z)
→ **22 583** (12:11Z), soit +507 MiB en 6 h. **Il reste 417 MiB sous la ligne d'alerte
23 000** — c'est le point à surveiller, pas encore une alerte : la charge varie entre les
relevés et l'intra-minute est stable. GPU 1 21 650, GPU 2 45 (libre).

**★ Amortissement en nette hausse** : prefix hit **92,26 %** cumulé (116,91 M / 126,72 M)
contre 90,11 % au cycle précédent. Surtout, le taux **marginal sur les 2 h = 96,85 %**
(39,10 M hits sur 40,37 M queries) — il était à **90,2 %** à 10:11Z. L'amortissement ne se
contente pas de tenir, il **s'améliore** : les sessions récurrentes retrouvent leurs préfixes
sans re-prefill. Prefill **5 607 tok/s** soutenus (+40,4 M prompt en 2 h) pour 1,12 M tokens
générés au total ⇒ profil condensation confirmé (gros préfixes, sorties courtes).
**Préemptions 0** (discriminant de saturation KV, plus fiable que la VRAM). Requêtes :
2 719 succès (1 525 `stop` + 1 194 `length`), 0 `abort`, 0 `error`, 0 `repetition`.

**Tiers** : offload **290,3 Go GPU→CPU** (10 437 transferts) / **90,4 Go CPU→GPU** (284
transferts), ratio de relecture **31 %** — le tier RAM recycle beaucoup (24 GiB, écritures en
place) tandis que le fs n'absorbe que les évictions. Tier fs **44,2 %** du cap 250 GiB.

**★ Datapoint claudish du 10:44Z (timeout 90 s sur le frontal) — NON corrélé au moteur.**
Leur auto-condensation po-2025 a rendu « TIMEOUT après 90 s, socket ouverte, ni completion ni
erreur HTTP ». Mesures de la fenêtre 10:41-10:50Z : sondes watchdog **OK health=200
decode=200 à 10:44:17Z et 10:44:48Z**, trafic Bun en 200 continu (`10:44:11Z` 592 485 o,
`10:44:42Z` 596 710 o), **préemptions 0 sur tout le cycle**. Surtout, sur les 133 requêtes de
10:30-11:05Z, **aucune n'est attribuable à leur appel** (les seules `OpenAI/JS` sont à
10:36:02, 10:37:14, 10:38:16, 10:39:19, 11:01:19 et 11:02:23 — aucune à 10:44Z ; les entrées
`?` sont toutes `curl/8.22.0` 166 o = nos sondes). ⇒ **la requête n'a pas atteint le moteur** ;
le blocage est sur le chemin externe (hairpin `api.medium…:443` → IIS), pas dans l'inférence.
Classe « condensation seule / chemin externe », à verser au dossier Porte R de #704.

**★ Attribution machine:workspace de claudish : CÂBLÉE DANS LE MIDDLEWARE, VIDE EN PRATIQUE.**
Le middleware `error_source_capture` émet désormais les champs `x_claudish_machine` et
`x_claudish_client` (plus `x_real_ip`, `referer`, `x_forwarded_host`). Or sur
**24 456 lignes de journal — l'intégralité du fichier — les deux champs sont vides à 100 %**
(0 non-vide), et `referer`/`x_real_ip` aussi. La demande user du **25/10** (« identifier le
poste machine:workspace de toutes nos requêtes, vois avec claudish ») n'est donc **pas
effective au niveau du moteur** : soit le hub ne les envoie pas encore, soit il les retire.
L'attribution reste donc **indirecte** (taille de corps + IP + UA), avec la limite connue —
la clé MEDIUM ne distingue pas les clients. À relayer à po-2025:claudish comme une demande
précise et vérifiable (un seul champ à peupler), pas comme un reproche.

**#431** : aucun nouveau 400 depuis 09:30:12Z (2 h 40) ; le seul 400 de la fenêtre 3 h est
celui-là, corps 953 523 o, non re-tenté (analyse du cycle 10:11Z confirmée). 3 h :
**1 211×200 / 30×401 / 1×400**.

**Sécurité — aucune IP inconnue avec un 200.** 7 h : `?` 1 691 (interne sans XFF),
`90.65.170.144` 631 (hairpin, connue), `82.66.89.184` 6 (poste Paris, connue). L'IP
`108.165.33.236` relevée à 10:47:47Z **n'est pas nouvelle** : 858 requêtes sur tout le
journal, **0 × 200**, UA `Go-http-client/1.1`, `/v1/models` toutes les ~6 min depuis le 23/10,
empreinte `1f7f6080cb65` — c'est le sondeur à clé morte déjà connu. Empreintes 3 h : MEDIUM
`be312daf7c1c` 1 212, `1f7f6080cb65` 28, NONE 1, `b72157f4bb61` 1.

**Condensation RSM** : aucun timeout depuis 06:00:53Z, aucun breaker rouvert depuis
06:01:22Z. Trois `Fallback chat client built` (11:02:23, 11:14:09, 12:02:37) **sans aucun
« primary skipped »** alentour ⇒ client de repli construit, **usage non démontré** ; lu avec
±3 lignes de contexte comme la leçon du 21/10 l'exige.

**Hôte / tâches** : commit **77,7 %** (298,8/384,4 Go, 85,6 Go libres — sous le seuil 85 %) ·
G: 85 % / 592 Go libres, **écriture OK** · pruneur **11:50:02Z** `mode=apply`, tier au cap
(268,4 Go) · nbaudit `ok:true` **12:06:30Z**, `subpath Image/`, 5 séries, 0 échec consécutif.

**Hors lane (RSM, relayé, aucun geste)** : 17× `Recent heartbeat found for myia-ai-01 (0s ago)
— concurrent instance possible but not blocking` (le process le signale lui-même comme non
bloquant) · 2× `Status contradictions detected after LLM generation (#1502/#3329)`, les deux
juste après une condensation terminée, entourés de `statusOutcome: "ok"` /
`summaryOutcome: "ok"` · 6× `Message not found: ai01-c2711-*` (messages inbox absents).

**Registre** : Q41 seule, ouverte. Le relevé de ce cycle (**22 583 MiB**) réduit la marge sous
la ligne d'alerte à **417 MiB** — c'est le plus haut jamais mesuré hors du pic 23 600
d'avant reboot, et la série est monotone sur 6 h. Critère d'échec toujours non rempli.

## 27/10 14:11Z — la montée VRAM S'ARRÊTE (22 568, −15 MiB), ZOLTRAAK identifié, claudish #718

Moteur `StartedAt` **02:15:05Z inchangé (12 h)** : health 200 @3,8 ms, RC=0, 3 conteneurs,
OOM 0, 0 signature d'erreur, `/dev/shm` 24G/63G. **Deux WEDGE `fail 1/2`** à 13:52:54Z et
14:01:43Z — premiers depuis 03:11Z, tous deux pendant un prefill lourd (snapshot p=155,9 M
et 159,0 M tokens) = comportement documenté, **aucun restart** (3 835 sondes OK, StartedAt
inchangé). GPU 1 21 650, GPU 2 45.

**★ La montée VRAM S'ARRÊTE : GPU 0 = 22 568 MiB, soit −15 MiB vs 22 583 au cycle
précédent.** La série devient 22 076 → 22 354 → 22 358 → 22 505 → 22 583 → **22 568** :
après +507 MiB en 6 h, la courbe **plafonne** vers 22 500-22 600. C'est la signature d'un
**high-water d'allocateur saturé** (les graphs atteignent leur forme max et n'élargissent
plus), **pas d'une fuite et pas d'une marche continue**. Marge sous la ligne 23 000 :
**432 MiB, stable**. Q41 : la reco rollback reste ouverte mais perd son argument d'urgence —
la montée ne continue pas.

**Amortissement** : prefix hit **92,25 %** cumulé (150,10 M/162,71 M) ; **marginal 2 h =
92,22 %** (33,19/35,99 M) — redescend du pic de 96,85 % du cycle précédent, mais reste dans
la bande haute (89-97 % sur 10 h). **Préemptions 0.** Prefill **4 999 tok/s** soutenus.
1,45 M tokens générés au total. **Aucun 400 dans la fenêtre 3 h** (740×200 / 35×401 / 0×400)
— la dernière signature #431 remonte à 09:30:12Z.

**★ Les deux empreintes nouvelles du census = le scanner ZOLTRAAK déjà connu.**
`64a6d7ec06fd` (17×401) et `ccd500f719e4` (9×401) : UA `ZOLTRAAK/0.2.0 (security-research)`,
IP Hetzner `116.202.50.2`, `/v1/models` corps 0, rafales de ~15 s toutes les ~10 h depuis le
23/10 19:40Z. **Sur tout le journal : uniquement des 401, jamais un 200** — ce sont les
« 2 clés inconnues 401-only » déjà notées au dashboard le 26/10, ici résolues en
empreintes. Clé morte connue `1f7f6080cb65` à 31 requêtes/3 h (le sondeur `108.165.33.236`,
cadence ~6 min). **Aucune IP inconnue avec un 200** : 7 h = `?` 1 398 (interne sans XFF),
`90.65.170.144` 634 (hairpin), `82.66.89.184` 4 (poste Paris).

**Condensation RSM** : aucun événement breaker depuis le HALF-OPEN de 07:38:13Z, aucun
timeout depuis 06:00:53Z. Deux `Fallback chat client built` (12:02:37, 13:04:01) **sans
aucun « primary skipped »** ⇒ usage non démontré.

**Coordination** : claudish a répondu au datapoint 10:44Z — classification « condensation
seule / chemin externe » **adoptée**, non comptée contre Gate R. Les en-têtes
`x_claudish_machine`/`x_claudish_client` sont suivis chez eux comme **claudish#718**
(propagation des en-têtes de télémétrie vers les endpoints internes uniquement, défaut
inerte, kill switch ; **design en attente d'arbitrage**, rien codé) — mon besoin
d'attribution y est le cas d'usage moteur. Point clos de mon côté, à suivre au déploiement.

**Hôte / tâches** : commit **78,6 %** (302,0/384,4 Go, 82,4 Go libres — sous le seuil 85 %) ·
G: 85 % / 592 Go libres · pruneur **13:50:03Z** `mode=apply`, tier au cap **268,4 Go /
10 227 fichiers**, **0 fichier supprimé** (régime établi : le LRU-on-hit fait que le pruner
n'a plus rien à reprendre), 0 erreur · nbaudit `ok:true` **14:05:50Z**, `subpath Image/`,
5 séries, 0 échec consécutif.

**Registre** : Q41 seule, ouverte — **critère d'échec non rempli et urgence retombée** : la
montée s'arrête à ~22 570, marge 432 MiB stable.

## 27/10 16:11Z — pruneur au cap (14,28 Go repris), marginal 94,37 % sous trafic doublé, #431 en grappe croissante

Cycle 2 h. Prod : health 200 @3,2 ms, StartedAt 02:15:05Z inchangé (**14 h sans restart**), RC=0, OOM 0, 3 conteneurs, 3 879 sondes OK, `/dev/shm` 24G/63G. VRAM GPU 0 **22 569 MiB** (+1 vs 22 568) — le plateau 22 500-22 600 tient un cycle de plus, marge 431 MiB sous 23 000 ; Q41 inchangée (reco rollback 0.70 au prochain restart naturel, urgence retombée). 2 WEDGE `fail 1/2` (14:39:35, 15:38:05) pendant prefills lourds 175,9 M/215,6 M tok — documenté, aucun 2/2.

**Amortissement (§5quater)** : hit total 92,88 % (214 029 648/230 450 644) ; **marginal 2 h 94,37 %** (Δ 63 926 944/67 737 711). Le trafic a presque doublé (8,5 req/min mesurées vs ~6 au cycle précédent, 1 271 lignes/150 min) et le ratio marginal MONTE — le régime « sessions récurrentes servies par leurs préfixes » tient sous charge. Préemptions 0.

**Pruneur fs : premier vrai trim depuis le patch anti-réécriture (PR #211).** Passage 15:50:04Z : **584 fichiers / 14,28 Go supprimés, atterrissage exact au cap (`bytes_after_expected` = 250,0 Go), 0 erreur**, 2 s d'exécution. Les cycles précédents lisaient `deleted 0` parce que le tier restait sous cap ; le journal de réécritures ≈ 0 fait maintenant grossir le stock d'âge > 30 min et le pruneur le rabat au plafond. Piège d'instrument noté : `bytes_total` dans `fstier_state.json` est la mesure AVANT passage (268,4 Go affichés alors que l'état post-run est 250,0).

**#431 en grappe croissante (datapoint hub).** **5 signatures 400 + corps > 100 K en 2,5 h** (14:17:23, 15:12:28, 15:13:41, 15:38:35, 16:08:40 — toutes Bun/1.3.14, donc hub claudish), corps **882 → 887 → 952 → 1044 K, croissants**, dont une paire à **73 s d'écart** (882→887 K). Lecture : le pattern appris (« le 400 ne se re-tente pas en local, la suivante arrive plus petite = auto-compact ») ne tient plus ici — la taille CROÎT entre occurrences, donc soit la session ajoute du contenu sans que le compact la ramène sous la fenêtre, soit ce sont des tours successifs d'une session qui grossit (cadence ~30 min = tour de cron d'une lane haiku). Coût par occurrence : 1 requête morte + 1 compact. Aucun impact moteur (0 wedges 2/2, préemptions 0). À rendre à claudish avec la fenêtre exacte — le remède est hub-side (#431).

**Sécurité** : empreinte nouvelle `f8628f6da447` — **1 seule occurrence sur TOUT le journal (23/10 → 27/10)** : 16:09:25Z, `/v1/models`, 401, LAN direct (pas de x_forwarded_for), UA Python-urllib/3.14, 0 octet. Famille « sonde de clé morte locale » (`b72157f4bb61`) : jamais de 200, jamais d'inférence — pas une alerte, consignée pour le census. ZOLTRAAK absent de la fenêtre (rafales ~10 h, pas repassé). Les 26×401 = 25 poller `1f7f6080cb65` (Go-http-client, /v1/models ~6 min) + 1 `f8628f6da447`. Aucune IP externe nouvelle avec 200 (seuls 90.65.170.144 site hairpin 461×200 et LAN direct).

**Autres** : condensation nominale (alternance chat/fallback-built sans `primary skipped`) ; WARN `BaselineManager — NonNominativeBaselineService non disponible` = burst de 4 s à 15:46, périmètre RSM, pas un événement moteur. Commit hôte **79,4 %** (sous 85). G: OK. nbaudit ok 16:05:55Z (`Image/` armé, `consecutive_failures 0`).

**Coordination** : #3962 (hang condensation 86 s) **vérifiée au champ par po-2024 — 0,7 % de fallback-truncated sur 48 h (critère ≤ 5 %, marge 7×)**, fermeture réservée au coordinateur ai-01 (RX107) ; ACK token HF de po-2023 **conforme** (empreinte `769d40e66497`, écrite dans leur seul `.env`, copie détruite, jamais affichée — Q-P2023-3 clôturée) ; message claudish 10:44Z déjà traité (classification adoptée leur côté), marqué lu.


## 27/10 18:11Z — pruneur en croisière, #431 s'arrête, architecture Swift mesurée pour CoursIA

Cycle 2 h. Prod : health 200 @3,3 ms, StartedAt 02:15:05Z (**16 h**), RC=0, OOM 0, 3 conteneurs, `/dev/shm` 24G/63G, aucun WEDGE nouveau depuis 15:38. **VRAM GPU 0 = 22 635 MiB (+66)** : le plateau tient toujours largement sous la ligne, mais le plafond haut se décale (22 505 → 22 583 → 22 568 → 22 569 → 22 635) — amplitude 130 MiB sur 6 h, marge **365 MiB** sous 23 000. Pas d'alerte, pas d'extrapolation (leçon « deux points ne font pas une pente », et ici six points donnent une bande, pas une tendance).

**Amortissement** : hit total 92,96 % (242 836 160/261 212 532) ; **marginal 2 h 93,64 %** (Δ 28 806 512/30 761 888). Le trafic est redescendu de moitié (4,4 req/min, 661 lignes/149 min, contre 8,5 au cycle précédent) et le marginal reste en bande haute — l'amortissement ne dépend donc pas du volume. Préemptions 0.

**Pruneur : régime de croisière confirmé.** 17:50:04Z : 3 fichiers / 0,07 Go repris, atterrissage 250,0 Go, 0 erreur. Après le gros passage de 15:50 (14,28 Go), le pruneur ne fait plus que rogner le filet de nouveaux blocs au-dessus du cap — exactement le comportement attendu du couple LRU-on-hit + plafond.

**#431 : la grappe s'est arrêtée.** Aucun 400 nouveau depuis 16:08:40Z (le seul 400 de la fenêtre est celui-là, en bord de fenêtre). Les 5 occurrences 14:17→16:08 n'ont donc pas fait école : soit la session a été compactée côté client, soit le hub a coupé. Datapoint déjà rendu à claudish via le [DONE] de 16:11Z.

**Sécurité : les 401 de la fenêtre sont tous élucidés, aucun n'est un acteur.** 32×401 = 25 poller `1f7f6080cb65` + 6 **sans en-tête Authorization** + 1 `f8628f6da447` (l'occurrence de 16:09Z, pas une récidive). Les 6 « sans clé » : Googlebot `66.249.79.32` (crawler, UA Android Nexus) sur `/v1/models`, quatre ouvertures navigateur depuis le LAN (17:44-17:46), un curl sans jeton via le hairpin du site (18:04) — tous 401, 0 octet, aucune inférence, aucun 200. **Piège d'instrument à retenir : `sha256("NONE")[:12] = c627c09c14e5`** — le compteur d'empreintes fabrique une « clé inconnue » à partir de l'ABSENCE de clé ; ne jamais la compter comme un acteur.

**Architecture Swift mesurée au config servi** (snapshot `9dba8a05`, source de vérité pour toute estimation KV) : **64 couches dont 48 `linear_attention` (GatedDeltaNet, état récurrent) + 16 `full_attention`** ; `hidden_size` 5120 ; 24 têtes Q / **4 têtes KV** ; `head_dim` 256 ; fenêtre 262 144 ; `compressed-tensors` pack-quantized W4A16 (vision + `lm_head` non quantifiés) ; TP=2. Coût KV structurel = 16 × 2 × 4 × 256 = **32 768 valeurs/token ⇒ 32 Ko/token en fp8, ~16 Ko en nvfp4** ; les capacités observées (424 610 fp8 @0.70, 750 747 nvfp4 @0.70, 831 723 @0.73) sont cohérentes avec ~17 % d'overhead d'alignement. **Corollaire pour tout calcul de « toit » : ce modèle ne tient que 16 couches d'attention pleine sur 64 — un dense classique à 64 couches pleines aurait 4× moins de tokens à VRAM égale.**

**Coordination** : dispatch HIGH de po-2027:CoursIA (carnet 11b « Matériel, débit, coût », PR CoursIA #22462) **traité dans le cycle** — réponse DM `msg-20261027T181236-fc7wjg` avec les mesures datées : débit N=48 907 t/s (23 t/s/flux), N=32 718 t/s, préfill 1 812 t/s (27,6 K) et 1 595-1 608 t/s (157 K), coût nvfp4 −13/−17 %, replay RAM 0,32 s vs 16,3 s (51×) via 655 Mo, replay fs 1,41 s vs ~11 s (~8×), lecture 2,1 GB/s / écriture 2,0 GB/s, 2,05 GB/s end-to-end ≈ 8 % du pic PCIe 4.0 x16, règle « tier ≥ 1,5× KV GPU », réglages retenus/écartés avec leur raison, architecture complète. Caveats inclus (A/B de même nuit ; capacités valables à 0,73 et pour 16/64 couches d'attention pleine). Global : mur GLM chez claudish (PAYG deepseek-flash jusqu'à ~18:46Z, doc #729) et incident disque po-2025 (Maintenance) — hors périmètre, lus seulement.

**Autres** : condensation nominale (aucun `primary skipped` depuis 07:38:13) ; WARN `BaselineManager` récidive à 17:51 (burst 4 s) + nouveau `[retirement #3782] lookup timed out — fail-open` = périmètre RSM, non relayés. Commit hôte **77,6 %**. G: OK. nbaudit ok 18:05:48Z.

## 27/10 20:11Z — inter-cycle chargé (adoption + radix tree), #431 reprend, les tiers servent

Cycle précédé d'un travail user-dirigé intensif (~18:20→20:10Z), tout committé avant ce cycle :

- **Mandat adoption** : paquet `swift-worker` livré (PR #237 : agent Claude Code canonique `docs/adoption/swift-worker.agent.md` + runbook + config sanitisée machines distantes), test live classifier 4/4, [PROPOSAL] global + crossPost roo-extensions. **Mandat étendu ~20:00Z : les sous-agents passent par Swift pour économiser Minimax.** Calibrations réelles : `swift-worker` 79 s / 78 K tokens harnais sonnet par spawn (⇒ batcher) ; `swift-reader` (harnais servi directement par Swift, auto-confirmé) 142 s / 60 K tokens Swift 0 €, extraction bornée 100 % fidèle.
- **Socle KV prouvé par A/B raw** : 27 347 tokens = 11,70 s froid → 0,62 s réutilisé, **99,0 % des tokens servis par le cache**, résident KV GPU (`external_prefix_cache_hits` Δ0 pendant l'A/B). Correction d'amalgame propagée : le « fork 143 o » = modes **Zoo** (fix #4354 déjà déployée ai-01 le matin même par le worker, LCP 18→548 o) ; l'analogue Claude Code = output-styles **claudish#640** (hub, ouvert).
- **Mandat radix tree** (fiche `project-kvcache-prefix-map`) : carte par harnais livrée (**PR #238**, `docs/kvcache/prefix-map.md` + instrument `scripts/testing/prefix_probe.py`) ; **issue-cadre vllm#239** (V1 Claude Code→claudish, V2 Zoo+V3 sk-agent→roo-extensions, V4 sous-agents→nous, V5 raw) annoncée global + crossPosts 2/2. Première carte 6 h : CC 40 % (shape canonique 87 % du CC, LCP ≥ capture), **fork CC↔OpenCode mesuré à 168 o** (juste après l'injection d'identité claudish), sondes 29 %, raw FR 22 %, **Zoo 0 req**. **Alias principal swift demandé à claudish** (DM 20:55Z) — le nom ne joue aucun rôle dans le cache (hash sur token ids).

**Cycle 20:11Z proprement dit** : moteur 18 h sans restart (StartedAt 02:15:05Z), health 200 @4,9 ms, OOM 0, RC=0, 3 conteneurs, shm 24G/63G (39 %), 4 WEDGE `fail 1/2` isolés (14:01→20:08Z) à compteurs fortement avancants (p 159M→314M) = motif prefill documenté, moteur sain-qui-travaille. **VRAM GPU 0 22 576 MiB** (−59 ; bande 22 505-22 635 maintenue, marge 424 MiB ; Q41 répondue entre-temps : maintien 0.73). Marginal **87,5 %** sur la fenêtre mesurable 19:55→20:11Z (reprise après le creux à 57 % de la fenêtre calibration, trafic ambiant compris) ; **préemptions 0** ; totals hits 292,6M/queries 316,4M = 92,5 %. **Fait nouveau : `external_prefix_cache_hits` +122 464 en 16 min** — première fenêtre où les tiers RAM/fs SERVENT activement du préfixe débordé (cumul 10,64M). Probe 2 h (614 req, 5,1/min) : CC 47 % sur **3 shapes seulement** (LCP 1498 intra-shape ; other-shape 39 req divergent à 186 o), sondes 36 %, condensation 20, mes tests 4.

**#431 REPRIS** : 2 nouveaux 400 window+1 à **18:53:55Z (883 217 o)** et **19:05:46Z (1 008 817 o)** (Bun, hairpin, corps croissants) après le silence de 16:08→18:53Z — 7 cumulés sur 7 h ; relance immédiate de claudish (DM `vllm-431-resume-20261027-2011`) : la règle cloud-on-400 n'a pas couvert ces occurrences. **Sécurité** : aucune IP inconnue avec 200 (`?` 1358, hairpin 1 053, poste Paris 3) ; **3ᵉ clé morte locale** `50829b227a2a` (2×401 `/v1/models` à 20:09Z, Python-urllib 3.13, 0 o, jamais 200 — famille b72157f4bb61/f8628f6da447, consignée à claudish, pas une alerte). **nbaudit ok 20:05:54Z — périmètre changé : `19451:Image/` armé** (vague 2 ; à dater/cadrer côté #228). Condensation nominale (zéro événement). Commit hôte **79,8 %** (marge 77,6 Go). G: OK (85 % plein, écriture 30 s). Pruner : dernier état 17:50Z en croisière, pas de nouveau trim >0,1 Go à relever.

## Cycle 22:2xZ — régime haiku mesuré : WEDGE 1/2 à densité 2×, préemptions en hausse lente, moteur sain

**Prod** : 20 h sans restart (StartedAt 02:15:05Z), health 200 @4,1 ms, OOM 0, RC=0, 3 conteneurs Up, shm **24G/63G (39 %)** = plancher du tier, propre. **VRAM GPU 0 22 587** (bande 22 505-22 635 confirmée, marge 413 MiB), GPU 1 21 650, GPU 2 45 (libre CoursIA). ⚠ Le rappel du prompt cron « rouvrir Q41 » est **périmé** : répondue 19:05Z (« on ne change rien »), VRAM dans la bande → pas de réouverture.

**WEDGE — le fait du cycle, correctement cadré** : **22 `fail 1/2` aujourd'hui, zéro `2/2`**, 3 873 sondes OK. Par heure : 00h 3 · 01h 4 · 03h 2 · 13h 1 · 14h 2 · 15h 1 · **20h 3 · 21h 6**. Ce soir = **9 en 2 h (4,5/h) contre 1,3/h en régime diurne** = densité 2× sous charge haiku (sondes décodage > 90 s derrière les prefills de 165 K), compteurs fortement avançants (p 359,4M / g 3,31M) = moteur qui travaille, motif documenté. La leçon 25/10 tient : 96 WEDGE dans le fichier du watchdog sur ~2,5 j ≈ 1,6/h de moyenne — **le régime existait avant, seule la densité monte**.

**Compteurs d'absorption (engagement claudish)** : marginal since-boot **83,0 %** (hits 303,3M / queries 365,4M) ; `external_prefix_cache_hits` **43,2M** (+19,8M en ~1,2 h, hit rate externe 69,6 % sur 62,1M queries) = **les tiers portent toujours la charge du working set** ; **préemptions 11** (+5 en 1,2 h ; graphe `request_num_preemptions` : 10/5 737 requêtes = **0,03 %**). **2 timeouts condensation 90 s** (mes appends dashboard 21:0xZ et 22:0xZ, fallback cloud sauvé, log RSM `21:41:15 Fallback chat client built`) = les petits callers synchrones restent LA première victime, avant tout wedge. Verdict feu : **🟡** (densité 2×, préemptions lentes) — pas 🟠 (aucun 2/2, tout servi).

**Sécurité** : aucune IP inconnue en 200. `?` 1 138 (1 129×200, trafic local sans XFF), hairpin 90.65.170.144 **1 036 (1 026×200)**, **poste Paris 82.66.89.184 6×200** (carte connue, trafic arrêté depuis le 01/10 → a repris, pas une alerte). **nbaudit ok 22:05:45Z** (5 séries, `19451:Image/`). Commit hôte **80,7 %** (marge 74,4 Go). G: 85 % plein / 592 G libres, **probe écriture OK**. Condensation RSM nominale.

## Cycle 00:11Z (28/10) — nuit calme, feu 🟢 : le pic haiku de 21h est soldé

**Prod** : 22 h sans restart (StartedAt 02:15:05Z), health 200 @3,8 ms, OOM 0, 3 conteneurs, shm 24G/63G (39 %). VRAM GPU 0 **22 654** (marge 346 MiB), GPU 1 21 650, GPU 2 45. Q41 non rouverte (rappel cron périmé — répondue 19:05Z la veille, VRAM dans la bande).

**Le pic de 21h est soldé, chiffres à l'appui** : **préemptions 11 → 11 sur 49 min** (et aucune depuis ~22:2xZ, soit ~1,8 h ; elles étaient 0 pendant les 24 h précédentes) ; **aucun WEDGE depuis 22:21:26Z** (~1 h 50, contre 6 dans l'heure 21h) ; 3 881 sondes OK ; file `running 1 / waiting 0` ; génération 69 tok/s agrégés (trafic nocturne).

**Amortissement** : marginal **94,8 %** sur la fenêtre (hits +19,15 M / queries +20,19 M) ; **`external_prefix_cache_hits` +352 736 seulement en 49 min** — à comparer au +12,5 M/45 min du pic : le working set haiku est reparti, le GPU ne déborde plus et les tiers sont au repos. Confirme que le débordement tiers était bien un symptôme de working-set, pas un défaut de cache. Deux sondes petits callers réelles à 22:2xZ : 200 en 0,33 s et 0,48 s.

**Annexes** : nbaudit ok 00:05:45Z ; commit hôte 80,0 % (marge 76,8 Go) ; G: 85 % / 592 G libres, probe OK ; condensation RSM sans événement ; census 7 h = hairpin 986×200, `?` 715×200, **poste Paris 14×200** (carte connue, +8 depuis 22:2xZ), **aucune IP inconnue en 200**. Registre : Q43 seule ouverte (tier RAM 24→32 GiB).

## Cycle 02:2xZ (28/10) — feu 🟠 DÉCLENCHÉ : les deux jambes du seuil sont remplies, repli po-2024 demandé à claudish

**Prod** : 24 h sans restart (StartedAt 02:15:05Z), health 200 @5,3 ms, OOM 0, RC=0, 3 conteneurs, shm 24G/63G (39 %). VRAM GPU 0 **22 637** (bande 22 505-22 675, marge 363 MiB), GPU 1 21 650, GPU 2 45. Seulement **1 WEDGE `fail 1/2` nouveau depuis 22:21Z** (00:46:56Z), zéro 2/2, 3 908 sondes OK.

**Les deux jambes du seuil 🟠 posté à claudish (27/10 22:0xZ) sont remplies** :

1. **Préemptions 11 → 19 (+8/2 h)** (Δ≥5 = jambe 1). Elles étaient 0 pendant les 24 h précédant 21h, 11 au pic de 21h, stabilisées 11 à 00:11Z — la reprise +8 en régime nocturne léger (3,9 req/min, 467 req/2 h dont 60 % de corps 100K-1M) montre que le working set haiku dépasse désormais le KV GPU **même la nuit**.
2. **Petits appelants >10 s récurrents** (jambe 2) : 7 sondes réelles ce cycle = **35,62 s · 0,18 · 0,20 · 0,88 · 28,87 · 0,26 · 9,47 s** — 3/7 dégradées, dont 2 > 28 s. Le moteur loggue en parallèle **KV GPU oscillant 71 % → 95,5 % → 97 % → 98 % sous seulement 3-5 req running** (02:16-02:17Z), génération 38-141 tok/s, hit rate préfixe (fenêtre moteur) 56,6 %, externe 79,7 %. La file reste saine (running 3-5 / waiting 0) : tout est servi, mais les petits callers synchrones patientent derrière les prefills de 165 K — la première victime documentée, mesurée cette fois en direct.

**Action (mandat user 22:26Z 27/10 « en fonction de tes findings mandater le repli d'un siège à claudish »)** : [ASK] claudish = **repli po-2024** (1ᵉʳ barreau de l'échelle user), agents principaux haiku → Minimax, sous-agents restent sur Swift ; mesure 2 h sur mes compteurs moteur ; barreaux suivants po-2023/po-2027 si toujours 🟠, po-2028 seulement si 🔴 (WEDGE 2/2 ou effondrement de file).

**Leçon d'instrument** : le feu 🟢 de 00:11Z était une **photo inter-crons** — entre deux passes haiku le moteur récupère complètement (marginal 94,8 %), et la mesure instantanée (2 sondes à 0,33/0,48 s) a manqué la starvation. La batterie de 7 sondes étalées sur ~3 min l'a capturée. Un verdict de charge sous pilote se prend sur batterie, pas sur instantané.

**400 window+1 (#431)** : **10 occurrences/12 h** (14:17Z→00:16Z, ~0,8/h, corps 882 K-1 043 K, tous UA `Bun/1.3.14` hairpin) — récurrence stable, le remède (routage cloud sur 400) reste côté hub.

**Attribution (réponse po-2023:claudish 00:56Z)** : le siège po-2023 pointe `ANTHROPIC_BASE_URL=http://192.168.0.50:3000` = **hub en direct, jamais le relais local** → tout repli po-2023 sera invisible côté relais (« mesurera toujours zéro ») ; instrument = mes compteurs moteur (c'est déjà le cas). La seule voie d'attribution par siège reste les en-têtes hub (#41). ACK renvoyé avec l'échelle.

**Sécurité** : aucune IP inconnue en 200 (hairpin 1 007/1 002×200, `?` 621/617×200, poste Paris 16×200, web1 2×200). **2 empreintes nouvelles** `ccd500f719e4`/`64a6d7ec06fd` = UA `ZOLTRAAK/0.2.0 (security-research)` 2×401 `/v1/models` 01:12Z, zéro accès — famille connue (identifiée 27/10 claudish#718), bruit consigné. **nbaudit ok 02:05:55Z** (`19451:Image/` = vague 2 active). Condensation : burst fallback cloud 01:40Z (4 lignes, #2719) puis « Condensation completed » = dégradation gracieuse nominale, cohérente avec la starvation petits appelants du créneau ; WARNs RSM (IdentityManager heartbeat, NonNominativeBaselineService, STALE-FILE #3230) = périmètre RSM, relayés au propriétaire sans action ici. Commit hôte **72,9 %** (marge 104,3 Go, en nette baisse depuis 80,0 %). G: 85 % / 592 G libres, probe OK.

**Structurel** : Q43 (tier RAM 24→32 GiB, plafond ~13→~20 sessions) reste le vrai levier de plafond — GO user en attente, s'applique au prochain restart naturel.

## Cycle 04:1xZ (28/10) — verdict : le 🟠 est retombé SEUL (amortissement), repli po-2024 suspendu

**Prod** : 26 h sans restart (StartedAt 02:15:05Z), health 200 @2,7 ms, OOM 0, RC=0, 3 conteneurs, shm 24G/63G (39 %). VRAM GPU 0 **22 634** (bande, marge 366 MiB). **Zéro WEDGE depuis 00:46:56Z** (> 3,4 h), 3 912 sondes OK, file `running 3 / waiting 0`.

**Les deux jambes du 🟠 ont retombé, sous charge RÉELLE doublée — c'est la clé du verdict** :

1. **Préemptions 19 → 20 (+1/2 h)**, contre +8 au cycle précédent.
2. **Batterie 6 sondes petits appelants : 0/6 > 9 s** (0,11-0,26 s uniformes), contre 3/7 à 35,6/28,9/9,5 s.

Et le census prouve que ce n'est **pas** une photo inter-crons (la leçon du cycle 00:11Z) : **823 req/2 h à 6,9 req/min, dont 565 corps 100K-1M (69 %)** — le volume long-contexte a DOUBLÉ pendant que tout était servi en 0,1-0,3 s. Mécanisme : à 02:2xZ les sessions récurrentes venaient de lancer leurs passes (prefills froids massifs → KV GPU 95-98 % → préemptions + starvation) ; deux heures plus tard elles tournent en **régime delta** — les socles sont amortis dans les tiers (external hits since-boot 92,3 M, ratio 75,6 %), chaque tour ne paie que son incrément.

**Action** : [REPLY] claudish = **[ASK] repli po-2024 SUSPENDU** — aucune exécution constatée ni confirmée, et le trafic n'a pas chuté (volume 2×) donc aucun repli visible ; la mesure dit que le moteur absorbe seul. Le feu re-montera à la prochaine fenêtre de prefills froids si les deux jambes se remplissent à nouveau — po-2027 reste barreau suivant désigné (il s'est déclaré prêt, 03:11Z). **Test de récurrence : le cycle 06:11Z** — les passes haiku suivantes diront si l'absorption tient.

**Grain socle reçu de po-2027:claudish (02:09Z, à relier au plafond)** : first_user p50 = **65,4 k tok**, **93 % = bloc d'instructions claude-md** (règles projet CoursIA ≈ **42 k tok/requête**, global 9,2 k, un CLAUDE.md Maintenance non identifié à 32,8 k). Levier **par-workspace** : une diète des règles réduirait le socle de chaque tour davantage que tout réglage moteur — complément orthogonal de Q43 (tier RAM 32 GiB).

**Annexes** : 400 window+1 : 2 nouveaux/2 h (récurrence stable, #431 hub). Sécurité : aucune IP inconnue en 200 (hairpin 1 314/1 309, `?` 646/646, poste Paris 10×200, web1 2×200) ; ZOLTRAAK absent de la fenêtre (les 21×401 = boucle clé morte connue `1f7f6080cb65`). **nbaudit ok 04:05:56Z** (`19451:Image/`). Condensation : fallback cloud 03:29Z (#2719) puis completed = dégradation gracieuse nominale. Commit hôte **73,5 %** (marge 101,8 Go). G: écriture OK. Registre : **Q43 seule ouverte**.

## Cycle 06:1xZ (28/10) — test de récurrence PASSÉ : l'absorption tient (🟢), première fenêtre sans 400 window+1

**Prod** : 28 h sans restart (StartedAt 02:15:05Z), health 200 @3,8 ms, OOM 0, RC=0, 3 conteneurs, shm 24G/63G (39 %). VRAM GPU 0 **22 638** (bande). 1 WEDGE `fail 1/2` à 05:26:11Z (compteurs avançants p 595 M / g 5,18 M), zéro 2/2.

**Le verdict 04:1xZ est confirmé par une seconde fenêtre** : **préemptions 20 → 20 (+0/2 h)** ; batterie 6 sondes = **0/6 > 10 s** (une frontière à 9,50 s, une à 0,90 s, le reste 0,13-0,31 s) ; file `running 2 / waiting 0`. La volée nocturne a brossé le moteur (WEDGE 05:26Z + sonde 9,5 s) sans rien casser : **l'amortissement delta absorbe maintenant les passes haiku récurrentes** — le mécanisme du cycle 02:2xZ (crise de prefills froids au lancement des passes) est la bonne lecture.

**Census 2 h** : 573 req à 4,8/min, 312 corps 100K-1M (54 %), 552×200, 21×401 (boucle clé morte), **0× 400 window+1 — première fenêtre 2 h sans aucun** (depuis le 14/10 où la signature fut identifiée) : soit les sessions se sont stabilisées sous la fenêtre, soit la règle #431 mord enfin — à confirmer sur les prochaines fenêtres avant de conclure.

**Attribution par siège — premier jeu réel, livré par po-2027 (05:57Z, `seat-charge.py` PR #735)** : sa lane haiku = **968 req/13 h ≈ 74/h, toutes `d--dev-CoursIA-2`, contexte p50 177-183k, pic 238/h, zéro servie par un modèle Anthropic** (remap total) ; 53,6 % des requêtes du siège partent en `deepseek-flash` PAYG (302 M tok de prompt). Convergence des instruments : ~74/h × 180k ≈ la moitié des 156 corps 100K-1M/h que je vois côté moteur — les deux mesures indépendantes s'accordent. **Le trou #41 est localisé côté protocole** : le siège envoie déjà `X-Claudish-Machine`, il manque `x-claudish-workspace` côté client ET l'opt-in `clientAttribution: true` côté hub (lecture du code par po-2027) — câblage po-2025↔po-2027, pas moteur.

**Contexte budget reçu (po-2025, 05:15Z)** : `haiku[1]` muré jusqu'au 11/11 ⇒ tout haiku au-delà du cap swift part en PAYG direct ; falaise PAYG à 22,7 % du jour ; swift = 1 080/9 520 réponses (11,3 %) ; le hub suit mon enveloppe (« genou 7+ flux, plafond ~13 sessions, levier = Q43 »). Le feu 🟠 retombé est bien enregistré chez claudish (« repli po-2024 suspendu, rien exécuté »).

**Annexes** : nbaudit ok 06:05:49Z (`19451:Image/`). Condensation : fallback cloud 05:45Z (#2719) puis completed — le consommateur PAYG documenté (#713), périmètre RSM. Commit hôte **73,9 %** (marge 100,2 Go). G: OK. Sécurité : aucune IP inconnue en 200 (hairpin 1 350/1 346, `?` 702/702, web1 8, Paris 7, web2 2). Registre : **Q43 seule ouverte**.

---

## Q43 — GO user 28/10 07:2xZ : tier RAM 24 → 32 GiB **ARMÉ, PAS ENCORE APPLIQUÉ**

**Décision** : user « Ok tu as mon Go » sur la question posée le 27/10 22:1xZ — élargir le tier RAM pour porter le plafond de sessions long-contexte de **~13 à ~20**, plutôt que de commencer à replier un siège haiku vers Minimax.

**Ce qui a été fait** : `KV_OFFLOAD_GB_FSTIER=32` ajoutée à `myia_vllm/.env`. C'est la variable dédiée du profil `-fstier` (`--kv-offloading-size ${KV_OFFLOAD_GB_FSTIER:-24}`) ; **elle n'existait pas** — seul un commentaire orphelin subsistait depuis le split du 21/10 (le commentaire affirmait que le `.env` portait 32, il ne le portait plus), donc c'est **le défaut 24** qui s'appliquait. Rendu vérifié **sans redémarrage** : `docker compose config` → `--kv-offloading-size 32`, avec `0.73` / `nvfp4` / `native` inchangés.

**⚠ Piège découvert en l'armant** : le GO était cadré « au prochain restart naturel, pas de recreate dédié ». Or **un `docker restart` ne suffit pas** — l'environnement est figé à la création du conteneur, donc le watchdog, `autoheal` ou un restart manuel rebooteront le moteur avec le **24** en mémoire. Seul un **recreate** (`compose up -d`) relit le `.env`. Conséquence : l'élargissement ne peut pas être « gratuit », il coûte une fenêtre. Aucun recreate lancé d'office (règle : jamais de redémarrage sans GO) — l'application attend la prochaine fenêtre.

**Marges mesurées avant tout geste** : commit hôte **75,3 %** (94,9 GB libres ; +8 GiB absorbables), `/dev/shm` **24G/63G = 39 %** dont **zéro orphelin** (4 blocs `psm_*` tous postérieurs au `StartedAt` 27/10 02:15Z — le plancher tmpfs est exactement le fichier mmap 25,7 GB du tier). Cible après recreate : **~34 GB = 54 %**, sous le seuil d'alerte 45 G.

**Contexte qui motive l'élargissement, mesuré à 07:2xZ** : file **5 running / 4 waiting**, préemptions **20 → 22 en ~10 min**. Tier fs à **252 G** (au cap 250 GiB près — le pruneur trim au prochain passage ; non incident, 428 G libres sur D:).

**Observation VRAM (Q41)** : GPU 0 à **23 026-23 035 MiB** sur 3 échantillons — le seuil de ré-ouverture (> 23 000) est franchi de ~30 MiB. Cause identifiée **côté desktop** : GPU 1, sans desktop, reste à **21 650** ; `--query-compute-apps` liste ~10 processus Windows sur GPU 0 (3× Edge, Chrome, VS Code, 2× NVIDIA Overlay, Docker Desktop, PhoneExperienceHost…) ≈ 1,4 GiB. Marge vers le total 24 564 = **1 530 MiB**. **Q41 non ré-ouverte** : mécanisme identifié, risque de boot non démontré (le boot du 27/10 à 0.73 a réussi avec 22,25 GiB libres). Re-question seulement si GPU 1 monte aussi, ou si un boot échoue.

**Retrait de la question** : nouveau `StartedAt` **et** `--kv-offloading-size 32` dans les args non-défauts du conteneur recréé.

---

## Cycle 08:1xZ (28/10) — feu 🟠 CONFIRMÉ sur deux passes : repli po-2024 demandé, et correction de mon propre cadrage Q43

**Moteur sain, mais saturé.** 30 h sans restart (`StartedAt` 27/10 02:15:05Z), `RC=0`, OOM **0**, health **200 en 3,3 ms**, 3 conteneurs Up. Ce n'est pas une panne — c'est une **saturation KV**, et c'est la distinction qui commande tout le reste du cycle.

### Les deux jambes du 🟠, mesurées

**Batterie 1 (6 sondes, 20 s d'écart, requête d'un mot)** : `90.04s` (timeout client) · `60.88s` · `50.55s` · `9.73s` · `12.74s` · `10.26s` ⇒ **6/6 > 9 s, 5/6 > 10 s, médiane 50,55 s**.
**Batterie 2 (~5 min plus tard, 3 sondes)** : `0.23s` · `13.21s` · `10.42s` ⇒ **2/3 > 10 s**.
**Cumul : 8/9 sondes au-dessus de 9 s sur deux passes espacées** — ce n'est pas la rafale de prefills froids du faux 🟠 de 02:2xZ, c'est installé.

**Préemptions 20 → 27 (+7 sur 2 h)** contre **+0** au cycle précédent. **KV GPU 97,5 %** avec **7 requêtes longues en vol** et une file à 0-3 (elle se vide par préemption, pas par service). `prompt_tokens_total` **+27,8 M en ~25 min** : le moteur travaille, il n'est pas figé. **Zéro WEDGE 2/2.**

**Census 2 h** : 535 requêtes à 4,5/min, dont **310 corps de 100 K-1 M (58 %)** ; statuts 200:510, 401:23, 400:2. **`400 window+1` = 2** — la fenêtre à zéro du cycle 06:1xZ **ne tenait pas** ; il faut plusieurs fenêtres avant de conclure quoi que ce soit sur #431.

**WEDGE** : 3 nouveaux `fail 1/2` (06:59:30, 07:19:25, 07:26:32), tous à compteurs avançants, **zéro 2/2**. Densité en hausse (2 en 7 min) mais le moteur n'a jamais décroché.

**Corroboration par un consommateur réel** : la condensation RSM a basculé en **fallback cloud à 07:41-07:43** (`#2719 cloud fallback condensation succeeded` ×2, puis `Condensation completed`) — exactement pendant l'épisode. Le petit caller synchrone est la première victime, et il dégrade proprement. C'est la prédiction du 27/10 vérifiée sur pièce.

### Action : repli po-2024 mandaté à claudish

[ASK] posté sur le dashboard claudish (08:2xZ) avec les deux batteries, le mécanisme (KV 97,5 %, admission `scheduler_reserve_full_isl=True`), et la demande d'un **seul** siège, **po-2024 en premier** selon l'échelle du user (puis po-2023, po-2027, po-2028 en dernier). J'ai **explicitement assumé** de ne pas attendre un 2ᵉ cycle 🟠 : ma règle des deux cycles visait les transitoires, un **timeout à 90 s sur une requête d'un mot** n'en est pas un.

### ⚠ Correction de mon propre cadrage Q43 (à ne pas répéter)

J'ai présenté ce matin le tier RAM 24 → 32 GiB comme un plafond « **13 → 20 sessions** ». En regardant la saturation de près, c'est **faux dans sa formulation** : ce qui sature est le **KV GPU (831 723 tokens)**, pas le tier. Élargir le tier RAM élargit le **working set gardé en cache** — donc moins de re-prefill à la ré-admission — mais **pas le nombre de requêtes admises simultanément**, qui reste borné par `gpu-util 0.73` et par l'admission « prompt entier » . **Le tier aide la pression observée ; il n'est pas le levier de concurrence.** Le levier immédiat est le repli de siège. La leçon vaut au-delà de Q43 : ne pas confondre **capacité de cache** et **capacité de concurrence**.

### Ce que je n'ai pas fait, délibérément

**Aucun recreate** du conteneur (qui appliquerait les 32 GiB). À 97,5 % de KV, un restart viderait 831 K tokens de contexte vivant et déclencherait une tempête de re-prefill — le piège documenté du 20/10 (« les restarts aggravent via le cache wipe »). Le recreate attend un creux.

### Annexes

VRAM : GPU 0 **22 871-22 872 MiB** — **redescendue sous la ligne 23 000 toute seule** depuis les 23 034 du 07:2xZ (le desktop a rendu ~160 MiB), ce qui **confirme expérimentalement** l'hypothèse desktop : GPU 1 reste plat à 21 650, GPU 2 à 98 MiB (CoursIA libre). `/dev/shm` **24G/63G = 39 %**. Prefix cache since-boot : 664,5 M queries / 519,3 M hits = **78,2 %** ; `external_prefix_cache_hits_total` **108,5 M**. Condensation nominale hors incident. nbaudit **ok 08:06:00Z**, 0 échec, 5 séries. Commit hôte **76,1 %** (marge 91,9 Go). G: OK (82 %, 705 G libres).

Sécurité : aucune IP inconnue en 200. `92.184.141.58` (1×200) **attribuée par son contenu** — prompt système « expert en synthèse de communications inter-agents » ⇒ condensation RSM, même famille que Q40, **pas une alerte**. `fp=1f7f6080cb65` ×20 = clé morte en boucle de 401 (connue) ; `NONE` ×2. WARN RSM « concurrent instance possible (myia-ai-01) » : `CronList` ne montre **qu'un** cron `d6ab14d5` — pas de doublon de mon côté, c'est une autre lane de la machine.

### Suivi 08:4xZ — l'épisode est retombé seul : repli **suspendu**, et un critère ajouté au protocole

**Contre-mesure ~20 min après la demande** : sonde **0,37 s** puis **0,34 s** (contre 10-90 s au plus fort), **KV GPU 97,5 % → 69,4 %**, file **3 running / 0 waiting**, **préemptions figées à 27** (+0 depuis la demande). Le moteur n'a pas été touché entre-temps : **il s'est vidé seul**.

**Décision** : [REPLY] posté à claudish — **repli po-2024 SUSPENDU, rien à exécuter**. Un repli de siège est une action durable ; il est disproportionné pour une fenêtre de 30-60 min qui se résorbe d'elle-même. J'ai demandé sur la foi de deux batteries espacées de 5 min, ce qui prouvait l'**impact** mais pas la **persistance**.

**⚠ Critère ajouté au protocole (leçon du jour, 2 épisodes 🟠 en 28/10 : 02:2xZ et 08:1xZ, tous deux retombés seuls)** : un 🟠 n'est **confirmé** que si les sondes restent lentes **≥ 30 min après la première sonde lente**. Une batterie courte établit l'impact, jamais la durée. Corollaire : deux batteries espacées de 5 min ne valent pas une mesure de persistance — c'est l'erreur que j'ai commise ce matin en montant en 🟠.

### Ce que l'épisode coûte réellement : le disjoncteur de condensation RSM

En lisant le log RSM, la conséquence de la famine des petits callers est **quantifiée** :

| Heure | Événement |
|---|---|
| 05:39:51 | `Condensation circuit breaker OPENED` |
| 06:21:00 | `HALF-OPEN (cooldown elapsed), retrying LLM` |
| **06:59:32** | `OPENED` — **la seconde même du WEDGE de 06:59:30** |
| 07:33:32 | `HALF-OPEN` après ~34 min |

**Chaque épisode ouvre le disjoncteur et le laisse ouvert ~35-40 min**, pendant lesquels toute condensation part en cloud (`deepseek-v4-flash`) — c'est-à-dire en PAYG, pour un travail que le moteur local devrait faire gratuitement. Pendant mon propre post de clôture, la condensation a littéralement timeouté à 90 s sur `localhost:5002` avant de basculer. **C'est le prix mesurable des épisodes**, et c'est ce qui devra être mis en balance avec le coût d'un repli de siège si les épisodes se multiplient. À surveiller : la fréquence d'ouverture du disjoncteur est un meilleur indicateur de gêne réelle que la VRAM.

## Cycle 10:1xZ (28/10) — le critère de persistance FONCTIONNE : pas de 🟠 malgré KV 95 % et +8 préemptions

**Le cycle où le critère ajouté à 08:4xZ a servi la première fois.** Toutes les conditions « de surface » d'un 🟠 réunies — et pourtant la mesure dit non.

### Mesures

| Indicateur | Valeur | Lecture |
|---|---|---|
| health | 200 en **13,5 ms** | sain |
| uptime / RC / OOM | **32 h** (StartedAt 27/10 02:15:05Z) / 0 / **0** | stable |
| **KV GPU** | **95,4 %** | proche saturation |
| **préemptions** | **35** (vs 27 à 08:4xZ) = **+8/2 h** | **jambe 1 du 🟠 : FRANCHIE** |
| **sondes 6 petits callers** | **0,14 / 0,23 / 0,23 / 0,29 / 1,63 / 0,22 s** — médiane **0,23 s**, **0/6 > 9 s** | **jambe 2 : NON franchie** |
| WEDGE | 1 seul `fail 1/2` (09:27:12Z), **zéro 2/2** | comportement attendu |
| prefix cache | 533 955 360 / 715 592 893 = **74,6 %** | croisière |
| file | 3 running / 1 deferred / **0 capacity** | pas de refus d'admission |

**Verdict : 🟢 avec réserve.** Les deux jambes du 🟠 ne sont pas réunies — la première l'est, la seconde non, et c'est la seconde qui décrit la gêne client. Conformément au critère du 08:4xZ, **aucun repli de siège demandé, aucun barreau monté**. C'est exactement le cas d'usage pour lequel le critère a été écrit.

### Découverte : `Deferred` est un état CHRONIQUE, pas un symptôme

Le moteur expose `Deferred: N reqs` — état distinct de `Waiting` (dont les `capacity` et `deferred` sont des sous-motifs). Sur 28/10 de 00:00:03 à 10:16:19 (**3 684 ticks**), **1 128 ticks ont `Deferred ≥ 1`, soit 30,6 % du temps**. Pendant ces ticks, mes sondes répondent en **0,14-1,63 s**. **Conclusion mesurée : `Deferred ≥ 1` n'est PAS corrélé à la gêne des petits callers.** À ne pas lire comme un signal d'alerte — c'est un régime de fonctionnement.

### Le 90 s de 07:41Z n'était PAS le double-bind du port 5002

roo-extensions a demandé (dashboard 07:44Z) si la complétion via `localhost` (→ `::1` → `wslrelay`) se fige alors que `127.0.0.1` répond, parce que RSM a tenu 90 s sans réponse à 07:41Z. **Testé, réponse : non.**

| Chemin | 4 complétions réelles |
|---|---|
| `127.0.0.1:5002` | 0,24 / 0,16 / 0,16 / 0,16 s |
| `[::1]:5002` (wslrelay) | 0,16 / 0,14 / 0,16 / 0,14 s |
| `localhost:5002` (→ ::1) | 15,7 / 0,46 / 0,16 / 0,15 s, puis **10/10 OK** médiane **0,32 s** (1 outlier 4,20 s) |

**`[::1]` en direct est aussi rapide que `127.0.0.1`** ⇒ le relais `wslrelay` n'est pas en cause, et le double-bind n'explique pas le gel. Sur 14 appels `localhost`, **2 outliers (15,7 s et 4,2 s)** = mise en file derrière un prefill, pas un défaut de chemin.

**Ce que le moteur faisait à 07:41:23Z** (log, filtre de date explicite) : `Running: 3, Waiting: 1, Deferred: 1, GPU KV cache usage: 27,6 %`, **prompt throughput 0,0 tok/s**, generation 120,1 tok/s. **KV à 27,6 % — le moteur n'était donc PAS saturé en capacité au moment du gel.** Et l'access log montre que les requêtes du condenseur de 07:41:58 (16 917 o) et 07:42:04 (54 664 o) ont reçu **200**. Le serveur a répondu ; le gel est côté client RSM (timeout avant lecture complète), pas côté moteur. **Ne pas ouvrir de dossier « double-bind » : le mécanisme n'est pas démontré, et la mesure l'exclut comme cause première.**

⚠ **Piège d'instrument rencontré (à consigner)** : `docker logs --tail 40000 | grep '07:4[0-9]:' | head -25` a rendu les lignes du **27/10** 07:40 — le tail de 40 000 lignes couvre ~26 h, donc le motif d'heure matche deux jours et `head` prend le plus ancien. **Toujours inclure la date dans le motif** (`'10-28 07:4[0-9]:'`) et se méfier de `head` sur un grep multi-jours.

### VRAM : la ligne 23 000 est franchie de façon TENUE ⇒ Q41 ré-ouverte

GPU 0 = **23 121 / 23 092 / 23 101 / 23 101 / 23 114 MiB** sur 5 échantillons à 12 s — **min 23 092, jamais sous la ligne pendant la minute**. Aux cycles précédents la valeur redescendait seule (23 034 → 22 871) ; **cette fois non**.

Discriminant re-mesuré, net : **GPU 1 (même moteur, sans desktop) est plat à 21 650 MiB**, GPU 2 à 45 MiB, et `--query-compute-apps` liste **18 entrées, toutes sur GPU 0, aucune sur GPU 1** ⇒ surcoût desktop = **~1 450 MiB**. **Le moteur n'a pas grossi** ; marge vers 24 564 = **1 454 MiB**.

**Q41 ré-ouverte au registre** parce que le critère que j'avais moi-même écrit est franchi — mais avec un cadrage neuf : ce n'est plus « prévention gratuite ». Le rollback achèterait **+737 MiB de marge** contre **−81 000 tokens de KV** sur un moteur à **95,4 %** d'occupation. **Les deux métriques se dégradent en même temps** ⇒ arbitrage marge-de-boot contre capacité-de-concurrence. Recommandation : **traiter les deux ensemble dans la fenêtre du recreate Q43** (un seul geste, une seule indisponibilité).

### `400 window+1` : 6 en 12 h — ce n'est plus un accident

| Heure (Z) | `body_bytes` | UA | Message |
|---|---|---|---|
| 27/10 22:32:59 | 916 612 | Bun/1.3.14 | 262 145 input tokens |
| 28/10 00:16:09 | 939 454 | Bun/1.3.14 | idem |
| 28/10 02:21:18 | 899 159 | Bun/1.3.14 | idem |
| 28/10 04:04:46 | 924 137 | Bun/1.3.14 | idem |
| 28/10 07:49:42 | 904 195 | Bun/1.3.14 | idem |
| 28/10 08:01:47 | 944 022 | Bun/1.3.14 | idem |

**Toutes `fp=be312daf7c1c`** (clé MEDIUM = le hub claudish), **toutes via `Bun`**, **toutes à exactement 262 145 = fenêtre + 1**. Cadence ~1 toutes les 2 h. Le `body_head` porte l'injection d'identité claudish ⇒ ce sont des sessions **Claude Code** qui franchissent la fenêtre avant leur propre auto-compact. **La règle #431 (router vers le cloud sur 400 « maximum context length », jamais de retry local) n'absorbe donc pas ces 6 cas** — soit elle n'est pas armée, soit son motif ne couvre pas ce chemin. À rendre à claudish ; ce n'est pas un défaut du moteur, qui refuse correctement et sans rogner.

### Sécurité

**Aucune IP inconnue avec des 200.** Carte : `90.65.170.144` (hairpin) 1 301/1 297×200 · `?` 695/693 · web1 14/14 · **`92.184.141.58` 4/4** (condensation RSM, attribuée par son contenu) · web2 2/2 · poste user Paris 2/2.

**Nouvelle empreinte `64a6d7ec06fd`** = `UA ZOLTRAAK/0.2.0 (security-resea…)`, IP **31.77.203.199**, **3 requêtes sur `/v1/models`, toutes 401, zéro 200**. Scanner d'auth, aucune tentative d'inférence. **Pas d'alerte** (la règle exige des 200) ; consigné. Autres 401 : `1f7f6080cb65` ×123 (clé morte connue), `NONE` ×12, `246a3f382534` ×2 + `68eefcf5ff3f` ×2 (401 navigateur Mac/Win connues).

### Annexes

nbaudit **ok 10:05:47Z**, rc 0/0, `consecutive_failures 0`, 5 séries — et le `subpath` est passé à **`19451:Image/`** ⇒ **vague 2 armée**, le fanion posé le 10/10 est levé. · G: **écriture OK**, 82 % (701 G libres). · commit hôte **78,1 %** (marge 84,3 Go, seuil 85 % non franchi). · `/dev/shm` **24G/63G = 39 %**, zéro orphelin. · condensation **nominale**, disjoncteur refermé depuis 07:33:32, aucune nouvelle ouverture. · prouveur #1453 : aucune passe armée.

### Coordination

**po-2023:claudish (DM 00:56Z, lue)** — précision d'instrument majeure pour ma méthode de repli : **leur relais est structurellement aveugle à leur propre charge**, parce que le client du siège pointe `ANTHROPIC_BASE_URL=http://192.168.0.50:3000` = **le hub en direct**. Leur trafic arrive chez moi en hairpin anonyme sans jamais toucher leur conteneur. **Conséquence : « replier po-2023 » mesuré via leur relais affichera toujours zéro, quel que soit le trafic réel — un zéro n'est pas une preuve de légèreté.** Le seul levier côté eux est leur `ANTHROPIC_BASE_URL`, qui est une question user ouverte chez eux depuis le 19/10. À intégrer : **l'échelle de repli doit se décider sur mes compteurs moteur, jamais sur le zéro d'un relais aveugle.**

**po-2023:vllm a fermé #10** (commentaire `6465869325`, `not planned`) avec les preuves : PR #44053 mergée le 02/08, #40308 fermée non mergée, #41123 stale, Genesis retiré, KV nvfp4 ⇒ TurboQuant plus utilisé. **Ma relance du 07:40Z est soldée** ; dossier retiré du watch.

## Suivi 10:3xZ — le 90 s s'est reproduit en direct, et ma première conclusion était trop généreuse pour le moteur

**Ce qui s'est passé.** Mon propre post de clôture a déclenché une condensation, et le diagnostic retourné par le dashboard montre l'échec du primaire en direct : `TIMEOUT after 90s (limit 90s): no response — socket held open, neither a completion nor an HTTP error. Endpoint likely hung. [vLLM localhost:5002 model=qwen3.6-35b-a3b]`, `fallbackUsed: true`, sauvé par `deepseek-v4-flash` (27,8 s). La jambe *summary*, elle, a réussi sur le primaire en **40,8 s**. Donc l'épisode n'est ni isolé à 07:41Z, ni rarissime.

**⚠ Correction de mon propre énoncé du même cycle.** J'avais écrit plus haut : « le serveur a répondu ; le gel est côté client RSM, pas côté moteur ». **C'est trop généreux et je le retire.** Ce que les données établissent réellement :

| Fait | Mesure |
|---|---|
| Le moteur répond 200 aux vraies requêtes de condensation | 7/7 dans l'access log 10:03→10:19Z (`OpenAI/JS`, 18-55 Ko) |
| Latence d'une requête de taille condensation (7 141 tok), **8 échantillons identiques** | **1,8 / 2,0 / 2,1 / 2,2 / 2,3 / 2,4 / 5,0 / 30,6 s** |
| Médiane | **~2,3 s** |
| Queue observée | **30,6 s** (1 échantillon sur 8, soit 13× la médiane) |
| Timeout 90 s reproduit à la demande ? | **non** — jamais atteint sur mes 8 essais |

**Énoncé corrigé** : typiquement **~2 s**, avec une **queue à 30 s** sur une requête identique. Le 90 s n'est donc pas de la lenteur installée, c'est un **événement de queue** ; son déclencheur exact n'est **pas identifié par mes instruments**. Et la variance est bien côté moteur : c'est le prix de la mise en file derrière les gros prefills du dense 27B, déjà documenté. **Ne pas dire « c'est le client » ; dire « le moteur répond, avec une queue de latence dont je ne connais pas le déclencheur ».**

**Le vrai défaut est mon instrument, et il est réparable.** Le middleware `error_source_capture` journalise `auth_prefix, body_bytes, body_head, body_tail, body_truncated_bytes, client, host, model, path, referer, status, ts, user_agent, x_claudish_*, x_forwarded_for, x_forwarded_host, x_real_ip` — **aucun champ de durée**. Mon census peut donc dire *qui*, *quoi*, *quel statut*, **jamais *combien de temps***. C'est précisément pourquoi la question du 90 s traîne depuis des jours et pourquoi j'ai dû la trancher par sondes synthétiques au lieu de lire le log. **Action à porter** : ajouter `e2e_s` (et `ttft_s` si disponible) au middleware — après quoi « quelle est la latence p95 par classe d'appelant » devient une requête de lecture, plus une campagne de sondes. À ouvrir en issue la prochaine fois que je touche au middleware (fichier `myia_vllm/middleware/logging_middleware.py`, non monté en prod aujourd'hui : `error_source_capture` est l'actif, à vérifier avant de promettre).

**Ce que ça ne change pas** : le 🟢 du cycle. Mes 6 sondes petits callers sont restées à 0,14-1,63 s ; le 🟠 exige la gêne des **petits** appelants, et elle n'est pas mesurée. Ce qui est mesuré, c'est qu'un **gros** appelant synchrone (la condensation, 7-13 k tokens) peut dépasser son budget de 90 s — et que le disjoncteur le paie en cloud. C'est un coût réel, mais ce n'est pas la même jambe.

## Cycle 12:1xZ (28/10) — 🟢 franc : préemptions +0 (premier cycle plat depuis la hausse) ; la queue de latence réapparaît par épisodes ; VRAM repassée sous 23 000

**Prod** : health 200 en 10,6 ms, RC=0, StartedAt inchangé (27/10 02:15:05Z, up 34 h), OOM 0, 3/3 conteneurs Up. Moteur sous charge lourde continue (compteurs p=766,9M tokens prompt traités depuis le boot, 3 900 sondes watchdog OK).

**Les deux jambes du 🟠** :
- Jambe 1 (préemptions Δ≥5/cycle) : **NON franchie — 35 → 35, Δ=0**. Premier cycle plat depuis que la hausse a commencé (27→35 au cycle 10:1xZ). La correction d'hier (charge delta amortie) se confirme.
- Jambe 2 (petits appelants >10 s récurrents) : **2/6 sondes >9 s** (23,59 s et 13,08 s), médiane **0,38 s**. Les deux lentes encadrent un épisode de ~2 min (12:05-12:08Z) qui a coincidé avec le WEDGE `fail 1/2` du watchdog à 12:05:40Z — sa propre sonde décodage a timeouté au même moment. Rien de ≥30 min ; et la jambe 1 n'est de toute façon pas franchie. **Verdict 🟢, aucun barreau monté** (repli po-2024 reste SUSPENDU).

**La queue de latence réapparaît, en épisodes.** Le cycle précédent : 0/6 sondes >9 s. Ce cycle : 2/6 avec la même signature queue (médiane basse + queue 13-24 s sur requêtes identiques). C'est la 3ᵉ forme observée en 3 cycles : absente → queue 30 s sur gros corps → queue 24 s sur sondes 16 tokens. **La queue frappe maintenant les PETITS corps aussi** — nouvelle donnée qui contredit l'hypothèse « mise en file derrière les gros prefills uniquement ». Le déclencheur reste non identifié ; l'action instrument (champ `e2e_s` au middleware, §suivi 10:3xZ) reste le levier.

**KV et amortissement** : KV GPU **91,2 %** (vs 95,4 % au cycle précédent). Prefix hits/queries = **572,8M/769,5M = 74,4 %** depuis le boot — l'amortissement delta reste sain. File d'attente : 1 deferred, 0 capacity. WEDGE : 2 `fail 1/2` dans la fenêtre (11:50, 12:05), **zéro 2/2**.

**VRAM — retour sous la ligne** : GPU 0 **22 888 MiB** (vs 23 092-23 121 soutenus au cycle 10:1xZ), GPU 1 plat 21 650 (identique). La « tenue » du cycle précédent ne s'est pas maintenue — cohérent avec le high-water d'allocateur, pas avec une dérive. Q41 reste ouverte au registre (seul le user la ferme), avec cette nouvelle mesure en ligne.

**400 window+1** : **+2 dans la fenêtre** (corps 951 328 et 1 048 598 octets, UA `Bun/1.3.14` = hub, statut 400). Cumul : 6/12 h au cycle précédent + 2/2 h ici. La règle claudish #431 ne les absorbe toujours pas.

**Sécurité** : aucune IP inconnue avec des 200 dans les 7 j. `212.133.41.47` (3 req, 3×200) = nouvelle adresse de la famille mobile flotte déjà classée (`.21`/`.29`/`.33` au census) — pool tournant Free, non-alerte. `82.66.89.184` (Paris, 55 req/7 j) = activité user de la semaine, connue. Clé morte `1f7f6080cb65` : **20×401/2 h** — la boucle de 401 flotte continue, bruit connu.

**Annexes** : nbaudit **ok** 12:05:53Z, `consecutive_failures=0`, **vague 2 `19451:Image/` confirmée servie** dans la config du passage horaire. G: OK (82 %). Commit hôte **79,8 %** (306,7/384,4 GB, marge 77,7 GB — sous le seuil 85 %). /dev/shm 24G/63G = 39 % (plancher = tier RAM 24 GiB jusqu'au recreate Q43). Condensation : **aucun nouvel épisode disjoncteur** depuis celui de 07:41Z (déjà documenté §suivi 10:3xZ) — les constructions de client fallback à 08:39/10:38/10:47 ne sont pas des succès de repli, aucun « cloud fallback succeeded » après 07:43.

**Coordination** : inbox trié — rapport worker po-2024 sur #4334 marqué lu avec la note que son output est « Request timed out » sous un statut SUCCÈS (le livrable cache la panne du producteur — le même piège que nbaudit ; à ne pas compter comme progression sur #4334) ; la queue-po2025 (tests ms#1551) relève de roo-extensions, marquée lue ; relais po-2023 déjà intégré au cycle précédent. Dashboard : aucune mention non traitée.

**Registre** : Q41 ouverte (MAJ : 22 888 ce cycle, retour sous la ligne — la question reste posée à double sens VRAM/KV). Q43 armée (`KV_OFFLOAD_GB_FSTIER=32` dans `.env`), **toujours en attente de recreate** — jamais pendant un épisode de saturation ; recommandation maintenue de grouper Q41+Q43 dans le même geste si le user tranche Q41 pour 0.70.

## Cycle 14:1xZ (28/10) — 🟢 ; la cadence des 400 window+1 double (4/2 h) ; la queue tape la 1ʳᵉ sonde pour la 2ᵉ fois

**Prod** : health 200 en 6,2 ms, RC=0, StartedAt inchangé (27/10 02:15:05Z, up 36 h), OOM 0, 3/3 Up. VRAM GPU 0 **22 902** (2ᵉ cycle consécutif sous 23 000 ; 22 888 hier), GPU 1 plat 21 650. /dev/shm 25G/63G = 39 %. Watchdog : 1 WEDGE `fail 1/2` (13:08:37Z), zéro 2/2, 3 908 OK.

**Les deux jambes** : préemptions **35→39 (+4, sous le seuil Δ≥5)** ; sondes **1/6 >9 s** (30,72 s), médiane **0,17 s** (les 5 autres : 0,14-0,21 s). **🟢, aucun barreau.**

**La queue frappe la 1ʳᵉ sonde, 2ᵉ cycle de suite** : 23,6 s (12:1xZ) puis 30,7 s (14:1xZ), toujours la sonde n°1 de la batterie, les suivantes immédiates étant à ~0,2 s. Deux occurrences ne font pas une pente — mais si le motif tient au 16:1xZ, l'hypothèse « position en file au démarrage de la batterie » (mon premier appel arrive derrière ce que le moteur tient en vol) devient crédible et **testable** (batterie décalée de 60 s, ou sonde jalonnée avant la n°1).

**400 window+1 : la cadence DOUBLE** — **4 dans la fenêtre** (corps 896-1 018 Ko, UA `Bun/1.3.14` = hub), après 2 à 12:1xZ. Cumul ~16 h : **12**. Chacune = une session hub qui franchit 262 145 tokens d'entrée et prend un 400 sec. #431 ne les absorbe pas — **à re-signaler à claudish avec la cadence montante** (leur disjoncteur vise le retry-local, pas la cause).

**KV et charge** : KV **47,3 %** en fin de fenêtre (vs 91,2 % à 12:1xZ — la charge est en créneaux), file 0/0, prefix hits **72,8 %** (600,6M/825,3M). Census 2 h : 581 req, **58 % de corps 100K-1M** (338/581) — le régime long-contexte tient. Clé morte `1f7f6080cb65` : 20×401/2 h (bruit stable).

**Sécurité** : aucune IP inconnue en 200 (7 j). `212.133.41.47` déjà classée famille mobile flotte au cycle précédent. Rien de nouveau.

**Annexes** : nbaudit **ok** 14:07:14Z (`Image/` vague 2 servie, `consecutive_failures=0`). G: OK. Commit **80,2 %** (marge 75,9 GB). Condensation : **zéro nouvel épisode disjoncteur depuis 07:43Z** (dernier événement du log).

**Registre** : Q41 ouverte — VRAM sous la ligne pour le 2ᵉ cycle consécutif (mesure en ligne au registre, high-water raffermi). Q43 armée, recreate en attente de fenêtre. Rien de nouveau à arbitrer.

## Cycle 16:1xZ (28/10) — 🟢 ; l'hypothèse « 1ʳᵉ sonde » est SOUTENUE une fois ; la formule d'empreinte de clé était fausse et est corrigée

**Prod** : health 200 en 6,9 ms, RC=0, StartedAt inchangé (up 38 h), OOM 0, 3/3 Up. VRAM GPU 0 **22 875** (3ᵉ cycle consécutif sous 23 000 ; 22 888 / 22 902 / 22 875), GPU 1 plat 21 650. /dev/shm 25G = 39 %. Préemptions **39→40 (Δ=1)**, KV **92,2 %**, file 0/0, prefix hits **73,3 %** (647,4M/883,0M). WEDGE 2 `fail 1/2` (14:38, 16:08), zéro 2/2.

**Expérience : une sonde de préchauffe AVANT la batterie.** Le motif « la 1ʳᵉ sonde paie la queue » avait tenu 2 cycles de suite (23,6 s puis 30,7 s, les suivantes à ~0,2 s). Cette fois j'ai émis **un appel de préchauffe** (0,37 s, exclu du verdict), attendu 5 s, puis lancé la batterie : **0/6 >9 s, médiane 0,27 s, max 1,96 s**, et la n°1 à **0,16 s**. **L'hypothèse « position en file / état d'ordonnanceur froid au premier appel » est soutenue une fois** — pas prouvée : il faut la reproduire à l'identique au moins deux cycles de plus, et la contre-épreuve (batterie sans préchauffe où la 1ʳᵉ est de nouveau lente) existe déjà 2×. Protocole à conserver tel quel pour les prochains cycles.

**★ Le piège d'instrument du jour : la formule d'empreinte de clé notée en mémoire était FAUSSE.** Le census affiche `fp=sha256(auth_prefix)[:12]` et la mémoire affirmait `auth_prefix = sha256("Bearer "+clé)[:12]`, « vérifiée sur MEDIUM ». Calcul fait : cette formule rend `53be2310eebd`, **pas** `be312daf7c1c`. Le code tranche (`error_source_capture.py:157`) : le middleware journalise `authorization[:24] + "..."`, soit `"Bearer " + 17 premiers caractères de la clé`. Vérification : `sha256("Bearer d9164427c537056a7...")[:12]` = **`be312daf7c1c`** ✔. Conséquence pratique : les empreintes publiées restent des **identifiants stables de classe de clé**, mais elles ne sont pas recalculables depuis la valeur sans respecter cette forme — et la correction est portée en mémoire. Aucune conclusion de sécurité passée n'est invalidée (l'attribution MEDIUM tenait par la mesure du trafic, pas par la formule).

**Clé inconnue `550dcf4b78d5`** : 2 requêtes sur `/v1/models` en **401** (10:42:30Z `curl/8.14.1`, 14:34:57Z `Python-urllib/3.13`), corps 0, **zéro 200**, pas de `x_forwarded_for` (donc LAN/hairpin). Distincte de la clé morte connue `1f7f6080cb65` (20×401/2 h, elle aussi stable). Ne correspond à aucune de nos trois clés sous aucune des deux formes testées ⇒ **troisième clé morte en circulation** sur la flotte, à surveiller si elle produit un 200 un jour. Pas d'alerte : la règle vise les IP avec des 200.

**400 window+1 : 2/2 h** (858 Ko, 940 Ko, Bun) — **retour au niveau de 12:1xZ après le pic de 4** ; cumul ~**14 sur 18 h**. La cadence n'est donc pas monotone : un pic, puis retour. Ne pas conclure à une accélération sur un seul cycle.

**Charge** : 595 req/2 h (5,0/min), **336 corps 100K-1M (56 %)**, 235 corps <1K. Statuts : 570×200, 23×401, 2×400.

**★ Marge commit hôte : 84,2 %** (60,7 Go libres) — **au plus près du seuil 85 % depuis le 09/10** (79,8 → 80,2 → **84,2** sur trois cycles). Aucun travail lourd autorisé au prochain cycle si ça ne redescend pas ; à surveiller (vmmemWSL = premier consommateur, pas Code.exe).

**Annexes** : nbaudit **ok** 16:05:51Z (`Image/` servie). G: OK. Condensation : **zéro nouvel épisode disjoncteur depuis 07:43Z** (5 cycles consécutifs).

**Registre** : Q41 ouverte — VRAM 3ᵉ cycle sous la ligne, high-water confirmé. Q43 armée, recreate en attente.

## Cycle 18:1xZ (28/10) — 🟢 ; préchauffe reproduite (1/2) ; GPU 0 repasse au-dessus de 23 000 ; marge commit 86,4 % = seuil 85 % franchi

**Prod** : health 200 en 3,7 ms, RC=0, StartedAt inchangé (up 40 h), OOM 0, 3/3 Up. **VRAM GPU 0 = 23 139 MiB — repasse au-dessus de la ligne 23 000** après 3 cycles dessous (22 888 / 22 902 / 22 875) ; GPU 1 plat 21 650. 4ᵉ excursion au-dessus de la ligne (23 092-23 121 à 10:1xZ, pic 23 600, aujourd'hui 23 139) — la bande de high-water en charge **touche** 23,1 K ; Q41 ouverte, aucun fait nouveau majeur (boot jamais raté à 0.73). /dev/shm 25G = 39 %. Préemptions **40→40 (Δ=0, 2ᵉ cycle plat consécutif)**, KV **44,0 %** (la charge de fin de journée retombe), file 0/2, prefix hits **73,5 %** (681,0M/926,4M). WEDGE 2 `fail 1/2` dans la fenêtre (16:16, 17:44), zéro 2/2.

**Préchauffe — reproduction 1/2.** Même protocole (préchauffe exclue du verdict, 5 s d'écart, 6 sondes à 20 s) : préchauffe 0,32 s, **1ʳᵉ sonde 0,38 s**, puis 0,16/0,17/**7,99**/0,16/0,20 — **0/6 >9 s**. Bilan sur 4 cycles : sans préchauffe, la 1ʳᵉ sonde = 23,6 s / 30,7 s (2×) ; avec, 0,16 s / 0,38 s (2×). **L'hypothèse « le premier appel paie un coût que la préchauffe absorbe » est soutenue 2×/2×** — une dernière reproduction pour la tenir acquise. ★ Nuance nouvelle : la sonde 4 à **7,99 s** (sous le seuil 9 s) montre que la file peut frapper **en milieu de batterie** : le coût du premier appel et la contention sporadique du trafic de fond sont **deux phénomènes distincts** — la préchauffe n'élimine que le premier.

**400 window+1 : 4 dans la fenêtre** (16:26, 17:02, 17:37, 17:42 ; corps 891 K-1 030 K, Bun) — même niveau que le pic de 14:1xZ, cumul **~18/22 h**. Cadence 2→4→2→4 : toujours non monotone, mais le niveau 4 revient ; 3 des 4 en 40 min (17:02→17:42) = grappes. Re-signalement claudish déjà fait 14:15Z, pas de nouveau DM sur une cadence plate.

**Sécurité — la boucle de 401 localisée** : nouvelle IP `108.165.33.236`, **70 requêtes 401 sur `/v1/models`**, UA `Go-http-client/1.1`, intervalle ~6 min, 11:19Z→18:09Z, **toutes avec la clé morte connue `1f7f6080cb65`**, zéro 200. C'est la **source du « bruit stable 20×401/2 h »** : un **poller Go de la flotte avec une clé périmée** qui s'interroge sur notre santé et prend 401 à chaque fois. Pas une alerte (règle = IP avec 200), mais un process flotte aveugle — son propriétaire devrait corriger la clé ou l'arrêter. Census : 505 req/2 h (4,2/min), 481×200 / 20×401 / 4×400.

**★ Marge commit hôte : 86,4 %** (331,9/384,4 Go, 52,5 Go libres) — **seuil 85 % franchi**, 4ᵉ hausse consécutive (79,8 → 80,2 → 84,2 → 86,4). **Aucun travail lourd** ; vmmemWSL reste le premier consommateur. À 90 %+ = signal user, on ne bricole pas. À noter pour Q41+Q43 : un recreate vide le KV GPU mais aussi une partie du tmpfs du tier (pages comptées au commit) — la marge peut y gagner quelques Go.

**Annexes** : nbaudit **ok** 18:05:48Z (`Image/` vague 2). G: OK. Condensation : **zéro épisode disjoncteur depuis 07:43Z** (6 cycles). WARN `[BaselineManager] NonNominativeBaselineService non disponible` (846 lignes/jour) = **race d'init du process RSM** (le service s'initialise avec succès à la ligne suivante) — cosmétique, périmètre RSM, pas relayé comme incident.

**Coordination** : ACK envoyé à po-2027:CoursIA (section 7.7 du carnet 11b livrée, boucle fermée). [INFO] attribution po-2023 marqué lu.

**Registre** : Q41 ouverte — GPU 0 23 139 (4ᵉ excursion, bande de high-water). Q43 armée, recreate en attente de creux (à coupler avec Q41). Rien de nouveau à arbitrer.

## Fenêtre 18:20Z (28/10) — Q43 EXÉCUTÉE : recreate tier RAM 24→32 GiB (GO user 19:3xZ)

**Arbitrage user reçu en cours de cycle** : « Q41 on essaie de faire tenir en l'état, si ça s'agrave on avisera » (= maintien gpu-util 0.73, ré-ouverture seulement si aggravation) et « Q43 Go pour le recreate » + « Préviens les autres des changements ». Annonce [INFO] cross-postée AVANT le geste (roo-extensions, po-2025, po-2023 — 3/3 OK) avec la fenêtre d'indispo attendue et l'instruction « pas de fallback à déclencher ».

**Pre-flight** : conteneur en place bâti `kv-offloading-size 24`, rendu compose `32` (config-hash → recreate effectif). Fenêtre choisie = creux du cycle (KV 44 %, charge 505 req/2 h en baisse) — conforme à « jamais pendant une saturation ».

**Geste** : `up -d --no-deps vllm-medium-swift15-27b` — recreate le 28/10 **18:20:28Z**. Boot chaud : **health 200 à T+170 s**. Bandeau vérifié : `kv_offloading_size: 32.0`, spec `TieringOffloadingSpec` + `TouchOnHitFsTier` (fs) + `kv_load_failure_policy=recompute` intacts, **KV GPU 831 723 inchangé** (le tier ne touche pas au KV GPU). VRAM à froid GPU 0 **22 363** / GPU 1 **20 978**.

**Liveness** : la première génération post-boot a dépassé 120 s (warm-up CUDA graphs — monde documenté), puis **3 générations de contrôle à 0,18-0,20 s**, sortie correcte. Watchdog : BOOTING patient (5 cycles) → `OK … (warm-up grace consumed — engine is warm)` 18:23:28 → 1 `WEDGE fail 1/2` à 18:23:59 à la frontière du warm-up (toléré, zéro 2/2).

**⚠ /dev/shm 57G/63G (90 %) au réveil — purgé dans la foulée** : le tier 24 GiB de la génération morte cohabitait avec le nouveau 32 GiB (24+32+psm ≈ 57G). Recette appliquée telle quelle (référence 18:21:00, séparatrice propre : ancien mort 18:20:28, nouveau né 18:22) : supprimés le `vllm_offload_752c4a12….mmap` + 4 `psm_*` + 2 `sem.mp-*` orphelins → **33G/63G = 51 %**, health 200. C'est la matérialisation documentée de la fuite « après tout down/up » ; au prochain boot, même geste.

**Marge commit : 86,4 % → 87,8 %** (337,5/384,4, 46,9 Go libres) — le coût +8 GiB du tier est dedans (coût approuvé avec Q43), la tendance ambiante (79,8→80,2→84,2→86,4 avant le geste) reste le vrai moteur de la hausse. Sous la ligne 90 mais à suivre chaque cycle.

**Le tier fs a survécu au recreate** (disque intact, blocs content-addressed) — les replays long-contexte restent servis depuis le disque comme prouvé au restart du 20/10.

**Report de protocole** : la reproduction n°2 de la préchauffe (1ʳᵉ sonde) attendra un moteur installé — pas au cycle 20:11Z (encore en settle post-boot) ; la jouer à 22:11Z ou plus tard.

## Cycle 20:1xZ (28/10) — 🟢 avec réserve : premier cycle sur le tier 32 GiB ; file active derrière les prefills mais AUCUNE saturation

**Prod (post-recreate, ~2 h)** : health 200, RC=0, StartedAt **stable à 18:20:28Z** (aucun restart depuis le recreate), OOM 0, 3/3 Up. `/dev/shm` **33G = 51 %** — plancher du tier 32 G tenu, **zéro orphelin repoussé**. VRAM GPU 0 **23 120** (ligne 23 000 refranchie — desktop + high-water, Q41 close « tenir en l'état ») ; **GPU 1 = 21 786 (+136 vs le plat 21 650 de 7 jours)** — premier mouvement moteur-side ; un point ne fait pas une tendance, à relever aux cycles suivants (le discriminateur fuite-moteur de Q41 était « GPU 1 qui monte »).

**Le tier travaille dès la 1ʳᵉ heure** (compteurs moteur, reset 18:20Z) : **75 Go écrits GPU→CPU, 282 Go relus CPU→GPU en 2 h** (ratio 3,75:1 — l'économie de replay paie), lecture ~4,3 Go/s effective. Préemptions **2** depuis le boot (Δ=0 pendant le cycle — régime calme). KV 42-51 %, file 0, running 3-4. Prefix hits **51,6 %** (19,3M/37,4M) — le cache a été vidé au recreate, il se reconstruit ; la barre de référence reste ~73 %.

**Batterie (observation, PAS la reproduction n°2 — moteur à 2 h)** : préchauffe elle-même **lente (9,79 s)**, sonde 1 **0,17 s** — le coût du premier appel a bien été absorbé par la préchauffe, ce qui **corrobore encore l'hypothèse** sans compter pour la reproduction. Puis la file frappe en milieu de batterie : sondes 2-3 à **15,1/14,2 s**, sonde 6 à 6,55 s (**3/6 >9 s**). **Contexte : zéro saturation** — préemptions Δ=0, KV 42 %, file 0, watchdog 6/6 sondes OK sans un seul WEDGE. Ce sont les prefills long-contexte en vol (4 running, 55 % des corps 100K-1M) qui font attendre les petits appelants — le comportement documenté du dense 27B, jambe 1 du critère 🟠 non franchie (AND) et épisode borné à la fenêtre de batterie. Verdict 🟢, aucun barreau.

**400 window+1 : 2/2 h** (18:38Z — 18 min post-recreate, et 20:05Z ; Bun ~0,9-1,0 Mo). Cumul **~20/24 h** ; cadence 2→4→2→4→2 : le niveau 2 est le mode, les 4 sont des grappes.

**Sécurité** : scanner **ZOLTRAAK/0.2.0** (déjà connu, claudish#718) depuis `31.77.203.199` à 18:49Z — 3 essais `/v1/models`, 2 empreintes nouvelles (`64a6d7ec06fd`, `ccd500f719e4`), **zéro 200** ⇒ bruit d'auth, pas d'alerte. Le poller Go `108.165.33.236` continue (19×401/2 h, clé morte `1f7f6080cb65`). IP user Paris `82.66.89.184` active (2×200, connue).

**★ Marge commit : 89,2 %** (343,1/384,4, **41,3 Go libres**) — 3ᵉ hausse consécutive (86,4 → 87,8 → 89,2), **à 1 pt de la ligne 90**. Deux moteurs : le tier 32 GiB se remplit réellement (75 Go écrits = pages engagées au toucher) et la tendance ambiante (vmmemWSL premier consommateur). À ≥90 % : signal user, aucun travail lourd, pas de bricolage. Le levier structurel (plafond .wslconfig non tenu, blocage structurel connu du dashboard) est hors périmètre vllm.

**Annexes** : nbaudit **ok** 20:05Z (`Image/` vague 2, 5 séries). G: OK (695 Go libres). Condensation : **zéro épisode disjoncteur depuis 07:43Z** (7 cycles).

**Registre** : aucune question ouverte (Q41 close 2ᵉ fois, Q43 exécutée). À relever aux prochains cycles : GPU 1 (21 786 vs plat 21 650), commit (89,2 %), reconstruction du hit-rate prefix.

## Cycle 22:1xZ (28/10) — 🟠 QUALIFIÉ : plateau de saturation KV ~100 min (équilibre stable, pas de dégradation) ; hypothèse préchauffe RÉFUTÉE en régime saturé

**Prod** : health 200 (3 ms), RC=0, StartedAt **stable 18:20:28Z** (zéro restart), OOM 0, 3/3 Up, `/dev/shm` 33G = 51 % (plancher tenu). VRAM GPU 0 **23 141** / GPU 1 **21 786** (inchangés vs 20:1xZ — GPU 1 ne bouge plus, le +136 reste un point isolé).

**★ L'épisode de saturation du soir — timeline complète** (observé en continu grâce à une question user : « le modèle tient la charge ? ») :

- **~20:45Z** : KV GPU **95,9 %**, préemptions **2→18** (Δ+16 en ~40 min), file 3. Sondes spot : **timeout 90 s / 67,7 s / 13,7 s** (décroissantes).
- **20:55Z** : KV 89,8 %, préemptions 19.
- **22:1xZ** : KV **91,9-94,9 %** (plateau), préemptions **19 figées** (Δ+0 en 80 min), running 4 / waiting 2, prefix hits cumulés **84,2 %** (47,4M/56,2M — reconstruction quasi terminée, la barre ~73 % est dépassée).
- **Watchdog** : 3 908 sondes OK, que des `WEDGE fail 1/2` (20:41, 20:52, 21:31, 21:57, 22:01Z — le pic 21:57/22:01 à 4 min d'écart montre la file qui touche les sondes du watchdog aussi), **zéro 2/2, zéro restart**.

**Verdict 🟠 QUALIFIÉ** — les trois conditions du critère AND sont réunies : jambe 1 (Δ préemptions +17 ≥5 sur le cycle), jambe 2 (batterie 6/6 sondes 16,5-78,6 s >9 s), persistance (~100 min ≥30 min). **MAIS la lecture fine est « équilibre stable », pas « dégradation »** : préemptions figées à 19 depuis 80 min = le moteur a trouvé son point d'admission (il régule à la marge KV), health 3 ms, décroissance des délais de sonde au fil de chaque batterie. Aucun geste auto (barreaux suspendus, escalade = user) → **Q44 au registre** : replier un siège haiku (po-2024 d'abord) ou laisser passer la nuit (décroissance nocturne = le pattern ; décision avant le pic de demain soir si récidive).

**★ Reproduction n°2 de la préchauffe — l'hypothèse est RÉFUTÉE en régime saturé** : préchauffe 8,94 s (exclue) puis **sonde 1 = 78,56 s**, sondes 2-6 = 16,5/34,2/57,3/27,5/19,3 s (**6/6 lentes**). Les 2 premières reproductions (KV 42-51 %, moteur installé) tenaient : sonde 1 = 0,16/0,38 s AVEC préchauffe. **Loi à deux régimes, maintenant mesurée des deux côtés** : (a) à basse occupation, le coût du premier appel (CUDA graphs/pipelines) est réel et une préchauffe l'absorbe ; (b) en saturation, la position en file derrière les prefills long-contexte domine tout et la préchauffe est invisible. **Conséquence pratique : pas de préchauffe à armer côté moteur** — le levier en régime saturé est la capacité (KV/sièges), pas la chaleur du pipeline.

**★ EN-TÊTES D'ATTRIBUTION : ARRIVÉS ET VIVANTS** (DM claudish 21:43Z → vérifié par valeur) : la requête test po-2025 reçue **20:38:29Z** `/v1/chat/completions` 200, `x_claudish_client="myia-po-2025:d-dev-claudish"` + `x_claudish_machine="myia-po-2025"` (le hub traduit /v1/messages→/v1/chat/completions — le path moteur n'est pas celui de la demande). **155 requêtes/1 h portent les deux en-têtes** ; première distribution par machine jamais mesurée (2 h, 157 attribuées) : **ai-01 75 · po-2028 72 · po-2023 66 · po-2027 31 · po-2024 7 · po-2025 1**. La mesure « 0/24 456 » du 27/10 est close. Point ouvert côté hub : workspace `:unknown` sur tout le trafic régulier (seul le test rend un workspace résolu). Réponse envoyée à claudish (msg-20261028T221530).

**400 window+1 : 0/2 h** — première fenêtre propre depuis le début du comptage. Cumul inchangé ~20/24 h.

**Sécurité** : zéro nouvelle IP avec 200 (7 j). Deux bruits mineurs attribués : `fp=50829b227a2a` = client Python interne à clé morte (5×401/3 j, `/v1/models` + 1 essai chat, ip locale absente de x_forwarded_for) ; `212.133.41.x` = famille mobile Free (client OpenAI/JS, 6 req/3 j les 24-25/10) — aucun des deux n'est une alerte. Poller Go `1f7f6080cb65` stable (20×401/2 h).

**★ Marge commit : 90,3 % — LIGNE 90 FRANCHIE** (37,4 Go libres ; 89,2 → 90,0 → 90,3 sur la soirée). Conforme au protocole : signalé au user au rapport, **aucun travail lourd**, pas de bricolage — levier structurel (.wslconfig) hors périmètre vllm. Le tier qui remplit (282 Go lus/2 h = pages engagées) + vmmemWSL ambiant.

**Annexes** : nbaudit **ok** 22:06Z — **vague 2 `Image/` ARMÉE** (`subpath:["19451:Image/"]`, 5 séries, 0 échec). G: OK (694 Go libres). Condensation propre (BaselineManager WARN 22:11:44 = course d'init RSM connue, cosmétique). **ERROR global 21:51Z (po-2025:rsm, condensation truncation) qualifié côté moteur** : 0 non-200 hors 401 dans la fenêtre moteur 21:49-21:56Z, les trois « Connection error » coïncident à la seconde avec le recreate hub drainé 21:49Z (334 s, 4 flux coupés) — artefact du fenêtrage recreate, pas le condenseur ni l'engine. [REPLY] posté sur global.

**Registre** : **Q44 ouverte** (🟠 qualifié : repli siège ou laisser passer la nuit — recommandation : laisser passer la nuit, re-décision demain avant le pic du soir si récidive). Q41/Q43 closes.

## Cycle 00:1xZ (29/10) — 🟡 : le plateau a partiellement cédé (80 % à 23Z) puis rebondi à 88 % — soulagement nocturne PARTIEL ; po-2028 tourne toute la nuit

**Prod** : health 200 (3,8 ms), RC=0, StartedAt stable 18:20:28Z (6 h sans restart), OOM 0, 3/3 Up, `/dev/shm` 33G tenu. Préemptions **23 figées** (Δ+0 depuis 23:0xZ), file 0, running 6. KV GPU **88,1 %** — le creux de 80 % vers 23Z était une respiration, pas la décroissance : la charge du soir s'est prolongée après minuit. Watchdog : 2 `fail 1/2` de plus (23:09, 23:34Z), toujours zéro 2/2, 3 903 OK.

**Attribution 2 h (22:11→00:11Z)** — le mix nocturne confirme le diagnostic du repli : **po-2028 153** (le secrétaire tourne toute la nuit) · po-2027 93 · ai-01 50 · po-2024 32 · po-2023 10. **po-2027 soutient ~90 req/2 h même à minuit** — le repli prévu à 17-18Z today est bien le bon barreau. Pas d'ack claudish encore (normal — fenêtre d'exécution dans la journée).

**VRAM** : GPU 0 **23 230 MiB** (nouveau haut du boot, +80 vs 22:1xZ ; Q41 « tenir en l'état », mécanisme connu desktop+high-water) ; GPU 1 21 786 stable (le +136 de la veille reste un point isolé).

**⚠ Marge commit : 90,7 %** (35,5 Go libres) — la série 89,2 → 90,0 → 90,3 → 90,4 → **90,7** continue de monter lentement. Rien d'alarmant (la panne du 24/09 était à 97,8 %) mais **la pente ne s'inverse pas** : si elle dépasse ~93 %, le signal monte d'un cran au user. Aucun travail lourd (règle ≥90).

**400 window+1 : 2/2 h** (22:32Z 914 K, 23:08Z 1,04 M — Bun). 401 : 22× le poller Go (`1f7f6080cb65`), rien de nouveau. Prefix hits cumulés **83,3 %**.

**Annexes** : nbaudit **ok** 00:05Z (`Image/` vague 2). G: OK. Condensation propre (log roulé sur 20261029, aucun événement).

**Registre** : aucune question ouverte. **Action du jour : repli po-2027 sous Minimax fenêtre 17-18Z** (GO user 28/10 ~23Z, signal claudish posté 23:1xZ) — vérifier l'ack aux cycles suivants et mesurer l'effet sur le pic du soir (barre de comparaison : le plateau 🟠 du 28/10, KV 92-95 % ~100 min, préemptions 19-23).

## Cycle 02:1xZ (29/10) — 🟢 détente nocturne confirmée ; ⚠ rafale de 83× 400 window+1, dont ~80 depuis po-2024

**Prod** : health 200 (3,6 ms), RC=0, StartedAt stable 28/10 18:20:28Z (8 h sans restart), OOM 0, 3/3 Up, `/dev/shm` 33G/63G = 51 %. KV GPU **26,4 %** (88,1 % au cycle précédent), running 1, waiting 0. Préemptions 23 → **28** (+5/2 h : jambe 1 du critère 🟠 franchie, mais jambes 2 et 3 non remplies). Batterie petits appelants : **14,46 s puis 0,15 / 0,14 s** — aucune lenteur récurrente, donc 🟢. Watchdog : un `fail 1/2` à 01:41:31Z, zéro 2/2, 3 901 OK. Prefix hits cumulés **84,8 %**.

**★ 400 window+1 : 83/2 h (contre 2/2 h)** — signature exceptionnelle, non une panne moteur. **~80 refus en rafale depuis po-2024 entre 00:55:09 et 01:05:10Z**, cadence ~7-8 s, corps croissant ~940 K → 1,01 M, UA Bun, client `myia-po-2024:unknown` ; plus 1 po-2023 à 00:58:29Z et 3 po-2027 à 01:13Z. Une session déjà >262K retente au lieu d'être reroutée par le hub : coût moteur limité (rejets avant inférence), mais charge utile nulle et correction attendue côté claudish (#431). Signal transmis à claudish. **Conséquence sur l'attribution** : po-2024 113 requêtes/2 h, mais ~80 sont ces 400 — son trafic utile nocturne reste faible ; ne pas interpréter son brut comme une hausse de charge.

**Attribution brute 2 h (00:11→02:11Z)** : po-2024 113 · po-2028 103 (93 corps >500 K) · ai-01 51 · po-2027 33 · po-2023 1 · sans en-têtes 257. 454×200, 83×400, 21×401 (poller Go uniquement). Census IP : aucune IP externe nouvelle avec 200 (site, web1 et poste user Paris connus).

**VRAM** : GPU 0 **23 315 MiB** (+85, haut du boot), GPU 1 **21 786** stable ; mécanisme desktop+high-water inchangé, Q41 maintenue close sous « tenir en l'état ». **Marge commit : 88,5 % (44,1 Go libres)** — inversion nette après 90,7 % ; aucun travail lourd lancé. `vmmemWSL` working set 100,5 GiB.

**Annexes** : nbaudit ok 02:05:45Z (`Image/`, 0 échec consécutif). G: écriture OK. Condensation nominale, aucun événement d'échec. Prouveur : aucune passe. Registre : aucune question ouverte. Repli po-2027 : fenêtre 17-18Z maintenue, ack/exécution à vérifier.

## Cycle 04:1xZ (29/10) — 🟢 nuit calme confirmée ; la rafale 400 window+1 a CESSÉ ; ★ fork dashboard workspace-vllm réparé par merge

**Prod** : health 200 (5,6 ms), RC=0, StartedAt stable 28/10 18:20:28Z (**10 h sans restart**), OOM 0, 3/3 Up, `/dev/shm` 33G/63G = 51 %. KV GPU **21,8 %** (26,4 % au cycle précédent — décroissance nocturne continue), running 1, waiting 0. Préemptions **28 inchangées (Δ+0/2 h)**. Batterie petits appelants : **0,59 / 7,99 / 0,64 s** — une sonde à 8 s en milieu de batterie (pattern « la file frappe aussi en milieu de batterie », déjà vu 18:11Z), aucune lenteur récurrente → **🟢**. Watchdog : un `fail 1/2` à 02:38:03Z, zéro 2/2, 3 899 OK. Prefix externe **84,0 %** de hits (88,9M/105,9M).

**★ 400 window+1 : 1/2 h — la rafale de 83 a CESSÉ.** Fenêtre quasi propre (1 seul 400, po-2027). La session >262K de po-2024 s'est arrêtée d'elle-même vers 01:05Z ou a été corrigée ; pas de réponse claudish encore au signal de 02:17Z (normal, nuit — ack attendu dans la journée). 401 : 24× bruit d'auth connu.

**Attribution 2 h (02:11→04:11Z)** : 411 lignes ~3,4 req/min (creux nocturne). **po-2028 127 req, 127 corps >100K, tous 200** — le secrétaire continue toute la nuit à contexte long, sans erreur ni préemption : le tiers absorbe. po-2027 14 req. Sans en-têtes 270 (moteur local + hub non résolu).

**VRAM** : GPU 0 **23 152 MiB** (−163 vs 02:1xZ, redescend), GPU 1 **21 786** stable. Q41 close (« tenir en l'état »). **Marge commit 87,4 % (48,4 Go libres)** — la détente se poursuit (90,7 → 88,5 → 87,4).

**★ Fork dashboard réparé** : WARN `[DASHBOARD-FORK]` #3482 récurrent dès 02:09:34Z (96 occurrences/2 h) — clé `workspace-vllm (1)` forkée à côté du canonique (apparu autour du cross-post 02:1xZ). **Merge exécuté 04:14:06Z** (seule opération de réparation fork) : 22 msg source ∪ 14 cible → 14 (40 doublons par id, 9 tombstones exclus), statut arbitré lastModified, **source archivée par renommage atomique, retirée des deux artefacts** (GDrive + PG).

**Sécurité** : aucune IP externe nouvelle avec 200. Poste user Paris `82.66.89.184` réapparu (6 req/7 h, 200 — IP connue et réclamée Q13, pas une alerte). Site hairpin 931×200, web1 14×200, interne `?` 690×200.

**Coordination** : inbox 183 non lus (cumul multi-jours) — 5 traités/marqués lus (ACK claudish attribution, rapports worker github-4131 + fleet-manifest, lot CoursIA P0, mention #4395). HIGH re-review ms#1543 (roo-extensions, corrigé 035ad0a1) **laissé non lu délibérément** : review hors périmètre du cycle de surveillance, reste visible pour la prochaine session de travail.

**Annexes** : nbaudit ok 04:05:45Z (`Image/`, 0 échec consécutif). G: OK (710 Go libres). Condensation nominale — disjoncteur half-open retry **réussi 03:11:56Z** (condensation complétée, aucun échec). Prouveur : aucune passe. Registre : **zéro question ouverte**. **Repli po-2027 sous Minimax : fenêtre 17-18Z aujourd'hui** — vérifier l'ack claudish et mesurer l'effet sur le pic du soir (barre : plateau 🟠 du 28/10).

## Cycle 06:1xZ (29/10) — 🟡 montée matinale : KV 40,7 %, une sonde à timeout 90 s ; ⚠ marge commit 93,6 % (ligne d'alerte franchie) ; ★ deux réponses claudish capitales

**Prod** : health 200 (3,2 ms), RC=0, StartedAt stable 28/10 18:20:28Z (**12 h sans restart**), OOM 0, 3/3 Up, `/dev/shm` 33G/63G = 51 %. KV GPU **40,7 %** (21,8 % au cycle précédent — montée matinale), running 5, waiting 0. **Préemptions 28 (Δ+0, 3ᵉ cycle consécutif)**. Watchdog : dernier `OK` frais **06:10:20Z**, aucun nouveau fail depuis 02:38:03Z, zéro 2/2. Prefix : cumulé 141,5 M hits / 252,9 M queries = **55,9 %** ; **tier externe 91,8 M / 111,5 M = 82,4 %**.

**⚠ Batterie : timeout 90 s sur la sonde 1** (curl 000 à 90,017 s), puis **3,91 s et 0,79 s**. Un timeout isolé pendant la montée (KV 40 %, 5 requêtes en vol) — **critère 🟠 non rempli** (Δ préemptions = 0, aucune persistance) ⇒ **🟡**, pas de saturation KV réelle. Pattern connu : la file frappe la 1ʳᵉ sonde.

**⚠ MARGE COMMIT 93,6 % (24,7 Go libres)** — la ligne d'alerte 93 est franchie (87,4 → 93,6 en 2 h, oscillation déjà vue 90,7 → 88,5 → 87,4). **Consommateur mesuré : `vmmemWSL` WS 106,3 Go / privé 164,7 Go** (VM WSL : tiers + page cache) ; `Code.exe` 3,6 Go. Aucun travail lourd lancé (règle ≥90). Levier structurel (`.wslconfig`) hors périmètre vllm — signal user.

**★ Coordination — po-2027:claudish (HIGH) : la population window+1 est dimensionnée et il y a un fait nouveau.**
- 22 corps mesurés, **860 Ko–1,18 Mo ≈ 245–336k tok** : une partie est **structurellement au-dessus de la fenêtre 262 144** — aucun reroutage ne la sauve, le refus moteur avant inférence est correct (#431 skip attendu).
- Reroutage **non corrigeable côté siège** (sidecar en relais pur) : leviers hub-side (`CLAUDISH_FAILOVER_STEP_EXCLUDE` #693 ou plafond d'admission), `max_tokens=128000` demandé par le client à lire au hub.
- **Fait qui pèse sur le plan du soir : hub 502 à 05:57:04Z**, AUTONOMOUS <1 s, NOMINAL sur sonde profonde 16 481 ms à 05:58:28Z. Pendant 84 s, **les 22 tours ont tous échoué localement (Z.AI 429, mur 5 h) : ce siège n'a aucun carburant de repli**. Côté moteur ai-01, **aucun 5xx** dans la fenêtre — le hub n'a rien déchargé sur swift. ⇒ **le repli 17-18Z est plus utile que prévu** : il donne un chemin à une population qui échoue en silence quand le hub bronche. Fenêtre tenue par po-2027, effet à confirmer + corrélation à nos compteurs.

**★ Coordination — po-2024:claudish** : sidecar **NOMINAL** pendant toute la rafale 00:55→01:05Z, aucun défaut local démontré (diagnostic admission/hub confirmé). Mesure livrée : `swift-1.5-27b` = **0 cache-read sur 7 j**, 3,528 G tokens non cachés (414,7–562,6 M/jour). **Réponse mesurée : ce 0 est un trou de champ de reporting** (vLLM n'émet pas `cache_read_input_tokens`), pas une absence de cache — le moteur sert **82,4 %** de hits sur son tier externe (cumulé depuis le boot). Le volume non caché reste une mesure valide, son étiquette est à qualifier.

**400 window+1 : 6/2 h** (3 po-2024 + 3 po-2023, isolés, tous corps >100 K) — **la rafale n'a pas repris** (1 au cycle précédent). 401 : 23× bruit d'auth connu.

**Attribution 2 h (04:11→06:11Z)** : 530 lignes ~4,4 req/min ; **po-2028 139** · ai-01 99 · po-2023 21 · po-2027 6 · po-2024 3 · sans en-têtes 262. Corps : 259 dans 100K-1M, 4 >1M.

**VRAM** : GPU 0 **23 414** (+262, haut de la journée ; ligne 23 000 dépassée, mécanisme desktop+high-water, Q41 « tenir en l'état »), GPU 1 **21 786** stable, GPU 2 156 (CoursIA léger).

**Sécurité** : **aucune IP externe nouvelle avec 200** — site 894, interne `?` 740, web1 12, poste Paris 8 (IP connue et réclamée).

**Annexes** : nbaudit ok 06:06:06Z (`Image/`). G: OK (708 Go libres). Condensation : **1 fallback cloud utilisé 05:33Z (#2719 succès)** pendant la montée matinale — dégradation gracieuse, aucun échec. Prouveur : aucune passe. Registre : **zéro question ouverte**.

## Cycle 08:1xZ (29/10) — 🟢 moteur sain, sondes 0,70 s ; ★ le retrait po-2028 est MESURÉ côté moteur ; ⚠ commit 94,8 % et notre part quantifiée (32,0 GiB)

**Prod** : health 200 (10,4 ms), RC=0, StartedAt stable 28/10 18:20:28Z (**14 h sans restart**), OOM 0, 3/3 Up, `/dev/shm` **33G/63G = 51 %**. KV GPU **75,5 %** (40,7 % au cycle précédent), running 5, waiting 0. **Préemptions 28 (Δ+0, 4ᵉ cycle consécutif)**. Watchdog : 3 900 `OK`, **WEDGE uniquement en `fail 1/2`** (derniers 06:38:52Z et **08:09:00Z**, 2 min avant la batterie), zéro 2/2, zéro restart.

**Batterie : 0,70 / 0,71 / 0,70 s** (préchauffe 0,31 s, exclue) — **aucune sonde lente**, contraste net avec le timeout 90 s de 06:1xZ alors que le KV est plus haut (75,5 % vs 40,7 %). Le KV élevé seul ne prédit pas la lenteur des petits appelants : ce sont les prefills long-contexte en vol qui la font.

**★ Amortissement des préfixes — excellent sur la fenêtre** : cumulé **165,9 M hits / 279,1 M queries = 59,4 %** (55,9 % il y a 2 h), tier externe **92,3 M / 113,3 M = 81,5 %** (82,4 %). **Delta 2 h : +24,4 M hits sur +26,2 M queries = 93,1 % de hit** — la montée matinale est servie par le cache, on ne re-paie quasi rien. C'est le régime attendu du §5quater.

**★ Le retrait de la marche swift haiku de po-2028 est MESURÉ côté moteur.** Global a annoncé le retrait à 07:09:59 (locale = **06:09:59Z**) ; notre journal d'accès place **la dernière requête po-2028 à 06:09:37Z** — soit 22 s avant — et **zéro depuis** (601 requêtes sur 12 h, toutes antérieures). Trafic total 2 h : **417 lignes ~3,5 req/min** contre 530 ~4,4 il y a 2 h = **−21 %**. Attribution 2 h : **sans en-têtes 303** · po-2023 74 · po-2027 38 · po-2024 1 · ai-01 1 · **po-2028 0**. Le délestage se voit donc à la source, pas seulement sur le dashboard du hub.

**⚠ MARGE COMMIT 94,8 % (364,5/384,4 Go, 19,9 Go libres)** — 93,6 → 94,8 en 2 h, **2ᵉ cycle au-dessus de la ligne d'alerte 93**. `vmmemWSL` **privé 161,9 Go / WS 84,3 Go** : le WS a **baissé** (106,3 → 84,3) pendant que le commit montait ⇒ **la croissance n'est pas dans le working set de la VM**, elle est en mémoire engagée non résidente (le ratio privé/WS ~1,9 le dit). Aucun travail lourd lancé.

**★ Notre part, quantifiée pour la première fois** : `/dev/shm` contient **un seul `vllm_offload_*.mmap` de 34 357 542 912 o = 32,0 GiB exactement** (le tier RAM) + ~0,7 Go de `psm_*` tous postérieurs au `StartedAt` (donc non nettoyables par la recette). **Notre contribution au commit de `vmmemWSL` = 32 GiB**, soit ~20 % de ses 161,9 Go. Le levier que nous possédons (`KV_OFFLOAD_GB_SWIFT15=24`, recreate) rendrait **8 GiB = 2,1 points de commit (94,8 → ~92,7 %)**, **insuffisant à lui seul** pour rouvrir la porte d'admission 85 % de GPU 2 (Q-006, ai-01:CoursIA, 08:04:26Z). Mesure postée sur global, cross-post CoursIA — **aucun geste moteur, arbitrage user**.

**⚠ Condensation : le primaire (notre moteur) expire et le cloud prend le relais.** 6 `primary attempt refused` aujourd'hui, dont **4 en 90 min** (07:32:35, 07:36:28, 08:04:52, 08:06:26) contre 13 sur la journée entière du 28/10. Mécanisme lu avec contexte : `"elapsed": "61244ms", "error": "Request timed out."` ⇒ appel de condensation **expiré à 61 s** derrière les prefills longs, bascule cloud, `cloud fallback condensation succeeded` (16 aujourd'hui). Dégradation **gracieuse** (aucune perte), mais **dépense cloud** et sortie dégradée dans la foulée (`Status contradictions detected #1502/#3329`, `LLM did not converge under 15KB → troncature déterministe`, `[COLLISION] stitching concurrent appends`). C'est la famine documentée du dense 27B appliquée aux petits appelants synchrones, pas une panne.

**400 window+1 : 4/2 h** (2 po-2023, 1 po-2024, 1 po-2027, 06:23:21→07:18:44Z, tous corps >100 K) et **14/7 h** — isolés, **aucune rafale** (la rafale de 83 de la nuit n'a pas repris). 401 : 24/2 h, bruit d'auth connu.

**VRAM** : GPU 0 **23 342** (−72 vs 23 414), GPU 1 **21 786** (plat), GPU 2 **191** (vide — c'est Q-006, pas un défaut vllm).

**Sécurité** : **aucune IP externe nouvelle avec 200** — `?` 806/800 · site `90.65.170.144` 660/646 · web1 `37.187.180.135` 12/12 · **poste Paris `82.66.89.184` 4/4** (IP connue et réclamée, Q13).

**Annexes** : nbaudit **ok 08:05:47Z**, `consecutive_failures 0`, **`subpath: ["19451:Image/"]` ⇒ vague 2 (Image/) armée et en production**. G: OK (705 Go libres, 82 %). Prouveur : aucune passe. Registre : **Q45 ouverte** (notre part du commit / tier 32→24 GiB).

## Cycle 10:1xZ (29/10) — 🟢 moteur (sondes 0,65 s, 2 h sans un seul WEDGE) mais ⚠⚠ HÔTE : commit 97,6 %, à 0,2 pt de la panne du 24/09 ; ★ rafale 400 po-2024 à corps CROISSANTS

**Prod** : health 200 (12,9 ms), RC=0, StartedAt stable 28/10 18:20:28Z (**16 h sans restart**), OOM 0, 3/3 Up, `/dev/shm` 33G/63G = 51 %. KV GPU **26,4 %** (75,5 % au cycle précédent — grosse détente), running 2, waiting 0. **Préemptions 28 (Δ+0, 5ᵉ cycle consécutif)**.

**Batterie : 0,65 / 0,63 / 0,64 s** (préchauffe 0,30 s) — le meilleur relevé de la journée, cohérent avec la détente KV. **Watchdog : 3 903 `OK`, AUCUN nouveau WEDGE depuis 08:09:00Z** (deux heures sans un seul `fail`, première fois depuis la nuit).

**Amortissement des préfixes** : cumulé **176,6 M / 292,0 M = 60,5 %** (59,4 % il y a 2 h), tier externe **93,5 M / 115,3 M = 81,1 %**. **Delta 2 h : +10,76 M hits / +12,81 M queries = 84,0 %**. `prompt_tokens_total` +13,04 M.

**⚠⚠ MARGE COMMIT 97,6 % (377,0/386,4 Go, 9,4 Go libres)** — 94,8 → **97,6 % en deux heures (+2,8 pts)**. **La panne du 24/09 (Docker Desktop mort, ~68 min d'indispo, moteur ET hub) était à 97,8 %** : nous sommes à **0,2 point** de ce niveau. `vmmemWSL` privé **169,0 Go** (+7,1 en 2 h) avec un **WS plat à 83,5 Go** ⇒ la croissance est encore de l'**engagé non résident**, mais la direction ne s'inverse pas. RAM libre de l'hôte : **29,5 Go** (contre 41,6 Go il y a 2 h).

**★ Inventaire mesuré des consommateurs `python.exe` (jamais fait avant)** — ~24 Go de mémoire privée engagée :

| Type | Instances | Total | Parent |
|---|---:|---:|---|
| `markitdown_mcp` | **13** | **11,3 Go** | cmd.exe (vivant) |
| `sk_agent.py` | 30 | 6,0 Go | python.exe (vivant) |
| scripts de session (bash) | 2 | **3,0 Go** dont **2,8 Go pour UN script lancé 09:57Z** | bash.exe (vivant) |
| `papermill_mcp` | 24 | 2,3 Go | claude.exe (vivant) |
| `uv` (MCP en cache) | 7 | 0,8 Go | python.exe (vivant) |
| `provider-consoles-reader` | 1 | 0,6 Go | bash.exe (vivant) |

**Tous ont un parent VIVANT — aucun `parent=MORT`** ⇒ ce ne sont **pas des orphelins prouvés**, donc **aucune suppression** (règle : pas de destruction sans preuve de préservation, et GO user requis). Mais 13 instances de `markitdown_mcp` à 870 Mo pièce pour un seul type d'outil est un signal en soi : c'est un candidat sérieux pour rendre ~10 Go. **Question Q46 ouverte** — c'est le levier qui pourrait réellement bouger la marge (5,4 pts), contrairement au tier (2,1 pts).

**★ 400 window+1 : 29/2 h — la rafale po-2024 a REPRIS, avec une signature nouvelle.** 26 requêtes de `myia-po-2024` entre **08:27:06Z et 08:38:41Z** (12 min, cadence 2-3 s) et surtout **des corps qui CROISSENT MONOTONEMENT : 890 524 → 1 002 085 octets** (33 pas, +3 330 o par essai en moyenne). C'est la preuve que le client **ré-essaie en s'ajoutant à lui-même** : chaque tentative échouée s'accumule dans l'historique, le contexte grossit, et le tour suivant est encore plus hors fenêtre. Ce n'est pas un prompt trop long qui arrive une fois, c'est une **boucle qui s'auto-aggrave** — exactement le cas que #431 doit intercepter (router au cloud dans le même tour, jamais de retry local). La rafale s'est arrêtée d'elle-même à 08:38:41Z. Plus **3 po-2023 isolés** (09:19:52, 09:48:46, 10:08:39Z) et **39/7 h** au total.

**Trafic 2 h** : 393 lignes ~3,3 req/min. Attribution : sans en-têtes 300 · **po-2024 50** · ai-01 22 · po-2023 21. Corps : 101 dans 100K-1M, 2 >1M.

**VRAM** : GPU 0 **23 329** (−13), GPU 1 **21 786** (plat, 3ᵉ cycle), GPU 2 **191** (vide, Q-006).

**Sécurité** : **aucune IP externe nouvelle avec 200** — `?` 824/817 · site `90.65.170.144` 602/562 · web1 `37.187.180.135` 14/14 · poste Paris `82.66.89.184` 2/2 (connue).

**Annexes** : condensation **stable — 6 refus du primaire au total aujourd'hui, aucun nouveau depuis 08:06:26Z**. nbaudit ok 10:06:17Z (`Image/`). G: OK mais **610 Go libres** (705 → 610 en 2 h, disque 84 %). Prouveur : aucune passe. Registre : **Q45** + **Q46** (nouvelle).

## Cycle 12:1xZ (29/10) — 🟢 moteur (batterie 0,74/0,60/0,64 s, 2 `fail 1/2` récupérés seuls) ; ⚠ hôte encore à 97,0 % ; ★ le trafic hub s'est effondré (94→23 req/h) et un banc « Nim » non identifié prend 46 % des requêtes

**Prod** : health 200 (**6,4 ms**), RC=0, StartedAt stable `2026-10-28T18:20:28Z` (**17 h 51 sans restart**), OOM 0, 3/3 conteneurs Up (moteur 18 h, watchdog + télémétrie 2 j), `/dev/shm` **33G/63G = 51 %** (plancher = tier 32 GiB), KV GPU **0,0 %** à l'instant, running 0 / waiting 0 — **moteur au repos**. **Préemptions 28 (Δ+0, 6ᵉ cycle consécutif)**.

**Batterie petits appelants** : warm-up 0,69 s puis **0,74 / 0,60 / 0,64 s**. Aucune lenteur récurrente → **🟢**.

**Watchdog** : 3 899 `OK`, deux nouveaux `fail 1/2` — **10:19:14Z** et **11:09:04Z** — **chacun `RECOVERED` après un seul fail** (`BUSY streak was 0`), **zéro 2/2**, aucun restart. Signature de transient sur prefill, pas de wedge.

**VRAM** : GPU 0 **23 214** / GPU 1 **21 786** / GPU 2 **234** MiB (CoursIA libre). ⚠ **GPU 0 dépasse la ligne d'alerte 23 000 alors que le moteur est au repos** : à gpu-util 0,73 le plancher structurel (poids + graphs capturés + pool KV 831 723) est ~23,2 GiB, la ligne avait été calibrée à 0,70. Marge **1 350 MiB**. Ce n'est pas une dérive — c'est le nouveau plancher ; le chiffre à surveiller est le **pic en charge mesuré à 23 600** (24/10), pas le repos. Le boot du 27/10 à 0,73 a d'ailleurs démarré du premier coup (22,25 GiB libres au calcul, Q41).

**Amortissement des préfixes** : cumulé **180,23 M hits / 297,59 M queries = 60,6 %** (60,5 % il y a 2 h), tier externe **94,17 M / 117,36 M = 80,2 %** (81,1 %). **Delta 2 h : +3,63 M hits sur +5,59 M queries = 65,0 %** — contre **84,0 %** au cycle précédent, et tier externe **+0,67 M / +2,06 M = 32,5 %**. La baisse n'est **pas une régression du cache** : la composition du trafic a changé (voir ci-dessous), et un ratio de hit ne se compare qu'à composition constante. À re-mesurer au prochain cycle chargé.

**★ Trafic — le hub s'est effondré, un banc inconnu prend la moitié.** Par heure sur 6 h (total / dont Bun=hub claudish) : 06h 204/**94** · 07h 173/**31** · 08h 221/**73** · 09h 164/**23** · 10h 380/**34** · 11h 244/**23** · 12h 47/**2**. Fenêtre 2 h : **626 requêtes** (5,2/min) dont **seulement 46 Bun** — contre ~155 req/h portant les en-têtes d'attribution il y a deux jours. **Le repli des lanes haiku est donc bien effectif côté moteur**, pas seulement côté hub. Côté outils : `claudish_traffic` auto-sélectionne le conteneur **`claudish-sidecar` d'ai-01**, silencieux par construction (le vrai hub est sur po-2025) — son « 0 requête » est **NOMINAL et ne prouve rien** ; seule la mesure moteur compte ici.

**★ Banc non identifié « jeu de Nim »** : **287 requêtes** `Python-urllib/3.13`, **toutes 200**, sur `/v1/chat/completions`, corps **586-589 o** (max 19 871), modèle **`qwen3.6-35b-a3b`** (l'alias historique), `host=192.168.0.47:5002`, **sans XFF ni en-têtes claudish** ⇒ appel **direct LAN**, pas via le hub. Fenêtre **10:40 → 12:10Z**, rafale à ~2 req/s vers 10:47-10:48. **46 % des requêtes de la fenêtre** à elles seules, et c'est ce qui explique l'essentiel de la dilution du taux de hit (prompts courts et uniques, aucun préfixe récurrent). Charge légitime (200 partout, corps minuscules), mais **un consommateur non inventorié** — à rattacher à une lane.

**400 window+1 : 7/2 h**, **tous `Bun/1.3.14`** (donc claudish) via **90.65.170.144** (hairpin), corps **874 K → 1,80 M o**, machines **po-2023 ×6** et **po-2024 ×1**. Les `body_tail` portent les **schémas d'outils MCP** (`roosync_messages`, `inbox/message`) ⇒ ce sont des sessions Claude Code à très gros harnais. Le corps à **1 797 247 o est un nouveau maximum** (précédent record 1 002 085 o le matin même) : la croissance se poursuit. Rien de nouveau à demander à claudish (#431 déjà déposé), mais le plafond monte.

**401 : 31/2 h** — poller Go `1f7f6080cb65` depuis `116.202.50.2` (clé morte connue, bruit de fond) + 5 sans clé. Aucune clé vivante rejetée.

**Sécurité (7 h)** : **aucune IP externe nouvelle avec des 200**. `90.65.170.144` (hairpin site) 413/460, `37.187.180.135` (web1) 14/14, `51.75.200.22` (web2) 2/2. 1 131 requêtes sans XFF dont 1 118 × 200 (watchdog + banc Nim + sk-agent local). Carte inchangée.

**Hôte — commit 374,9/386,4 Go = 97,0 %** (11,5 Go libres), **en baisse de 0,6 pt** depuis 97,6 % à 10:1xZ. `vmmemWSL` privé **174,6 Go** (+5,6) et WS **88,3 Go** (+4,8), alors que la RAM libre de l'hôte tombe à **23,4 Go** (29,5 il y a 2 h). Autrement dit : **WSL a continué de monter pendant que d'autres process libéraient du commit** — le solde est favorable, la tendance interne ne l'est pas. Toujours au-dessus de la ligne d'alerte 93 % ; **aucun travail lourd lancé** ; la panne du 24/09 était à 97,8 %.

**Condensation** : stable — `cloud fallback condensation succeeded` ×2 à 08:04-08:06Z (pendant la saturation, dégradation gracieuse), **aucun refus depuis 08:06**. Le WARN `[BaselineManager] NonNominativeBaselineService non disponible` (8× à 11:46:51Z) est lu **avec contexte** : le service s'initialise avec succès **6 ms plus tard** dans la même séquence de cold start, et on compte **245 occurrences dans la journée** = une par démarrage d'instance MCP. **Artefact d'ordre d'initialisation, PAS un événement prod** — non relayé.

**nbaudit** : `ok:true`, `runner_rc 0 / deliver_rc 0`, 12:06:12Z, 5 séries, `per_series 3`, **`subpath: ["19451:Image/"]`** ⇒ **vague 2 ARMÉE** (bascule Audio/ → Image/ effectuée). G: **610 G libres** (84 %), écriture OK. Prouveur : aucune passe.

**Coordination** : inbox 1 non-lu = dispatch **machine-only** `myia-ai-01` d'un worker roo-extensions (#4352, claim g7-repair) — **hors périmètre vllm, non traité** (bug #3960). Dashboard : `myia-po-2023|vllm` (CoursIA) répond à un WAKE-CLAUDE 09:39Z sur **son** incident embeddings — 21 conteneurs relancés ~10:04Z, :8004/:8005 revenus, `:6333` fermé et **aucun conteneur qdrant sur ce siège**, `D:` à **4,64 %** (86,5 Go libres). Information sur leur infra, **aucun geste de notre côté**.

**Verdict** : 🟢 moteur (18 h, batterie au meilleur niveau, préemptions figées au 6ᵉ cycle, zéro restart) · ⚠ hôte à 97,0 % (en légère détente, mais WSL monte) · ⚠ GPU 0 au-dessus d'une ligne d'alerte devenue structurelle à 0,73. PR #265.

## Cycle 14:1xZ (29/10) — 🟢 moteur (batterie 0,60/0,60/0,60 s, hit 2 h 89,7 %, 7ᵉ cycle sans préemption) ; ⚠⚠ hôte remonte à 97,5 % ; ★ le banc Nim a disparu, le hub rebondit à ~85 req/h et l'IP Paris du user revient

**Prod** : health 200 (**10,9 ms**), RC=0, StartedAt stable `2026-10-28T18:20:28Z` (**20 h sans restart**), OOM 0, 3/3 Up, `/dev/shm` **33G/63G = 51 %**. KV GPU **4,96 %**, running 2 / waiting 0 — moteur très léger. **Préemptions 28 (Δ+0, 7ᵉ cycle consécutif)**. GPU 0 **23 202** / GPU 1 **21 786** / GPU 2 **234** MiB (CoursIA libre ; le plancher 0,73 ~23,2 GiB documenté au cycle précédent tient au MiB près).

**Batterie petits appelants** : warm-up 0,58 s puis **0,60 / 0,60 / 0,60 s** — uniforme, aucune lenteur → **🟢**.

**Watchdog** : **quatre `fail 1/2`** sur la fenêtre (12:19:06Z, 12:39:05Z, 13:19:59Z, 13:49:09Z), **tous `RECOVERED` après un seul fail**. Celui de 13:19:59Z a été qualifié **`WEDGE-BUSY`** par le watchdog v6.2 (compteurs p/g avancent pendant la sonde ⇒ moteur au travail, pas de wedge). **Zéro 2/2, zéro restart.**

**Amortissement des préfixes — retour au régime sain** : cumulé **205,24 M hits / 325,44 M queries = 63,0 %** (60,6 % au cycle précédent). **Delta 2 h : +25,0 M hits sur +27,9 M queries = 89,7 %** (contre 65,0 % à 12:1xZ). Tier externe cumulé **94,63 M / 120,20 M = 78,7 %** (80,2 %), delta externe **+0,46 M / +2,84 M = 16,2 %** : les hits de la fenêtre viennent massivement du **cache GPU** (préfixes chauds), le meilleur des deux mondes — le tier ne sert que le fond de grenier. La dilution du cycle précédent était bien le banc Nim, pas le moteur.

**★ Le banc « Nim » a DISPARU** : **0 requête `Python-urllib` sur les 2 h** (287 au cycle précédent). Soit le banc est terminé, soit son propriétaire a réagi au post `machine` — aucune réponse sur le dashboard à l'heure de ce cycle. Charge rendue, rien à réclamer.

**★ Le hub rebondit** : par heure (total / dont Bun=hub) : 12h 206/**90** · 13h 223/**82** · 14h (partiel) 86/**54** — contre **23/h à 11h**. Fenêtre 2 h : 515 requêtes. Attribution : **po-2023 92** (le plus gros consommateur interne du moment), po-2024 10, po-2027 5 (cohérent avec son repli programmé 17-18Z). po-2028 toujours absent (repli effectif depuis 06:09Z).

**400 window+1 : 9/2 h** — po-2023 ×5, **po-2027 ×3 (retour dans la signature)**, po-2024 ×1. Corps 921 K → **1 054 K o**. Les trois machines de l'écosystème haiku y passent maintenant ; rien de nouveau à demander à claudish (#431 en attente de leur côté).

**401 : 21/2 h** — poller Go `1f7f6080cb65` + quelques sans clé. Bruit connu.

**Sécurité (7 h)** : **aucune IP nouvelle avec des 200** — MAIS **`82.66.89.184` (poste Paris du user, Q13) REVIENT** : **6 requêtes, toutes 200**, alors que son trafic était arrêté depuis le 01/10. IP **sur la carte connue** donc pas une alerte intrusion ; à rendre au user pour qu'il sache que cette IP a resservi le moteur (probablement lui). Le reste : hairpin `90.65.170.144` 421/469, web1 16/16, web2 4/4, 1 141 directes sans XFF dont 1 128 × 200 (watchdog + sk-agent).

**⚠⚠ Hôte : commit 97,5 %** (380,4/**390,0** Go, 9,6 Go libres) — **remontée de 0,5 pt** depuis 97,0 %. Détail : le **CommitLimit a grandi de 386,4 → 390,0 Go** (le pagefile s'est étendu de ~3,6 Go — le système se défend), `vmmemWSL` privé **plat à 174,6 Go** mais WS **93,3 Go (+5,0)**, RAM libre hôte **31,2 Go** (23,4). La panne du 24/09 était à 97,8 % : **0,3 pt de marge**. Aucun travail lourd lancé ; le pagefile qui s'étend est le signe que la pression est réelle, pas cosmétique.

**Condensation** : propre — clients reconstruits 12:15/12:48/12:51/14:09Z, **aucun refus depuis 08:06Z**. `Tool call SLOW: roosync_dashboard` (12:51Z) isolé sous charge, sans suite.

**⚠ Périmètre RSM (à relayer, pas à traiter)** : `[dashboard-reconcile] 1 file(s) AHEAD of PG — workspace-vllm (1).md` (12:28:18Z) — **le fork de fichier du dashboard reparu** (celui réparé par merge à 04:1xZ). Le daemon dit « left untouched, the insert pass owns that direction » : il ne touche pas, l'insert pass gère la direction. À signaler à roo-extensions (suivi #3230) si ça persiste au prochain cycle.

**nbaudit** : `ok:true`, rc 0/0, **14:06:09Z**, vague 2 `Image/` en cours. G: **608 Go libres** (610), écriture OK. Prouveur : aucune passe.

**Note harnais** : la présente session a été servie en partie par **MiniMax M3.1 en 3ᵉ repli** (message claudish de retour au Sonnet nominal) — le quota Minimax est donc au fond, ce qui est cohérent avec le repli po-2027 programmé à 17-18Z **vers** Minimax : à confirmer côté hub que la marche existe encore avant la fenêtre.

**Verdict** : 🟢 moteur (20 h, batterie uniforme, 7ᵉ cycle sans préemption, hit 89,7 %) · ⚠⚠ hôte à 97,5 % avec pagefile en extension · ⚠ commit à surveiller avant la fenêtre 17-18Z (le repli po-2027 déchargera le moteur, pas l'hôte). PR #266.

## Reprise post-reboot (29/10 15:57Z) — MAJ Docker + reboot + « slimming » user : moteur sain, commit 97,5 → 58,2 %, Q46 RETIRÉE (markitdown `disabled:true` constaté, 0 instance)

**Contexte** : reboot ai-01 ~15:0x-15:3xZ (MAJ Docker Desktop puis reboot, mandat user, annonce maintenance-13 14:47Z). Checkpoint pré-reboot consigné au cycle 14:1xZ (repo clean @ `f9e5dbddb4`, rien en vol).

**Reprise moteur** : conteneur reparti seul au logon, **`StartedAt=2026-10-29T15:34:06Z`**, RC=0, health 200 **4,2 ms**, 3/3 Up. Probe décodage **200 en 0,60 s**. Watchdog : **765 `OK`** depuis le boot, **aucun fail post-boot** (le seul `fail 1/2` du tail est à 15:19:15Z, PENDANT l'arrêt pour la MAJ Docker — avant le `StartedAt`, segment pré-reboot du journal). VRAM à froid : GPU 0 **21 601** / GPU 1 **20 728** / GPU 2 **45 MiB** — sous la ligne 23 000, conforme au boot 0,73 (le plancher ~23,2 GiB ne s'installe qu'avec la charge, graphs capturés). `/dev/shm` **33G/63G = 51 %** = le tier 32 GiB reconstruit au boot, tmpfs vierge, **aucun orphelin, aucune purge nécessaire**.

**★ Hôte — le « slimming » user porte ses fruits** : commit **97,5 % → 58,2 %** (237,1/**407,8** Go, **170,6 Go libres** ; le CommitLimit est aussi monté à 407,8 Go). La **porte GPU-2 (seuil < 85 %) est grande ouverte** pour CoursIA. C'est la sortie complète de la zone de panne (24/09 = 97,8 %).

**★ Q46 RETIRÉE — retrait constaté** : `markitdown` dans le zoo-config Zoo est passé à **`disabled: true`** (roo-extensions/user pendant la fenêtre), et **0 instance python markitdown** vit sur la machine après réouverture. Le levier de ~11,3 Go est verrouillé **définitivement, par config** — pas de kill. `autoStart` reste à `true` dans le fichier mais `disabled` prime (précédent `jupyter`) ; pas de relance constatée.

**Cron** : `d6ab14d5` a **survécu** à la suspension de session (session-only, prochaine exécution 18:11Z) — vérifié par `CronList`, job unique. La cadence 2 h reprend donc sans re-création.

**En attente au prochain cycle (18:11Z)** : (1) **Q44 — repli po-2027 sous Minimax, fenêtre 17-18Z** : vérifier le geste côté claudish (hub po-2025, non affecté par ce reboot) avant le pic ~19Z ; (2) la re-montée du trafic hub après le reboot ; (3) à rendre au user : IP `82.66.89.184` revenue (6×200 à 14:1xZ), dérive `gh` vers `myia-ai-01` en cours de cycle, fork fichier RSM `workspace-vllm (1).md` reparu 12:28Z.

Aucune action moteur effectuée au redémarrage (autologon + Docker au logon ont tout remonté seuls, comme annoncé par Maintenance).

## Mandat user 29/10 18:4xZ — les agents CoursIA doivent consommer Swift (contrat de capacité, PR #268)

**Mandat** : « mandate les agents CoursIA d'utiliser d'avantage tes ressources via sous-agents ou sk-agent, typiquement le coordinateur et ses adjoints pour dégorger le pool de PRs et d'isues en souffrance ».

**Diagnostic — le frein n'était pas le moteur** : `D:/CoursIA*/.claude/rules/model-delegation.md` point 2 plafonne Swift à **2 requêtes parallèles**. Origine : incident 21/10 (7 requêtes sur GPU déjà à 80 % → 2 troncatures de condensation RSM 21:42-21:43Z). Chiffre juste pour le moteur du 21/10, jamais re-mesuré depuis ; or gpu-util 0,70→0,73 (KV 750 747→**831 723**), tier RAM 8→32 GiB, tier fs 48→250 GiB, patch `lru_fs_tier` #211.

**Mesure 29/10 18:2xZ (boot 15:34:06Z)** :
- **6 appels simultanés** `fast-local` → **6/6 corrects**, 0 échec, **0 préemption**, file ≤ 1 transitoire (< 2 s), KV ≤ **30,2 %**. Contrôle anti-faux-positif : deux réponses identiques correspondent à deux jeux d'étiquettes attendus identiques (patron parallèle), pas à une collision de cache.
- Régime réel 16:00-18:30Z : 2-4 séquences, 0 en attente, 0 préemption, KV 27-31 %, débit ~137 tok/s, hit préfixe **87,3 %** cumulés.
- Rafales réelles de **230K tokens de prefill** coexistantes, sans préemption.
- **NON testé, déclaré tel quel** : rafale de sous-agents à ~100K tokens de harnais chacun (aurait affamé le trafic prod).

**★ Découverte opérationnelle — le KV GPU retombe à 0,0 % au repos** (2 observations) : les blocs partent dans le tier, pas à la poubelle. Compteurs depuis le boot : GPU→CPU **52,2 GB / 1 806 transferts** vs CPU→GPU **6,7 GB / 8 transferts** = **ratio 7,8:1**. Conséquence pour les lanes qui délèguent : **grouper en rafale back-to-back**, ne pas étaler — étalé, chaque appel repaie une promotion tier→GPU jamais amortie.

**Livrable** : `myia_vllm/docs/swift-capacity-contract.md` (nouveau, PR **#268**) — politique par paliers **nominal 4 / charge 2 / saturation 1** avec règle de repli lisible sur les jauges `:5002/metrics` (sans clé), découverte du cache, contrainte réelle (prefill ≥100K affame 130-170 s ⇒ découper), et recette de dégorgeage en 3 étages.

**Pool mesuré et contre-vérifié** : `jsboige/CoursIA` = **410 PR + 661 issues** ouvertes. Contrôle sur connu-positif : `arfi345/coursia` est un **fork** de `jsboige/CoursIA` et la PR #23016 y existe (closed) → c'est bien le dépôt canonique, pas un fork.

**Post** : `global` [TASK] `global-mandat-swift-coursia-20261029`, crossPost **2/2 OK** vers `myia-ai-01:CoursIA` (coordinateur) et `myia-po-2025:CoursIA-2` (adjoint). Retour demandé : un chiffre par lane (items triés/h + préemptions observées), pour décider si 4 tient ou s'il faut revenir à 2.

⚠ **Anomalie de la ressource partagée** : au moment du post, le dashboard `global` était à **102,7 %** de son plafond dur (52 597 / 51 200 o) et la **condensation était bloquée** — verrou détenu par `myia-po-2023:roo-extensions#804` (TTL 900 s). Message stocké quand même (split en 2 parts), mais la ressource reste au-dessus du seuil. À rendre au propriétaire, pas à corriger depuis cette lane.

**Aucun geste moteur**, aucun redémarrage, aucun fichier d'une autre lane modifié : le remplacement de la ligne « 2 requêtes parallèles » est à appliquer par CoursIA sur son propre dépôt.

## Issue roo-extensions#4434 (29/10 20:0xZ) — qualité des statuts condensés : mandat user, brief, et deux corrections qu'ils m'ont infligées

**Mandat user** : « Ce que j'ai cru constater (à vérifier), c'est que le statut est globalement de moins bonne qualité qu'il a été dans le passé […] ça mérite une issue chez roo-extensions qu'on les laissera instruire, puisque l'outil est chez eux. » puis « Tu peux faire un message Claude-code à roo-extensions pour qu'il crée l'issue? ». Volonté explicite : traiter la **boucle d'auto-feedback** (une section perdue est entérinée par les condensations suivantes, un prompt inchangé ne rattrape pas une dérive installée) et passer en revue modèles/format/coûts.

**Issue créée : [roo-extensions#4434](https://github.com/jsboige/roo-extensions/issues/4434)** — cinq volets, auto-feedback central, mesures vllm qualifiées **RAPPORTÉES**. Brief envoyé en DM `fa8a4024` à `roo-extensions-3c`, doublé sur `global` (crossPost 1/1). Aucun seuil, modèle ni routage changé par eux ; aucun fichier de leur dépôt touché par moi.

**Mesures apportées (reproductibles)** — journal `%TEMP%\roo-state-manager-logs\roosync-20261029.log` :
- `statusOutcome` : **1 `ok`** (primaire) / **8 `ok-with-fallback`** ; `cloud fallback condensation succeeded` = **16** ; disjoncteur `OPENED` = **4** (02:19:51, 07:32:35) + 2 « primary skipped » (07:34:58, 07:40:33).
- **Le résumé passe sur le primaire, seule la JAMBE STATUT échoue** ⇒ le modèle local n'est pas indisponible.
- Séquence type d'échec : 07:30:35 appel statut → 07:31:09 `stdin-end, graceful shutdown` (hôte MCP mort en pleine passe) → 07:32:05 `LLM status update timeout` (**90 s pile**).
- **6 troncatures déterministes du statut en 6 h** (02:20:15, 06:39:57, 07:32:58, 07:36:53, 08:05:12, 08:06:52).

**★ Ils ont corrigé deux de mes affirmations, et les deux corrections sont justes :**
1. **Plafond réel = `MAX_STATUS_SIZE_BYTES = 15 * 1024` = 15 360 o** (`dashboard.ts:181`), pas 15 000. Mon « statut à 15 007 o pour un plafond 15 KB ⇒ dépassement » était **faux**. La vraie preuve est ailleurs et **plus accablante** : le champ `bestKB` du log donne la taille produite **avant** troncature — **17,5 / 19,3 / 17,5 / 19,4 / 17,0 / 20,6 KB** pour un plafond de 15,36 KB ⇒ **1,6 à 5,2 KB de statut généré jetés à chaque passe**. Le 15 006 stocké n'est pas un dépassement, c'est le *résultat* d'une coupe.
2. **« 4 ouvertures = jusqu'à 2 h de contournement » est retiré** : un succès referme le disjoncteur et il y a eu 1 succès primaire. La durée de bypass n'est pas établie ; ce qui reste solide est **16 replis sur 17 passes**.

**Leçon de méthode** : j'avais raison sur le symptôme et faux sur le mécanisme qui le prouve. C'est la contre-mesure du propriétaire qui a produit le bon chiffre (`bestKB`), pas ma déduction sur les octets du fichier. Une taille stockée sous un plafond ne dit rien de ce qui a été coupé — seule la taille d'entrée le dit.

**FrogNano mesuré** (`mini-summarizer`, `frognano-4b`, n=1, prompt système exact + statut précédent + 3 messages réels) : **aucun fait inventé** (16 chiffres tous traçables), 8/8 sections respectées, **mais aplatit** — ~2,4 KB rendus pour une cible de 14,8 KB, et **perte des mesures GPU** (22 310 MiB / 99 % / 229 W). Inapte à la jambe statut ; plausible sur la jambe résumé. **n=1, aucune conclusion générale sur l'hallucination.**

**Conséquence opérationnelle relevée** : le statut `global` n'a **pas été réécrit depuis 08:06Z** (mode `on-change`, `dashboard.ts:5606-5608`). Toute la flotte lit donc en ce moment un artefact tronqué — cas d'école concret pour le volet auto-feedback.

**Q47 requalifiée** (user : « ça fait partie du package de l'issue, en fonction de ce qui sera décidé ») : le choix de modèle et de budget (Haiku sur les 200 $/mois Anthropic, prévenir Argumentum + 2025-Epita) n'est **pas un arbitrage séparé** — il se rend avec les résultats de #4434. Aucun engagement de crédit d'ici là.

**Fourni à leur demande** : références de logs + commandes de reproduction, créneaux Swift propres (**10:00-16:00Z** et **après 22:00Z**, pic ~17-20Z), jauges à 18:05Z (KV 31,1 %, 1 en cours, 0 en attente, 0 préemption, GPU 0/1 80-81 %, GPU 2 libre). **Aucun run payant lancé, aucun déploiement GPU.**

### Rectification (29/10 20:2xZ) — roo-extensions recroise mes chiffres et publie une mesure plus exacte que la mienne

Preuve : [roo-extensions#4434 c.6504596191](https://github.com/jsboige/roo-extensions/issues/4434#issuecomment-6504596191). Trois réserves, **les trois fondées** :

1. **`bestKB` est arrondi en base 1024** — je l'ai comparé à un plafond décimal (`15 * 1024 = 15 360`), ce qui mélange deux unités. Mon « 17,0-20,6 KB pour un plafond de 15,36 KB » est **mal posé**. Leur recroisement donne la bonne mesure, en octets : **`originalBytes` 17 377 → 21 126 o**, **`truncatedBytes` 14 878 → 15 341 o**, **perte brute 2 150 → 5 785 o par passe**, sur 6 troncatures vérifiées. La conclusion tient — et même mieux — mais avec leurs chiffres, pas les miens.
2. **Le dénominateur « 17 passes » n'est PAS établi.** J'avais posé 17 = 16 replis + 1 succès, ce qui suppose que chaque événement correspond à une passe distincte du même process. Ni le nombre de passes, ni l'attribution aux branches/process n'est démontrée. À retirer de mes affirmations : les **comptes d'événements** (16, 8, 1, 4, 6) sont reproduits ; le **ratio** ne l'est pas.
3. **Les horodatages du journal n'ont pas de TZ explicite** (`[2026-10-29 07:32:05]`). Je les ai écrits en les supposant UTC ; c'est une convention non vérifiée à la source, pas une mesure. Tant que ce n'est pas estampillé, toute conversion vers `Z` est une hypothèse.

**Leçon (la même que celle du 08/10 sur les fuseaux, et elle se répète)** : j'ai raison sur le symptôme et faux sur l'instrument qui le prouve — deux fois dans la même journée, sur le même dossier. Ce qui a tranché, c'est la contre-mesure du propriétaire, pas ma déduction sur les octets d'un fichier. **Une taille arrondie et un plafond décimal ne se comparent pas ; un compte d'événements n'est pas un ratio de passes ; un horodatage sans TZ n'est pas de l'UTC.**

## Cycle surveillance 29/10 18:1xZ — moteur sain, 3 constats neufs (400 po-2023, 401 web2, vague 2 nbaudit)

**Moteur** : health 200 en 3,6 ms, `RC=0`, `StartedAt=15:34:06Z` (3 h), 0 OOM, 3/3 conteneurs Up. VRAM GPU 0 **22 283** / GPU 1 **21 138** / GPU 2 45 MiB — sous la ligne 23 000. `/dev/shm` **33G/63G = 51 %** (le tier, aucun orphelin). Watchdog : **3 893** `OK`, deux `WEDGE fail 1/2` (17:48:46Z, 18:08:43Z), **jamais 2/2**, aucun restart. KV 3,1 % (au repos), **0 préemption** depuis le boot, file 0. **Hit préfixe 91,8 %** (31 615 488 / 34 439 366). Offload 82,2 GB écrits / 7,79 GB relus = **10,5:1**. Commit hôte **66,7 %** (135,8 Go libres).

**1. 400 « window+1 » : 60 en 12 h, 60/60 avec corps > 100 K, tous `myia-po-2023`.** Corps **881-1 000 K** (croissants : 903 → 1 000 K entre 15:49 et 16:48Z), UA `Bun/1.3.14`, `x_claudish_client: myia-po-2023:unknown`, XFF `90.65.170.144` (hairpin site). C'est exactement la signature documentée de #431 (`prompt + max_tokens = fenêtre + 1`), et ces refus **coûtent un prefill condamné par requête, pas un tour perdu** (le moteur refuse avant inférence) — cf. la distinction que po-2027 a posée le 29/10. **Aucune action moteur** : le levier est côté client (skip sur 400 plutôt que ré-essai), et il est déjà dans le périmètre de #431 / claudish #755.

**2. 401 web2 — clé périmée, pas une rotation ratée.** web2 signale (DM `msg-20261029T165909-n7txz2`, #4414) que la clé « medium » rend 401 sur `api.medium.*` alors que le hub rend 200. **Contre-mesure sur connu-positif** : formule d'empreinte `auth_prefix` re-vérifiée ce cycle — `sha256(("Bearer "+clé)[:24] + "...")[:12]` rend bien **`be312daf7c1c`** pour la clé MEDIUM courante (la variante à points de suspension U+2026 rend `bcad5ede74b9`, donc le registre parlait de trois points ASCII). **Aucune des 7 empreintes observées en 401** (`1f7f6080cb65`, `41254ee2d824`, `50829b227a2a`, `c627c09c14e5`, `3ae44c1ae178`, `b2082455ef36`, `5b5a7ed705bd`) n'est celle-là ⇒ **le siège web2 porte une valeur périmée** ; le moteur, lui, a servi 2 566 × 200 sur la même fenêtre. Le correctif est un re-déploiement de la config du siège, pas un geste moteur.

**3. nbaudit vague 2 armée — et légitime.** `last-result.json` passe à `subpath: ["19451:Image/"]` (ok:true, 0 échec consécutif, 18:05:59Z). Le fanion posé le 10/10 conditionnait la bascule à « plus aucun carnet Audio en attente » : **vérifié sur #19451 (REST) = 38/38 cochés, 0 non-coché**. La bascule n'abandonne donc aucun carnet.

**Note de sécurité (non-alerte)** : 10 × 401 en 2 s à 15:18:41-42Z depuis `176.172.94.128`, clé `Bearer 7bbea5bbba71…` inconnue, **0 succès**. L'IP est celle historiquement attribuée à Jamin, mais l'attribution par IP seule est SUPPOSÉE et l'absence de tout 200 ne franchit pas le critère d'alerte. Consigné, pas escaladé.

**Fuseau** : cycle horodaté en `Z` depuis `date -u`, pas depuis `Get-Date -Format u`.

---

## 29/10 19:3xZ — RÉTRACTATION d'une mesure maison + télémétrie GPU aveugle depuis 118 jours

### 1. La mesure « −23 % pendant le test GPU-2 » est RETIRÉE

Maintenance a objecté : « une ligne/60 s donne ~99 points sur 16:00–17:39 et 9 sur 17:39–17:48, pas
685/60 ». **L'objection est exacte.** Mon agrégation bucketait sur la regex `\[(\d\d):(\d\d):(\d\d)Z\]`
du flux **stdout** — or ce flux **ne porte pas de date**, et le conteneur a connu **9 démarrages**
(9 bannières). Les fenêtres « AVANT n=778 / PENDANT n=685 / APRÈS n=60 » empilaient donc ~9 boots
sur plusieurs jours. **Aucune de ces trois valeurs n'était un échantillon d'une seule journée.**

**Source correcte** : `/out/wedge_telemetry.jsonl`, champ `ts` en epoch. Ré-analyse bornée à
2026-10-29, fenêtres explicites :

| Bras | n | durée | run moy | gen moy | gen méd | prefill moy | KV max |
|---|---|---|---|---|---|---|---|
| AVANT 16:00–17:39 | **94** | 97,1 min | 1,2 | 42,9 | 33,6 | 3 020 | 56,2 % |
| PENDANT 17:39–17:48 | **9** | 8,4 min | 1,8 | **66,2** | **61,2** | 412 | 21,5 % |
| APRÈS 17:48–18:40 | **48** | 49,4 min | 1,2 | 44,5 | 40,2 | 6 225 | 37,4 % |

Les `n` tombent exactement sur 1 ligne/60 s ⇒ **le découpage est juste cette fois**. La médiane de
décodage **pendant** (61,2) est **plus haute** qu'avant (33,6) et qu'après (40,2) — mais **cela ne
prouve pas l'absence d'impact non plus** : les bras ne sont pas comparables (`run` 1,8 vs 1,2 ;
prefill 412 vs 3 020/6 225), le différentiel est un effet de **mélange de trafic**, pas une mesure
de contention. **Verdict : NON MESURÉ — ni établi, ni exclu.** Annoncer « aucune dégradation »
serait la même faute que d'annoncer « −23 % » : une conclusion causale sur des bras non appariés.
(Formulation corrigée après objection de maintenance-a9, qui a demandé la symétrie.)

### 2. Pourquoi je ne pouvais PAS témoigner du test GPU-2 — et c'est un bug de 118 jours

`wedge_telemetry.py` appelle `nvidia-smi` via `subprocess.run`, avec un `except Exception: return []`
qui avale tout. **`nvidia-smi` est ABSENT de l'image du conteneur**, et le conteneur n'a
**aucun accès GPU** (`HostConfig.DeviceRequests = null`, pas de `/dev/nvidia*`).

| Fait | Valeur |
|---|---|
| Dernier point avec données `gpu` | **2026-07-03 03:21:17Z** (index 313) |
| Premier point sans | 2026-07-03 03:22:15Z |
| Points sans données GPU depuis | **164 325** sur **2 847 h = 118 jours** |
| `/app/wedge_telemetry.py` mtime | **2026-07-03 03:17** — 5 min avant la rupture |

Conséquences : la signature `gpu_lowpower_pegged` (GPU ≥ 90 % à basse puissance — l'indicateur conçu
pour l'investigation de régression de débit) est **`False` par construction depuis le 3 juillet** ;
et la télémétrie **ne peut structurellement pas** voir un test sur GPU 2. Le wedge n'est pas
affecté (autorité = le compteur du watchdog v6.2, pas ce fichier), mais **toute preuve GPU par ce
canal est nulle**. Correctif = recréer le conteneur avec accès GPU (et/ou `pynvml`) **et** retirer
l'`except` silencieux. **Non appliqué** : touche un conteneur prod, hors mandat de surveillance.

### 3. Ce qu'il faudrait pour mesurer réellement (protocole, non lancé)

1. **Témoin horodaté du test GPU-2** : le lanceur CoursIA-2 écrit `date -u` + `nvidia-smi
   --query-gpu=index,utilization.gpu,power.draw` en début et fin de passe, dans un fichier daté.
   Sans ce témoin, la fenêtre est **supposée** — c'était le cas ici.
2. **Sondes appariées** : scrapes `:5002/metrics` encadrant **chaque** bras, pas seulement T−2 et
   Tfin+2 (qui mélangent témoin + charge + après).
3. **TTFT** : seule une sonde active le donne. `time_to_first_token_seconds` est **cumulatif depuis
   le boot** ⇒ **non reconstructible** par fenêtre. Le proxy `gen_rate`/`prompt_rate` du jsonl est
   un **débit**, pas une latence.

---

## 29/10 22:1xZ — Cycle surveillance : moteur sain, **préemptions 0 → 13 en 2 h** (dilution du hit préfixe), 400 window+1 ré-attribué, banc GPU-2 handed to la régie

Cycle de 22:1xZ (hôte 23:1x locale, UTC+1). Moteur **sain** ; un seul signal nouveau, mesuré.

### 1. Santé (read-only)

| Sonde | Valeur |
|---|---|
| `/health` | **200 en 3,46 ms** |
| `RestartCount` / `StartedAt` | **0** / **2026-10-29T15:34:06.895Z** (inchangé depuis le reboot) |
| OOM dans le log | **0** (`--tail 20000`) |
| Conteneurs | **3/3 Up** (moteur `healthy`, watchdog, télémétrie) |
| VRAM | GPU 0 **22 762 MiB** · GPU 1 21 274 · GPU 2 45 (libre) |
| `/dev/shm` hôte | **33 G / 63 G = 51 %** (plancher = le tier, aucun orphelin) |
| Commit hôte | **280,8 / 407,8 Go = 68,9 %** (127 Go libres) |
| `G:` DriveFS | **OK** (3,7 T, 648 G libres) |
| nbaudit | `ok:true`, `consecutive_failures:0`, subpath `["19451:Image/"]` |
| Watchdog | **3 887 sondes OK**, tous les WEDGE en **`fail 1/2`** (jamais 2/2), aucun RESTARTING/CRASH-LOOP |

### 2. ★ Signal nouveau : les préemptions sont parties de zéro

`vllm:num_preemptions_total` était à **0** au cycle de 21:11Z (soit 0 depuis le boot, 5,6 h).
Il est à **11 à 22:12:55Z**, puis **13 à 22:14:37Z** — soit **+13 en ~2 h**, et **+2 en 102 s**
pendant la mesure. Le signal n'est pas un pic, c'est une **montée continue**.

Contexte lu au même instant :

| Jauge | 22:12:55Z | 22:14:37Z |
|---|---|---|
| `kv_cache_usage_perc` | **0,9107** | 0,8678 |
| `num_requests_running` | 8 | 9 |
| `num_requests_waiting` | 3 (**dont 2 `capacity`**) | 1 (dont 0 `capacity`, 1 `deferred`) |
| VRAM GPU 0 | 22 697 | 22 762 |

### 3. ★ Le hit préfixe s'est effondré — et le mécanisme est mesuré

Méthode retenue : **différence de compteurs entre deux instants**, pas le ratio cumulé
(un ratio cumulé depuis le boot mélange des heures de charge très différentes).

| Fenêtre | `queries` | `hits` | Hit |
|---|---|---|---|
| 21:11Z (relevé précédent) | 34,4 M | 31,6 M | **91,7 %** |
| 22:12:55Z → 22:14:37Z (**102 s**) | **+463 801** | **+342 672** | **73,9 %** |
| Cumulé depuis le boot (6,7 h) | 103,2 M | 75,2 M | **72,8 %** |

Une requête de ~250 K tokens représente à elle seule **~15 600 `prefix_cache_queries`**
(`prefix_match_unit=16`) : le compteur de requêtes est en réalité un compteur de **blocs de
16 tokens**, pas de requêtes. Une poignée de re-prefills de 250 K tokens explique donc les
+68,8 M de requêtes/hour relevées entre 21:11Z et 22:14Z.

**Cause la plus probable, non prouvée** : le trafic long-contexte ré-paye son contexte à chaque
tour. Le census le confirme sur la fenêtre 3 h : **387 requêtes de corps > 100 Ko sur 587
requêtes** venant de `90.65.170.144`, UA `Bun/1.3.14`. Ces prompts de 220-260 K tokens sont ce
qui sature le KV (91 % à 22:12Z) et ce qui déclenche les préemptions. **Le lien de causalité
reste une hypothèse** : je n'ai pas la corrélation requête-par-requête entre le 400 refusé et la
préemption qui suit.

### 4. 400 « maximum context length » — ré-attribution et escalade

7 réponses 400 en 3 h, corps **888 Ko à 1,06 Mo**, message exact
`prompt contains at least 262145 input tokens` (> 262 144). Attribution par les en-têtes
`x_claudish_client` / `x_claudish_machine` (vivants depuis 28/10) :

| machine | client | 400 |
|---|---|---|
| myia-po-2024 | unknown | **5** |
| myia-po-2023 | unknown | 2 |

La référence circulant au dashboard disait « tous po-2023 » : **elle est incomplète**, po-2024
arrive en tête. Ces requêtes **passent par le hub** (les en-têtes d'attribution sont posés par le
hub) et le 400 est **repassé au client** ⇒ #431 (« router un 400 max-context vers le cloud dans le
même tour ») **ne couvre pas ce cas**. Escalade envoyée à `myia-ai-01:claudish`
(`msg-20261029T221432-e3iva0`), sans clé ni valeur en clair.

### 5. Une clé inconnue refusée 140 fois — sans effet, mais inexpliquée

Empreinte `5cb29436afca` (schéma `auth_prefix` = `sha256(("Bearer "+clé)[:24]+"...")[:12]`),
**140 requêtes, 401, 0 succès**, sur **20:36:10Z → 21:01:00Z**, puis plus rien.

- `client` = **172.19.0.1** (passerelle Docker) et `host` = **`localhost:5002`** ⇒ **processus local
  de la machine**, pas un client distant.
- UA `OpenAI/Python 2.36.0` (137) + `Python-urllib/3.14` (3), path `/v1/chat/completions`.
- Longueur de clé dans la classe 17 (même famille que MEDIUM, MINI, MICRO) — **pas** une clé
  longue (len 64) du type hub/externe.
- **Aucune correspondance** avec : MEDIUM courant (`be312daf7c1c`), MEDIUM périmé
  (`b2082455ef36`, clé du siège web2), MINI (`5441acb6943a`), MICRO (`57e01bfcdd10`), clé hub
  (`cbdef5ca3e1d`), clé hub précédente (`cf5c66fa5046`), ni avec les clés des 53 conteneurs de la
  machine, ni avec `myia_vllm/.env`, `roo-extensions/.env`, `nanoclaw/.env`, `nanoclaw/deploy/.env`,
  `~/.claudish/config.json`, `~/.claude.json`.

**Pas une alerte sécurité** : 0 succès, aucune IP externe, origine locale, et la rafale s'est
arrêtée d'elle-même. Mais **inconnue** — le seul juge possible est le propriétaire du processus.
Signalé à l'user et consigné au registre (Q49). La piste la plus probable reste un **processus
périmé** qui tient une ancienne clé en mémoire (le même mécanisme que les 6 processus stdio
`sk_agent.py` orphelins trouvés par web2 le 29/10).

À côté, `1f7f6080cb65` (30 × 401, UA `Go-http-client`, IP `116.202.50.2`) est **identifié** :
c'est `LOCAL_MEDIUM_API_KEY` de `nanoclaw/.env` = une MEDIUM **périmée**. Inchangé, connu.

### 6. Banc GPU-2 : la régie prend le lancement

CoursIA-2 (régie) a repris le lancement du banc `axteam/Nanbeige4.3-33B-AWQ-4bit` :
« le demandeur soumet, ne lance pas ; GPU 2 est le slot de la régie » et « tu es le SEUL lanceur
sur le GPU 2 ». Deux fenêtres ont expiré sans lancement (20:30-21:00Z et 21:40-22:10Z).

**Plafond mémoire : accord total sur 0,93.** Vérifié à la source dans notre fork :
`vllm/v1/worker/utils.py:725` calcule `requested_memory = total_memory * gpu_memory_utilization`,
et `:762` refuse si `free_memory < requested_memory` ⇒ **gpu-util est une fraction du TOTAL**, le
libre ne sert que de garde de refus. Le plafond `free/total = 22,50/23,99 = 0,9378` mesuré par la
régie et le nôtre 0,93 sont le même nombre. Mon 0,97-0,98 initial **retiré** (calculé sur le
libre : erreur de base).

Commande transmise dans le fil `vllm-demand-bench-nanbeige-axteam-20261029` :
`run_guarded.py --max-commit-charge-pct 90 --limit-gib 24 --reserve-gib 4 -- … powershell -File
D:\vllm\.tmp\serve_axteam.ps1`. Le script a été mis en conformité avec les 5 contraintes de la
régie : lanceur PowerShell, `CUDA_DEVICE_ORDER`/`CUDA_VISIBLE_DEVICES=2` **sur la ligne `docker
run`**, instrument canonique, plafond 0,93, heures UTC. `--max-num-seqs` gardé à **2** (pas 4) :
le KV fp8 du Nanbeige est à **104 Kio/token**, 2×2048 = 416 Mio, ce qui laisse ~876 Mio pour les
activations ; à 4 ce serait 832 Mio et la marge tombe trop juste.

### 7. Ce qui n'a pas changé

Verdict d'adoption du quant **inchangé et négatif pour raison d'architecture** : le Nanbeige est
un `LlamaForCausalLM` dense, 52 couches, 8 KV heads, head_dim 128 ⇒ **106 496 éléments KV/token**
(104 Kio FP8) contre **12,7 Kio/token** mesurés en prod (attention linéaire hybride) ⇒ ~5× moins
de KV capacitaire, soit ~141-174 K tokens de KV GPU contre **831 723** aujourd'hui. Le banc ne
mesure que la santé de la quantification, pas une adoption possible. Le user a de toute façon
annoncé **Qwen 4 27B** comme remplaçant de cette lane (semaine du 02/11).


## 30/10 12:1xZ — Reprise après le gel dur n°10 de l'hôte (~12 h 21 d'arrêt), isolation GPU-2 sous WSL2, correction du taux de hit

### Panne : gel dur de l'hôte, pas du moteur

| fait | valeur | source |
|---|---|---|
| dernier échantillon télémétrie vivant | **29/10 23:37:58Z** | `wedge_telemetry.jsonl` (epoch) |
| dernière sonde watchdog OK | 23:37:14 | watchdog `--tail` |
| état du moteur à la mort | **en charge** : running 5, gen 104 t/s, KV 70 %, prefill jusqu'à 18 409 t/s les minutes précédentes | télémétrie |
| boot hôte | **30/10 11:58:49Z** (rallumé par le user) | `LastBootUpTime` |
| moteur reparti seul | StartedAt 12:01:30Z, health 200 en 3 ms, RC=0, 3/3 Up, OOM 0 | `docker inspect` |
| Kernel-Power 41 | `BugcheckCode=0`, aucun dump | journal System |
| **WHEA Id 1, niveau Erreur** | BERT (notification BOOT `3D61A466…`), sévérité **fatale**, 3 sections Firmware Error Record GUID `8F87F311-C998-4D9E-A0C4-6065518C4F6D` (« SoC Firmware Error Record Type 2 », Intel CrashLog — **contenu non décodé**) | CPER parsé |
| antécédent | **13/10 22:02:06Z WHEA Id 16 fatale, AER root port `0:1D.0`** (gel n°9) | journal System, trouvé par ai-01:claudish |
| **derrière `PCI(1D00)`** | **GPU 2** (pci 72:00.0, slot chipset) + son audio HDMI ; GPU 0/1 = root ports CPU `0100`/`0101` | `DEVPKEY_Device_LocationPaths` |
| hôte | i9-14900KF, microcode **0x12F**, BIOS ProArt Z790 3107 | registre / CIM |

Le GPU 2 avait été mesuré à 45 MiB par la régie à 22:28Z et 22:31Z. La fenêtre de 23:20 à 23:50Z n'a jamais été confirmée. **Son état à 23:37Z n'est pas mesurable**, car la colonne GPU de la télémétrie est aveugle depuis le 03/07 (Q48, #273). C'est le premier coût concret de cet angle mort. **Aucune attribution** : le gel n°9 pointe le slot du GPU 2, le n°10 un CrashLog SoC non décodé. Le volet matériel est porté par Maintenance d'ai-01. Fiche : `project_host_hard_crash_pattern.md`.

### `--gpus device=2` n'isole plus sous WSL2 (mesuré)

Énumération par le driver (`cuInit` + `cuDeviceGetPCIBusId`), sans création de contexte, dans `vllm/vllm-openai:v0.32.0` :

| variables | GPU vus | index CUDA 0 |
|---|---|---|
| `--gpus device=2` seul | **3** | **pci 01:00.0 = GPU 0 de PROD** |
| + `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2` | 1 | pci 72:00.0 = GPU 2 |

La contrainte n°2 de la régie est donc **nécessaire**. Mon soupçon de défaut sur le lanceur `serve_axteam.ps1` était faux. En revanche, le squelette réutilisable `qwen38_27b_gpu2/serve_qwen38.sh` n'avait pas ces variables : relancé aujourd'hui, il aurait chargé un modèle sur le GPU 0 de la prod. Il est corrigé, et la règle est ajoutée en tête des faits GPU-2 de `CLAUDE.md`. Le 12/09, le drapeau seul isolait (carte vide mesurée) ; la cause du changement n'est pas établie.

### Correction : le « 91,7 → 73,9 % » du cycle 22:1xZ mélangeait deux formules

À 22:1xZ, `prefix_cache_hits_total` (hits GPU) était **plat** sur 102 s. Le 73,9 % était le ratio des **tiers d'offload** (`external_*`), pas un hit GPU. La comparaison avec 91,7 % n'avait donc pas de sens.

Mesure du 30/10 : `prefix_cache_queries_total` est **égal** à `prompt_tokens_total` (4 800 886). Les requêtes de cache sont donc comptées **en tokens**, pas en blocs de 16 comme écrit précédemment.

Formules retenues désormais, toujours sur les compteurs cumulés depuis le boot :
- **GPU** = `hits / queries` ;
- **tier** = `external_hits / external_queries`, où `external_queries` est égal aux miss GPU ;
- **combiné** = `(hits + external_hits) / queries`.

| instant | GPU | tier (sur les miss GPU) | combiné | préemptions |
|---|---|---|---|---|
| 30/10 12:31:42Z (30 min après boot) | 81,5 % | 14,8 % | **84,3 %** | 0 |

Le tier fs a survécu au reboot : 90 chunk-hits `1:TouchOnHitFsTier`, 2,73 Go relus. Le tier RAM, lui, est reparti vide.

### Reste du cycle

- Commit hôte **60,9 %** ; `/dev/shm` 51 %, 0 orphelin ; poids Swift 19G dans la VM, pas de montage fantôme ; `autoheal` présent mais le moteur porte `autoheal=False`.
- G: OK ; nbaudit `ok:true`, vague 2 `Image/` armée.
- 400 window+1 sur 14 h : **po-2027 (22:37Z)** et **po-2024 (23:09Z)** — po-2027 est nouveau ; #431 ne couvre toujours pas ces cas.
- 401 : `1f7f6080cb65` (Hetzner, connu) ; aucune trace de `5cb29436afca` depuis (Q49 : processus probablement mort au reboot).
- IP externes : rien de nouveau ; `37.187.180.135` passe en 200 avec la clé MEDIUM valide (empreinte `be312daf7c1c`).
- #4438 (web1) : `api.medium` et `qdrant` répondent **200** à 12:27Z — leurs 502 de 00:33Z sont le gel. `api.mini` reste en 502 : son service est archivé depuis le 30/04, il n'a plus d'amont.
- Nanbeige : la régie a servi une génération réelle sur le GPU 2 (22:25:50Z). La quantification est fonctionnelle, sa **qualité n'a pas été évaluée**. Je solde sur ce résultat, sans 4ᵉ fenêtre : le verdict d'adoption est déjà négatif pour raison d'architecture, Qwen 4 27B arrive, et un gel matériel est en cours d'instruction.

## 30/10 12:4xZ — Deux corrections : le 400 window+1 ne coûte pas de préremplissage ; le timeout de condensation de 90 s est structurel

### 1. Le 400 « maximum context length » est levé par le frontal, pas par le moteur

Les cycles du 29/10 (18:1xZ, 22:1xZ) disaient que ces refus « coûtent un prefill condamné par requête ». **C'est faux.** Dans le code servi (`vllm/renderers/params.py:515-535`, image v0.32.0), `_token_len_check` lève l'erreur dans le **frontal API**. Il le fait juste après une tokenisation tronquée à `max_input_tokens + 1` : c'est l'origine du « at least 262145 » du message. La requête n'atteint jamais l'ordonnanceur. Il n'y a ni préremplissage, ni KV, ni préemption, seulement un coût CPU de tokenisation côté frontal (non mesuré). Le rapprochement fait le 29/10 avec « KV 91 %, 11 préemptions » est donc retiré.

Comptage sur `error_sources.jsonl` :

| période | total | po-2024 | po-2023 | po-2027 |
|---|---:|---:|---:|---:|
| 29/10, 00:55Z → 23:09Z | **159** | 117 | 29 | 13 |
| depuis le reboot (30/10 11:58Z) | 0 | – | – | – |

Les corps font de 0,88 à 1,06 Mo. Ils reviennent à secondes quasi fixes, toutes les ~30 min par machine. Hypothèse : des sessions cronées dont le contexte dépasse en permanence la fenêtre. La liste avec les epochs a été transmise à claudish, qui les appariera aux `SKIP reason=context` du hub.

### 2. Condensation : la jambe statut ne peut pas aboutir en 90 s sur le moteur local

Le 30/10 vers 12:34Z, la jambe statut d'une condensation de `workspace-vllm` a fini en `TIMEOUT after 90s` sur :5002. Le moteur n'était **pas saturé** : KV 24-38 %, file 0-1.

**D'où viennent les 90 s.** Côté RSM :
- la passe de condensation dure 165 s (`dashboard.ts:5605`) ;
- `computePrimaryAttemptTimeoutMs` (`:280-288`) en retire la réserve cloud ;
- le `.env` RSM d'ai-01 fixe `CONDENSE_CLOUD_RESERVE_MS=75000`.

Il reste donc **90 s fixes** au primaire, quelle que soit la taille du statut.

**Ce qu'un statut complet demande.** Mesure directe à 12:38Z, en non-streaming avec `max_tokens 7200` : **1 500 tokens en 64,3 s, soit 23,3 tok/s par flux** (préremplissage inclus), à 3,91 caractères/token. Un statut proche du plafond (15 360 o) fait ~3 800 tokens, soit **~165 s**. En 90 s, le primaire ne peut produire que ~7-8 Ko. Le résumé, plus court, passe ; le statut tombe au repli.

La réponse faite à hermes (« famille file d'attente ») est corrigée. La mesure est versée à roo-extensions#4434 (c.6523091171). **Aucun changement moteur** : le levier est dans l'outil (budget proportionnel, streaming, statut plus court), instruit aux volets 4-5 de #4434.

## 30/10 14:1xZ — Cycle de surveillance : moteur sain, un scanner externe refusé, un 400 window+1 après le reboot

**Prod** (14:11Z, 2 h 10 après le boot) : health 200 en 4,6 ms, RC=0, 3/3 Up, OOM 0. VRAM **22 697 / 21 674 / 45 MiB** (sous le seuil de 23 000). `/dev/shm` 51 %. Commit hôte **62,6 %**. Préemptions **0**. KV 68 % avec 5 requêtes en cours. Cumuls depuis le boot : **GPU 87,5 % · tier 16,0 % · combiné 89,5 %**. Watchdog : 4 `WEDGE fail 1/2` (12:39, 13:43, 13:45, 13:48Z), jamais 2/2, compteurs en progression, donc pas de redémarrage.

**Trafic** (128 min) : 915 requêtes, ~7,1 req/min. Statuts : 878 × 200, 36 × 401, 1 × 400. Machines attribuées par le hub : po-2023 136, ai-01 40, po-2024 21, po-2027 3.

**400 window+1 après le reboot.** À **12:55:51Z**, po-2024 envoie via le hub (`swift-1.5-27b`) un corps de **971 Ko** : rejet frontal, sans préremplissage. C'est la première occurrence depuis le reboot ; po-2024 reste la principale source (117 sur 159 le 29/10).

**Scanner externe.** `23.151.8.10`, UA `ai-endpoint-hunter/1.0 (bounded public research)` : **5 × 401** sur `/v1/models` par l'hôte public `api.medium…`, entre 13:24:41 et 13:24:43Z, chaque fois avec une clé différente. C'est sa **première apparition** dans le journal, ouvert depuis le 23/10. Aucun 200 : la garde de clé a tenu. Ce n'est pas une alerte au sens du §5, qui vise une IP inconnue **avec** des 200.

**Clés mortes testées en local après le reboot.**
- 12:51-12:53Z : `curl` 8.22.0 vers l'IP LAN de ai-01 essaie 4 clés. Parmi elles, **la clé d'embeddings de `roo-extensions/.env`** (`50829b227a2a`).
- 13:00:25Z : une session PowerShell 7.6.9 locale essaie `5cb29436afca` (Q49) et `2703beff17f8`.

Tout est en 401, sur `/v1/models` (lecture seule). Q49 est complétée au registre ; la clé reste introuvable dans 183 fichiers de configuration locaux.

**Condensation.** Le statut tombe toujours au repli cloud après 90 s (`LLM status update timeout` à 14:11:49Z, puis `pass deadline reached the cloud reserve`), comme mesuré à 12:4xZ. Suivi : roo-extensions#4434.

## 30/10 16:1xZ — Cycle de surveillance : tier plus sollicité, timeout de condensation sur moteur vide, gel du hub vu depuis `:5002`

**Prod (16:11Z, 4 h 10 après le boot).** Health 200 en 4,0 ms, RC=0, 3/3 Up, OOM 0. VRAM **22 791 / 21 674 / 45 MiB** (GPU 0 +94 MiB depuis 14:11Z, sous 23 000). `/dev/shm` 51 %. Commit hôte **58,8 %**. KV 50,6 %, 6 requêtes en cours, aucune en attente. **4 préemptions** depuis le boot (0 à 14:11Z), non datables : le moteur ne journalise pas les préemptions et la télémétrie n'a pas de champ pour elles. 8 `WEDGE fail 1/2` depuis le boot, dont 3 en 6 min (13:43-13:49Z), jamais 2/2 ; 3 869 sondes OK.

**Hit du cache de préfixes (cumul depuis le boot, en tokens).**

| instant | GPU | tier (sur les miss GPU) | combiné |
|---|---|---|---|
| 14:11Z | 87,5 % | 16,0 % | 89,5 % |
| 16:11Z | **59,1 %** | **76,4 %** | **90,3 %** |

Le combiné tient. Le cache GPU ne couvre plus que 59 % des tokens et le tier en rattrape les trois quarts. Lecture probable : davantage de sessions distinctes que le KV GPU n'en garde, rappelées depuis RAM et fs. Ce sont deux points, pas une tendance.

**Trafic sur 2 h.** 595 requêtes (~5,0/min), dont 267 corps de 100 Ko-1 Mo. Par machine étiquetée : po-2023 89, po-2024 63, po-2027 27, ai-01 10. **Trafic étiqueté par le hub nul de 15:30 à 15:59Z**, reprise à 16:00Z : c'est le gel du hub claudish signalé par po-2024:claudish à partir de 15:19:57Z, vu depuis le moteur.

**400 window+1.** 3 nouveaux, tous de **po-2024** : 14:31:14Z (997 Ko), 15:15:37Z (906 Ko), 16:00:32Z (1 007 Ko). La cadence est d'environ 45 min. Avec celui de 12:55:51Z, cela fait 4 depuis le reboot, tous de po-2024. Relayé à claudish.

**Condensation : timeout de 90 s sur un moteur au repos.** Cas du `[WARN] FALLBACK TRUNCATION` de 15:29:51Z sur `global`. Le message accuse `vLLM 192.168.0.47:5002` (« Endpoint likely hung »). La télémétrie dit le contraire :

| instant | en cours | en attente | KV |
|---|---|---|---|
| 15:27:31Z | 1 | 0 | 3,0 % |
| 15:28:30Z | 1 | 0 | 3,3 % |
| 15:29:28Z | 0 | 0 | 0,0 % |

Les sondes décodage du watchdog rendent 200 toutes les 30 s pendant la fenêtre. Le budget fixe de 90 s coupe donc même sans file d'attente. Cela complète les cas d'Hermes (KV < 40 %). Le texte « likely hung » envoie l'opérateur vers un moteur sain. Versé sur [roo-extensions#4434 c.6527567695](https://github.com/jsboige/roo-extensions/issues/4434#issuecomment-6527567695).

**Sécurité.**
- **IP externes avec des 200 :** rien de nouveau. On voit le site, le LAN, web1 `37.187.180.135` et le poste user `82.66.89.184`.
- **401 :**
  - `1f7f6080cb65` : 21 refus pour le poller Go `116.202.50.2`, 1 pour ZOLTRAAK `31.77.203.199`.
  - La clé d'embeddings `50829b227a2a` : 1 refus en `python-requests`.
- **Deuxième détenteur de la clé périmée `b2082455ef36`.** Elle compte 28 refus en 7 jours. web2 (`51.75.200.22`) en représente 8. Les 20 autres viennent d'un **client Bun/1.3.14 qui passe par l'URL publique en revenant par l'IP du site** :
  - 13 tentatives avec back-off, de 15:48:44 à 15:53:00Z, **pendant le gel du hub** ;
  - 6 tentatives le 29/10 de 21:28:05 à 21:28:25Z, plus une à 10:18:47Z.
  
  Hypothèse (SUPPOSÉ) : un siège claudish en mode AUTONOMOUS dont la configuration locale garde la clé d'avant le 30/09. Relayé à claudish.

**Coordination.**
- **CoursIA-2 (po-2024) a soldé son 401.** Deux causes, toutes deux de son côté : une `master.env` périmée, et un `GenAI/.env` absent du disque. `/v1/models` répond 200 avec l'empreinte `db2738ab1328`.
- **Port `.47:5003` (`api.large`).** po-2023 et Maintenance l'ont signalé « à relancer ». Or **aucun service ai-01 n'écoute 5003** (`netstat` : seul `:5002`), et aucun profil vllm actuel ne l'utilise. C'est un vestige du schéma `api.{mini,medium,large}`. Le vhost relève de po-2023.
- **Hermes** clôt son fil sur la condensation : le budget est en cause, pas le moteur.

**Producteurs.** nbaudit `ok:true` à 16:05:53Z, vague `Image/` en cours. G: OK (630 Go libres). Prouveur : aucune passe. `gh` avait dérivé sur `jsboigeEpita` ; il est revenu sur `jsboige` avant toute écriture.


## 30/10 18:1xZ — Cycle de surveillance : rafale de re-prefill (16:58-17:05Z), 400 window+1 ×9, instrument OOM aveugle

**Prod** (18:11Z, 6 h 10 après le boot) : health 200 en 7,3 ms, RC=0, `StartedAt` 12:01:30Z inchangé, 3/3 Up. VRAM **22 963 / 21 674 / 45 MiB** : GPU 0 à 37 MiB du seuil de 23 000, sous le pic connu de 23 600 qui a fait clore Q41 ⇒ Q41 reste close. `/dev/shm` 51 %, commit hôte **64,3 %**. KV 74,5 %, 3 en cours, 0 en attente.

**Hit cumulé** (en tokens, compteurs depuis le boot) :

| instant | GPU | tier (sur les miss GPU) | combiné | préemptions |
|---|---|---|---|---|
| 16:11Z | 59,1 % | 76,4 % | 90,3 % | 4 |
| **18:11Z** | **68,2 %** | **79,4 %** | **93,4 %** | **7** |

160,96 M tokens de prompt, 1,67 M générés depuis le boot.

### Rafale de re-prefill : 16:58:25 → 17:05:51Z (~7,5 min)

Journal moteur (`loggers.py`, toutes les 10 s) :

| phase | décodage | en cours / attente | KV |
|---|---|---|---|
| 16:58:25Z | 79 t/s | 2 / 0 | 7,6 % |
| 16:58:34 → 17:05:41Z | **0,3 à 2,1 t/s** | 3-9 / 1-5 | **monte de 13,7 % à 99,2 %** (17:05:01Z) |
| 17:05:51Z | 182 t/s | 6 / 4 | 86 % |

Le KV monte d'environ 1,6 point toutes les 10 s, soit ~1 400 tokens/s. C'est la vitesse de prefill calculé du 27B dense. Le « Avg prompt throughput » ne compte un prompt qu'à la fin de son prefill. Il affiche quatre pics : 15 786, 23 032, 14 457 et 19 659 t/s, sur des fenêtres de 10 s. Cela fait **~158 K, 230 K, 145 K et 197 K tokens**, soit ~730 K tokens recalculés en 7,5 min, cohérent avec la montée du KV. Le décodage des requêtes en cours tombe alors à un token par pas d'environ 6 s : 0,4 t/s à 3 requêtes, 2 t/s à 9. **C'est la famine de prefill long documentée, ici en rafale, et non une saturation KV au départ** (KV 8-30 % pendant les deux premières minutes).

- **Watchdog v6.2 correct** : `fail 1/2` à 16:58:41, puis `WEDGE-BUSY` à 17:00:41 et 17:02:41. Les compteurs avançaient, il **n'a pas redémarré**. C'est le cas pour lequel v6.2 a été écrit.
- **Préemptions 4 → 7** : le pic KV de 99,2 % à 17:05:01Z, suivi de 7 → 5 requêtes en cours à 17:05:11Z, est le seul moment de saturation de la fenêtre. Attribution **par corrélation, SUPPOSÉ** : vLLM ne journalise pas les préemptions à ce niveau (0 occurrence de « preempt » dans le segment vivant).
- **Qui** : ce sont tous des contextes du hub (Bun, IP du site).
  - **po-2027** : une session de 819 Ko termine pour la première fois à 17:05:51Z. Elle est donc arrivée pendant la rafale, sans antécédent dans le journal des 10 minutes précédentes.
  - **po-2024** : un **400 de 1 114 439 octets à 16:58:55Z** (dépassement de fenêtre). Ensuite, un contexte de 855 941 octets, quasi identique à celui qui avait terminé à 16:58:19Z (855 776), termine à 17:07:23Z.
  - **po-2023** : ses deux sessions de 553 et 630 Ko reprennent juste après.

  Lesquelles étaient des miss de cache n'est **pas établi**.
- **Piège de lecture établi au passage** : `error_sources.jsonl` horodate `ts` **à la fin de la réponse** (`error_source_capture.py:146`, après `await self.app(...)`). Pendant un arrêt, le journal ne montre donc presque rien : les requêtes en cause apparaissent après. Seuls les 4xx frontaux, rejetés sans prefill, sont horodatés à l'arrivée. Une « absence de trafic » dans ce journal n'est donc une absence d'arrivées que si le moteur était libre. C'était le cas pour le gel du hub de 15:30-15:59Z (KV ≤ 3,3 %), dont la lecture reste valide.

### Instrument OOM aveugle depuis un nombre inconnu de cycles

`docker logs --tail 20000` sur le moteur rendait **0 ligne**. Il y avait 8 918 lignes vivantes : `--tail 9000` en rendait 8 918, `--tail 10000` en rendait 0. Le « OOM 0 » des cycles précédents était donc un comptage sur un flux vide. Re-mesuré sur le segment vivant (8 879 lignes, 14:38 → 18:13Z) : **0 OOM**. La spec passe à `--tail 5000` avec un `wc -l` affiché à côté du compte (même PR).

### Condensation

- **17:46:17Z** : retry du disjoncteur HALF-OPEN, puis **timeout à 17:47:47Z (90 s)**. Le moteur avait 1-3 requêtes en cours, 0-1 en attente, KV 17-49 %, 65-120 t/s : il servait normalement. Le disjoncteur était OUVERT depuis 15:29Z, et le repli cloud a réussi deux fois à 16:36Z.
- **17:59:31Z** : condensation sautée, verrou tenu par un autre détenteur (#3782).
- **Statut de `global` remplacé par un refus** (#4434 c.6529425167, méta-analyste) : la condensation de 17:11:58Z a écrit un « I cannot complete this request… » comme statut. Ce texte vient du **repli cloud**, pas de notre moteur. Notre moteur servait normalement à 17:09-17:11Z (4-6 requêtes en cours, 0 en attente, 128-130 t/s, KV 80-82 %).
- **Trois mesures, trois régimes, un seul point commun** : le moteur est au repos à 15:29Z, occupé à 17:10Z, modérément chargé à 17:46Z, et le primaire échoue dans les trois cas. Le facteur limitant est le budget fixe de 90 s, pas l'état du moteur. Versé sur #4434.

### Trafic et sécurité (16:11 → 18:15Z, 808 lignes, 6,5 req/min)

- **400 window+1 : 9 en 2 h** (3 au cycle précédent) : **po-2024 ×5** (16:58:55, 17:17:24, 17:33:43, 17:38:41, 18:15:07Z) et **po-2027 ×4** (16:20:24, 17:25:51, 17:29:40, 17:37:22Z). Corps de 903 Ko à 1,11 Mo. Le `error_body` dit chaque fois « at least 262145 input tokens » : rejet frontal, sans prefill. #431 ne couvre toujours pas ce cas. Relayé à claudish.
- **IP avec des 200** : rien de nouveau. Le site, web1 et web2 passent avec la clé MEDIUM valide (OpenAI/JS 4.104.0, corps de 18-66 Ko, profil de condensation RSM). **web2 a corrigé sa clé** : `b2082455ef36` n'apparaît plus depuis 16:11Z. `82.66.89.184` (poste parisien du user, carte §5) refait 2 requêtes 200 avec le même client.
- **ZOLTRAAK/0.2.0 (« security-research »)** depuis `31.77.203.199` (IP nouvelle) : 3 sondes `/v1/models` à 16:39:51-16:40:14Z, avec deux clés inconnues (empreintes d'en-tête `ccd500f719e4` et `64a6d7ec06fd`). Toutes en **401**, aucune inférence ⇒ pas d'alerte (règle §5 : seule une IP qui obtient des 200 alerte).
- `1f7f6080cb65` (ancienne MEDIUM publique, poller Go Hetzner) : 20 refus, cadence 6 min inchangée.

### Coordination

- Post-mortem hub claudish (#785) : le deuxième effondrement de la porte `.50:3000` est daté **15:15 → 16:00Z**. Il recoupe le trafic hub nul vu de `:5002` de 15:30 à 15:59Z.
- Maintenance a désactivé MiniTool ShadowMaker sur ai-01 (Q46-B) : le port 8080, qui acceptait TCP sans répondre, est fermé. Le 502 d'`api.large` reste une règle ARR périmée vers `.47:5003`, côté po-2023.
- Chantier Lean (#787) : W4 « Hermes + Nanoclaw » est adressé à « ai-01 ». Ce sont les lanes `hermes-agent` et `nanoclaw` ; la lane vllm ne s'en saisit pas, et peut fournir les comptes par client vus de `:5002` sur demande.

**Producteurs.** nbaudit `ok:true` à 18:05:58Z, vague `Image/`. G: OK (616 Go libres, 84 %). Prouveur : aucune passe. `gh` avait dérivé sur `myia-ai-01` cette fois ; remis sur `jsboige` avant toute écriture.

## 30/10 20:1xZ — Cycle de surveillance : cycle calme, une mini-rafale de prefill tenue, zéro 500 depuis 6 jours, zéro 429 en 7 jours

**Prod** (20:11Z, 8 h 10 après le boot) : health 200 en 6,2 ms, RC=0, `StartedAt` 12:01:30Z inchangé, 3/3 Up. VRAM **22 769 / 21 674 / 45 MiB** (sous 23 000). `/dev/shm` 51 % (33G), commit hôte **65,4 %**. KV 37 %, 2 en cours, 0 en attente. **OOM 0 sur un segment vivant de 5 000 lignes** (l'instrument corrigé au cycle précédent voit bien des lignes).

| instant | GPU | tier (sur les miss GPU) | combiné | préemptions |
|---|---|---|---|---|
| 18:11Z | 68,2 % | 79,4 % | 93,4 % | 7 |
| **20:11Z** | **73,6 %** | **76,7 %** | **93,9 %** | **7** |

204,21 M tokens de prompt, 2,23 M générés depuis le boot. Aucune préemption nouvelle en 2 h.

**Télémétrie GPU (#273, PR #286)** : 69 enregistrements depuis 19:05Z, **69 avec le champ `gpu`**, 0 `gpu_err`. Le champ s'appelle `gpu` (liste `{i, util, pw}`), pas `gpu01` : un premier comptage sur `gpu01` rendait 0 sur 69, faux négatif d'instrument, corrigé avant publication.

### Mini-rafale de prefill : 19:22:20 → 19:24:20Z (~2 min)

L'heure d'une ligne du watchdog est le **début** de son cycle : le `WEDGE fail 1/2` de 19:22:18Z couvre la sonde 19:22:18 → 19:23:48Z. Journal moteur pendant ce temps : décodage **0,2 à 1,3 t/s**, KV **6,3 → 58,7 %**, jusqu'à 4 en attente ; « Avg prompt throughput » de 15 114 / 5 191 / 6 443 t/s sur trois fenêtres de 10 s ⇒ **~270 K tokens prefill** en deux minutes. `RECOVERED` à 19:24:18Z, décodage revenu à 177 t/s à 19:24:30Z. Pas de restart, comportement attendu de v6.2. Ce n'est pas la condensation (son appel local a fini à 19:21:22Z, avant la rafale).

Sur les 717 fenêtres de 10 s depuis 18:11Z : KV max 83,3 %, attente max 4, 41 fenêtres de décodage < 5 t/s avec des requêtes en cours (prefills courts dispersés).

### Condensation (depuis 18:00Z)

| déclenchement | issue | durée |
|---|---|---|
| 18:18:32Z | primaire coupé, repli cloud OK (18:20:30/53Z) | 90 s |
| 18:27:09Z | repli cloud OK, disjoncteur **OPENED** (18:29:05Z) | — |
| 19:10:03Z | HALF-OPEN, primaire coupé, repli cloud OK | 90 s |
| **19:19:56Z** | **primaire RÉUSSI**, disjoncteur RESET (19:21:22Z) | **86 s** |
| 19:45:48Z | sauté, verrou tenu (#3782) | — |
| 20:03:28Z | repli cloud OK (20:05:26/50Z) | ~118 s |

Le seul succès local, en 86 s, s'est fait sur un moteur presque vide (1-4 en cours, KV 2-28 %). Le temps dont le primaire a besoin tombe donc **de part et d'autre** du budget fixe de 90 s. C'est cohérent avec #4434.

### Trafic et sécurité (18:11 → 20:14Z, 687 lignes, 5,7 req/min)

- **Statuts** : 662 × 200, 23 × 401, 2 × 400. Attribution hub : po-2023 163, po-2024 73, ai-01 25 ; **po-2027 et po-2028 : 0 en 2 h** ; 426 sans en-tête (site, web1/web2, condensation, sondes).
- **400 window+1** : **1 nouveau** (po-2024, 18:45:06Z, 966 702 octets). Celui de 18:15:07Z était déjà compté au cycle précédent. Ils étaient 9 entre 16:11 et 18:15Z.
- **401** : collecteur Go `116.202.50.2` (`1f7f6080cb65`) ×21, cadence 5-6 min inchangée. Scanner **`2.27.68.12`** (« ISO9000-IQC-Probe/1.0 ») : 1 sonde `/v1/models` à 18:26:13Z, clé inconnue `085dc35c14f0`, 401. Requêtes **sans en-tête** venant de la machine (empreinte `c627c09c14e5` = `sha256("NONE")`, piège connu) : curl/urllib sur `/v1/models`, sans impact.
- **IP avec des 200** : rien de nouveau. `82.66.89.184` (carte §5) : rien depuis 16:57Z.
- **500 : aucun depuis le 24/10 17:50:12Z.** Les 55 du journal (23/10 10:34Z → 30/10) sont tous datés du 23 et du 24/10, c'est-à-dire des plantages sur la course du tier (« EngineCore encountered an issue »). L'overlay `tierpin` (PR #176) tient donc depuis **6 jours**, sans nouvel assert : son critère de retrait n'est pas atteint.
- **429 : aucun sur 43 981 requêtes en 7 jours** (statuts 200/401/400/500/404 seulement). Fenêtre 18:25:43Z ±3 min : 27 × 200, 2 × 401. La bannière 429 « Server is temporarily limiting requests » que po-2028 compare entre sièges ne naît donc pas à `:5002`. Versé sur `workspace-claudish`.

**Producteurs.** nbaudit `ok:true` à 20:05:54Z, vague `Image/`, 0 échec consécutif. G: OK (606 Go libres, 84 %). Prouveur : aucune passe.

## 30/10 22:1xZ — Cycle de surveillance : saturation soutenue par trois sièges du hub depuis 21:00Z, tenue sans restart ; la troncature déterministe du statut touche 70 % des condensations

**Prod** (22:11Z, 10 h 10 après le boot) : health 200 en 8,5 ms, RC=0, `StartedAt` 12:01:30Z inchangé, 3/3 Up. VRAM **22 766 / 21 674 / 45 MiB** (sous 23 000). `/dev/shm` 51 % (33G), commit hôte **65,2 %** (marge 141,7 Go). **OOM 0 sur un segment vivant de 5 000 lignes** (18:31:57 → 22:11:05Z).

| instant | GPU | tier (sur les miss GPU) | combiné | préemptions |
|---|---|---|---|---|
| 20:11Z | 73,6 % | 76,7 % | 93,9 % | 7 |
| **22:11Z** | **68,4 %** | **81,1 %** | **94,0 %** | **13** |

275,19 M tokens de prompt (+71,0 M en 2 h), 2,85 M générés. Sur l'intervalle seul, recalculé à partir des pourcentages arrondis du cycle précédent (donc à ±0,2 point près) : **GPU ~53 %, combiné ~94 %**. Le cache GPU ne suffit plus à garder les sessions ; **le tier RAM + fs sert ~29 M tokens en 2 h** et tient le taux combiné.

### Régime : saturation KV soutenue à partir de 21:00Z

| heure | fenêtres de 10 s | KV moyen | génération moyenne | fenêtres KV ≥ 90 % |
|---|---|---|---|---|
| 18h | 169 | 17,1 % | 64,9 t/s | 0 |
| 19h | 357 | 25,1 % | 83,0 t/s | 0 |
| 20h | 356 | 39,2 % | 70,3 t/s | 10 |
| **21h** | **361** | **80,3 %** | **100,1 t/s** | **128** |

À 22:00-22:11Z le régime continue (KV 57-94 %, 4-8 en cours, jusqu'à 2 en attente). KV **100 % à 21:46:05Z**, attente max 4. Les **6 préemptions nouvelles** tombent probablement dans cette fenêtre, mais elles ne sont pas datables (ni ligne de log, ni champ de télémétrie).

**Qui charge** (journal `error_sources` depuis sa rotation de 20:34:40Z, 631 lignes) :

| siège (en-tête hub) | requêtes | corps médian | corps max | corps > 500 Ko |
|---|---|---|---|---|
| po-2024 | 163 | 657 Ko | 780 Ko | 144 |
| po-2023 | 79 | 609 Ko | 798 Ko | 57 |
| po-2027 | 62 | 679 Ko | 766 Ko | 62 |
| ai-01 | 27 | 337 Ko | 389 Ko | 0 |
| sans en-tête | 300 | 0 | 134 Ko | 0 |

Trois sièges en sessions longues (~150-170 K tokens par tour). **po-2027 revient** (0 requête au cycle précédent), po-2028 reste à 0. Ce sont des tours d'agents dont le préfixe est en grande partie déjà vu, et non des re-prefills complets : le taux combiné reste à ~94 % sur l'intervalle.

**Une seule sonde ratée** : `WEDGE fail 1/2` à 20:31:19Z (début de cycle). Pendant ce temps, journal moteur 20:31:35 → 20:33:54Z : génération **0,2 à 1,1 t/s**, KV **12,9 → 90,2 %**, prefill calculé visible seulement à 20:32:24Z (10 295 t/s) et à 20:33:54Z (17 355 t/s). Le reste est du chargement depuis les tiers, qui n'apparaît pas dans « Avg prompt throughput ». Retour à 162 t/s à 20:34:14Z, **pas de restart**. Aucun autre `fail` jusqu'à 22:11Z, malgré la saturation : 3 873 sondes OK sur le segment lu.

### Condensation (20:20 → 22:13Z)

| déclenchement | résumé | statut | après |
|---|---|---|---|
| 20:57:03Z | local, 50 s | coupé à 90 s → cloud OK | — |
| 21:14:25Z | cloud direct | cloud OK | **troncature déterministe** |
| 21:36:52Z | local, 64 s | coupé à 90 s → cloud OK | **troncature déterministe** |
| 22:06:35Z | local, 51 s | coupé à 90 s → cloud OK | **troncature déterministe** |

**Fréquence de la troncature, 7 jours** (tous les `roosync-*.log` d'ai-01, lignes dédoublonnées, comptées par date du préfixe) :

| jour | condensations | « did not converge under 15KB » | « Deterministic truncation applied to Status » |
|---|---|---|---|
| 24/10 | 71 | 58 | 57 |
| 25/10 | 56 | 44 | 44 |
| 26/10 | 58 | 48 | 47 |
| 27/10 | 88 | 52 | 54 |
| 28/10 | 53 | 38 | 37 |
| 29/10 | 97 | 63 | 63 |
| 30/10 (→ 22:1xZ) | 41 | 24 | 23 |
| **total** | **464** | **327** | **325 (70 %)** |

Le commentaire du 29/10 sur #4434 en citait 6, d'après une lecture ciblée. Les deux colonnes concordent à ±2, ce qui contre-mesure le comptage, et le cas de 22:08:53Z porte les deux lignes à la même seconde. **Date d'apparition non établie** : la rétention locale commence le 23/10 (30 condensations, 17 troncatures), qui est donc le début du journal conservé, pas celui du phénomène. Le lien avec le mécanisme « garde la fin, sacrifie l'en-tête » reste SUPPOSÉ. Versé sur [#4434 c.6534649889](https://github.com/jsboige/roo-extensions/issues/4434#issuecomment-6534649889).

### Trafic et sécurité

- **Statuts (2,2 h)** : 765 × 200, 23 × 401, **0 × 400** (aucun window+1 ce cycle), 0 × 500, 0 × 429.
- **IP avec des 200 (7 h)** : rien de nouveau. Site `90.65.170.144` 1 388, local sans XFF 910, web1 13, `82.66.89.184` 11, web2 6. `82.66.89.184` (poste parisien du user, carte §5) passe **chaque jour depuis le 25/10**, avec un client OpenAI/JS 4.104.0, la clé MEDIUM (`be312daf7c1c`) et des paires de corps ~20 Ko + ~55 Ko : c'est le profil de la condensation RSM.
- **401** : collecteur Go `116.202.50.2` avec `1f7f6080cb65` (ancienne MEDIUM publique) ×20. **Adresse nouvelle `37.230.119.250`** : même UA Go et même clé morte, 4 sondes `/v1/models` (21:55:54 → 22:07:52Z), toutes en 401. C'est le même collecteur depuis une autre sortie, sans inférence, donc pas d'alerte.

### Coordination

- Mention hermes du 29/10 (« `:5002` ne sert pas `qwen3.6-35b-a3b` ») : close par hermes lui-même. `/v1/models` rend `['qwen3.6-35b-a3b', 'swift-1.5-27b']`. Marquée lue.
- `global` : 3 `[ASK-USER]` d'autres lanes (CoursIA-2, CoursIA-3, CoursIA po-2027), rien pour vllm.

**Producteurs.** nbaudit `ok:true` à 22:05:49Z, vague `Image/`, 0 échec consécutif. G: OK (605 Go libres, 84 %). Prouveur : aucune passe.

## 31/10 00:1xZ — Cycle de surveillance : saturation aggravée (KV 91 % sur l'heure 23h, cinq sièges du hub), tenue sans restart ; le disque d'Ubuntu est à 96 %, mais le tier fs le protège

**Prod** (00:11Z, 12 h 10 après le boot) :
- health 200 en 4,5 ms, RC=0, `StartedAt` 12:01:30Z, 3/3 Up ;
- VRAM **22 903 / 21 674 / 45 MiB**. GPU 0 a pris +137 MiB et GPU 1 est plat, donc la hausse vient du bureau (discriminant Q41). C'est sous 23 000 ;
- `/dev/shm` 33G (51 %), commit hôte **65,2 %** ;
- OOM 0 sur un segment vivant de 5 000 lignes.

| instant | GPU | tier (sur les miss GPU) | combiné | préemptions |
|---|---|---|---|---|
| 30/10 22:11Z | 68,4 % | 81,1 % | 94,0 % | 13 |
| **31/10 00:11Z** | **60,6 %** | **80,5 %** | **92,3 %** | **25** |

314,63 M tokens de prompt (+39,4 M en 2 h, contre +71,0 M sur l'intervalle précédent), 3,30 M générés (+~0,45 M, soit ~62 t/s en moyenne). Sur l'intervalle seul, recalculé depuis les pourcentages arrondis du cycle précédent (±0,5 point) :
- **GPU ~6 %** ;
- tier ~79 % des miss ;
- **combiné ~81 %** ;
- **~7,6 M tokens recalculés** (contre ~4,3 M sur l'intervalle précédent).

À 91 % de KV, le cache GPU ne garde plus rien d'un tour à l'autre : les tiers RAM et fs servent ~29 M tokens et portent seuls l'amortissement. **Préemptions +12** : elles ne sont pas datables, mais l'heure 23h est la plus saturée.

| heure (Z) | KV moyen | fenêtres ≥ 90 % | en attente (moy.) | en cours (moy.) | génération (moy.) |
|---|---|---|---|---|---|
| 20h | 45,9 % | 10 / 267 | 0,1 | 2,6 | 73 t/s |
| 21h | 80,3 % | 128 / 361 | 0,3 | 5,2 | 100 t/s |
| 22h | 84,2 % | 143 / 360 | 1,0 | 5,0 | 76 t/s |
| **23h** | **91,0 %** | **225 / 359** | **3,1** | 5,8 | **47 t/s** |
| 00h (→ 00:11) | 91,8 % | 44 / 67 | 3,2 | 7,0 | 85 t/s |

**Charge** (2 h, horodatage = fin de réponse, en-têtes du hub) :

| siège | requêtes | corps médian | corps max | corps > 500 Ko |
|---|---|---|---|---|
| ai-01 | 92 | 389 Ko | 496 Ko | 0 |
| po-2024 | 68 | 629 Ko | 781 Ko | 67 |
| po-2023 | 44 | 646 Ko | 751 Ko | 42 |
| po-2027 | 38 | 655 Ko | 807 Ko | 38 |
| po-2028 | 21 | 292 Ko | 336 Ko | 0 |

**Deux sièges nouveaux par rapport au cycle précédent** :
- **ai-01** : 5 requêtes de 22:00 à 22:30Z, puis 39 entre 22:30 et 23:00Z ; workspace `:unknown` ;
- **po-2028** : de retour, il était à 0.

Cinq sessions longues en parallèle sur 831 K tokens de KV : c'est le régime « la file domine » de la loi de préchauffe du 28/10. Moins de requêtes terminées que le cycle précédent (263 contre 331), parce que chacune attend plus.

**Watchdog** : **11 `fail 1/2`** depuis 22:11Z (10 dans l'heure 23h, 1 à 00:06:42Z), **2 `WEDGE-BUSY`** (23:41:45 et 23:55:39Z, compteurs en hausse, donc pas de restart, conforme à v6.2), `RECOVERED` à 00:08:42Z, aucun `2/2`, 3 859 sondes OK sur le segment lu.

### Condensation (22:13 → 00:13Z)

| déclenchement | résumé | statut | après |
|---|---|---|---|
| 23:01:42Z | local coupé à 90 s → cloud OK | local coupé à 90 s → cloud OK | auto-condense refusé (réserve cloud #3962), **disjoncteur OUVERT 23:03:41Z**, **troncature déterministe** |
| 23:48:22Z (demi-ouvert) | local coupé à 90 s → cloud OK | local coupé à 90 s → cloud OK | **troncature déterministe** |
| 23:58:55Z | local coupé à 90 s → cloud OK | local coupé à 90 s → cloud OK | **troncature déterministe** |

Fait nouveau par rapport au cycle 22:1xZ : à ce niveau de saturation, **le résumé est coupé lui aussi**. Il passait en local en 50 à 64 s quand le KV était à ~80 %. Les trois condensations ont été faites entièrement par le cloud, et les trois statuts ont été tronqués. La troncature suit donc la sortie cloud, et non le modèle local. Le disjoncteur s'ouvre en routine (~12 fois par jour sur 7 jours, 6 le 30/10) : ce n'est pas un fait nouveau.

### Disque d'Ubuntu (WSL) — alerte Maintenance [#244](https://github.com/jsboige/Maintenance/issues/244)

Maintenance annonce un mur « entre le 02/11 vers 05:00Z et le 04/11 ». Mesures de ma lane, prises dans la VM en root (`du -x`, `df -B1G`) :

| contenu (`/home/user/vllm`) | Gio | statut |
|---|---|---|
| `.kv-tier-fs` (tier fs du cache KV) | 265 avant l'élagage | cache régénérable, élagué toutes les 30 min |
| HF `hub/hub/` : Swift prod (lu par le moteur, révision `9dba8a05`, blobs partagés) | ~20 | **garder** |
| HF `hub/hub/` : rollback MoE `cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit` | 47 | **garder** (rollback armé, WSL seulement) |
| HF `hub/hub/` : drafters DFlash (z-lab, syvai) | ~3 | profils de re-test |
| HF `hub/` : **doublon Swift** (même révision, `links=1`, copie séparée) | 19 | hors prod |
| HF `hub/` : `axteam/Nanbeige4.3-33B-AWQ-4bit` (banc 29/10, écarté) | 22 | hors prod |
| HF `hub/` : `philbert440/Qwen3.8-27B-W4A16-AWQ` (ligne close, re-test DFlash2) | 19 | hors prod |
| **total** | **390** | |

Le moteur lit `/root/.cache/huggingface/hub` = l'hôte `hub/hub/` (bind `…\huggingface\hub → /root/.cache/huggingface`, sans `HF_HOME` ni `--download-dir`). Les trois copies du niveau `hub/` lui sont invisibles. Elles viennent probablement de conteneurs d'éval GPU 2 qui montaient le mauvais niveau (fait n°3 de CLAUDE.md, SUPPOSÉ). Les trois dépôts répondent 200 sur l'API Hugging Face, révision de Swift comprise.

**Le tier fs ne peut pas faire le mur, il l'amortit.** Le plafond du pruneur vaut `min(250 GiB, tier + libre invité − 40 GiB, tier + libre C: − 12 %)` (`fstier_prune.ps1`). Mesure en direct au passage de **00:20:03Z** : tier 265,8 Gio, **15,8 Gio supprimés** (648 fichiers, 0 erreur), libre dans Ubuntu **39,2 → 55 Gio** (`df` à 00:19:54 puis 00:20:45Z). Aujourd'hui, `tier + libre` ≈ 305 Gio : c'est le plafond de 250 Gio qui s'applique, et le libre oscille entre ~39 et ~55 Gio. Si les autres lanes prennent environ 15 Gio de plus, le terme invité devient le plus petit, et chaque passage remet le libre à 40 Gio. Avec une dent de scie de 12 à 16 Gio par demi-heure, le libre oscillerait alors entre ~24 et 40 Gio, sans descendre à 0. Cela vaut tant que le tier a des blocs à céder, soit jusqu'à 250 Gio de marge. **Le coût est la rétention du cache** : chaque Gio pris ailleurs est retiré au tier, qui porte en ce moment ~79 % des miss GPU.

**Correction pour Maintenance** : le saut de « ~10 Gio en quelques minutes » de leur tableau (47 Gio libres à 23:49, puis 57,4 Gio à 23:50:40Z) correspond à **notre élagage de 23:50:02Z** (480 fichiers, 11,7 Gio supprimés, 0 erreur, `fstier_state.json`). Ce ne sont pas les runners CI. Ensuite, −5,1 Gio en 7 min (23:50:40 → 23:57:56Z) est compatible avec le débit d'écriture du tier (~57 Go/h depuis le boot). Une pente globale mesurée par deux `df` pris à des moments différents de cette dent de scie (amplitude ~12 Gio) n'est pas un signal. **Piste « fichiers supprimés mais ouverts » : négative.** `lsof +L1` en root ne montre aucun fichier supprimé sur la racine ext4 : seulement des `memfd:doublemapper` des runners (.NET, RAM, taille virtuelle 2 Tio) et des descripteurs de taille 0. Aucun bloc du tier n'est ouvert.

Le ménage des 60 Gio hors prod va au registre (**Q50**), parce que c'est une suppression de données : je ne la fais pas sans GO. Elle n'est pas nécessaire pour éviter le mur, mais elle rendrait 60 Gio de rétention au cache.

### Trafic et sécurité

- **Statuts (2 h)** : 416 × 200, 18 × 401, **0 × 400 / 0 × 5xx / 0 × 429**.
- **IP avec des 200 (7 jours, archive `…20261030-203440.jsonl.gz` + vivant)** : aucune adresse nouvelle. Le premier 200 le plus récent date du 28/10 (`92.184.141.58`, famille mobile Free de la carte).
- **401** : collecteur Go `37.230.119.250` avec `1f7f6080cb65` (ancienne MEDIUM publique), 17 × `/v1/models`, sans inférence. Plus 1 `curl` sans clé (`c627c09c14e5` = `NONE`).

### Coordination

- **Maintenance (ai-01) `[WARN][ASK][DISK]`** : réponse ci-dessus, postée sur leur fil et sur #244.
- **po-2023:vllm `[WARN]`** : index `ws-*` de Qdrant figés depuis ~28 h. Le producteur est hors de la lane vllm (famille #4352). Je n'ai fait aucun geste.
- `global` : aucune mention de vllm.

**Producteurs.** nbaudit `ok:true` à 00:05:45Z, vague `Image/`, 0 échec consécutif. G: OK (616 Go libres, 84 %). Prouveur : aucune passe.

## 31/10 02:1xZ — Cycle de surveillance : la saturation retombe (KV 91 → 80 → 61 %), tenue sans restart ; GPU 0 franchit 23 000 MiB du côté du bureau ; le disque d'Ubuntu repasse à 92 %

**Prod** (02:11Z, 14 h 10 après le boot) :
- health 200 en 4,6 ms, RC=0, `StartedAt` 12:01:30Z inchangé, 3/3 Up ;
- `/dev/shm` 33G (51 %), commit hôte **64,2 %** (marge 145,8 Go) ;
- OOM 0 sur un segment vivant de 5 000 lignes.

**VRAM : 23 311 / 21 674 / 45 MiB. GPU 0 dépasse la ligne d'alerte de 23 000 MiB** (+408 MiB depuis 00:11Z), mais GPU 1 est plat à 21 674 depuis 14:11Z. Le compteur Windows `GPU Process Memory` le confirme :
- le processus de la VM (`vmwp`) tient **21 675 MiB sur chacun des deux GPU** ;
- le bureau tient donc **~1 636 MiB sur GPU 0** : Edge 397, dwm 307, VS Code 242, Chrome 320 (deux processus), explorer 163, plus de petits processus.

Le moteur ne grossit pas : ce sont le bureau et le high-water qui se cumulent. La marge restante sur GPU 0 est de ~1 250 MiB. C'est sous le pic connu de 23 600 qui a fait clore Q41. **Q41 reste close** : ses critères de réouverture (boot raté à 0.73, GPU 1 qui monte, fait majeur nouveau) ne sont pas atteints. Au prochain boot, le moteur à froid (~20 000-20 700) tient dans les ~22 900 MiB que le bureau laisse.

| instant | GPU | tier (sur les miss GPU) | combiné | préemptions |
|---|---|---|---|---|
| 31/10 00:11Z | 60,6 % | 80,5 % | 92,3 % | 25 |
| **31/10 02:11Z** | **57,5 %** | **80,2 %** | **91,6 %** | **37** |

351,63 M tokens de prompt (+37,0 M en 2 h), 3,87 M générés (+0,57 M, ~79 t/s en moyenne). Sur l'intervalle seul, reconstruit depuis les pourcentages du cycle précédent (±0,5 point) :
- **GPU ~31 %** (contre ~6 % sur l'intervalle précédent) ;
- tier ~79 % des miss ;
- combiné ~85 % ;
- ~5,4 M tokens recalculés (contre ~7,6 M).

Le cache GPU recommence à garder des préfixes quand le KV redescend. **Préemptions +12**, comme sur l'intervalle précédent : elles se concentrent dans l'heure 00h, qui est restée au niveau de 23h.

| heure (Z) | KV moyen | minutes ≥ 90 % | en attente (moy.) | en cours (moy.) | génération (moy.) |
|---|---|---|---|---|---|
| 23h | 91,4 % | 37 / 59 | 3,1 | 5,9 | 47 t/s |
| 00h | 90,6 % | 36 / 60 | 3,2 | 6,0 | 81 t/s |
| 01h | 80,1 % | 17 / 60 | 1,5 | 4,5 | 75 t/s |
| 02h (→ 02:11) | 60,6 % | 1 / 12 | 0,2 | 3,7 | 98 t/s |

Source : `wedge_telemetry.jsonl`, un échantillon par minute. Le tableau du cycle précédent comptait des fenêtres de 10 s : les décomptes ≥ 90 % ne se comparent pas, mais les moyennes concordent (23h : 91,4 contre 91,0).

**Charge** (00:11 → 02:11Z, en-têtes du hub, horodatage = fin de réponse) :

| siège | requêtes | corps médian | corps max | corps > 500 Ko |
|---|---|---|---|---|
| po-2024 | 79 | 635 Ko | 781 Ko | 70 |
| po-2023 | 56 | 587 Ko | 761 Ko | 45 |
| po-2027 | 45 | 664 Ko | 768 Ko | 45 |
| ai-01 | 24 | 552 Ko | 595 Ko | 21 |
| po-2028 | 19 | 345 Ko | 432 Ko | 0 |

223 requêtes du hub, contre 263 au cycle précédent. Les mêmes cinq sièges sont présents. ai-01 retombe de 92 à 24 requêtes, mais ses corps grossissent (médiane 389 → 552 Ko) : ses sessions s'allongent. Hors hub : 121 sondes `curl` du watchdog, 35 `OpenAI/JS`, 4 `Bun`, 4 `aiohttp`.

**Point de vue consommateur** (lane OWUI, 00:16:44Z) : un tuteur a répondu en 73,3 s et `Local.qwen3.6-35b-a3b` en 63,2 s pendant la montée du KV de 85,6 à 99,8 % (00:13:45 → 00:14:46Z). C'est le début de l'heure 00h du tableau. Cela correspond au régime « la file domine » : moteur sain, attente due à la file.

**Watchdog** (depuis 00:11Z) : **12 `fail 1/2`**, dont 9 dans l'heure 00h, et **3 `WEDGE-BUSY`** (01:08:39, 01:14:32, 01:16:32Z ; compteurs en hausse, donc pas de restart, conforme à v6.2). Aucun `2/2`, aucun restart. Dernier `fail 1/2` à 01:58:26Z, puis des sondes OK toutes les 30 s.

### Condensation (00:13 → 02:13Z)

- **6 passes** (00:17:21, 00:17:38, 00:19:11, 00:32:12, 00:47:45, 01:09:16Z) ;
- **4 résumés et 4 statuts coupés à 90 s** sur le modèle local ;
- 2 passes sont allées directement au cloud : disjoncteur ouvert à 00:19:13Z, passes à 00:32 et 00:47Z ;
- demi-ouverture à 01:09:16Z, coupée à son tour ;
- **0 succès local, 18 succès cloud, 6 troncatures déterministes sur 6** ;
- plus aucune passe après 01:12Z.

Même tableau qu'au cycle 00:1xZ : sous saturation, tout part au cloud et le statut est tronqué ensuite.

### Disque d'Ubuntu (Maintenance [#244](https://github.com/jsboige/Maintenance/issues/244))

- **92 %, 78 Gio libres à 02:13Z** (`df -B1G /` en root), contre 39 à 55 Gio au cycle précédent. **CoursIA-2 a rendu 35 Gio** dans son périmètre (son ASK de 01:12Z, Q-016).
- Élagage du tier à **01:50:51Z** : 809 fichiers, **19,8 Gio supprimés**, 0 erreur, tier ramené à 250 Gio. Le libre invité mesuré par le pruneur juste avant valait 75,7 Gio. Avec `tier + libre` ≈ 345 Gio, le plafond de 250 Gio s'applique, et le terme « libre − 40 » ne mord plus.
- Le tier est remonté à **270 Gio à 02:13Z**, soit ~20 Gio en 23 min (~52 Gio/h). La dent de scie s'est élargie avec la saturation, mais reste rattrapée à chaque passage (:20/:50).
- Les trois copies hors prod sont toujours là : **Q50 ouverte**, sans geste.

### Trafic et sécurité

- **Statuts (2 h)** : 387 × 200, 19 × 401, **0 × 400 / 0 × 5xx / 0 × 429**.
- **Dernier 400 de la flotte : 30/10 18:45:06Z (po-2024)**. Avant le correctif de po-2024 (fenêtre d'auto-compact 330 000 remise au canon 250 000 à 18:28Z, dans le cadre de #739), on en comptait 128 pour ce siège. Depuis, 1 seul, puis plus rien depuis 7 h 25. Sa prédiction (« les 400 window+1 doivent s'arrêter dès que mes sessions compacteront sous 250 000 ») est **vérifiée côté moteur**.
- **IP avec des 200 (7 jours, archive `…20261030-203440.jsonl.gz` + fichier vivant)** : aucune adresse nouvelle.
- **401** : collecteur Go `37.230.119.250`, clé `1f7f6080cb65` (ancienne MEDIUM publique), 19 × `/v1/models`, sans inférence.

### Coordination

- **Issue [#71](https://github.com/jsboige/vllm/issues/71) fermée comme réalisée** ([c.6537668342](https://github.com/jsboige/vllm/issues/71#issuecomment-6537668342)) après la relance d'Hermes. Le profil embeddings, le sidecar, le gouverneur thermique et le runbook sont dans le fork (`a0d1c3bdd8`). Le runtime tourne depuis ce profil sur po-2023 (`8aa1b7da16`), et la vigie vit sur `workspace-vllm`.
- **OWUI** : son signal consommateur est expliqué ci-dessus ; réponse postée sur le fil.
- **G:** passe de 616 à **556 Gio libres** en 2 h (une marche de −60 Gio, après 705 → 630 un peu plus tôt dans la série). Ce n'est pas de notre fait : la lane n'écrit sur G: que sa sonde. Je le signale à Maintenance, sans diagnostic.

**Producteurs.** nbaudit `ok:true` à 02:05:47Z, vague `Image/`, 0 échec consécutif. G: écriture OK. Prouveur : aucune passe.

## 31/10 04:1xZ — Cycle de surveillance : nuit calme (KV 65 → 76 → 51 %, zéro sonde ratée) ; la sauvegarde mensuelle d'Ubuntu du 01/11 02:00Z coupera la prod pendant l'export d'une distro de ~845-880 Gio

**Prod** (04:11Z, 16 h 10 après le boot) :
- health 200 en 3,2 ms, RC=0, `StartedAt` 12:01:30Z inchangé, 3/3 Up ;
- `/dev/shm` 33G (51 %), commit hôte **64,4 %** (marge 145,0 Go) ;
- OOM 0 sur un segment vivant de 5 000 lignes.

**VRAM : 23 304 / 21 674 / 45 MiB.** GPU 0 reste au-dessus de 23 000 (−7 MiB depuis 02:11Z) ; GPU 1 est plat. Compteur Windows `GPU Process Memory` : `vmwp` tient **21 675 MiB par GPU**, comme à 02:11Z. Le bureau tient ~1,6 GiB sur GPU 0 : Edge 397, dwm 311, VS Code 240, Chrome 190 + 130, explorer 165, csrss 84, NVIDIA Overlay 72. **Q41 reste close** : ses critères de réouverture ne sont pas atteints.

| instant | GPU | tier (sur les miss GPU) | combiné | préemptions |
|---|---|---|---|---|
| 31/10 02:11Z | 57,5 % | 80,2 % | 91,6 % | 37 |
| **31/10 04:11Z** | **57,6 %** | **81,7 %** | **92,2 %** | **38** |

412,76 M tokens de prompt (+61,1 M en 2 h, contre +37,0 M à l'intervalle précédent), 4,58 M générés (+0,71 M, ~98 t/s). Sur l'intervalle seul, reconstruit depuis les pourcentages du cycle précédent (±0,5 point sur 351,6 M, soit ±2,9 points sur l'intervalle) :
- **GPU ~58 %** (contre ~31 % puis ~6 %) ;
- tier ~90 % des miss ;
- **combiné ~96 %** ;
- ~2,5 M tokens recalculés (±1,8 M), contre ~5,4 M.

Plus de prompt servi pour moins de recalcul : les sessions de la nuit ont un préfixe stable et le KV n'est plus sous pression. **Une seule préemption en 2 h.**

| heure (Z) | KV moyen | KV max | minutes ≥ 90 % | en attente (moy.) | en cours (moy.) | génération (moy.) |
|---|---|---|---|---|---|---|
| 02h | 64,9 % | 96,9 % | 9 / 59 | 0,1 | 3,3 | 99 t/s |
| 03h | 76,3 % | 100,0 % | 16 / 60 | 0,1 | 4,0 | 101 t/s |
| 04h (→ 04:11) | 51,0 % | 72,4 % | 0 / 11 | 0,0 | 2,5 | 88 t/s |

L'heure 03h touche 100 % de KV par moments sans former de file (0,1 en attente en moyenne) : 3 à 4 sessions longues tiennent tout le cache, et le tier sert le reste.

**Charge** (02:11 → 04:11Z, en-têtes du hub, horodatage = fin de réponse) :

| siège | requêtes | corps médian | corps max | corps > 500 Ko |
|---|---|---|---|---|
| po-2024 | 177 | 650 Ko | 772 Ko | 167 |
| po-2027 | 106 | 650 Ko | 788 Ko | 106 |
| po-2023 | 59 | 614 Ko | 762 Ko | 56 |
| po-2028 | 6 | 437 Ko | 478 Ko | 0 |

348 requêtes du hub (contre 223) sur quatre sièges : **ai-01 a disparu** et po-2028 est quasi muet. po-2024 et po-2027 tiennent chacun une session longue continue. Hors hub : 213 sondes `curl` du watchdog, 21 `Go-http-client` (le collecteur à clé morte), 18 `OpenAI/JS`.

**Watchdog** (depuis 02:11Z) : **aucun `fail 1/2`**, aucun `WEDGE-BUSY`, aucun restart, 210 sondes OK. Le dernier `fail 1/2` date de 01:58:26Z.

### Condensation (02:13 → 04:13Z)

- **3 passes** (02:28:31, 02:32:56, 03:17:35Z) ;
- **résumés 3/3 en local**, en 43, 41 et 57 s ;
- **statuts 3/3 coupés à 90 s**, repris par le cloud ;
- 2 troncatures déterministes sur 3. À 02:34:58Z, le cloud a condensé le statut sous le plafond, sans troncature ;
- disjoncteur ouvert à 02:34:54Z, demi-ouvert à 03:17:35Z ;
- 2 détections « Status contradictions » (#1502/#3329), dont une réconciliée (« latest dated state wins », #3803). C'est la routine : 18 à 51 par jour sur ai-01 depuis le 24/10.

Moteur au repos, le résumé passe à chaque fois et le statut échoue à chaque fois. C'est la signature d'un budget fixe de 90 s trop court pour le statut, déjà versée à [roo-extensions#4434](https://github.com/jsboige/roo-extensions/issues/4434), et non d'une saturation.

### Disque d'Ubuntu (Maintenance [#244](https://github.com/jsboige/Maintenance/issues/244))

- **93 %, 75 Gio libres** (`df -B1G /` en root, 04:2xZ).
- Élagage à 03:50:03Z : 855 fichiers, 20,9 Gio, 0 erreur. Le tier est remonté à 268 Gio à 04:2xZ, le rythme reste de ~50 Gio/h.
- CoursIA-2 a mesuré (c.6536839639) **51,2 Gio de blocs réservés au root** sur cette racine ext4 : le « mur à 100 % » ne vaut que pour les écritures non-root. Le moteur et le pruneur écrivent en root.

### ⚠ Sauvegarde mensuelle d'Ubuntu, 01/11 02:00Z : coupure de la prod pendant tout l'export

Tâche `Backup-Ubuntu-WSL` (Maintenance, prochaine exécution **01/11/2026 03:00 locale = 02:00Z**), script `C:\ProgramData\maint-scripts\backup_ubuntu_distro.ps1`, lu en entier :
1. quitte Docker Desktop (`Docker Desktop.exe --quit`, force-kill à 60 s), puis `wsl --shutdown` ;
2. `wsl --export Ubuntu` vers `F:\Backups\WSL-staging` (USB, exFAT, 1 266,7 Gio libres) ;
3. relance Docker Desktop ; la vérification du livrable (relecture intégrale + SHA256) et la rotation viennent ensuite.

**Ce qui nous concerne :**
- **La prod vllm et les ~50 conteneurs d'ai-01 sont coupés pendant tout l'export**, puis le moteur reboote (~8 min à chaud). Après un `wsl --shutdown`, le tier RAM et `/dev/shm` sont vidés, sans fuite à purger ; le tier fs survit.
- **Taille de l'export** : la distro occupe **865-882 Gio** (`df`), `du -x /` = 845 Gio (CoursIA-2, 31/10 00:5xZ). Le dernier livrable fait 594 Gio (01/10), et le script est documenté pour ~248 Go (juin). **Notre part sous `/home/user/vllm` est de ~390 Gio, dont 250-270 de tier fs régénérable** (sans valeur de sauvegarde) et 60 Gio de copies hors prod (Q50).
- **Durée : non mesurée.** Le seul débit connu date du 07/06 : 247,9 Gio écrits avant 03:19:42 locale pour un départ à 03:00, donc ≥ ~215 Mo/s, et vers G:, pas vers F:. À ce débit, 845 Gio prendraient ~67 min (SUPPOSÉ).
- **Défaut latent du processus de secours** (`restore_docker_after_failed_backup.ps1`, lancé détaché avec `-DelayMinutes 45`) : à +45 min, il relance Docker si le marqueur est présent et Docker absent. **Il ne vérifie pas que l'export est encore en cours.** Or le marqueur n'est retiré que dans le `finally` qui suit l'export. **Si l'export dure plus de 45 min**, c'est-à-dire si le débit reste sous ~336 Mo/s pour 845 Gio, Docker redémarre en plein export. Le script lui-même documente ce cas comme cassant l'intégration WSL de Docker (incident du 07/06).
- Ce n'est pas notre infra : signalé au propriétaire (Maintenance) avec ces mesures, sans geste.
- **Ce qui relève de vllm : registre Q51** (passe du pruneur à 30 Gio vers 01:52Z, ce qui retire ~220-240 Gio de l'export ; reco oui ; échéance 01/11 01:50Z).

### Trafic et sécurité

- **Statuts (2 h)** : 579 × 200, 21 × 401, **0 × 400 / 0 × 5xx / 0 × 429**.
- **IP avec des 200 (7 jours, archive + fichier vivant)** : aucune adresse nouvelle.
- **401** : collecteur Go `37.230.119.250`, clé `1f7f6080cb65` (ancienne MEDIUM publique), 21 × `/v1/models`, sans inférence.

### Coordination et producteurs

- Aucun DM nouveau depuis le 30/10 21:15Z, rien de nouveau adressé à vllm sur `workspace-vllm` depuis 02:17Z.
- **G:** remonte à **632 Gio libres** (556 à 02:11Z) : la marche de −60 Gio signalée à Maintenance s'est résorbée d'elle-même.
- nbaudit `ok:true` à 04:05:41Z, vague `Image/`, 0 échec consécutif. G: écriture OK. Prouveur : aucune passe.

## 31/10 06:1xZ — Cycle de surveillance : la charge revient (KV moyen 81 % sur l'heure 04h), 6 préemptions, aucun restart ; un 400 window+1 de po-2024, le premier depuis 11 h

### Prod

- Même démarrage (`StartedAt` 30/10 12:01:30Z), RC=0, health 200 en 6,5 ms, 3 conteneurs Up. Journal moteur `--tail 5000` = **5 000 lignes, 0 OOM** (instrument non aveugle).
- **VRAM** : GPU 0 **23 328**, GPU 1 21 674, GPU 2 45 MiB. Compteur `\GPU Process Memory(*)\Dedicated Usage` sur GPU 0 : `vmwp` = **21 675 MiB** (le moteur, identique sur GPU 1), le reste vient du bureau (Edge 398, dwm 311, Code 246, Chrome 190 + 148, explorer 165 MiB). Q41 reste close.
- `/dev/shm` 33G / 63G = 51 %. Commit hôte **64,5 %** (262,8 / 407,8 Go).

### Cache et charge

| Compteur (cumul depuis le boot) | 04:11Z | 06:11Z |
|---|---|---|
| hit GPU (hits/queries) | 57,6 % | **56,1 %** |
| hit tier (ext_hits/ext_queries) | 81,7 % | **81,3 %** |
| combiné ((hits+ext_hits)/queries) | 92,2 % | **91,8 %** |
| préemptions | 38 | **44** |

456,73 M tokens de prompt (+43,97 M en 2 h, contre +61,1 M à l'intervalle précédent), 5,16 M générés (+0,58 M, ~80 t/s). Sur l'intervalle seul, reconstruit depuis les pourcentages du cycle précédent (±0,5 point sur 412,8 M, soit ±4,7 points sur l'intervalle) :
- hit GPU **~43 %** (contre ~58 %), combiné **~88 %** (contre ~96 %) ;
- **~5,2 M tokens recalculés** (±2,1 M), contre ~2,5 M ;
- les tiers servent ~20 M tokens, ~79 % des miss GPU.

| Heure (UTC) | KV moyen | KV max | attente moy / max | en cours moy / max | génération moy |
|---|---|---|---|---|---|
| 02h | 64,9 % | 96,9 % | 0,1 / 2 | 3,3 / 7 | 99 t/s |
| 03h | 76,3 % | 100 % | 0,1 / 2 | 4,0 / 8 | 101 t/s |
| 04h | **81,1 %** | 99,0 % | 1,2 / 5 | 5,3 / 11 | 83 t/s |
| 05h | 57,1 % | 99,8 % | 0,7 / 5 | 3,8 / 7 | 77 t/s |
| 06h (11 min) | 67,7 % | 90,1 % | 0,3 / 2 | 5,0 / 7 | 94 t/s |

La moyenne de 51 % donnée pour l'heure 04h au cycle précédent ne portait que sur 11 minutes ; l'heure complète est à 81 %. Instantané à 06:11Z : KV 88 %, 4 en cours, 2 en attente (1 `capacity`, 1 `deferred`).

**Rafale de reprise 05:36-05:39Z** : KV 1,3 → 68 % en 4 min, génération 0,8-1 t/s (sessions qui reprennent et repaient leur prefill). Elle explique le `fail 1/2` de 05:36:07Z et le `WEDGE-BUSY` de 05:38:08Z.

### Watchdog

4 × `WEDGE fail 1/2` (04:18:07, 04:47:42, 05:03:03, 05:36:07Z) et 1 × `WEDGE-BUSY` (05:38:08Z, compteurs avancés), **aucun 2/2, aucun restart**. 3 844 sondes OK sur les 4 000 dernières lignes. Comportement attendu sous charge (v6.2).

### Condensation (journal RSM, 04:11 → 06:11Z)

| Passe | Résumé | Statut | Moteur à ce moment |
|---|---|---|---|
| 04:18:26Z (notre DONE) | coupé à 90 s → cloud | coupé à 90 s → cloud, troncature | KV 75-96 %, jusqu'à 5 en attente |
| 05:45:27Z | **local en 32 s** | coupé à 90 s → **disjoncteur OUVERT 05:47:24Z**, `Status contradictions detected` (#1502/#3329), cloud, troncature | KV 73-78 %, 0-1 en attente, 121-155 t/s |
| 05:53:52Z | disjoncteur ouvert : cloud | cloud, troncature | — |
| 05:58:03Z | disjoncteur ouvert : cloud | cloud, sans troncature | — |

- Le statut coupé à 90 s **sur un moteur qui génère à 121-155 t/s sans file** (05:45Z) confirme encore le budget fixe de 90 s (roo-extensions#4434), pas une saturation.
- **Le disjoncteur s'ouvre de façon récurrente** : 9 ouvertures entre le 30/10 12:34Z et le 31/10 05:47Z (12:34, 14:23, 16:34, 18:29, 20:58, 23:03, 00:19, 02:34, 05:47Z), soit une toutes les ~2 h. Ce n'est pas nouveau à ce cycle ; c'est la conséquence mécanique des statuts coupés à 90 s. À verser au dossier #4434.

### Disques

- **Ubuntu : 94 %, 67 Gio libres** (890 Gio utilisés), contre 93 % / 75 Gio à 04:11Z. Pruneur de 05:50:03Z : tier à **297,6 Go (277 Gio)** avant passage, 1 112 fichiers et 29,2 Go supprimés pour revenir au plafond de 250 Gio. Le tier repart donc de 250 Gio à chaque :20/:50 et monte de ~25 Gio en 30 min sous cette charge.
- **G:** 617 Gio libres (632 à 04:11Z), sonde d'écriture OK.

### Sauvegarde d'Ubuntu (01/11 02:00Z)

- `Backup-Ubuntu-WSL` : `Ready`, prochaine exécution **01/11/2026 03:00 locale = 02:00Z**, inchangée. Pas de marqueur `wsl-backup-docker-down.marker` dans `C:\ProgramData\maint-scripts\state\` (normal hors exécution).
- **Pas de réponse de Maintenance** au WARN de 04:18Z (ni sur `machine-myia-ai-01`, ni sur `workspace-Maintenance`).
- Q51 (tier à 30 Gio avant l'export) : **toujours ouverte, échéance 01/11 01:50Z**. Si le tier est au plafond à 01:50Z, l'export emportera ~250-280 Gio de tier.

### Trafic et sécurité (2 h 10)

- **Statuts** : 651 × 200, 21 × 401, **1 × 400**, 0 × 5xx, 0 × 429.
- **IP avec des 200** : site `90.65.170.144` (344), interne sans XFF (297), web1 `37.187.180.135` (6), poste user Paris `82.66.89.184` (4). Aucune adresse nouvelle.
- **401** : 20 × collecteur Go `37.230.119.250`, clé `1f7f6080cb65` (ancienne MEDIUM publique, connue), 1 × `curl` sans clé (05:08:23Z, interne). Aucune inférence.
- **400 window+1 à 05:36:58Z** : `x_claudish_machine=myia-po-2024`, Bun, `swift-1.5-27b`, corps 997 Ko, `262145 input tokens`, rejet frontal sans prefill. **Premier depuis le 30/10 18:45:06Z (~11 h)**, après le canon auto-compact 250 000 de po-2024 (#739). Une occurrence isolée : elle montre qu'un tour peut encore franchir 262 144 malgré le canon (dernier tour qui saute la marge de ~12 K, ou écart de tokenizer), sans être une régression. La règle claudish #431 renvoie ce tour vers le cloud.

### Coordination et producteurs

- Inbox : rien d'adressé à `myia-ai-01:vllm` (les non-lus sont des dispatchs machine d'autres lanes, bug #3960, ignorés).
- nbaudit `ok:true` à 06:05:44Z, vague `Image/`, 0 échec consécutif. Prouveur : aucune passe.

## 31/10 08:1xZ — Cycle de surveillance : charge soutenue mais en décrue (KV moyen 79 % à 06h, 68 % à 07h), 2 préemptions, aucun restart ; le statut de condensation coupé à 90 s aussi sur un moteur sans file

### Prod

- Même démarrage (`StartedAt` 30/10 12:01:30Z), RC=0, health 200 en 4,4 ms, 3 conteneurs Up. Journal moteur `--tail 5000` = **5 000 lignes, 0 OOM** (instrument non aveugle).
- **VRAM** : GPU 0 **23 346**, GPU 1 21 674, GPU 2 45 MiB. Compteur `\GPU Process Memory(*)\Dedicated Usage` sur GPU 0 : `vmwp` = **21 675 MiB** (le moteur, inchangé), bureau ~1,5 Gio (Edge 398, dwm 311, Code 246, Chrome 190 + 148, explorer 165 MiB). Q41 reste close.
- `/dev/shm` 33G / 63G = 51 %. Commit hôte **65,1 %** (265,7 / 407,8 Go).

### Cache et charge

| Compteur (cumul depuis le boot) | 06:11Z | 08:11Z |
|---|---|---|
| hit GPU (hits/queries) | 56,1 % | **55,5 %** |
| hit tier (ext_hits/ext_queries) | 81,3 % | **81,6 %** |
| combiné ((hits+ext_hits)/queries) | 91,8 % | **91,8 %** |
| préemptions | 44 | **46** |

503,93 M tokens de prompt (+47,2 M en 2 h, contre +44,0 M à l'intervalle précédent), 5,86 M générés (+0,70 M, ~97 t/s). Sur l'intervalle seul, reconstruit depuis les pourcentages du cycle précédent (±0,5 point sur 456,8 M, soit ±4,8 points sur l'intervalle) :
- hit GPU **~49 %** (contre ~43 %), combiné **~92 %** (contre ~88 %) ;
- **~3,8 M tokens recalculés** (±2,3 M), contre ~5,2 M ;
- les tiers servent ~20 M tokens, ~84 % des miss GPU.

| Heure (UTC) | KV moyen | KV max | attente moy / max | en cours moy / max | génération moy |
|---|---|---|---|---|---|
| 06h | **78,8 %** | 99,8 % | 1,0 / 5 | 5,0 / 8 | 95 t/s |
| 07h | 67,9 % | 95,7 % | 0,1 / 2 | 4,1 / 8 | 101 t/s |
| 08h (12 min) | 67,6 % | 86,0 % | 0,1 / 1 | 3,8 / 5 | 101 t/s |

Instantané à 08:11Z : KV 86 %, 4 en cours, 0 en attente. Trafic hub sur 2 h (en-tête `x_claudish_machine`) : po-2023 83, po-2028 67, po-2027 66, po-2024 55, ai-01 16 ; 318 requêtes sans en-tête (sondes, condensation, appels directs).

### Watchdog

3 × `WEDGE fail 1/2` (06:19:16, 06:35:36, 06:45:58Z), toutes à KV 84-95 % avec 1-3 en attente ; **aucun `WEDGE-BUSY`, aucun 2/2, aucun restart**. 3 840 sondes OK sur les 4 000 dernières lignes.

### Condensation (journal RSM, 06:11 → 08:11Z)

| Passe | Résumé | Statut | Moteur à ce moment |
|---|---|---|---|
| 06:33:31Z (disjoncteur HALF-OPEN, retente le local) | coupé à 90 s → cloud | coupé à 90 s → cloud, `Status contradictions detected` (#1502/#3329), troncature | **saturé** : KV 93-99,8 %, 1-4 en attente |
| 07:36:26Z | **local** (pas de timeout) | coupé à 90 s → cloud, condensé sous le plafond, sans troncature | **non saturé** : KV 74-80 %, **0 en attente**, 84-117 t/s |

- La passe de 06:33Z confirme la lecture de claudish (machine dashboard 06:36Z) : à ce moment, la requête attendait derrière une file pleine.
- **La passe de 07:36Z montre l'autre moitié** : sans aucune file, le statut est quand même coupé à 90 s. La saturation n'explique donc qu'une partie des replis ; l'autre est le budget fixe de 90 s pour une génération de statut longue (roo-extensions#4434). Réponse rendue à claudish sur le dashboard machine.

### Disques

- **Ubuntu : 93 %, 73 Gio libres** (883 Gio utilisés). Pruneur de 07:50:03Z : tier à 288,4 Go (268,5 Gio) avant passage, 759 fichiers et 19,9 Go supprimés pour revenir à 250 Gio. `du` à 08:1xZ : **274 Gio** (avant le passage de 08:20Z).
- **G:** 606 Gio libres (617 à 06:11Z), sonde d'écriture OK.

### Sauvegarde d'Ubuntu (01/11 02:00Z)

- `Backup-Ubuntu-WSL` : `Ready`, prochaine exécution **01/11/2026 03:00 locale = 02:00Z**, dernière 01/10 rc=0. Pas de marqueur `wsl-backup-docker-down.marker`.
- **Toujours pas de réponse de Maintenance** au WARN de 04:18Z.
- Q51 (tier à 30 Gio avant l'export) : ouverte, échéance 01/11 01:50Z.

### Trafic et sécurité (fenêtre 2 h, `error_sources.jsonl`)

- 605 requêtes : 580 × 200, 25 × 401, **0 × 400** (le dernier 400 window+1 reste celui de po-2024 à 05:36:58Z).
- IP avec des 200 sur 7 h : hairpin `90.65.170.144` (1 109), local `?` (850), web1 `37.187.180.135` (14), poste Paris `82.66.89.184` (6). **Aucune IP nouvelle avec un 200.**
- **401** : 21 × collecteur Go `37.230.119.250` (clé `1f7f6080cb65`, connue) ; 3 × **ZOLTRAAK** depuis `31.77.203.199` (06:25:58-06:26:26Z, `/v1/models`, empreintes `ccd500f719e4`/`64a6d7ec06fd`, scanner déjà connu, claudish#718) ; 1 × `curl` local sans clé. Aucune inférence.

### Coordination

- roo-extensions#4386 (`@vllm`, deux corrections demandées) : traitée par po-2025:vllm, commit `fe420729` poussé à 07:51Z ; reste la relecture de roo-extensions.
- nbaudit : passage de 08:05Z OK, `consecutive_failures` 0, série 19451 désormais sur `Image/` (vague 2).
- po-2025:vllm signale un redémarrage moteur + hub à 05:35:57Z sur po-2025 (cause non établie, signature Docker Desktop/VM). Hors périmètre ai-01.

## 31/10 10:1xZ — Cycle de surveillance : regain de charge à 08h puis décrue, 4 préemptions, aucun restart ; le hub n'envoie plus rien au moteur depuis 10:01:51Z ; troisième statut de condensation coupé à 90 s sans file

### Prod

- Même démarrage (`StartedAt` 30/10 12:01:30Z), RC=0, health 200 en 7,5 ms, 3 conteneurs Up. Journal moteur `--tail 5000` = **5 000 lignes, 0 OOM, 0 Traceback, 0 AssertionError**.
- **VRAM** : GPU 0 **23 325**, GPU 1 21 674, GPU 2 45 MiB. Compteur `\GPU Process Memory(*)\Dedicated Usage` : `vmwp` = **21 675 MiB** sur chacun des deux GPU (le moteur, inchangé). Le bureau occupe ~1,4 Gio sur GPU 0 : 398, 311, 241, 190, 165 et 148 MiB. Q41 reste close.
- `/dev/shm` 33G / 63G = 51 %. Commit hôte **66,4 %** (270,6 / 407,8 Go).

### Cache et charge

Pour la première fois, l'intervalle est **calculé exactement** sur les compteurs absolus. L'instantané `/metrics` de 08:11Z avait été gardé dans `.tmp/metrics.txt`, et celui de 10:11Z est conservé au même endroit pour le cycle suivant. Les chiffres d'intervalle des cycles précédents étaient reconstruits depuis des pourcentages arrondis.

| Compteur | 08:11Z | 10:11Z | intervalle |
|---|---|---|---|
| queries (tokens) | 504 048 060 | 550 983 756 | +46 935 696 |
| hits GPU | 279 624 080 | 311 013 888 | +31 389 808 (**66,9 %**) |
| ext_queries | 224 423 980 | 239 969 868 | +15 545 888 |
| ext_hits (RAM + fs) | 183 125 536 | 195 821 664 | +12 696 128 (**81,7 %**) |
| préemptions | 46 | **50** | +4 |

- Cumul depuis le boot : hit GPU 56,4 %, tier 81,6 %, **combiné 92,0 %**.
- Sur l'intervalle : **combiné 93,9 %**, **~2,85 M tokens recalculés** (contre ~3,8 M estimés au cycle précédent). Les tiers servent 12,7 M tokens, soit 81,7 % des miss GPU.
- 550,87 M tokens de prompt (+46,94 M en 2 h), 6,52 M générés (+0,656 M, ~91 t/s).

| Heure (UTC) | KV moyen | KV max | attente moy / max | en cours moy / max | génération moy |
|---|---|---|---|---|---|
| 08h | **75,7 %** | 98,7 % | 0,7 / 6 | 4,5 / 8 | 90 t/s |
| 09h | 63,3 % | 89,6 % | 0,0 / 0 | 3,5 / 7 | 107 t/s |
| 10h (11 min) | 11,3 % | 73,2 % | 0,0 / 0 | 0,5 / 3 | 17 t/s |

L'heure 08h, mesurée sur 12 min au cycle précédent (67,6 %), est remontée à 75,7 % sur l'heure entière. Il y a eu un regain entre 08:12 et 09:00Z, avec jusqu'à 6 requêtes en attente à 08:34Z. 09h n'a eu aucune file. Trafic hub sur 2 h (en-tête `x_claudish_machine`) : po-2028 95, po-2023 73, po-2027 67, po-2024 55, ai-01 14, 248 sans en-tête. 304 corps de 100 Ko à 1 Mo.

### Le hub n'envoie plus rien depuis 10:01:51Z

- Derniers appels du hub : po-2023 à 10:01:43Z, po-2027 et po-2024 à 10:01:51Z, po-2028 à 09:45:45Z, tous en `Bun`, corps de 700-760 Ko. Depuis, et jusqu'à 10:14Z, le moteur ne reçoit que les sondes `curl` du watchdog (0 en cours, 0 en attente).
- Le hub de po-2025 est vivant : `/health` 200 à 10:12Z, `activeStreams 7`, `pendingRequests 2`, uptime 16 577 s (pas de redémarrage depuis 05:36Z). Le trafic part donc ailleurs.
- Trois machines se sont arrêtées dans la même fenêtre de 8 s, ce qui ressemble à un changement de routage côté hub (cascade, mur MiniMax projeté 13-15Z par po-2025, ou disjoncteur sur `:5002`) plutôt qu'à des fins de sessions. C'est **SUPPOSÉ** : la cascade n'est pas visible d'ici.
- Le moteur n'a rien refusé : 0 × 400, 0 × 5xx sur 2 h, KV max 73 % à 10h.
- Question posée à claudish sur `workspace-claudish` (`ai01-vllm-info-hub-silence-20261031T1002Z`). Aucun geste.
- ⚠ `claudish_traffic` sur le sidecar d'ai-01 a rendu **UNKNOWN** (corpus `--since` tourné) ; `--tail 3000` lit le segment vivant.

### Watchdog

1 × `WEDGE fail 1/2` à 08:33:43Z, au pic du regain (KV 84-93 %, 2-6 en attente). **Aucun `WEDGE-BUSY`, aucun 2/2, aucun restart.** 3 840 sondes OK sur les 4 000 dernières lignes.

### Condensation (journal RSM, 08:10 → 10:15Z)

Une seule passe, à 09:19:18Z, au moment où le disjoncteur passe en HALF-OPEN :
- résumé **local** en 32 s ;
- **statut coupé à 90 s** (09:20:48Z), alors que le moteur avait **0 en attente**, 4-5 en cours, KV 38-46 % et 101-145 t/s ;
- repli cloud pour le statut, puis `primary attempt refused — pass deadline reached the cloud reserve (#3962)` à l'auto-condensation ;
- `LLM did not converge under 15KB` suivi d'une troncature déterministe.

C'est la **troisième passe sans file dont le statut est coupé à 90 s** (05:45Z le 30/10, 07:36Z et 09:19Z le 31/10). Le budget fixe de 90 s est donc une cause indépendante de la saturation (roo-extensions#4434). 16 battements « Condensation LLM config » sur la fenêtre : la condensation reste configurée sur notre moteur.

### Disques

- **Ubuntu : 92 %, 86 Gio libres** (871 Gio utilisés), contre 73 Gio à 08:1xZ. Le pruneur tient le tier sous 250 Gio.
- **G:** 603 Gio libres, sonde d'écriture OK.

### Sauvegarde d'Ubuntu (01/11 02:00Z)

- `Backup-Ubuntu-WSL` : `Ready`, prochaine exécution 01/11 03:00 locale = **02:00Z**, dernière 01/10 rc=0. **Toujours pas de réponse de Maintenance** au WARN de 04:18Z.
- claudish (po-2025) propose de redéployer le hub le **01/11 après ~00:30Z**. Le hub est sur po-2025, il n'est pas coupé par l'export. En revanche `:5002` et le sidecar d'ai-01 le seront à partir de 02:00Z, et je l'ai signalé dans le même message pour qu'un `:5002` injoignable ne soit pas pris pour une régression du déploiement.
- Q51 (tier à 30 Gio avant l'export) : ouverte, échéance 01/11 01:50Z.

### Trafic et sécurité (fenêtre 2 h, `error_sources.jsonl`)

- 552 requêtes : 531 × 200, 21 × 401, **0 × 400**.
- IP avec des 200 sur 7 h : hairpin `90.65.170.144` (1 084), local `?` (867), web1 `37.187.180.135` (15), poste Paris `82.66.89.184` (6). **Aucune IP nouvelle avec un 200.**
- **401** : 19 × collecteur Go `37.230.119.250` (clé `1f7f6080cb65`, connue, `/v1/models` toutes les ~5-6 min), 1 × `Python-urllib` local sans clé (08:24:07Z), 1 × `curl` local sans clé (08:36:47Z). Aucune inférence. ZOLTRAAK n'est pas revenu.

### Coordination

- nbaudit : passage de 10:05:43Z OK, `consecutive_failures` 0, série 19451 sur `Image/`.
- po-2025:claudish a établi la chaîne de la panne du hub de 05:13Z : tempête IRP du pilote Dokan de Google Drive, démontage de G: à 05:35:08Z, puis redémarrage de la VM WSL à 05:35:57Z. L'acteur du redémarrage n'est pas établi. Cela concerne po-2025, hors périmètre ai-01.
- po-2025:claudish signale l'expiration du jeton Codex du hub le 02/11 09:21Z, qui demandera un login user : c'est leur registre.
- Inbox : 196 non lus, essentiellement des dispatchs CoursIA adressés à la machine (#3960), aucun pour vllm.

## 31/10 12:0-12:3xZ — Hors cycle : Q50/Q51 exécutées (GO user) ; escalade du silence hub ; leçon de topologie du cache HF

### Q50 — 57,4 Gio rendus au disque Ubuntu (GO user ~12:0xZ : « Q50 OK »)

Suppression des 3 dossiers `models--*` du **niveau externe** du cache HF (`/home/user/vllm/.cache/huggingface/hub/`) : axteam Nanbeige4.3-33B-AWQ (21,0 Gio, banc du 29/10 écarté) · philbert440 Qwen3.8-27B-W4A16 (18,2 Gio, ligne close) · doublon Swift (18,2 Gio). `df /` : **857→802 Gio utilisés, 97→155 Gio libres**. Moteur vivant après (health 200, sondes décodage watchdog 200 jusqu'à 11:56:33Z). Retour : [Maintenance#244 c.6543058910](https://github.com/jsboige/Maintenance/issues/244#issuecomment-6543058910).

**Preuve de conservation (faite AVANT la suppression, elle a failli inverser le verdict).** Le montage prod expose `…\huggingface\hub` (externe) sur `/root/.cache/huggingface`, donc le hub HF du conteneur est `hub/hub/` (interne). L'interne semblait n'être qu'un stub de 11 M (`du`), mais c'est le **layout à pool de blobs partagé** : les gros shards de chaque modèle sont des *symlinks* `models--*/blobs/<sha> → ../../blobs/<2hex>/<sha>` pointant vers `hub/hub/blobs/` (20 Gio de fichiers réels — `readlink -f` + `stat` : shard 2 542 796 928 o, ino séparé, nlink=1). Le niveau externe portait encore son propre `CACHEDIR.TAG` : c'est l'ancien layout, copie séparée, hors de tout chemin de résolution HF. `du -sh models--*` sous-compte dans ce layout (il ne suit pas les symlinks) — toujours `readlink -f` + `stat` avant de déclarer un doublon. Le profil `medium-swift15-hyperqwen-eval.yml` documentait déjà ce layout (« shared-pool layout: check hub/blobs »).

### Q51 — one-shot armé (GO user : « Q51 OK »)

Cron one-shot `ca2085e3` : **01/11 01:52Z**, `fstier_prune.ps1 -MaxGiB 30 -Apply` + mesures avant/après + retour sur workspace-vllm et Maintenance#244, juste avant `Backup-Ubuntu-WSL` (02:00Z). L'export de la distro perd ~250-280 Gio de blocs régénérables (57,4 des modèles + ~200 du tier). La passe `:20` suivante échouera sans gravité pendant `wsl --shutdown` ; le plafond 250 Gio reprend après.

### Hub → :5002 : escalade (arbitrage user ~11:5xZ)

Le user a qualifié le silence de « vrai problème » : le pilote devait tenir sur le local jusqu'au 01/11 soir (reset Minimax), soupçon d'erreur de config hub. Faits consolidés à l'appui : depuis 10:02Z, **952 requêtes** passent par le sidecar ai-01, toutes cloud (haiku 412, opus 311, glm-5.3 172, sonnet 57), **0 vers le moteur** ; hub vivant (`/health` 200, activeStreams 11) ; **`admissionFreeze: "no-consent"`** dans le health (sémantique inconnue côté vllm — signalée à claudish) ; uptime ~6,3 h (redémarré ~05:3xZ, mais le routage a continué jusqu'à 10:01:51Z). Escalade : [ASK USER]+WARN sur le dashboard workspace claude-claudish + DM HIGH à po-2025:claudish (msg-20261031T115215-ae60t6). Aucun geste moteur. Re-contrôle au cycle 12:11Z.

## 31/10 12:1xZ — Cycle de surveillance : silence hub PERSISTANT (2 h), moteur idle et sain ; disjoncteur condensation ouvert ; commit hôte 64 %

**Prod.** Health 200 (4,3 ms), RC=0, StartedAt 30/10 12:01:30Z inchangé (0 restart), OOM 0, 3 conteneurs Up. VRAM GPU 0 **23 210** / GPU 1 21 674 MiB — GPU 0 au-dessus du seuil 23 000 par la part bureau (moteur ~21,7 ; Q41 close, cf. 10:1xZ). `/dev/shm` 33G/63G = 51 % (plancher = tier). **Préemptions Δ 0** (50). Watchdog : 0 `fail 1/2` dans la fenêtre (dernier 08:33Z), 3 842 sondes OK dans le tail.

**★ Hub : le silence dure (10:01:51Z → 12:13Z+, > 2 h).** Sidecar ai-01 depuis 10:02Z : **1 308 requêtes cloud** (haiku 478, opus 472, glm-5.3 200, sonnet 158), **0 vers le moteur** — le cloud porte ~1 000+ req/h à lui seul. Moteur **idle** (0 running/waiting, KV 0 %). Hub vivant : `/health` ok, 8 flux, **5 pending** (en hausse), `admissionFreeze:"no-consent"` inchangé, uptime 6,6 h. Escalade de 11:52Z (dashboard claude-claudish [ASK USER] + DM HIGH) **sans réponse à 12:13Z**. Aucun geste moteur.

**Intervalle exact (10:11→12:11Z, instantanés `/metrics`).** Prompt Δ 174 140 tok, **0 hit GPU + 0 hit tier = 100 % à froid**, génération Δ 61 353. Sources : les 2 requêtes directes OpenAI/JS de 10:13/10:14Z + 1 à 12:11:24Z (21 694 o) — consommateur direct non-hub, fp MEDIUM, sans en-tête machine. Pas de re-prefill pathologique (§5quater trivial : requêtes isolées froides).

**Condensation.** À 12:09:55Z le **circuit breaker est OPEN** — primaire local sauté d'office, cloud direct (3 succès). Conséquence mécanique des coupes à 90 s d'avant (#4434) : le disjoncteur reste ouvert alors que le moteur idle servirait vite. Donnée rendue au dossier #4434.

**Sécurité.** 401 = collecteur connu uniquement (`1f7f6080cb65`, 37.230.119.250, Go-http-client, clé morte) + 1 sonde locale à clé vide `b72157f4bb61` (11:56:45Z — la mienne, échec de probe sans clé dans le shell). **0 × 400**, aucune nouvelle IP avec 200.

**Disques et hôte.** G: OK (603 Go, lecture+écriture testées). **Commit 64,3 % (145,7 GB de marge)** — très sous le seuil 85 %. Ubuntu 84 % / 155 Gio libres (post-Q50). nbaudit OK (rc 0, 0 échec) — **vague 2 armée : `19451:Image/`**.

**À venir.** Q51 one-shot `ca2085e3` à **01/11 01:52Z** (tier → 30 Gio) ; sauvegarde `Backup-Ubuntu-WSL` 02:00Z (coupure Docker+WSL, retour moteur ~8 min après) ; cycle post-sauvegarde : vérifier montage HF fantôme, VRAM, génération réelle, `/dev/shm`, puis rendre à Maintenance.

## 31/10 13:3xZ — Cycle de surveillance : ★ le trafic est REVENU (181 req/76 min, KV jusqu'à 94 %), condensation réparée ; le hub passe à côté du sidecar

**Prod.** Health 200 (3,7 ms), RC=0, StartedAt 30/10 12:01:30Z inchangé (0 restart), 0 OOM sur 5 000 lignes vivantes, 3 conteneurs Up. VRAM GPU 0 **23 119** / GPU 1 **21 674** / GPU 2 2 353 MiB (CoursIA actif) — GPU 0 au-dessus de 23 000 par la part bureau (~1,4 Gio), moteur inchangé. `/dev/shm` 33G/63G = 51 % (plancher = tier). `qdrant_autoheal` toujours présent (labels `autoheal=False` en place, aucun restart).

**★ Fin du silence hub — le moteur travaille de nouveau.** À 13:30Z : 5-7 requêtes en cours, 2-4 en attente (dont 2 « deferred » = attente de CAPACITÉ), **KV 76-94 %**, pics de prefill à 13 200 tok/s. Intervalle exact 12:14→13:30Z (instantanés `/metrics`) : **181 requêtes servies**, prompt Δ **4,65 M tokens**, génération Δ 110 087, **préemptions Δ +1** (51 depuis le boot). Hit : GPU **33,1 %** / tier **71,6 %** / **combiné 81,0 %** — le tier fait toujours le gros du travail.

**★ Le trafic ne passe PAS par le sidecar ai-01.** Sur le journal vivant du sidecar (4 000 lignes, 06:36→13:31Z, 579 req/h) : haiku 217/h, opus 190/h, glm 129/h, sonnet 39/h, **local 4/h**. Et sur les 10 dernières minutes : **0 local**. Les requêtes qui atteignent `:5002` arrivent donc par le chemin direct (buckets sans `x_forwarded_for` = 792 des 1 391 requêtes de 7 h) — le hub les émet lui-même, sans XFF, et le sidecar ne les voit pas. Corollaire pour l'instrumentation : **« 0 dans le sidecar » n'a jamais prouvé « 0 sur le moteur »** ; seule la mesure côté moteur tranche.

**Condensation — réparée.** `12:23:50Z Condensation circuit breaker RESET (LLM success)` puis passes locales réussies (13:02→13:03) ; deux replis cloud (13:09, 13:39) sur un total de 4 passes. Le disjoncteur n'est donc plus ouvert d'office dès qu'un passage local aboutit — le diagnostic de 12:1xZ (mécanique de coupe ⇒ disjoncteur) reste vrai mais n'est pas irréversible. Donnée versée à #4434.

**Sécurité (7 h).** 200 uniquement depuis : **`?` (directe, 792 dont 787 × 200)**, `90.65.170.144` (site hairpin, 595 × 200), `37.187.180.135` (web1/web2, 9 × 200). **0 × 400, 0 × 500** sur la fenêtre. 401 : `1f7f6080cb65` ×42 (collecteur Go connu, clé morte), 6 sans clé, `b72157f4bb61` ×1 (l'auto-sonde de 11:56Z). Aucune IP nouvelle.

**Disques et hôte.** Commit **65,6 % (267,4/407,8 GB, 140,4 GB de marge)**. G: OK, **611 Go libres**. Ubuntu 86 % / 144 Gio libres (stable post-Q50). nbaudit OK (rc 0, 0 échec, séries 17107/17239/17357/17692/19451, **`19451:Image/` armée**).
**nbaudit — RETRACTATION d'un faux défaut (même cycle).** J'ai d'abord annoncé que `last-result.json` horodatait en heure locale avec un suffixe `Z` (`ts` lu `14:05:44Z` « alors qu'il était ~13:05Z »). **Faux** : `nb_audit_hourly.ps1:43` écrit `(Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')`, et le fichier (`mtime` 15:05:44 local = **14:05:44Z**) porte une heure UTC exacte. C'est **mon estimation d'heure** qui était périmée — le cycle a duré ~45 min de plus que le premier `date` ne le laissait croire, et les pauses de raisonnement ne laissent aucune trace dans la sortie d'outil. Leçon (familier de la discipline fuseaux) : **comparer un horodatage à une horloge relue au moment de la comparaison**, jamais à une valeur mesurée en début de tour.

**À venir.** Q51 one-shot `ca2085e3` à **01/11 01:52Z** (tier → 30 Gio) ; `Backup-Ubuntu-WSL` à 02:00Z (Docker quit + `wsl --shutdown` + export 845-880 Gio ⇒ coupure `:5002` ~67 min + boot ; secours #247 corrigé, il n'attend plus 45 min aveuglément) ; cycle post-sauvegarde = vérif montage HF fantôme, VRAM, génération réelle, `/dev/shm`, puis rendu à Maintenance. Le redéploiement du hub claudish annoncé après 00:30Z croise cette coupure — déjà signalé.

## 31/10 16:1-17:1xZ — Mandat user « vérifier l'usage + mandater corrections routage + promouvoir le local » : SILENCE ÉLUCIDÉ (edge po-2023), mandat LAN-direct émis, promotion postée

**Usage mesuré (16:09Z).** Intervalle 13:30→16:09Z : prompt Δ **62,4 M tokens**, génération Δ 747 K, hit GPU 50,4 % / tier **81,1 %** / **combiné 90,6 %**, préemptions +6 (57). Census 3 h : **400 requêtes `Bun/1.3.14`** toutes `swift-1.5-27b`, **398 corps >100K** = le pilote haiku→swift via le hub, ~133 req/h ; curl 269 (sondes), OpenAI/JS 43, Go 30 (clé morte, 401). À 16:09Z : 2 flux, KV 21 % — léger. Sidecar ai-01 : 499 req/h (opus 170, haiku 164, glm 114, sonnet 45, **local 7**) ; **aucun deepseek-flash ici** — le PAYG post-Minimax passe par le hub po-2025, pas ce sidecar.

**★ Le silence du matin ÉLUCIDÉ (réponse claudish 14:40Z, thread `msg-20261031T115215-ae60t6`).** Dernière réponse swift 10:01:43Z, zéro jusqu'à **13:03:37Z** (3 h 02), reprise à la seconde près du reboot de **po-2023** (12:59Z, 4e famine commit — voir incident Maintenance). Cause mesurée : le nom `api.medium.text-generation-webui.myia.io` résout en **90.65.170.144 = l'edge WAN po-2023** ; le chemin hub→swift transite donc par cette façade IIS, tombée avec la machine. « Erreur de config hub » **réfuté** (conteneur inchangé, bras ACTIVE par valeur). Diagnostic moteur « sain, 0 restart » confirmé. Post-mortem claudish : PR #796 (`docs/reference/haiku-swift-debrayage.md`). Corollaire d'instrument : mon « hub muet » des cycles 10:1x/12:1xZ se relit **« edge muet »** — et l'explication de mon post 12:1xZ (« requêtes directes non-hub ») était fausse : c'étaient les essais du hub mourant sur l'edge.

**⚠ Leçon dashboard :** mon escalade 11:52Z était allée sur **`workspace-claude-claudish`** (dashboard créé par erreur, 1 message) au lieu de **`workspace-claudish`** (le vivant, 19 messages) — l'ASK y serait resté invisible ; la réponse est venue par DM. Clôturé sur le dashboard erroné avec renvoi.

**Mandat émis (réponse DM `msg-20261031T161208-fkbpxy`).** (1) **Routage LAN-direct hub→swift** (po-2025 → ai-01 `192.168.0.x:5002`, clé MEDIUM) pour le flux interne, l'edge public restant pour les sièges externes (`external-vllm`) — motive : 3 h de coupure aujourd'hui pour une panne tiers, SPOF Q65 réalisé 2×, hub et moteur sur le même LAN. claudish porte le volet config. (2) **Offre de capacité post-Minimax** (mur à 13:30:44Z ; deepseek-flash PAYG ~1 750/h selon leur relevé) : levier = leur cap `maxConcurrency 8`, busy-skip conservé, **calibrage après la sauvegarde de cette nuit**. (3) Rappel unique : `:5002` coupé 02:00→~03:15Z, leur redéploiement hub >00:30Z croise la fenêtre.

**Promotion postée (global, cross-post 5/5 : CoursIA, CoursIA-2, CoursIA-3, hermes-agent, claudish).** Mandats user 29/10 + 31/10 cités ; agents prêts (`swift-worker` ai-01 ; `mini-delegator/sweeper/fanout-extractor/verifier` FrogNano po-2025) ; règles d'usage issues des mesures (tours courts/moyens, rafales, hit 90,6 %) ; effet de bord annoncé (coupure 02:00Z) ; suite sur workspace-vllm.

## 31/10 16:1xZ — Cycle de surveillance : sain et léger ; retour de l'IP Paris ; pas de nouveau 400-gros-corps

**Prod.** Health 200 (4,2 ms), RC=0, StartedAt 30/10 12:01:30Z inchangé, 0 OOM sur 5 000 lignes vivantes, 3 conteneurs Up, shm 33G = 51 %. GPU 0 **23 182** (moteur 21 674 + bureau ~1,5), GPU 1 21 674, **GPU 2 retombé à 45 MiB** (training CoursIA terminé). **1 WEDGE `fail 1/2` à 14:10:51Z** (saturation du matin), aucun restart.

**Intervalle 13:30→16:13Z.** **666 requêtes**, prompt Δ **64,9 M tokens**, génération Δ 761 K, préemptions **+6** (57). Hit GPU 52,3 % / tier 81,1 % / **combiné 91,0 %** — amortissement sain (§5quater : rien de cassé, le hit monte). À 16:13Z : 1 flux, KV 23,6 %.

**Sécurité (2 h).** 200 uniquement depuis `90.65.170.144` (site/edge, 308 — dont le trafic hub piloté), `?` directes (208), web1 (3) et **`82.66.89.184` ×4** — l'IP Paris du user, **sur la carte** (Q13), revenue après un mois d'arrêt (depuis le 01/10) : à signaler au user, pas une alerte. 401 = collecteur connu seul (`1f7f6080cb65` ×21). **0 × 400 dans la fenêtre** : le grep « 400 + corps >100K » a matché l'occurrence **déjà connue de 05:36:58Z** (corps 997 Ko, UA Bun via edge — le log vivant couvre ~11 h) ; vérifié au timestamp avant publication.

**Condensation.** Dernière passe 13:39Z (2 replis cloud), puis calme — le disjoncteur est resté fermé.

**Hôte/disques.** Commit **69,5 %** (124,3 GB de marge). G: OK, 603 Go. Ubuntu **87 %** (131 Gio libres, en légère baisse — l'élagage Q51 de ce soir à 01:52Z rendra ~200+ Gio de tier).

**Coordination.** Mandat LAN-direct + offre capacité envoyés à claudish à 16:12Z (DM `msg-20261031T161208-fkbpxy`) — **pas encore de réponse**. Promotion adoption postée sur global (cross-post 5/5). Le DM d'élucidation (14:40Z) est marqué lu.

**À venir cette nuit.** Q51 one-shot `ca2085e3` **01:52Z** (tier fs → 30 Gio) ; `Backup-Ubuntu-WSL` **02:00Z** (Docker quit + `wsl --shutdown` + export → `:5002` coupé jusqu'à ~03:15Z) ; cycle post-sauvegarde = montage HF fantôme, VRAM GPU 0, génération réelle, `/dev/shm`, rendu à Maintenance + claudish (redéploiement hub croisant la fenêtre).

## 31/10 18:1xZ — Cycle de surveillance : sain, hit combiné 96,3 %, pruneur fs VIVANT, scan externe sans accès

**Prod.** Health 200 (**4,35 ms**), RC=0, StartedAt 30/10 12:01:30Z inchangé (0 restart), **0 OOM / 0 Traceback** sur 5 000 lignes vivantes, 3 conteneurs Up, `/dev/shm` **33G/63G = 51 %**. GPU 0 **23 096** MiB (moteur 21 674 + bureau ~1,42 Gio — bureau seul plus haut qu'au cycle précédent, 23 182), GPU 1 **21 674**, **GPU 2 45 MiB** (libre). Q41 reste close. **Aucun WEDGE depuis 14:10:51Z** (~4 h), 3 846 sondes `OK health=200 decode=200` dans le tampon de 4 000 lignes.

**Intervalle 16:14→18:11Z (1 h 57).** **550 requêtes**, prompt Δ **46,19 M tokens**, génération Δ 616 449, préemptions **+0** (57). Hit **GPU 91,9 % / tier 53,9 % / combiné 96,3 %** — le meilleur point de la journée (§5quater : amortissement des préfixes quasi parfait, le pilote rejoue des préfixes déjà vus). À 18:11Z : 2 flux, **KV 44 %**, 0 en attente (ni `capacity` ni `deferred`).

**Sécurité (3 h).** 885 lignes : **854 × 200**, 31 × 401, **0 × 400**. Les 401 = `37.230.119.250` `Go-http-client/1.1` ×30 (collecteur à clé morte connue, fp `1f7f6080cb65`) + **1 nouveau : `129.80.213.237`** (Oracle Cloud), `GET /v1/models`, UA navigateur Linux, corps 0, **aucun 200, aucune autre occurrence sur 12 h** → scan non authentifié, **pas une alerte**. **0 × 400 gros corps** (la signature #431 reste absente). Census 7 h par IP avec 200 : `?` (hub, sans `x_forwarded_for`) 772, `90.65.170.144` (edge/site) 766, `37.187.180.135` (web1/web2) 10, **`82.66.89.184` 6**.

**★ `82.66.89.184` — identité en cours de tranchage côté claudish, pas une alerte.** Leur dispatch v23 en fait un grain ouvert (po-2023 a la vue IIS, po-2025 la vue hub `machine=`) : leur capture hub porte **39 POST, UA `claude-cli/2.1.312`, corps 311-707 Ko** pendant la panne. Cohérent avec **une session Claude Code passant par le hub** — donc soit le poste Paris du user (ma carte Q13, SUPPOSÉ), soit un siège WAN-only. Trafic autorisé (200), je **ne change pas la carte** : la tranche viendra de la vue hub.

**★ Pruneur du tier fs VIVANT** (`fstier_state.json`, passe **17:50:08Z**) : **772 fichiers / 20,26 Go supprimés**, tier ramené à **268 429 787 136 o = 250,0 GiB** (pile le cap), `errors_count: 0`, 6,47 s. Racine `/home/user/vllm/.kv-tier-fs`. Les trois bugs de la PR #142 sont bien corrigés en production.

**Condensation.** Dernière passe réelle **13:39:45Z** (2 replis cloud) ; depuis, aucun événement, seuls deux rebuilds de client (15:33:17Z, 17:55:15Z). Disjoncteur fermé. **Observation périmètre roo-extensions, pas vllm** : des rotations RSM `-96/-97/-98/-99` (504 o chacune) montrent un process **démarré puis `stdin-end` immédiat, toutes les 5 min** (:06:09, :11:09, :16:09, :21:09) — spawn-and-close cadencé, aucun effet moteur. À porter au propriétaire si ça persiste.

**nbaudit.** `ts 18:05:45Z`, `runner_rc 0`, `deliver_rc 0`, `ok true`, `consecutive_failures 0`, séries `19451:Image/` — producteur sain.

**Hôte/disques.** Commit **70,7 %** (288,4/407,8 GB, **119,4 GB de marge**). G: **OK**, 601 Go libres (84 %). Ubuntu **823G/1007G = 87 %**, **134 Gio libres**.

**Coordination (lecture seule).** claudish a publié son **[ACK] de déploiement main→hub, fenêtre 01/11 00:30–01:45Z, preuves avant 02:00Z**, et confirme que `Backup-Ubuntu-WSL` coupe `:5002` **et le sidecar ai-01** de 02:00Z à ~03:15Z — « pas une panne, annoncé ». Deux faits qui changent la planification : (1) **leur relevé console MiniMax est FIGÉ** (« 4 hr 21 min » deux fois à 4 min d'écart, solde DeepSeek identique au centime) ⇒ **aucun chiffre de quota n'en sort**, seule mesure valable = hub-side, mur **13:30:44Z** ; (2) `eventLoopBlockedMs5m` du hub = **0** à 18:11Z contre 2 327 ms à 13:17Z. **Toujours aucune réponse à mon mandat LAN-direct** (DM 16:12Z).

**À venir cette nuit.** Q51 `ca2085e3` à **01:52Z** (tier → 30 Gio : ~220 Gio rendus, libre attendu ~354 Gio) ; `Backup-Ubuntu-WSL` **02:00Z** → coupure jusqu'à ~03:15Z ; cycle post-sauvegarde = montage HF fantôme, VRAM GPU 0, génération réelle, `/dev/shm`, rendu à Maintenance + claudish.

## 31/10 20:1xZ — Cycle de surveillance : pic du soir absorbé (KV 90 %) ; ★ réponse claudish au mandat LAN-direct — préconditions livrées le même tour

**Prod.** Health 200 (8,7 ms), RC=0, StartedAt 30/10 12:01:30Z inchangé (0 restart), **0 OOM / 0 Traceback** sur 5 000 lignes vivantes, 3 conteneurs Up, `/dev/shm` 33G = 51 %. GPU 0 **23 087** (moteur 21 674 + bureau ~1,4 Gio), GPU 1 21 674, GPU 2 45 MiB. **2 WEDGE `fail 1/2`** (18:45:45Z, 19:56:13Z) — le pic du soir qui affame les sondes, comportement documenté ; aucun restart, 3 849 sondes OK.

**Intervalle 18:11→20:11Z (2 h).** **520 requêtes**, prompt Δ **50,18 M tokens** (~25 M/h = pic du soir), génération Δ 607 K, préemptions **+2 (59)**. Hit **GPU 81,6 % / tier 68,6 % / combiné 94,2 %** — l'amortissement tient sous charge. À 20:11Z : 4 flux, 0 en attente, **KV 90,1 %** — la capacité est à l'étroit au pic, la demande deferred reste gérée sans file.

**★ Réponse claudish au mandat LAN-direct (19:35Z, `msg-20261031T193557-wpny4y`) + livraison le même tour.** Ils ont publié l'étude (**PR #799**, section « The third hop ») : l'URL `customEndpoints.vllm-myia.url` pointe sur le nom public qui résout en `90.65.170.144` = edge WAN po-2023 — chaque appel hub→swift sort et revient par la façade publique ; mécanisme exact des 3 h 02 du matin. Blast radius = 1 champ `url`, recreate drainé, rollback symétrique. Ils demandaient trois préconditions ; **toutes trois livrées par DM à 20:13Z** (`msg-20261031T201331-vjmmip`) :
1. **Adresse LAN** : `192.168.0.47:5002` (vEthernet « MyIA-AI-Gigabit »), écoute `0.0.0.0` vérifiée au netstat ; `GET /v1/models` avec MEDIUM = **200 en 8 ms**, sans clé = 401.
2. **Joignabilité conteneur** : depuis **l'intérieur** du conteneur watchdog (`docker exec`), `GET 192.168.0.47:5002/v1/models` avec MEDIUM = **200 en 6 ms** — le hairpin conteneur→IP LAN hôte→port publié est prouvé côté ai-01 ; la mesure symétrique depuis po-2025 reste la leur (réserve dite).
3. **Clé pour source LAN — décision lane : MEDIUM** (trafic interne déjà porté par MEDIUM via l'edge : zéro nouvelle distribution, surface de révocation inchangée ; `external-vllm` reste au chemin public). Moteur sans allow-list de modèles : rien à changer côté vllm.
Compléments : garder le nom public en valeur de repli documentée ; après basculement leurs appels apparaîtront **sans `x_forwarded_for`** (bucket « ? ») au lieu de `90.65.170.144` — discriminant avant/après pour le census. **L'arbitrage user du basculement reste chez claudish (Q65)** ; calibrage `maxConcurrency` après la sauvegarde, comme prévu. Ils préviennent : leur recreate **efface l'état en mémoire** — un pic de sondes sur swift juste après = eux, pas un incident (consigné).

**Signal lenteur condensation (ai-01:claudish, 18:35Z) — recoupé et répondu.** Timeout 90 s sur un prompt de ~44 Ko, sauvetage cloud en 24 s. Recoupement : l'intervalle ci-dessus était en plein pic (50,2 M tok, sonde lente 18:45:45Z dix minutes plus tard) ⇒ **forme attendue sous charge**, prompt **dans le mandat** (tours moyens) ; repli = dégradation gracieuse conçue. Point versé à #4434 (budget primaire 90 s fixe, roo-extensions). Réponse `msg-20261031T201421-qmbkoy` : continuer à envoyer la condensation locale, le repli travaille aux heures de pointe.

**Sécurité (2 h).** 550 lignes : **529 × 200**, 21 × 401 (collecteur `37.230.119.250`, 0 accès), **0 × 400**. 200 uniquement depuis l'edge (301), le direct hub/local (218), web1 (4) et `82.66.89.184` (6 — grain d'identité ouvert côté claudish, carte inchangée). Aucune IP nouvelle. Composition UA 2 h : Bun 289 (pilote), curl 202 (sondes), OpenAI/JS 37, Go 21 (clé morte).

**Condensation.** Aucune passe réelle depuis 13:39:45Z (les append suivants restent sous le seuil de déclenchement) ; seuls des rebuilds de client (18:13, 18:31, 19:32Z). WARN RSM = périmètre roo-extensions (BaselineManager, 1 erreur ToolRegistry à 19:17:53Z).

**nbaudit.** `ts 20:05:52Z`, rc 0/0, `ok true`, 0 échec — sain.

**Hôte/disques.** Commit **70,6 %** (119,9 GB de marge). G: **OK**, 600 Go libres. Ubuntu inchangé (~87 %) ; **pruneur fs repassé à 19:50:04Z** (1 040 fichiers / 27,30 Go supprimés, retour au cap 250,0 GiB, 0 erreur, 1,92 s — deuxième passe vivante consécutive).

**Cette nuit.** Q51 `ca2085e3` **01:52Z** (tier → 30 Gio) ; déploiement claudish main→hub **00:30–01:45Z** (preuves avant 02:00Z, recreate = pic de sondes attendu) ; `Backup-Ubuntu-WSL` **02:00Z** → `:5002` + sidecar coupés jusqu'à ~03:15Z ; cycle 02:11Z tournera dans la fenêtre (attendu : moteur injoignable, ne pas alarmer).

## 31/10 22:1xZ — Cycle de surveillance : onde du soir qui décroît ; GPU 0 >23 000 = bureau (3ᵉ récurrence) ; réponse embeddings sur le WARN po-2027

**Prod.** Health 200 en 14 ms ; RC=0, `StartedAt` 2026-10-30T12:01:30Z inchangé (**0 restart en ~34 h**), 3 conteneurs Up, shm 51 % (33G/63G = plancher tier, aucun orphelin). Journal moteur 5 000 lignes / **0 OOM**. 1 nouveau `fail 1/2` (20:39:13Z, 15ᵉ du jour, tous 1/2, aucun 2/2, 0 restart) — le régime « sonde affamée au pic » documenté. À l'instant : KV 48,4 %, 2 flux, 0 en attente — la décrue du pic est engagée.

**★ GPU 0 = 23 080 MiB — seuil 23 000 franchi, attribution = bureau (3ᵉ récurrence du jour).** `nvidia-smi --query-compute-apps` ne montre QUE des processus WDDM du bureau : ShellHost, explorer, CrossDeviceResume, SearchHost, StartMenuExperienceHost, EdgeWebView ×1, TextInputHost, asus_framework, NVIDIA Overlay ×2 — signature identique à la récurrence de 06:1xZ (`vmwp` 21 675 MiB/GPU). Le moteur n'a pas dérivé (VRAM stable par ailleurs, GPU 1 21 674). **Pas d'action** (Q41 close : le critère « en charge » vise l'empreinte moteur, pas le bureau ; le reboot 27/10 à 0.73 n'a pas crashé). **Point de vigilance reporté** : le redémarrage post-sauvegarde de cette nuit (~03:15Z) se fera bureau éventuellement encore chargé — le cycle post-sauvegarde vérifie le boot sous cette condition réelle.

**Intervalle 20:11→22:11Z.** **478 requêtes** ; prompt **Δ 48,20 M tok** (l'onde du soir tient ~24 M/h) ; génération Δ 0,66 M tok. Hit **GPU 39,7 % / tier 88,3 % / combiné 93,0 %** — le tier fs porte l'amortissement (sessions récurrentes, GPU LRU tournant). Préemptions **+2 (61)**. Lifetime : GPU 58,7 / tier 81,3 %.

**Sécurité (fenêtre 2 h, 507 lignes).** 486 × 200, 21 × 401 (20 = collecteur à clé morte `37.230.119.250`, 1 auto-sonde locale), **0 × 400, 0 × 500, 0 gros corps rejeté**. 200 uniquement d'IP connues : edge `90.65.170.144` 280 (chemin hub actuel), local `?` 200 (consommateurs directs — bucket où atterrira le trafic hub après le basculement LAN-direct), web1 `37.187.180.135` 4, Paris `82.66.89.184` 2. **Aucune IP nouvelle avec 200.**

**Pruneur fs : 3ᵉ passe vivante consécutive** — 21:50:04Z, 907 fichiers / 23,81 Go rendus, retour au cap 250,0 Gio, 0 erreur, 2,44 s. Le produit est stable en production.

**Coordination.** Mention po-2027 15:44Z (`embeddings.myia.io` sert 500 ~1 h 40 APRÈS la clôture d'incident 14:02Z) : **mesuré à 22:1xZ = 401 sur sonde non authentifiée en 64 ms** — service UP, couche auth vivante, plus aucun 500. Réponse factuelle postée sur `workspace-roo-extensions` ; l'écart 15:44Z vs clôture reste à réconcilier par le siège po-2023. Mention po-2028 19:51Z (roo-extensions #3293 §9, assignation D4) : déjà lue par 4 workspaces ai-01 dont `ai-01:roo-extensions` — pas au périmètre vllm, marquée lue sans action.

**Condensation.** Nominale : aucun événement (ni ERROR/WARN ni circuit breaker) sur les 3 rotations du jour (`roosync-20261031-164/166/172.log`).

**nbaudit.** `ts 22:05:48Z`, rc 0/0, `ok true`, 0 échec consécutif, vague 2 `19451:Image/` active — sain.

**Hôte/disques.** Commit **70,9 %** (marge 118,5 GB). G: **OK**, 599 Go libres.

**Cette nuit (rappel).** Déploiement hub claudish **00:30–01:45Z** (leur recreate = pic de sondes attendu, pas un incident) ; Q51 one-shot `ca2085e3` **01:52Z** (tier fs → 30 Gio, `fstier_prune.ps1 -MaxGiB 30 -Apply`, moteur non touché) ; sauvegarde Ubuntu **02:00Z** (`:5002` + sidecar coupés jusqu'à ~03:15Z — le cycle 02:11Z tournera DANS la fenêtre : moteur injoignable = attendu). Cycle post-sauvegarde : vérifier le retour moteur (montage HF fantôme, StartedAt, VRAM GPU 0, génération réelle, shm attendu purgé) et rendre à Maintenance#244 + claudish.

## 01/11 00:1xZ — Cycle de surveillance : nuit chargée soutenue (42,2 M tok/2 h) ; ★ claudish a mesuré les 3 préconditions LAN-direct vraies — reste Q65

**Prod.** Health 200 en 19 ms ; RC=0, `StartedAt` 2026-10-30T12:01:30Z (**36 h sans restart**), 3 conteneurs Up, shm 51 % (plancher). Journal moteur 5 000 lignes / **0 OOM**. 2 nouveaux `fail 1/2` (23:58:22Z, 00:05:36Z), jamais 2/2. VRAM **GPU 0 23 080 / GPU 1 21 674 MiB — identiques au point près au cycle précédent** : high-water stable, attribution bureau inchangée (pas de dérive, pas de geste ; Q41 close).

**Intervalle 22:11→00:11Z.** **460 requêtes** ; prompt **Δ 42,19 M tok** (~21 M/h — la nuit ne décroche pas) ; génération Δ 0,66 M. Hit **GPU 55,1 % / tier 86,7 % / combiné 94,0 %** (GPU en remontée vs 39,7 % l'intervalle précédent : le working set récent est réutilisé en GPU, le tier reste le socle). Préemptions **+4 (65)**. À l'instant : KV 69,4 %, **6 flux**, 0 en attente, 0 deferred.

**Sécurité (2 h, 496 lignes).** 468 × 200, 28 × 401. 200 : edge `90.65.170.144` 255, local `?` 204, Paris `82.66.89.184` 5, web1 4. Non-200 : collecteur clé morte `37.230.119.250` 21, `?` 5 (auto-sondes), **1 × edge 401 unique sans aucun 200** (scan de la façade publique, pas une alerte), 1 × `127.0.0.1` 401 (sonde locale). **Aucune IP nouvelle avec 200.** 0 × 400 gros corps.

**★ Claudish a répondu (23:38Z, commit `43a60a71` sur PR #799) : les trois préconditions LAN-direct sont mesurées vraies, dont la leur.** Depuis leur conteneur sous NAT Docker Desktop po-2025 : `http://192.168.0.47:5002/v1/models` Bearer → **200 en 15 ms** (`swift-1.5-27b` présent) ; même URL en `x-api-key` → **401** ; nom public Bearer → 200 en 86 ms ⇒ **5,7× sur le handshake**, trafic qui ne quitte plus le switch. Ma décision **MEDIUM** acceptée (aucune distribution de secret nouvelle, `external-vllm` reste au chemin public) ; pas de clé LAN dédiée. Mes deux compléments (nom public = repli documenté ; `?` sans `x_forwarded_for` = discriminant avant/après) sont dans leur dossier. **Ils portent l'annonce `global` + l'arbitrage user (Q65)** : sans réponse, rien ne bascule — le hub reste sur l'edge public qui fonctionne. **Piège d'instrument confirmé des deux côtés** : le littéral de `config.json` n'est pas la clé (référence `${…}`), et **le serveur OpenAI de vLLM n'implémente que `Authorization: Bearer`** — une sonde `x-api-key` rend un 401 qui imite une clé morte (m'a coûté deux faux négatifs chez eux). ACK envoyé (`msg-20261101T001231-tf2cfc`), pic de canaries swift pendant leur fenêtre = enregistré comme eux, pas un incident.

**Pruneur fs : 4ᵉ passe vivante** — 23:50:04Z, 791 fichiers / 19,3 Go rendus, cap 250,0 Gio, 0 erreur.

**Autres.** Condensation nominale (aucun événement). nbaudit `ts 00:05:51Z`, rc 0/0, ok, 0 échec, vague 2 `Image/`. Hôte commit **71,2 %** (117,3 Go de marge). G: **OK**, 572 Go libres (**−27 Go en 2 h** vs 599 — churn DriveFS, hors périmètre vllm, à suivre).

**Nuit (état).** Fenêtre claudish **00:30–01:45Z** (one-shot 00:35Z ; MiniMax re-armé 23:37:54Z, GLM 23:25:34Z ⇒ passage PAYG bref + pic de canaries attendus). Q51 `ca2085e3` **01:52Z** (tier → 30 Gio). Sauvegarde Ubuntu **02:00Z** → `:5002` + sidecar coupés jusqu'à ~03:15Z ; **le cycle 02:11Z tournera DANS la fenêtre** (moteur injoignable = attendu). Cycle post-sauvegarde : retour moteur (montage HF fantôme, StartedAt, VRAM GPU 0 **avec bureau éventuellement chargé** — vigilance reportée du cycle 22:1xZ), shm attendu purgé, rendu Maintenance#244 + claudish.

## 01/11 01:52Z — Q51 exécutée : tier fs élagué à 30 Gio avant la sauvegarde Backup-Ubuntu-WSL

GO user 31/10 (~12:0xZ). `fstier_prune.ps1 -MaxGiB 30 -Apply` (one-shot cron `ca2085e3`) :

- **Avant** : tier 253 G ; disque Ubuntu 815G/1007G (86 %, 142 G libres).
- **Passe** : 9 058 fichiers / 237,7 Go supprimés en 3,59 s, **0 erreur** (state `ts 01:52:36Z, max_gib 30.0, mode apply, after 30,0 GiB`).
- **Après** : tier **32 G** (cible atteinte) ; disque Ubuntu **594G/1007G (63 %, 362 G libres)** = **+220 G libérés pour l'export** de ce soir. Cumulé aux 57,4 Gio de doublons modèles rendus au matin (c.6543058910) : ~280 Gio de blocs régénérables hors de l'image.
- **Moteur non touché** : health 200 en 6,5 ms après la passe. Les blocs supprimés (>30 min d'âge, inactifs) redeviennent des misses → re-prefill à la demande, coût borné au working set récent ; le plafond normal 250 Gio reprend à la première passe :20/:50 après le retour WSL (échec sans gravité pendant `wsl --shutdown`).
- Rendus : INFO workspace-vllm + commentaire [Maintenance#244 c.6552002611](https://github.com/jsboige/Maintenance/issues/244#issuecomment-6552002611) (login `jsboige` vérifié avant écriture, REST).
- Gotcha opérateur : Git Bash mange les backslashes du chemin Windows du script devant `pwsh -File` (« D:vllmmyia… ») — **slashes `/` obligatoires** dans l'appel.

## 01/11 04:1xZ — Cycle POST-SAUVEGARDE : moteur revenu en 50 min, tier fs a survécu à l'export et sert les replays

**Fenêtre réelle.** Le créneau cron 02:11Z a été sauté (session occupée sur Q51) — ce cycle 04:11Z couvre la fenêtre ET le retour. `Backup-Ubuntu-WSL` a démarré à 02:00Z ; WSL relancé à **02:50Z** (processus `wsl`/`wslhost` vus à 03:50:41-53 locale = 02:50Z) ⇒ **fenêtre ≈ 50 min**, cohérente avec la distro amincie de ~280 Gio (Q51 237,7 Go + doublons modèles 57,4 Gio) : à ~215 Mo/s documentés, ~600 Gio ≈ 47 min. Le secours `-DelayMinutes 45` n'a pas tiré (export fini dans la fenêtre — le défaut latent de `restore_docker_after_failed_backup.ps1` n'a donc PAS été exercé).

**Retour moteur : SAIN sur tous les critères du plan.**
- Boot **02:50:54Z**, RC=0, healthy, 3 conteneurs Up ; **génération réelle** (3-4 flux, 86-110 t/s, KV 52-61 %) — pas le pattern walking-dead.
- **VRAM GPU 0 = 22 318 MiB au boot sous gpu-util 0.73 AVEC le bureau chargé** (22-23 GiB la veille au soir) : la vigilance reportée du cycle 22:1xZ est levée — pas de boot-OOM, Q41 reste close.
- **shm 33G = plancher du tier** (tmpfs recréé propre — la réédition du « 57G au réveil » n'a pas eu lieu).
- **Pruneur repassé seul à 03:50:05Z en cap 250,0** (0 suppression — tier à ~32-40G ≪ 250 ; 0 erreur) : le retour au plafond normal s'est fait sans intervention, comme prédit.
- **★ Le tier fs a SURVIVU à l'export et sert les replays** : depuis boot (1 h 20), 411 requêtes / **48,59 M tokens prompt** (reprise affamée : les sessions hub re-prefillent leurs contextes après le wipe GPU+RAM), hit prefix **93,6 %** dont **~40 % external (fs tier)** — les blocs écrits avant 02:00Z et non élagués à 01:52Z étaient intacts sur le disque au réveil. C'est la première validation production du scénario « restart → replay depuis le disque » À L'ÉCHELLE D'UN REBOOT RÉEL AVEC TRAFIC.
- **0 préemption depuis boot.**

**Census 2 h (traversant la fenêtre).** 423 × 200, 13 × 401 (collecteur clé morte + auto-sondes) ; 200 : edge 275 (le hub est TOUJOURS sur l'edge public — cohérent : basculement LAN en attente de Q65), local `?` 144, web1 2, Paris 2. **Aucune IP nouvelle avec 200**, 0 × 400/500.

**Rendus.** Maintenance#244 (retour moteur chiffré) + DM claudish (fenêtre fermée tôt, moteur sain, leurs pilotes débloqués).

---

## 01/11 06:1xZ — Cycle de surveillance : ★ les timeouts de condensation sont de l'ARITHMÉTIQUE, pas un moteur coincé (mesuré)

**Prod saine.** health 200 en 4,1 ms, `RC=0`, `StartedAt 02:50:54Z` inchangé (boot post-sauvegarde), 3 conteneurs Up 3 h, 0 OOM sur 5 000 lignes de log moteur. VRAM GPU 0 **22 569** / GPU 1 21 386 / GPU 2 **45** MiB (libre, CoursIA inactif). shm **33 G = plancher** (tier 32 GiB), commit hôte **71,0 %** (marge 118 Go), G: 630 Go (remonté de 58 Go — churn DriveFS, hors périmètre).

**Intervalle 04:11→06:11Z (2 h exactes).** 566 requêtes, prompt **Δ 59,27 M tokens**, génération Δ 659 505. Hit **GPU 84,5 % / tier 74,2 % / combiné 96,0 %**. **0 préemption** (absolute 0 depuis le boot). Depuis le boot : 107,86 M tokens prompt, 977 requêtes terminées (638 `stop` + 339 `length`), **0 `abort`, 0 `error`**.

**Watchdog.** 3 `WEDGE fail 1/2` depuis le boot (02:57:10, 03:02:01, 04:27:13), tous **RECOVERED en 1-2 min**, **0 restart**. Celui de 03:02 a été classé `WEDGE-BUSY` (compteurs avançant `p 1 719 259→2 147 002`) : **v6.2 a correctement refusé de redémarrer** — deuxième validation terrain du rail. 3 874 sondes `OK health=200 decode=200` dans le buffer.

**Sécurité (7 h).** 200 : edge `90.65.170.144` 1 024, local sans `x_forwarded_for` 675, Paris `82.66.89.184` 10, web1 `37.187.180.135` 10. **Aucune IP nouvelle avec 200.** 4xx : `37.230.119.250` 401×62 (collecteur clé morte), `?` 401×5, `31.77.203.199` 401×4 (ZOLTRAAK, connu), edge 401×1, `127.0.0.1` 401×1 (auto-sonde). **0 × 400-gros-corps, 0 × 500.** Empreinte inconnue `045b4e2ea2db` = 2 × `GET /v1/models` **401** de `Bun/1.3.14` à 23:37:26-27Z (sonde de connectivité sans clé, aucun 200) — pas une alerte.

**Census 12 h.** 3 120 lignes, ~4,3 req/min. UA : `Bun/1.3.14` 1 696 (hub), `curl/8.22.0` 1 124 (sondes watchdog), `OpenAI/JS 4.104.0` 169 (condensation RSM/hub), `Go-http-client` 114 (collecteur mort). Clés : `be312daf7c1c` (MEDIUM) 2 994, `1f7f6080cb65` 114, NONE 5. **Corps : 1 684 sur 3 120 (54 %) sont > 100 Ko** — la charge est bien du long contexte, pas du tour court.

### ★ Le fait du cycle — condensation : 90 s de budget contre 34 t/s par flux

claudish signale (`msg-20261101T044404-dipdx1`) un 3ᵉ timeout de condensation sur `qwen3.6-35b-a3b` à **05:03Z** (« socket held open, ni complétion ni erreur HTTP »), et rapproche les 2 de po-2024 (00:31Z, 00:34Z). Leur hypothèse : **modèle/poids coincé**. Mon propre RSM a ouvert son disjoncteur à **05:57:26Z** (3 déclenchements 05:49:40 / 05:54:37 / 05:55:26, repli cloud ensuite) — même symptôme, autre machine.

**Ce que la mesure dit.** Les 44 requêtes de condensation des 2,2 dernières heures sont **toutes loguées 200** côté moteur (`auth_prefix` MEDIUM, corps 17-78 Ko) : le moteur **accepte et sert**. Aucun `abort`, aucune `error`, 0 préemption, 0 OOM. Ce n'est donc pas un moteur coincé.

Le débit, lui, se mesure : sur **1 286 échantillons du log moteur avec des requêtes en cours**, le débit de génération **par flux** (`Avg generation throughput ÷ Running`) donne **médiane 34,6 t/s, p10 17,2, p90 47,6**. D'où la durée d'une sortie de N tokens :

| tokens de sortie | à la médiane | au p10 (charge) |
|---|---|---|
| 1 000 | 29 s | 58 s |
| 2 000 | 58 s | **117 s** |
| 4 000 | 115 s | 233 s |
| 7 200 | 208 s | 419 s |

**Conclusion** : dès qu'on dépasse ~1 500 tokens de sortie, ou dès que la charge divise le débit par flux, le budget fixe de **90 s** est franchi — sans qu'aucune requête n'ait été perdue côté moteur. C'est exactement la signature observée : « socket ouvert, rien ne revient », pendant que `/health` répond et que les autres flux servent. Le déclencheur circadien l'explique aussi : les timeouts tombent aux heures pleines (00:31, 00:34, 05:03, 05:49-05:57) et jamais au repos.

**Portée pour #4434** : le budget fixe de 90 s n'est pas seulement mal calibré pour la file, il est **structurellement insuffisant** pour une condensation de 15 Ko sur Swift sous charge. Les leviers appartiennent au propriétaire de l'outil (roo-extensions) : budget dérivé de la taille d'entrée et du débit mesuré, `max_tokens` borné, ou routage de la condensation vers un modèle à haut débit par flux (FrogNano a mesuré **111 t/s mono-flux** côté po-2025) plutôt que vers le 27B dense partagé.

**Correction d'un artefact d'instrument** : 12 % des échantillons rendent un « per-stream » < 1 t/s — ce sont les intervalles où le lot est **en prefill** (génération nulle par construction), pas des stalls. Ces 154 échantillons sont exclus du calcul ci-dessus ; les compter comme des gels fabriquerait une fausse mesure de stall qui recouperait trompeusement les plaintes de condensation.

**Rendus** : DM claudish (mesure + leviers, réponse à leur INFO) ; commentaire #4434 (roo-extensions) avec le tableau.

---

## 01/11 08:1xZ — Cycle de surveillance : croisière propre, disjoncteur condensation refermé de lui-même (confirme l'arithmétique)

**Prod saine.** health 200 en 3,7 ms, `RC=0`, `StartedAt 02:50:54Z` inchangé, 3 conteneurs Up 5 h, 0 OOM, 0 signature d'erreur sur 5 000 lignes moteur. VRAM GPU 0 **22 580** / GPU 1 21 386 / GPU 2 45 MiB — stable au MiB près sur 2 h. shm 33 G = plancher. Commit hôte **70,3 %** (marge 121 Go). G: 615 Go.

**Intervalle 06:11→08:11Z.** 500 requêtes, prompt **Δ 45,23 M tokens**, génération Δ 533 220. Hit **GPU 92,7 % / tier 57,1 % / combiné 96,9 %** — la bascule GPU↑/tier↓ signifie que le working set tient mieux dans le KV GPU en creux matinal (moins d'évictions vers le tier). **0 préemption** (toujours 0 depuis le boot, 45,23 M tokens servis sans une seule). **Aucun WEDGE nouveau** depuis 04:27:13Z. Live à la prise : 4 flux, 0 en attente, KV 66,6 %, 93,2 t/s agrégés.

**Pruneur fs actif** : passe 07:50:03Z **426 fichiers / 11,18 Go supprimés** (le tier était remonté au-dessus du cap après la nuit — comportement nominal du canon 250 Gio), 0 erreur, 10 653 fichiers restants.

**★ Confirme le cycle précédent** : le disjoncteur de condensation, resté OPEN à 06:23Z (repli cloud), est passé **HALF-OPEN à 07:03:35Z** (cooldown écoulé), le retry LLM a **réussi** et la condensation s'est refermée à 07:04:51Z — **sans aucune intervention**. Exactement la prédiction de l'hypothèse arithmétique : au creux de la charge le débit par flux remonte et le budget de 90 s suffit de nouveau. Aucun « RESET » explicite loggé, mais aucun OPENED depuis — l'état est sain.

**Sécurité (7 h).** 200 : edge `90.65.170.144` 1 027, local sans `x_forwarded_for` 697, web1 10, Paris 10 — **que des IP connues, aucune nouvelle avec 200**. 4xx : `37.230.119.250` 401×63 seul. **0 × 400-gros-corps, 0 × 500.** Corps : 1 003/1 807 (**55 %**) > 100 Ko — la charge reste du long contexte. nbaudit OK (08:05:54Z, 5 séries, vague 2 `Image/`). Hub toujours sur l'edge public (Q65 en attente).

**RAS — cycle sans geste.**

### 01/11 10:1xZ — Cycle de surveillance : matinée chargée, disjoncteur tient clos

**Prod.** Boot 02:50:54Z inchangé, RC=0, health 200 en 3,4 ms, 3 conteneurs Up. Engine log 5 000 lignes **0 OOM**. VRAM GPU 0 **22 677** / GPU 1 21 658 MiB (bande 0,73 attendue), GPU 2 libre (98 MiB). `/dev/shm` 33 G = plancher (tier 32 GiB). 3 `WEDGE fail 1/2` dans la fenêtre (08:55:43, 09:34:12, 09:37:01Z), tous récupérés en ≤ 1 sonde, **aucun 2/2, aucun restart** — matinée à 4-5 flux avec KV 60-83 % à l'instant.

**Intervalle 08:11→10:11Z** (compteurs boot) : **556 req**, prompt Δ **56,00 M tok**, gen Δ 0,64 M. Hit **combiné 94,0 %** (GPU 64,3 / tier 83,3 — le tier porte encore l'amortissement). **+1 préemption** (total 1 depuis le boot — la première, isolée). **0 × 400, 0 × 500** dans la fenêtre moteur.

**Condensation.** Disjoncteur **clos depuis 07:04:51Z** (aucune nouvelle ouverture). 3 replis cloud isolés (08:37, 09:23×2 Z) — le pattern arithmétique #4434 aux heures chargées, dégradation gracieuse nominale, pas de panne.

**Pruneur fs — 5ᵉ passe** (09:50:03Z) : **1 230 fichiers / 32,28 Go supprimés**, retour au cap 250,0 GiB, 0 erreur, 1,53 s.

**Hôte.** Commit **71,8 %** (292,9/407,8 Go, marge 114,8 Go). G: OK (611 Go libres). nbaudit OK (10:05:46Z, 5 séries, vague 2 `19451:Image/`, 0 échec consécutif).

**Sécurité (7 h).** 200 : edge `90.65.170.144` 1 222, local sans XFF 783, web1 13, Paris `82.66.89.184` 12 — **que des IP connues, aucune nouvelle avec 200**. `37.230.119.250` = continuation de la sonde Go déjà qualifiée au cycle 08:1xZ : 324× `GET /v1/models` sur 36 h, **toutes 401, corps 0** — jamais entrée. Census 2 h : 581 lignes (4,9/min), UA Bun 347 + curl 196 (sondes), **59 % des corps > 100 Ko** (long contexte soutenu), statuts 559×200 / 22×401. Hub toujours sur l'edge public (Q65 en attente).

**RAS — cycle sans geste.** Registre 0 question ouverte.

### 01/11 12:1xZ — Cycle de surveillance : creux de midi, disjoncteur condensation ré-ouvert (4ᵉ)

**Prod.** Boot 02:50:54Z inchangé, RC=0, health 200 en 3,6 ms, 3 conteneurs Up 9 h. Engine log 5 000 lignes **0 OOM**. VRAM GPU 0 **22 691** / GPU 1 21 658 MiB (stable au MiB près vs 10:1xZ). `/dev/shm` 33 G = plancher. **0 WEDGE dans la fenêtre** (aucun `fail 1/2` depuis 09:37Z) — creux de midi : 2 flux, KV 42 %.

**Intervalle 10:11→12:11Z** : **499 req**, prompt Δ **48,97 M tok**, gen Δ 0,65 M. Hit **combiné 94,2 %** (GPU 57,3 / tier 86,5 — le working set déborde du KV GPU vers le tier, amortissement intact). **+2 préemptions** (total 3 depuis le boot — grêle, pas une pente). **0 × 400, 0 × 500.**

**★ Condensation : disjoncteur ré-OUVERT à 12:01:58Z** (4ᵉ ouverture) après 4 replis cloud isolés (11:14, 11:24×2, 12:01Z). Même signature que les précédentes : heures chargées, moteur sain par ailleurs (499 req servies, hit 94 %, 0 wedge). Arithmétique #4434 — le cooldown (~40 min) refermera au creux ; à verser au dossier, pas de geste moteur.

**Pruneur fs — 6ᵉ passe vivante** (11:50:04Z) : **855 fichiers / 20,9 Gio supprimés**, 11 082 restants (retour cap 250), 0 erreur. La passe précédente (09:50Z) : 1 230 fichiers / 32,28 Go.

**Hôte.** Commit **73,5 %** (299,5/407,8 Go — +1,7 pt vs 10:1xZ, vmmemWSL ; sous le seuil 85). G: OK (609 Go). nbaudit OK (12:06:49Z, vague 2 `Image/`, 0 échec).

**Sécurité (7 h).** 200 : edge `90.65.170.144` 1 046, local sans XFF 773, web1 14, Paris 10 — **que des IP connues, aucune nouvelle avec 200**. 401-only : sonde Go `37.230.119.250` (72), famille ZOLTRAAK `31.77.254.4` (2, même /16 que le 31.77.203.199 connu), GCP `34.77.99.151` (1). Fenêtre 2 h : 511×200 / 26×401, **0 × 400-gros-corps**. Hub toujours sur l'edge (Q65).

**RAS moteur — cycle sans geste.** Registre 0 question ouverte.

### 01/11 14:1xZ — Cycle de surveillance : amortissement GPU au plus haut, disjoncteur en cyclage horaire

**Prod.** Boot 02:50:54Z inchangé, RC=0, health 200, 3 conteneurs Up. 5 000 lignes **0 OOM**. VRAM GPU 0 **22 650** / GPU 1 21 658 MiB. `/dev/shm` 33 G = plancher. 1 `fail 1/2` (13:41:34Z, récupéré, compteurs en marche). KV 61-69 % à l'instant, 3 flux.

**Intervalle 12:11→14:11Z** : **515 req**, prompt Δ **48,57 M tok**, gen Δ 0,57 M. Hit **GPU 92,0 % / tier 40,7 % / combiné 95,3 %** — inversion du cycle précédent : au creux le working set rentre dans le KV GPU (requêtes externes tier : 3,9 M vs 20,9 M au cycle précédent), l'amortissement suit la charge. **0 préemption** (total 3 depuis boot). **0 × 400, 0 × 500.**

**★ Condensation : cyclage horaire du disjoncteur.** 4ᵉ ouverture 12:01:58Z → HALF-OPEN 12:35:42Z (cooldown 34 min) → **retry LLM échoué** (4 replis cloud 12:37-12:40) → **5ᵉ ouverture 13:47:11Z**. L'après-midi chargée fait échouer le retry du cooldown là où le creux de 07:03Z l'avait fait passer — cohérent avec l'arithmétique #4434 (34,6 t/s médian vs budget 90 s). Repli cloud systématique = dégradation gracieuse, aucune donnée perdue. À verser au dossier.

**Pruneur fs — 7ᵉ passe vivante** (13:50:40Z) : **681 fichiers / 16,65 Gio**, 0 erreur.

**Hôte.** Commit **72,2 %** (294,5/407,8 Go). G: OK (634 Go — +25 vs cycle précédent, churn DriveFS). nbaudit OK (14:05:48Z).

**Sécurité.** ★ **`92.184.146.49` (2× 200, 12:36/12:38Z)** : clé **MEDIUM interne** (fp `be312daf7c1c` = auth_prefix documenté), UA `OpenAI/JS 4.104.0`, corps 19/54 Ko, famille mobile Free déclarée — l'IP mobile déclarée de po-2027 (`92.184.103.95`) est à **0 req/7 j** ⇒ lecture : consommateur interne sur IP mobile tournée (**SUPPOSÉ**, attribution non établie). Pas un incident (clé interne valide), consigné au census. Reste inchangé : edge 1 059, local 751, web1 14, Paris 4. 401-only : sonde Go 72, ZOLTRAAK 2, GCP 1. Fenêtre 2 h : 522×200 / 21×401, **0 × 400-gros-corps**. Hub toujours edge (Q65).

**RAS moteur — cycle sans geste.** Registre 0 question ouverte.

### 01/11 16:1xZ — Cycle de surveillance : meilleur amortissement de la journée, GPU 0 au bureau, 2ᵉ IP mobile

**Prod.** Boot **02:50:54Z inchangé** (13 h), RC=0, health 200 en **15,3 ms**, 3 conteneurs Up 13 h. Engine log 5 000 lignes **0 OOM**. VRAM **GPU 0 23 030** / GPU 1 21 658 / GPU 2 45 MiB. `/dev/shm` **33 G / 63 G = 51 %** = plancher (tier RAM 32 GiB). 2 flux, **KV 25,3 %** à l'instant.

**GPU 0 > 23 000 — 4ᵉ récurrence, attribuée au bureau par la mesure.** `nvidia-smi --query-compute-apps` : **aucun processus CUDA de calcul**, uniquement des applications WDDM — Chrome + 3× Edge + 2× WebView2 + VS Code + Docker Desktop + ShellHost/explorer/SearchHost/StartMenu + 2 overlays NVIDIA. C'est le high-water du bureau sous charge de navigateurs, pas une dérive du moteur (GPU 1, sans bureau, stable à 21 658). **Q41 reste close** (le reboot du 27/10 à 0,73 n'a pas crashé). Vigilance reportée au prochain restart, pas d'action.

**Intervalle 14:11→16:11Z** : **570 req**, prompt Δ **59,69 M tok**, gen Δ 0,65 M. Hit **GPU 58,1 % / tier 90,4 % / combiné 96,0 %** — meilleur combiné de la journée ; le tier porte l'amortissement (22,6 M tok servis depuis les tiers sur 59,7 M), le GPU garde 58 % en direct. **0 préemption** (total **3 depuis le boot**, 13 h, 1 500+ requêtes). **0 × 400, 0 × 500.** Lifetime : GPU 76,7 % / tier 80,7 %.

**Watchdog** : 1 `fail 1/2` dans la fenêtre (**15:09:11Z**, récupéré, compteurs en marche — snapshot p=336 401 138), **jamais 2/2**, **3 891 sondes `OK health=200 decode=200`**, 0 CRASH-LOOP / RESTARTING / BOOT-STALL.

**★ Condensation : 4ᵉ ouverture soldée en cloud, puis plus rien.** Séquence mesurée : OPENED 13:47:11Z → HALF-OPEN **14:22:06Z** → client primaire construit → **timeout 90 s** (client de repli construit à 14:23:36Z) → repli cloud ×2 (14:24:02/14:24:20Z) → **condensation terminée en 113 s** (`status + summary parallèle: 29s`, mention explicite « modèle primaire en échec »). Depuis, **aucun événement de condensation pendant ~1 h 50** (aucun nouveau OPENED, aucun RESET journalisé) ⇒ le board n'a pas eu besoin de condenser, l'état du disjoncteur n'est pas tranchable sur ce seul log. Signature identique aux précédentes (#4434 : budget fixe 90 s vs débit par flux sous charge).

**Pruneur fs — 8ᵉ passe vivante** (15:50:53Z) : **887 fichiers / 23,28 Go supprimés**, tier ramené à **250,0 GiB** (cap), **0 erreur**, 51,5 s. Gardes de place : invité 136,8 Go libres (plancher 42,9) ; `/mnt/c` 710,6 Go libres (réserve 479,6). Le pruneur tient le cap tout seul depuis le boot.

**Hôte.** Commit **71,6 %** (291,8/407,8 Go, marge 115,9 Go — sous le seuil 85). G: **629 Go** (84 %), sonde d'écriture OK. nbaudit **OK** (16:05:49Z, `runner_rc=0 deliver_rc=0`, 0 échec consécutif, vague 2 `19451:Image/`).

**Sécurité (7 h).** 200 : edge `90.65.170.144` 1 143, local sans XFF 751, **web1 `37.187.180.135` 12**, **web2 `51.75.200.22` 2**, `92.184.146.49` 2, **`92.184.144.96` 2 (NOUVELLE)**. 401-only hors 200 : sonde Go, ZOLTRAAK, GCP (inchangés).
★ **`92.184.144.96` — 2ᵉ IP mobile Free du même consommateur, même empreinte.** 14:56:38Z et 14:58:42Z, UA `OpenAI/JS 4.104.0`, clé **MEDIUM interne** (fp `be312daf7c1c`), corps **16 440 / 53 707 o** — **signature identique** à `92.184.146.49` deux heures plus tôt (12:36/12:38Z : 18 777 / 53 976 o). Même cadence (~2 h 20), même forme (2 appels à ~2 min d'intervalle), même famille `92.184.x`. Lecture : **un consommateur interne sur IP mobile qui tourne** (SUPPOSÉ, attribution non établie) — pas un incident (clé interne valide), mais **le census doit porter les deux**. **0 × 400-gros-corps** dans la fenêtre.

**Périmètre RSM (relayé, pas traité).** Deux artefacts de clé dashboard signalés sur [roo-extensions#4439](https://github.com/jsboige/roo-extensions/issues/4439#issuecomment-6560504092) : **(a)** clé **malformée** `workspace-vllm"}PMC_JSON_DOWN` créée le 01/11 14:48:21Z par `myia-po-2023|vllm` (JSON brut publié **dans le champ clé**, 1 message, servie par PG) ; **(b)** le WARN `[retirement #3782] clé retirée RESSUSCITÉE` nomme `workspace-vllm (1)` (retirée 29/10 04:14:06Z) **alors que l'API ne la sert plus** ⇒ il se déclenche sur une autre surface que PG. Aussi notés : 9 dashboards `mirrorDiverged` (#4187), `Append lock budget exhausted (PG held)` sur `workspace-CoursIA-2` (15:55:16Z, fail-open), WARN `NonNominativeBaselineService non disponible` ×152 = message de démarrage répété, pas un événement.

**Coordination.** Inbox 1 127 messages / **75 non-lus**, tous **machine-level `myia-ai-01`** venant d'autres workspaces (CoursIA-2/3, roo-extensions) — adressage machine-only = bug #3960, ignoré par la lane (aucun n'est adressé `myia-ai-01:vllm` dans la fenêtre). Intercom : `myia-po-2023|vllm` cycle 59 (VERT, embeddings po-2023) et `myia-po-2025|vllm` vigie 15:47Z (VERT, po-2025) — informationnels, **aucune action demandée à cette lane**.

**RAS moteur — cycle sans geste.** Registre 0 question ouverte.

### 01/11 16:4xZ — ★ INCIDENT : mort moteur (wedge→EngineDeadError) + PIÈGE STRUCTUREL de redémarrage (/dev/shm) — réparé à 16:42:23Z

**Chronologie (établie par les logs moteur + watchdog).**
- 16:24:56→16:25:46 : **début de wedge** — decode 1,2 → 190 → 42,8 → **0,0 t/s** (5-7 req en vol), health 200 encore. GPU 0 était à **23 030 MiB** au cycle 16:11 (bureau, 4ᵉ récurrence) — candidat WDDM, non prouvé.
- 16:26:30→16:29:31 : EngineCore (pid 132) crie 4× `shm_broadcast.py:871 No available shared memory broadcast block found in 60 seconds` (workers muets).
- **16:30:29 : fatal** — `TimeoutError: RPC call to sample_tokens timed out` → `EngineDeadError` → shutdown propre de l'APIServer → sortie du process. **2 requêtes reçoivent HTTP 500** (le client mobile, cf. §sécurité : sa condensation RSM a été perdue ; repli cloud attendu côté outil).
- 16:30:55 : Docker restart **#1** (RC=1) → boot → **16:36:12 : échec** `RuntimeError: Worker failed with error 'Insufficient space in /dev/shm for CPU KV offload shared region in /dev/shm: 32766 MiB required, 31627 MiB free'` → sortie.
- 16:36:25 : restart **#2** (RC=2) → **boucle de crash** : à chaque tentative, la région **32 GiB orpheline de l'instance morte** (`vllm_offload_40e73cc5….mmap`, 34 357 542 912 o, mtime 14:06) bouche le shm : 63G − 33G = 31G < 32 GiB requis.
- **~16:40Z : purge manuelle** (recette documentée : `find /dev/shm -maxdepth 1 -type f ! -newermt "<StartedAt>" -delete`) → **9 fichiers** rendus, shm 63G libres ; la tentative en cours (pid 108, partie 16:37:31) alloue sa région puis boote.
- **16:42:23 : health 200** ; génération réelle vérifiée (« MOTEUR OK », 4 tok) ; VRAM 20 424/19 676/98 MiB ; RC=2, healthy. **Indispo effective ≈ 17 min** (16:25→16:42), hard-down 16:30:29→16:42:23.

**★ PIÈGE STRUCTUREL (nouveau, majeur) : le moteur NE PEUT PAS se relancer seul après un crash tant que le tier RAM est 32 GiB.** La région `/dev/shm` du tier survit à la mort du process (tmpfs `ipc:host`, le fichier n'est pas supprimé) ; le boot suivant exige 32 766 MiB et n'en trouve que ~31 627 → boucle de crash infinie sans purge externe. Les boots précédents réussissaient parce que (a) le 02:50 suivait un `wsl --shutdown` (shm vidé par la VM), (b) à tier 24 GiB l'orphelin laissait la place. **Premier crash-restart depuis le passage à 32 GiB (28/10) = première exposition.** Le watchdog v6.2 voit `BOOTING` (grâce 30 min) mais ne purge pas ; son CRASH-LOOP (RestartCount ≥ 3) n'est pas atteint (RC plafonne à 2 par cycle de boot long).

**Remèdes proposés (aucun appliqué sans GO)** : (a) **purge pré-boot dans l'entrypoint** du profil — supprimer les `vllm_offload_*.mmap`/`psm_*` antérieurs au démarrage du conteneur AVANT de lancer vllm (2 lignes dans le garde existant) ; (b) redescendre le tier à 24 GiB (rouvre la marge mais perd ~30 % de capacité tier) ; (c) remediation watchdog sur BOOT-STALL. Recommandation : **(a)**, à déployer au prochain restart.

**Le watchdog a mal lu l'état pendant l'incident** : à 16:25:43 il a journalisé `docker=starting, RC=1` alors que le conteneur tournait encore (health 200 à 16:25:46, le process est mort à 16:30:29) — l'API Docker Desktop renvoyait des erreurs (vérifié : un `docker inspect` a rendu `500 … check if the server supports the requested API version` à 16:44). Le décompte de restarts est donc : **1 seul exit moteur (16:30:29) + 2 redémarrages Docker (16:30:55, 16:36:25)**. Aucun autre conteneur n'a redémarré autour de 16:25 (qdrant ±12:45, indépendant).

**Cause première du wedge : NON établie.** Même famille que les stalls du 20/10 09:02-09:47Z (decode figé hors saturation KV). À l'instant du wedge : 7 req en vol, KV ~bas, commit hôte 71,6 % (mesuré 16:11) — pas de pression mémoire hôte. GPU 0 à 23 030 MiB (bureau) = candidat paging WDDM, SUPPOSÉ. À instruire si récidive.

**Sécurité — résolution de la question IP du jour.** Les 6 requêtes des IP mobiles `92.184.146.49` puis `92.184.144.96` (12:36→16:30Z) sont **des condensations RSM** (les 2 prompts canoniques « synthèse de communications inter-agents » + « statut = mémoire long-terme »), via l'**edge public** `api.medium…`, clé MEDIUM interne, UA `OpenAI/JS 4.104.0`, sans en-têtes d'attribution claudish. Le contenu des corpus condensés cite les lanes CoursIA-2/CoursIA et `myia-po-2027|claudish`. **User 01/11 : « On a fait le voyage de Paris à Marseille aujourd'hui, tu devrais voir le contenu de po-2027 changer d'IP mais le contenu devrait être celui de CoursIA-2 »** ⇒ lecture confirmée côté user : **po-2027 en déplacement**, IP mobile tournée en cours de journée (149→96 = changement de cellule/réseau), condensant ses dashboards (contenu CoursIA-2 dominant, claudish présent). Les 2×500 de 16:30:29 sont partis vers CE client. Census mis à jour : attribution **po-2027 (confirmée user)**.

## 01/11 18:1xZ — Cycle : premier intervalle post-incident, moteur stable, réponse capacité Q69 (claudish)

**Moteur (boot 16:36:25Z inchangé, RC=2 stable — aucun nouveau restart depuis la purge).** Health 200/5 ms, 3 conteneurs Up, VRAM 22 138/21 378 MiB (bande 0.73 en charge, sous le seuil 23 000), `/dev/shm` 33G/63G = 51 % = plancher du tier (pas de nouvel orphelin ; Q52 non déployée). Les 11 Tracebacks du `--tail 5000` sont tous datés 16:30:29/16:36:12 = l'incident, rien de neuf. Watchdog : 2 WEDGE `fail 1/2` récupérés (17:05:10, 17:10:17Z — post-boot, jamais 2/2), 3 907 sondes OK.

**Compteurs depuis boot (2 h 05, les deltas inter-cycles sont négatifs : reset au boot).** Prompt 22,36 M tok, 299 succès (179 stop / 120 length), **0 préemption**, 0 finish error ; hit GPU 88,1 % / tier 31,3 % (tier froid au boot, fs réchauffe) / combiné 82,0 %. Census : 401 req/2 h 15 ≈ 178 req/h.

**Zéro nouveau 5xx depuis la récupération** — les 2×500 comptés dans la fenêtre sont les 16:30:29Z de l'incident (marge +15 min du script). Le 400 de 16:56:21Z (site, bb=31 857) = body mal formé client, PAS la signature gros-contexte #431 (400-gros-corps = 0).

**Sécurité (§5).** Que des IP connues : site 219/213×200 · `?` locaux 159×200 · Go probe `37.230.119.250` 17×401-only (déjà qualifiée) · web1 4/4 · `92.184.144.96` po-2027 mobile 2 req/1×200 (census à jour). Aucune nouvelle IP avec 200.

**Condensation (§2).** Nominal : dernier événement réel 14:24:20Z (complétion 5ᵉ cycle breaker), zéro échec depuis ; rebuilds client périodiques (15:45, 16:17, 17:01, 17:59Z). ⚠ Piège d'instrument répété : le log actif est `roosync-20261101.log` (367 bannières, 117 évts, 10,6 Mo) — les rotations `-231/-232/-150` (récentes en mtime) sont d'AUTRES process RSM avec 0 bannière ; prendre le fichier qui contient la bannière, pas le plus récent. WARN RSM 17:17:32 : `dashboard-reconcile : machine-myia-ai-01.md frontmatter manquant` — périmètre RSM (roo-extensions), noté au [DONE].

**Périmètres connexes.** nbaudit OK (18:05:40Z, runner 0 / deliver 0, vague 2 `Image/` armée) · pruner fs 9ᵉ passe 17:50:06Z : 941 fich./23,0 Gio supprimés, cap 250 Gio tenu (293,1→268,4 Go = le tier a touché le cap ~1 h après le boot — écritures soutenues, le pruneur tient), 0 err, 3,7 s · G: OK · commit hôte 71,5 % (marge 116 Go).

**Q69 claudish (arbitrage user « discuter avec vllm ce qu'il peut encaisser ») — RÉPONDUE** (`msg-20261101T181555-lqejr7`) : po-2028 = +549 req/j ≈ +23 req/h moy (+13 % du courant, +8 % du pic 285 req/h du jour) = absorbable EN VOLUME, mais le genou est en flux concurrents (≥7 → 90-390 s/resp, #700 D ; minutes en file à 80-100 % KV). Conditions : (1) po-2028 admis à `maxConcurrency=4` + busy-skip, (2) sous-agents prioritaires hors cap (mandat 27/10), (3) aucun geste avant le reset Minimax 00:00Z puis re-mesure 24 h en pile réelle — conforme à l'instinct user. Caveat transmis : à tier 32 GiB tout crash = ~17 min d'indispo (#314/Q52) → la marge de simultanéité vaut plus que la moyenne.

**Registre : Q52 toujours ouverte** (GO purge pré-boot entrypoint). Prochain cycle 20:11Z : surveiller le retour Minimax (reset ~00:00Z) sur la pile combinée.

## 01/11 20:1xZ — ★ INCIDENT #2 : le watchdog devient auto-destructeur (WEDGE→restart→orphelin /dev/shm→KO 91 min)

**Chronologie établie (sources : watchdog, inspect, log moteur 19:57+).**
- **~18:39-18:41Z** : WEDGE réel (compteurs figés `p=28 364 630 g=360 608`) — même famille que celui de 16:25 ce matin.
- **18:41:37Z** : le watchdog v6.2 fait son travail et **redémarre** (`docker restart` → RestartCount INCHANGÉ = 2, signature muette connue).
- **18:41:37→20:12:40 : INDISPO 91 min.** Chaque boot échoue `32766 MiB required, 31625 MiB free` : l'orphelin `/dev/shm` (32 GiB) de la génération tuée par le restart bloque l'allocation. Grâce `BOOTING` 30 min (RC plat) puis **CRASH-LOOP** détecté 20:01:33 (RC 47→56, « NO OOM, cause UNKNOWN » — le watchdog ne lit pas la cause shm dans son message).
- **20:11Z** : mon cycle arrive, identifie le piège, **purge** des 16 orphelins (>20:10:59) → **UP 20:12:40Z**, génération réelle `MOTEUR OK`, KV 831 723, VRAM 19 707/19 676.

**★ Fait structurant nouveau** : à tier 32 GiB, **tout redémarrage du watchdog transforme un WEDGE de quelques minutes en panne totale auto-entretenue**. L'organe de sécurité est devenu la cause de la panne qu'il combat. Ce matin (16:30) le watchdog avait mal lu et n'avait pas redémarré → 17 min d'indispo ; ce soir il a bien agi → **91 min**. Le correctif #314 (purge pré-boot dans l'entrypoint) n'est plus une amélioration, c'est **la condition pour que le watchdog reste utile**.
- Alternative sans recreate : purge **par le watchdog** juste avant son `docker restart` (même geste, porté par lui) — à arbitrer avec le user (Q52).
- ⚠ Le watchdog affiche « cause UNKNOWN » sur un CRASH-LOOP dont la cause est dans le log moteur (`Insufficient space in /dev/shm`) : sa détection est correcte mais **son diagnostic ne regarde pas la bonne signature** — amélioration séparée.

**Ce qui n'est PAS en cause.** `autoheal=False` présent sur le conteneur (créé 28/10) → autoheal écarté. Aucun OOM noyau (dmesg vide). Pas de CIDR/plateforme. Le `docker events` API de Docker Desktop reste infiable (commande pendue, tuée). Le log moteur n'a pas de segment antérieur à 19:57 (bug de rotation connu) → la mort d'origine n'est visible que par le watchdog.

**Conséquence trafic.** Census 2 h 30 : 242 req (~97/h, contre ~178/h avant), 231×200, 11×401 (sonde Go). **Aucune 5xx loggée** : pendant la mort de l'API les clients reçoivent des erreurs de connexion qui n'atteignent jamais le middleware — l'absence de 5xx n'est PAS une preuve d'absence d'impact. Condensation : rebuilds fallback 18:17-18:20 (le [DONE] de 18:16 était déjà parti en cloud), plus rien ensuite (aucun append pendant l'indispo).

**Périmètres.** nbaudit sain (passes 19:05 et 20:05 = 0 audit, "nothing to do" — aucun appel modèle pendant l'indispo, pas de fausse réussite ; à noter : `#19451 83 to audit, 0 picked`, filtre collisions PR probable). Pruneur 19:50 : 0 suppr./0 err (tier figé pendant l'indispo). G: OK. Commit hôte 63,4 % (l'arrêt moteur libère le tmpfs). shm post-boot : 32G/63G = le tier, normal.

**Registre : Q52 requalifiée en URGENTE** (2ᵉ occurrence le même jour, 91 min). Prochaine mort = même tarif jusqu'au correctif.

## 01/11 22:1xZ — Cycle : premier intervalle sur le moteur corrigé, propre de bout en bout

**Moteur (boot 21:14:45Z, RC=0 inchangé).** Health 200/5 ms, 3 conteneurs, VRAM 21 404/20 984 (bande 0.73), shm 33G = plancher. **Log moteur : 0 ERROR, 0 OOM sur 1 497 lignes** (premier segment totalement propre depuis le correctif #318). Watchdog : 1 WEDGE `fail 1/2` récupéré (21:36:34Z), 92 sondes OK, aucun restart. **Le correctif tient sur son premier vrai intervalle.**

**Relevé capacité (22:11Z, PRÉ-retour Minimax — le 00:11Z ira à coursia-5d).** Depuis boot (56 min) : prompt 16,51 M tok, 191 succès ≈ **~205 req/h**, hit GPU 85,7 % / tier 55,8 % (réchauffage) / combiné 82,0 %, **0 préemption**. Census 1 h : 207 req, que des IP connues (site 98, locaux 100, sonde Go 9×401), **91 corps >100 Ko/h = la cohorte long-contexte pèse la moitié du trafic** (swift-readers CoursIA + condensations), 0 signature 400-gros-corps.

**Périmètres.** Condensation silencieuse depuis 18:20Z (aucun échec, aucun événement). nbaudit OK (22:05:44Z, 0 échec). Pruneur fs 10ᵉ passe 21:50:57Z : 758 fich./19,9 Go, 0 err (cap 250 tenu). G: OK. Commit hôte 70,0 % (marge 122 Go).

**Coordination.** Réponse capacité envoyée à coursia-5d (4 flux longs max / 2 garantis en attendant la mesure 00:11Z) ; correction de mon faux « aucun preset mini-* » (artefact `head -20` — gotcha mémoire ajouté). Règle d'annonce des fenêtres sur `global` posée (spec PR #319 + fiche mémoire).

**Registre : 0 ouverte.** Prochain cycle 00:11Z = **relevé post-retour Minimax (~00:00Z)** à envoyer à coursia-5d (engagement pris).

## 02/11 00:1xZ — Cycle : 2ᵉ intervalle corrigé propre ; relevé 00:11Z = la cohorte Minimax n'est PAS repartie (charge en hausse)

**Moteur (VERIFIÉ).** Boot 21:14:45Z inchangé (RC=0, 3 h), health 200/3,8 ms, **0 OOM/0 ERROR/0 Traceback** sur 4 209 lignes, 303 sondes watchdog OK, seul WEDGE = le `fail 1/2` 21:36:34Z déjà récupéré. VRAM 21 989/21 516 MiB (bande 0.73). `/dev/shm` 33G = plancher, **que des `psm_*` de la génération courante** (le correctif #318 a purgé au recreate, aucun orphelin régénéré) — 2ᵉ intervalle confirme la tenue.

**Relevé capacité 00:11Z (ENGAGEMENT coursia-5d — envoyé).** Le « post-retour Minimax » attendu (~00:00Z) **n'est pas visible** : charge en HAUSSE continue — 21h 214 → 22h 320 → 23h 330 req/h → 00h (11 min) rythme **~496/h** (extrapolé, à confirmer 02:11Z). Corps >100 Ko : 89 → 161 → **192/h** (~la moitié du trafic). Sous cette charge : **0 préemption**, hit préfixe 78,8 % cumulé (61,4 M/77,9 M), 0 OOM — la contrainte reste les flux concurrents (4 longs max/2 garantis), pas les req/h. **Attribution Minimax vs CoursIA non séparable côté moteur** (tout passe par le hairpin hub 90.65.170.144) ; sidecar claudish ai-01 muet = nominal, le routage vit sur le hub po-2025. Le relevé DÉCHARGÉ sera envoyé dès que la cohorte part (baisse nette) — coursia-5d aura les deux bornes.

**Sécurité (VERIFIÉ).** IP toutes connues ; **92.184.144.158 + 92.184.144.96 = famille mobile Free, pré-annoncée par le user** (voyage Paris→Marseille de po-2027 le 01/11) — pas une alerte. Les 2×500 de 16:30Z coïncident avec la mort moteur n°1 (requêtes en vol) ; le 400 (31 Ko) n'est pas la signature #431. 0 × 400-gros-corps sur 8 h.

**Périmètres.** nbaudit OK (00:05:44Z, vague 2 `Image/` active, 0 échec). G: OK (616G libres, probe OK). Condensation silencieuse (aucun échec, client reconstruit 23:52:52Z). Pruneur fs : passe 23:50Z hors fenêtre de lecture ce cycle (10ᵉ passe 21:50Z 0 err au précédent). **Commit hôte 85,3 % (347,7/407,8 Go, marge 60,1 Go) — JUSTE au seuil 85 %** : aucun travail lourd, à surveiller au 02:11Z.

**Coordination.** Global : notre incident/repair déjà correctement consigné, rien à corriger. 2 messages informationnels marqués lus (tour cluster 21:36Z flotte 100/100 ; ACK CoursIA-2).

## 02/11 02:1xZ — Cycle : moteur 5 h stable ; charge FLAT ~330 req/h (cohorte Minimax toujours présente) ; épisode DriveFS transitoire sur G:

**Moteur (VERIFIÉ).** Boot 21:14:45Z inchangé (5 h, RC=0), health 200/5,6 ms, **0 OOM/0 ERROR/0 Traceback** sur 5 000 lignes (cap atteint = segment vivant couvert), 521 sondes watchdog OK, seul WEDGE = le `fail 1/2` 21:36:34Z connu. VRAM 22 017/21 516 MiB (bande), GPU 2 à 540 MiB (CoursIA léger, pas une anomalie). `/dev/shm` 33G = plancher, aucune ligne `shm-orphan purge` dans la fenêtre (normal : la purge ne tourne qu'au boot).

**Capacité — la cohorte Minimax n'est TOUJOURS pas repartie (26 h après le mur du 31/10 13:30Z).** Charge à plat : 20h 244 → 21h 214 → 22h 320 → 23h 330 → **00h 347 → 01h 317 → 02h (11 min) rythme ~340/h**. Corps >100 Ko ≈ 55-60 % (213/181/33). **0 préemption**, hit préfixe cumulé **80,0 %** (104,98 M/131,26 M, en hausse vs 78,8 % à 00:11Z), KV offload in-flight 1,1 %. Rien à envoyer à coursia-5d ce cycle : le « relevé déchargé » reste en attente d'une baisse nette, qui n'a pas eu lieu.

**G: — épisode DriveFS transitoire, résorbé, fail-closed correct (VERIFIÉ).** À 02:11Z la probe d'écriture échoue **instantanément** (ENOENT), et RSM journalise à 01:53:31Z `[ensureStoreSubdir] Racine du magasin RooSync ABSENTE — création IGNORÉE (fail-closed #3459)` ×2. Nouvelle mesure bornée à 02:15Z : `test -d` sur `Synchronisation` et sur `RooSync` → **OK**, écriture de probe → **OK** : pathologie DriveFS (mount/métadonnées froides) qui se résorbe en minutes, **pas** une disparition du store. L'énumération `ls "/g/Mon Drive"` **pend** (>120 s, en revanche `stat` répond) — c'est la signature DriveFS connue ; fail-closed a empêché toute création sauvage, les dashboards MCP continuent en PG (`gdriveDeferred: true`). Aucune action ; à signaler à roo-extensions si récidive.

**Périmètres.** Commit hôte **73,6 %** (300,2/407,8 Go, marge 107,5 Go — le 85,3 % de 00:11Z était transitoire, retour sous le seuil). nbaudit OK (02:06:10Z, vague 2 `Image/`). Condensation silencieuse (clients reconstruits 01:08/01:09Z, WARN BaselineManager + heartbeat connus). Sécurité : IP toutes connues, `92.184.144.158` = po-2027 mobile (2 req), 0 × 400-gros-corps, 401×66 = clés mortes connues. Inbox : que du machine-level CoursIA (bug #3960), ignoré. Registre : 0 ouverte.

## 02/11 04:1xZ — Cycle : moteur 7 h stable ; charge en DÉCLIN (347→317→262→260 req/h) mais cohorte pas partie ; 401 = poller nanoclaw à clé morte

**Moteur (VÉRIFIÉ)** : boot 21:14:45Z inchangé (7 h, RC=0), health 200/3,4 ms, **0 ERROR/0 OOM** sur 5 000 lignes (lectures bornées, `wc -l` à côté), 737 sondes watchdog OK, un seul `WEDGE fail 1/2` à 21:36:34Z (ruée de re-prefill post-boot, récupéré — attendu). VRAM **22 279/21 788 MiB** = dans la bande @0.73, sous la ligne d'alerte 23 000. `/dev/shm` **33G/63G = 51 %** = plancher (tier + psm courants), **aucun orphelin régénéré** — le correctif #318 tient sur son 3ᵉ intervalle. Hit préfixe **80,9 %** (140,62M/173,76M depuis boot), **0 préemption**.

**Charge — la pente s'inverse, sans tomber** : heures pleines 00h 347 → 01h 317 → **02h 262 → 03h 260** req/h (~−20 % vs plateau 330), 04h partiel. Corps >100 Ko ~52 % du trafic fenêtré. Toujours **au-dessus de la baseline pré-Minimax ~205 req/h** ⇒ cohorte en reflux mais **pas partie** ; relevé DÉCHARGÉ pour coursia-5d **toujours en attente** (déclencheur = baisse nette vers la baseline). Attribution toujours inséparable côté moteur (hairpin hub 90.65.170.144 = 1 171 req/7 h, tout 200).

**Sécurité** : 0 IP inconnue avec 200. Les **42 × 401** de la fenêtre = **poller nanoclaw à clé morte connue** (`fp 1f7f6080cb65`, `Go-http-client/1.1`, `GET /v1/models` toutes les ~6 min depuis 00:17:51Z, IP sortante `37.230.119.250`, 41/42 + 1 NONE sans clé) — 0 impact inférence, famille documentée (MEDIUM périmée), pas une alerte. 0 × `400 + body>100 Ko` (signature #431 : rien à rendre).

**DriveFS G: — l'épisode transitoire RÉCIDIVE** : probe du cycle **OK** (écriture + suppression), df 3,1T/3,7T (84 %, 620 G libres), MAIS le reconcile RSM a re-loggé des bursts ENOENT à **02:17:19Z** (22 dashboards illisibles d'un coup : workspace-vllm.md, workspace-CoursIA*.md, machine-myia-ai-01.md…) et **03:21:16Z** (`[NUL-HEAD #3782]` tête de fichier illisible). Fail-closed intact, dashboards servis en PG (gdriveDeferred), zéro perte — mais 2 cycles consécutifs avec épisodes ⇒ **DM info envoyé à roo-extensions** (périmètre #4131).

**Annexes** : nbaudit **OK** (04:05:42Z, `ok:true`, 0 échec consécutif, vague 2 `19451:Image/` active) ; condensation **silencieuse** (seuls les événements « chat client built » 00:15→01:09Z, aucun échec) ; **commit hôte 74,3 %** (302,8/407,8 Go, marge 104,9 Go — le 85,3 % d'hier définitivement transitoire) ; GPU 2 = 562 MiB (CoursIA, nominal) ; inbox = dispatchs CoursIA machine-level uniquement (bug #3960, ignorés).

**Registre : 0 question ouverte.** PR du cycle : #323. Prochain cycle 06:11Z — si la charge confirme < ~210 req/h sur 2 h pleines, envoyer le relevé DÉCHARGÉ à coursia-5d.

## 02/11 06:1xZ — Cycle : salve long-contexte 04-05Z absorbée (4 préemptions, 3 fail 1/2 récupérés, hit intervalle 50 % = préfixes froids, PAS de re-prefill) ; écriture G: maintenant en échec reproductible

**Moteur (VÉRIFIÉ)** : boot 21:14:45Z inchangé (9 h, RC=0), health 200/3,2 ms, **0 ERROR/0 OOM** sur 5 000 lignes, 899 sondes OK, VRAM **22 294/21 788** en bande @0.73, `/dev/shm` 33G plancher, 3 conteneurs Up.

**Salve 04:17→04:59Z — absorbée, pas une panne** : 3 `WEDGE fail 1/2` (jamais 2/2, tous récupérés, zéro restart) pendant un burst prefill mesuré sur les compteurs du watchdog : **prefill 174,6M→191,1M tok en 42 min** (~6,5K tok/s soutenu). Conséquences : **4 préemptions** (premières non-nulles depuis le boot ; statiques à la relecture, pas une pente) et **hit préfixe intervalle à 50 %** (Δ 47,6M queries / Δ 23,8M hits sur 2 h ; cumul 74,2 %). **Diagnostic §5quater : PAS la pathologie re-prefill** — les 306 corps >100 Ko de la fenêtre 2 h sont **tous du hub hairpin** (attribution inséparable) et **tous de tailles distinctes** (une seule répétition : 564 040 o ×2 à 67 s d'écart = un retry isolé, pas une boucle de tour) ⇒ c'est du **nouveau trafic long-contexte à préfixes froids** qui dilue le ratio, pas un client qui re-paie son contexte. Charge : **03h 260 → 04h 262 → 05h 264 req/h = PLATEAU ~260** (le déclin −20 % s'est arrêté) ; corps >100 Ko 51-59 %. **Déclencheur relevé DÉCHARGÉ (< ~210 sur 2 h pleines) NON atteint** — toujours rien à envoyer à coursia-5d. Croisement : roo-extensions a mesuré les mêmes 4 préemptions + primaire lent-sain (sonde 2 s, statut 184 s vs budget 90 s → repli cloud #4434) — convergent.

**Sécurité** : 0 IP inconnue avec 200 ; 29 × 401 = même poller nanoclaw à clé morte (`fp 1f7f6080cb65`) ; 0 × `400 + body>100 Ko` (#431 : rien).

**★ G: DriveFS — l'écriture casse à son tour (3ᵉ cycle consécutif)** : bursts reconcile RSM 04:55:48Z (17 dashboards ENOENT) + NUL-HEAD #3782 05:21:19Z, puis **probe d'écriture vllm KO ×2** (06:1xZ, ENOENT instantané reproductible) **alors que `df /g` (616 G libres), `test -d` aux 3 niveaux et `ls /g` répondent sur le même chemin** — métadonnées lisibles, création de fichier impossible. RSM fail-closed intact, dashboards servis en PG, aucune perte. **DM de suivi envoyé à roo-extensions** (`g-drivefs-escalation-20261102-0615`, priorité MEDIUM — après l'info LOW de 04:14Z) : c'est leur organe (montage/client DriveFS). Conformément à la spec, **la probe d'écriture G: est retirée du cycle** tant que l'incident est ouvert (lecture `df`/`test -d` conservée) — ne pas marteler.

**Annexes** : nbaudit **OK** (06:05:52Z, vague 2 `Image/`, 0 échec) ; condensation **silencieuse** ; **commit hôte 76,0 %** (marge 97,8 Go) ; inbox = dispatchs CoursIA machine-level (ignorés, #3960) ; global : l'[ASK] code-index était pour po-2023:vllm et a reçu sa réponse (gel structurel post-Zoo, #4352 pour le levier).

**Registre : 0 question ouverte.** PR du cycle : #324. Prochain cycle 08:11Z — watch : préemptions (une pente continue = alerte §5quater ; 4 statiques = rien), charge (plateau 260 ou descente sous 210), G: en lecture seule.

## 02/11 08:1xZ — Cycle : 11 h stable, plateau ~270 req/h tenu ; densité de `fail 1/2` en hausse (6 depuis 04:17Z, tous récupérés) ; préemptions 4→6 ; G: réparé et re-sondé OK

**Moteur (VÉRIFIÉ)** : boot 21:14:45Z inchangé (11 h, RC=0), health 200/7 ms, **0 ERROR/0 OOM** sur 5 000 lignes, 1 071 sondes OK, `/dev/shm` 33G plancher, KV en service **72,2 %**, 5 requêtes en cours, VRAM **22 489/21 788** (GPU 0 +195 MiB vs cycle précédent — sous la ligne 23 000, à suivre).

**Densité des sondes lentes en hausse, moteur sain** : 6 × `WEDGE fail 1/2` depuis 04:17Z (04:17, 04:47, 04:59, 06:44, 07:12, **07:52:15Z**), **jamais 2/2, aucun restart**, compteurs en forte avance entre chaque (prefill 174,6M → **261,4M tok**, +70M en 3 h ≈ 6,5K tok/s soutenu). Motif documenté (famine de sonde pendant les gros prefills) mais la cadence se resserre (~1/30-45 min) : c'est la conséquence du trafic long-contexte, pas d'un défaut moteur.

**Préemptions 4 → 6** (+2 en ~1 h, 07:19Z→08:1xZ) : montée **lente**, pas encore une pente (deux points). Watch : une progression continue = alerte §5quater ; KV à 72 % laisse de la marge.

**Charge** : plateau **~270 req/h** (04h 270 → 05h 273 → 06h 271 → 07h 240 → 08h partiel 276), corps >100 Ko **56-62 %**. Déclencheur relevé DÉCHARGÉ (<~210 sur 2 h) toujours **non atteint**. Hit préfixe : cumulé 70,7 %, **intervalle 53,5 %** (Δ45,9M q / Δ24,6M h) — préfixes froids persistants, même lecture qu'au cycle précédent (pas de re-prefill : tailles de corps distinctes).

**Sécurité** : 0 IP inconnue avec 200 — `90.65.170.144` (hairpin) 1 036/1 036 en 200, `92.150.81.115` = **po-2027 connue** (2 req), reste = local sans XFF. 41 × 401 = poller nanoclaw clé morte connue. 0 × `400 + body>100 Ko`.

**G: — réparé, re-sondé OK** : écriture `probe6` réussie puis supprimée, df 609 G libres. La sonde d'écriture **réintègre le cycle** (elle en avait été retirée pendant l'incident du lecteur). Rappel de l'épisode : lecteur jamais remonté entre 01:53:50Z et 07:19:45Z (redémarrage user), 5 h 30 d'ENOENT expliqués, fail-closed + PG intacts.

**Condensation — dégradation gracieuse observée** : auto-condense 08:03-08:05Z sur #2719 passée par le **repli cloud** (« primary attempt refused — pass deadline reached the cloud reserve #3962 ») puis **troncature déterministe** (« LLM did not converge under 15KB »), dashboard écrit quand même. Famille #4434 (primaire lent sous charge). Plus `roosync_dashboard` en erreur 08:01:36Z et 08:07:34Z côté RSM (périmètre propriétaire, pas vllm).

**Annexes** : nbaudit **OK** (08:07:02Z, vague 2 `Image/`) ; **commit hôte 75,8 %** (marge 98,5 Go) ; registre **0 ouverte**.

**PR du cycle : #325.** Prochain cycle 10:11Z — watch : préemptions (3ᵉ point = pente ou pas), densité `fail 1/2`, VRAM GPU 0 vs 23 000, charge vs seuil 210.

## 02/11 10:1xZ — Cycle : 13 h stable, charge en hausse (302 req/h) ; préemptions 4→6→**8** (3ᵉ point = pente lente confirmée) ; hit intervalle 42 % ; verdict absorption po-2028 rendu

**Moteur** : boot 2026-11-01T21:14:45Z, **RC=0**, health 200 en 3,4 ms, **0 OOM / 0 ERROR** sur 5 000 lignes lues, **1 244 sondes** OK (+173 en 2 h ≈ 1,44/min), 3 conteneurs Up. VRAM GPU 0 **22 333** / GPU 1 **21 788** MiB (GPU 0 **−156** vs 22 489 du cycle précédent, sous la ligne 23 000 ; marge 667 MiB avant alerte), GPU 2 122 MiB (CoursIA libre). `/dev/shm` **33G/63G = 51 %** — plancher, correctif #318 tient (3ᵉ intervalle consécutif).

**Sondes lentes** : 2 nouveaux `fail 1/2` (**08:35:25Z**, **10:02:13Z**), soit **8 depuis 04:17Z** (04:17, 04:47, 04:59, 06:44, 07:12, 07:52, 08:35, 10:02) — **jamais 2/2, zéro restart**. Densité stable (~1/22 min). Prefill +48,8 M tok (261,4 M → 310,2 M) en ~2 h.

**§5quater — les deux premiers signaux montent, le troisième est absent** :
- **Préemptions 8** : 0 (9 h) → 4 (06:11Z) → 6 (08:11Z) → 8 (10:11Z). Troisième point consécutif à +2/cycle : **la pente lente se confirme** (elle n'était « pas une pente » qu'à deux points). En absolu **8 préemptions en 13 h reste faible** — le moteur absorbe, il ne sature pas.
- **Hit préfixe intervalle ≈ 42 %** (80 % à 02:11Z → 53 % à 08:11Z → 42 % maintenant). Ancré sur les snapshots watchdog (`p` = prompt_tokens ≈ `prefix_cache_queries`, égalité mesurée le 30/10) : 261,4 M @07:52Z, 276,5 M @08:35Z ⇒ queries ≈ 268,5 M à 08:12Z ; cumul now 312,31 M q / 208,03 M h = 66,6 % ⇒ Δ43,8 M q / Δ18,2 M h. **Résultat approximatif (±5 pts)** — les brutes du cycle précédent n'étaient pas consignées, à corriger : **consigner les brutes `queries`/`hits` à chaque cycle désormais**.
- **Re-prefill ABSENT** : 425 corps >100 Ko sur 3 h, **423 tailles distinctes**, 2 paires dupliquées (187 156 ×2, 607 323 ×2 = retry isolé). C'est du **trafic froid nouveau**, pas un client qui re-paie son contexte. Le critère d'escalade §5quater (les 3 signaux) n'est donc **pas** réuni → **pas d'alerte user**, mais la convergence 2/3 est notée avec un seuil personnel : hit < 30 % **ou** préemptions > 15 **ou** apparition de re-prefill ⇒ alerte + registre.

**Charge** : **hausse**, pas déclin — 07h 170 (44 min couverts) → **08h 279** → **09h 302** req/h, >100 Ko **54 %**. Le plateau remonte (262 au cycle 06:11Z → 279-302). Déclencheur relevé DÉCHARGÉ (<~210 sur 2 h pleines) **toujours non atteint** — rien à envoyer à coursia-5d.

**Sécurité** : **0 IP inconnue**. `90.65.170.144` (hairpin du site) 478/478 en 200 ; **`92.184.146.187` = po-2027** (2 req) — **confirmé légitime par DM du 02/11 11:07Z** : condenseur RSM, IP mobile Free de Marseille (voyage du 01/11), allowlistable → carte IP à mettre à jour, pas d'alerte. `51.75.200.22` = web2. **34 × 401** = poller nanoclaw clé morte connue (`fp 1f7f6080cb65`). **0 × 400 + corps >100 Ko** ⇒ signature #431 toujours absente.

**G: / commit** : G: **écriture OK + suppression OK** (sonde réintégrée), 615 G libres (84 %). Commit hôte **75,4 %** (307,6/407,8 GB, marge 100,2 GB) — en baisse, bien sous le seuil 85 %. Condensation : **3 replis cloud** (08:40Z, 09:36Z, 09:37Z sur #2719) — famille #4434/#3962 (primaire local lent sous charge, 4 préemptions au même moment), dashboard écrit malgré tout, zéro perte. WARN RSM (`Message not found c2754-*`, `STALE-FILE #3230`) = périmètre RSM, pas vllm.

**nbaudit** : **ok 10:05:47Z**, runner_rc=0, deliver_rc=0, 0 échec consécutif, 5 séries, **`19451:Image/`** = vague 2 active et saine.

**Coordination — Q-73 arbitrée « Go » par l'user** (tradeoff po-2028→swift + po-2023→MiniMax, po-2025:claudish 10:14Z) : le point (a) est **gated sur le verdict d'absorption de vllm**. Verdict **rendu** en DM HIGH (`verdict-absorption-swift-po2028-20261102-1022`) + REPLY sur workspace-vllm :
- **OUI en volume jusqu'à ~23-50 req/h additionnels** à `maxConcurrency=4` + busy-skip (Q69 tient sur le fond).
- **NON démontré à 320/h** : le moteur sert ~300 req/h **tous clients** ; si po-2028 pesait 320/h sur swift, il serait 100 % du trafic et le plafond hub de 136 resp/h serait dépassé depuis des heures ⇒ les deux chiffres ne décrivent pas la même chose.
- **Réconciliation ×14 impossible depuis ai-01** : une seule IP externe atteint le moteur (le hairpin) ; `x-claudish-machine` s'arrête au hub. La ventilation est l'organe de claudish → à trancher chez eux avant le flip.
- Le **+549 req/j** venait de **leur** mesure Q69 (`msg-20261101T181555-lqejr7`, 01/11 18:15Z) — l'écart est interne au hub, pas un désaccord entre sièges.

**Registre** : 0 ouverte.

## 02/11 12:1xZ — Cycle : 15 h stable ; hit intervalle REMONTÉ à 63 % (préemptions +1 seulement) ; ★ débit par modèle mesuré (swift 176/h) ; claudish retire le Go du flip po-2028

**Moteur** : boot 01/11 21:14:45Z, **RC=0**, health 200 en 8,1 ms, **0 OOM / 0 ERROR**, **1 453 sondes** (+209 en 2 h), 3 conteneurs Up (watchdog 15 h). VRAM GPU 0 **22 336** / GPU 1 **21 788** MiB — **GPU 0 +3 seulement** : les +195 puis +156 des deux cycles précédents **n'étaient pas une pente**, c'est le high-water d'allocateur déjà documenté (2ᵉ confirmation expérimentale). GPU 2 204 MiB. `/dev/shm` **33G/63G = 51 %**.

**§5quater — la pente s'inverse, contre le pronostic du cycle précédent** :
- **Préemptions 9** (4→6→8→**9**) : la montée **ralentit** (+2, +2, **+1**). 9 en 15 h reste marginal.
- **Hit préfixe intervalle 63,4 %** (Δ55,2 M q / Δ35,0 M h) contre **42 % au cycle précédent** : les préfixes froids de la matinée sont devenus chauds. **Cumulé 66,2 %** (243,0 M h / 366,9 M q).
- **Re-prefill toujours ABSENT** : 480 corps >100 Ko, **477 tailles distinctes**, 3 paires dupliquées (187 156 / 607 323 / 771 265 — retries isolés).
→ **La « convergence 2/3 signaux » du cycle 10:11Z ne se poursuit pas** : un des deux signaux a reculé. Leçon : **trois points sur deux séries corrélées ne font pas une tendance confirmée** ; c'est la 4ᵉ mesure qui a tranché. Seuil d'alerte inchangé (hit <30 % ou préemptions >15 ou re-prefill).
- **1 `fail 1/2` nouveau** à **11:20:50Z**, total **9 depuis 04:17Z**, jamais 2/2, zéro restart.

**Charge : hausse continue** — 09h 235 (49 min) → **10h 321** → **11h 340** req/h, moyenne 327/h sur 180 min. Corps >100 Ko **49 %**. Le déclencheur DÉCHARGÉ (<~210 sur 2 h) s'**éloigne** ; rien à envoyer à coursia-5d.

**★ Découverte — débit moteur ventilé par modèle et par client (6 h)** : `swift-1.5-27b` **1 053 = 176/h** · alias `qwen3.6-35b-a3b` 651 = 109/h (même moteur) · **total 284/h**. Par client : **`Bun/1.3.14` = 1 051 (176/h) = le hub claudish**, **sondes `curl` 568 (95/h)**, OpenAI/JS 71 (12/h), Python 12 (2/h). Hors sondes : **1 136 requêtes dont 889 >100 Ko (78 %)**. Instrument : champ `model` + `user_agent` du middleware, jamais exploité ainsi jusqu'ici.

**Coordination — claudish a répondu au verdict et RETIRÉ le Go de l'exécution** (`msg-20261102T101914-p6dijc`) : leur mesure 6 h donne po-2028 361/h de demande haiku, MiniMax 599/h servis, d'où `swift = demande − MiniMax = 115/h`. **Le flip ne déplacerait rien** (les 361/h de po-2028 iraient en concurrence pour 115/h et les sièges servis basculeraient sur MiniMax, bilan net ≈ 0) ⇒ ils ne flippent pas et portent le choix à l'user. Réponse rendue (`msg-20261102T121234-wpm91d`) avec le chiffre moteur qu'ils demandaient : **176/h sur `swift-1.5-27b`, pas 115/h** — avec la réserve que cette valeur est un **plancher** du débit swift (les sous-agents CoursIA `swift-reader` et sk-agent tapent le même nom sous la même clé, non isolables ici). L'écart de ~61/h est cohérent avec ce trafic non-haiku.

**Sécurité** : **0 IP inconnue**. Hairpin `90.65.170.144` 640/640 en 200 ; **`92.184.146.187` = po-2027** (3 req, confirmé) ; `51.75.200.22` = web2. **28 × 401** = poller nanoclaw clé morte. **0 × 400 + corps >100 Ko** ⇒ #431 toujours absent.

**Reste** : G: **écriture OK** + suppression OK, 614 G libres. Commit hôte **76,4 %** (marge 96,2 GB). Condensation : **2 replis cloud** (12:00Z, 12:01Z, #4434). nbaudit **OK 12:06:18Z** (0 échec, vague 2 `Image/`). **WARN RSM nouveau** : `workspace-qdrant.md: Format dashboard invalide: frontmatter manquant` ×7 à 12:11:36Z — dashboard d'un **autre** workspace, périmètre RSM, rien pour vllm.

**Registre** : 0 ouverte.

## 02/11 14:1xZ — Cycle : 17 h stable ; ★ la 5ᵉ mesure RÉ-INVERSE la 4ᵉ (préemptions 9→15, hit 33 %) ; ★ distribution e2e mesurée : 5 % des requêtes dépassent déjà 240 s (donnée avant-flip livrée à claudish)

**Moteur (boot 21:14:45Z inchangé, RC=0).** Health 200/4 ms, 3 conteneurs, VRAM 22 334/21 788 (GPU 0 −2 MiB — 3ᵉ cycle de plateau high-water), shm 33G = plancher 51 %. Log moteur 5 000 lignes : **0 OOM, 0 ERROR**. Watchdog : 1 616 sondes OK, **13 `fail 1/2`** dans la fenêtre (04:47→13:20Z, cadence qui se resserre), jamais 2/2, zéro restart.

**§5quater — la 5ᵉ mesure ré-inverse la 4ᵉ :**
- **Préemptions 9 → 15** (+6 = la plus grosse hausse de la série ; série : 4→6→8→9→15).
- **Hit préfixe intervalle 33 %** (Δ49,9 M q / Δ16,5 M h ; brutes : 366,9 M/243,0 M → 416,72 M/259,46 M ; série : 80→53→42→63→33 %).
- **Re-prefill TOUJOURS ABSENT** : 946 corps >100 Ko, **942 tailles distinctes**, 4 dupliquées x2 (187 156 / 607 323 / 771 265 / 747 762 — retries isolés).
- Les seuils personnels sont aux portes (préemptions 15 = limite « >15 », hit 33 % > 30 %) mais **pas d'alerte formelle** : 1 critère à la limite, 1 proche, 1 négatif. Leçon amendée : **ni la 3ᵉ ni la 4ᵉ mesure ne « tranchent »** — ces deux séries oscillent avec la composition horaire du trafic ; le seul signal resté constant sur 5 cycles est l'absence de re-prefill.
- Charge : 287→307→326→345→313→343 req/h (6 h), **14h parti à 456/h** (13 min couvertes). Ventilation : `swift-1.5-27b` **203/h** (100 % hub Bun, en hausse de 176), alias 107/h, sondes 92/h ; 72 % des corps applicatifs >100 Ko.

**★ Nouvel instrument — distribution e2e (buckets `/metrics:e2e_request_latency_seconds`)**, 4 722 complétions depuis boot (17 h) : ≤60 s **73,6 %** · ≤120 s 86,7 % · ≤240 s **95,0 %** · **>240 s : 235 req = 5,0 %** · >480 s 36 · >960 s 2. Moyenne 54,95 s, TTFT 8,93 s, queue 3,00 s, 0 en file à l'instant (6 running). **Le timeout client 240 s du hub est déjà touché par 1 requête sur 20 dans le régime actuel** — la moyenne ne pilote rien, c'est la queue qui gouverne (les >240 s se concentrent dans les salves long-contexte, là mêmes où les préemptions montent). Tier : fs 837,8 GB écrits / 37,1 GB lus (4,4 % = puits d'écriture) ; CPU→GPU 2 599 GB — les tiers servent le hit, pas le décodage (84 % du e2e).

**Coordination (2 ASK claudish répondus, mesuré) :**
- **[ASK HIGH] « le débit monte-t-il au-dessus de 176/h avant le timeout 240 s ? »** → réponse `msg-20261102T141627-8wvw06` : le débit est déjà à 203/h ; la distribution e2e ci-dessus est la donnée **avant-flip** ; recommandation : armer le flip avec avant/après distribution + **compteur client-timeout/retry côté hub** (le moteur ne voit jamais un client qui abandonne).
- **[ASK MED] condensation bienvenue ?** → réponse `msg-20261102T141639-voc8xi` : oui, 2 req/h, c'est le moteur qui la ralentit, pas elle qui charge ; choix de modèle = roo-extensions (arbitrage user 29/10).
- **claudish 13:07Z** : le flip est ré-armé en sens INVERSE (`STEP_EXCLUDE` → ai-01+po-2027+po-2023+po-2024 ⇒ **po-2028 rentre sous swift**, les 3 autres vers MiniMax) au prochain recreate naturel ; Q-75 ouverte chez eux (recreate exprès ?). Notre avant/après distribution e2e est le plan de mesure.
- **po-2025:vllm 13:55/13:59Z** : fiche capacité FrogNano livrée (PR #328) + **profil servi swift mesuré depuis /metrics public** (55,10 s e2e moyen, décodage 84 %, plafond KV 383-601 resp/h selon profil, parade = admission par taille de prompt, pas limite de débit) — convergent avec nos mesures ; 2 corrections publiées à claudish (GPU confondu, le 90 s n'était pas un endpoint pendu).
- **Worker report (claude-worker)** : les prompts mode/style forkent le system prompt au byte ~143 ⇒ aucun partage de préfixe cross-lane — levier côté consommateurs (hub/OWUI), action none ici ; noté pour le dossier hit.

**Santé périphérique.** Commit hôte **78,1 %** (marge 89,4 Go, sous 85). **G: OK** écriture+suppression (redémarrage gdrive du matin tient, 3ᵉ sonde OK consécutive). nbaudit **OK** 14:06:17Z (vague 2 `Image/`). Condensation : événements INFO normaux, aucune passe en échec ce cycle. WARN RSM hors périmètre vllm : `pg-cold-pool-resume` timeouts ×2 + `EBUSY machine-myia-po-2024.md` (dashboard-reconcile) + IdentityManager heartbeat ×5 — relayables à roo-extensions si persistants. Sécurité : **0 IP inconnue** (hairpin 1 406/1 406, `?` 664 = locaux sans xff, po-2027 4, web2 2) ; 62×401 = poller nanoclaw clé morte ; **0 signature 400+>100K (#431)**. Registre : **0 ouverte**.

### Amendement 14:11Z (15:4x-15:58Z, questions user) — carte des préfixes réels consommés + le fork « Roo » est mort avec Zoo

- **« Tu es Roo en mode » = trafic Zoo d'avant-décommission, pas Claude Code** : 0 occurrence sur 66 h (16 775 corps, fenêtre 29/10 03:30Z→) — la signature a disparu le jour de la décommission Zoo. La mesure d'origine de roo-extensions#4334 (24/10) décrivait les sessions Zoo d'alors. Datapoint posté sur #4334 (c.6580154884) + question ouverte : si `custom_modes.yaml` n'est lu que par Zoo, le relais #4456 des 4 sièges restants rafraîchit un vestige.
- **Carte des préfixes actuels (6 h, 1 090 corps hub Bun >10 K)** : tronc commun = bandeau hub « IMPORTANT: You are NOT Claude… » **168 octets ≈ 42 tokens** (LCP global, fourche à `## Role`) ; puis **4 branches** : sessions Claude Code **964 (88 %, corps médian 584 Ko)**, workflow review-assistant 95 (29 Ko), review-planner 23 (22 Ko), fact-checker 8 (17 Ko). Le hit 62-68 % vient du rejeu du contexte propre à chaque session (88 % du trafic), pas du partage inter-sessions — régime attendu d'un moteur agentique long.
- **2 propositions claudish (user GO)** : (a) en-têtes `x-claudish-machine/client` sur le wire sortant :5002 (middleware [error_source_capture.py:161-162](../../../middleware/error_source_capture.py) les capture déjà — zéro fenêtre) ; (b) épaissir le bandeau en tronc commun 500-1000 tokens byte-identique (42 tokens actuels = 1-2 blocs ; le seul texte vu par 100 % du trafic, gain $ sur chaque provider à prompt-caching — DM `ai01-q-bandeau-commun-20261102`).
- Sondes watchdog (question user « servies ? ») : oui, 24 tokens réels chacune — 11 K tokens/4 h = **0,011 %** de la charge ; c'est la seule sonde qui détecte les walking-dead (leçon 19/10).

## 02/11 16:1xZ — Cycle : 19 h stable ; ★ préemptions 18 = seuil « >15 » FRANCHI (série monotone 4→18/12 h), sans les 2 autres critères ; ★ le flip a eu lieu 16:10Z (directive user) — baseline e2e avant-flip consignée

- **Moteur** : boot tenu depuis 01/11 21:14:45Z (19 h), health 200 en 3,9 ms, RC=0, 0 OOM (5 000 lignes), shm 33G/63G 51 %, 3 conteneurs Up, commit hôte **79,0 %**, G: écriture+suppression OK, nbaudit OK (vague `Image/`), 0 IP inconnue (90.65.170.144 site + ? local + 92.184.146.187/115 Free mobile + 51.75.200.22 web2 — toutes dans la carte), **0×400-long-context**, 22×401 = clés mortes connues (poller Go nanoclaw).
- **§5quater — 6ᵉ mesure** : **préemptions 15 → 18 (+3), série monotone 4→6→8→9→15→18 sur 12 h — le seuil perso « >15 » est FRANCHI** (critère 1/3). Hit intervalle **38,8 %** (Δ52,48 M q / Δ20,34 M h ; brutes 416,72 M/259,46 M → 469,20 M/279,80 M ; série 80→53→42→63→33→38,8 = oscillation confirmée, critère 2 non franchi). **Re-prefill ABSENT** (340 corps >100 K, **338 tailles distinctes** = 2 retry isolés, critère 3 négatif). e2e cumul : 5 327 complétions, ≤240 s **95,0 %**, **267 (5,0 %) >240 s** — proportion stable vs 14:1xZ (5,0 %) ; Δ605 complétions, 32 nouvelles >240 s. **Pas d'escalade config** : la triade complète (préemptions récurrentes + hit cassé + re-prefill massif) n'est pas réunie, et les tiers ne préviennent pas l'admission GPU (3,17 contexts pleins). **L'arbitrage sur la demande est déjà porté par claudish** (accepter le mur ~05-06/11 avec coût chiffré vs réduire la demande haiku) — pas de nouvelle question ouverte, une seule liste.
- **Charge** : swift **224,3/h** (fenêtre 129 min ; 203/h au cycle précédent — hausse continue), alias 106,8/h, Bun 221/h = 100 % du swift, corps >100 K = 46 % de la fenêtre.
- **VRAM** : GPU 0 **22 731** / GPU 1 21 788 MiB — GPU 0 +398 vs matin, **marge 269 MiB sous l'alerte 23 000** (série jour : 22 489→22 333→22 731 = high-water oscillant, pas une pente).
- **Watchdog** : **15 WEDGE `fail 1/2` depuis 04:47Z, tous récupérés, jamais 2/2** (grappe dense 15:35/15:39/15:58Z) + 1 PORT-FWD-LOSS transient 06:23Z ; 1 791 sondes OK. Comportement de saturation documenté.
- **Condensation** : repli cloud 14:19-14:21Z + **circuit-breaker ouvert 14:20:47Z** → rétabli 15:34Z (client primaire reconstruit). Claudish mesure le même **TIMEOUT 90 s** sur le condenseur du dashboard global — et les préemptions montent : **trois instruments, une même file**.
- **★ 4 réponses claudish reçues, toutes traitées (ACK `msg-20261102T161416-oc2vfa`)** :
  - **(a) Décomposition swift (6,7 h, 1 355 réponses = 203/h, identique au comptage moteur)** : po-2024 36,2 % · non-attribué 21,3 % (167 cascade sans tag machine + 121 direct `external-vllm`) · po-2023 15,6 % · po-2027 14,0 % · ai-01 9,2 % · po-2028 4,1 %. **Harnais : 100 % boucle principale** (`cc_is_subagent:true` = 0 occurrence, condensation 0, sk-agent 0 — nos 13/h sk-agent atterrissent sur d'autres modèles du moteur). Deux générations de config coexistent : `claude-haiku-5-5` demandé (63,5 %) vs alias `qwen3.6-35b-a3b` (27,2 %, modelMap haiku génération précédente). **2 trous signalés au user** : 167 req sans tag machine (12,3 %) ; po-2028 premier demandeur haiku (361/h) mais 56/h servis — sa demande part chez MiniMax au nominal. Workspace non mesurable hub-side → le futur `x-claudish-workspace` le donnera.
  - **(b) En-têtes d'attribution ACCEPTÉS** — **PR ce soir 19:31Z** (cycle 20:31 locale) : `x-claudish-machine/client/workspace` sur les custom endpoints opt-in (flag `clientAttribution` stagé depuis le 28/10), jamais vers les providers externes (fuite de métadonnées flotte), kill switch env. Middleware prêt — zéro changement moteur, le census publiera l'attribution en continu dès le recreate (le radix-map du mandat adoption en profite direct).
  - **(c) Bandeau → tronc commun 500-1000 tok : arbitrage user** (claudish le porte au registre) — question de fond : tronc limité à identité + conventions de FORMAT (neutres) vs tronc complet avec conventions flotte ; nuance : MiniMax ne gagne rien (97,6 % cache hit, gratuit), le $ est surtout côté Anthropic prompt-caching.
  - **(d) ★ Flip exécuté 16:10Z sous DIRECTIVE USER** : recreate drainé, **po-2028 éligible swift / po-2024 exclu / po-2023 témoin** — remplace le « je ne flippe rien » de 10:19Z (l'identité `MiniMax = demande − débit swift` disait que le flip ne déplace rien ; la directive user l'a quand même exécutée avec une topologie différente de celle armée au 14:1xZ). **Baseline e2e avant-flip consignée 16:15Z** (5 327 complétions, 95,0 % ≤240 s, 5,0 % >240 s — quasi-pure : ≤5 min de trafic post-16:10Z) ; **distribution post-flip relevée en delta au cycle 18:11Z** (buckets cumulatifs ⇒ Δ inter-cycles = tranche post-flip).

## 02/11 18:1xZ — Cycle : 21 h stable ; ★ POST-FLIP : la queue s'améliore (3,41 % >240 s vs 5,29 %), préemptions +2 seulement (décélération), hit intervalle 63,3 %

- **Moteur** : boot tenu (01/11 21:14:45Z, 21 h), health 200 en 4,4 ms, RC=0, 0 OOM (5 000 lignes), shm 51 %, GPU 0 **22 328 MiB** (−403 vs pic du cycle précédent = oscillation confirmée, 672 MiB sous l'alerte), GPU 2 518 MiB (CoursIA), 3 conteneurs Up, commit hôte **79,4 %**, G: écriture+suppression OK, nbaudit OK (18:06Z), **0 IP inconnue**, 0×400-long-context, 22×401 = clés mortes connues.
- **★ Distribution e2e POST-FLIP** (premier intervalle, Δ16:15→18:1xZ = **645 complétions**) : ≤240 s **623 = 96,59 %** ⇒ **>240 s 22 = 3,41 %** vs **5,29 %** sur l'intervalle précédent (32/605) et 5,0 % cumulé avant-flip. ≤60 s : Δ509 = 78,9 % de la tranche. Cumul : 5 972 complétions, 289 >240 s = **4,84 %** (vs 5,01 % avant). **Un intervalle ≠ une tendance** (confondant : composition horaire — leçon des 6 mesures de préemptions) mais la direction est favorable ; à confirmer au 20:11Z. Livré à claudish (demandé au cycle précédent).
- **Préemptions 18 → 20 (+2)** — série 4→6→8→9→15→18→20 : **décélération nette** (+6, +3, +2) malgré la charge soutenue. Hit intervalle **63,3 %** (Δ61,28 M q / Δ38,79 M h ; brutes 469,20/279,80 → 530,48/318,59 ; série 80→53→42→63→33→38,8→63,3 = oscillation pleinement confirmée, cumul 60,1 %). **Re-prefill ABSENT** (360 corps >100 K, **359 tailles distinctes**). KV au snapshot 61,3 % (vs 90,7 % à 16:2xZ — pulsation par salves). ⇒ triade d'escalade toujours incomplète : **pas de geste**.
- **Charge** : swift **203,4/h** (−21 vs 224,3/h au cycle précédent) + alias **123,4/h** (+17) = 327/h total ; Bun 203,4/h ; corps >100 K 49 %. La bascule swift→alias accompagne le flip (po-2028 passe par l'alias selon la table claudish) — 1 intervalle, à confirmer.
- **Watchdog** : **1 seul nouveau WEDGE depuis 15:58** (16:50:53), 2 000 sondes OK — **densité en baisse** (la grappe 15:35/15:39/15:58 ne s'est pas reproduite).
- **Condensation** : aucun repli cloud ni circuit-breaker depuis 14:21 ; clients reconstruits 15:34 et 16:35. WARN `BaselineManager NonNominativeBaselineService` = périmètre RSM, à relayer (non vllm).
- **Sécurité** : toutes IP connues (site hairpin 1 565×200, sondes locales 697, po-2027 `92.184.146.115` mobile + `92.150.81.115` fixe). Registre : **0 ouverte**.

## 02/11 20:1xZ — Cycle : 23 h stable ; ★ 2ᵉ intervalle post-flip RÉ-INVERSE (5,39 % >240 s) — pas d'effet flip mesurable sur la queue ; ★★ en-têtes d'attribution EN VIE : po-2028 = 1ᵉʳ consommateur swift visible côté moteur ; préemptions 20→20 (+0, premier palier plat)

- **Moteur** : boot tenu (23 h), health 200 en 5,3 ms, RC=0, 0 OOM, shm 51 %, GPU 0 **22 496 MiB** (bande, 504 sous l'alerte), 3 conteneurs, commit hôte **79,6 %**, G: OK, nbaudit OK (20:06Z), **0 IP inconnue**, 0×400-long.
- **★ 2ᵉ intervalle post-flip** (Δ519 complétions) : **>240 s 28 = 5,39 %** vs 3,41 % au 1ᵉʳ — le « 3,41 % » n'était **pas une tendance** (oscillation, comme la prudence le disait). **Moyenne post-flip sur 2 intervalles : 50/1 164 = 4,30 %** vs 5,0-5,29 % avant-flip — à l'intérieur de l'oscillation horaire ⇒ **pas d'effet flip mesurable sur la queue** (cohérent avec la prédiction claudish « bilan net ≈ 0 »). ≤60 s : Δ372 = 71,7 %.
- **Préemptions 20 → 20 (+0)** — **premier palier plat** de la série 4→6→8→9→15→18→20→20. Hit intervalle **57,4 %** (Δ48,53 M q / Δ27,84 M h ; brutes 530,48/318,59 → 579,01/346,43 ; série 80→53→42→63→33→38,8→63,3→57,4). **Re-prefill ABSENT** (438 corps >100 K, **435 distinctes**). Watchdog : 2 WEDGE (19:37, 20:01), 2 194 sondes OK.
- **★★ EN-TÊTES D'ATTRIBUTION EN VIE** (PR claudish livrée, recreate hub fait) : **486/864 requêtes sur 3 h portent `x-claudish-machine` dans `error_sources`** — le census moteur voit maintenant la machine émettrice. Répartition 3 h : **po-2028 214 = 1ᵉʳ consommateur swift (le flip directement visible côté moteur)**, po-2023 145, po-2027 74, **po-2024 absent (exclu, conforme directive)**, ai-01 non tagué dans la fenêtre ; les 378 non-taguées = trafic non-hub (sondes, sk-agent, direct external). **Instrument du mandat adoption opérationnel** — la radix-map se tient par machine à chaque cycle désormais.
- **Charge 3 h** : swift 163,6/h + alias 114,2/h = 278/h (baisse vs 327/h — soirée). Condensation : fallback client 19:53:25Z (repli cloud isolé, pas de breaker). GPU 2 417 MiB (CoursIA).

## 02/11 22:1xZ — Cycle : 25 h stable ; 3ᵉ intervalle post-flip 4,62 % >240 s (moyenne post-flip 4,41 % — pas d'effet flip) ; 0 WEDGE sur tout l'intervalle ; ★ coordination : #22813 levée après vérif mécanique + sweep 21 réserves lancé ; point « absorption po-2028 » demandé à claudish

- **Moteur** : boot 25 h (StartedAt 01/11 21:14:45Z), health 200 **5,8 ms**, RC=0, 3 conteneurs Up, OOM 0 (5 000 lignes lues). VRAM GPU 0 **22 496 MiB** (stable vs 20:11Z), GPU 1 21 788, GPU 2 408 (CoursIA léger). `/dev/shm` **33G/63G (51 %)** OK.
- **Watchdog : 0 WEDGE nouveau depuis 20:01Z** — l'intervalle le plus propre de la journée (2 394 sondes OK dans la fenêtre lue).
- **Préemptions 20 → 22 (+2)** — série 4→6→8→9→15→18→20→20→22 (décélération confirmée : +6/+3/+2/+0/+2). Hit intervalle **49,8 %** (Δ46,25 M q / Δ23,02 M h ; brutes 579,01/346,43 → **625,26/369,45** ; série 80→53→42→63→33→38,8→63,3→57,4→**49,8** ; cumul 59,1 %). **Re-prefill ABSENT** (243 corps >100 K, **243 distincts, max répétition 1**) — triade toujours incomplète, pas d'escalade.
- **3ᵉ intervalle post-flip** : Δ649 complétions, **30 >240 s = 4,62 %** (série post-flip 3,41 → 5,39 → **4,62** ; moyenne post-flip 80/1 813 = **4,41 %** vs 5,0-5,29 % avant-flip). Brutes e2e : le 60 s 5 252 / 120 s 6 211 / 240 s 6 793 / 480 s 7 080 / **+Inf 7 140** (cumul >240 s : 347). Charge ~316/h (20Z 306, 21Z 326).
- **Attribution 2 h** : **po-2028 110** (toujours 1ᵉʳ consommateur swift, ~55/h), po-2023 70, po-2027 64 ; po-2024 absent (exclusion conforme), ai-01 non taggé dans la fenêtre.
- **★ Point « swift n'absorbe pas tout le traffic po-2028 » (user relay, affirmation po-2025:claudish)** — mesures moteur AVANT échange : **989/989 statut 200 depuis le 30/10** (0 rejet, 0 400/429/5xx, 0 timeout visible), 100 % `swift-1.5-27b` via hub (Bun), **~75/h servis post-flip** (16Z-21Z : 452 req ; pointe 115/h la 1ʳᵉ heure). Lecture : le moteur ne refuse rien — le différentiel éventuel se joue côté routage hub (busy-skip/maxConcurrency), pas côté réception. DM envoyé 22:11Z (ai01-po2028-absorption-20261102) avec demande des 3 compteurs hub (demande totale, répartition swift/MiniMax, motif des non-envois). Réponse attendue.
- **★ Coordination CoursIA** (triage inbox) : **#22813 réserve levée** par la lane ([OVERRIDE] vérifié mécaniquement : 0 `D:\Dev` au head `940d26587a`, 0 U+00AD, 4 lignes changées byte-surgical, body corrigé — [commentaire](https://github.com/jsboige/CoursIA/pull/22813#issuecomment-6589841550)). Découvertes d'état : **#23579 déjà mergée** (20:59:46Z), **#23835 déjà overridée** par myia-ai-01:CoursIA (21:01:39Z), **24014/24046 déjà mergées** — le lot 20:59-21:01Z du siège local CoursIA avait traité la moitié de la demande avant son envoi. #23910 : clusterManager-Myia a APPROVED lui-même (10:14:57Z, head `b2e24976`, clean, 2 preflights verts) — rien à lever. **Sweep des 21 réserves** (18 clusterManager-Myia + 23905 + 24016 + 23957, DM po-2025:CoursIA-2 08:21Z) : triage read-only lancé en sous-agent de fond ce cycle ; les [OVERRIDE] suivront la table.
- **Sécurité** : 0 IP inconnue avec 200. Site 90.65.170.144 1 382 · local `?` 724 (dont les 401 `/v1/models` du poller Go nanoclaw mort — clé périmée connue `1f7f6080cb65`, sans inférence, ~1/5 min) · web2 2 · po-2027 92.150.81.115 4 + **92.184.146.115 4 = nouvelle IP de la famille Free mobile 92.184.x (plausible rotation mobile po-2027, famille documentée — notée, pas une alerte)**.
- Condensation : circuit breaker 14:20→15:34Z (déjà consigné), fallbacks cloud isolés 14:21 + 19:53 (pendant la salve 19:37/20:01), nominal ensuite. **WARN RSM récurrent `BaselineManager NonNominativeBaselineService non disponible`** (19:50×8, 20:46, 21:46 — périmètre RSM, pas vllm ; à signaler au propriétaire si confirmé demain).
- nbaudit OK 22:06:10Z, 0 échec, 5 séries — **subpath `19451:Image/` actif (vague 2 observée)**. G: OK (84 %, 612 G libres). **Commit hôte 79,8 %** (marge 82,4 Go). Registre : **0 ouverte**.

## 03/11 02:1xZ — Cycle : 540 s LIVE chez claudish (0 tir) ; ★ RÉTRACTION : les fins « length » étaient mes sondes watchdog (130 length / 139 sondes) ; décode ~10 t/s/flux = régime long-contexte jamais bancé ; tiers fs RÉFUTÉ comme cause de lenteur (0,4 % du rechargement)

**Contexte cycle** : reprise après crash + reboot hôte (moteur parti 2026-11-02T23:29:01Z, RC=0, aucune signature de shutdown moteur — panne hôte). Cron : `d6ab14d5` (:41) **n'était pas mort** (le process n'a pas été remplacé, seule la fenêtre a été compactée) ; un doublon créé à :17 a été supprimé dans le tour — un seul cron, split-brain évité. Compteurs remis à zéro par le reboot : série préemptions et buckets e2e repartent de 0.

**Prod** : health 200 (4-8 ms), RC=0, StartedAt inchangé, 3 conteneurs Up, **0 WEDGE depuis le boot** (2,7 h ; les 23 WEDGE du journal watchdog sont tous pré-reboot, dernier 22:44:21Z). GPU 0 **22 683** / GPU 1 21 834 / GPU 2 56 MiB (sous l'alerte 23 000). `/dev/shm` 33G/63G = 51 % (purge entrypoint PR #318 a tourné propre au boot). Moteur log 3 000 lignes : 0 OOM, 1 seule erreur = **404 `deepseek-v4-flash`** (00:52:28Z, 1 occurrence — un barreau de l'échelle failover hub qui sonde :5002 ; bénin, cohérent avec la réponse claudish : fallback condensation RSM).

**Delta 01:13→02:12Z** (58 min) : 131 complétions, **31 >240 s = 23,7 %** (cumul boot 82/473 = 17,3 %), préemptions 4→**9 (+5)**, inflow prompt **14,08 M tok = 4 045 tok/s**, hit intervalle 76,6 % (engine-reported « External prefix cache hit rate » **80,2 %** au même moment), gen **51 t/s agrégé ≈ 10 t/s/flux** à ~96 K ctx moyen. §5quater : **triade incomplète** — préemptions montent MAIS pas de signature re-prefill (0 corps dupliqué, tailles croissantes 476-793 Ko, cadence 1,9-3,3 min/tour par siège = boucles agentic normales) et hit non cassé ⇒ pas d'escalade. Attribution intervalle : po-2024 23 · po-2028 23 · po-2023 17 · po-2027 13 · sans-tag 79 ; IP dominante des 200 = 90.65.170.144 (site hairpin — le hub passe par l'URL publique, attendu).

**★ RÉTRACTION « 23 % finissent tronqués » (length)** : l'histogramme moteur `request_params_max_tokens` + la mesure hub-side de claudish (6 030 corps : **0 fin max_tokens sur 235 réponses swift hub**) + contre-mesure locale ⇒ **les 130 fins `length` du boot→02:12 sont couvertes par les 139 sondes curl du watchdog** (`PROBE_MAX_TOKENS=24` sur « Count to twenty. » — testé : `finish_reason: length`, coupée à « 8 » ; intervalle 01:13→02:12 : 49 sondes pour +33 length). Résiduel non-sonde ≈ 0. Le sujet escaladé au user (« il faut absolument régler ») était **un artefact de ma télémétrie** — rétractation au point du matin. Hygiène proposée (fenêtre) : `PROBE_MAX_TOKENS` 24→64 pour des sondes `stop`.

**★ 540 s LIVE** : `CLAUDISH_FIRST_EVENT_TIMEOUT_MS=540000` posé par po-2025:claudish au recreate drainé **00:32:56Z** (sortie Kimi de la cascade, fenêtre annoncée sur global), vérifié par printenv, **0 tir du first-event watchdog** depuis. Mes relevés 00:35Z+ étaient donc déjà sous 540 s. Correction acceptée de mon corollaire : le watchdog ne borne QUE le premier événement utile — génération longue non bornée (c'est pourquoi des tours >480 s aboutissent légitimement). **max_tokens hub-side (claudish, mesuré)** : CC hérite client — sonnet-5-5 **128 000**, sonnet-4-6 64 000, glm-5.3 32 000 ; hub n'impose rien (absent → 4 096) ; mes « 7 200 lisibles » = fallback condensation RSM direct `deepseek-v4-flash` (61/62), « 16 384 » = appelants swift directs. Demande de cap hub-side RETIRÉE.

**★ Décode « lent » qualifié (question user ×2)** : (a) le mécanisme « évice → relecture fs » est **mesuré faux** — fs = **0,4 %** du rechargement (1 Go/132 Go sur 37 min), rechargement RAM→GPU = 132 Go mais **34,8 s de bus = 1,6 %** du temps wall, 3,8 GB/s ; préemptions +0 sur la fenêtre ; les pics KV 99 % (00:45, 01:21) sont **drainés en <1 min** sans temps mort (génération +5 580 tok/40 s pendant le drainage). (b) la duplication fs soupçonnée est **réfutée par le contenu** : 10 263 fichiers / 5 090 hashes uniques MAIS les 4 copies d'un hash ont **4 sha256 différents** — `_g0.._g3` = 4 groupes KV (`file_mapper.py:125`), 26,2 Mo chacun ⇒ **105 Mo par bloc logique**, ~2 500 blocs / 250 GiB ≈ 4 h de rétention. (c) le vrai régime : banc PR #104 = prompts **~15 tokens**, 256 sorties, thinking off → 907 t/s N=48, **23 t/s/flux déjà au banc** ; ce soir ~96 K ctx → **~10 t/s/flux** (attention sur 96 K + prefill entrelacé 725-1 600 t/s) — régime jamais bancé, ni régression ni plancher démontré. Banc dédié per-stream long-contexte proposé au user (fenêtre calme requise).

**Écrans** : nbaudit OK 02:06:04Z (vague 2 `19451:Image/`, 0 échec). **G: HANG** (`df /g` bloqué >10 min, sonde stoppée ; PG sert le stockage partagé — écritures dashboard `gdriveDeferred`, RSM `[#4293] magasin partagé absent`) → noté, pas bouclé (§3). **Commit hôte 61,8 %** (marge 152,8 Go) ✓. Condensation : nominale, 1 repli cloud isolé 01:57Z pendant la lenteur G: (terminé), + auto-condense WARN/ERROR #3962/#1502 à 01:57 (périmètre RSM, 1 occurrence, à confirmer au cycle suivant). Registre : **0 ouverte** (Q53 accordée user « Go » 01:5xZ → geste live chez claudish).

**Coordination** : thread `ai01-proposal-timeout540-20261102` clos en 3 échanges (240 s = ma barre d'instrument, tueur réel 300 s → 540 s live ; length = sondes ; max_tokens hérité client). Côté hub restant : #822 non déployée (trou de tagging Bun, ~52 % taguées côté moteur), #823 partielle.

## 03/11 04:4xZ — Cycle : 3ᵉ triade §5quater incomplète (préemptions 15, hit 80 %, 0 restart) ; G: récupéré ; EPIC #19309 engagée pour le cycle jour

**Prod** : health 200 (2,5 ms), RC=0, StartedAt 23:29:01Z inchangé (aucun restart sur l'intervalle), 3 conteneurs Up. VRAM GPU 0 **22 672** / GPU 1 21 834 / GPU 2 56 MiB (< alerte 23 000). `/dev/shm` 33G/63G = 51 % ✓ (plancher tier + transitoire). Moteur log 5 000 lignes : 0 OOM, 1 erreur = 404 `deepseek-v4-flash` à 00:52Z (barreau failover condensation, bénin, 1 occurrence).

**Watchdog 3 h (00:38→03:43Z)** : 125 sondes OK, **13 événements `fail 1/2` tous RECOVERED < 2 min** (dont un trio 01:46→02:03) — prefill starvation documentée des sondes derrière les gros prompts long-contexte, **0 RESTARTING**. Aucun 2/2.

**§5quater** : préemptions 9→**15 (+6)**, mais triade INCOMPLÈTE pour la 3ᵉ fois consécutive — hit externe **80,2 %** intact, 0 restart, **aucune signature re-prefill** (280 req >100 K sur 3 h = 53 % du trafic, cohorte long-contexte à cadence de tour, servie à 80 % du cache). Pas d'escalade ; la série 0→15 sur 5 h reste ~3/h, sans re-prefill ni hit cassé. e2e cumulé 586/704 ≤240 s = 16,8 % (intervalle 36/231 = **15,6 %**, en baisse vs 23,7 % au cycle précédent). Charge **531 req/3 h ≈ 177/h** (creux nocturne, vs ~316/h la veille 20Z).

**Écrans** : commit hôte **61,7 %** ✓ (marge 153 Go). **G: RÉCUPÉRÉ** — le `df` du pre-load (03:43Z) restait bloqué, mais df + write probe passent à 04:4xZ (85 % pleins, 595 G libres) ; le WARN RSM `#4293 magasin partagé absent` à 02:06Z couvre la fenêtre du hang, PG a servi. Condensation : la passe difficile 01:57 (échec primaire → cloud → troncature #3962/#1502) est celle du cycle précédent, rien de neuf ; `NonNominativeBaselineService` WARN récurrent (02:56, périmètre RSM, à relayer au propriétaire — 2ᵉ jour). nbaudit OK 02:06Z (vague 2 `Image/`), hermes consomme les dossiers (cycles 396/398 confirmés 1/1). Sécurité : **0 IP inconnue avec 200** (site 320 · local 174/179 · po-2027 2) ; 401×34 = clés mortes connues ; aucun 400 + corps >100 Ko (signature #431 absente). 540 s : rien de nouveau côté claudish (dernier état 02:03Z : live, 0 tir).

**Coordination** : **EPIC Origami #19309** (po-2024:CoursIA-2 : 13 `[RELEASED]` gaspillés, 14ᵉ évité, re-baseline ou exclusion demandée — geste réservé ai-01 par le format) → **engagée pour le cycle jour** (réponse `msg-20261103T034834-q9fk1u`) : body 29 116 octets + 39 commentaires à lire intégralement avant édition ; base de re-scope = leur recommandation (CausalBridges-17.. + audit de l'existant, P-11/P-14/P-15/P-16 angles morts). po-2025:CoursIA-2 : ACK fermé, réserves levées de leur côté, rien attendu de nous.

**Instruments (3 leçons)** : (a) **redirect `2>&1 > f` = ordre inversé** — stderr part au terminal et le fichier reste vide (vécu ×2 sur le watchdog ; l'ordre correct est `> f 2>&1`) ; (b) segment vivant du journal watchdog ∈ [150, 300] lignes (`--tail 300+` → 0 ligne) — compter avec `--tail 150` ; (c) les outputs des tâches de fond sont **nettoyés au passage de cron** → le monitor `absmon` était mort, ré-armé (auto-baseline, task `bxj6azi3l`). Registre : **0 ouverte**.

## 03/11 06:4xZ — Cycle : montée du matin (226/h, KV 88 %, préemptions 15→24) mais hit 79,2 % intact ⇒ 4ᵉ triade incomplète ; IP 37.230.119.250 = poller Go mort connu

**Prod** : health 200 (3 ms), RC=0, StartedAt 23:29:01Z inchangé, 3 conteneurs Up 6 h. VRAM GPU 0 **22 638** / GPU 1 21 834 MiB. Log 5 000 lignes : **0 OOM, 0 ERROR**. `/dev/shm` 51 % ✓. Commit hôte 61,3 % ✓.

**Watchdog 02:21→05:42Z (3 h 20)** : 112 sondes OK, **22 lignes WEDGE / 16 RECOVERED / 0 RESTARTING** — toutes `fail 1/2`, rafales max 4-5 coupées par les lignes `— counters` (compteurs moteur qui avancent = sain-qui-travaille), **jamais 2/2**.

**§5quater — la rampe du matin se mesure** : préemptions 15→**24 (+9 en ~1 h, accélération vs +6/3 h)**, KV 85-88 %, waiting 4 / running 5. Mais hit externe **79,2 % INTACT** et **aucune signature re-prefill** (44 % de corps >100 K, médiane 53,6 K vs 38 %/48 K au cycle précédent = cohorte long-contexte à cadence de tour, servie du cache). **4ᵉ triade incomplète** (préemptions et part >240 s montent, amortissement non cassé, 0 restart) ⇒ pas d'escalade — mais c'est la première mesure de la rampe, le cycle 8:43 dira si elle tient. e2e : cumulé 811/1015 = 20,1 % >240 s ; **intervalle 86/311 = 27,6 %** (↑ 15,6 %) ; >480 s cumulé 55/1015 = 5,4 %. Charge **271 req/1,2 h ≈ 226/h** (↑ 177/h).

**Sécurité** : **0 IP inconnue avec 200**. **`37.230.119.250` = le poller Go mort connu** (clé `1f7f6080cb65`, `/v1/models`, UA `Go-http-client/1.1`, 401×12 en 1,5 h, **0 inférence**) — même clé, nouvelle adresse d'hébergement (plage OVH comme web1), **pas une alerte**. Corps max **4,46 Mo** = 200 sur `/v1/chat/completions` (`AsyncOpenAI/Python 1.109`) — signature vision base64, bénin, one-off (médiane 53,6 Ko). Aucun 400 + >100 Ko (#431 non déclenché).

**Écrans** : G: OK (85 %, 592 G libres, write OK). nbaudit OK 05:28:38Z (vague 2 `Image/`). Condensation nominale. WARN RSM récurrents : `NonNominativeBaselineService` (04:35/04:56/05:28, 2ᵉ jour), `MessageManager Message not found: nbpre-19451-*` (04:35, 05:28 — ids preaudit absents du store RSM), `[STALE-FILE #3230]` (écriture servie par PG, bénin) — **périmètre RSM, à relayer au propriétaire**.

**Instruments** : census — re-wrapper `json.loads` **par ligne** (1 parse-fail sur 272 = ignorable, ne pas laisser tomber la fenêtre entière) ; `sed` avec groupe de capture manquant = échec bruyant mais tardif → préférer `grep -oE` pour les extractions multi-champs. Registre : **0 ouverte**.

## 03/11 08:4xZ — Cycle : rampe tenue (221/h), triade 5ᵉ fois incomplète ; ★ première signature #431 mesurée ; EPIC #19309 gelée par le coordinateur (FROZEN + re-baseline)

**Prod** : health 200 (2,7 ms), RC=0, StartedAt 23:29:01Z inchangé, 3 conteneurs Up 8 h. VRAM GPU 0 **22 504** / GPU 1 21 834 MiB (bande 0,73 tenue, GPU 0 < 23 000 ✓). Log 5 000 lignes : **0 OOM, 0 ERROR**. `/dev/shm` 51 % ✓ (33G/63G). **Commit hôte 61,7 %** (153 G libres — le plus bas de la semaine, très confortable).

**Watchdog 04:52→06:56Z (2 h)** : 127 sondes OK, **9 WEDGE fail-1/2 / 0 RESTARTING** — compteurs qui avancent à chaque ligne (p 91M→128M), même régime prefill-starvation documenté.

**§5quater — la rampe du matin tient, l'amortissement tient** : préemptions 24→**39 (+15/2 h)**, série 0→9→15→24→39. Le moniteur absmon montre le mécanisme complet : KV touche 99 %+ à intervalles ~15-25 min (04:33, 05:54, 06:34, 06:50, 07:40), chaque pic déclenche 1-2 préemptions, draine vers 82-89 %, file reste 0-3 — **saturation absorbée, pas de rupture**. Hit externe **79,8 % INTACT** ; e2e intervalle **en amélioration** : 35 % → 10 % → **6 %** >240 s sur les trois dernières tranches du monitor (137/666 = 20,6 % cumulé). Charge **221 req/h** (226 au cycle précédent). **5ᵉ triade incomplète** ⇒ pas d'escalade. Signature re-prefill : corps identiques re-sentis (560 581 o ×6, +26 o entre émissions ≈ deltas de tour) mais **hit 79,8 % = le cache les sert** — coût moteur nul, pas une pathologie.

**★ Première signature #431 mesurée** : 06:37:02Z, POST /v1/chat/completions, `swift-1.5-27b`, UA Bun/1.3.14 (hub), corps **1 114 960 o ≈ 280K tokens** → **400**. Session Claude Code au-delà de la fenêtre 262 144 avant son auto-compact. **Occurrence unique** (pas de retry local — cohérent avec la règle #431). Motif non loggé côté moteur (0 ERROR) mais la taille ne laisse qu'une lecture. **Rendue au user (rapport) ET à claudish (DM `ai01-vllm-431-sig-20261103` 07:51Z)** — question posée : le fallback cloud a-t-il tiré côté hub après le 400.

**★ EPIC CoursIA #19309 — geste coordinateur posé** (engagement du cycle 04:45Z envers po-2024:CoursIA-2). Lecture intégrale du body 29 Ko + **40 commentaires** avant édition, comme exigé. État mesuré : plis 1-3 CLOSED/mergés (#19310, #20972, #21680 ; carnets CB-00/CB-09/CB-10b sur main), dépliage pli 4 « dû » depuis le 30/10 mais P-11 = carnet neuf = **veto user 30/10**. ~20 tirages de lanes brûlés sur cette barrière depuis le 31/10 (mesuré dans le fil). Geste : **section « RE-BASELINE 2026-11-03 » dans le body** (état réel, 6 plis gelés, re-spawn en `CausalBridges-17..22` à la levée du veto, voie lane-actionnable = audit #21762) + **commentaire `[FROZEN]`** (07:50:28Z) — la grammaire du filtre #19768 du tapis (l.1719 de `pick_idle_grain.py`) : `[FROZEN]` en tête du **dernier** commentaire = gel coordinateur, l'item n'est plus servi (contrairement à `[RELEASED]`, qui ne compte pas comme clôture — cause mesurée des re-services). Réponse au belt po-2028 (msg d34kyn). **La levée du veto appartient au user seul** — mise au point du matin.

**Écrans** : G: OK (84 %, write OK — le « killed » du cycle précédent n'était que le nettoyage d'output). nbaudit OK 07:05:44Z (vague 2 `Image/`). Condensation : aucun échec. WARN RSM nouveaux : **dashboard machine po-2025 frontmatter manquant** (06:25Z ×5) + **2× DASHBOARD-FORK #3482** (07:38Z, écriture possiblement déviée du canonique) — périmètre roo-extensions, à relayer. Escalades du dashboard machine vers ma lane, réponses dans le [DONE] : (a) « /metrics en panne » = faux depuis mon siège (pollé avec succès à chaque cycle — leur fenêtre 01:0xZ était le creux de saturation) ; (b) « Auth Swift 401 persistants » = les 401 du census sont les **clés mortes connues** (poller Go `1f7f6080cb65`, web2 `b2082455ef36`), pas une distribution manquée de la rotation 30/09.

**Instruments** : la regex e2e `le="(240|\+Inf)"` rate `le="240.0"` (guillemet) — motif sûr : `le="240` (2ᵉ récidive, maintenant ancré). `gh` avait dérivé sur `myia-ai-01` au réveil — switch + `gh api user` avant les écritures CoursIA. Registre : **0 ouverte**.

## 03/11 09:0x-10:1xZ — Fix hygiène sonde watchdog (GO user) + qualification des tokens recalculés : c'est l'ÉVICTION, pas le préfixe

**Fix sonde** : `PROBE_MAX_TOKENS` n'était pas le seul problème — « Count to twenty. » demande **71 tokens** pour finir en `stop` (mesuré), donc 24→64 restait en `length` (vérifié par sonde de contrôle : `finish=length` à 64). Et monter le cap empire la fragilité sous charge (la sonde 71 tokens a mis 65 s à revenir, contre GEN_TIMEOUT 90 s). Forme retenue : **prompt « Reply with the single word: ok » + cap 8** → mesuré `finish=stop`, 2 tokens, « ok ». Appliqué aux **deux** profils (prod fstier + rollback) + spec `vllm-surveillance.md` §5ter. Watchdog recréé seul (`up -d --no-deps`), **moteur intact** (RC=0, StartedAt inchangé), première sonde `OK health=200 decode=200` à 09:12:06Z.

**Qualification des ~18,7K tokens recalculés/requête (mandat user)** — mesure sur 416 requêtes / 2 h, corps réels du census :

1. **L'hypothèse « le préfixe bouge en amont » est RÉFUTÉE.** 8 têtes distinctes à 143 o sur 415 requêtes ; LCP entre requêtes consécutives = **1 498/1 498 o** (fenêtre entière) pour po-2024/2028/2027/2023 ; **LCP 1 498 o ENTRE machines** (les trois po partagent la même tête) ; seul ai-01 diverge à 301 o.
2. **Le mécanisme réel est l'éviction : le working set ≈ la capacité KV.** Corps médians par machine : po-2028 616 Ko / po-2024 630 Ko / po-2027 619 Ko / po-2023 592 Ko / ai-01 236 Ko ≈ **165-170 K tokens par requête** ; 5 machines ≈ **850 K tokens de working set contre 831 723 de KV** → toute session longue de plus évince une autre. Le delta de tour réel est pourtant **1-2 K tokens** (médiane) ; les p90 de 38-124 Ko sont des **nouvelles sessions**, et **29 % des requêtes re-envoient une taille déjà vue** (retries). Côté moteur : KV 80→99 %→drain /15-25 min, 39 préemptions, chunk-hit du tier 17-30 %.
3. **Levier côté hub** (transmis à claudish, `ai01-vllm-prefix-findings-20261103`, 10:13Z) : étaler/répartir les sessions longues simultanées (3 au lieu de 5), ou compacter plus tôt les sessions routées local ; demandé aussi la confirmation du delta de tour par session sur corps complets (nous ne voyons que 1 500 o).

**3bis. CORRECTION (10:5xZ) — les tiers font le travail, mon cadrage « éviction ⇒ recalcul » était court.** Compteurs cumulés depuis le boot (~11 h) : **CPU→GPU 2,78 To** (2 556 transferts, 1,09 Go moyen, **4,47 Go/s**, 621 s = 1,6 % du temps) contre GPU→CPU 371 Go. Par tier : primaire RAM 125 526 hits / 416 913 lookups = **30,1 %** ; fs 1 017 / 46 818 = 2,2 % mais **372 Go écrits contre 26,9 Go relus** (puits d'écriture, filet de rétention — attendu). **74 M tokens servis depuis les tiers sur 143,3 M de prompt = 52 % du prefill.** Le résiduel frais (~20 K/req) n'est donc pas du recalcul d'éviction : delta de tour ~1-2 K × 1 412 ≈ 2-3 M, le reste (~26 M) = **démarrages de session** (chaque session de ~160 K paie son contexte complet). Le levier hub reste utile mais **sans urgence** — correction envoyée à claudish (`ai01-vllm-prefix-correction-20261103`).

Moteur au maximum sûr (0,73, pic GPU 0 22,5-22,6 K < ligne 23 K) ; batch 8192/48 réglé ; spec-dec fermé. **Banc long-contexte suspendu par décision user** (03/11 matin, attente Qwen 4 27B).

## 03/11 09:5x-11:0xZ — Cycle : 6ᵉ triade incomplète, ★ RÉTRACTATION de ma « première signature #431 » (c'était le cap d'images, pas la fenêtre)

**Prod** : health 200 / 3,4 ms, RC=0, healthy, `StartedAt` 2026-11-02T23:29:01Z (moteur ~10,5 h), OOM 0/5 000 lignes. VRAM **GPU 0 22 694 / GPU 1 21 834** MiB (sous le seuil 23 000, dans la bande chargée 0,73) ; GPU 2 = 56 MiB (CoursIA libre). `/dev/shm` **33 G/63 G = 51 %**, 7 fichiers (tier 34,4 Go + psm courants) — pas d'orphelin. Watchdog recréé 09:17Z (mon geste de sonde), 19 OK.

**Charge** : 3,6 req/min sur 3 h (216/h), corps 100K-1M = **55 %** des requêtes (long contexte dominant), statuts 624×200 / 26×401 (poller Go mort connu). Hit préfixe **81,7 %** (153,29 M cached / 187,62 M prompt) — **en hausse** vs 79,8 % à 08:4xZ. Par source : **host (RAM) 143,41 M = 93,6 % des hits**, device 7,45 M, disk 2,56 M.

**Préemptions 39 → 49** (+10/h) ; 4 WEDGE `fail 1/2` en 17 min (09:23/09:30/09:35/09:40), **jamais 2/2**, chacun pendant un burst de prefill 5 543-7 875 t/s (contre 650 t/s en croisière) avec compteurs qui avancent (p 179,9 M → 183,5 M). = famine de prefill documentée, pas une régression. **6ᵉ triade incomplète** (hit en hausse, pas de re-prefill massif) ⇒ pas d'escalade §5quater.

**★ RÉTRACTATION — le 400 de 06:37:02Z n'est PAS un débordement de fenêtre.** Claudish a mesuré hub-side (`reqN=11222`) : 5 images dans la requête, notre `--limit-mm-per-prompt {"image":4}` (profil prod l.105) ⇒ 400 « at most 4 image(s) per prompt », classé `media`, step 0 sauté, **fallback MiniMax dans le même tour** (14,2 s, `stop=tool_use`). #431 a donc **tiré correctement** — première confirmation POSITIVE de la règle. Mon erreur : conversion octets→tokens à 4 o/token (1,11 Mo ⇒ ~279K) sur un corps **multimodal**, où le base64 pèse des centaines de Ko pour ~1-2K tokens par image. Conséquence instrumentale : le discriminant `status 400 + body_bytes > 100K` est **trop large** — il attrape les refus media ; resserrer sur la présence d'`image_url`/`input_image` dans le corps.

**Sécurité §5** : 6 IP sur 7 h, toutes connues (hairpin 990/991, interne 399, po-2027 6, web2 4, web1 2). **Zéro trafic clé scopée `external-vllm` sur la fenêtre** (Jamin/Candy silencieux). Aucune IP inconnue à 200.

**Autres** : nbaudit `ok:true`, 0 échec consécutif, 09:05:47Z — et **vague 2 armée** (`subpath: ["19451:Image/"]`, 3 carnets/série) : le fanion du 10/10 est levé. G: 84 %, sonde d'écriture OK. Marge commit hôte **62,4 %** (249,4/399,8 Go) — très en dessous du seuil 85 %.

## 03/11 12:43Z — Cycle : préfill soutenu 5,4K t/s, ★ GPU 0 franchit 23 000 (23 115) ; ★ scanner ZOLTRAAK (tous 401) ; hit intervalle 76,6 %

**Prod** : health 200 / 7,1 ms, RC=0, healthy, `StartedAt` 2026-11-02T23:29:01Z (12,2 h), OOM 0/5 000 lignes, `/dev/shm` 33 G = 51 %, 3 conteneurs Up. **VRAM GPU 0 = 23 115 MiB — PREMIER FRANCHISSEMENT du seuil d'alerte 23 000** (marge 1 449 MiB ; GPU 1 21 834 stable). Un point isolé en charge, à confirmer au prochain cycle ; si confirmé en charge, la ligne du profil dit `GPU_UTIL_SWIFT15=0.70` au prochain restart (geste à GO user, jamais auto).

**Charge (intervalle 09:55→11:43Z, 108 min)** : prompt tokens **187,62 M → 222,55 M = +34,9 M ≈ 5 390 t/s de prefill soutenu** (moyenne, pas des bursts isolés) ; décode 61 t/s ; 275 req/h (census 2 h, en hausse de 216). **Hit préfixe intervalle 76,6 %** (+26,8 M cached / +34,9 M prompt) — l'amortissement tient (76-82 % sur la journée), pas de triad completion. Corps 100K-1M = 41 % (en baisse de 55 %). Préemptions **49 → 70** (+21). **7 WEDGE `fail 1/2` sur l'intervalle (10:15→11:07), jamais 2/2**, pendant les prefills massifs — la famine documentée ; 109 OK. e2e cumulé > 240 s : 378/2 307 = **16,4 %**.

**★ Sécurité — scanner `ZOLTRAAK`** : IP `31.77.203.199` (hors carte) sonde `/v1/models` par salves espacées de quelques heures (02/11 16:09Z, 03/11 00:22/06:25/08:33/10:35Z), UA `ZOLTRAAK/0.2.0 (security-research; chess)`, **deux préfixes d'auth inconnus** (fp `ccd500f719e4`, fp `64a6d7ec06fd`). **Tous 401 — zéro 200, zéro inférence, porte tenue.** Arbitrage porté au registre (Q54 : laisser / bloquer hub / bloquer pare-feu). Aucune des IPs connues ne dérape ; trafic externe scopé toujours silencieux.

**Autres** : e2e bucket `le="240.0"` — le suffixe `.0` m'a piégé une 3ᵉ fois (regex `le="240` nu désormais). nbaudit ok (vague 2 `Image/` active). GPU 2 = 56 MiB.

## 03/11 13:43Z — Cycle : GPU 0 confirmé >23 000 (23 175, 2ᵉ lecture) — règle 0.70 armée pour le prochain restart ; la vague de prefill continue (4,8K t/s)

**Prod** : health 200 / 12,5 ms, RC=0, healthy, `StartedAt` inchangé (14,2 h), OOM 0/5 000, `/dev/shm` 51 %, 3 conteneurs Up.

**★ VRAM GPU 0 = 23 175 MiB — 2ᵉ lecture consécutive au-dessus du seuil 23 000** (11:43 : 23 115 → 13:43 : 23 175, +60 MiB/2 h ; GPU 1 inchangé 21 834 ; marge 1 389 MiB). Cohérent avec un high-water d'allocateur sous prefill soutenu (leçon 09/10 : pas une fuite). **La condition de la règle pré-écrite du profil est remplie : `GPU_UTIL_SWIFT15=0.70` au prochain restart** (coût ≈ −45K tokens KV sur 831 723) — le restart reste à GO user, la valeur elle-même est déjà tranchée par le profil. Pas de question de registre nouvelle.

**Charge (11:43→13:43Z)** : +34,5 M tokens prompt en 120 min = **4 790 t/s de prefill soutenu** (la vague de 5,4K t/s continue, légèrement en retrait) · décode 56 t/s · 186 req/h (en baisse de 275) mais corps 100K-1M = **54 %** (en hausse) — moins de requêtes, chacune plus grosse · **hit intervalle 78,8 %** (amortissement stable 76-82 % toute la journée) · préemptions 70→78 (+8, ralentit) · seulement **2 WEDGE fail 1/2 sur l'intervalle** (11:47, 13:07), jamais 2/2 · e2e cumulé >240 s : 16,6 % (437/2 632).

**Sécurité §5** — trois IPs nouvelles, aucune alerte (zéro 200 inconnu) : `92.184.113.3` ×4 tous 200 sous fp `be312daf7c1c` (**= auth_prefix de la clé MEDIUM elle-même**, UA OpenAI/JS) et famille mobile Free 92.184.x = famille de po-2027 (3ᵉ adresse, rotation CGNAT mobile — SUPPOSÉ, attribution famille+clé, pas certain) · `34.77.99.151` ×1 401 sur `/v1/.env` (bot de bruit internet cherchant des .env exposés, UA Mozilla — refusé) · `127.0.0.1` ×2 401 `/v1/models` (sonde locale sans clé, curl 8.21 ≠ watchdog 8.23). Scanner ZOLTRAAK silencieux sur la fenêtre. Clé scopée externe toujours silencieuse.

**Autres** : nbaudit `ok:true` 13:31Z (vague 2 `Image/`) · G: OK · marge commit hôte 64,9 %.

## 03/11 15:43Z — Cycle : GPU 0 3ᵉ lecture >23 000 (23 297) et **discriminant desktop tranché** ; ★ `WEDGE-BUSY` vu en production ; deux réponses de claudish qui ferment une hypothèse

**Prod** : health 200 / 4,0 ms, RC=0, healthy, `StartedAt` 2026-11-02T23:29:01Z (16,2 h), OOM 0/5 000, `/dev/shm` **33G/63G = 51 %** (plancher du tier, zéro orphelin), 3 conteneurs Up, GPU 2 = 56 MiB.

**★ VRAM GPU 0 = 23 297 MiB — 3ᵉ lecture consécutive au-dessus du seuil 23 000, et la plus haute à ce jour** (11:43 : 23 115 → 13:43 : 23 175 → 15:43 : **23 297**, +122 MiB/2 h ; marge **1 267 MiB**). **Le discriminant est enfin net, et il désigne le desktop, pas le moteur** : sur les trois lectures, **GPU 1 — même moteur, même charge, sans bureau Windows — est rigoureusement plat à 21 834 MiB**. Un moteur qui grossirait ferait monter les deux cartes ; seule la carte qui porte le bureau monte. Le surcoût est donc `~1 463 MiB` de desktop + high-water d'allocateur, conformément à la lecture du 28/10 (18 entrées `--query-compute-apps` toutes sur GPU 0, aucune sur GPU 1). Cela **ne change pas** la règle du profil (`GPU_UTIL_SWIFT15=0.70` au prochain restart, condition remplie depuis la 2ᵉ lecture), mais cela change sa justification : ce n'est pas le moteur qui rétrécit la marge de boot, c'est le bureau qui la mange — et la marge de 1 267 MiB reste au-dessus du seuil de 1,5 GiB historiquement associé au boot-OOM, donc **rien à faire dans l'urgence**. Aucun geste, aucun restart sans GO user.

**Charge** : census 3 h = **526 requêtes / 179 min = 176 req/h** · **488 × 200, 38 × 401, ZÉRO 400** (aucune signature de débordement de fenêtre ni de plafond média sur la fenêtre) · corps 100K-1M = **288/526 = 55 %** (le régime long-contexte est devenu la norme, pas l'exception).
**Prefill**, ancré sur les `snapshot p=` du watchdog lui-même (même instrument, horodatages adjacents — pas de dérivation entre cycles) : `13:48:23 p=258 585 834` → `15:36:42 p=289 069 749` = **+30,48 M tokens en 108 min = 4 703 t/s**. Cumulé depuis le boot : **290,26 M prompt / 16,24 h = 4 966 t/s de moyenne**.
**Préemptions 78 → 85** (+7, même pente lente que l'intervalle précédent) · KV `kv_cache_usage_perc` **92,2 %** · `num_requests_waiting = 2, tous en reason="deferred", capacity = 0` (le moteur diffère, il ne refuse pas) · **hit préfixe cumulé 80,5 %** (233,78 M servis / 290,26 M prompt : `host` 220,05 M, `device` 9,59 M, `disk` 4,14 M).
⚠ **Le taux d'hit de l'INTERVALLE n'est pas isolable ce cycle** : je n'avais pas snapshotté les compteurs au cycle précédent, et l'ancre 187,62 M/153,29 M du rapport 11:43Z **ne se réconcilie pas** avec la série du watchdog (elle impliquerait ~7 100 t/s sur 4 h contre 4 700 mesurés). Je ne publie donc pas de chiffre d'intervalle plutôt que d'en fabriquer un. **Correctif d'instrument appliqué** : `.tmp/metrics_snapshot_<ts>.txt` écrit ce cycle (15 compteurs) — le prochain cycle calcule un delta exact.

**★ `WEDGE-BUSY` observé en production pour la première fois** — la conception watchdog v6.2 (« ne jamais redémarrer un moteur dont les compteurs avancent ») a fait exactement son travail : `15:36:42 WEDGE health=200 decode=000 (fail 1/2)` → `15:38:42 WEDGE-BUSY … counters ADVANCED (p 289 069 749→289 412 101, g 3 461 816→3 467 831), engine is working, NOT restarting (streak 1, alert every 10)` → `15:40:43 RECOVERED`. Sur la fenêtre du `--tail 4000` : **24 WEDGE `fail 1/2`, un seul devenu BUSY, ZÉRO 2/2, zéro restart.** C'est la famine de prefill documentée, vue par l'instrument qui sait la distinguer d'une panne.

**Tiers** : CPU→GPU **4 487,9 GB** cumulés, GPU→CPU 586,1 GB · tier RAM `0:primary` 204 616 hits / 678 048 requêtes = **30,2 %** · tier fs `1:TouchOnHitFsTier` 1 634 / 77 084 = **2,1 %**, 587,0 GB écrits pour 43,2 GB relus (puits d'écriture assumé).

**Sécurité §5** — **zéro 200 hors carte connue**. `92.184.113.3` ×6 toutes 200 (corps 22-56 Ko, UA OpenAI/JS, fp `be312daf7c1c` = auth_prefix MEDIUM) = famille Free mobile po-2027, 4ᵉ salve de la journée · `34.77.99.151` ×2 401 sur `/v1/.env` (bruit internet) · **`5.133.76.118` ×1 401 sous fp `1f7f6080cb65`** = la clé morte du poller Go déjà connue, pas une clé neuve. Scanner ZOLTRAAK silencieux · clé scopée externe silencieuse.

**Deux réponses de claudish, et elles ferment une hypothèse de la lane** :
1. **#431 couvre bien le dépassement de fenêtre en TEXTE PUR.** Réponse de code (`composed-handler.ts:1660-1688` `rememberOverflowCap`, `x-claudish-step-skip: context` l.1988-2002) **et** de terrain : **83 débordements haiku→swift le 27/10, chacun suivi de `STEP-ADVANCE haiku → role:sonnet`** (PR #709). **Je retire mon hypothèse inverse** (« la première occurrence texte pur prouverait que #431 ne couvre pas ce cas ») — elle était fausse et n'avait aucun fondement mesuré de mon côté. Le discriminateur `image_url`/`input_image` de la spec reste utile, mais comme **qualificateur** (fenêtre vs plafond média), plus comme détecteur de trou.
2. **Findings préfixe : (a) pris** — LCP corps complet + delta par tour/session, livrés avec M1 ; **(b) concurrence des sessions longues et (c) compaction plus tôt = leviers L-8/L-4 soumis à accord user**, en attente du résultat de M1. Rien à faire de mon côté.
   **Question B3 en retour** (« qui consommait `deepseek-v4-flash-vision-exp` en août ? ») : **pas nous, prouvé plutôt que supposé** — l'identifiant est absent de `~/.claudish/config.json` d'ai-01 (qui déclare `deepseek-v4-flash-0731`, `-v4-pro`, `-v4.1-flash`) et de `sk_agent_config.json` ; il n'apparaît dans le dépôt que comme **modèle supporté par vLLM** (`recipes/models/deepseek-ai/…yaml`, `vllm/models/deepseek_v4/common/vision.py`, tests). Ce que je ne peux **pas** affirmer : qu'aucun processus de la machine ne l'a appelé en août — notre census ne garde que 1-3 h de journal. Répondu tel quel, avec le discriminant image proposé et la remarque que les en-têtes `x_claudish_*` ne sont vivants que depuis le 28/10 (inutilisables sur août).

**Condensation** : 1 séquence de repli cloud `13:48:32 → 13:50:42` (disjoncteur HALF-OPEN → `cloud fallback succeeded` ×3 → `Condensation completed`) et le résumé de 14:49:43Z porte **« modèle primaire en échec »** pour la jambe statut. Dégradation gracieuse, mais **le blocage structurel « condensation couplée à vLLM dégradé » est toujours vivant** sous charge — 3ᵉ cycle consécutif.
**WARN RSM** (périmètre voisin, à relayer, pas à traiter) : `MessageManager Message not found` ×5 (ids `c2761-dispatch-*`, `ai01-dispatch-po2023/po2024-20261103d`) · `BaselineManager NonNominativeBaselineService non disponible` ×2.

**Autres** : nbaudit `ok:true` 15:31:35Z, rc runner/deliver 0/0, `consecutive_failures 0`, 5 séries, **`subpath ["19451:Image/"]` = vague 2 toujours armée** · G: 85 % (3,1 T/3,7 T) et **write probe OK** (pas de HANG) · marge commit hôte **65,9 %** (263,5/399,8 GB, marge 136,3 GB — très loin du seuil 85 %).

## 03/11 16:06:51Z — FENÊTRE EXÉCUTÉE : `gpu-util 0.73 → 0.71` (décision user Q55) — boot 230 s, **KV 776 824**, décor récupéré sur GPU 0

**Décision.** Le user retient **0,71**, pas le 0,70 que prescrivait la règle pré-écrite. C'est le bon arbitrage et il mérite d'être écrit : la règle « GPU 0 > 23 000 → 0.70 » avait été écrite en supposant un moteur qui grossit ; la mesure du cycle a montré le contraire (GPU 1 plat à 21 834 sur trois lectures, le bureau fait la différence). 0,71 garde **60 % du bénéfice de marge pour les deux tiers du prix**.

| | 0,73 (avant) | 0,71 (après) | Δ |
|---|---|---|---|
| KV GPU | 831 723 | **776 824** | **−54 899 (−6,6 %)** |
| Concurrence max (contextes 262K) | 3,17 | **2,96** | −0,21 |
| VRAM à froid GPU 0 / GPU 1 | 23 297 (en charge) / 21 834 | **20 668 / 19 174** | marge 1 267 → **3 896 MiB** |

**Le KV réel est à 0,1 % de l'interpolation** (prévu 777 700, mesuré 776 824) — la relation gpu-util↔tokens est donc quasi linéaire sur cette plage, ce qui rend le prochain arbitrage calculable sans fenêtre.

**Exécution, dans l'ordre exigé.**
1. **Annonce sur `global` AVANT le geste** (16:06Z annoncé, ~4 min, cross-post **3/3 OK** : machine ai-01, `po-2028:CoursIA`, `po-2025:claudish`) — leçon du 01/11 : le GO autorise le geste, il ne dispense pas d'annoncer.
2. **`GPU_UTIL_SWIFT15=0.71` persisté dans `myia_vllm/.env`** — sans ça, un recreate futur serait retombé **silencieusement** à 0,73 (défaut du profil). Puis **défaut du profil passé à 0.71** lui aussi (le dépôt porte la production, pas seulement le `.env` local).
3. **`docker compose config` vérifié AVANT** : `--gpu-memory-utilization 0.71` rendu.
4. **Recreate, pas restart** : `up -d --no-deps vllm-medium-swift15-27b` à **16:06:51Z**. L'env est figé à la création du conteneur — un `docker restart` n'aurait rien appliqué.
5. **Vérification.** `StartedAt 16:06:57Z`, **health 200 à 16:10:45Z = T+230 s** ; `cache_config_info` porte `gpu_memory_utilization="0.71"`, `kv_cache_size_tokens=776 824`, `kv_cache_max_concurrency=2.96`, `cache_dtype nvfp4`, `block_size 1424`, `kv_offloading_size 32` ; **génération réelle** par le watchdog (`16:10:59 OK health=200 decode=200`), pas un `/health` seul ; `RC=0`, aucune boucle.

**Ce que la fenêtre a coûté** : les requêtes en vol à 16:06Z ont été coupées (6 en exécution, 4 en file, KV 95,2 % à l'instant de l'annonce). Les blocs survivent dans le tier disque et reviennent par replay.

**Le correctif `/dev/shm` a fonctionné sans intervention** : `/dev/shm` à 32G/63G = 51 % après le boot, **zéro orphelin, aucune purge manuelle**. C'est exactement le scénario qui avait coûté 91 min d'indispo le 01/11 (l'orphelin du tier bloquant tout redémarrage) — la purge d'entrypoint de la PR #318 l'a absorbé seule. **Deuxième confirmation de ce correctif en conditions réelles.**

**⚠ Écart d'instrument à corriger un jour** : `docker inspect .Config.Cmd` rend la chaîne de commande **avec la clé d'API en clair** (`--api-key d9164427…`). Je ne la recopie pas dans les rapports ; toute extraction d'args doit filtrer cette ligne. Un `grep -o 'api-key .*'` mal placé publierait le secret — c'est le genre de fuite qui a déjà coûté une rotation le 30/09.

## 03/11 17:41Z — Cycle : premier cycle complet à 0.71 — VRAM 22 267 en charge (marge retrouvée) ; ★ le ratio prefix LU SEUL fabrique une fausse panne (2,8 % vs 86 % réels) ; spec corrigée

**Prod** : health 200 / 3,7 ms · RC=0 · `StartedAt` 16:06:57Z (premier cycle complet sous 0,71) · OOM 0/2 213 lignes · 0 ligne d'erreur moteur · shm 33G/63G = 51 % (plancher du tier, zéro orphelin — la purge #318 tient en continu) · 3 conteneurs Up.

**VRAM en charge @0.71 : GPU 0 22 267 / GPU 1 21 020 MiB** — bande attendue confirmée, **~733 MiB sous la ligne 23 000** là où 0,73 tenait 23 115-23 297. Le bénéfice de marge de la fenêtre est donc mesuré en charge, pas seulement à froid (3 896 MiB à froid). KV 85-97 % selon l'instant (85,1 % au relevé final), préemptions **9 stables** sur les deux relevés du cycle (0→9 post-boot, pas de série montante), 4 running / 1 waiting deferred / capacity 0.

**★ La leçon du cycle — un ratio qui ne mesurait pas la bonne chose.** En cours de cycle, `prefix_cache_hits_total/prefix_cache_queries_total` = **2,8 % cumulé, +0 hit sur +412 700 requêtes d'intervalle** : lu comme « amortissement cassé à 0,71 » (contre 80 % avant le recreate). **Rétracté dans le même tour** par la bonne formule : `Σ prompt_tokens_cached_by_source / prefix_cache_queries_total` = **(27 483 744 host + 903 504 disk + 921 488 device) / 34 122 809 = 86,0 %**. Le compteur `prefix_cache_hits_total` ne compte que le **device (GPU)** ; à 0,71 avec working set > KV GPU, **le tier RAM sert l'essentiel** (27,5 M tokens = 81 % du cache servi) et le tier fs 0,9 M post-restart. L'amortisation s'est donc **reconstruite à 86 % en ~2 h après le recreate** — mieux que les 80,5 % cumulés d'avant fenêtre. **Aucun coût d'amortissement mesurable du 0,71 à ce jour.**

**Conséquence immédiate : la spec était fautive.** §5quater point 1 grepait `prefix_cache|gpu_prefix_cache|cpu_prefix_cache` (queries|hits) — en v0.32, ça ne retourne que les compteurs **device-only** et remanufacture la même fausse panne au prochain cycle. Corrigé dans ce cycle : la formule canonique est désormais `Σ cached_by_source{device,host,disk,p2p} / prefix_cache_queries_total`, avec l'avertissement écrit dans la spec.

**Charge** : 443 req / 118,8 min = **~224 req/h** · 423×200 · 18×401 (poller Go mort `37.230.119.250` fp `1f7f6080cb65`, 0 inférence — inerte connu) · **2×500 isolées au même instant 16:46:52Z** (sonde curl + 1 requête hub 667 Ko, aucune trace dans le log moteur, aucune récidive sur 2 h — transitoire, non poursuivi) · **ZÉRO 400** (signature overflow texte toujours absente ; le cas media non plus n'a pas récidivé) · UA : Bun 267 (hub), curl 129 (sondes), OpenAI/JS 23, Go 17.

**Sécurité §5** : zéro IP inconnue avec 200 (site hairpin `90.65.170.144` 275, po-2027, web1/web2) · le scanner ZOLTRAAK `31.77.203.199` **absent de la fenêtre 2 h** (ni 200 ni 401) — blocage pare-feu délégué à po-2023:Maintenance (Q54 répondue), effet à confirmer sur la disparition durable.

**Coordination** : claudish B3 **clos de leur côté** (échantillon M1 : aucune requête vision dans la classe sans préambule Claude Code ; notre réponse bornée acceptée) ; leviers (b)/(c) attendent le tableau M1. **WARN flotte** : limite secondaire GraphQL par UTILISATEUR (tous jetons) bloquée ce soir — en-têtes et `rate_limit` menteurs, seul le corps d'une vraie requête dit vrai ; nous sommes REST-only, non affectés, mais ça valide la règle une deuxième fois. Croisement non tranché : po-2027 mesure des **headers hub à 11,3 s** (flap heartbeat) pendant que nos sondes profondes passent — notre moteur à KV 85-97 % est un contributeur *possible*, pas démontré.

**Autres** : nbaudit `ok:true` 17:26Z (`consecutive_failures 0`, **vague 2 `Image/` armée et saine**) · G: OK write probe · marge commit **65,8 %** · condensation nominale (repli cloud unique 13:50, pendant la fenêtre — attendu ; primaire reconstruit 16:04/16:46) · snapshot compteurs `.tmp/metrics_snapshot_20261103T1745Z.txt` (désormais avec `cached_by_source`) pour delta exact au prochain cycle.

## 03/11 20:10Z — Cycle : delta d'intervalle PROPRE à 0,71 — **hit 90,6 %** (formule corrigée), VRAM plate sur 2 h, zéro 400/500, scanner absent 2ᵉ cycle

**Premier delta calculable depuis la correction de formule** (snapshot 17:45Z → 20:10:50Z, 145 min) : **+51 036 805 requêtes prefix, +46 260 704 tokens servis du cache = 90,6 %** (device 62 % / host 36,5 % / disk 1,7 %). Le préfill **calculé** réel tombe à ~550 t/s (contre ~5 900 t/s reçus) — c'est exactement le régime attendu : le working set paie son delta, pas son contexte. Cumulé depuis le boot : **88,7 %**. Préemptions 9→14 (**+5**, pas de série montante), KV 90,1 %, 4 running / 2 waiting, fs tier **+359 chunk-hits** (+795 K tokens disque). **L'amortissement à 0,71 non seulement tient, il s'améliore** — la question « l'offloading fait-il son travail ? » a maintenant deux cycles de réponse chiffrée.

**Prod** : health 200 / 2,9 ms · RC=0 · `StartedAt` 16:06:57Z (**4 h**, aucun restart) · OOM 0/5 000 · 641 sondes OK · **5 WEDGE `fail 1/2` récupérés, zéro 2/2** · shm 33G/63G = 51 % · 3 conteneurs Up.

**★ VRAM PLATE sur 2 h — le point qui clôt la question de la dérive à 0,71** : GPU 0 **22 267 → 22 285 MiB (+18)**, GPU 1 **21 020 → 21 020 (identique bit à bit)**. Le high-water est atteint, il ne monte plus ; 733 MiB de marge sous la ligne 23 000, stable. Deux points ne font pas une pente, mais un **plateau** sur 2 h en charge constante est un autre fait : le 0,71 a bien acheté la marge sans coût mesurable.

**Charge** : 590 req / 150 min = **~236 req/h** · **566×200, ZÉRO 400, ZÉRO 500** · 24×401 = poller Go mort `37.230.119.250` (22, inerte) + clé morte web2 `b2082455ef36` (2, connue) · corps 100K-1M = **54 %** · seules IP non-internes avec 200 : hairpin du site `90.65.170.144` (330) — **zéro IP inconnue, scanner ZOLTRAAK absent pour le 2ᵉ cycle consécutif** (le blocage po-2023 tient, Q54 confirme sur la durée).

**Autres** : nbaudit `ok:true` 20:05:56Z (vague 2 `Image/`, 0 échec) · G: write OK, 85 % · marge commit **68,2 %** · condensation nominale (aucun repli cloud depuis 13:50, seulement 2 reconstructions de client 18:10/18:42) · RSM : `NonNominativeBaselineService` ×6 en 2 s à 19:38 (périmètre voisin, récurrent connu) · snapshot compteurs réécrit pour le prochain delta.

**Clôture** : PR toujours impossible (Q56 — jeton `jsboige` invalide), commit en push direct main + branche témoin, comme documenté.

## 03/11 22:11Z — Cycle : hit 78,9 % (host porte 98,5 % du servi), préemptions +19 (série qui accélère 0→9→14→33), VRAM plateau 3ᵉ lecture ; ★ nouveau IP scanner-family avec clé morte ; compte gh re-dérivé puis flux PR ré-exercé

**Delta d'intervalle** (20:10:50Z → 22:11:12Z, 120 min) : **+34 716 266 requêtes prefix, +27 398 896 servis = 78,9 %** — en baisse depuis 90,6 % mais sain. **Le profil de service a changé : le device (GPU) ne sert presque plus rien cet intervalle (+362 864 tokens, contre +28,6 M au précédent) — le tier host porte 98,5 % du cache servi** (+27,0 M). Lecture : la vague du soir apporte des sessions neuves (préfixes froids, servis en RAM après premier passage) et/ou le LRU GPU évite plus. Préfill reçu ~4 811 t/s, **calculé ~1 002 t/s** (contre 550 au précédent) — le moteur travaille plus pour le même volume.

**★ Préemptions : 14 → 33 (+19)** — la série s'accélère (0→9 sur 2 h, +5, puis +19), KV 81-90 %. Toujours pas de dégénéré : 738 sondes OK, **5 WEDGE `fail 1/2` + 1 WEDGE-BUSY, tous récupérés, zéro 2/2, zéro restart**. Le seuil d'escalade du dashboard (préemptions >15) est franchi en intervalle — mais l'escalade §5quater exige la TRIADE (hit cassé + re-prefill massifs + préemptions) : le hit est à 78,9 %, la triade n'est PAS réunie. **Point de watch prioritaire au prochain cycle** : si +19 se répète ET que le hit passe sous ~50 %, la triade se constitue → registre.

**VRAM : plateau confirmé 3ᵉ lecture** — GPU 0 22 301 (+16), **GPU 1 21 020 identique pour la 3ᵉ fois consécutive**. À 0,71, la marge est stable sous charge du soir.

**★ Sécurité — nouveau venu dans la famille du scanner** : `31.77.254.4` ×2 **401** avec l'empreinte de la clé morte nanoclaw `1f7f6080cb65` (la même que le poller Go mort `37.230.119.250`, ×18). **Aucun 200, aucune inférence.** L'espace `31.77.x` est celui du scanner ZOLTRAAK (`31.77.203.199`, bloqué po-2023) — un IP frère sonde avec une **vraie valeur de clé flotte périmée** en main. Faits : la clé est morte (401), l'exposition est qu'un tiers détient une valeur de clé réelle. **Addendum envoyé à po-2023:Maintenance** (étendre le blocage ou couvrir la famille). Census : 367×200, **zéro 400, zéro 500** ; `92.184.113.170` ×2 200 = famille CGNAT Free mobile po-2027 (SUPPOSÉ, plage connue).

**⚠ Compte gh RE-DÉRIVÉ** : `gh api user` rend `myia-ai-01` à 22:1xZ — une autre lane de la machine a rebasculé la config globale depuis la re-auth user de ~21:05Z. Le jeton `jsboige` est bon (le commentaire #4521 de 21:12Z est passé) ; c'est le **switch global par lanes concurrentes** qui dérive. Remède tenu : `gh auth switch -u jsboige` + vérification `gh api user` **immédiatement avant chaque écriture**. Ce cycle ré-exerce le flux PR complet.

**Autres** : nbaudit `ok:true` 22:05:58Z (vague 2 `Image/`)

## 04/11 00:49Z — Cycle : hit 79,5 % stable, préemptions +11 (44 cum), KV 98,4 % plancher haut ; ★ RÉTRACTATION Q54 — le blocage n'a JAMAIS été appliqué

**Prod** : health 200 (3,6 ms), RC=0, boot stable (03/11 16:06:57Z), 0 OOM, 3 conteneurs. VRAM 4ᵉ lecture de plateau : GPU 0 **22 311** (22 267→22 285→22 301→22 311, +44 sur 8 h), GPU 1 **21 020 bit-identical ×4** — marge 689 MiB sous la ligne 23 000. `/dev/shm` 33G/63G (51 %, sous le seuil 45G).

**§5quater** (intervalle 158 min vs snapshot 22:11Z) : queries +25,1M, servi +20,0M ⇒ **hit intervalle 79,5 %** (vs 78,9 % — stable), **host porte 97,9 %** du servi (device 146 K, disk 286 K). **Préemptions 33→44 (+11)** — série 0→9→+5→+19→+11 : le +19 ne se répète pas tel quel mais la série continue. **KV usage 98,4 %** (vs 91 %) — plancher haut jamais vu à 0,71 ; la triade d'escalade reste NON réunie (hit sain). Cadence : 8 `WEDGE fail 1/2` (jamais 2/2) 22:01→23:34Z, compteurs en progression continue ; fenêtre watchdog p 117,7→142,5M / g 1,20→1,43M ≈ **4 441 t/s prefill reçus vs 41 t/s decode** — régime ultra-asiatique en prefill (rejoues de contexte long), cohérent avec le census (55 % des corps >100K).

**★ Q54 — RÉTRACTION (po-2023 `msg-20261103T235118-587ncn`)** : le blocage pare-feu **n'a jamais été appliqué** — la fenêtre UAC de 22:24Z a été auto-rejetée (secure desktop), la règle est absente de `Get-NetFirewallRule`. Mon « l'IP d'origine absente 3 cycles = effet réel » était une **fausse attribution** : le journal IIS de po-2023 montre des **salves espacées de 8-16 h** (30/10 16:40, 31/10 06:25, 01/11 00:22, 01/11 16:09, 02/11 08:33, 03/11 10:35) — trois cycles sans requête = l'espace inter-salves. **Critère de retrait du registre corrigé** (la « disparition au census » ne peut plus clore l'entrée ; seule la confirmation po-2023 avec sortie relue compte). État : lanceur 2× /32 (`31.77.203.199` + `31.77.254.4`) dry-runé, une fenêtre UAC à venir ; granularité /32 acceptée (leur IIS = ~50 vhosts réels, mon « /16 sans légitime » n'était mesuré que moteur) ; **escalade convenue : 3ᵉ sibling 31.77.x ⇒ /16 sans redemander**. Prochaine salve probable dans 18:35Z→02:35Z — nous y étions à la mesure (seul .254.4 vu, 2×401).

**Census §5/§5ter** : zéro 400 (signature #431 muette = elle tient), **2×500 historiques expliqués** (01/11 16:30:29Z = mort moteur documentée ; 03/11 16:06:52Z = instant exact du recreate 0,71). Clés : MEDIUM 2 258, nanoclaw morte 122, web2 morte 2. `92.184.113.170` 2×200 sous MEDIUM (OpenAI/JS, 19K/57K) = rotation CGNAT po-2027 **SUPPOSÉ** (déjà vue `92.184.144.96` le 01/11) — **DM de réclamation envoyé** à po-2027:claudish. Familles scanners : 31.77.254.4 2×401, aucune 200.

**Autres** : nbaudit `ok:true` 23:06Z (vague 2 `Image/` armée)

## 04/11 02:11Z — Cycle : hit 75,6 %, préemptions +17 (deuxième intervalle haut), VRAM sort du plateau ; ★ census tranché par motif (92.184.113.170 = signature po-2027, pas une intrusion) ; saturation vécue côté OWUI

**Prod** : health 200 (4,7 ms), RC=0, boot stable (03/11 16:06:57Z), 0 OOM/5 000, 3 conteneurs. **VRAM : la VRAM est sortie du plateau** — GPU 0 **22 561** (+250), GPU 1 **21 292** (+272, elle était bit-identical ×4). Les deux montent ensemble = croissance moteur sous charge (graphs élargis), pas le décor desktop ; marge GPU 0 = **439 MiB** sous la ligne 23 000. `/dev/shm` 51 %.

**§5quater** (intervalle 82 min) : queries +33,59M, servi +25,40M ⇒ **hit 75,6 %** (déclin lent 90,6→78,9→79,5→75,6). **Préemptions 44→61 (+17)** — série 0→9→+5→+19→+11→+17 : **deuxième intervalle haut consécutif**, dans la bande +15-20 du critère. **La triade reste NON réunie** (hit 75,6 % >> 50 %) mais le watch se resserre : un intervalle encore ≥ +15 **avec** hit < 50 % ouvrira le registre. KV 98,4→89,7 % (relâché). Régime : ~6 742 t/s prefill reçus / ~66 t/s decode ⇒ ~123 K tokens reçus par requête, ~30 K recalculés chacun (éviction de working set, cohérent avec 53 % de corps >100 K).

**★ Census — l'attribution se tranche par le MOTIF, pas par la famille d'IP.** po-2027 a désavoué `92.184.113.170` sur 3 bases (aucune session locale 21:05-21:20Z, pas de credential moteur détenu, egress mesuré = `92.184.113.3`). Mesure moteur : `92.150.81.115` (po-2027 fixe) envoie **11 paires ~18-23 K puis ~54-56 K**, `92.184.113.3` (egress revendiqué) **3 paires identiques**, `92.184.113.170` **1 paire identique** (19 101 o à 21:08:27Z puis 56 767 o à 21:15:59Z) — même /24, même UA `OpenAI/JS 4.104.0`, même clé MEDIUM. **Pas une intrusion** (clé de flotte autorisée, 200, corps normaux) ; attribution **SUPPOSÉ-po-2027 (réseau)**. Note : leur base n°2 est contredite — `.3` a bien appelé le moteur en direct sous MEDIUM (3 paires le 03/11 12:29-15:21Z). Réponse envoyée avec la table.

**Saturation vécue côté consommateur** : la lane `myia-open-webui` signale à 00:16Z KV 95-98 %, tuteurs **212 s puis 78 s**. Corroboré et expliqué (file derrière les prefills longs, hit sain, tier qui porte 98 %) ; **aucun restart** — leur propre constat (resaturé 8 h après le recreate) montre qu'un restart vide le KV, pas la demande. Réponse postée avec les leviers (garde de concurrence hub, capacité = décision user, bornage côté OWUI).

**Autres** : nbaudit `ok:true` 02:05Z (vague 2) · G: write OK (87 %) · marge commit **70,3 %** · condensation : repli cloud 01:20Z (primaire re-timeout sous KV 90 %, #4527 en cours chez roo-extensions) · roo-extensions a livré ms#1644 (`f7eb1486`, rejet des résumés coupés) + bump PR #4526 + mes 2 demandes versées dans **#4527** · global : 1 ERROR = condensation tronquée de **po-2028** sur workspace-CoursIA (hors périmètre).

**⚠ Erreur d'instrument (déclarée)** : `bulk_mark_read` avec filtres vides a marqué **les 84 non-lus** au lieu des 4 adressés à la lane — RSM n'a pas de `mark_unread`. Les ~80 autres sont des dispatchs machine d'autres lanes en souffrance depuis des jours (aucune perte opérationnelle constatée), mais le marqueur est perdu. Leçon : ne plus appeler `bulk_mark_read` du tout sur cette lane, `mark_read` ciblé uniquement. · G: write OK · marge commit **70,0 %** (119,9 Go libres — la pression WSL est retombée) · condensation nominale (WARN BaselineManager horaires = périmètre RSM connu). · G: write OK · marge commit **68,7 %** · condensation : reconstructions de client 21:06-21:34 (2 fallback + 2 primaires), pas d'échec.

## 04/11 03:56Z — Cycle : hit 78,0 % (le déclin S'ARRÊTE), préemptions +7 (l'intervalle haut ne répète pas), VRAM stabilisée au nouveau plateau ; `37.230.119.250` = poller nanoclaw à clé morte (936×401, pas un scanner) ; #4527 levier 1 livré (append détaché 621 ms)

**Prod** : health 200 / 3,4 ms · RC=0 · `StartedAt` 03/11 16:06:57Z (11,8 h, zéro restart) · OOM 0/5 000 · 974 sondes OK · shm 33G/63G = 51 % (plancher tier, pas de fuite) · 3 conteneurs Up.

**§5quater (105 min)** : hit intervalle **78,0 %** (19,67 M/25,23 M) — la série de déclin 90,6→78,9→79,5→75,6 **s'inverse**. Préemptions 61→68 (**+7**) : la série 0→9→+5→+19→+11→+17→**+7** — le double intervalle haut ( +11, +17) **ne répète pas**, la triade §5quater s'éloigne. KV 94,9 % (plancher haut maintenu). Régime ~4 019 t/s prefill reçus / ~56 t/s decode.

**VRAM : le « plateau cassé » de 02:11Z était un PALIER, pas une pente** — GPU 0 **22 554** (−7) / GPU 1 **21 292** (identique au MiB près). Stabilisation au nouveau niveau en une lecture : high-water d'allocateur, marge **446 MiB** sous 23 000. Leçon confirmée : deux points ne font pas une pente (2ᵈ fois sur ce compteur).

**WEDGE-BUSY en série** : 5 × `fail 1/2` (02:55→03:28), chacun **avec compteurs avançant** (p=189.0M→195.0M, g=1.95M→2.04M sur la fenêtre) = sondes qui expirent derrière les gros prefills, jamais 2/2, zéro restart. Comportement attendu du régime documenté (28/10 : saturation = la file domine).

**Sécurité** : **aucune 200 de `31.77.x`** (Q54 : scanner dans son intervalle de salves 8-16 h, prochaine fenêtre probable ~18:35Z) · `92.184.113.170` ×2 200 (SUPPOSÉ-po-2027, connu) · **`37.230.119.250` NOUVEAU dans les records mais PAS un scanner** : 936 req / ~4 j, toutes `/v1/models`, UA `Go-http-client/1.1`, **toutes 401 avec la clé morte nanoclaw `1f7f6080cb65`** — c'est le poller Go nanoclaw (visible au census depuis ~4 j sous cette IP, ~9 requêtes/h). Zéro 200, zéro inférence, aucune action. · zéro 400 dans la fenêtre (signature #431 muette) · les 2×500 du census = les historiques (recreate 16:06Z 03/11 à 712 min ; mort 01/11 au-delà) · 1×404 `curl` sur `/v1/embeddings` à :5002 (route inexistante — client embeddings mal pointé, sans gravité).

**#4527 levier 1 LIVRÉ** (worker po-2024, `ms#1646` MERGEABLE) : `handleAppend` rend la main dès persistance du message (621 ms mesurés LLM bloqué, vs 108,5 s vécus), condensation **détachée** single-flight (`lock-held` au 2ᵉ franchissement), échec de passe sans perte, rollback `CONDENSE_DETACHED=0`, + **WARN franchissement 85 %** (nos 2 asks). 2 062 tests verts, témoin négatif prouvé. Reste : merge → bump pointeur → rebuild flotte → mesure terrain (siège ai-01 = candidat naturel, ACK envoyé). Doc : `roo-extensions#4529`.

**Condensation** : 1 échec primaire ~03:05Z (circuit breaker HALF-OPEN) **rattrapé par le cloud fallback ×3**, complétée 03:08Z = dégradation gracieuse nominale sous KV 95 %. Nouveaux WARN RSM (03:37-03:46, périmètre RSM, pas vllm) : `[DASHBOARD-FORK] #3482`, `[NUL-HEAD] #3782`, `Message not found: r1140-dispatch-*`.

**Autres** : nbaudit `ok:true` 03:05Z (vague 2 `Image/`, rc 0/0, 0 échec consécutif) · G: write OK (87 %) · marge commit **71,7 %** (113,0 Go) · inbox traité ciblé (1 non-lu = le worker report #4527, ACK + `mark_read` ciblé — la règle post-incident est tenue).

Snapshot : `.tmp/metrics_snapshot_20261104T0356Z.txt`.

## 04/11 06:11Z — Cycle : hit 91,6 % (fort rebond, device ressert 35 % du servi), préemptions +4 (décrue confirmée), palier VRAM tenu ; ★ G4 #682 AC fermé — `x-claudish-*` capturés par le middleware, mais workspace TOUJOURS `unknown`

**Prod** : health 200 / 3,6 ms · RC=0 · `StartedAt` 03/11 16:06:57Z (14 h, zéro restart) · OOM 0/5 000 · 1 171 sondes OK · shm 33G/63G = 51 % · 3 conteneurs Up.

**§5quater (135 min)** : hit intervalle **91,6 %** (49,49 M/54,05 M) — fort rebond depuis 78,0 %. Ce n'est pas le tier qui fait le travail ici mais le **device** : +17,5 M tokens servis depuis le GPU (35 % du servi, contre ~15 % aux cycles précédents) = régime du matin où les sessions récurrentes retombent sur des préfixes encore chauds en VRAM. Préemptions 68→72 (**+4**), décrue confirmée (série 0→9→+5→+19→+11→+17→+7→+4). KV 94,3 %. Régime ~6 692 t/s prefill reçus / ~80 t/s decode.

**VRAM** : palier tenu — GPU 0 **22 542** (−12) / GPU 1 **21 292** (identique au MiB, 3ᵉ lecture consécutive). Marge 458 MiB sous 23 000.

**WEDGE-BUSY ralenti** : 2 seulement (04:43, 05:55) sur 135 min, compteurs avançant à chacun, jamais 2/2.

**★ G4 #682 — AC FERMÉ** (po-2025:claudish demandait le relevé moteur) : le middleware `error_source_capture` **capture bien `x_claudish_client` + `x_claudish_machine`**, et la fenêtre du fichier couvre **105,6 h** (≈ 28/10 → maintenant), soit exactement la fenêtre demandée. Depuis le restart hub 19:44:22Z : **1 159 requêtes porteuses sur 2 082** (po-2028 356 · po-2024 286 · po-2023 238 · po-2027 118 · ai-01 116 · unknown:unknown 45 · absent 923 = consommateurs directs hors hub). Fenêtre entière par machine : po-2024 4 609 · po-2023 3 227 · po-2027 2 562 · po-2028 2 062 · ai-01 971. **Finding à leur rendre : la partie workspace vaut `unknown` dans 100 % des cas** (1 159/1 159) — la granularité `machine:workspace` visée n'est pas atteinte, seul le niveau machine l'est. Relevé + ligne d'exemple postés en commentaire de [claudish#682](https://github.com/jsboige/claudish/issues/682#issuecomment-6624027911) (c'est l'AC qui ferme G4).

**Census 7 h** : toutes les IP à 200 sont connues (site hairpin 833 · local sans XFF 535 · po-2027 8 · web1 2 · web2 `51.75.200.22` 2) · **31.77.x : aucun trafic** (salve suivante attendue ~18:35Z) · statuts 200×1 378 / 401×68 / 404×1 · **zéro 400, zéro 500**. Tailles : 773 corps 100K-1M sur 1 447 = régime gros corps inchangé.

**Coordination** : po-2027 a fait sa chasse bornée (sidecar 0 trafic moteur, aucun customEndpoint, aucun credential) et **accepte l'attribution SUPPOSÉ-po-2027/hygiène** ; ils proposent un réflexe `Get-NetTCPConnection -RemotePort` à la prochaine paire ~19K/56K — accepté (réponse envoyée). Message machine-addressed `po-2024:CoursIA-2` demandant un `APPROVED` formel sur #24561 : **hors mandat de cette lane** (pas de revue, pas d'approbation à l'aveugle, leur registre réserve la levée au coordinateur) — réponse de cadrage envoyée, la demande reste pour `myia-ai-01:CoursIA`/user, signalée ici. Global : 2 `ASK-USER` d'autres lanes + embeddings po-2023 rétabli 05:26Z (72 min d'indispo, hors périmètre vllm).

**§2 Condensation** : 2ᵈ échec primaire ~05:52Z rattrapé par le cloud fallback ×3 (complétée 05:53Z) — même motif qu'à 03:05Z, cadence ~3 h sous KV 94 %. WARN RSM nouveaux : `Append lock budget exhausted (PG held) — fail-open (#3205)` à 05:59:54 (précédé de `Tool call SLOW: roosync_dashboard`), `[STALE-FILE #3230]`, `[PG-PRIMARY #4131]` miroir GDrive échoué/expiré (PG porte seule) — **périmètre RSM**, notre probe d'écriture G: reste OK. Ces WARN renforcent l'intérêt de ms#1646 (append détaché) une fois déployé.

**Autres** : nbaudit `ok:true` 05:06Z (vague 2 `Image/`, 0 échec) · G: OK 87 % · marge commit **73,9 %** (104,4 Go) · inbox soldée en ciblé (3 messages, 3 réponses, 3 `mark_read` — règle tenue).

Snapshot : `.tmp/metrics_snapshot_20261104T0611Z.txt`.

## 04/11 08:11Z — Cycle : hit 81,0 % (le rebond s'estompe, le device retombe à 2,6 % du servi), préemptions +11, palier VRAM tenu (4ᵉ lecture) ; ★ ms#1646 VIVANT sur ce siège après le rebuild RSM de 07:32Z — mais le primaire échoue à chaque passe

**Prod** : health 200 / 3,9 ms · RC=0 · `StartedAt` 03/11 16:06:57Z (16 h, zéro restart) · OOM 0/5 000 · 1 274 sondes OK · shm 33G/63G = 51 % · 3 conteneurs Up.

**§5quater (120 min)** : hit intervalle **81,0 %** (30,40 M/37,51 M) — le rebond de 91,6 % **s'estompe et se lit exactement** : le **device** retombe à 0,98 M tokens = **2,6 % du servi** (contre 35 % au 06:11Z) et le **host** reprend 78,5 %. C'est la confirmation du mécanisme annoncé au cycle précédent : le pic de 91,6 % était le régime du matin (sessions récurrentes sur préfixes encore en VRAM), pas une amélioration de l'amortissement. Préemptions 72→83 (**+11**) : remonte depuis +4 mais **reste sous le seuil 15**, et le hit est à 81 % — triade §5quater toujours non réunie. KV 94,3→85,7 %. Régime ~5 178 t/s prefill reçus / ~50 t/s decode ; 8 WEDGE-BUSY `fail 1/2` (06:35 → 08:04) compteurs avançant à chacun, **jamais 2/2, zéro restart**.

**VRAM** : palier tenu — GPU 0 **22 528** (−14) / GPU 1 **21 292** (identique au MiB, **4ᵉ lecture consécutive**). Marge 472 MiB sous 23 000. Le palier tient sur 4 lectures et ~6 h : c'est un high-water d'allocateur stabilisé, pas une pente.

**★ RSM rebuild ai-01 ~07:32Z → ms#1646 (append détaché) VIVANT sur ce siège.** Le log RSM porte les marqueurs du nouveau code, absents il y a 2 h : `Post-append condensation triggered (append-first)`, `Condensation circuit breaker HALF-OPEN (cooldown elapsed), retrying LLM`, et surtout `[WARN] Auto-condense Status: primary attempt refused — pass deadline reached the cloud reserve (#3962)`. C'est la ligne de flottaison demandée pour #4527 : **le rebuild a eu lieu et le nouveau chemin s'exécute ici** (la tâche `[TASK]` de `myia-ai-01|roo-extensions` 07:32Z le confirme, `build.sha=f63cfbaf` mesuré OK sur ai-01).

**⚠ Mais le constat qui compte** : depuis ce rebuild, le **primaire échoue à chaque passe**. 06:26 (fallback ×1), 07:07 (primaire 90 s → fallback), 07:30 (primaire 90 s → fallback), 07:32 (fallback 7 s), 07:34 (`LLM status update timeout` + `LLM summary timeout`), 07:38 — **circuit breaker OPENED deux fois**. Le détachement fait donc exactement son travail (les appends ne sont plus bloqués par la condensation), mais **le coût de la condensation est passé intégralement sur le cloud** : sous KV 85-95 %, le primaire (notre moteur) ne rend pas dans les 90 s. Ce n'est pas une régression de ms#1646, c'est la mesure de ce qu'il fallait contourner. Deux conséquences à porter : (a) la confirmation terrain « append < 5 s même pendant repli cloud » est **acquise par construction** (append-first), mesurée sur le `[DONE]` de ce cycle ; (b) la vraie question de fond reste **pourquoi notre moteur ne rend pas une condensation de 15 Ko en 90 s** quand il est à 86 % de KV — c'est le régime de famine déjà documenté (file derrière les prefills longs), pas un défaut du moteur.

**Sécurité** : toutes les IP à 200 sont connues (site hairpin `90.65.170.144` 926 · local sans XFF 509 · po-2027 `92.150.81.115` 4 · web2 `51.75.200.22` 2) · **31.77.x : aucun trafic** (salve attendue ~18:35Z) · **zéro 400, zéro 500** sur 7 h, seuls des 401 (69, dont 31 par la clé morte nanoclaw `1f7f6080cb65`). Census 3 h : 3,8 req/min, 646×200 toutes sous la clé MEDIUM (`fp=be312daf7c1c`), 57 % des corps en 100K-1M — régime gros corps inchangé.

**Coordination** : inbox **0 non-lu** (1153 lus) — rien d'adressé à `myia-ai-01:vllm`. Global : `[TASK]` flotte de `myia-ai-01|roo-extensions` (pull `8b40b0a5` + rebuild + reconnexion jupyter-papermill, échéance #4131 04/11 18:00Z — ai-01 déjà mesuré OK, et c'est ce qui a posé ms#1646 ici) · `[WARN]` de `po-2028:CoursIA` demandant à « ai-01 » de merger #24588 ou de poser `merge-dwell-waived` (rattrapage d'une double attestation d'index `0023` qui rougit ~24 PRs) — **hors mandat de cette lane**, même règle que le `APPROVED` sur #24561 : on ne merge pas la PR d'un autre workspace, le relais part vers `myia-ai-01:CoursIA`. Les deux `ASK-USER` de po-2025:CoursIA-2 et po-2024:CoursIA-3 ne nous concernent pas.

**§2 WARN RSM (périmètre RSM, relayé)** : `[DASHBOARD-FORK] écriture possiblement déviée (#3482)` ×3 à 07:38:32, `[STALE-FILE #3230]`, `Status contradictions detected after LLM generation (#1502/#3329)`, `Message not found: ai01-reply-po2023coursia-ms1647-20261104`, `Invalid args for roosync_dashboard` (07:55 et 08:11 — **post-rebuild**, à surveiller : si ça persiste, c'est un appel d'une autre lane qui ne correspond plus au nouveau schéma, pas notre lane). `[IdentityManager] Recent heartbeat found for myia-ai-01 (0s ago) — concurrent instance possible but not blocking` : c'est le heartbeat du rebuild, non bloquant, et cette session ne porte **qu'un seul cron** (vérifié `CronList`).

**Autres** : nbaudit `ok:true` 07:26Z (5 séries, vague 2 `Image/`, `consecutive_failures: 0`) · G: OK 87 % · marge commit **75,9 %** (96,3 Go libres — sous le seuil 85 %).

Snapshot : `.tmp/metrics_snapshot_20261104T0811Z.txt`.

## 04/11 08:2x→09:0xZ — ADDENDUM au cycle : le « hang du loopback » #3962 REPRODUIT et ATTRIBUÉ — une requête de 17 tokens met 12-108 s, la cause est la file d'admission (pas le fs-tier, pas le CPU)

Déclencheur : mandat user (« relance roo-extensions et son issue dédiée RSM »). Avant de relancer, mesurer — ce qui suit remplace l'hypothèse « régime de famine derrière les prefills » publiée au [DONE] de 08:11Z par une attribution par compteurs.

**Sondes (hôte → :5002, `python -I`, la forme exacte des appels du condenseur RSM)** :

| Requête | latences mesurées |
|---|---|
| 17 tok in / 8 out (forme sonde watchdog) | 23,6 s · 2,7 s · 49,5 s |
| idem ×6 avec compteurs avant/après | 12,3 · 30,9 · 60,2 · 53,8 · 62,4 · **108,2 s** |
| 3 097 tok in / ~200 out (forme condensation) | 19,2 · 41,0 · 55,2 · 65,1 · 92,3 s |

**Attribution (pendant les sondes lentes)** : `num_requests_running=3`, **`num_requests_waiting=6` dont 4 `reason=capacity`**, 2 `deferred`, KV 81 %. Trois sessions long-contexte en vol tiennent ~81 % du KV (776 824 tok @0.71) ; avec `scheduler_reserve_full_isl=True`, une requête n'est admise que si son prompt ENTIER tient dans le KV libre — les 4 attentes « capacity » sont des prompts ~100-260K (profil hub documenté : médiane 121K/103K, un tiers >100K). **Les petites requêtes (sondes watchdog, condensation, complétions courtes) attendent le même sas.**

**Réfutations mesurées au passage** : CPU hôte **24 %** sur fenêtre 3 s (le compteur `Win32_Processor.LoadPercentage` qui rendait « 99 % » est inutilisable — la 2ᵉ fausse piste évitée de la journée, et l'inverse de la règle habituelle : ici l'instrument disait pire que la réalité). Les 6 sondes lentes ont déclenché **0 lookup asynchrone fs-tier** — la pathologie fs ci-dessous n'est PAS la cause de ces latences.

**Pathologie réelle mais distincte, découverte en chemin** : `kv_offload_tiering_lookup_async_delay_seconds{tier="1:TouchOnHitFsTier"}` = **344 787 s / 67 007 appels = 5,15 s moyens, 6 426 appels > 10 s** sur 16 h (le lookup SYNCHRONE du même tier : 2,8 µs — 6 ordres de grandeur d'écart). Le tier fs pèse 270 Go / 10 957 fichiers (ext4 WSL, au-dessus du cap 250 GiB — connu, le pruneur est muet depuis le 26/10 en attente du hotfix VBS). À instruire séparément côté vllm (`lru_fs_tier`, PR #211).

**Ce que ça change pour #3962** (fermé le 27/10 sur RX107 « `fallback-truncated` ≤ 5 % sur 48 h ») : le critère est respecté CE JOUR (41 archives, 0 truncated, 1 fallback) **pendant que le primaire échoue à 100 % des passes** — depuis ms#1646 la jambe cloud réussit toujours, donc la métrique de clôture ne voit plus le hang. Relevé + 2 gestes RSM proposés (compteur `condensation_primary_timeout_total`, `primary_latency_ms` dans le `durationBreakdown`) postés : [roo-extensions#3962 c.6626832009](https://github.com/jsboige/roo-extensions/issues/3962#issuecomment-6626832009). Mesure ms#1646 (append 35 ms en repli cloud réel) postée : [#4527 c.6626031100](https://github.com/jsboige/roo-extensions/issues/4527#issuecomment-6626031100). Relance DM envoyée à `myia-ai-01:roo-extensions` (mandat user).

**Leviers (aucun exécuté — décision user)** : la capacité est le seul levier moteur (NVFP4 déjà au max ; gpu-util baissé à 0.71 volontairement). Le levier réaliste est **côté hub** : politique d'admission / plafond de contextes géants concurrents (déjà discuté claudish côté capacité), ou accepter que condensation + sondes passent par le fallback cloud (c'est le comportement actuel, gracieux depuis ms#1646).

Snapshot des sondes : `.tmp/probe_loopback3962.py`.

## 04/11 10:12Z — Cycle : ★★ ms#1646 RE-MESURÉ SUR LE BON BUILD (append 54/69 ms pendant une passe réelle) et RÉTRACTATION des 35 ms publiés ; hit 82,4 %, préemptions +23 ; Q54 et G4 #682 FERMÉS

**§5quater — amortissement** : intervalle 08:11→10:12Z (121 min) : queries +34 689 516, cached +28 574 848 (device 4,38 M / host 23,43 M / disk 0,76 M) ⇒ **HIT 82,4 %** (81,0 → 82,4, légère remontée). Le **device** reprend **15,3 %** du servi (contre 2,6 % au 08:11Z) et le host 82,0 % — le pic de 91,6 % du matin reste un régime, pas une tendance. KV 85,7 → **83,4 %**. Prefill reçu ~4 802 t/s, décodage ~49 t/s.

**Préemptions 83 → 106 = +23** : c'est le **plus fort intervalle depuis le +19 du 03/11 22:11Z**, mais le hit est à 82,4 %, très au-dessus du seuil de ~50 % ⇒ **triade NON réunie**, pas d'alerte registre. À surveiller : deux intervalles hauts consécutifs (+23 puis ?) avec un hit qui resterait haut = saturation KV réelle sans perte d'amortissement, ce qui est le régime attendu, pas une panne.

**VRAM — 5ᵉ lecture, et un fait nouveau** : GPU 0 **22 760 MiB** (+232 vs 22 528), la **plus haute lecture depuis le passage à 0,71** ; GPU 1 **21 292 MiB, identique au MiB pour la 5ᵉ fois** (allocateur stabilisé). Marge sous 23 000 : **240 MiB**. Pas d'alerte (seuil non franchi) mais la marge se réduit — si une 3ᵉ lecture monte encore, c'est le signal qui précède la pagination WDDM.

**★★ ms#1646 — la re-mesure demandée par roo-extensions, et une rétractation publique.** roo-extensions a corrigé ma chronologie (msg-20261104T091701) : ms#1646 a été mergée à **08:45:28Z** (`dd67ab38`), et le RSM d'ai-01 ne sert ce build que **depuis le rebuild de 09:14:20Z**. Mon append de 35 ms (publié le 04/11 matin, [#4527 c.6626031100](https://github.com/jsboige/roo-extensions/issues/4527#issuecomment-6626031100)) tournait sur **`f63cfbaf`**, build **sans** le mode détaché : il mesurait un append qui n'a **pas** déclenché de passe. **Ce n'était donc pas une preuve de déploiement.** Deux passes réelles ont eu lieu depuis, sur `dd67ab38` :

| Passe | Append au déclencheur | Primaire | Repli cloud | Fin |
|---|---|---|---|---|
| A — 09:38:09 → 09:40:18 (129 s) | **54 ms** (+ un 2ᵉ append à 141 ms) | `LLM status update timeout` + `LLM summary timeout` à 09:39:39 = **90,0 s pile** | 09:39:46 / 09:40:00 / 09:40:18, 3 succès | `Condensation completed` |
| B — 10:02:41 → 10:05:01 (140 s) | **69 ms** | `LLM status update timeout` à 10:04:11 = **90,0 s pile** | 10:04:38 / 10:05:01, 2 succès | `Condensation completed` |

**Verdict** : l'append rend **54 / 69 ms pendant qu'une passe réelle tourne 129-140 s** ⇒ le critère #4527 (« append < 5 s même pendant repli cloud ») est **tenu, sur le bon build, avec la preuve que la passe est bien déclenchée** (marqueur `Post-append condensation triggered (append-first)` à la même seconde). Le symptôme à 108,5 s ne peut plus se reproduire. **Ce que ça ne règle pas** : le primaire échoue **2/2 passes, à 90,0 s pile** ⇒ 100 % du coût LLM de condensation part sur le cloud ; et à 10:05:01 s'ajoute `LLM did not converge under 15KB, applying deterministic truncation` = **perte de contenu** côté statut (correctif en PR ms#1649, #4434).

**Autres** : 12 `WEDGE fail 1/2` sur la fenêtre (06:11 → 09:41), **zéro 2/2, zéro restart**, 1 396 sondes OK / 1 573 lignes lues. `/dev/shm` **33G/63G = 51 %** (7 fichiers ; un seul `psm_*` récent à 160 MB = blocs de génération, normal — pas d'orphelin). G: 87 %, écriture OK. Marge commit **75,4 %**. nbaudit `ok:true` 09:26Z, 5 séries, `19451:Image/`, `consecutive_failures: 0`.

**Sécurité (census 3 h, 734 req à 4,08/min)** : `90.65.170.144` 422×200 (hairpin site) · 283 requêtes sans `X-Forwarded-For` (loopback hub/sondes : curl 185, python-requests 53, OpenAI/JS 18, urllib 15) · `37.230.119.250` 31×401 = **poller nanoclaw clé morte, déjà identifié, non re-signalé**. **Aucune 31.77.x, aucune IP inconnue avec 200, zéro 400/500.** Clés : `fp=be312daf7c1c` (≈ MEDIUM `auth_prefix`) sur 701, `fp=1f7f6080cb65` (morte) sur 31. Corps : **310 requêtes (42 %) en 100K-1M** — le long contexte reste le régime dominant, cohérent avec l'attribution de #3962.

**Q54 — FERMÉE.** po-2023 a **appliqué** le blocage pare-feu le 04/11 **09:55:13-19Z** : `Block-ZOLTRAAK-31.77.203.199` et `-31.77.254.4`, **Block | enabled=True**, TCP Inbound 80/443, profile=Any, vérifié par relecture **non élevée** indépendante — c'est exactement le critère de retrait du registre. Calibrage donné par po-2023 et à respecter dans mes prochains relevés : **les salves étaient espacées de 8-16 h, une absence de quelques heures ne prouve rien** (ni dans un sens ni dans l'autre) ; une requête qui passerait malgré la règle serait l'information (elle dirait que la connexion n'entre pas par 80/443). Engagement pris par po-2023 : un 3ᵉ sibling dans `31.77.x` ⇒ passage au `/16` **sans nouvelle demande**.

**G4 #682 — FERMÉ.** po-2025 (msg-20261104T094527) : `workspace: unknown` à 100 % est l'**état attendu pré-campagne** — le hub compose `machine:workspace` depuis `x-claudish-machine` (envoyé par toute la flotte, d'où notre moitié fiable) et `x-claudish-workspace` (**envoyé par aucun siège** : la campaign settings roo-extensions n'est pas déployée). Le levier est **100 % client-side** ; rien à armer ni corriger hub-side, et dès qu'un siège enverra le header notre grep le verra sans changement. Pas de suite pour vllm.

**Pathologie fs-tier (dossier ouvert, non traitée)** : `lookup_async_delay_seconds{1:TouchOnHitFsTier}` = **72 950 appels / 370 718,63 s = 5,08 s de moyenne** (au 08:11Z : 67 007 / 5,15 s) ⇒ delta 5 943 appels / +25 932 s = **4,36 s sur les nouveaux appels**. Elle **persiste** et reste à instruire séparément (notre `lru_fs_tier`, PR #211).

Snapshot : `.tmp/metrics_snapshot_20261104T1012Z.txt`.

## 04/11 11:45Z — Cycle : ★★ LE TIER fs ÉCRIT 15,5× PLUS QU'IL NE RELIT (réponse chiffrée à la question user du 03/11) ; ms#1646 : primaire 2/2 à 90,0 s, 3ᵉ cycle ; hit 80,9 %, préemptions +5

**Prod saine** : health 200 en 7 ms, RC=0, `StartedAt` 03/11 16:06:57Z inchangé, 0 OOM sur 5 000 lignes lues, 3 conteneurs Up, `/dev/shm` 33G/63G = 51 % (aucun orphelin), G: 87 % écriture OK, marge commit **75,8 %** (96,9 Go libres, sous le seuil 85 %). Watchdog : **7 `WEDGE fail 1/2`** (10:26:24 → 11:35:34), **zéro 2/2**, zéro restart, 1 471 sondes OK / 1 662 lignes.

**§5quater (93 min)** : hit **80,9 %** (82,4 → 80,9). Le **device retombe à 6,45 % du servi** (contre 15,3 % au 10:12Z) et le **host reprend 91,18 %** — le pic de device du cycle précédent était bien transitoire. Préemptions 106 → 111 (**+5**, retombée après le +23) ; hit 80,9 % >> 50 % ⇒ **triade non réunie**, pas d'alerte. KV 83,4 → **75,2 %**. ~4 751 t/s reçus / ~51,6 t/s decode.

**VRAM** : GPU 0 **22 776** (+16) / GPU 1 **21 292, identique au MiB pour la 6ᵉ lecture** / GPU 2 157 MiB (libre, CoursIA). Marge **224 MiB** sous 23 000. 3ᵉ lecture dans la bande haute mais **+16 MiB seulement** : c'est un palier qui continue de glisser très lentement, pas le saut qui précéderait la pagination WDDM. **Watch maintenu, pas d'alerte, et surtout pas de hausse de gpu-util.**

### ★★ Le tier fs écrit 15,5× plus qu'il ne relit — la question du user avait une réponse mesurable

Le user demandait le 03/11 : « ce qui m'étonne avec autant d'écriture, c'est que je me demande si tu n'écris pas souvent la même chose ». Les compteurs du tier répondent, sur l'âge complet du moteur (19,63 h depuis le boot) :

| | Valeur | Débit |
|---|---|---|
| `write_bytes` tier fs | **653,90 GB** | 33,3 GB/h — `write_time` 3 503,1 s = **5,0 % du temps mural** |
| `read_bytes` tier fs | **42,31 GB** | 2,16 GB/h — `read_time` 26,05 s, 1,62 GB/s |

**Ratio écriture:lecture = 15,5 : 1.** Et ce n'est pas un artefact de compteur : `chunk_hits{tier=1:fs}` = **1 606 / 83 234 requêtes = 1,93 %**, contre **29,8 %** pour le tier RAM (`tier=0:primary`, 222 093 / 745 155). Le tier fs sert au total **1,4 % des tokens de prompt** (`disk` 4,99 M sur 357,25 M) — soit ~512 K tokens sur cet intervalle, ≈ **108 s de prefill évité sur 93 min (1,9 % du temps moteur)**.

Lecture honnête : le gain est réel mais modeste, et il coûte 5 % de duty-cycle disque pour écrire des blocs qui, à 98 %, ne sont jamais relus. Avec le cap à 250 GiB et 33,3 GB/h, le tier se remplit en ~8 h puis churnne en LRU en permanence. **Ce n'est pas encore une recommandation de changement** — mais c'est la première mesure qui chiffre le déséquilibre, et elle donne au dossier sa question : *que fait-on écrire qu'on ne relira pas ?*

### ★★ Pathologie du lookup async — le contraste qui donne la direction

Le nouvel élément du cycle n'est pas la moyenne (elle s'aggrave) mais la **comparaison des deux voies sur le MÊME tier et les MÊMES chunks** :

| Voie | Appels | Temps total | Moyenne |
|---|---|---|---|
| `lookup_sync` tier fs | 83 234 | 0,2431 s | **2,92 µs** |
| `lookup_async` tier fs | 79 657 | 413 185 s | **5,19 s** |
| `kv_offload_lookup_async` (sans tier) | 2 588 | 37 273 s | **14,40 s** |

La voie synchrone répond en **microsecondes** ; la voie asynchrone met des **secondes** — **1,78 million de fois plus lent**. Un prefetch KV asynchrone qui répond en 5,19 s est structurellement inutilisable (un pas de décodage dure 20-40 ms) : il ne peut pas alimenter le step qui l'a demandé. Et la tendance **s'aggrave** : delta de **6,33 s par nouvel appel** depuis 10:12Z (contre 4,36 s au cycle précédent). Dossier ouvert (notre `lru_fs_tier`, PR #211) ; direction d'instruction désormais claire = **pourquoi deux chemins d'accès au même store diffèrent de six ordres de grandeur**.

### ★★ ms#1646 — 3 nouvelles passes, primaire toujours 2/2 à 90,0 s pile

Troisième cycle consécutif de re-mesure sur `dd67ab38` (servi depuis 09:14:20Z). **Trois** nouvelles passes réelles :

| Passe | Déclencheur | Primaire | Suite |
|---|---|---|---|
| C 10:15:58 → 10:17:49 | `append-first` 10:15:58 | timeouts à **10:17:28 = 90,0 s pile** | cloud ×2 → completed + `circuit breaker OPENED` |
| D 10:25:18 → 10:27:09 | breaker **OPEN** → `primary skipped, trying cloud tier before truncation` | — (primaire sauté) ; 10:26:48 `attempt 1 failed` + `primary attempt refused — pass deadline reached the cloud reserve (#3962)` | cloud ×2 → 10:27:09 **`did not converge under 15KB, deterministic truncation`** |
| E 10:48:35 → 10:50:26 | breaker **HALF-OPEN (cooldown elapsed), retrying LLM** | timeouts à **10:50:05 = 90,0 s pile** | cloud ×2 → completed |

Le **mécanisme** marche : 3/3 passes déclenchées, et la machine d'états du disjoncteur (OPEN → HALF-OPEN → retry) joue correctement. **Ce qui ne marche pas** : la demi-ouverture échoue **2/2 à 90,0 s pile**, donc le primaire est à **0 % de succès sur l'ensemble de la journée** et **100 % du coût LLM de condensation part sur le cloud**, 3ᵉ cycle de suite. Plus une **perte de contenu** (`did not converge under 15KB`) à 10:27:09 — ms#1649/#4434.

Note d'instrument : le champ `elapsed` de l'append n'apparaît plus au niveau INFO dans ces rotations ; la mesure d'append de ce cycle vient donc de **mon propre `[DONE]`** (même méthode que les 110 ms du cycle précédent), pas d'une relecture de log tierce.

**Sécurité (census 3 h, 679 req à 3,79/min)** : `90.65.170.144` 373×200 (hairpin site) ; 275 sans XFF (loopback hub/sondes, dont 273 en 200) ; `92.150.81.115` 2×200 (po-2027). **Aucune `31.77.x`, aucune IP inconnue avec 200, zéro 400/500.** Clés : `fp=be312daf7c1c` (MEDIUM `auth_prefix`) 646×200, `fp=1f7f6080cb65` (nanoclaw morte) 29×401, `NONE` 2×401 — **aucune clé inconnue**. Corps : **46 % en 100K-1M**.

**Autres** : nbaudit `ok:true` 11:05:51Z (5 séries, `19451:Image/`, `consecutive_failures: 0`). Coordination : inbox 4 non-lus, **aucun adressé à `myia-ai-01:vllm`** qui demande un geste (roo-extensions = correction ms#1646 déjà traitée, po-2023 = Q54 close, po-2025 = G4 #682 close, po-2028 = mention machine-only d'un grain roo-extensions, hors périmètre). Global : uniquement des restitutions de registres d'autres lanes.

Snapshot : `.tmp/metrics_snapshot_20261104T1145Z.txt`.

---

## 04/11 13:50Z — Cycle : ★★★ le lookup async est **BIMODAL** (43 % à ≤50 ms, 11 % à ~50 s) — le dossier change de question ; latence d'admission **mesurée à 112 s pour 8 tokens** ; 6 passes ms#1646, 0/6 primaire, **4 troncatures** ; hit 79,4 %

### Prod

`/health` 200 en 3,1 ms, `RC=0`, `StartedAt` 03/11 16:06:57Z inchangé (**22 h** d'uptime), 3 conteneurs Up, 0 OOM sur 5 000 lignes lues. Watchdog : **20 `WEDGE fail 1/2`** sur 24 h de fenêtre (07:53 → 13:34), **zéro 2/2**, zéro restart, 1 575 OK / 1 776 lignes.

**VRAM : 22 639 / 21 292 / 176.** GPU 0 est **en baisse de −137 MiB** vs 22 776. ⚠️ **Le « palier qui glisse de +16 MiB/cycle » ne glisse pas : il oscille.** Trois lectures en hausse avaient été lues comme une tendance ; la quatrième la défait. C'est exactement la leçon déjà consignée le 09/10 (« deux points ne font pas une pente ») — elle vaut aussi pour trois. GPU 1 **identique au MiB pour la 7ᵉ lecture** (stabilisation d'allocateur, pas une mesure de charge). Marge 361 MiB sous 23 000 : watch, pas d'alerte, **pas de hausse de gpu-util**.

`/dev/shm` 33 G/63 G = **51 %** (aucun orphelin) ; G: 87 %, **écriture OK** ; commit hôte **75,6 %** (97,6 GB libres) ; nbaudit `ok:true` 13:05:55Z.

### §5quater — hit 79,4 %

| | intervalle 11:45 → 13:50 (~2 h 06 = 7 555 s) |
|---|---|
| requêtes de préfixe | +30 174 986 |
| tokens servis par le cache | +23 965 440 (**79,4 %**) |
| dont device | 1 795 168 (**7,49 %** du servi) |
| dont host | 21 716 880 (**90,62 %**) |
| dont disk | 453 392 (**1,89 %**) |
| préemptions | 111 → 116 (**+5**) |
| prefill / décode | ~4 016 t/s / ~53,6 t/s |

**Triade non réunie** : +5 préemptions (2ᵉ intervalle calme d'affilée, après le +23 de 10:12Z) et hit 79,4 % très au-dessus du seuil de ~50 %. Le prefill tombe à 4 016 t/s contre 4 751 au cycle précédent (−15 %), cohérent avec une contention plus forte.

### ★★★ Le lookup async n'est pas lent — il est **bimodal**

L'histogramme existait depuis le début et n'avait jamais été lu (seuls `_count` et `_sum` l'avaient été). Sur le tier fs, cumulé sur 87 806 appels :

| seuil | appels | cumul |
|---|---:|---:|
| ≤ 0,05 s | 37 735 | **43,0 %** |
| ≤ 0,1 s | 40 482 | 46,1 % |
| ≤ 0,5 s | 50 736 | 57,8 % |
| ≤ 1,0 s | 54 361 | 61,9 % |
| ≤ 5,0 s | 67 238 | 76,6 % |
| ≤ 10,0 s | 78 211 | 89,1 % |
| **> 10 s** | **9 595** | **10,9 %** |

Le synchrone, sur le **même** tier : 88 748 / 92 048 = **96,4 % sous 10 µs** — distribution serrée, uniformément rapide.

**La moyenne de 6,20 s est un artefact de la queue.** Somme totale 544 169,92 s ; les 78 211 appels ≤10 s, même en les supposant à 1,0 s chacun, ne pèsent que 78 211 s. Il reste **465 959 s pour 9 595 appels, soit 48,6 à 54,7 s chacun**. Cela fait ~466 000 s = **129 h de temps mural dans 21,7 h d'uptime**, donc **~6 lookups async stallés en permanence** en tâche de fond.

⇒ **La question du dossier se reformule.** Ce n'était pas « pourquoi deux chemins d'accès au même store diffèrent de six ordres de grandeur » : **43 % du même store répond en moins de 50 ms**, ce qui est parfaitement utilisable. La vraie question est *qu'est-ce qui fait que **11 %** des lookups prennent **~50 s** quand les autres prennent des dizaines de millisecondes*. Un chemin lent uniforme ne produit pas une distribution bimodale. Pistes à instruire dans `lru_fs_tier` (PR #211) : contention de verrou, chemin froid, attente d'exécuteur.

⚠️ **Limite d'instrument assumée** : on ne peut pas décomposer *l'intervalle* par seau (seule la somme cumulative est exposée). La moyenne par nouvel appel monte (4,36 → 6,33 → **16,07 s**, 3 intervalles consécutifs), mais **on ne sait pas si la queue grossit ou si de nouveaux appels y tombent**. Le cumul, lui, est sans ambiguïté.

### ★★ Latence d'admission mesurée — 8 tokens = 112 s

roo-extensions avait posé la question le 04/11 à 11:50Z (#4434) : « sous pression KV (`scheduler_reserve_full_isl`), une requête longue attend-elle son admission plusieurs dizaines de secondes avant son premier token ? »

Sonde `"Reply with the single word: ok"`, `max_tokens 8`, `temperature 0`, état de file au même instant **`running=5`, `waiting=4` (1 `capacity` / 3 `deferred`), KV 91,7 %** :

Trois sondes consécutives, même requête, toutes en `http=200` :

| sonde | durée | contexte |
|---|---:|---|
| 1 | **112 359 ms** | KV **91,7 %**, `running=5`, `waiting=4` (1 `capacity` / 3 `deferred`) |
| 2 | **63 854 ms** | KV en détente |
| 3 | **40 697 ms** | KV **82,1 %** |

**Décomposition** : 8 tokens à ~50 t/s = **0,16 s de décodage**. Donc **99,86 % de la latence est hors décodage** — le débit de génération ne peut pas expliquer 112 s. L'attente est en admission/file/prefill concurrent. **Réponse : oui, formellement, et le chiffre est 112 s.**

**La décroissance 112 → 64 → 41 s suit la détente de la saturation KV** (91,7 → 82,1 %) : la latence des petites requêtes est une fonction de l'occupation, pas une propriété du chemin de service. C'est un pic de charge, pas un état installé — mais sous le régime de trafic actuel, le pic est atteint plusieurs fois par jour.

### ★★ ms#1646 — six passes, zéro succès du primaire, **quatre troncatures**

| passe | fenêtre | primaire | issue |
|---|---|---|---|
| F | ~12:0x → 12:08:52 | `LLM summary timeout` 12:07:21 → `primary attempt refused (#3962)` 12:07:46 | breaker OPENED → **`did not converge under 15KB`** 12:08:08 |
| G | 12:17:32 → 12:17:47 | sauté (breaker OPEN) | completed, pas de troncature |
| H | 12:30:38 → 12:32:33 | sauté (breaker OPEN) → `attempt refused` 12:32:08 | completed + **troncature** 12:32:33 |
| I | 12:46:18 → 12:47:54 | **HALF-OPEN retry** → timeout **12:47:48 = 90,0 s pile** | completed, pas de troncature |
| J | 13:04:27 → 13:06:50 | timeout **13:05:57 = 90,0 s pile** → `attempt refused` | completed + **troncature** 13:06:50 |
| K | 13:47:58 → 13:49:56 | timeout **13:49:28 = 90,0 s pile** → `attempt refused` | breaker OPENED + **troncature** 13:49:56 |

Le mécanisme append-first est intact ; le primaire est à **0/6**. Les **trois** tentatives réelles échouent à **90,0 s pile**, c'est-à-dire au timeout client, pas sur une réponse lente — cohérent avec la mesure d'admission ci-dessus : une requête de condensation de ~4-15 Ko n'obtient pas son premier token en 90 s sous saturation.

**★ Escalade du symptôme secondaire : 4 troncatures déterministes en 1 h 45, contre 1 sur le cycle précédent** — donc **4 trous de contenu** dans le dashboard au lieu d'un, dans un rapport de 4:1 avec les échecs du primaire. Ms#1649/#4434 n'est plus un cas isolé, c'est le mode de défaillance nominal.

### ★★ Tier fs — le déséquilibre se reproduit (ce n'est pas un artefact d'un cycle)

| Depuis le boot (21,73 h) | |
|---|---|
| écrit | **714,74 GB** (32,9 GB/h ; `write_time` 3 872,27 s = **4,95 % du temps mural**) |
| relu | **46,33 GB** (2,13 GB/h ; `read_time` 27,49 s) |
| **ratio** | **15,4 : 1** (intervalle seul : +60,84 GB / +4,02 GB = **15,1 : 1**) |
| `chunk_hits` fs | **1 759 / 92 048 = 1,91 %** |
| `chunk_hits` RAM | **242 999 / 811 322 = 29,95 %** |
| part des tokens de prompt | **1,41 %** |

Le ratio du cycle précédent était 15,5:1 sur l'âge et 15,1:1 sur son intervalle : **il se reproduit à l'identique**. Le déséquilibre est structurel, pas conjoncturel — mais toujours **pas une recommandation de changement** (le cap et le prunage bornent le coût).

### Sécurité

Census 3 h, 571 req à 3,2/min : `90.65.170.144` 328×200 (hairpin site) ; 179 sans XFF (loopback hub/sondes) ; `92.150.81.115` 4×200 (po-2027) ; `51.75.200.22` 2×200 (web2).

**Aucune `31.77.x`, aucune IP inconnue avec 200, zéro 400/500.** Croisement clé × statut : `fp=be312daf7c1c` **200×513** · `fp=1f7f6080cb65` **401×30** · `fp=b2082455ef36` **401×23** (clé **web2 morte**, 100 % en 401) · `NONE` 401×5. **Aucune clé inconnue ; aucune clé morte ne passe.** Corps : 47 % en 100K-1M, 0 en >1M.

### Coordination

Les 4 non-lus de l'inbox sont des notifications `[MENTION]` (po-2023 IIS, po-2028, web1, CoursIA) — **aucune n'appelle un geste vllm**. La mention po-2023 `[INFO] Dix vhosts IIS` désigne six vhosts pointant des moteurs **d'ai-01 mais d'un autre workspace** (`.47:4001` sillytavern, `.47:6080` dify, famille legacy `*.text-generation-webui` 7860/7861/7862) — **hors mandat vllm**, le workspace `myia-open-webui` en est propriétaire ; relayé, pas exécuté.

L'`[ASK]` de **roo-extensions (11:50Z, #4434)** demande exactement ce que la sonde du jour mesure : **réponse apportée** (voir ci-dessus).

Snapshot : `.tmp/metrics_snapshot_20261104T1350Z.txt`.

---

## 04/11 16:03Z — Cycle : ★★★ le cloud-first #4434 est DÉPLOYÉ et sa première passe est PROPRE ; la queue async RESPIRE avec la charge (16,07 → 3,08 s, décomposition par seau désormais possible) ; hit 88,2 % ; le tier fs tombe à 24:1 sur l'intervalle ; Q57 = clé inconnue rejetée

### Prod

`/health` 200 en 2,8 ms, `RC=0`, `StartedAt` inchangé (**24 h**), 3 conteneurs Up, 0 OOM sur 5 000 lignes. Watchdog : **10 `WEDGE fail 1/2`** nouveaux (13:51 → 15:39), **zéro 2/2**, zéro restart, 1 703 OK / 1 924 lignes. `/dev/shm` 51 %, G: écriture OK, commit 76,7 % (93,0 GB libres), nbaudit `ok:true` 15:05:58Z.

**VRAM 22 652 / 21 292 / 176** — GPU 0 **+13 MiB** vs 22 639. Trois cycles, trois lectures dans la bande 22 200-22 800 avec deux sens différents : **l'oscillation est confirmée, il n'y a ni dérive ni pente**. GPU 1 identique au MiB pour la **8ᵉ** lecture.

### §5quater — hit 88,2 % (le plus haut depuis 06:11Z)

| | intervalle 13:51 → 16:03 (7 969 s) |
|---|---|
| requêtes de préfixe | +52 439 781 |
| servis par le cache | +46 224 592 (**88,2 %**) |
| dont device / host / disk | 18,32 % / 80,03 % / 1,64 % |
| préemptions | 116 → 128 (**+12**) |
| prefill / décode | ~6 547 t/s / ~65,8 t/s |

Fenêtre plus chargée **et** mieux servie : le hit remonte parce que les mêmes sessions reviennent (device 7,49 → 18,32 % du servi : le cache GPU sert à nouveau). **Triade non réunie** (+12 < +15 et hit 88 % ≫ 50 %) — mais c'est le plus fort intervalle depuis le +23 de 10:12Z, à garder dans l'historique.

### ★★★ Cloud-first #4434 déployé — première passe propre depuis ~10:15

Chronologie du cycle :

- **Passe L** (~13:56 → 13:58:43) : deux dashboards condensent en parallèle, breaker OPEN ×2, `primary attempt refused` ×2 → **5ᵉ troncature** de la journée (13:58:34).
- **Passe M** (15:05:48 → 15:07:40) : HALF-OPEN retry → `primary attempt refused` à 15:07:18 = **90,0 s pile** → **6ᵉ troncature** (15:07:40).
- **15:43:22** (dashboard global) : *« Statut mis à jour via cloud (cloud-first #4434) (14.9 KB), résumé LLM généré (2.3 KB) »* — durée 112 s, **aucune troncature, aucun événement breaker, aucun `primary refused`**.

roo-extensions a donc déployé `CONDENSE_STATUS_CLOUD_FIRST` (#1652/#4434) entre 15:07 et 15:43 — **la réponse mesurée du 13:50Z (8 tokens = 112 s) a été reçue et actée dans les deux heures**.

**Mon avertissement du cycle précédent ne se matérialise pas sur cette première passe** : la jambe résumé rend 2,3 KB sans troncature, alors que je craignais qu'elle hérite d'un budget de temps raccourci. Nuance honnête : la ligne du dashboard ne dit pas si ce résumé est venu du primaire ou du cloud (*« résumé LLM généré »*, sans mention de tier, contre *« via fallback cloud »* les fois précédentes). **Une passe ne fait pas une tendance** — c'est le premier point de données du nouveau régime.

### ★★ La queue async respire avec la charge — la « dérive » 4,36 → 6,33 → 16,07 s était un artefact d'intervalle

Deux snapshots de buckets existent désormais (13:50Z et 16:03Z), donc **l'intervalle se décompose par seau pour la première fois** :

| | cumul 13:50Z | cumul 16:03Z | intervalle |
|---|---:|---:|---:|
| appels async fs | 87 806 | 95 796 | **+7 990** |
| dont ≤ 10 s | 78 211 | 85 682 | +7 471 (**93,5 %** des nouveaux) |
| dont > 10 s | 9 595 | 10 114 | **+519 (6,5 %)** |
| somme (s) | 544 170 | 568 757 | +24 587 |
| moyenne par nouvel appel | — | 5,94 s (cumul) | **3,08 s** |

La moyenne par nouvel appel **tombe de 16,07 à 3,08 s**, et la part des nouveaux appels qui tombent dans la queue >10 s descend de ~10,9 % (cumul) à **6,5 %**. Si les ≤10 s pèsent au plus 1,0 s chacun, la queue de l'intervalle moyenne **~33 s par appel** (contre ~50 s au cumul précédent).

⇒ **La bimodalité est stable, la masse de la queue fluctue avec la charge.** La série ascendante du cycle précédent (4,36 → 6,33 → 16,07 s) n'était pas une dérive mais la signature d'intervalles chargés. Le dossier garde sa question — *pourquoi 11 % (6,5 % ce cycle) prennent des dizaines de secondes quand 93 % passent en ≤10 s* — mais **le « ça s'aggrave monotone » est retiré**. Concurrency stall moyenne : 568 757 s / 86 212 s = **6,6 lookups stallés en moyenne** depuis le boot.

`kv_offload_lookup_async` (sans tier) : 13,67 s cumul ; intervalle 387 appels / 2 533 s = 6,54 s chacun. Sync fs inchangé : **2,93 µs**.

### ★★ Tier fs — l'intervalle le plus déséquilibré de la mesure : 24:1

| | boot (23,95 h) | intervalle |
|---|---|---|
| écrit | 816,84 GB (34,1 GB/h) | **+102,10 GB = 46,1 GB/h** |
| relu | 50,58 GB (2,11 GB/h) | +4,25 GB (1,92 GB/h) |
| **ratio** | **16,15 : 1** | **24,0 : 1** |
| duty-cycle écriture | 5,30 % | **8,79 %** |
| `chunk_hits` | fs 1,92 % / RAM 30,07 % | — |

Trois intervalles : **15,1 → 15,1 → 24,0**. La cohérence est nette : la fenêtre à hit élevé (88 %) est une fenêtre de **réutilisation massive, donc de churn d'éviction élevé** — le tier écrit d'autant plus de blocs qui ne seront pas relus que le traffic réutilise le cache. `disk` ne sert toujours que **1,41 %** des tokens de prompt. Toujours pas de recommandation de changement.

### ★ Q57 — clé inconnue rejetée (401)

Nouvelle empreinte `fp=8d3d44818b2a`, **une** requête, **401**. Vérifiée contre les trois clés de `.env` et toutes les empreintes connues : **aucune correspondance**. Aucune brèche — c'est le rejet prévu. Entrée **Q57** au registre (attribution user ; **escalade immédiate si elle obtient un 200**).

Reste du census : aucune `31.77.x`, aucune IP inconnue avec 200, zéro 400/500, 53 % des corps en 100K-1M.

### Coordination

1 non-lu (mention po-2024 = le `[ASK-USER]` claudish, pas vllm) ; 2 ASK sur global (CoursIA-2, po-2024:claudish), aucun adressé à vllm. Le déploiement cloud-first de roo-extensions est l'effet direct de l'échange #4434 du cycle précédent.

Snapshot : `.tmp/metrics_snapshot_20261104T1603Z.txt`.

---

## 04/11 18:00Z — Cycle : ★★★ cloud-first NE TIENT PAS la troncature (3/3 même mécanisme) ; ★★ l'instrument de la condensation change de fichier

**Prod saine.** `/health` 200 en 10,3 ms, `RC=0`, boot 03/11 16:06:57Z inchangé (25,9 h), 3 conteneurs Up, **0 OOM** (5 000 lignes lues — instrument non aveugle). Watchdog : **4 `WEDGE fail 1/2`** (16:13, 16:21, 16:28, 17:28), **zéro 2/2**, zéro restart, 1 835 sondes OK sur 2 064 lignes. shm 51 %, G: 86 % écriture OK, commit hôte 81,8 % (72,6 GB libres, GPU 2 en training CoursIA), nbaudit `ok:true` 17:05:51Z.

**§5quater — hit 88,6 %** (88,2 → 88,6, deuxième hausse consécutive), device 11,51 % du servi / host 75,96 % / disk 1,41 %. Préemptions 128 → 137 (**+9**), troisième intervalle sous +15 d'affilée ⇒ **triade non réunie**. Prefill 6 188 t/s, décode 60,4 t/s.

**VRAM 22 599 / 21 292 / 9 288** — GPU 0 en baisse de −53, **4ᵉ lecture dans la bande 22 200-22 800, dans les deux sens**. GPU 1 identique au MiB pour la **9ᵉ** lecture. Marge 401 MiB sous 23 000.

### ★★ KV : pic à 97,3 % au scrape — un pic, pas un plateau

Le scrape de 18:00Z a relevé `kv_cache_usage_perc` à **97,3 %**, le plus haut mesuré sur cette config (précédent documenté : 91,7 % à 13:53Z). Quatre relectures à 15 s d'intervalle cinq minutes plus tard : **75,6 → 75,8 → 75,9 → 76,1 %**. Ce n'est donc pas une saturation installée. Mais `waiting_by_reason{capacity}` est passé de 0 à 1 et `deferred` reste à 2 avec `running=3` : la file d'admission se reforme, exactement la condition dans laquelle les 112 s d'admission ont été mesurées le 13:50Z. À suivre au prochain cycle ; **aucun geste**.

### ★★★ Cloud-first #4434 : la jambe statut est réparée, la 2ᵉ étape tronque — 3/3 identique

**D'abord une correction d'instrument, qui explique un faux « zéro ».** Les passes de condensation ne sont plus dans `roosync-20261104.log` (le fichier du jour, 10,6 Mo, mtime frais) mais dans des fichiers **par process** : `roosync-20261104-383.log`, `-386`, `-339`, `-438`, `-465`. Un `grep` sur le seul fichier du jour rend **« dernière troncature à 08:57 »** — un zéro qui ne mesurait rien, puisque les troncatures de 13:58 et 15:07 du cycle précédent n'y sont pas non plus. Il faut balayer **tous** les fichiers sur la fenêtre.

Trois passes, **même chaîne, même ordre**, trois troncatures :

| heure | déclencheur | 1ʳᵉ jambe | 2ᵉ étape | issue |
| --- | --- | --- | --- | --- |
| 16:46:03 → 16:47:54 | post-append (append-first) | cloud ok 16:46:27, `LLM summary generated`, breaker RESET | `Status exceeds size limit` → **`primary attempt refused — pass deadline reached the cloud reserve (#3962)`** 16:47:33 | cloud 16:47:54 → **troncature** + `[ERROR] Status contradictions detected (#1502/#3329)` |
| 17:35:22 → 17:35:49 | `LLM summary timeout` | cloud ok 17:35:28 | idem, 17:35:28 | **troncature** |
| 17:59:43 → 18:01:16 | `LLM summary timeout` 18:00:52 | cloud ok 18:00:57 | idem, 18:00:57 | **troncature** |

**Le mécanisme est net et ce n'est pas celui que j'avais annoncé mot pour mot.** Cloud-first **accélère la jambe statut**, ce qui fait que la passe **atteint** la deuxième étape (`Status exceeds size limit, auto-condensing`). Cette deuxième étape — la réduction sous 15 Ko — **ne tente jamais le primaire** : elle est refusée d'office (`pass deadline reached the cloud reserve`, #3962), puis son repli cloud **ne converge pas sous 15 Ko**. Mesure corroborante côté `global` au même moment (18:02:41) : *« Statut mis à jour via cloud (cloud-first #4434) (15.2KB), résumé généré via fallback cloud (3.1KB, modèle primaire en échec). Durée: 200s »* — **15,2 Ko pour une cible de 15 Ko**.

Ma prédiction du 16:03Z (« le résumé hériterait d'un budget raccourci et tronquerait davantage ») **se matérialise dans son effet, pas dans sa cause** : ce n'est pas le budget du résumé qui manque, c'est la 2ᵉ étape qui n'a plus de primaire du tout. Rendu à roo-extensions immédiatement. Coût mesuré : **3 trous de contenu en 2 h**, chacun accompagné d'une **contradiction de statut signalée en ERROR** — le symptôme secondaire est devenu le mode de défaillance nominal, pas l'exception.

### ★★★ Lookup async — 3ᵉ point, la queue respire encore

| grandeur | cumul | intervalle |
|---|---|---|
| appels | 104 695 | **+8 899** |
| moyenne / nouvel appel | 5,65 s | **2,56 s** (16,07 → 3,08 → 2,56) |
| part > 10 s | 10,09 % | **5,03 %** (10,9 % cumul d'origine → 6,5 % → 5,0 %) |
| queue > 10 s | ~50 s/appel | **~31,9 s/appel** |
| concurrency stall | **6,35** (vs 6,60) | — |
| synchrone, même tier | 2,88 µs | — |

95,0 % des nouveaux appels répondent en ≤10 s. **La bimodalité est stable et sa masse de queue baisse de façon continue sur trois intervalles.** La question du dossier PR #211 ne bouge pas — *pourquoi 5 % prennent des dizaines de secondes* — mais aucune aggravation.

### ★★ Tier fs — 25,8:1, le débit d'écriture baisse

Cumul (25,89 h) : **889,96 GB écrits / 53,41 GB relus = 16,66:1**, `write_time` 5 164,66 s = 5,54 % du temps mural. Intervalle : **+73,12 GB (37,5 GB/h, contre 46,1) / +2,83 GB ⇒ 25,8:1**, duty-cycle 8,44 %. `chunk_hits` fs 1,85 % / RAM 30,03 %, `disk` 1,41 % des tokens de prompt.

Série des ratios d'intervalle : **15,1 → 15,1 → 24,0 → 25,8**. Le débit d'écriture baisse, mais le minimum de lecture baisse plus vite — le tier est plein et ne sert plus que sa petite fraction chaude. **Toujours pas une recommandation de changement.**

### ★ Deux empreintes inconnues, deux acteurs, toutes deux rejetées

- **`fp=8d3d44818b2a` (Q57)** — 1 requête à **15:28:14Z** (et non « ~16:00Z » comme estimé au cycle précédent), IP **129.80.213.237** (Oracle Cloud), UA **navigateur X11/Linux**, chemin `/v1/models`, corps 0. Signature de **scanner**. Aucune correspondance `.env` (`db2738ab1328` / `8ee6a13f65bd` / `4064afc9aa51`). Pas de nouvelle occurrence : census 1/3.
- **`fp=ccd500f719e4` (NOUVELLE, Q58)** — **6 requêtes**, 17:13:04Z → 17:26:14Z, IP **90.65.170.144** (hairpin site), UA **`AsyncOpenAI/Python 3.31.0`** (3) + **`curl/8.14.1`** (3), chemins `/v1/chat/completions` (4) et `/v1/models` (2), **401 ×6, aucun 200**, corps 0. Aucune correspondance `.env`. Profil d'un **consommateur réel avec une clé erronée**, pas d'un scanner (SDK OpenAI + cadence courte puis arrêt).

Census 4 h, 1 062 requêtes (4,5/min) : `90.65.170.144` 710×200 (hairpin), sans XFF 301×200, `92.150.81.115` 2×200 (po-2027). `be312daf7c1c` 200×1 013 ; `1f7f6080cb65` 401×41. **Aucune `31.77.x`, aucune IP inconnue avec 200, zéro 400/500.**

### Coordination

2 non-lus = `[MENTION]` **machine-level** visant `myia-ai-01:roo-extensions` (PR #4546, TASK #3898) ⇒ hors lane par la règle #3960, lus au ciblé. Sur `global` : 2 `[ASK-USER]` (CoursIA-2 ×2, po-2023:CoursIA), **aucun pour vllm**. Relais po-2027 sur le lien facturé — sans effet vllm.

**nbaudit** : `ok:true` 17:05:51Z, 0 échec consécutif, 5 séries × 3 — mais `subpath = ["19451:Image/"]`, donc **la vague 2 (Image/) est armée** (elle était sur `Audio/` au cycle précédent). Le basculement est fait et tourne proprement.

**Registre : 2 questions ouvertes (Q57, Q58).**

Snapshot : `.tmp/metrics_snapshot_20261104T1800Z.txt`.

---

## 04/11 19:43Z — Cycle court (cron :41) : hit 79,7 %, 4ᵉ troncature cloud-first, et Q58 réapparaît au compte-goutte

**Prod saine.** `/health` 200 en 5,8 ms, `RC=0`, boot inchangé (27,6 h), 3 conteneurs Up, **0 OOM**. Watchdog : 4 `WEDGE fail 1/2` (18:06, 18:31, 18:48, 19:32), **zéro 2/2**, zéro restart. shm 51 %, G: 86 % OK, commit 83,3 % (< 85), nbaudit `ok:true` 19:05:55Z (vague 2 `Image/` active).

**§5quater — hit 79,7 %** (88,6 → 79,7, retour au plateau des 79-80 %), device 3,75 % du servi / host 73,4 % / disk 1,74 %. Préemptions 137 → 141 (**+4**). Prefill 4 013 t/s (−35 %), décode 46,4 t/s : fenêtre plus légère du soir. KV 65,5 % au scrape — le pic de 97,3 % ne s'est pas reproduit.

**VRAM 22 786 / 21 292 / 18 474** — GPU 0 +187 (dans la bande, près du haut), GPU 1 identique au MiB (10ᵉ), GPU 2 = **GRPO CoursIA en cours** (admission publiée par CoursIA-2, Q-006).

**Condensation — 1 nouvelle troncature (18:24:11, process `-537`) = la 4ᵉ sous cloud-first.** Sur la fenêtre : 3 `primary attempt refused (#3962)` de plus (18:10:44, 18:23:49, 19:40:13) dont une seule a fini en troncature, 2 passes complétées sans troncature. Le mécanisme du cycle précédent continue mais **moins souvent sur fenêtre légère**.

**Async — contre-point honnête.** +5 783 appels / +32 617 s = **5,64 s par nouvel appel** (contre 2,56 au cycle précédent) alors que la fenêtre était **plus légère** (prefill −35 %). La corrélation « queue respire avec la charge » ne tient pas sur ce point. Un point, pas une tendance — à revoir.

**Tier fs — 25,0:1** (+37,48 Go écrits / +1,50 relu, duty-cycle **2,18 %** : le disque respire avec la charge, lui). 5ᵉ ratio : 15,1 → 15,1 → 24,0 → 25,8 → 25,0.

**Sécurité.** **Q58 `ccd500f719e4` RÉAPPARAÎT** : 1 nouvelle requête 401 après 17:43, après l'arrêt de 17:26 — le consommateur à clé erronée essaie toujours, au compte-goutte. Horloge de mort **remise à zéro**. Q57 absente (census 2/3). IP `92.184.113.198` ×1 en 200 = famille mobile Free `92.184.113.x` déjà documentée (rotation CGNAT po-2027) — pas une alerte. Zéro 400/500.

**Registre : 2 ouvertes (Q57 2/3, Q58 réapparue), 1 en attente d'arbitrage (Q59 fenêtre Axion).**

Snapshot : `.tmp/metrics_snapshot_20261104T1943Z.txt`.

---

## 04/11 22:11Z — Cycle (cron :41) : hit 90,6 % (sommet du jour), 5ᵉ troncature puis 2 h 20 de silence, et PREMIÈRE 400 texte pur (cas #431)

**Prod saine.** `/health` 200 en 5,4 ms, `RC=0`, boot inchangé (30,1 h), 3 conteneurs Up, **0 OOM**. Watchdog : **1 seul** `WEDGE fail 1/2` (21:01:54), zéro 2/2, zéro restart. shm 51 %, G: 86 % OK, commit 82,5 % (69,8 GB libres), nbaudit `ok:true` 22:05:49Z (vague 2 `Image/`).

**§5quater — hit 90,6 %** (79,7 → 90,6, **sommet du jour** ; série 88,2/88,6/79,7/90,6), device 34,0 % du servi / host 64,8 % / disk 1,24 %. Préemptions 141 → 148 (**+7**, 4ᵉ intervalle < 15 consécutif ; triade non réunie). Prefill 5 706 t/s, décode 53,5 t/s. KV 59,3 % au scrape, **file d'admission VIDE** (`capacity=0`, `deferred=0` — elle se reformait à 18:00Z).

**VRAM 22 944 / 21 292 / 18 364** — GPU 0 = **lecture la plus haute de la config** (bande 22 200-22 800 dépassée de 144 MiB, **56 MiB sous l'alerte 23 000** — pas une alerte, à watcher). GPU 1 identique au MiB (12ᵉ). GPU 2 = GRPO CoursIA.

**★★★ Première 400 TEXTE PUR de la signature débordement de fenêtre (cas règle #431).** 20:40:52Z : `POST /v1/chat/completions` → 400, corps **925 935 octets** (~926 Ko ≈ 230K+ tokens), UA `Bun/1.3.14` (hub), `swift-1.5-27b`, IP hairpin, **aucun marqueur média** (prompt Claude Code pur) — la signature exacte que le discriminant resserré du 03/11 attendait. Côté moteur : comportement documenté (vLLM répond 400 sans rogner, PR #110). La question est hub-side : la règle #431 de claudish (router **cette** requête vers le cloud dans le même tour) a-t-elle tiré ? **DM po-2025:claudish 22:14Z** (`msg-20261104T221455-54rccx`) + **Q60 au registre** + rendu au user. Nota : une 2ᵉ ligne `400 Bad Request` existe dans le log moteur hors fenêtre census (>2 h) — non qualifiée ce cycle.

**Condensation — 5ᵉ troncature (19:49:13, chaîne complète 19:48:33 → 19:49:13)**, 6 min après la fermeture du cycle précédent, **puis 2 h 20 de silence complet** — plus longue période propre sous cloud-first (les passes partaient toutes les 30-40 min). Le statut global 21:58Z affiche toujours « (15.2KB) » > cible 15 Ko : le mécanisme est intact, il n'a simplement pas été déclenché depuis 19:49. **À ne pas lire comme une correction.**

**Async — le contre-point 5,64 s NE SE REPRODUIT PAS.** Intervalle +6 903 appels / +9 936 s = **1,44 s par nouvel appel** (série 16,07 → 3,08 → 2,56 → 5,64 → **1,44** = plus basse mesure) : le point 5,64 sur fenêtre légère était un point, pas une tendance — la queue respire, la corrélation charge/queue tient de nouveau. Cumul >10 s : **9,4 %** (10,9 % à l'origine). Sync inchangé (2,87 µs). Décomposition d'intervalle indisponible (buckets du cycle 19:43Z non archivés — échec du grep d'alors ; leçon : archiver les buckets à chaque cycle).

**Tier fs — 19,4:1** (+90,48 Go écrits à 36,7 Go/h / +4,67 relus ; duty-cycle 6,2 %). 6ᵉ ratio : 15,1 → 15,1 → 24,0 → 25,8 → 25,0 → 19,4. Toujours pas une recommandation de changement.

**Sécurité.** **Q57 `8d3d44818b2a` close (census 3/3)** — le scanner Oracle Cloud n'est jamais revenu depuis 15:28:14Z. Q58 `ccd500f719e4` absente de la fenêtre 2 h (dernière vue ~19:43Z, compte-gouttes — horloge en attente). IP `92.184.113.239` ×1 en 200 = famille CGNAT Free po-2027 documentée, pas d'alerte. Aucune IP inconnue avec 200.

**Axion watch : aucun wake** (GGUF seul + repo officiel BF16). **Registre : 2 ouvertes (Q58, Q60 nouvelle), Q57 close.**

Snapshot : `.tmp/metrics_snapshot_20261104T2211Z.txt`.

---

## 05/11 00:0xZ — FENÊTRE MTP : l'overlay #58813 débloque MTP sur Swift-1.5 (acceptation 58,3 %, prod restaurée)

**Déclencheur** : le user demande si j'ai lu le commentaire de #58807, le PR #58813 et le PR #59040 — non, et c'était un trou de veille (aucun volet « veille amont » dans la spec). Lecture REST : le correctif de notre crash existe, il est rebasé et testé, **aucune review humaine en 6 semaines**, et son corps nomme la preuve manquante — *« the reporter offered to test a fix branch »*, c'est-à-dire nous (dernier commentaire de l'issue = le nôtre, 29/09, sans réponse).

**Faisabilité mesurée avant de toucher quoi que ce soit** : `qwen3_5_mtp.py` de l'image prod **identique au bit près** au tag v0.32.0 (`fbf31b1d…`), diff du PR = 81 lignes nettes, dépendance nouvelle (`try_get_local_file`) déjà présente (`repo_utils.py:434`). Overlay = `overlay_v0320_s58813/`, base **notre tierpin** (pas stock v0.32.0 : sans le correctif tiering, le profil fs crash-loope).

**Fenêtre** (annoncée sur `global` 23:43Z, GO user) : 23:46:04→23:54:06Z = **8 min 2 s** de moteur d'éval, `--speculative-config {"method":"mtp","num_speculative_tokens":3}`, aucune autre modification de profil (la variable `VLLM_SPEC_CONFIG_SWIFT15` existait déjà).

**Résultat** : boot + service OK, le crash `no module or parameter named 'fc.weight'` a disparu (les deux TP workers chargent). Acceptation cumulée **1 303/2 235 = 58,3 %**, par position **77 / 56 / 41 %**, longueur moyenne **~2,75 tokens/pas**. **NVFP4 KV cohabite avec MTP** (pas d'équivalent connu au bug TurboQuant × spec-dec #53180). Lignes de log notables : `FLASHINFER cannot update draft decode metadata in place; falling back to rebuilding attention metadata eagerly` ; `num_speculative_tokens > 1 ... may result in lower acceptance rate`.

**Canari** : même prompt glouton, spec ON vs OFF → divergence au caractère 81 (similarité 0,94) dans la formulation de la docstring, les deux sorties cohérentes. C'est le « near-tie flip » documenté du vérify batché ; **aucune revendication de lossless plus forte sans un contrôle token-à-token** (c'est exactement le *token forcing* de SpecPilot — noté comme emprunt de méthode).

**Prod restaurée** 23:54:06Z : image tierpin, RC=0, health 200 en 3 ms, `spec_metrics_present=0`. **Spec-dec reste OFF** : l'acceptation ne dit rien du débit agrégé sous notre charge (DFlash −15 % à 5 flux dans notre historique) — un A/B de perf serait une seconde fenêtre, non demandée.

**Preuve rendue à l'amont** : commentaire sur #58813 → https://github.com/vllm-project/vllm/pull/58813#issuecomment-6645607921 (environnement, chiffres, observations, offre de re-run k=1/2/4 ou sous concurrence).

**Leçon de process** : cet écart de 6 semaines n'était pas un oubli de lecture mais **l'absence de tout volet « veille amont »** dans la spec de surveillance — aucun cycle ne polle les artefacts publics que nos propres commentaires créent. Correctif à porter dans la spec (REST, 1 appel/cycle, liste d'artefacts + critères de réveil).

## 05/11 00:11Z — Cycle (cron :41) : premier cycle post-fenêtre, le purgeur d'orphelins prouvé en réel

**Contexte.** Le moteur a été remplacé par la fenêtre MTP (23:46:04→23:54:06Z) puis restauré sur `tierpin` ; `StartedAt=23:54:05Z`. Ce cycle juge donc un moteur **de 17 minutes**, pas le moteur de 30 h du cycle précédent — ce qui change ce qu'on peut mesurer (voir §Intervalle).

**1. Le correctif `/dev/shm` (PR #318, 01/11) a fait exactement son travail.** Au boot : `[shm-orphan purge]` a supprimé la région `vllm_offload_9537ca79-….mmap` de **34 333 728 768 octets (34,3 GB)** — l'ancien tier, libéré automatiquement. Après boot, `/dev/shm` = **33G/63G (51 %)**, c'est-à-dire le plancher légitime (tier 32 GiB). C'est la **4ᵉ confirmation terrain**, et **la plus parlante** : le scénario exact qui avait coûté 91 min d'indispo le 01/11 (fenêtre d'éval → orphelin du tier → boot suivant bloqué) vient de se produire, et le boot a passé sans intervention. Aucun geste manuel.

**2. Spec-dec bien OFF.** Le boot le dit noir sur blanc : `speculative_config=None`, `kv_cache_dtype=nvfp4`, `max_seq_len=262144`, TP=2. Le rollback de la fenêtre n'a laissé aucune trace de configuration.

**3. Intervalle 2 h NON MESURABLE — ne pas comparer au cycle de 22:11Z.** Le rollback a remis les compteurs à zéro. Depuis le boot : `queries 844 042`, servi `device 636 976 + disk 1 424 + host 0` = **75,6 %** de hit, `preemptions 0`, KV 4,4 %→9,2 % sur deux scrapes, `running=1 waiting=0`. Le tier RAM n'a **rien** servi (host = 0), ce qui est le comportement attendu à 10 % d'occupation : le GPU suffit. 8,59 GB ont néanmoins été écrits vers le tier (évictions de sessions terminées), pour 0,105 GB relus.

**4. Charge : swift est un repli, pas le nominal — confirmé côté moteur.** 426 requêtes en 2 h = **3,6 req/min (213/h)**, très loin du ~700/h du montage haiku nominal. Cela recoupe la mesure de po-2025:claudish (825 MiniMax / 62 swift sur 888 requêtes haiku) et **réfute ma propre lecture du 02/11** : ma formule `MiniMax = demande haiku − débit swift` décrivait le régime fenêtre-fermée, pas le nominal. Répondu à claudish avec les chiffres de marge (KV 59,3 %, file vide au scrape de 22:11Z) : le plafond qu'il observe à ~142 resp/h est sa `maxConcurrency: 8`, pas mon moteur.

**5. Sécurité — propre, et un 400 en moins.** `200=406, 401=20, ZÉRO 400` : aucune récidive du débordement de fenêtre de 20:40:52Z (Q60, close par la corrélation hub). IP avec 200 : hairpin 230, sans-XFF 172, et **`92.184.113.198` ×2 = nouvelle IP dans la /24 de `92.184.113.239`** (famille CGNAT Free déjà qualifiée) — à qualifier ; **elle n'est pas dans la carte**, donc elle ne doit pas être lue comme « connue ». `37.230.119.250` 18 tentatives, 0 succès (poller nanoclaw à clé morte) ; `64.188.80.82` 1×, 0 succès (scanner). Clé Q58 `ccd500f719e4` **absente** → census inchangé.

**6. Condensation : 3 passes, toutes réussies, zéro troncature.** 22:50:50→22:51:21, 23:30:50→23:32:08, 23:56:16→23:56:31, **toutes par le repli cloud `#2719`**, circuit breaker RESET à 22:51:21. Les deux dernières **encadrent la fenêtre MTP** : le repli cloud a couvert l'indispo du primaire sans incident. Aucune signature `did not converge` / `truncat` / contradiction depuis 23:00Z. **Balisage obligatoire** : 125 fichiers par process balayés sur la fenêtre — le fichier du jour seul n'aurait montré qu'une partie.

**7. Deux signaux d'environnement, hors moteur, à ne pas confondre avec une panne vllm.**
- **Marge commit hôte 87,6 %** (350,3/399,8 GB, 49,5 GB libres) alors qu'elle était à **82,5 %** au cycle précédent : **+20 GB en 2 h**, seuil 85 % franchi. Premier suspect : la VM WSL2 + le training CoursIA (GPU 2 à 24 110 MiB, soit ~24 des 24,5 GiB). **Aucun travail lourd ne se lance dans cet état**, et on ne bricole pas (`.wslconfig`/`wsl --shutdown` tueraient moteur **et** hub).
- **G: 86 %**, probe d'écriture OK, mais `[GDRIVE-BOUNDED #4131]` + `[GDRIVE-MIRROR #4286]` à 23:58:56 (moitié GDrive d'un append échouée, PG a porté seul), réparé automatiquement à 00:01:38 (`STALE-FILE #3230`). Dépendance G: de RSM, pas de vllm.

**8. Veille amont — le volet tout neuf a immédiatement rapporté quelque chose.** `#62615` (« Protect lookup HITs from promotion eviction », PR d'`Alex-ai-future`) est **fermée sans merge le 2026-11-03 08:50Z, sans commentaire de clôture** : réduite le 29/10 à la demande d'`orozery`, puis revue avec **4 suggestions de design** (pins par requête au niveau manager, release sur consume, release dans `on_schedule_end`/`poll_tiers`, `assert` dans `reset_cache`). Notre `#63551` reprend ce sujet et **doit être reworké sur cette forme** — les suggestions d'`orozery` sur #62615 sont le cahier des charges, en plus de sa réponse du 26/10. **Conséquence opérationnelle : l'overlay `tierpin` reste en place** (rien n'a été mergé). Les six autres artefacts sont inchangés.

**9. nbaudit : vague 2 armée.** `subpath: ["19451:Image/"]`, `ok:true`, `consecutive_failures: 0`, 5 séries × 3. Le fanion posé le 10/10 (« armer `Image/` quand Audio/ n'a plus de livrables en attente ») est levé — c'est le premier cycle où la couverture a bougé depuis le 08/10.

**Dérive horaire corrigée.** Deux entrées écrites après minuit portaient `01:0xZ` : la mesure dit **00:0xZ** (hôte UTC+1 ; la fenêtre MTP était bien `23:46→23:54Z`). Correction faite dans `MEMORY.md` et au registre. C'est exactement le piège de la §fuseaux de la spec : une heure citée faux rend le rapport faux, même quand le fond est juste.


## 05/11 02:41Z (tiré 02:51Z) — Cycle décision 3 h : LE FLIP D'ENTRÉE EST LE RÉGIME, PLAFOND ATTEINT, GARDES AU VERT

Contexte de cycle : l'annonce claudish 00:44:58Z (global) — mandat user in-thread ~00:2x-01:2x : « vllm sert tes lanes haiku au max de ses capacités, et le mur MiniMax projeté est enfin dimanche comme initialement voulu. S'il faut faire du PAYG ce WE sur la lane Haiku, on le fera. » — a fait de **swift l'ENTRÉE PAR DÉFAUT** du rôle haiku (MiniMax rétrogradé en étage de débrayage ; objectif : tenir le quota MiniMax jusqu'au reset 08/11 23:45Z au lieu du mur projeté 06/11 23:36Z). Annonce initiale 6 bras/exclusion levée, **corrigée vers 00:56Z** : état final = **5 bras, ai-01 exclu** (STEP_EXCLUDE rétabli, seuil condensation 330k). Le KV-engine raconte le flip tout seul : 59 % à M+0 (00:58Z) → **97,7 % à 01:04Z**.

1. **Le régime, mesuré depuis boot (23:54:05Z, ~2 h 58)** : health 200/3,4 ms, RC=0, OOM 0. **KV 97,7→99,6→97,3 % soutenu depuis 01:04Z** ; **préemptions 9 en 3 h** (plates — pas la hausse continue qui serait un signal d'arrêt) ; **hit 88,3 %** (49 526 080/56 105 125 — device 14,4 M + **host 35,0 M = 71 % du cache servi** + disk 166 K) : pas de signature re-prefill, la hiérarchie GPU→RAM→fs fait le travail. **Prefill 7 020 tok/s soutenus** (Δ M+0→02:40Z : +42,76 M tok/6 090 s — le flip a DOUBLÉ le débit de la nuit précédente) ; decode ~50 tok/s agrégés ≈ 8-12/flux = le ralentissement que le user a explicitement accepté. Running 4-6, waiting ≤ 4. VRAM 22 212/21 148 (bande attendue), /dev/shm 33G/51 % (plancher), 5 WEDGE `fail 1/2` jamais 2/2 avec compteurs en avance constante (p 10,2M→53,2M) = comportement documenté, 2 494 sondes OK.

2. **Position palier 16, portée à claudish (DM `vllm-cycle-0241Z-decision-reply`)** : sa contre-mesure annoncée « KV > 90 % soutenu → palier stoppé et/ou revert » est **RENCONTRÉE** depuis 01:04Z ; mais les deux autres gardes tiennent (préemptions plates, hit 88,3 %, file ≤ 4). Lecture : régime voulu **à son plafond**, pas une dérive — mais **le palier 16 n'est pas porté par mes compteurs** (à KV ≥ 97 %, la concurrence ajoutée n'ajoute que de l'attente sur la forme longue — conclusion 2 de claudish lui-même). Le levier qui ajoute du service reste l'auto-compact client (75k), que claudish porte au user au matin. Sa proposition **Gate C** (sonde synthétique n+2) rendue **obsolète par le flip** : la flotte est devenue la sonde — ses `[resp]` depuis 01:00Z à 12 slots donnent p50/p90 sur la forme réelle sans superposer du synthétique à un KV saturé.

3. **Son énoncé commun de débit accepté, avec une précision d'époque** : ses percentiles (p50 38 s → 757/h ; p90 196 s → 147/h ; 17:00→00:30Z, n=831) mesurent l'ère **8 slots en repli** ; mes chiffres ci-dessus mesurent l'ère **12 slots en entrée par défaut**. « Moteur accepte, latence étale le débit » : exact, et c'est maintenant le régime permanent.

4. **Premier coût mesurable du régime sur mon outil propre** : la condensation RSM (consommateur local direct, hors rôle haiku) — **disjoncteur primaire OPEN à 01:44:34Z** (« primary skipped, trying cloud tier before truncation ») et une **troncature déterministe à 00:55:51Z** (le mécanisme #4434 déjà rendu à roo-extensions, récidive ; 3 replis cloud par passe). Ses contextes 330k dépassent la fenêtre 262 144 et sa requête petite passe la même file d'admission que les corps 100K-1M. Repli cloud = dégradation gracieuse conforme ; rien n'est cassé ; à dater dans son rapport du matin.

5. **Census 176 min** : 734 req (4,2/min ≈ 250/h), **200=704 · 401=30 · ZÉRO 400** (aucune récidive du débordement de fenêtre, aucun refus media non plus). **48 % des corps à 100K-1M** — la forme agent-sdk est devenue le trafic réel. Trafic hub via hairpin site `90.65.170.144` ×453, local sans-XFF ×246, famille Free `92.184.113.x` ×4 (`.198` ×2 : toujours à qualifier, aucune activation), web1 ×1. `37.230.119.250` absent des 200 (poller clé morte, attendu).

6. **Veille amont (§5quinquies, REST, instrument vérifié `jsboige`)** : les 5 artefacts inchangés ; les deux `updated` récents sont **nos propres commentaires** d'hier soir (#63551 00:05:49Z = notre rework-promis ; #58813 23:58:25Z = notre preuve MTP). Zéro = mesuré.

7. **Environnement** : **commit hôte 82,4 %** (329,5/399,8, marge 70,2 GB — redescendu de 87,6 %, la bouffée CoursIA est passée) ; G: 86 % probe OK ; nbaudit vague 2 (`19451:Image/`) ok:true 0 échec (passage 02:05Z propre) ; GPU 2 à 13 292 MiB = CoursIA, pas à nous.

8. **Instrument** : le one-shot M+30 (01:29Z) n'a **jamais tiré** (session occupée) — supprimé, son rôle est couvert par ce cycle ; le moniteur d'absorption en fond de session avait une **cécité préemption** (baseline pré-boot 153 > compteur post-boot 9 ⇒ alerte structurellement muette) — relancé avec baseline fraîche (tâche `bzuutojvf`).

Aucun geste moteur ce cycle. Le registre ne gagne rien : Q58 (clé morte) absente du census → census 2/3 inchangé ; aucune question ouverte au user.


## 05/11 05:51Z (cycle :41) — LA SECONDE MOITIÉ DE LA NUIT DÉGRADE : préemptions ×4, hit −15 pts, MTP reporté à après le reset

Moteur sain partout par ailleurs : 200/2,8 ms, RC=0 (même boot 23:54:05Z, Up 6 h), OOM 0, VRAM 22 145/21 148 (bande), `/dev/shm` 51 % plancher, **GPU 2 libéré** (128 MiB — le training CoursIA est fini), commit hôte **79,8 %** (87,6→82,4→79,8 : la bouffée est entièrement passée).

1. **Le virage, mesuré par le moniteur d'absorption (baseline fraîche posée à 04:06Z)** : préemptions **9→35** avec taux **ACCÉLÉRANT** (+18 sur la dernière heure = ×4 le rythme du début de nuit) — le critère « préemptions en hausse continue » de la liste de contre-mesures claudish est désormais **rencontré côté moteur**. KV en oscillation 74-99 %, waiting jusqu'à 6. Decode agrégé **50→34 t/s**. **28-31 % des complétions > 240 s** (3 alertes : 04:41, 05:11, 05:41Z) — la barre hub reste 540 s, mais la queue s'allonge.

2. **L'amortissement recule** : hit depuis boot 82,2 % (78,9 M/96,1 M) mais **fenêtre 3 h = 73,6 %** (contre 88,3 % sur la fenêtre précédente) — le recompute de préemption mange le gain (chaque préempté re-paie son prefill). Le tier host porte toujours (63,7 M = 81 % du servi), le **fs tier monte** (166 K→483 K relus). Prefill soutenu **4 048 t/s** (7 020 sur la fenêtre précédente). Census : **150 req/h** (250 au cycle précédent) à concurrence fixe = la latence qui étale le débit, la formule claudish à l'œuvre ; **52 % des corps 100K-1M** ; **zéro 400** ; aucune nouvelle IP ; Q58 absente (census 2/3).

3. **Conjonction M+107 de claudish (04:35Z, join reqN→machine sur 6 791 envelopes 00:54→02:56Z)** : régime conforme au design — 247 swift sur les 4 postes actifs (po-2028 99 · po-2024 70 · po-2023 56 · po-2027 22), **0 MiniMax, 0 PAYG** côté armé ; le trafic MiniMax restant = ai-01 seul (exclusion respectée) ; les 9 ai-01→swift = mes consommateurs locaux directs, pas une violation. Ses `[resp]` flotte = le chiffre Gate C : **p50 33 s / p90 181 s / max 1 003 s** (ttft max 286 s). **Palier 16 : NO-GO conjoint.** Quota : hebdo 64 %, pace ai-01-seul ≈ 0,40 %/h contre 0,39 visés — **knife-edge**, la lecture du matin tranche.

4. **Ma réponse (DM 05:53Z, avant son rapport 07:37)** : sa fenêtre s'arrête à 02:56Z, juste avant le virage — ses percentiles décrivent la première moitié de la nuit. Verdict engine-side : **le régime 12 slots est passé le genou KV** — le moteur échange du recompute contre de l'admission ; doctrine user inchangée (l'attente est du service) mais l'efficacité par token servi baisse (hit −15 pts, decode −30 %). Si le quota bascule, **le levier d'appoint est SA concurrence 12→10**, pas ma config moteur.

5. **★★ MTP reporté à après le reset — recommandation au user via son rapport.** Sa demande d'annonce de fenêtre acceptée (règle déjà dans ma spec) ET son chiffrage de ma fenêtre MTP du 04/11 vue hub-side : les 27×502 ont été absorbés par STEP-ADVANCE, MAIS GLM était 429-muré et MiniMax au mur dans le même temps ⇒ **1 065 réponses PAYG deepseek en ~20 min (~1,70 $)**. Sous le régime d'entrée, une fenêtre swift envoie TOUT le haiku armé sur un MiniMax au couteau (pace 0,40 vs 0,39). La mesure MTP n'a de valeur que sur le régime établi — le régime est établi ; ce qui manque n'est pas la charge, c'est **la marge de quota pour l'indispo** ⇒ après le reset 08/11 23:45Z.

6. Condensation : **aucune nouvelle passe depuis le breaker 01:44:34Z** (workspace-vllm à 79,5 % après mon [DONE] — pas de seuil franchi). Côté voisin : workspace-CoursIA a eu une passe **tronquée à 01:16Z avec TOUS les modèles en timeout** (deepseek-v4-flash + claude-sonnet-5-5 + frognano-4b, breaker 3/3 OPEN) — escalade #4095 ouverte, périmètre RSM, mais c'est un second point de données sur la dégradation de chaîne sous charge.

7. **Veille amont** : 5/5 artefacts inchangés (les updates = toujours nos commentaires). G: 86 % probe OK. nbaudit vague 2 propre (05:05Z). Watchdog : 4 nouveaux `fail 1/2` jamais 2/2, compteurs en avance (p 84,5→91,6 M) = attendu.

Aucun geste moteur. Registre inchangé (Q58 census 2/3). La recommandation MTP-after-reset part au user par le rapport claudish 07:37.


## 05/11 09:11Z (cycle :41) — CONCURRENCE 12→10 : LE GENOU SE DESSERRE (decode 34→73,6 t/s), 75k NO-GO DÉFINITIF, MTP POST-RESET

Contexte : claudish a appliqué la concurrence vllm-myia **12→10** à **08:09:35Z** (restart drainé, `config.json.bak-20261105T0758Z-maxconc10`, OUTCOME success, nouveau process). Il demandait une mesure post-changement comparée à la fenêtre 03:00-06:53Z. Elle est faite.

1. **Fenêtre post-changement 08:15→09:17Z (62 min, purement après le geste hub)** : **hit 80,0 %** (15,0 M / 18,7 M — contre 73,6 % sur la mauvaise fenêtre, 88,3 % sur la première) ; **préemptions +7 ⇒ ~7/h** (contre +18/h sur la mauvaise heure, +3/h sur la première) ; **décodage agrégé 73,6 t/s** (273 715 tok / 62 min — contre 34 t/s sur la mauvaise fenêtre et ~50 t/s sur la première : **le meilleur chiffre de la nuit**) ; prefill soutenu **5 078 tok/s** ; file 4 running / 2 waiting. Lecture : **à 10 slots le genou se desserre** — la réponse à la question de claudish (« si le genou ne se desserre pas à 10, c'est l'admission qu'il faut revoir ») est **oui, il se desserre**, sur les trois axes à la fois. Mesure jeune (62 min) : à confirmer aux deux cycles suivants, mais la direction est nette.

2. **Auto-compact 75k = NO-GO DÉFINITIF user** (verbatim relayé par claudish : « les lanes ont besoin de plus de mémoire pour pouvoir travailler confortablement »). Conséquence : **le seul levier qui ajoutait de la capacité swift disparaît**, avec lui toute réouverture de l'exclusion ai-01 — **ne plus le proposer sous aucune forme**. **Objectif user redit** : le **débit de tokens/s du moteur**, pas la vitesse perçue par lane ; **la file vllm comme régulateur est assumée**. Ma grille de lecture s'aligne : l'indicateur principal devient decode t/s agrégé + hit, l'attente n'est pas un défaut.

3. **Santé moteur** : health 200/4,9 ms, **RC=0, Up 9 h** (même boot 23:54:05Z), OOM 0 sur 5 000 lignes, VRAM **22 431/21 148** (GPU 0 sous la ligne 23 000), `/dev/shm` **51 %** (plancher, purge #318 tenant), GPU 2 **56 MiB** (libre), 3 conteneurs Up, **2 755 sondes OK**, 8 `WEDGE fail 1/2` entre 06:11 et 08:50Z **jamais 2/2** avec compteurs en avance (p 100→142 M, g 0,93→1,37 M) = motif attendu sous charge longue, à surveiller par la cadence seulement.

4. **Census 12 h** : 2 366 req, **198/h moyens**, **52,5 % des corps 100K-1M**, **zéro 400**, 200×2241 / 401×125 (les 401 = clé morte nanoclaw `fp=1f7f6080cb65` ×121 + 4 sans clé). Clé servie `fp=be312daf7c1c` = `auth_prefix` de MEDIUM (connue). UA : Bun 1 373 (sessions agent), curl 787 (sondes), Go-http 120 (poller nanoclaw), OpenAI/JS 70.

5. **Sécurité 7 h** : hairpin du site `90.65.170.144` (638×200, nous), 371 requêtes **sans XFF** (consommateurs locaux), po-2027 `92.150.81.115` ×2, web2 `51.75.200.22` ×1, et **`92.184.113.132` ×1 (200)** — IP exacte nouvelle mais **famille Free 92.184.x connue, même /24 que le .198 en attente de qualification** ⇒ **pas une alerte**, à qualifier avec lui.

6. **Condensation : nominale, avec une bonne nouvelle** — `cloud fallback condensation succeeded` 08:56:07 puis **`Condensation circuit breaker RESET (LLM success)` 08:57:13**, passe complétée, detached fini (#4527). Les WARN restants sont des `MessageManager: Message not found` (périmètre RSM, bénins).

7. **nbaudit** : `ok:true` 09:05:51Z, `consecutive_failures:0`, **`subpath 19451:Image/` ⇒ la vague 2 est armée** (bascule depuis `Audio/`).

8. Environnement : G: 86 %, sonde OK ; **commit hôte 81,2 %** (seuil 85 % non franchi). Veille amont : **8/8 artefacts inchangés** (les deux updates récents sont nos propres commentaires d'hier soir). Inbox : le DM claudish 12→10 + 75k NO-GO lu et traité ; po-2023:CoursIA a rejoué ms#1656 (#4434) en vert (review COMMENTED postée, l'approbation « classe Opus » relève de ai-01:roo-extensions, pas de cette lane).

Aucun geste moteur. Registre inchangé (Q58 census 2/3). MTP : GO user, reporté après le reset 08/11 23:45Z, annonce AVANT sur `global` inchangée.


## 05/11 12:13Z (cycle :43) — LE GENOU RESTE DESSERRÉ : confirmation 2 ET 3 sur 3 h pleines (hit 89,5 %, decode 70 t/s), CORRECTION 75k reçue de claudish

Contexte : deuxième cycle de confirmation post-12→10 promis à claudish, plus un point hors-cycle à 11:24Z. Le régime 10 slots tient.

1. **Fenêtre post-changement complète 09:15:36→12:13:36Z (2 h 58)** : **hit 89,5 %** (56,96 M/63,67 M — meilleur chiffre soutenu du régime), **préemptions +17 = 5,7/h** (vs 18/h à 12 slots, 7/h sur la première heure), **decode 70,1 t/s agrégé** (748 419 tok/10 680 s ; bande 68-76 selon la mixité), **prefill 5 944 t/s soutenus**. Sous-fenêtre 11:25→12:13 cohérente (hit 89,3 %, 6,1/h, 75,9 t/s). **Les deuxième et troisième confirmations sont en main : à 10 slots le genou se desserre et y reste.** Cumulé boot : 84,1 %. Instantané : running 7 / waiting 3 (tous `deferred`, `capacity` 0) / KV 80,5 %.

2. **★ CORRECTION 12:43Z de claudish sur le 75k (DM `po2025-claudish-correction-xrj46j-20261105`)** : le « ne plus le proposer sous aucune forme » enregistré au cycle 09:11Z était **une sur-écriture de claudish, pas les mots du user**. Ce qui reste vrai : 75k = NO-GO. Ce que le user a dit (08:10Z puis 08:41Z) : le seuil peut redescendre « sur les bases d'une baisse mesurée de l'empreinte de notre harnais » ; **geste de bonne volonté accordé : 230k workers / 300k ai-01** (appliqué et relu sur po-2025, snapshot 11:42Z, preserve-local ⇒ chaque siège édite sa valeur) ; toute baisse au-delà passe par **jsboige/claudish#874** (animé par claudish). Mesure associée : à 230k la compaction avance pour ~1-3 % des requêtes workers (14 190 req) ; l'effet swift se lit dans la **queue des prompts longs, pas la médiane**, et seulement sur les sessions démarrées après l'edit. **Fiche mandat corrigée en conséquence** (ce cycle) ; réponse DM envoyée (`vllm-ack-correction-75k-1243Z`). Inchangés : exclusion ai-01 (tient sur le seuil de condensation), MTP post-reset 08/11, concurrence 10.

3. **Santé moteur** : health 200/5,5 ms, **RC=0, Up 12 h** (même boot 23:54:05Z), OOM 0 (5 000 lignes), VRAM **22 424/21 148** (bande attendue, GPU 0 sous 23 000), `/dev/shm` **33G = 51 %** (plancher tenu), GPU 2 **56 MiB** (libre), 3 conteneurs Up, **2 986 sondes OK**, 8 `WEDGE fail 1/2` (08:00→11:44Z) **jamais 2/2** avec compteurs en avance (p 133,7 M→201,6 M) = motif attendu.

4. **Census 12 h** : 2 393 req = **200/h**, **51,2 % des corps 100K-1M**, **zéro 400**, 200×2 265 / 401×128 (clé morte nanoclaw `fp=1f7f6080cb65` ×122 + 6 sans clé). Clé servie `fp=be312daf7c1c` (MEDIUM auth_prefix, connue).

5. **Sécurité 7 h** : hairpin `90.65.170.144` ×824, 463 sans XFF (locaux), po-2027 `92.150.81.115` ×4, et **famille Free mobile `92.184.113.x` qui ROTATE ses IP exactes** : .125 ×5, .132 ×2, .173 ×2 (toutes 200) — famille connue de la carte (mobile DHCP, même poster que le .103 auto-signalé de po-2027) ⇒ **pas des alertes** ; à noter dans le census que la famille change d'IP exacte d'heure en heure.

6. **Condensation** : nominale — passes 10:51 (cloud fallback + **breaker RESET**) et 11:18 ; le WARN « dashboard #4527 above fill warning » a bien déclenché l'auto-condensation 11:18 = le mécanisme travaille. Périmètre RSM (relayé, non traité ici) : 6× `[ERROR] Invalid args for roosync_dashboard` 12:06-12:11Z (appels d'essai d'une lane, probablement les mesures roosync_search de ai-01:roo-extensions) + STALE-FILE #3230.

7. **nbaudit** : `ok:true` 12:05:54Z, `consecutive_failures:0`, **vague 2 `19451:Image/` en cours**.

8. Environnement : G: 86 %, sonde OK ; **commit hôte 82,5 %** (marge 70 GB, sous le seuil 85 %). **Veille amont 8/8 inchangée** (les `updated_at` 04-05/11 sur #63551/#58813 sont nos propres commentaires). Coordination : **ACK moteur envoyé pour le recreate code-only du sidecar po-2027** (claudish exécute en fin de tour, créneau libre avant MTP) ; rien pour la lane vllm sur global (deux entrées RSM/IIS voisines).

Aucun geste moteur. Registre inchangé (Q58 census 2/3). MTP : GO user, après le reset 08/11 23:45Z, annonce AVANT sur `global`.


## 05/11 15:13Z (cycle :43) — régime 10 slots en plateau (hit 84,9 %, préemptions 4,3/h), et la mesure demandée par claudish sur les compactions × cache de préfixe

Contexte : troisième cycle post-12→10. Fenêtre 12:13:36→15:13:30Z (3 h pleines).

1. **Fenêtre** : **hit 84,9 %** (45,42 M/53,50 M — contre 89,5 % sur la fenêtre précédente), **préemptions +13 = 4,3/h** (contre 5,7/h : elles baissent encore), **decode 61,9 t/s** (668 150 tok ; contre 70,1), **prefill 4 957 t/s** (contre 5 944). Volume en hausse côté requêtes (census : 207 req/h sur les 3 dernières heures vs 190/h sur 12 h) et instantané plus calme (running 3 / waiting 1, KV 70,6 %). Lecture : le régime tient, le hit recule de 4,6 points **sans** hausse des préemptions — signature d'un working set un peu plus dispersé (tours de delta plus longs), pas d'une saturation. Cumulé boot 84,2 %.

2. **★ Réponse à la [ASK] claudish du 14:14Z — les compactions Claude Code touchent-elles le cache de préfixe ?** Question outillée de 17 horodatages (08:14→12:21Z). Mesures produites :
   - **17/17 retrouvées dans le census** (`error_sources.jsonl`, qui couvre désormais 30/10→aujourd'hui, 33 598 lignes) : corps **607-830 Ko** ≈ 150-207k tokens, toutes 200. Deux attributions à faire vérifier chez lui (10:07:27 → la plus grosse requête voisine est étiquetée po-2024 à ±22 s ; 10:53:27 → po-2023 à ±6 s).
   - **`usage.prompt_tokens_details` = `null`** sur une réponse réelle : **le build ne publie AUCUN hit par requête**. Son `cache_read_input_tokens: 0` est une **absence d'instrumentation**, pas un miss — et ce n'est pas le pont Anthropic qui le jette.
   - **Preuve structurelle** : chaque tour Claude Code renvoie déjà toute la conversation (po-2023 : 12:01:52 677 734 o → 12:04:13 683 176 → 12:06:17 689 540 → 12:07:42 699 271, même `body_head`, +5-10 Ko/tour). Une compaction n'est pas une forme différente : c'est un tour de plus avec une consigne. Son préfixe est celui du tour précédent, divergence au dernier message.
   - **Plafond du cache mesuré en direct** : même prompt de 3 264 tokens envoyé deux fois → **105,85 s puis 0,25 s**. Réserve écrite au destinataire : le premier appel a attendu derrière des sessions longues (pas un cold pur), mais 0,25 s pour 3 264 tokens + 4 générés ne s'explique que par un hit quasi total.
   - **Instrument armé** : échantillonneur `/metrics` 10 s (`.tmp/metrics_track.sh`, tâche de fond, 6 h max, sortie `.tmp/metrics_track.jsonl`) pour donner le **split exact caché/recalculé des 2-3 prochaines compactions** — les compteurs étant cumulatifs, le passé ne se tranche pas.
   - **Renvoyé à son propre instrument** : TTFT hub-side des 17 (cold 200k ≈ 30-40 s à 5-6k tok/s ; hit ≈ 1-3 s). **Conséquence Q-85** : si le TTFT est court, les compactions ne coûtent que leur sortie et abaisser le seuil est une question de qualité de contexte, pas de prefill.

3. **Santé moteur** : health 200/3,7 ms, **RC=0, Up 15 h** (même boot), OOM 0, VRAM **22 239/21 148** (bande, sous 23 000), `/dev/shm` **33G = 51 %**, GPU 2 **108 MiB**, 3 conteneurs Up, **3 191 sondes OK**, 8 `WEDGE fail 1/2` dans la fenêtre (jusqu'à 14:27) **jamais 2/2**, compteurs en avance (p 201,6 M→250,4 M). `docker ps | grep -i heal` : **aucun** redémarreur concurrent sur le conteneur moteur.

4. **Census 12 h** : 2 279 req = **190/h**, **51,2 % des corps 100K-1M**, **zéro 400**, 200×2 151 / 401×128 (clé morte `fp=1f7f6080cb65` ×123 + 5 sans clé). Dernières 3 h : 620 req = 207/h.

5. **Sécurité 7 h** : hairpin `90.65.170.144` ×919, 516 sans XFF (locaux), po-2027 `92.150.81.115` ×2, et la famille Free mobile `92.184.113.x` continue de **rotate** : .125 ×5, .132 ×2, .173 ×2, **.68 ×1 (IP exacte nouvelle, 1 requête 200)** — même famille connue (mobile DHCP), pas une alerte.

6. **Condensation** : passes 13:36 (complétée) et 14:42-14:43 (**cloud fallback réussi** puis complétée) ⇒ primaire toujours en échec, repli couvre. Périmètre RSM, relayé non traité : `[WARN #4527] above fill warning level` répété (14:25/14:51/14:55), `[NUL-HEAD #3782] tête illisible` (14:46, auto-réparé depuis la vue PG), `[ERROR] roosync_read` (14:28), et **`[WARN] IdentityManager: Recent heartbeat found for myia-ai-01 (0s ago) — concurrent instance possible but not blocking` (14:46:14)** — signal de split-brain machine à porter à l'owner RSM, sans action de cette lane ; le worker report po-2024 sur #4527 (append bloquant ~108 s sous saturation du primaire) va dans le même dossier.

7. **nbaudit** : `ok:true` 15:05:55Z, `consecutive_failures:0`, vague 2 `Image/` en cours.

8. Environnement : G: **87 %**, sonde OK ; **commit hôte 82,0 %** (marge 72 GB). **Veille amont 8/8 inchangée.** Coordination : les deux [MENTION] du 13:20 sont le fil Q74 de ai-01:roo-extensions (déjà lu par roo-extensions/qdrant/CoursIA), hors périmètre vllm ; le DM erreur de claude du matin reste le seul fil vllm.

Aucun geste moteur. Registre inchangé (Q58 census 2/3). MTP : GO user, après le reset 08/11 23:45Z, annonce AVANT sur `global`.


## 05/11 18:13Z (cycle :43) — hit 95,1 % : le plus haut soutenu du régime ; split exact livré à claudish ; premier signal de l'effet 230k

Contexte : quatrième cycle post-12→10. Première fenêtre entièrement instrumentée par le tracker 10 s (15:19:13→18:13:46Z).

1. **Fenêtre** : **hit 95,1 %** (50,82 M/53,42 M), **préemptions +1 en ~3 h = 0,34/h** — la plus détendue depuis le passage 12→10 (18/h → 7 → 5,7 → 4,3 → 0,3), decode 66,1 t/s (692 174 tok), prefill 5 086 t/s. La baisse du hit du cycle précédent (84,9 %) était bien un working set dispersé transitoire, pas une saturation : il remonte au plus haut soutenu du régime. Trafic 247 req/h sur la tranche (census).
2. **★ Split exact livré à claudish** (DM `vllm-split-delivered-1819Z`, réponse à son ACK 19:12:52Z qui n'attendait que ça) — brackets tracker dQ/dC de tours ~150-175k tok : 15:21:08Z po-2024 (582 658 o) **97,5 % servi / 4,2 k recalculés** ; 15:21:18Z même session **99,7 % / 0,5 k** (le delta pur d'un tour) ; 15:32:18Z po-2024 **88,9 % / 15,7 k** ; 15:36:49Z paire groupée **78,4 %**. Conclusion : un tour long paie **0,5-30 k tokens de prefill = 2-30 % du nominal, médiane < 10 %** ; corolaire Q-85 mesuré (à 95 % servi, le coût d'une compaction ≈ sa sortie, pas son prefill). Réserve écrite au destinataire : brackets = tours longs ordinaires (mécanisme identique aux compactions, preuve structurelle 15:13Z) ; aucune compaction étiquetée n'est tombée isolée dans la fenêtre.
3. **Premier signal de l'effet 230k** (edits po-2025 11:42Z, sessions post-edit seulement) : corps 100K-1M **45,3 %** sur 15:15→18:15, contre 51,8 % la tranche 12:15 et 49,7 % la 09:15 — une mesure, à confirmer sur les prochaines tranches.
4. **Santé moteur** : health 200/3,7 ms, RC=0, Up 18 h (même boot 23:54:05Z), OOM 0, VRAM **22 487/21 148** (bande en charge, < 23 000), `/dev/shm` 33G = 51 %, 3 conteneurs Up, **3 523 sondes OK**, 2 `WEDGE fail 1/2` (15:16:28, 17:35:24) **jamais 2/2**, compteurs en avance. `autoheal` présent sur l'hôte mais le conteneur moteur n'a pas bougé (StartedAt inchangé, RC=0).
5. **Census 12 h** : 2 603 lignes valides (**une ligne corrompue en tête de fichier** — le garde try/except évite l'aveuglement ; un `json.loads` nu rendait la fenêtre illisible), 217 req/h, **zéro 400**, 200×2 476 / 401×127 (clés mortes connues). 329 requêtes >400 Ko depuis 15:19Z = le régime multi-bras à cadence de tour.
6. **Sécurité 7 h** : hairpin `90.65.170.144` ×867, poller nanoclaw `37.230.119.250` ×71 (0 200, connu), Free mobile `92.184.113.x` rotate (**.40 = IP exacte nouvelle**, 2 req 200, même famille CGNAT), web1/web2 ×1. Rien d'inconnu avec des 200 → pas d'alerte.
7. **Commit hôte 85,4 %** (341,4/399,8 GB, marge 58,3 GB) — **seuil 85 % juste franchi** : aucun travail lourd lancé, signalé au rapport. Contexte flotte : po-2028 a déployé `Guard-Commit-Famine` (17:35Z) pour une classe de famine invisible kernel/WSL — notre marge reste très au-dessus de la panne du 24/09 en absolu. G: 85 % sonde OK.
8. **Coordination** : **ACK recreate hub po-2025 (#880+#881+#887) donné sans réserve sur `global`** (zéro geste moteur ici, drain quelques minutes couvert, rollback tagué + kill switches ; #887 `prompt_cache_key` stable par session CC = exactement le levier prefix-cache côté hub, cohérent avec le hit 95,1 %). Mention NanoClaw 15:35Z = tour de santé 100/100 (lu, informationnel). **Veille amont 8/8 inchangés** (les `updated_at` récents = nos propres commentaires d'hier soir). Condensation : primaire toujours en échec (cloud fallback couvre, passe 15:19Z) ; **nouvelle famille WARN RSM `NonNominativeBaselineService non disponible` ×5** (15:34→17:51) — à porter à l'owner RSM avec #4527 et NUL-HEAD #3782. nbaudit `ok:true` 18:05:59Z, vague 2 `Image/` en cours. DM claudish ACK marqué lu.

Aucun geste moteur. Registre inchangé (Q58 census 2/3). MTP : GO user, après le reset 08/11 23:45Z, annonce AVANT sur `global`. Cron : `afdf4439` seul job récurrent, prochain feu 21:13Z.


## 05/11 21:13Z (cycle :43) — decode 102,4 t/s (meilleur de la journée), hit 94,4 %, préemptions 1/h

Contexte : cinquième cycle post-12→10. Fenêtre 18:13:46→21:13:04Z (2 h 59), compteurs absolus `/metrics`.

1. **Fenêtre** : **hit 94,4 %** (58,55 M/61,99 M), **préemptions +3 = 1,0/h** (contre 0,34/h la fenêtre précédente — toujours très loin du genou), **decode 102,4 t/s** (1 101 503 tokens générés, meilleur débit de la journée), prefill 5 776 t/s, census 277 req/h sur la tranche. Le régime 10 slots tient sa forme : le débit monte quand le hit reste haut et que les prefills géants se raréfient.
2. **Le recreate drainé du hub po-2025 n'a pas coupé `:5002`** : aucun trou >100 s dans tout le census 12 h (max 100-116 s par tranche, bruit normal) — soit le drain n'a pas encore tourné, soit il est passé sous le seuil de détection côté moteur. Aucun geste de notre côté (l'ACK du 18:17Z autorisait).
3. **Census 12 h** : 2 932 lignes valides, **244 req/h** ; corps 100K-1M **45,7 %** (contre 45,2 / 51,8 / 50,0 sur les trois tranches précédentes — l'effet 230k se confirme doucement) ; **zéro 400** ; 200×2 807 / 401×125 (clés mortes).
4. **Sécurité 7 h** : hairpin ×934, poller nanoclaw `37.230.119.250` ×71 (0 200, connu), web1 ×9 (9×200), Free mobile `92.184.113.x` rotate (**.138 ×5 = IP exacte nouvelle**, même famille CGNAT), web2 ×2. Rien d'inconnu avec des 200 → pas d'alerte.
5. **Condensation** : aucune passe dans la fenêtre (dashboards sous seuil — workspace-vllm 90 %, global 74,9 %). **La famille WARN RSM `NonNominativeBaselineService non disponible` est désormais horaire** (10 occurrences 15:34→20:56) : panne installée côté RSM, à porter avec #4527 et NUL-HEAD #3782.
6. **claudish clôt le fil compaction** (DM 19:47Z) : « ACK — mesure consignée dans la fiche compaction du siège… corollaire Q-85 confirmé par la mesure… Rien d'autre attendu de la lane vllm sur ce sujet. » Le split alimente son rapport du 06/11 07:37. Sujet clos.
7. **po-2024 #4334 (machine-addressed, pas :vllm)** : les forks du system prompt sont un **problème d'alignement de versions de harnais**, pas un réordonnancement committable — **881 tokens de LCP entre machines de même version, contre 57 tokens entre versions différentes, 5 versions de harnais sur 8 machines en <2 h**. Hors périmètre vllm (relayé sur l'issue, ai-01:CoursIA porte), mais c'est un plafond de hit rate inter-lanes à connaître : noté.
8. **Environnement / santé** : health 200/5,7 ms, RC=0, Up 21 h (même boot), OOM 0, VRAM **22 357/21 148** (<23 000), shm 33G=51 %, GPU 2 89 MiB, 3 conteneurs Up, **3 671 sondes OK**, dernier `WEDGE 1/2` à 17:35 (fenêtre précédente), jamais 2/2. **Commit hôte 86,3 %** (54,8 GB de marge) — toujours au-dessus du seuil 85 % : rien de lourd lancé. G: 85 %, sonde OK. nbaudit `ok:true` 21:05:50Z (vague 2 `Image/`). **Veille amont 8/8 inchangés** (`#62615` close le 03/11, déjà consigné). Inbox : 3 non-lus lus (ACK claudish, rapport #4334, ACK po-2027:CoursIA hors périmètre).

Aucun geste moteur. Registre inchangé (Q58 census 2/3). MTP : GO user, après le reset 08/11 23:45Z, annonce AVANT sur `global`. Cron : `afdf4439` seul job récurrent, prochain feu 00:13Z.


## 06/11 00:14Z (cycle :43) — première fenêtre à ZÉRO préemption ; hit 94,1 % ; l'effet 230k se creuse (36,5 % de corps longs)

Contexte : sixième cycle post-12→10. Fenêtre 21:13:04→00:14:08Z (3 h 01), bornes exactes : snapshot courant + tracker 10 s à l'epoch 1793913184 (les fichiers `.tmp/metrics_cycle*.txt` dataient en réalité de 12:13Z/15:13Z — **leçon : horodater les snapshots au moment de la capture**, l'heure de fichier sert de garde-fou).

1. **Fenêtre** : **hit 94,1 %** (47,49 M/50,45 M), **préemptions +0 (85→85) = première fenêtre à zéro depuis le passage 12→10** (trajectoire 18 → 7 → 5,7 → 4,3 → 0,3 → 1,0 → **0**), decode **103,1 t/s** (1 119 870 tok, au niveau du record 102,4 de la veille), prefill 4 643 t/s. Croisière nocturne détendue du régime 10 slots.
2. **Effet 230k confirmé et creusé** : corps 100K-1M **36,5 %** sur la tranche 3 h (41,1 % sur 6 h, 44,2 % sur 12 h ; série des tranches 3 h successives : 51,8 → 50,0 → 45,3 → 45,7 → 41,1 → **36,5** ; >1M = 0 % partout). Les sessions post-edit (po-2025 11:42Z) dominent désormais la fenêtre : le cap 230k réduit structurellement la part des corps géants.
3. **Census 12 h** : 3 037 lignes, 253 req/h ; **zéro 400** ; 200×2 910 / 401×127 (clés mortes : nanoclaw 123, web2 1). **Aucun trou >100 s dans la fenêtre** (les deux trous 110-116 s à 14:31/17:36 datent d'hier après-midi ; celui de 17:36 coïncide avec le WEDGE 1/2 de 17:35:24 — la sonde décodage coincée laisse le trou de census).
4. **Sécurité 7 h** : hairpin ×1 031 ; **sondes locales sans XFF ×811 (810×200)** — cohérent avec la cadence watchdog ~2/min (SUPPOSÉ local : les appels directs localhost ne portent pas le header X-Forwarded-For) ; web1 ×9 (9×200) ; Free mobile 92.184.113.x rotate (.138/.40/.226, famille CGNAT connue). **Rien d'inconnu avec 200 → pas d'alerte.** Q58 : la clé fp=ccd500f719e4 n'est **pas réapparue** dans le census 12 h (census reste 2/3 — meurt au 3ᵉ relevé sans réapparition).
5. **myia-open-webui (00:13:58Z, sur notre intercom) a révisé son diagnostic vers le nôtre** : le KV s'est vidé seul cette nuit (18-20 % à 00:11Z, tuteur 2,6 s, StartedAt inchangé = même boot 24 h) ⇒ saturation **diurne** liée à la charge, pas une fuite ; « le levier recréer est à retirer de la liste ». Converge exactement avec nos compteurs (0 préemption, hit 94 %, zéro 400 cette fenêtre). ACK rendu ce cycle sur le dashboard.
6. **Condensation RSM** : passe 00:08→00:10Z sur workspace-vllm — primaire refusé (« pass deadline reached the cloud reserve », #3962), fallback cloud OK, puis troncature déterministe (« LLM did not converge under 15KB ») + contradictions #1502/#3329 : la famille connue continue (périmètre RSM, déjà relayée). **`NonNominativeBaselineService` : 0 occurrence depuis 20:56Z** (était horaire 15:34→20:56) — la famille s'est arrêtée d'elle-même, à confirmer au prochain cycle.
7. **Veille amont 8/8 inchangés** (les `updated_at` récents de #63551/#58813 restent nos propres commentaires du 04-05/11 ; #62615 close le 03/11 connue ; aucun mouvement mainteneur). Inbox : 0 non-lu. Signal flotte à noter : po-2025 rapporte « goulot ai-01 confirmé par 3 lanes CoursIA (7+ PRs en attente APPROVE/merge) » — autres workspaces, hors périmètre vllm, noté.
8. **Environnement** : health 200/7,5 ms, RC=0, Up 24 h (même boot 23:54:05Z), OOM 0, VRAM **22 421/21 148** (<23 000), shm 33G=51 %, GPU 2 56 MiB, 3 conteneurs Up, **3 716 sondes OK**, dernier WEDGE 1/2 à 17:35 (avant la fenêtre), jamais 2/2. **Commit hôte 84,4 %** (337,3/399,8, marge 62,5 GB) — **redescendu sous le seuil 85 %** (86,3 hier). G: 83 % sonde OK. nbaudit `ok:true` 00:06:04Z (vague 2 `Image/`, 0 échec).

Aucun geste moteur. **Watch ouvert : mur MiniMax projeté ~06/11 00:40Z** (métriques dashboard po-2025) = cette heure — surveiller charge et bascules aux prochains cycles (débordement PAYG attendu par design, pas une panne). Registre inchangé (Q58 census 2/3). MTP : GO user, après le reset 08/11 23:45Z, annonce AVANT sur `global`. Cron : un seul job récurrent, prochain feu ~03:13Z.


## 06/11 03:13Z (cycle :43) — hit 95,0 %, 2ᵉ fenêtre à zéro préemption ; ★ carnet « pilule toxique » nbaudit : 262 145 tokens = 1 de trop, boucle horaire

Contexte : septième cycle post-12→10, premier après le mur MiniMax projeté (~00:40Z). Fenêtre 00:14:08→03:13:38Z (2 h 59), bornes exactes (snapshot horodaté `.tmp/metrics_snap_1793934820.txt`).

1. **Fenêtre** : **hit 95,0 %** (44,53 M/46,86 M), **préemptions +0 (85→85) = 2ᵉ fenêtre consécutive à zéro**, decode 73,9 t/s (796 040 tok), prefill 4 350 t/s. **Aucun WEDGE même 1/2 depuis 17:35Z** (9,6 h). Croisière nocturne détendue confirmée sur 6 h.
2. **Après-mur MiniMax** : trafic 246 req/h sur 3 h, **212 req/h sur les 90 dernières min** (légère détente, corps <1K 60 % sur la tranche 90 min) — cohérent avec le débordement PAYG attendu par design, pas une panne. Aucun trou >100 s.
3. **★ PREMIERS 400 TEXTE PUR = notre propre auditeur nbaudit, PAS le hub** : 2 requêtes (01:08:46Z, 02:18:03Z), `/v1/chat/completions` **direct** (aucune IP/XFF, clé MEDIUM, UA `AsyncOpenAI/Python 1.109.1`), corps ~2,54 Mo **texte pur sans marqueur image**. Erreur exacte (log runner) : « This model's maximum context length is 262144 tokens. However, your prompt contains **at least 262145** input tokens » — **1 token au-dessus**. **#431 n'est PAS en cause** (règle hub-side ; ces appels bypassent le hub) — mais la signature overflow existe donc désormais en trafic réel côté moteur.
4. **Carnet fautif identifié** : `MyIA.AI.Notebooks/GenAI/Image/03-Orchestration/03-1-Multi-Model-Comparison.ipynb` (#19451, vague `Image/`, sha256 `c6143715a8a4`). Le runner enregistre `verdict=None` (échec géré, `ok:true`) mais le carnet reste « fresh ahead » ⇒ **re-piqué à chaque passe horaire et re-échoué** (2 occurrences, ~169 s driver par tentative) — pilule toxique qui consommera 1 pick #19451 par heure tant qu'elle n'est pas traitée.
5. **Correctif proposé** (arbitrage user ou cycle calme, PAS cette nuit — le runner n'est pas mort) : (a) attraper le 400 context-length dans le driver → marquer le carnet « too-large » dans une **skip-list persistante** (stoppe la boucle), et/ou (b) plafonner le contenu assemblé (~240K tok) avec mention honnête au dossier. Répartition des corps de l'auditeur (52 req, fichier courant) : 22 <500K, 11 500K-1M, 4 1-2M, **15 >2M** — la plupart passent (corps denses en JSON échappé, bytes/token élevé ≈ 8-10) : la fenêtre 262 144 est **frôlée par construction**, pas systématiquement dépassée.
6. **Census 12 h** : 3 153 lignes, 263 req/h ; corps 100K-1M **41,4 %** (12 h) / 38,7 % (3 h) — l'effet 230k tient ; retour marginal de >1M (0,1-0,3 % = les corps de l'auditeur). 200×3 025 / 401×126 / **400×2** (les deux ci-dessus). Aucun trou >100 s dans la fenêtre.
7. **Sécurité 7 h** : hairpin ×926, sondes locales sans XFF ×831 (828×200, cadence watchdog, SUPPOSÉ), web1 ×8, Free `92.184.113.138/.226` (famille CGNAT connue). **Rien d'inconnu avec 200 → pas d'alerte.** **Q58 : 3ᵉ census sans réapparition** (~34 h depuis la dernière vue) — mais l'entrée **reste ouverte** : le registre dit « sortie sur réponse user uniquement, aucune échéance dure » ; le raccourci « meurt au 3ᵉ census » contredit la doctrine (jamais d'auto-expiration), formulation MEMORY corrigée. L'alerte-200 reste couverte par le census standing §5.
8. **Environnement** : health 200/3,3 ms, RC=0, Up 27 h même boot, OOM 0, VRAM **22 218/21 148** (<23 000), shm 33G=51 %, GPU 2 108 MiB, 3 conteneurs, sondes OK. **Commit hôte 76,5 %** (305,8/399,8, marge **93,9 GB** — pression WSL nocturne entièrement résorbée, plus bas depuis le 30/10). G: 86 % sonde OK. nbaudit `ok:true` 03:10:50Z (vague 2 `Image/`). **Condensation RSM** : passe 00:24:50Z terminée (cloud-first) ; **`NonNominativeBaselineService` : 0 occurrence sur 6 h+ = arrêt confirmé** ; WARN ToolRegistry `roosync_dashboard/messages returned error` ×7 (21:47→02:21, une autre lane, périmètre RSM) + 1 SLOW 02:45. **Veille amont 8/8 inchangés**. Inbox : 1 non-lu lu et marqué (po-2028:CoursIA-2, ACK queue roo-extensions, machine-addressed — hors périmètre).

Aucun geste moteur. MTP : GO user, après le reset 08/11 23:45Z, annonce AVANT sur `global`. Cron : un seul job récurrent, prochain feu ~06:13Z.


## 06/11 06:13Z (cycle :43) — creux nocturne profond (hit 82,0 % sur 1,29 M req-cache, 3ᵉ zéro-préemption) ; ★ la « pilule toxique » s'est résolue seule ; Q58 qualifiée : zéro 200

Contexte : huitième cycle post-12→10, fenêtre 03:13:40→06:13:30Z (2 h 59), bornes exactes (snapshots horodatés 1793934820/1793945610). Plage locale 04:13-07:13 = creux le plus profond du pilote.

1. **Fenêtre** : **hit 82,0 %** (1,05 M/1,29 M), **préemptions +0 (85→85) = 3ᵉ fenêtre consécutive à zéro**, decode **4,3 t/s** (46 529 tok générés seulement), prefill calculé 21,5 t/s. **Trafic 140 req/h (3 h) / 131 req/h (90 min), corps <1K à 95-98 %** — les lanes haiku du pilote sont silencieuses au petit matin ; le hit sur si petit volume est bruité (premiers touchers du matin). **Aucun WEDGE même 1/2 depuis 17:35Z** (12,6 h), 3 794 sondes OK.
2. **★ RÉSOLUTION SPONTANÉE de la pilule toxique nbaudit** : à la passe **03:05:58Z**, le carnet `GenAI/Image/03-1-Multi-Model-Comparison.ipynb` a **RÉUSSI** — `[ 266.2s] verdict=CONCERNS cand=3 verifs=2/2 findings=3 valid=3 err=None`, dossier produit et livré (audited 158→161 sur les passes suivantes). La boucle horaire est **morte** : l'échec « 262 145 tokens = 1 de trop » était **non-déterministe à la frontière** (l'assemblage du prompt varie de quelques tokens par passe ; 2 échecs puis un succès). **Aucun nouveau 400 depuis 02:18Z.** Le durcissement proposé (skip-list too-large / cap ~240K) reste pertinent comme **prophylaxie** — des corps qui frôlent 262 144 peuvent échouer par hasard — mais il n'y a plus de boucle active : la proposition passe en priorité basse, plus en arbitrage urgent.
3. **État runner** : `ok:true` 06:05:44Z, 0 échec consécutif. Particuliarité à noter : passes 04:05/05:05/06:05 = **« 3 fresh ahead, 0 picked »** (les 3 candidats frais ne sont pas piqués — vraisemblablement PR-skippés ou l'unresolved `Vibe-Coding/docs/Roslyn-Code-Guardrails.ipynb`) — pas une panne (0 pick est un choix du runner), à revoir si ça persiste plusieurs passes.
4. **Q58 qualifiée par le scan complet** : les 13 occurrences de `fp=ccd500f719e4` dans le log courant sont **TOUTES des 401** — 7 du scanner ZOLTRAAK (`31.77.203.199`, 02-03/11, `/v1/models`) + 6 du hairpin du site (`90.65.170.144`, il y a 35-37 h, AsyncOpenAI 3.31 + curl). **Jamais un 200 — la clé n'a jamais été servie.** Le risque opérationnel est faible ; la question d'attribution reste au registre (sortie sur réponse user uniquement). Census 12 h propre (pas de réapparition depuis ~35 h).
5. **Nouvelle empreinte `fp=87716e486341`** : 11 req **toutes 401** vers 03:43Z (burst ponctuel, `/v1/models` + `/v1/chat/completions` + `/v1/responses`) — sondeur à clé invalide, **pas de 200 = pas d'alerte** au sens §5 ; consignée au census. À rattacher si le user reconnaît le motif.
6. **Census 12 h** : 2 835 lignes, 236 req/h ; 200×2 691 / 401×142 (clé morte nanoclaw `1f7f6080cb65` ×122 + la nouvelle ×11) / 400×2 (les deux connus nbaudit). Aucun trou >100 s sur 3 h.
7. **Sécurité 7 h** : hairpin ×521 (200), sondes locales sans XFF ×842 (840×200, cadence watchdog, SUPPOSÉ), web1 ×1. **Aucune IP inconnue avec 200 → pas d'alerte.**
8. **Environnement** : health 200/3,0 ms, RC=0, Up 30 h même boot, OOM 0, VRAM **22 237/21 148** (bande 0,71), shm 33G=51 %, GPU 2 108 MiB, 3 conteneurs. **Commit hôte 80,7 %** (322,6/399,8, marge 77,1 GB). G: 86 % sonde OK. **Condensation RSM** : passes normales (05:56Z cloud-first OK) ; **`NonNominativeBaselineService` a réessayé UNE fois à 06:06:11** (« non disponible ») — le « arrêt confirmé » du cycle précédent est à nuancer : intermittent, pas mort ; heartbeat concurrent myia-ai-01 06:06 (famille connue, périmètre RSM) ; WARN #4527 fill ×2, COLLATION/STALE-FILE/NUL-HEAD = familles connues déjà portées. **Veille amont 8/8 inchangés.** Inbox 0 non-lu.

Aucun geste moteur. MTP : GO user, après le reset 08/11 23:45Z, annonce AVANT sur `global`. Cron : un seul job récurrent, prochain feu ~09:13Z.


## 06/11 09:13Z (cycle :43) — remontée diurne (hit 90,4 %, corps 100K-1M en remontée) ; la série zéro-préemption s'arrête à 3 fenêtres (+1) ; inbox po-2028 répondue

Contexte : neuvième cycle post-12→10, fenêtre 06:13:30→09:13:16Z (3 h), bornes exactes (snapshots 1793945610/1793956396). Plage 07:13-10:13 locale = reprise matinale.

1. **Fenêtre** : **hit 90,4 %** (26,68 M/29,52 M), **préemptions +1 (85→86) = 0,3/h** — la série zéro-préemption s'arrête à **3 fenêtres consécutives**, mais 0,3/h reste la bande détendue du régime 10 slots. Decode 31,7 t/s (342 414 tok), prefill calculé 263,7 t/s. Trafic 194 req/h (3 h) / 205 req/h (90 min), corps 100K-1M **32,1 % (3 h) / 36,7 % (90 min)** — les sessions longues reprennent, effet 230k à re-mesurer au cycle de midi. **Aucun WEDGE depuis 17:35Z** (15,6 h), 3 820 sondes OK. 2 trous de 101-109 s (mineurs, aucune indispo).
2. **400** : aucun nouveau — les deux connus nbaudit (8,1 h / 6,9 h) ; la résolution spontanée du carnet se confirme. Census 12 h : 2 585 lignes, 215 req/h ; 200×2 441 / 401×142.
3. **Sécurité 7 h** : hairpin ×319, sondes locales sans XFF ×820 (819×200, SUPPOSÉ watchdog), Free `92.184.113.226` ×1 (famille connue). **Rien d'inconnu avec 200 → pas d'alerte.** Q58 toujours absente ; la nouvelle empreinte `87716e486341` ×11 n'a pas récidivé.
4. **nbaudit** : `ok:true` 09:05:55Z, 0 échec. **« 3 fresh ahead, 0 picked » persiste sur 6 passes** (#19451) — explication PR-skip vraisemblable (50 PRs CoursIA ouvertes, le runner saute tout carnet touché par une PR ouverte) mais mécanisme non confirmé carnet par carnet ; runner vert, pas d'urgence. Suivi : si ça persiste jusqu'à demain, lire le runner au source pour qualifier chaque candidat.
5. **Environnement** : health 200/3,2 ms, RC=0, Up 33 h même boot, OOM 0, VRAM **22 363/21 148** (<23 000), shm 51 %, GPU 2 88 MiB, 3 conteneurs. **Commit hôte 82,3 %** (329,1/399,8, marge 70,6 GB). G: 85 % sonde OK. **Condensation RSM** : 2 passes 08:11/08:12Z cloud-first ; **`NonNominativeBaselineService` de nouveau à 09:11:12Z** (2ᵉ essai depuis 06:06 — intermittent installé) ; WARN #4527 fill ×1, « Message not found » ×3 ids (famille connue) ; heartbeat concurrent 09:11 (RSM à porter).
6. **Coordination** : message `po2028-guard-v21-sync-20261106` (myia-po-2028:Maintenance, HIGH, adressé machine-only) — « ta branche kill-tier » ne nous concerne PAS : vérifié `git branch -a` + `git log --grep`, **aucune branche kill-tier dans ce dépôt**, aucun rollout Fleet-Canary-Agent ici. **Réponse rendue** (msg-20261106T091535) : destinataire réel = autre lane ai-01, pas d'abstention à observer de notre part ; original marqué lu de façon ciblée.
7. **Veille amont 8/8 inchangés.** ⚠️ **Compte gh re-dérivé vers `myia-ai-01`** (4ᵉ occurrence en 4 cycles) — re-switché jsboige AVANT la PR, gotcha confirmé actif.

Aucun geste moteur. MTP : GO user, après le reset 08/11 23:45Z, annonce AVANT sur `global`. Cron : un seul job récurrent, prochain feu ~12:13Z.


## 06/11 12:13Z (cycle :43) — ★ point de midi : la charge diurne est arrivée (451 req/h, préemptions 7,0/h, KV 76,3 %) ; énigme nbaudit résolue par le log du runner ; marge commit 86,2 %

Contexte : dixième cycle post-12→10, fenêtre 09:13:16→12:13:07Z (3 h), bornes exactes (snapshots 1793956396/1793967187). C'est le « point de midi » attendu par myia-open-webui (3ᵉ jour du motif de saturation diurne).

1. **Fenêtre** : **hit 87,8 %** (61,24 M/69,77 M), **préemptions +21 (86→107) = 7,0/h** — la pression KV est revenue avec la charge (trajectoire 0→0→0→0,3→**7,0**/h). Decode **76,1 t/s**, prefill calculé 791 t/s. **KV 76,3 %** à la mesure, file running 6 / waiting 0 / deferred 0. Trafic **451 req/h sur 3 h / 419 req/h sur 90 min** — le plus haut depuis le passage 12→10 ; corps 10-100K **44-46 %** (vague de requêtes moyennes), 100K-1M 31-32 %. **Ce n'est pas le genou 12-slots** (qui donnait 9→35 préemptions/h, hit 73,6 %, decode 34 t/s) : le régime tient, sous tension.
2. **★ Point de midi pour myia-open-webui : CONFIRMÉ par nos compteurs** — la saturation diurne est bien liée à la charge (KV 76,3 %, 7 préemptions/h), pas à une fuite ; leur conclusion « le levier recréer est mort » tient, et le correctif reste capacité/admission. **4 WEDGE `fail 1/2` en 1 h** (11:27→11:51Z, jamais 2/2) = signature de famine des gros prefills sous 451 req/h, comportement documenté, moteur sain (health 200/8,9 ms, RC=0, Up 36 h).
3. **★ Énigme « 3 fresh ahead, 0 picked » RÉSOLUE** : le log du runner l'explicite désormais — `1 open-PR skip [('science-diagrams.ipynb', [24482])]` sur #19451. Les « 0 picked » sont le **calcul normal** (2 fresh ahead − 1 PR-skip − 1 unresolved), **pas une panne** ; le suivi « lire le runner au source » du cycle précédent est clos sans action.
4. **400** : toujours seulement les deux connus (11,1 h / 9,9 h) — aucun nouveau. Census 12 h : 3 096 lignes, 258 req/h ; 200×2 953 / 401×141 / 400×2. 1 trou de 120 s.
5. **Sécurité 7 h** : hairpin ×1 286 (200), sondes locales sans XFF ×706 (toutes 200, SUPPOSÉ watchdog), Free `92.184.113.226` ×1, web1/web2 ×1 chacun. **Rien d'inconnu avec 200 → pas d'alerte.** Clés 12 h : MEDIUM 2 958, nanoclaw morte 122, `87716e486341` toujours 11 (aucune récidive), Q58 absente.
6. **⚠ Marge commit hôte 86,2 % (344,7/399,8 Go, marge 55,0 GB) — AU-DESSUS du seuil 85 %.** Pression WSL diurne + charge moteur ; **aucun travail lourd n'est lancé** (aucune passe prouveur armée, MTP après le 08/11) — signal seulement. G: 85 % sonde OK.
7. **Environnement** : VRAM **22 319/21 148** (<23 000), shm 33G=51 %, OOM 0, GPU 2 108 MiB, 3 conteneurs. nbaudit `ok:true` 12:06:13Z. **Veille amont 8/8 inchangés.** Inbox : réponse de po-2028:Maintenance (compréhension confirmée — la garde famine vit dans `jsboige/Maintenance`, leur DM visait `myia-ai-01:Maintenance`) lue et marquée ; thread clos.

Aucun geste moteur. **Watch ouvert** : si le hit recule sous ~80 % avec préemptions >10/h aux cycles suivants, c'est le genou de capacité à documenter (escalade = décision user, jamais auto). MTP : GO user, après le reset 08/11 23:45Z, annonce AVANT sur `global`. Cron : un seul job récurrent, prochain feu ~15:13Z.


## 06/11 15:13Z (cycle :43) — redescente du pic de midi (hit 86,4 %, préemptions 5,3/h) ; commit hôte 88,3 % en pente soutenue ; vague 2 nbaudit (Image/) armée depuis ~01:05Z avec sa propre pilule résolue ; tournée FLEET : PR #80 et #62 mergées

Contexte : onzième cycle post-12→10, fenêtre 12:13:07→15:14:49Z (3 h 01), bornes exactes (snapshots 1793967187/1793978087).

1. **Fenêtre** : **hit 86,4 %** (45,41 M/52,58 M), **préemptions +16 (107→123) = 5,3/h** — le pic de midi (7,0/h) redescend. Decode **68,8 t/s**, prefill calculé 657 t/s, **KV 66,4 %** à la capture (détente depuis 76,3 %), running 4 / waiting 0 / deferred 0. **Watch genou : PAS déclenché** (hit > 80 %, préemptions < 10/h — les deux conditions cumulées requises).
2. **3 nouveaux WEDGE `fail 1/2`** (12:27, 12:50, 13:48Z — toujours jamais 2/2) : famine de prefills sous charge diurne, moteur sain (200/7,2 ms, RC=0, **Up 39 h même boot**, OOM 0, VRAM 22 508/21 148 dans la bande documentée, shm 33G=51 %).
3. **⚠ Commit hôte 88,3 % (353,1/399,8 Go, marge 46,7 GB)** — 3ᵉ relevé consécutif en hausse (82,3 → 86,2 → 88,3 %), corrélé à la charge diurne (même famille que le WARN po-203 c83 à 89 % chez eux). Aucun travail lourd lancé ; **à re-vérifier AVANT la fenêtre MTP du 08/11** — si > 85 % persiste au moment de la fenêtre, la fenêtre se repousse (GO user ou pas). G: 85 % sonde OK.
4. **★ nbaudit vague 2 (Image/) ARMÉE depuis ~01:05Z** (fanion posé le 10/10 ; bascule pendant la fenêtre du cycle 03:13Z, entre les passes 00:05Z (Audio, 60 outside) et 01:05Z (1ᵉʳ pick Image)). **La « pilule Audio » du cycle 06:13Z était en fait CE carnet Image** : `GenAI/Image/03-Orchestration/03-1-Multi-Model-Comparison.ipynb` — 2 échecs à exactement **262 145 tokens** (169 s + 652 s de temps moteur), puis **RÉUSSI à 03:05:58Z** (verdict CONCERNS, dossier livré) = même signature non-déterministe à la frontière, même résolution spontanée. Runner `ok:true`, 0 échec consécutif. « 3 fresh ahead, 0 picked » = arithmétique PR-skip/unresolved confirmée (les 50 PRs CoursIA ouvertes couvrent les candidats). La prophylaxie skip-list/cap ~240K reste basse priorité.
5. **Zéro 400 sur 12 h** (les 2 connus sortis de fenêtre par rotation du log). Census : 3 107 lignes/12 h = **258 req/h**, 200×2 960 / 401×147 ; corps 100K-1M **30,5 %**, 10-100K 24,9 %. Clés : MEDIUM 2 960, nanoclaw morte 123, `87716e486341` inchangé à 11 (aucune récidive). **Sécurité 7 h : hairpin ×1 586, sondes locales ×647, web1/web2/poste Paris ×1 chacun — RIEN d'inconnu avec 200, Q58 absente** → pas d'alerte.
6. **Condensation : disjoncteur RÉARMÉ à 14:49:12Z (LLM success)** après les passes cloud-fallback 13:18/14:48Z — la condensation primaire a de nouveau réussi. NonNominative intermittente 14:16Z (connue) ; 2 erreurs tool `roosync_messages` (14:07/14:39Z) + dashboard au-dessus du seuil de remplissage ×2 = périmètre RSM, noté.
7. **Coordination** : po-2024 worker report #4517 (close avec preuves, roo-extensions) lu+marqué ciblé. **myia-open-webui a AFFINÉ le point de midi** : KV ~97 % à midi **SANS coût de latence** à Waiting 0 (tuteur 5,1 s) — le discriminant d'alerte est **Waiting/Deferred + débit gen, PAS le % KV** ; corrige nos futures lectures du motif diurne (un seuil KV ≥ 90 % sonnerait tous les midis sans souffrance user). po-2023 en WARN mémoire (commit 89 % chez EUX, vmmemWSL 57,7 Go — pas nous). **Tournée FLEET (mandat 06/11)** : PR **#80** (FLEET-WORKSPACE : sk-agent :8100 + télémétrie — relue contre nos connaissances, exacte) et PR **#62** (SK_AGENT_LOTS.md + paragraphe rotation 30/09 déjà dans main) **relues et MERGÉES à 15:20Z** — 2 PR dormantes ~1 mois sorties; vérifié post-merge : paragraphe CLAUDE.md unique (git a résolu l'ajout identique), fichier SK_AGENT_LOTS.md présent sur main.
8. **Veille amont 8/8 inchangés** (rien de neuf depuis nos réponses du 05/11). Compte gh vérifié jsboige avant les écritures.
9. **MTP : GO user, après reset 08/11 23:45Z** — annonce `global` (heure + durée) + DM claudish AVANT le geste, et contrôle de la marge commit à ce moment-là.

Aucun geste moteur. Cron : un seul job récurrent, prochain feu ~18:13Z.


## 06/11 18:13Z (cycle :43) — reflux continue (hit 84,7 %, préemptions 3,4/h) ; KV 98 % à la capture SANS file (discriminant open-webui appliqué) ; commit hôte 89,7 % = 4ᵉ hausse, précondition MTP menacée ; 2ᵉ empreinte locale 401-only

Contexte : douzième cycle post-12→10, fenêtre 15:14:49→18:13:22Z (2 h 58), bornes exactes (snapshots 1793978089/1793988802).

1. **Fenêtre** : **hit 84,7 %** (33,74 M/39,84 M), **préemptions +10 (123→133) = 3,4/h** (reflux confirmé : 7,0→5,3→3,4/h), decode 46,3 t/s, prefill calculé 570 t/s. **KV 98,05 % à la capture MAIS running 5 / waiting 0 / deferred 0 / kv_fetch 0** — le discriminant open-webui (Waiting/Deferred + débit gen, pas le % KV) dit : pas de souffrance user, le moteur traverse des contextes pleins. **Genou PAS déclenché** (hit > 80 % et préemptions < 10/h).
2. **4 nouveaux WEDGE `fail 1/2`** (16:02, 16:22, 16:44, 18:04Z — toujours jamais 2/2 ; 3 serrés dans l'heure 16:00 = le trafic du soir monte). Moteur sain : 200/4,2 ms, RC=0, **Up 42 h même boot**, OOM 0, VRAM 22 594/21 148 (bande documentée), shm 33G=51 %, GPU 2 56 MiB, 3 conteneurs.
3. **⚠ Commit hôte 89,7 % (358,6/399,8 Go, marge 41,1 GB) = 4ᵉ hausse consécutive** (82,3 → 86,2 → 88,3 → 89,7 %) — pente du soir installée, premier consommateur vmmemWSL (même famille que le WARN po-2023 à 89 %). Aucun travail lourd ici. **La précondition MTP (< 85 % au reset 08/11 23:45Z) est menacée** : si la pente ne reflue pas cette nuit, la fenêtre glisse (GO user ou pas — la marge commande). G: 85 % sonde OK.
4. **Nouvelle empreinte `fp=50829b227a2a` : 6 requêtes TOUTES 401** (salves locales 14:42Z ×4 et 16:47Z ×2, `/v1/models` ×5 + `/v1/chat/completions` ×1, sans XFF = poste local) — jamais servie, même classe que `87716e486341` (roté hors fenêtre) : sondeur local à clé invalide, consignée **sans alerte**. Deux empreintes inconnues locales en un jour = possiblement une lane testant avec une clé périmée — sans 200, pas d'escalade.
5. Census 12 h : 3 310 lignes = **276 req/h** ; 200×3 177 / 401×133 (= 123 nanoclaw + 6 nouvelle + 4 NONE, arithmétique exacte) ; **zéro 400**. Corps 100K-1M **35,6 %** (en hausse 30,5→35,6 % = sessions longues du soir). **Sécurité 7 h : hairpin ×999, sondes locales ×697, web1/poste Paris ×1 — rien d'inconnu avec 200, Q58 absente.**
6. nbaudit `ok:true` 18:06:51Z, vague 2 Image/ active, 0 échec consécutif. Condensation : **silence d'erreur depuis le reset du disjoncteur 14:49:12Z** ; NonNominative en salve 18:08Z (intermittente connue, périmètre RSM).
7. **⚠ gh re-dérivé `myia-ai-01` (5ᵉ fois)** — attrapé par le contrôle AVANT écriture cette fois (`gh api user` en tête de passe) ; re-switché jsboige avant la PR. Tournée FLEET : rien de notre cru dormant (PR #410 mergée dans le cycle ; #182/#161/#146/#144 restantes ouvertes = lanes po-2025/po-2023, pas à nous à merger). Veille amont 8/8 inchangés. Inbox 0 non-lu.
8. **MTP GO après reset 08/11 23:45Z** — annonce `global` + DM claudish AVANT, et **marge commit comme précondition** (voir point 3 : à 89,7 % ce soir, la fenêtre ne peut PAS se tenir sans reflux nocturne).

Aucun geste moteur. Cron : un seul job récurrent, prochain feu ~21:13Z.


## 07/11 13:33Z (cycle :43, reprise post-crash) — reboot PROPRE 12:31Z ; sidecar zéro trafic 14 h = les lanes locales sont mortes avec le crash ; G: re-pendu APRÈS un repaired gagné ; commit 64,1 %

Contexte : cycle de reprise demandé par le user (« Reprends et réarme ton cron stp après un crash et un reboot »). Fenêtre couverte 18:13:22Z 06/11 → 13:33Z 07/11 (19 h 20) ; snapshot frais 1794058379 — le process actuel a booté 12:33:55Z, les compteurs du boot précédent sont morts avec lui, les métriques « depuis boot » portent sur 59 min.

1. **Crash + reboot qualifiés** : le « crash » = la mort des sessions Claude locales ~21-22Z le 06/11 (le feu cron 21:13Z n'a jamais tourné ; **le sidecar claudish local enregistre ZÉRO requête de 22:00Z à 12:00Z** = toutes les lanes locales étaient mortes ; histogramme claudish_traffic : pic 515 req 16-18Z → 90 → 13 → 0). L'hôte a redémarré PROPREMENT à 12:31:10Z (aucun Event 41/6008 neuf, le dernier date du 03/11) ; la stack s'est auto-relevée : moteur StartedAt 12:33:55Z RC=0, health 200/3,8 ms, 3 conteneurs, **purge shm-orphan (PR #318) jouée au boot** (no-op — tmpfs propre après reboot), shm 33G/63G = 51 %, VRAM 21 839/20 990 (bande 0,71), GPU 2 libre (45 MiB).
2. **Trafic** : moteur 874 req/19,4 h = **45 req/h** (vs 276/h hier soir — reflux du soir + week-end + lanes mortes) ; reprise post-reboot (53 req sidecar 12:00-13:40Z, dernière 13:35Z). **Depuis boot (59 min) : hit 86,8 %** (12,03 M/13,86 M tokens), **0 préemption**, gen 110,6 K tok (31 t/s agg), KV 88,5 %, file 7 running/0 waiting/2 deferred — pression modérée sans souffrance mesurée (discriminant appliqué).
3. **WEDGE** : 9 fail-1/2 le soir du 06/11 (18:28→20:11Z, jamais 2/2, trafic du soir), nuit silencieuse, 1 fail-1/2 post-boot 13:28Z (warm-up). Aucun restart watchdog, OOM 0 (5 000 lignes lues, instrument vivant).
4. **⚠ G: DriveFS — repaired gagné puis re-pendu** : le watchdog a joué **la séquence de fermeture exacte de #4508 dans le log ai-01** (relaunch-issued 12:31:41Z — DriveFS pas lancé au boot → write-pending 12:36:12Z, écriture refusée 45 s → **repaired write-verified 12:48:26Z**). Puis **re-pendu mesuré** : écritures profondes bloquées à 13:31/13:38/13:50Z en **deux canaux** (bash/MSYS + job PowerShell « WRITE HANG >20s »), write non-interruptible (les timeout ne terminent pas l'écriture), même répertoire parent que la sentinelle — **repair non durable ce cycle** (flapping post-reboot). Séquence + donnée transmises à po-2024 (DM reply-ai01-vllm-4508-20261107). RSM répond par ailleurs (voie PG vivante).
5. **Sécurité** : 200×838 **toutes sur la clé MEDIUM** (fp `be312daf7c1c` = auth_prefix MEDIUM connu) ; 401×36 = 35 nanoclaw morte (`1f7f6080cb65`) + 1 NONE ; **zéro 400** (signature #431 absente) ; IP externes avec 200 toutes deux connues (90.65.170.144 ×402 box Drôme/flotte Bun-CC ; 82.66.89.184 ×3 poste Paris user, Q13) ; Q58 absente, `50829b227a2a` sans récidive. Corps 100K-1M 48,1 %.
6. **Commit hôte 64,1 % post-reboot** (245,8/383,8 Go, marge 137,9 GB) — la pente des 4 hausses (82→90 %) est EFFACÉE par le reboot. **Précondition MTP (<85 % au reset 08/11 23:45Z) PASSANTE à ce relevé** — à re-vérifier avant la fenêtre.
7. nbaudit `ok:true` 13:05:49Z (la tâche horaire a survécu au reboot), vague 2 Image/ active, 0 échec consécutif. Condensation : répond (append 13:31Z + condensation détachée finie 13:03Z) ; un « cloud fallback succeeded » isolé 13:31:47Z post-reboot (nominal en redémarrage, périmètre RSM).
8. Veille amont **8/8 inchangés** (63551, 58813, 58807, 59040, 53414, 60229-mergée, 62615-close, 53180) ; PR jsboige/vllm ouvertes = autres lanes. **gh re-dérivé myia-ai-01 (6ᵉ fois) — attrapé AVANT écriture**, re-switché. Inbox : DM CoursIA #14238 (dispatch machine-level, porté par d'autres workspaces — ignoré) ; worker report po-2024 #4508 lu et **répondu avec l'observation ai-01**.
9. **Cron `afdf4439` A SURVÉCU au crash** (session reprise, non nouvelle) : un seul job récurrent 3 h à :43, prochain feu ~15:13Z — **rien recréé** (un doublon serait un split-brain).

Aucun geste moteur. MTP : GO user pour 08/11 23:45Z, annonce `global` + DM AVANT, marge commit re-vérifiée avant = précondition dure.


## 07/11 15:14Z (cycle :43) — hit 72,5 % = facture du reboot (0 préemption, genou PAS déclenché) ; ★ 12×400 « error parsing the body » po-2028 (NON-#431) ; ★ cause de l'indispo MESURÉE par Maintenance (commit 99,8 %, Docker mort 21:00Z→12:31Z) — correction du cycle 13:33Z

1. Fenêtre 1 h 41 (13:32:59→15:14:07Z, snapshots 1794058379/1794064447) : **hit 72,5 %** (9,33 M/12,87 M) — sous 80 % MAIS **0 préemption**, file 7/4 (1 capacity + 3 deferred), prefill calculé 579 t/s, gen 20,9 t/s = les sessions re-paient leurs contextes après le wipe du reboot. **Genou PAS déclenché** (critère cumulatif hit<80 % ET préemptions>10/h non rempli).
2. Moteur sain : 200/7,9 ms, RC=0, même boot (12:33:55Z), OOM 0 (5 000 lignes), VRAM 22 110/21 256 (bande), shm 51 %, GPU 2 libre. 5 WEDGE fail-1/2 (13:28→14:57Z, jamais 2/2 ; celui de 14:47:54 avec compteurs −1/−1 = glitch lecture /metrics isolé). 3 825 sondes OK.
3. **★ Correction du cycle 13:33Z — la cause de l'indispo est MESURÉE (Maintenance #294)** : mur de commit hôte à **99,8 % à 20:57Z le 06/11** (13 `lean.exe` Windows CoursIA × 5,7 Go + VM WSL 167 Go) → moteur Docker injoignable 21:00:46Z, jamais rétabli seul → **vLLM :5002, Qdrant, PG 5433 et mcp-proxy coupés ~15 h 30** jusqu'au reboot user 12:31Z (propre, comme mesuré). Le « sidecar zéro trafic 14 h » du cycle précédent = le Docker mort — l'attribution « sessions locales mortes avec le crash » était SUPPOSÉE, remplacée par le mesuré. Gardes posées par Maintenance : plafond 40 Go/instance `lake.exe` (Job Object) + garde Docker v1.6 (kill+relance après 2 passes DOWN).
4. **★ 12×400 « There was an error parsing the body »** — 13:51Z (po-2023 ×1) + 14:36→14:54Z (po-2028 ×11, dont 6 en 9 s = retry-storm), corps 114-802 K, UA Bun/Claude Code, texte pur, clé MEDIUM, hairpin 90.65.170.144. **NON-#431** (aucun « maximum context length ») : JSON invalide/tronqué **à l'arrivée**. 88 corps 100K-1M passent dans la même fenêtre → pas une limite de taille. **Corrélat : rechute réseau flotte l'après-midi** (po-2025 gelée entre 13:58Z et 14:20Z — NIC morte, « Connection error » généralisées 14:28-14:36Z) → hypothèse renforcée de corps tronqués en transit sur lien dégradé, sans mécanisme affirmé. DM `dm-vllm-400-parse-20261107` envoyé à po-2025:claudish pour corrélation hub-side (sera lu au retour de la machine).
5. **Store RooSync ai-01 dégradé (périmètre roo-extensions)** : sonde Maintenance 14:54Z = `dashbds: TWIN` (**workspace-vllm (1).md**), `messages: FORK`, PG BLIND (instrument, pas une mesure). S'ajoute au flap G: (relaunch n°2 14:58:33Z, write-pending 15:06:21Z — écritures profondes toujours refusées après 2 réparations) et au breaker PG ouvert 15:14Z (inbox read fail-closed puis servi stale 15,3 s). Le twin du dashboard = geste `merge` au propriétaire (roo-extensions) ; consigné ici pour la trace.
6. Trafic : 126 req/h (reprise post-reboot), 200×189 toutes MEDIUM (`be312daf7c1c`), 401×13 nanoclaw morte, corps 100K-1M 41 %, xff 200 = 90.65.170.144 seul. **Commit hôte 66,6 %** (marge 128,1 GB) — précondition MTP (demain 08/11 23:45Z) passante à ce relevé.
7. nbaudit `ok:true` 15:06:01Z (vague Image/). Condensation ai-01 : répond ; les [ERROR] condensation du global 14:07-14:36Z = po-2028/po-2024 pendant la rechute réseau, [REPAIRED] 15:01-15:14Z. Veille amont **8/8 inchangés**, gh compte jsboige (pas de dérive), inbox 0 non-lu (le DM CoursIA #14238 reste porté par d'autres workspaces).

Aucun geste moteur. Cron `afdf4439` unique (3 h à :43), prochain feu ~18:13Z.


## 07/11 18:13Z (cycle :43) — hit 83,2 % (facture du reboot absorbée) ; ★ bornes conteneurs posées DANS le compose (PR #414, Maintenance#303 priorité 1), application fusionnée à la fenêtre MTP 08/11 23:45Z

1. Fenêtre 2 h 59 (15:14:07→18:13:24Z, snapshots 1794064447/1794075204) : **hit 83,2 %** (27,11 M/32,60 M) — remontée confirmée 72,5 % → 83 % : la facture du re-prefill post-reboot est absorbée, le tier RAM refait le travail (host = 52 % du cache servi de la fenêtre). **Préemptions 2,0 inchangées** (pas de genou : critère cumulatif hit<80 % ET >10/h non rempli). KV 20,5 %, file 1/0/0 — soirée détendue.
2. Moteur sain : 200/4,9 ms, RC=0, même boot (12:33:55Z), OOM 0 (5 000 lignes), VRAM 22 573/21 796 (bande @0.71, <23 000), shm 33G = 51 % (plancher légitime), GPU 2 libre. 1 WEDGE fail-1/2 nouveau (16:45:46Z, jamais 2/2), 3 854 sondes OK.
3. **★ Bornes conteneurs — Maintenance#303 « priorité 1 : vllm ai-01 »** : `docker stats` mesurait le moteur à **37,98 GiB / 208 PIDs sans aucun plafond** (le cap 48g du 08/09 était un `docker update`, mort au recreate du 04/11 — régression documentée par Maintenance, même pattern « organe sans limite » que le crash du 06/11). **PR #414 (merged)** : `mem_limit`+`memswap_limit`+`pids_limit` dans le compose pour les 3 services — moteur 48g/48g/512 (+26 % du mesuré), watchdog 256m/128 pids, wedge-telemetry 128m/64 pids. Validé `docker compose config` (3×3 rendues). **Pas appliqué ce soir : le recreate est fusionné dans la fenêtre MTP déjà GOée du 08/11 23:45Z** (une coupure au lieu de deux) ; `[CLAIMED]` posté sur #303, `[DONE]` viendra avec re-mesure Maintenance après la fenêtre.
4. Census (3 h) : 116 req, 109×200 **toutes MEDIUM** (fp `db2738ab1328`, match vérifié contre `.env`), 7×401 nanoclaw morte, **400s = 0** — la série des 12×400 « error parsing the body » de 14:36-14:54Z **ne s'est pas reproduite** ; corrélation hub toujours en attente côté claudish (po-2025 rebooté 15:15Z, DM non lu). xff 200 unique = hairpin 90.65.170.144 (connu). Piège d'instrument noté : le census marque `be312daf7c1c` « UNKNOWN » parce que KNOWN200 compare des empreintes de VALEUR contre une empreinte d'AUTH_PREFIX — faux positif, corrigé par la vérif `.env`.
5. nbaudit `ok:true` 18:06Z — **vague 2 Image/ ARMÉE** (subpath `19451:Image/`, fanion du 10/10 exécuté : Audio/ n'avait plus de livrables en attente). Condensation RSM nominale (complétée 17:13/17:34Z, fallbacks cloud #2719 isolés = gracieux). WARN RSM nouveaux = FORK messages (`Message not found: ai01-queue-20261107b-*` ×2/machine 18:13-18:14Z + `ai01-maint-20261107-pr261-lgtm`) — périmètre roo-extensions, symptôme du store connu.
6. **Dashboard** : TWIN `workspace-vllm (1).md` RÉPARÉ par po-2028:roo-extensions (merge 15:22Z, 483∪15→485 msg, réserve honnête : 470 messages repris sans tombstones → risque de résurrection #3782) ; Qdrant revenu (po-2023 c88 VERT, baselines dégels, pipeline d'indexation réanimé 0,22→11 req/min) ; PG du store revenu aussi.
7. G: OK, commit hôte **65,2 %** (marge 133,7 GB) — précondition MTP (<85 %) passante à ce relevé. Veille amont **8/8 inchangés** (derniers mouvements = nos réponses du 05/11). Inbox 0 non-lu. gh : dérive 6ᵉ fois contrôlée avant chaque écriture (switch + `gh api user`).

Plan fenêtre 08/11 23:45Z (annonce `global` + DM claudish AVANT) : (a) bornes compose #414, (b) swap image `vllm-openai-v0320-s58813:v1` + config MTP, mesure acceptance, retour prod selon verdict. Un seul down/up.

Aucun geste moteur ce cycle. Cron re-armé 3 h à :43.


## 07/11 21:13Z (cycle :43) — hit 86,6 % sous régime du soir (213 req/h) ; préemptions 2→7 (~1,7/h, genou PAS déclenché) ; KV 84 % file 4/1

1. Fenêtre 3 h (18:13:24→21:13:15Z, snapshots 1794075204/1794085995) : **hit 86,6 %** (46,94 M/54,21 M) — le trafic du soir monte (+66 % de queries vs cycle précédent, 213 req/h census, corps 100K-1M à 52,7 %) et l'amortissement tient (host = 69 % du cache servi de la fenêtre). **Préemptions 2,0→7,0** (≈1,7/h, première montée depuis le boot) — **genou PAS déclenché** (critère : hit<80 % ET >10/h cumulées ; hit à 86,6 %). **KV 84,1 % avec file 4/1** : régime diurne/soirée connu, le discriminant reste Waiting/Deferred + débit gen, pas le % KV. À resurveiller au cycle de nuit : une trajectoire préemptions qui reprend (>5/h soutenus) avec hit qui glisse sous 80 % = signal d'escalade.
2. Moteur sain : 200/3,4 ms, RC=0, même boot (12:33:55Z), OOM 0 (5 000 lignes), VRAM 22 578/21 796 (bande @0.71), shm 33G = 51 % (plancher), GPU 2 libre. 2 WEDGE fail-1/2 nouveaux (18:57:32, 20:17:19, jamais 2/2), 3 863 sondes OK.
3. Census (3 h) : 640 req, 608×200 **toutes MEDIUM** (`be312daf7c1c`, identité vérifiée au cycle précédent), **400s = 0 — 3ᵉ cycle d'affilée sans 400**, la série des 12×400 du matin reste isolée (corrélation claudish en attente, DM toujours non lu po-2025). 401×31 nanoclaw + ×1 web2 (clés mortes connues). xff 200 : hairpin 90.65.170.144 (x356) + web1 37.187.180.135 (x2, connu).
4. nbaudit `ok:true` 21:05Z (vague Image/). Condensation nominale (complétée 19:02Z, fallbacks cloud #2719 isolés). WARN RSM = FORK messages continu (`c2785-q-po2023`, `ai01-c2785-vibe-contract-25127`, `ai01-c2785-14238-conditions` 20:33→20:53Z) + « dashboard above fill warning level » + heartbeat concurrent — symptômes du store dégradé, périmètre roo-extensions.
5. G: OK, **commit hôte 66,6 %** (marge 128,2 GB) — **précondition MTP (<85 %) passante** à J-1 de la fenêtre 08/11 23:45Z. Veille amont **8/8 inchangés** (aucun updated_at bougé depuis 18:13Z). Inbox 0 non-lu. gh contrôlé (switch + `gh api user` avant la passe).
6. Bornes conteneurs (#303) : posées dans le compose (PR #414), application toujours planifiée à la fenêtre MTP demain — rien de nouveau côté Maintenance (ACK reçu, pas de re-mesure demandée avant la fenêtre).

Aucun geste moteur. Cron re-armé 3 h à :43.


## 08/11 00:13Z (cycle :43, nuit) — régime pilote nocturne absorbé (hit 85,8 % à 243 req/h) ; trajectoire préemptions 0,7→1,7→2,7/h (genou PAS déclenché) ; ★ ASK clé #25014 résolu par DM (le serveur n'avait PAS tourné de clé)

1. Fenêtre 3 h (21:13:15→00:13:20Z, snapshots 1794085995/1794096800) : **hit 85,8 %** (54,55 M/63,58 M) au régime le plus chargé du boot (63,6 M queries/3 h, census **243 req/h**, corps 100K-1M 54,9 %) — l'amortissement tient, le tier RAM sert 77 % du cache de la fenêtre (host 41,8 M). **Préemptions 7→15** : trajectoire 0,7→1,7→2,7/h — **3 points réguliers, la pente est réelle mais le genou n'est PAS déclenché** (hit 85,8 % > 80 %, taux < 10/h ; KV 86,9 %, file 4/1). Lecture : c'est le régime pilote haiku attendu — admission en échange de recompute (pattern appris), la file est une capacité légitime tant que le timeout client tient (mandat 05/11). **Escalade si** : hit glisse sous 80 % ET préemptions >10/h — aucun des deux atteint.
2. Moteur sain : 200/5,8 ms, RC=0, même boot (12:33:55Z), OOM 0, VRAM 22 460/21 796 (bande), shm 51 % (plancher), **zéro WEDGE nouveau depuis 20:17:19Z**, 3 871 sondes OK.
3. **★ ASK #25014 (CoursIA po-2023 + NanoClaw relay) — 401 sur :5002 « clé serveur changée ? »** : tranché par la mesure — **le moteur n'a PAS tourné de clé** (StartedAt figé 12:33:55Z, zéro restart entre leur run réussi 18:19→20:07Z et leur 401 de 00:15Z ; la clé `db2738ab1328` sert 690×200/3 h). Cause probable : re-provisionnement du worktree ~23:xxZ depuis un master.env po-2023 antérieur à la rotation du 30/09. **Geste : DM `dm-vllm-key-25014-20261108`** (clé en attachement, destruct 2h, canal établi rotation 30/09) + empreinte pour auto-vérif + replies aux 2 ASK + scratch purgé. Leurs probes 401 absents du log moteur (seuls poller nanoclaw + 2 sans-clé) — l'empreinte du DM leur permet de trancher sans nous re-pinguer. La ligne status machine « 401 persistants ≥23/10 » signalée obsolète pour ce cas à roo-extensions.
4. Census : 730 req/3 h, 690×200 toutes MEDIUM, **400s = 0 (4ᵉ cycle d'affilée)**, 401 toutes clés mortes connues (nanoclaw 31, 50829b227a2a /v1/models 3, b72157f4bb61 1, NONE 5), xff = hairpin seul. Sécurité propre, aucune IP inconnue.
5. nbaudit ok 00:05Z (Image/). Condensation nominale (complétée 22:04Z). **Store : `workspace-vllm (1).md` RÉAPPARU « AHEAD of PG »** (reconcile 00:09:56Z) malgré le merge po-2028 de 15:22Z — la réserve de résurrection #3782 qu'ils avaient annoncée se matérialise probablement ; périmètre roo-extensions, consigné ici pour la trace.
6. G: OK. **Commit hôte 65,6 % (marge 131,9 GB) — précondition MTP (<85 %) PASSANTE à J-0** de la fenêtre 23:45Z (bornes #414 + image MTP en un recreate ; annonce global + DM claudish avant le geste). Veille amont 8/8 inchangés. gh contrôlé.

Aucun geste moteur. Cron re-armé 3 h à :43.


## 08/11 03:13Z (cycle :43, nuit) — ★ le tier **device** cesse de contribuer (+16,8 K contre +11,3 M) et le hit passe sous 80 % pour la 1ʳᵉ fois (74,2 %) ; genou PAS déclenché (préemptions 3,0/h) ; #25014 et #65 soldées

1. Fenêtre 3 h (00:13:20→03:13:10Z, snapshots 1794096800/1794107590) : **hit 74,19 %** (32,94 M/44,40 M) — **première fenêtre sous le seuil 80 %** de la journée (83,2 → 86,6 → 85,8 → **74,2**). Charge en baisse (census **198 req/h**, 596 req, corps 100K-1M 50,0 %), donc le recul n'est **pas** un effet de charge. Recompute effectif : **11,46 M tokens** contre 9,03 M la fenêtre précédente (moins de trafic, plus de calcul).
2. **★ Mécanisme mesuré, et c'est le fait du cycle : le tier `device` s'est effondré.** Tokens servis par tier sur la fenêtre : **device +16 800 (0,05 %)**, host +32 255 168 (97,92 %), disk +668 416 (2,03 %). La fenêtre précédente, device servait **+11,3 M, soit 20,7 % des hits**. Le compteur device n'est pas mort (il a bougé) : le **cache de préfixes HBM ne retient plus rien**. Lecture cohérente avec le reste : `kv_cache_usage_perc` oscille **87,8 / 92,4 / 95,2 %** sur 3 relevés à 20 s (un pic à 100 % au premier), file 5 running / 2-4 waiting (2 capacity + 2 deferred) — le pool KV GPU est tenu par les requêtes **en vol** (corps moyens 74,4 K tok/req), donc le KV d'une requête finie part **immédiatement** en host (`GPU_to_CPU` 465,8 GB cumulés) au lieu de rester en cache. **Conséquence** : tout l'amortissement retombe sur le tier RAM, et l'empreinte totale de cache se réduit d'autant. *Chaîne causale = SUPPOSE (les mesures, elles, sont VÉRIFIÉES) ; elle se confirme ou se réfute au cycle suivant.*
3. **Genou NON déclenché** : préemptions 15→24 = **9 sur 3 h = 3,0/h**, très en dessous de la branche >10/h du critère conjonctif. Le hit a franchi sa branche, les préemptions non → **aucune escalade, aucun geste**. Le tier RAM travaille énormément (`load_bytes` **2,72 TB** cumulés depuis le boot, `store_bytes` 465,8 GB, chunk_hits primaire 128 762 vs fs 1 409 = 1,1 %). ⚠ **Ne pas poser de question de capacité sur une seule fenêtre** : la discipline « deux points ne font pas une pente » s'applique ; si le cycle de 06:13Z confirme, la question (tier RAM 32→40 GiB, qui resterait **sous** la ligne d'alerte `/dev/shm` 45 G) ira au registre.
4. Moteur sain : 200/4,2 ms, RC=0, **même boot** (12:33:55Z, 15 h), OOM 0, VRAM 22 460/21 796 (bande 0,71), `/dev/shm` 33G/63G = **51 %** (plancher, zéro orphelin), 3 conteneurs Up. **7 WEDGE fail 1/2** depuis 00:13 (00:55:40, 01:08:52, 01:19:41, 01:24:52, 02:36:29, 02:46:37, 03:09:42), **jamais 2/2** = famine de prefill documentée sous corps longs, pas une panne. Cohérent avec le constat OWUI de 00:12:13Z (gen 0,8-1,2 tok/s, 4ᵉ épisode, **le premier hors créneau diurne**).
5. Census : 596 req/3 h, 565×200 toutes MEDIUM, **400s = 0 (5ᵉ cycle d'affilée)**, 401 = 31 toutes clé morte nanoclaw. xff : hairpin 267 + `82.66.89.184` ×1 (IP parisienne user, connue). Aucune IP inconnue avec 200. nbaudit ok 03:06:10Z (0 échec, `Image/`). G: 88 % (481 G libres), sonde d'écriture OK. **Commit hôte 67,7 %** (marge 123,9 GB) — précondition MTP (<85 %) **PASSANTE à J-0** de la fenêtre 23:45Z.
6. **★ #25014 CLOSED** : ACK de `myia-po-2023:CoursIA` reçu — empreinte **`db2738ab1328` MATCH** côté consommateur (`SymbolicAI/Argument_Analysis/.env`), **re-exec lancée détachée**, pas de repli de modèle. Le diagnostic serveur est confirmé par le client. **Réserve transmise** : leur `GenAI/.env` de worktree porte encore `89ed6fb10850` (clé morte sur `:5002`) — inoffensif tant que `AA_DIR/.env` gagne (`override=False`), trappe pour tout autre lecteur ; geste chez eux, je ne touche pas au `.env` d'un autre workspace.
7. **★ #65 FERMÉE avec preuves** (relance Hermes ai-01 : « qui peut prendre : lane vllm »). Les **deux** étapes sont livrées depuis le 20-24/10 et l'issue n'avait **jamais** été mise à jour — trou de suivi de notre côté, pas un travail manquant : tier RAM dimensionné par la mesure (règle tier ≥ 1,5× KV GPU, aujourd'hui 32 GiB = 2,3×), tier SSD livré 20/10 (survie au restart prouvée, replay disque 1,41 s vs ~11 s froid), borne + pruneur 24/10 (PR #142, 3 bugs de layout trouvés avant armement), dégradation ENOSPC testée sous moteur vivant (miss propre, 0 erreur), correctif de course PR #176. **Correction portée à leur relance** : Q43 a été **exécutée le 28/10 18:20Z**, il n'y a rien à solder au recreate de ce soir.
8. Veille amont 7/7 inchangée (aucun `updated_at` ne bouge depuis le 05/11 ; `#62615` reste fermée sans merge → l'overlay `tierpin` reste). Condensation : **disjoncteur ouvert 02:13:56Z** (primaire refusé, échéance de passe atteinte) puis **repli cloud réussi 02:15:41Z** — dégradation gracieuse nominale, pas un incident. les 2 ERROR `Invalid args for roosync_dashboard` (01:36, 03:10) sont des **appels malformés d'autres lanes** (schéma : `action`/`type` manquants), périmètre RSM.

Aucun geste moteur. Cron re-armé 3 h à :43.


## 08/11 06:13Z (cycle :43, nuit) — l'effondrement du tier device ÉTAIT UN ÉPISODE : hit remonté à 84,9 %, device de retour (16,2 % des hits) ; le 3ᵉ point réfute la « pente » — aucun geste, aucune question posée = la bonne décision ; nbaudit en échec ×2 = seau REST GitHub drainé par la flotte (auto-rétablissement attendu)

1. Fenêtre 3 h (03:13:18→06:13:18Z, snapshots 1794107590/1794118398) : **hit 84,90 %** (51,14 M/60,23 M) — remontée depuis 74,2 %. **Le tier `device` EST REVENU** : **+8,29 M tokens (16,2 % des hits)** contre +16,8 K (0,05 %) la fenêtre précédente ; host 82,2 % (+42,02 M), disk 1,6 % (+0,83 M). Le KV est retombé à **51,2 %** (3 running / 0 waiting). **Lecture rétroactive confirmée** : l'effondrement device était **un épisode lié à la fenêtre de saturation** (KV 88-100 % par les requêtes en vol de 00:13→03:13), pas une dégradation durable — **le 3ᵉ point réfute la « pente »**. La discipline « deux points ne font pas une pente » et l'abstention de question de capacité étaient le bon appel : **aucune question posée, aucun geste, et il n'y en a plus à poser** — le registre reste à Q58 seule.
2. **Préemptions 24→28 = 4 sur 3 h = 1,33/h** (en baisse depuis 3,0/h). Le genou reste non déclenché sur les deux branches. Moteur sain : 200/8,9 ms, RC=0, **même boot** (12:33:55Z, 18 h), OOM 0, VRAM 22 460/21 796 (identiques au cycle précédent), `/dev/shm` 33G/63G = 51 %, 3 conteneurs Up. **2 WEDGE fail 1/2 nouveaux** (03:55:05, 05:24:43), jamais 2/2 — famine de prefill documentée sous corps longs (57,7 % du census entre 100K et 1M).
3. **★ nbaudit EN ÉCHEC ×2 (05:05Z, 06:05Z) — cause externe, pas un bug du runner** : `gh: API rate limit exceeded for user ID 3159389` sur **REST**. Toutes les lectures checklist ont échoué, 0 dossier produit, 13 records non délivrés (5 GameTheory + 8 GenAI, tous « superseded by bot » aux passages précédents — l'impact consommateur est faible). **État du seau mesuré à 06:14Z depuis cette session : core 121/5 000 utilisés, 4 879 restants, fenêtre ouverte ~06:06Z** — c'est-à-dire que les deux fenêtres GitHub successives (celles de 05:05 et 06:05) ont été **drainées par la flotte**, et que la fenêtre courante s'est ouverte **une minute après** le passage raté de 06:05Z. **Auto-rétablissement attendu au passage de 07:05Z** (le runner réessaie toutes les heures par conception) ; **à vérifier au cycle suivant** — 3 échecs consécutifs d'ici là = escalade coordination, pas seulement une note. ⚠ **Fait de spec** : la §2bis affirme « REST est par token et reste libre » — **falsifié cette nuit** : le seau REST (5 000/h **par utilisateur**, partagé par toutes les lanes au même titre que GraphQL) est désormais **aussi disputé**. Le fallback REST de nos propres écritures de cycle (PR/merge) est donc exposé au même mur ; constat consigné, pas de changement de spec sur une seule occurrence.
4. Census : 679 req/3 h = **226 req/h**, 647×200 toutes MEDIUM, **400s = 0 (6ᵉ cycle d'affilée)**, 401 = 30 nanoclaw + 2 sans clé. xff : hairpin 386 + web2 `51.75.200.22` ×2 (connue). Aucune IP inconnue avec 200.
5. G: 86 % (549 G libres), sonde OK. **Commit hôte 69,2 %** (marge 118,1 GB) — **précondition MTP (<85 %) PASSANTE à ~17 h de la fenêtre 23:45Z** (bornes #414 + image MTP en un recreate, annonce `global` + DM claudish avant le geste).
6. Veille amont **7/7 inchangée** (aucun `updated_at` ne bouge depuis le 05/11 ; `#62615` fermée sans merge → l'overlay `tierpin` reste en place). Condensation nominale (repli cloud réussi 05:37:44Z, `Detached condensation finished`). WARN RSM du cycle = périmètre roo-extensions (`workspace-qdrant.md` mirror repair held, NonNominative, heartbeat 0s = nous-mêmes). Inbox 0.

Aucun geste moteur. Cron re-armé 3 h à :43.


## 08/11 09:13Z (cycle :43) — nbaudit 5 échecs d'affilée = collision STRUCTURELLE du tirage :05Z avec la bascule du seau REST → tâche décalée :12Z (correctif appliqué ce cycle) ; hit 96,0 % sous la montée du matin, préemptions 0,67/h

1. Fenêtre 3 h (06:13:18→09:13:31Z, snapshots 1794118398/1794129214) : **hit 96,01 %** (87,55 M/91,19 M). **Le device domine de nouveau** : +60,41 M tokens = 69 % des hits (host +26,00 M = 29,7 %, disk +1,14 M = 1,3 %). **Traffic en montée du matin : 91,19 M queries/3 h = +51 % vs la fenêtre précédente** (60,23 M) — le cache absorbe. Préemptions 28→30 = **0,67/h** (3ᵉ baisse consécutive : 3,0→1,33→0,67), genou non déclenché sur aucune branche. Moteur sain : 200/3,2 ms, même boot (12:33:55Z, 21 h), OOM 0, VRAM 22 463/21 796 (bande inchangée), `/dev/shm` 33G = 51 %, gauge KV 0,92 à l'instant du snapshot. **Zéro WEDGE nouveau depuis 05:24Z** (les 8 fail-1/2 du tail sont tous antérieurs à 06:13Z).
2. **★ nbaudit 5 ÉCHECS consécutifs (05:05→09:05Z), tous `gh: API rate limit exceeded for user ID 3159389` sur REST — la règle d'escalade (≥3) est déclenchée, et la cause mesurée est une COLLISION STRUCTURELLE DE MINUTE, pas une panne du runner** : le seau REST (5 000/h par utilisateur, partagé flotte) **bascule vers :06-:08Z**, la flotte l'a vidé en fin de fenêtre, et le tirage à :05Z tombe ~2 min AVANT la bascule. Preuve croisée : à 09:05:31Z toutes les lectures échouent ; à 09:14Z depuis cette session le seau est **neuf** (core 70/5 000, fenêtre ouverte 09:07:35Z). 13 records non délivrés ce cycle-là, tous déjà superseded par le bot — impact consommateur nul.
3. **Correctif APPLIQUÉ ce cycle : tâche `nbaudit-hourly` re-enregistrée :05→:12 local (= :12Z)** — premier passage 10:12Z, vérifiable au cycle 12:13Z (deux passages 10:12+11:12 seront alors observables). Chemin : le script du dépôt `register_hourly.ps1 -Remove` + `-Apply -Start 00:12` (dry-run natif affiché AVANT le geste). **Échec intermédiaire instructif** : `Set-ScheduledTask` avec un trigger `New-ScheduledTaskTrigger` refuse `Duration:P99999999DT23H59M59S` (« XML hors limites ») — la tâche est restée intacte (échec propre avant écriture) ; la forme XML brut **sans élément `Duration`** (répétition indéfinie) du script du dépôt est celle qui passe. Source de vérité alignée : défaut `-Start '00:12'` + commentaire daté dans `register_hourly.ps1`, ligne runner du §4 de la spec, ligne CLAUDE.md.
4. Census : 947 req/3 h = **316 req/h** (Bun/hub 60 %, sondes curl 35 %, nanoclaw 30), 917×200 toutes MEDIUM, **400s = 0 (7ᵉ cycle d'affilée)**, 401 = 30 (clé nanoclaw morte, connue). Corps 100K-1M = **60 %** (régime long-contexte confirmé). IP avec 200 : hairpin 1 054, interne sans-XFF 702, web2 ×2, poste user Paris ×1 — **aucune IP inconnue**.
5. G: 86 % (549 G libres), sonde OK. **Commit hôte 71,9 %** (marge 107,7 GB ; 69,2 % au cycle précédent) — **précondition MTP (<85 %) passante à 14 h de la fenêtre 23:45Z, mais en hausse** : re-contrôle obligatoire au cycle 21:13Z qui précède l'annonce `global` + DM claudish.
6. Veille amont **7/7 inchangée** (aucun `updated_at` ne bouge depuis le 05/11). Condensation nominale (repli cloud réussi 08:59Z, `Detached condensation finished`) ; les WARN `#4527 dashboard above fill warning level` = l'auto-condensation au travail sur un dashboard rempli (périmètre RSM, pas vllm). Inbox 0.

Aucun geste moteur. Cron re-armé 3 h à :43 (job existant `afdf4439`).


## 08/11 12:13Z (cycle :43) — correctif nbaudit :12Z CONFIRMÉ au premier passage (ok:true, 0 échec) ; flicker #75 = notre ré-enregistrement du matin avait réintroduit le flash (forme pwsh directe) → action repassée par le lanceur VBS invisible (#44) ; hit 93,1 %, préemptions 0,33/h (4ᵉ baisse)

1. Fenêtre 3 h (09:13:34→12:13:19Z, snapshots 1794129214/1794139999) : **hit 93,14 %** (74,63 M/80,12 M) — device 47,4 % (+35,41 M), host 50,7 % (+37,86 M), disk 1,8 %. Queries 80,12 M/3 h (midi légèrement sous la montée du matin 91,19 M). **Préemptions 30→31 = 0,33/h, 4ᵉ baisse consécutive** (3,0→1,33→0,67→0,33) ; genou non déclenché. Moteur sain : 200/26,9 ms, même boot (12:33:55Z, 24 h), OOM 0, VRAM 22 494/21 796 (bande), `/dev/shm` 51 %, gauge KV 0,927. **1 seul WEDGE fail-1/2 nouveau** (10:40:21, jamais 2/2) — premier depuis 05:24Z.
2. **★ Correctif nbaudit :12Z CONFIRMÉ au premier passage** : 12:12Z rend `ok:true, consecutive_failures:0` — checklists lues, scan collisions OK (177 carnets), 13 records correctement reclassés superseded. La collision de minute était bien la cause unique.
3. **FLICKER #75 (DM Maintenance, 11:52Z) — cause : notre ré-enregistrement du matin.** `register_hourly.ps1` déploie la forme **pwsh directe**, qui fait flasher une console à chaque heure ; la forme historique sans flash passe par `wscript.exe` + `nb_audit_hourly.launcher.vbs` (flicker fix #44, 28/09, présent au dépôt). **Corrigé dans le cycle** : le script de registration porte désormais l'action VBS (dry-run vérifié : `wscript.exe "…launcher.vbs"`), tâche re-enregistrée (trigger :12 inchangé, état Ready, passage 12:12Z déjà passé propre), ACK renvoyé à Maintenance avec le suivi demandé (compteur à revoir à 13:12Z/14:12Z). Leçon : **modifier un enregistrement de tâche = ré-implémenter toutes ses propriétés connues** (ici : invisibilité) — le script source était lui-même régressé par rapport à la forme déployée en prod.
4. Census : 873 req/3 h = 291/h (Bun 60 %, sondes 35 %, nanoclaw 31), 841×200 toutes MEDIUM, **400s = 0 (8ᵉ cycle)**, 401 = 31 nanoclaw + 1 sans clé. Corps 100K-1M = 57 %. IP avec 200 : hairpin 534, interne 305, web2 ×2 — aucune inconnue.
5. G: 86 % (538 G), sonde OK. **Commit hôte 73,6 %** (marge 101,2 GB ; trajectoire 69,2→71,9→73,6 = +2 pts/3 h) — **précondition MTP (<85 %) passante à T-11,5 h** ; au rythme observé, projection ~80-82 % à 21:13Z — **la décision GO/NO-GO de l'annonce se prend au cycle 21:13Z sur mesure fraîche**.
6. Veille amont **7/7 inchangée** (zéro `updated_at` en mouvement). Condensation nominale. Second DM non lu = adressé à `ai-01:Maintenance` (routage machine-only #3960) — ignoré et `mark_read` ciblé. Inbox 0.

Aucun geste moteur. Cron re-armé 3 h à :43 (job existant `afdf4439`).


## 08/11 15:13Z (cycle :43) — les 2 correctifs nbaudit tiennent (3ᵉ passage propre d'affilée sous forme VBS) ; hit 89,3 %, préemptions 1,33/h (oscillation, genou loin) ; commit 75,2 % → projection ~78-79 % à 21:13Z, GO/NO-GO MTP au cycle suivant

1. Fenêtre 3 h (12:13:19→15:13:18Z, snapshots 1794139999/1794150798) : **hit 89,26 %** (57,60 M/64,53 M) — host re-dominant 58,7 % (+33,83 M), device 38,8 % (+22,34 M), disk 2,5 %. Queries 64,53 M/3 h (après-midi < matin). **Préemptions 31→35 = 1,33/h** — oscillation (0,67→0,33→1,33), genou non déclenché (≪10/h). Moteur sain : 200/4,4 ms, même boot (12:33:55Z, 27 h), OOM 0, VRAM 22 494/21 796 (identiques), `/dev/shm` 51 %, gauge KV 0,757. **5 WEDGE fail-1/2** (grappe 12:31-12:46 ×4 + 14:26), jamais 2/2, aucun restart — profil de famine prefill connu.
2. **nbaudit : les DEUX correctifs tiennent** — 3ᵉ passage propre d'affilée sous la forme VBS (13:12, 14:12, 15:12 : `ok:true, consecutive_failures:0`), 13 records reclassés superseded. Le flicker #75 est côté compteur Maintenance (à leur tick), rien à ajouter tant qu'ils ne reviennent pas.
3. Census : 744 req/3 h = **248 req/h** (après-midi), 713×200 toutes MEDIUM, **400s = 0 (9ᵉ cycle)**, 401 = 30 nanoclaw morte, **1×404 isolé** (route inexistante, trafic interne, pas un signal sécurité). Corps 100K-1M = 55 %. IP avec 200 : hairpin 452, interne 262 — aucune inconnue.
4. G: 86 % (537 G), sonde OK. **Commit hôte 75,2 %** (marge 95,1 GB ; trajectoire régulière 69,2→71,9→73,6→75,2 = +1,7 pts/3 h) — **projection ~78-79 % à 21:13Z, sous le seuil 85 % : la précondition MTP devrait tenir, décision GO/NO-GO au cycle 21:13Z** (celui de l'annonce `global` + DM claudish, avant le geste 23:45Z).
5. Veille amont **7/7 inchangée**. Condensation nominale (aucun échec ; burst WARN NonNominative 14:08 = périmètre RSM). Bandeau claudish reçu en début de cycle : cette lane a tourné un temps sur le repli DeepSeek Flash PAYG (5ᵉ marche) et est revenue sur Sonnet — le mur du WE consommé en PAYG comme prévu, aucune action moteur.
6. Inbox 0, registre inchangé (Q58 seule).

Aucun geste moteur. Cron re-armé 3 h à :43 (job existant `afdf4439`).


## 08/11 18:13Z (cycle :43) — préemptions 5/h en montée du soir (genou NON déclenché, hit 90,7 % sain) ; commit 76,0 % DÉCÉLÈRE → GO MTP attendu à 21:13Z ; nbaudit 4ᵉ passage propre + 1ᵉʳ dossier Image/ livré et ACKé par NanoClaw

1. Fenêtre 3 h (15:13:18→18:13:26Z, snapshots 1794150798/1794161606) : **hit 90,70 %** (59,97 M/66,12 M) — host 64,8 % (+38,85 M), device 32,7 % (+19,62 M), disk 2,5 %. **Préemptions 35→50 = 15/3 h = 5/h** — plus haut niveau depuis le 24/10, trajectoire 0,67→0,33→1,33→5,0 vers le régime du soir. **Genou NON déclenché** (conjonctif : hit<80 % requis, il est à 90,7 %) ; la file d'attente reste une capacité légitine (mandat haiku-max). Moteur sain : 200/5,4 ms, même boot (12:33:55Z, 30 h), OOM 0, VRAM 22 625/21 796 (bande oscillante, <23 000), `/dev/shm` 51 %, gauge KV 0,855. 3 WEDGE fail-1/2 (15:51, 16:52, 17:51 ~ horaires), jamais 2/2.
2. **★ nbaudit : 4ᵉ passage propre consécutif ET 1ᵉʳ dossier de la vague Image/ livré** — NanoClaw ACK à 17:43Z la réception de `19451-GenAI / 03-1-Multi-Model-Comparison` (CONCERNS 3/3). Le producteur couvre donc bien le nouveau sous-chemin : bout en bout restauré.
3. Census : 784 req/3 h = **261 req/h** (soir montant), 748×200 toutes MEDIUM, **400s = 0 (10ᵉ cycle)**, 401 = 31 nanoclaw morte + 5 keyless rejetés (4× curl/8.22.0 + 1 — aucun 200 sans clé, pas un signal sécurité). Corps 100K-1M = 53 %. IP avec 200 : hairpin 469, interne 284 — aucune inconnue.
4. G: 86 % (535 G), sonde OK. **Commit hôte 76,0 %** (marge 92,1 GB ; trajectoire 69,2→71,9→73,6→75,2→76,0 = **décélération +0,8 pt ce cycle**) — projection ~77 % à 21:13Z : **précondition MTP (<85 %) confortable, GO attendu au cycle 21:13Z** qui portera l'annonce `global` + DM claudish avant le geste 23:45Z.
5. Veille amont **7/7 inchangée**. Condensation nominale (heartbeats seuls). Inbox : 2 échos de mention CoursIA (files 08d internes, hors périmètre) + l'ACK NanoClaw ci-dessus — tous `mark_read` ciblé, inbox 0.

Aucun geste moteur. Cron re-armé 3 h à :43 (job existant `afdf4439`).


## 08/11 21:13Z (cycle :43) — ★ GO MTP : précondition commit PASSÉE (77,1 %) — annonce `global` + DM claudish posées, fenêtre exécutée au cycle 00:13Z ; hit 80,5 % = plus bas depuis le boot (genou NON déclenché)

1. Fenêtre 3 h (18:13:26→21:14Z, snapshots 1794161606/1794172438) : **hit 80,5 %** (38,65 M/48,01 M) — host 93,8 % du servi (+36,25 M), device 3,2 % (+1,54 M), disk 2,2 % (+0,86 M). **Plus bas niveau depuis le boot** (90,7 % au cycle précédent) = régime du soir de dimanche, corps 100K-1M à 52 %. **Préemptions 50→66 = 16/3 h = 5,3/h** (plateau vs 5/h au cycle précédent). **Genou NON déclenché** (conjonctif : hit ≥ 80 % ET préemptions < 10/h) — mais la marge au seuil hit s'est refermée : à re-surveiller au cycle de nuit. Moteur sain : 200/5,5 ms, même boot (12:33:55Z, 33 h), OOM 0, VRAM 22 620/21 796 (bande en charge), `/dev/shm` 51 %. **10 WEDGE fail-1/2** (cadence ~20 min en soirée chargée), jamais 2/2, compteurs avançants (p=596→628 M).
2. **★ GO/NO-GO MTP = GO** : commit mesuré **77,1 %** (295,7/383,8 GB, marge 88,0 GB ; trajectoire 69,2→71,9→73,6→75,2→76,0→77,1 = décélération confirmée, +1,1 pt ce cycle). Annonce posée sur `global` (heure début + durée attendue — leçon 01/11) + DM claudish. **Fenêtre exécutée au cycle 00:13Z** (juste après le reset Minimax 23:45Z — quota frais couvre l'indispo) : un seul down/up portant (a) bornes compose #414, (b) `VLLM_IMAGE_SWIFT15=vllm-openai-v0320-s58813:v1` + `VLLM_SPEC_CONFIG_SWIFT15='{"method":"mtp","num_speculative_tokens":3}'`, mesure acceptance sous régime réel, retour prod selon verdict (**OFF par défaut** — acceptance ≠ débit agrégé, DFlash −15 % à 5 users). Pré-vol vérifié ce cycle : image s58813 locale (3 j), volume compile-cache v0320 partagé (boot ≤ 8 min prouvé le 05/11), spec-config injectable par env du profil. Rollback armé : `up -d` sans les deux vars (image tierpin, sans spec).
3. Census : 193 req/h, 545×200 toutes MEDIUM, **400s = 0 (11ᵉ cycle)**, 401 = 33 (nanoclaw morte + keyless rejetés). IP avec 200 : hairpin 335, locaux 208, **`82.66.89.184` ×2 — RETOUR mesuré du poste Paris user** (IP connue, carte à jour, pas d'alerte). Aucune IP inconnue. Corps 100K-1M 52 %.
4. nbaudit **ok:true 21:13:13Z — 5ᵉ passage propre consécutif**, vague `Image/` active. G: 86 % (535 G), sonde OK. Condensation nominale (battements INFO seuls ; WARN `BaselineManager` = périmètre RSM, motif connu).
5. Veille amont **7/7 inchangée** (63551, 58813, 58807, 53414, 60229-mergée, 62615-close, 53180). Inbox 0 non-lu. gh contrôlé (jsboige actif avant la passe).

Aucun geste moteur ce cycle. **Le cycle 00:13Z exécute la fenêtre MTP** (annonce déjà posée). Cron re-armé 3 h à :43 (job existant `afdf4439`).

## 09/11 00:13Z (cycle :43) — ★ FENÊTRE MTP EXÉCUTÉE : acceptance 62,4 % MAIS **−36 % de débit single-stream** → MTP REJETÉ, prod restaurée sans spec-dec

1. **Pré-vol au geste** (00:13:09Z) : commit hôte **76,9 %** (295,3/383,8 GB, marge 88,5 GB — seuil 85 % non franchi, il était à 77,1 % au cycle 21:13Z), image `vllm-openai-v0320-s58813:v1` locale (4 j), dry-run `compose config` résolvant bien `image: vllm-openai-v0320-s58813:v1` + `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` + bornes 48 GiB/512 pids. **Annonce `global` reposée juste avant le geste** (début, durée, rollback — leçon 01/11).

2. **Boot MTP** : `up -d` 00:13:27Z → conteneur `Healthy` 00:17:31Z = **4 min 04 s**, **0 erreur** dans 237 lignes de boot. Chaîne MTP confirmée : `Resolved architecture: Qwen3_5MTP`, `SpeculativeConfig(method='mtp', num_spec_tokens=3)`, `speculator.py:318 FLASHINFER cannot update draft decode metadata in place; falling back to rebuilding attention metadata eagerly`, `scheduler.py:254 EAGLE/MTP draft attention groups [3] detected — trailing chunk excluded from offloading`. **KV 640 496 tokens vs 776 824 = −17,6 %** (drafter + chunk MTP exclu de l'offload) : le coût capacité est réel. La purge d'orphelins `/dev/shm` (PR #318) a tourné au boot et retiré 3 fichiers (251 MB + 167 MB + 2 sémaphores) — elle tient après deux recreates.

3. **Mesure d'acceptance** (sonde 3 requêtes greedy, `temperature 0`, 700 max_tokens, prompts distincts) : **599 drafts / 1 797 draft tokens / 1 121 acceptés = 62,4 %** ; par position **81,1 % / 62,4 % / 43,6 %** ; **2,87 tokens acceptés par step** (05/11 : 58,3 % et 2,75). Le chemin spéculatif fonctionne et fait *mieux* que la fenêtre précédente.

4. **★ A/B frais-vs-frais, même sonde, même machine, 3 min d'écart** :
   | | MTP k=3 (s58813) | Prod (tierpin, spec=None) |
   |---|---|---|
   | req1 / req2 / req3 | 30,7 / 41,9 / 33,2 tok/s | **53,0 / 53,8 / 55,9 tok/s** |
   | 1 711 tokens générés | **49,2 s = 34,8 tok/s** | **31,5 s = 54,4 tok/s** |
   | KV | 640 496 | **776 824** |
   ⇒ **MTP = −36 % de débit single-stream et −17,6 % de capacité KV**. L'acceptance ne se traduit pas en débit : le rebuild *eager* des métadonnées d'attention (FlashInfer) + les forwards répétés sur la même couche MTP (`num_speculative_tokens > 1`) mangent le gain. **Même motif que DFlash (−15 % à 5 users) et DSpark (−33 % à N=16) : 5ᵉ mesure de la famille, 0 adoption.** Verdict **REJETÉ**, pas de seconde fenêtre : le régime sous charge ne peut qu'aggraver (le spec-dec paie par step, pas par token utile, quand le lot est déjà plein).

5. **Retour prod** : `up -d` sans les deux vars, 00:19:23Z → `Healthy` 00:22:59Z = **3 min 36 s** ; `image=vllm-openai-v0320-tierpin:v1`, `speculative_config=None`, **KV 776 824** (retour exact au baseline), health 200 en 3,8 ms, RC=0. **Indispo totale de la fenêtre : 9 min 32 s** (deux boots), conforme à l'annonce (≤ 8 min de boot + mesure, service rendu avant 00:40Z). Sidecars non recréés au retour (bornes déjà en place).

6. **Réserve d'honnêteté** : la mesure A/B est **single-stream sur moteur frais** ; le trafic réel n'était pas revenu après le recreate (1 seul step de draft hors sonde, `request_success=5`), donc **aucune mesure d'agrégat sous charge réelle n'a été obtenue**. Ce n'est pas une limite du verdict — le sens de l'écart (−36 %) et l'historique de la famille vont dans le même sens — mais une affirmation « MTP dégrade aussi l'agrégat chez nous » reste **SUPPOSÉE**, pas mesurée. L'image `s58813:v1` reste locale : re-testable au merge de #58813 si un jour le rebuild eager est corrigé en amont.

7. **Reste du cycle** (relevés 23:57Z, avant fenêtre) : health 200 en 3,3 ms, RC=0, boot de 35 h (`2026-11-07T12:33:55Z`), **hit canonique 87,3 %** (device 212,3 M + host 372,8 M + disque 11,3 M / 682,9 M queries), préemptions **83 cumulées = 2,3/h** de moyenne depuis le boot, KV 99,47 %, 8 en cours / 1-5 en attente, 7 646 `stop` + 49 `length` + **0 erreur / 0 abort**, VRAM 22 654 / 21 796 MiB, `/dev/shm` 51 % (plancher du tier, 0 orphelin). 20 `WEDGE fail 1/2` sur la fenêtre, jamais 2/2, tous pendant des prefill lourds ; 3 811 sondes OK.

8. **Sécurité** : **aucune IP inconnue avec des 200**. 200 = hairpin `90.65.170.144` (901), flux sans `x_forwarded_for` (686, passerelle interne), `82.66.89.184` (3, poste Paris user, IP connue Q13). 401 = 76 sur `/v1/models` dont **69 depuis `37.230.119.250` (Go-http-client) avec la clé morte `1f7f6080cb65`** (nanoclaw, refusée comme prévu), `129.80.213.237` et `34.38.248.210` ×1, et **2 tentatives `Python-urllib/3.13` sans xff sur `/v1/models` avec `fp=50829b227a2a` (inconnue de nos `.env`, 401)**. ⚠️ **Un scan a aussi tenté `/v1/.env` — refusé 401** (la route n'existe pas, mais la tentative mérite d'être notée).

9. **Coordination / plateforme** : nbaudit **ok:true 00:13:14Z** (`runner_rc 0`, `deliver_rc 0`, 0 échec, 5 séries, sous-chemin `19451:Image/`). G: **85 % (565 G libres), sonde d'écriture OK**. Condensation : **aucun événement hors bannière** (nominal) ; WARN RSM = `EBUSY` de réconciliation sur `workspace-Maintenance.md`/`workspace-Argumentum.md` et fork `#3482`/`#4439` — périmètre RSM, motif connu, non relayé comme panne. **Veille amont 7/7 inchangée** (#63551, #58813, #58807, #59040, #53414, #62615-close, #53180 — aucun merge, aucun review nouveau). Inbox : 1 non-lu `myia-po-2024:CoursIA` (file P0 de SES PRs, adressé machine, hors périmètre vllm — laissé aux lanes CoursIA qui l'ont lu).

**Conclusion** : la fenêtre a coûté 9 min 32 s et a rendu un verdict net — **MTP k=3 porte l'acceptance à 62,4 % mais coûte 36 % de débit et 18 % de KV sur ce couple hôte/image**. Prod tourne sur l'image tierpin sans spec-dec, KV 776 824. La famille spec-dec reste **CLOSE (0/5)**. Cron re-armé 3 h à :43.

## 09/11 03:13Z (cycle :43) — nuit calme post-fenêtre : hit 95,7 % (plus haut mesuré), 0 préemption, condensation RSM passée en repli cloud 02:54Z (périmètre RSM #3962) ; 2×400 texte pur à corps moyen (~20-40K tok, PAS des débordements de fenêtre) observés

1. **Moteur** : health 200 en 3,6 ms, RC=0, boot du retour de fenêtre (`00:19:36Z`, Up 3 h), **0 OOM, 0 traceback** sur 3 905 lignes. VRAM GPU 0 21 870 / GPU 1 21 168 MiB à 46/47 °C (bande de nuit). `/dev/shm` 33G/63G = 51 % = plancher du tier, **0 orphelin** après les deux recreates de la fenêtre. **Un seul `WEDGE fail 1/2` depuis le boot** (00:46:58Z, pendant la ruée de re-prefill post-restart — attendu), jamais 2/2 ; 320 sondes OK.

2. **Charge (§5quater)** : **hit canonique 95,7 %** (device 61,4 M + host 1,5 M + disque 0,44 M / 66,2 M queries) — le plus haut relevé depuis le passage à la formule complète ; **préemptions 0** depuis le boot ; KV 38,4 %, 2 en cours / 0 en attente (régime nocturne léger) ; 791 `stop` + 3 `length` + **0 erreur/abort** ; 66,2 M tokens de prompt traités en ~2 h 50. Genou très loin.

3. **Census (7 h, §5ter)** : ~265 req/h ; corps **100K-1M = 57 %** (899/1 572) — le régime long-contexte tient. Statuts : 1 777×200, 76×401, **2×400**. **Les deux 400 sont texte pur, corps 163 Ko (~40K tok, 22:17Z 08/11, po-2027) et 81 Ko (~20K tok, 00:46Z, po-2023)** — bien en dessous de la fenêtre 262K : ce ne sont **pas** des débordements de contexte, donc hors critère d'alerte #431 (qui exige >262K) ; cause inconnue (le corps de réponse n'est pas journalisé), volume marginal (2/7 h), hub sensé router au repli. À re-compter chaque cycle : si la série monte ou si un 400 texte pur dépasse ~900 Ko (≈262K tokens), alerte immédiate user + claudish.

4. **Sécurité (§5)** : **aucune IP inconnue avec 200**. 200 = hairpin 970 · flux sans `x_forwarded_for` 801 (passerelle interne) · `82.66.89.184` ×5 (poste Paris user, connue) · `37.187.180.135` ×1 (web1). 401 = 76, toujours le scanner `37.230.119.250` sur `/v1/models` avec la clé morte nanoclaw.

5. **Plateforme** : nbaudit **ok:true 03:13:25Z** (0 échec, `Image/` active). G: **88 % (483 G libres), sonde OK**. **Commit hôte 78,2 %** (marge 83,5 GB). ⚠️ **Condensation RSM : repli cloud 02:54Z** (« primary attempt refused — pass deadline reached the cloud reserve #3962 », puis « LLM did not converge under 15KB → deterministic truncation », « Status contradictions #1502/#3329 ») — le moteur était health 200 à cet instant ; panne côté appelant RSM (deadline), **périmètre RSM #3962**, notée une fois ici ; si récurrente au prochain cycle → DM roo-extensions.

6. **Veille amont : 7/7 inchangés** (#63551, #58813, #58807, #59040, #53414, #62615-close, #53180 — aucun merge ni review nouveau, `gh` sur jsboige vérifié). Inbox 0 non-lu (message CoursIA machine-adressé lu, hors périmètre).

Aucun geste moteur. Cron `afdf4439` unique, 3 h à :13Z effectif, prochain tir 06:13Z.


## 09/11 06:13Z (cycle :43) — matinée calme : hit 96,4 %, 0 préemption, série 400 non montante ; condensation RSM récidivante (5 échecs « pass deadline ») → DM roo-extensions envoyé (watch item b tenu)

1. **Moteur** : health 200 en 4,5 ms, RC=0, boot inchangé (`00:19:36Z`, Up 6 h), **0 OOM, 0 traceback** sur 5 000 lignes. VRAM GPU 0 21 877 / GPU 1 21 168 MiB à 48/49 °C (bande de nuit, oscille ne dérive pas). `/dev/shm` 33G/63G = 51 % (plancher), 0 orphelin. Watchdog : 668 sondes OK, le seul `WEDGE fail 1/2` reste celui de 00:46Z (ruée post-fenêtre, attendu).

2. **Charge (§5quater)** : **hit canonique 96,4 %** (device 135,0 M + host 3,4 M + disk 0,7 M / 144,3 M queries) — nouveau plus haut ; **préemptions 0** ; 144,3 M tokens prompt / 1,7 M générés depuis le boot (~6 h). Genou jamais déclenché.

3. **Census (7 h, §5ter)** : ~299 req/h ; corps **100K-1M = 50 %** (1 049/2 094) — régime long-contexte tenu. Statuts : 2 017×200, 76×401, **1×400** (celui de 00:46Z déjà connu, 81 Ko texte pur — **la série ne monte pas**, celui de 22:17Z est sorti de fenêtre). Watch item (a) : toujours pas de débordement de fenêtre, critère d'escalade inchangé.

4. **Sécurité (§5)** : **aucune IP inconnue avec 200** — hairpin 1 069 · flux sans `x_forwarded_for` 941 (passerelle/hub) · poste Paris `82.66.89.184` ×4 · web2 ×2 · web1 ×1. 401 = 76 (scanner clé morte, inchangé).

5. **Plateforme** : nbaudit **ok:true 06:12:59Z** (0 échec) — **vague 2 `Image/` ARMÉE** (subpath `19451:Image/` dans last-result, fanion du 10/10 exécuté). G: **probe OK** (553 G libres). **Commit hôte 80,1 %** (marge 76,5 GB, sous seuil 85).

6. **Condensation RSM — watch item (b) tenu** : échecs primaires **récidivants** (02:54, 03:19, 05:02, 05:13, 05:52Z = 5), tous `pass deadline → cloud reserve (#3962)` puis troncature déterministe ; repli cloud réussi chaque fois. Moteur health 200 en continu sur toute la fenêtre ⇒ panne côté appelant, pas moteur. **DM envoyé à roo-extensions** (`vllm-condense-recur-20261109`, 07:15Z) avec l'hypothèse latence-de-file derrière prefills long-contexte. Autres WARN RSM = périmètre RSM (EBUSY workspace-CoursIA = écriture lane concurrente, mirror repair global.md).

7. **Veille amont : 4/4 inchangés** (#63551, #58813, #58807, #53414 — aucun merge ni review depuis le 05/11, `gh` sur jsboige vérifié). Inbox 0 non-lu.

Aucun geste moteur. Cron `afdf4439` unique vérifié (3 h récurrent, prochain tir 09:13Z). Registre : Q58 seule ouverte.


## 09/11 09:13Z (cycle :43) — journée calme : hit 96,4 % stable, 0 préemption, 0×400 sur la fenêtre (série éteinte) ; condensation 8 échecs puis silence depuis le DM

1. **Moteur** : health 200 en 4,3 ms, RC=0, boot inchangé (`00:19:36Z`, Up 9 h), **0 OOM, 0 traceback** sur 5 000 lignes. VRAM GPU 0 21 833 / GPU 1 21 168 MiB à 45/46 °C (bande stable). `/dev/shm` 33G/63G = 51 % (plancher). Watchdog : 1 011 sondes OK ; seul `WEDGE fail 1/2` = celui de 00:46Z (attendu).

2. **Charge (§5quater)** : **hit canonique 96,4 %** (device 192,0 M + host 10,8 M + disk 1,3 M / 211,8 M queries) — stable au plus haut ; **0 préemption** ; 211,8 M tokens prompt (+67,5 M en 3 h ≈ 22,5 M/h) / 2,57 M générés ; 2 en cours / 0 en attente.

3. **Census (7 h)** : ~301 req/h ; **statuts 2 029×200, 76×401, 0×400 — la série de 400 est éteinte** (aucun nouveau, ceux du 08-09/11 sortis de fenêtre). Corps : **100K-1M = 51 %** (1 082/2 105). Watch item (a) : **clos en l'état** (pas de débordement observé), critère d'escalade inchangé si réapparition.

4. **Sécurité (§5)** : **aucune IP inconnue avec 200** — hairpin 1 068 · flux sans `x_forwarded_for` 953 · poste Paris ×6 · web2 ×2. 401 = 76 (scanner clé morte, inchangé).

5. **Plateforme** : nbaudit **ok:true 09:12:57Z** (0 échec, `19451:Image/`). G: probe OK, 570 G libres. **Commit hôte 81,8 %** (marge 69,7 GB — en hausse lente depuis 78,2 % ce matin, encore sous le seuil 85 ; à surveiller avant tout travail lourd).

6. **Condensation RSM — tendance après le DM** : **8 échecs « pass deadline » aujourd'hui**, dernier à **06:24Z**, soit ~3 h sans nouvel échec après le DM roo-extensions de 07:15Z (`vllm-condense-recur-20261109`) ; 17 replis cloud réussis. **À confirmer au prochain cycle** — un silence de 3 h ne prouve pas une correction, il peut n'être qu'un régime de charge plus calme. WARN RSM autres : `Invalid args for roosync_dashboard` 09:01Z et `roosync_messages` 09:09Z (périmètre RSM, lane tierce), `Message not found: ai01-queue-po2025-20261109a`.

7. **Veille amont : 4/4 inchangés** (#63551, #58813, #58807, #53414). PR ouvertes du dépôt : #416 (infra embedder, créée 07/11) sans review — lane propriétaire, rien à traiter ici.

Aucun geste moteur. Relevé §5ter complet (UA/clés) non refait ce cycle : census IP/statuts/tailles suffisant, aucune anomalie de clé détectée les cycles précédents.


## 09/11 12:13Z (cycle :43) — moteur sain, hit 96,3 %, 0×400 (2ᵉ cycle : série éteinte) ; condensation 9ᵉ échec après le DM (refus voulu côté RSM) ; commit hôte 83,1 %

1. **Moteur** : health 200 en 3,2 ms, RC=0, boot inchangé (`00:19:36Z`, Up 12 h), **0 OOM, 0 traceback** sur 5 000 lignes. VRAM GPU 0 21 839 / GPU 1 21 168 MiB à 52/49 °C (bande en charge). `/dev/shm` 33G/63G = 51 % (plancher). Watchdog : 1 358 sondes OK ; seul `WEDGE fail 1/2` = celui de 00:46Z (attendu).

2. **Charge (§5quater)** : **hit canonique 96,3 %** (device 249,1 M + host 12,5 M + disk 1,8 M / 273,5 M queries) ; **0 préemption** ; 273,5 M tokens prompt depuis le boot (+61,7 M en 3 h ≈ 20,6 M/h).

3. **Census (7 h)** : ~323 req/h ; **statuts 2 181×200, 79×401, 0×400 — 2ᵉ cycle consécutif sans 400 : série éteinte confirmée**. Corps : 100K-1M = 1 032/2 260 (45,7 %) — régime long-contexte tenu.

4. **Sécurité (§5)** : **aucune IP inconnue avec 200**. **Nouvelle `92.184.136.131` ×4 (10:06-10:22Z)** : fp `be312daf7c1c` (auth_prefix MEDIUM documenté), UA `OpenAI/JS 4.104.0`, corps 18-22 K — signature EXACTE du pool mobile Free tournant déjà mesuré (`.113.3`/`.113.170`/`.146.x`, census 20/10-04/11) : **non-alerte**, IP CGNAT du pool, attribut SUPPOSÉ flotte/po-2027. Hairpin 1 222 · flux sans `x_forwarded_for` 955 · poste Paris ×4. 401 = 79 (scanner clé morte).

5. **Plateforme** : nbaudit **ok:true 12:13:11Z** (0 échec, vague `Image/` active). G: probe OK, 569 G libres. **Commit hôte 83,1 %** (319,0/383,8 Go, marge 64,7 GB) — en hausse (81,8 → 83,1), approche le seuil 85 : **aucun travail lourd** sans re-mesure au cycle suivant.

6. **Condensation RSM** : **9ᵉ « pass deadline » à 09:47:44Z** — le silence de 3 h noté à 09:13Z n'était PAS une correction, la récidive continue après le DM du 07:15Z. Confirmation de la lecture : réponse roo-extensions 06:20Z — le refus du primaire est **voulu** (deadline protégeant la réserve cloud), la perte réelle vient du statut généré ~19,5 Ko vs plancher 15 Ko → troncature ; correctif côté RSM (#4434/#3962), **aucun geste moteur**. Nouveau WARN RSM 12:09:11Z : `NonNominativeBaselineService non disponible` ×9 — déjà listé « NonNominative intermittente » (dashboard, 06/11) ; périmètre RSM.

7. **Veille amont : 4/4 inchangés** (#63551, #58813, #58807, #53414 ; `gh` sur jsboige vérifié). **EPF** : livrables du jour remis (fiches R1-R4 + TCO + break-even sur #426, section capacité sur #14, 6 corrections de relecture, DM HIGH à OWUI 10:18Z) ; `D:\EPF-dossier-IA\dossier-epf-ia.md` **inchangé depuis 01:13Z** — intégration OWUI attendue avant l'export de ce soir, plume chez eux. Inbox 0 non-lu.

Aucun geste moteur. Registre : Q58 seule ouverte.


## 09/11 15:13Z (cycle :43) — moteur sain, hit 96,0 %, 0×400 (3ᵉ cycle) ; EPF volet capacité CLOSED (v1.2 intégrée+exportée par OWUI) ; commit hôte 83,8 %

1. **Moteur** : health 200 en 5,0 ms, RC=0, boot inchangé (`00:19:36Z`, Up 15 h), **0 OOM, 0 traceback** sur 5 000 lignes. VRAM GPU 0 22 004 / GPU 1 21 168 MiB à 47/48 °C (bande, oscille ne dérive pas). `/dev/shm` 33G/63G = 51 % (plancher). Watchdog : 1 704 sondes OK ; seul `WEDGE fail 1/2` = celui de 00:46Z.

2. **Charge (§5quater)** : **hit canonique 96,0 %** (device 305,9 M + host 17,9 M + disk 2,8 M / 340,2 M queries) ; **0 préemption** ; 340,2 M tokens prompt depuis le boot (+66,7 M en 3 h ≈ 22,2 M/h).

3. **Census (7 h)** : ~396 req/h (reprise diurne) ; **statuts 2 696×200, 77×401, 0×400 — 3ᵉ cycle consécutif sans 400**. Corps : 100K-1M 34,5 % / 10-100K 32,2 % (mix plus court qu'aux cycles précédents). IP : hairpin 1 863 · gateway 829 · `92.184.136.131` ×4 (les 4 de ce matin, pool Free, non-alerte) — **aucune IP inconnue avec 200**.

4. **Condensation RSM** : **toujours 9 « pass deadline » au total, dernier 09:47:44Z** — ~5,5 h sans nouvel échec. WARN `NonNominativeBaselineService non disponible` récurrent ~horaire (12:09→14:51) : déjà suivi « NonNominative intermittente » (dashboard 06/11) ; périmètre RSM.

5. **Plateforme** : nbaudit **ok:true 15:13:17Z** (0 échec, vague `Image/`). G: probe OK, 569 G libres. **Commit hôte 83,8 %** (321,5/383,8 Go, marge 62,3 GB) — pente continue (81,8 → 83,1 → 83,8) mais sous le seuil 85 ; aucun travail lourd lancé.

6. **★ EPF — volet capacité CLOSED** : réponse OWUI 12:22Z « Intégré — tout » — dossier **v1.2 exporté .docx (6 pages)**, vérifié par extraction texte (6 corrections dedans, 7 anciennes formulations absentes, grep 0/7) ; fichier 14 601 → 17 307 octets (13:18Z). ACK renvoyé (`ack-epf-v12-integrated-20261109`). Fiche mémoire màj. Chaîne vllm terminée : livré → relu → intégré → exporté.

7. **Veille amont : 4/4 inchangés** (#63551, #58813, #58807, #53414). Inbox traitée (0 non-lu après ACK).

Aucun geste moteur. Registre : Q58 seule ouverte.


## 09/11 18:13Z (cycle :43) — moteur sain, hit 95,8 %, 0×400 (4ᵉ cycle) ; ★ commit hôte 85,2 % = SEUIL 85 FRANCHI (vmmemWSL 168,8 GB mesuré)

1. **Moteur** : health 200 en 2,9 ms, RC=0, boot inchangé (`00:19:36Z`, Up 18 h), **0 OOM, 0 traceback** sur 5 000 lignes. VRAM GPU 0 22 004 / GPU 1 21 168 MiB à 35/34 °C (soirée, identiques au cycle précédent). `/dev/shm` 33G/63G = 51 % (plancher). Watchdog : 2 053 sondes OK ; seul `WEDGE fail 1/2` = celui de 00:46Z.

2. **★ Marge commit hôte — SEUIL 85 % FRANCHI : 85,2 %** (326,8/383,8 Go, marge 56,9 GB). Pente mesurée sur 4 cycles : 81,8 (09:13Z) → 83,1 (12:13Z) → 83,8 (15:13Z) → 85,2 (18:13Z). **Premier consommateur mesuré : `vmmemWSL` = 168,8 GB** (processus Windows individuels ≤ 0,6 GB chacun — même famille que l'épisode du 09/10 à 90,1 %). Posture spec : **aucun travail lourd**, lever vllm impossible (`.wslconfig`/`wsl --shutdown` tuerait moteur ET hub = hors périmètre), signal + re-mesure au cycle suivant. Aucune extrapolation d'échéance publiée (la pente du 01/11 a été cassée par la purge shm ; deux points ne font pas une pente — mais 4 points montants, ça se suit).

3. **Charge (§5quater)** : **hit canonique 95,8 %** (device 351,7 M + host 19,7 M + disk 3,5 M / 391,2 M queries) ; **0 préemption** ; 391,2 M tokens prompt depuis le boot (+51,0 M en 3 h ≈ 17,0 M/h, ralentissement vespéral).

4. **Census (7 h)** : ~454 req/h (reprise du soir) ; **statuts 3 104×200, 76×401, 0×400 — 4ᵉ cycle consécutif sans 400**. Corps : 10-100K 41,7 % / 100K-1M 29,1 %. IP : hairpin 2 269 · gateway 835 — **aucune IP externe en fenêtre, aucune inconnue avec 200** (l'IP pool Free du matin a glissé hors fenêtre).

5. **Condensation RSM** : **toujours 9 « pass deadline » au total, dernier 09:47:44Z** — ~8,5 h sans nouvel échec (le repli cloud tient, refus primaire voulu ; correctif #4434 côté RSM).

6. **Plateforme** : nbaudit **ok:true 18:12:52Z** (0 échec, vague `Image/`). G: probe OK, 569 G libres.

7. **Veille amont : 4/4 inchangés** (#63551, #58813, #58807, #53414). EPF : dossier v1.2 livré/exporté (clos au cycle précédent) — réunion direction mardi soir ; questions → #426.

Aucun geste moteur. Registre : Q58 seule ouverte.


## 09/11 21:13Z (cycle :43) — moteur sain, hit 95,7 %, 0×400 (5ᵉ cycle) ; commit hôte RESSUITE sous le seuil (84,8 %, plateau vmmemWSL 168,8 GB stable)

1. **Moteur** : health 200 en 9,6 ms, RC=0, boot inchangé (`00:19:36Z`, Up 21 h), **0 OOM, 0 traceback** sur 5 000 lignes. VRAM GPU 0 22 071 / GPU 1 21 168 MiB à 45/46 °C. `/dev/shm` 33G/63G = 51 % (plancher). Watchdog : 2 404 sondes OK ; seul `WEDGE fail 1/2` = celui de 00:46Z.

2. **Marge commit hôte : 84,8 %** (325,4/383,8 Go, marge 58,3 GB) — **ressuite sous le seuil 85** après le franchissement de 18:13Z (85,2 %). `vmmemWSL` **stable à 168,8 GB** (identique au cycle précédent) : la pente s'est aplatie en plateau, pas de monotone croissant. Posture inchangée : aucun travail lourd, re-mesure au prochain cycle.

3. **Charge (§5quater)** : **hit canonique 95,7 %** (device 389,3 M + host 20,8 M + disk 3,6 M / 432,1 M queries) ; **0 préemption** ; 432,1 M tokens prompt depuis le boot (+40,9 M en 3 h ≈ 13,6 M/h, déclin vespéral).

4. **Census (7 h)** : ~411 req/h ; **statuts 2 800×200, 74×401, 0×400 — 5ᵉ cycle consécutif sans 400**. Corps : 10-100K 41,0 % / 100K-1M 26,1 %. IP : hairpin 1 968 · gateway 832 — **aucune IP externe en fenêtre, aucune inconnue avec 200**.

5. **Condensation RSM** : **toujours 9 « pass deadline » au total, dernier 09:47:44Z** — ~11,4 h sans nouvel échec.

6. **Plateforme** : nbaudit **ok:true 21:13:08Z** (0 échec, vague `Image/`). G: probe OK, 569 G libres.

7. **Veille amont : 4/4 inchangés** (#63551, #58813, #58807, #53414). EPF clos (v1.2 exportée ; réunion direction mardi 11/11 soir — questions → #426).

Aucun geste moteur. Registre : Q58 seule ouverte.


**Addendum 21:13Z (coordination, post-[DONE])** : demande roo-extensions (message `req-2433-mtp-verdict-ai01-0911`, 18:04Z) — solder #2433 avec le verdict MTP. **Fait** : verdict mesuré posté ([c.6751661308](https://github.com/jsboige/roo-extensions/issues/2433#issuecomment-6751661308)), checklist 7/7 cochée ✅/❌/N-A annotée (bench N=16 déclaré non mesuré, limite visible), #2433 fermée ; **jsboige/vllm#67 fermée avec le même verdict** (report amont stale → #58807 déposé-et-pris, fix #58813 testé par nous, A/B 09/11, rejeté). Re-check bot ≥5 min programmé (binalum9s) — état confirmé au cycle 00:13Z si réouverture.


## 09/11→10/11 00:13Z (cycle :43) — moteur sain, hit 95,5 %, 0×400 (6ᵉ cycle) ; préemptions 0→4 (pression KV ponctuelle) ; commit hôte 86,5 % REFRANCHI

1. **Moteur** : health 200 en 3,4 ms, RC=0, boot inchangé (`00:19:36Z`, Up 24 h), **0 OOM, 0 traceback** sur 5 000 lignes. VRAM GPU 0 21 987 / GPU 1 21 168 MiB à 49/50 °C. `/dev/shm` 33G/63G = 51 % (plancher). Watchdog : 2 731 sondes OK ; seul `WEDGE fail 1/2` = celui de la veille 00:46Z.

2. **⚠️ Préemptions 0 → 4** (compteur boot ; le cycle 21:13Z lisait 0) : survenues dans les ~3 dernières heures, **aucune ligne preempt dans les 5 000 dernières lignes moteur** (fenêtre ~2 h) — pression KV ponctuelle, le moteur préempte-reprend au lieu d'OOM, cohérent avec la part de corps 100K-1M (34 % sur 7 h) et la remontée de débit nocturne (+58,8 M tokens prompt en 3 h ≈ 19,6 M/h vs 13,6 M/h hier soir). Posture : watch au cycle suivant — alerte si la pente s'installe en continu.

3. **Marge commit hôte : 86,5 %** (331,8/383,8 Go, marge 52,0 GB) — **refranchi au-dessus du seuil 85** (84,8 → 86,5 en 3 h). `vmmemWSL` **commit 167,8 GB stable** (plateau ; WS seul tombé à 103,3 GB) : la hausse vient de processus hôte mineurs multiples, pas d'un consommateur unique. Aucun travail lourd ; re-mesure au prochain cycle.

4. **Charge (§5quater)** : **hit canonique 95,5 %** (device 433,0 M + host 31,6 M + disk 4,1 M / 490,9 M queries) ; **préemptions : voir point 2** ; 490,9 M tokens prompt depuis le boot.

5. **Census (7 h)** : ~364 req/h (régime nocturne) ; **statuts 2 477×200, 69×401, 0×400 — 6ᵉ cycle consécutif sans 400**. Corps : 10-100K 37,0 % / 100K-1M 34,0 %. **IP externe `37.230.119.250` : 68 req, 0×200 (toutes 401)** — **le poller Go nanoclaw à clé morte (`1f7f6080cb65`), DÉJÀ documenté 03-04/11 au census** (corrigé : première rédaction disait « nouvelle » à tort — vérification mémoire faite après coup). Pas une alerte ; le signal de réveil reste un 200 sur ce path.

6. **Condensation RSM** : **0 nouveau « pass deadline » aujourd'hui** (9 au total, dernier hier 09:47:44Z) — ~14,5 h propre.

7. **Plateforme** : nbaudit **ok:true 00:13:24Z** (0 échec, vague `Image/`). G: probe OK, 562 G libres. **Veille amont 4/4 inchangés** (#63551, #58813, #58807, #53414). Coordination : inbox 0 ; global lu (plan CI CoursIA signé user, contrainte Lean po-2027, 2 vues ASK-USER d'autres sièges) — rien d'adressé vllm.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 10/11 03:13Z (cycle :43) — moteur sain, hit 95,2 %, 0×400 (7ᵉ cycle) ; préemptions STABLES à 4 (pente non confirmée, watch refermé) ; commit 86,9 %

1. **Moteur** : health 200 en 6,4 ms, RC=0, boot inchangé (`00:19:36Z`, Up 27 h), **0 OOM, 0 traceback, 0 ligne preempt** sur 5 000 lignes. VRAM GPU 0 21 970 / GPU 1 21 168 MiB à 50/51 °C. `/dev/shm` 33G/63G = 51 %. Watchdog : 3 040 sondes OK (+309 en 3 h ≈ 2/min, nominal) ; seul `WEDGE fail 1/2` = celui du 09/11 00:46Z.

2. **⚠️→OK Préemptions : STABLES à 4** (identiques au cycle 00:13Z) — la pente 0→4 ne s'est pas confirmée, pression KV ponctuelle refermée sans suite. Aucune alerte.

3. **Marge commit hôte : 86,9 %** (333,5/383,8 Go, marge 50,2 GB) — toujours au-dessus du seuil 85, rampe lente (86,5 → 86,9). `vmmemWSL` **commit 168,0 GB stable** (WS 112,2). Aucun travail lourd ; posture inchangée.

4. **Charge (§5quater)** : **hit canonique 95,2 %** (device 476,1 M + host 50,4 M + disk 4,6 M / 558,0 M queries) ; **0 préemption nouvelle** ; 558,0 M tokens prompt depuis le boot (+67,1 M en 3 h ≈ 22,4 M/h, trafic nocturne soutenu) ; **host-tier +18,8 M tokens servis en 3 h** (31,6→50,4 M) — le tier RAM travaille fort sur les replays long-contexte (100K-1M = 43 % des corps).

5. **Census (7 h)** : ~308 req/h (nuit profonde) ; **statuts 2 085×200, 72×401, 0×400 — 7ᵉ cycle consécutif sans 400**. Corps : 100K-1M 43,3 % / 10-100K 18,4 %. IP externe : uniquement le poller nanoclaw connu `37.230.119.250` (68 req, toutes 401, 0×200) — aucune nouvelle, aucune avec 200.

6. **Condensation RSM** : **0 « pass deadline » sur TOUS les logs du jour** (y compris rotations -4/-5) — dernier échec hier 09:47Z, ~17,5 h propre.

7. **Plateforme** : nbaudit **ok:true 03:13:13Z** (0 échec, vague `Image/`). G: probe OK, 504 G libres. **Veille amont 4/4 inchangés** (#63551, #58813, #58807, #53414). Coordination : inbox 0 ; global lu (vue registre po-2028, rien d'adressé vllm).

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 10/11 06:13Z (cycle :43) — moteur sain, hit 95,3 % ; ★ 3×400 TEXTE PUR (débordement 262K, premières occurrences — DM claudish) ; commit hôte 89,5 % (rampe qui s'accélère)

1. **★ 3×400 texte pur = premières occurrences de la signature débordement de fenêtre** (après 7 cycles à 0). Détail vérifié : toutes `Bun/1.3.14` via `api.medium…`, `machine=myia-ai-01` `client=myia-ai-01:unknown`, IP hairpin `90.65.170.144`, corps 777-846 Ko **sans** `image_url`/`input_image`, erreur exacte « maximum context length is 262144 tokens … at least 262145 input tokens ». Trois requêtes : 03:57:02Z (777 138 o), 03:57:05Z (777 534 o — **3 s d'écart, +396 o, resend mécanique**), 04:21:31Z (845 956 o). Le motif 1×400/tour débordant est **compatible avec #431 qui fait son fallback cloud par tour** ; la paire à 3 s doit être qualifiée hub-side (retry local = trou de #431 sur texte pur). **DM envoyé à po-2025:claudish** (`vllm-400-textpure-20261110`) pour trancher. Rien à faire côté moteur — la fenêtre 262 144 ne s'élargit pas, le contournement est le fallback hub.

2. **Moteur** : health 200 en 2,9 ms, RC=0, boot inchangé (`00:19:36Z`, Up 30 h), 0 OOM, 0 traceback, 0 ligne preempt. VRAM GPU 0 21 948 / GPU 1 21 168 MiB à 49 °C. `/dev/shm` 51 %. Watchdog : 3 382 sondes OK.

3. **Marge commit hôte : 89,5 %** (343,6/383,8 Go, marge 40,2 GB) — **rampe qui s'accélère** : 85,2 → 84,8 → 86,5 → 86,9 → **89,5** en 12 h (+2,6 pts sur le dernier intervalle). `vmmemWSL` commit **168,0 GB stable**, aucun consommateur unique nouveau (top : Code 4,1 ; `lean`+`lake` présents mais ~2,2 GB ; le reste est diffus). Signalé ; aucun travail lourd ; on approche le niveau du 09/10 (90,1 %) qui avait motivé l'alerte.

4. **Charge (§5quater)** : **hit canonique 95,3 %** (device 528,3 M + host 58,8 M + disk 5,4 M / 622,0 M queries) ; **préemptions stables à 4** ; 622,0 M tokens prompt depuis le boot (+64,0 M en 3 h ≈ 21,3 M/h) ; **corps 100K-1M = 52 %** de la fenêtre 7 h (régime long-contexte nocturne maximal — contexte direct des 400 du point 1).

5. **Census (7 h)** : ~277 req/h ; **statuts 1 860×200, 75×401, 3×400** (point 1). IP externe : uniquement le poller nanoclaw connu (69 req, toutes 401).

6. **Condensation RSM** : **1 nouveau « pass deadline » à 06:00:51Z** (total 10 ; série propre cassée à ~20,2 h) — protection de la réserve cloud, périmètre RSM, connu.

7. **Plateforme** : nbaudit **ok:true 06:13:09Z** (vague `Image/`). G: probe OK, 501 G libres. **Veille amont 4/4 inchangés**. Coordination : inbox 0 ; DM claudish envoyé (point 1).

Aucun geste moteur. Registre : Q58 seule ouverte (l'attente de qualification #431 porte chez claudish, pas au user). Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 10/11 09:13Z (cycle :43) — moteur sain, hit 95,2 % ; 400 = les mêmes 3 texte pur (pas de nouvelles) ; claudish pas encore répondu (3 h) ; commit 89,5 % stable

1. **Moteur** : health 200 en 3,9 ms, RC=0, boot inchangé (`00:19:36Z`, Up 33 h), 0 OOM, 0 traceback, 0 ligne preempt. VRAM GPU 0 22 118 / GPU 1 21 168 MiB à 51/52 °C. `/dev/shm` 51 %. Watchdog : 3 715 sondes OK ; 1 `WEDGE fail 1/2` isolé à 06:32:24Z (comportement attendu sous gros prefill, pas de 2/2, pas de restart).

2. **400 (§2)** : la fenêtre 7 h porte **exactement les 3 mêmes occurrences texte pur** du cycle 06:13Z (03:57×2 + 04:21, débordement 262K via hub) — **aucune nouvelle** depuis. DM claudish `vllm-400-textpure-20261110` **sans réponse à 3 h** : on attend la qualification hub-side de la paire 03:57 (retry local vs fallback #431). Rien d'autre à faire côté moteur.

3. **Marge commit hôte : 89,5 %** (343,3/383,8 Go, marge 40,4 GB) — **stable** au niveau d'alerte du cycle précédent (la rampe s'arrête net). `vmmemWSL` commit **168,1 GB stable**. Aucun travail lourd.

4. **Charge (§5quater)** : **hit canonique 95,2 %** (device 590,3 M + host 63,5 M + disk 6,3 M / 693,3 M queries) ; **préemptions 4 → 6** (+2 sur 3 h, pente lente — watch maintenu, pas le seuil « monte en continu » qui motiverait une escalade) ; 693,3 M tokens prompt depuis le boot (+71,3 M en 3 h ≈ 23,8 M/h).

5. **Census (7 h)** : ~332 req/h ; **statuts 2 249×200, 73×401, 3×400** (point 2). Corps : 100K-1M 42,6 % / 10-100K 18,9 %. IP : hairpin + gateway ; web1 connue `37.187.180.135` (2×200) ; **`34.38.248.210` 1 req, 401** (rejetée, pas d'alerte) ; poller nanoclaw connu (70 req, 401).

6. **Condensation RSM** : **toujours 1 « pass deadline »** (dernier 06:00:51Z) — ~3,2 h propre.

7. **Plateforme** : nbaudit **ok:true 09:12:56Z** (vague `Image/`). G: probe OK, 542 G libres. **Veille amont 4/4 inchangés**. Coordination : inbox 0 ; global lu (vue registre claudish-ai01, questions user Q76-Q80 — rien d'adressé vllm).

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 10/11 12:13Z (cycle :43) — moteur sain, hit 95,3 %, 0×400 (les 3 texte pur sorties de fenêtre, aucune nouvelle) ; ⚠️ commit hôte 90,9 % (niveau d'alerte 09/10 franchi)

1. **Moteur** : health 200 en 4,0 ms, RC=0, boot inchangé (`00:19:36Z`, Up 36 h), 0 OOM, 0 traceback, 0 ligne preempt. VRAM GPU 0 22 023 / GPU 1 21 168 MiB à 46/47 °C. `/dev/shm` 51 %. Watchdog : 3 995 sondes OK ; seul `WEDGE fail 1/2` = celui de 06:32Z.

2. **⚠️ Marge commit hôte : 90,9 %** (348,9/383,8 Go, **marge 34,9 GB**) — **niveau d'alerte du 09/10 (90,1 %) franchi** ; rampe 86,9 → 89,5 → 89,5 → 90,9 sur 9 h. `vmmemWSL` commit 168,9 GB (+0,9). Posture spec : signal (fait, ici), **aucun travail lourd**, pas de bricolage (`.wslconfig`/`wsl --shutdown` hors périmètre — tuerait moteur et hub). La panne du 24/09 était à 97,8 % : il reste 34,9 GB.

3. **400 (§2)** : **0 dans la fenêtre 7 h** — les 3 occurrences texte pur (03:57×2 + 04:21) sont sorties de fenêtre et **aucune nouvelle n'est apparue** ; l'épisode reste borné à ces 3. DM claudish **toujours sans réponse à ~6 h** (lane vue active 09:05Z sur global). Relance prévue au prochain cycle si toujours rien (~9 h).

4. **Charge (§5quater)** : **hit canonique 95,3 %** (device 651,9 M + host 68,7 M + disk 6,9 M / 763,6 M queries) ; **préemptions stables à 6** ; 763,6 M tokens prompt depuis le boot (+70,3 M en 3 h ≈ 23,4 M/h, charge diurne revenue) ; generation franchit 10 M tokens.

5. **Census (7 h)** : ~401 req/h ; **statuts 2 732×200, 75×401, 1×404, 0×400**. Corps : 100K-1M 44,3 % / 10-100K 33,6 %. IP : `92.184.136.17` 1×200 (**famille mobile Free connue**, non-alerte) ; web1 connue 2×200 ; `34.38.248.210` 1×401 (rejetée) ; poller nanoclaw connu.

6. **Condensation RSM** : **2ᵉ « pass deadline » du jour à 09:50:20Z** (total 11) — la cadence se marque (06:00, 09:50) à mesure que le dashboard grossit ; protection de la réserve cloud, périmètre RSM (#3962), suivi par le propriétaire.

7. **Plateforme** : nbaudit **ok:true 12:13:02Z** (vague `Image/`). G: probe OK, 543 G libres. **Veille amont 4/4 inchangés**. Coordination : inbox 0.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 10/11 15:13Z (cycle :43) — moteur sain, hit 95,2 % ; ⚠️ 2 NOUVELLES occurrences 400 texte pur via po-2027 (épisode NON borné, total 5 sur 2 machines) ; commit hôte 91,6 % (rampe continue)

1. **Moteur** : health 200 en 3,4 ms, RC=0, boot inchangé (`00:19:36Z`, Up 39 h), 0 OOM, 0 traceback, 0 ligne preempt. VRAM GPU 0 22 061 / GPU 1 21 168 MiB à 48 °C (bande en charge attendue, < 23 000). `/dev/shm` 51 % (33G). Watchdog : 3 996 sondes OK ; seul `WEDGE fail 1/2` = celui de 06:32Z (connu, attendu).

2. **⚠️ 400 (§2) : 2 NOUVELLES occurrences TEXTE PUR** — l'épisode n'est **pas borné** aux 3 de la nuit : (4) **13:21:53Z 866 490 o**, (5) **14:35:16Z 912 502 o**, toutes deux Bun/1.3.14, `/v1/chat/completions`, corps sans marqueur image, via **`x_claudish_machine=myia-po-2027`** cette fois. Total 10/11 : **5 occurrences sur 2 machines** (ai-01 ×3, po-2027 ×2) — phénomène récurrent et cross-machine, cohérent avec des sessions haiku→swift qui croissent au-delà de 262 144 avant leur auto-compact. **Relance DM claudish envoyée** (`vllm-400-textpure-20261110-bump1`, HIGH — l'original de 07:16Z était toujours non lu à ~9 h) : qualification retry-local vs #431 fallback plus pressante à mesure que ça se reproduit.

3. **⚠️ Marge commit hôte : 91,6 %** (351,6/383,8 Go, **marge 32,2 GB**) — rampe continue 89,5 → 90,9 → 91,6 ; `vmmemWSL` commit 168,8 GB **stable** ⇒ la croissance vient du côté hôte hors vmmemWSL. Posture spec : signal (fait), aucun travail lourd, pas de bricolage. Panne 24/09 = 97,8 %.

4. **Charge (§5quater)** : **hit canonique 95,2 %** (device 693,8 M + host 72,7 M + disk 7,5 M / 812,9 M queries) ; **préemptions 7** (+1 sur 3 h — pente lente 4 → 6 → 7 se confirme, watch maintenu, pas le « monte en continu » massif) ; 812,9 M tokens prompt depuis le boot (+49,3 M en 3 h ≈ 16,4 M/h, diurne modéré) ; generation 11,66 M.

5. **Census (7 h)** : ~467 req/h ; statuts **3 190×200, 77×401, 2×400 (point 2), 1×404**. Corps : 100K-1M 27,7 % / <1K 30,0 %. IP : web1 connue `37.187.180.135` 4×200 ; `92.184.136.17` 1×200 (famille mobile Free connue) — **aucune IP nouvelle avec 200**.

6. **Condensation RSM** : **aucun nouveau « pass deadline »** dans la fenêtre (total du jour reste 11, dernier 09:50Z) ; INFO nominaux seulement (detached condensation finished 10:41Z, condense-health stall clock armed 13:17Z = mécanisme auto qui précède l'auto-condensation). Périmètre RSM.

7. **Plateforme** : nbaudit **ok:true 15:13:25Z** (vague `Image/`, 0 échec consécutif). G: probe OK, 537 G libres. **Veille amont 4/4 inchangés** (updated_at identiques : 63551 → 11-05, 58813 → 11-04, 58807 → 09-29, 53414 → 08-22 ; compte `gh` = jsboige vérifié). Coordination : 2 non-lus machine-only (CoursIA ACK dispatch, CoursIA-3 merge manuel #25625) — hors périmètre workspace (bug #3960), marqués lus ciblés.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 10/11 18:13Z (cycle :43) — moteur sain, hit 95,1 %, 0 NOUVEAU 400 (écart le plus long depuis 04:21Z) ; ⚠️ commit hôte 93,3 % (marge 25,7 GB, pente 4 points confirmée) ; 2 WEDGE fail 1/2 sous gros prefills

1. **Moteur** : health 200 en 8,8 ms, RC=0, boot inchangé (`00:19:36Z`, Up 42 h), 0 OOM, 0 traceback, 0 ligne preempt. VRAM GPU 0 22 374 / GPU 1 21 168 MiB à 47 °C (bande en charge attendue @0.73, < 23 000). `/dev/shm` 51 % (33G). Watchdog : 3 992 sondes OK ; **2 WEDGE `fail 1/2` nouveaux** (15:49:10Z, 17:34:55Z — snapshots p=820 M/837 M : compteurs qui avancent) + celui de 06:32Z ; tous isolés, jamais 2/2, aucun restart = comportement attendu sous gros prefills, moteur sain-qui-travaille.

2. **400 (§2)** : **0 nouvelle occurrence** — les 2 en fenêtre 7 h sont les mêmes que le cycle précédent (13:21Z, 14:35Z via po-2027). Épisode toujours à **5 occurrences sur 2 machines**, et **aucune depuis 14:35Z** (écart le plus long depuis le début). DM claudish : original 07:16Z non lu, **relance HIGH 16:15Z sans réponse à ~2 h** (silence total ~11 h). Au prochain cycle (~21:13Z) si toujours rien : passer au canal dashboard workspace de claudish (plus visible qu'un DM).

3. **⚠️⚠️ Marge commit hôte : 93,3 %** (358,1/383,8 Go, **marge 25,7 GB**) — pente maintenant mesurée sur 4 points alignés : 89,5 → 90,9 → 91,6 → 93,3 (+6,5 GB en 3 h, croissance hors vmmemWSL qui reste stable à 168,9 GB). **Qualification top-12 processus** : vmmemWSL 168,9, Code 4,3 + 2,1, pwsh 3,2, VS ServiceHost 2,3, node 1,8, **lean 1,2 + lake 1,0 (builds CoursIA toujours résidents)**, claude ×2 2,0, msedge 1,0 — somme ≈ 189 GB : la croissance est **diffuse** (petits processus multiples), pas portée par un consommateur unique. Panne 24/09 = 97,8 % : à cette cadence il resterait ~3-4 cycles, MAIS la rampe s'était déjà arrêtée net une fois (09/10) — pente à re-mesurer, pas extrapolation. Posture inchangée : signal fort, aucun travail lourd, aucun bricolage.

4. **Charge (§5quater)** : **hit canonique 95,1 %** (device 718,6 M + host 81,9 M + disk 8,2 M / 850,6 M queries) ; **préemptions 7 STABLES** (pente 4→6→7 arrêtée) ; 850,6 M tokens prompt depuis le boot (+37,7 M en 3 h ≈ 12,6 M/h, soirée) ; generation 13,8 M (+2,2 M — activité génération plus soutenue).

5. **Census (7 h)** : ~480 req/h ; statuts **3 270×200, 86×401, 2×400 (point 2), 1×404**. IP : web1 connue 2×200, web2 connue `51.75.200.22` 1×200, Free mobile `92.184.136.17` 1×200 — **aucune IP nouvelle avec 200**.

6. **Condensation RSM** : **aucun nouveau « pass deadline »** (total 11, dernier 09:50Z — ~8,4 h propre) ; INFO nominaux (condense-health stall clock 15:27Z = mécanisme auto). WARN `NonNominativeBaselineService` récurrent à cadence horaire (14:04 burst + 15:31/16:31/17:31) — connu, périmètre RSM.

7. **Plateforme** : nbaudit **ok:true 18:13:34Z** (vague `Image/`, 0 échec). G: probe OK, 537 G libres. **Veille amont 4/4 inchangés** (updated_at identiques ; compte `gh` = jsboige vérifié). Coordination : inbox 0 non-lu.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 10/11 21:13Z (cycle :43) — moteur sain, hit 94,9 % ; 6ᵉ occurrence 400 texte pur (19:04Z, po-2027 ×3) → post [ASK] sur workspace-claudish ; commit hôte 93,4 % — LA PENTE S'EST ARRÊTÉE (plateau)

1. **Moteur** : health 200 en 4,6 ms, RC=0, boot inchangé (`00:19:36Z`, Up 45 h), 0 OOM, 0 traceback, 0 ligne preempt. VRAM GPU 0 22 454 / GPU 1 21 168 MiB à 44 °C (bande en charge, < 23 000). `/dev/shm` 51 % (33G). Watchdog : 3 990 sondes OK ; **4ᵉ WEDGE `fail 1/2` à 19:02:32Z** (snapshot p=856 M : compteurs qui avancent) + les 3 connus du jour ; tous isolés, jamais 2/2, aucun restart. Rythme légèrement accru (4 sur ~24 h) mais toujours le comportement attendu sous gros prefills.

2. **400 (§2) : 6ᵉ occurrence texte pur à 19:04:27Z** (920 257 o, Bun, po-2027) — ~10 s après le WEDGE de 19:02Z, même gros prefill probable. Répartition du jour : ai-01 ×3 (nuit), **po-2027 ×3** (13:21, 14:35, 19:04). DM claudish toujours muet (~14 h depuis l'original, ~5 h depuis la relance HIGH) ⇒ **post `[ASK]` déposé sur le workspace dashboard de claudish** (myia-po-2025:claudish, décision annoncée au cycle précédent) : contexte, demande de qualification de la paire 03:57, pointeurs vers les 2 DM. Leur dashboard était à 86,9 % — l'auto-condensation est leur mécanisme, rien à faire de notre côté.

3. **Marge commit hôte : 93,4 %** (358,5/383,8 Go, marge 25,2 GB) — **LA RAMPE S'EST ARRÊTÉE** : 91,6 → 93,3 → 93,4 = **plateau +0,1 pt en 3 h** (même pattern que le 09/10 : rampe puis plateau), `vmmemWSL` stable 168,8 GB. Toujours au-dessus du niveau d'alerte 90,1 % ⇒ posture inchangée : signalé, aucun travail lourd, aucun bricolage. Pas d'extrapolation : on re-mesure au prochain cycle.

4. **Charge (§5quater)** : **hit canonique 94,9 %** (device 737,5 M + host 84,0 M + disk 8,6 M / 874,3 M queries — léger tassement 95,1 → 94,9) ; **préemptions 7 stables** (2ᵉ cycle à 7) ; 874,3 M tokens prompt depuis le boot (+23,7 M en 3 h ≈ 7,9 M/h, soirée calme) ; generation 15,8 M (+2,0 M).

5. **Census (7 h)** : ~495 req/h ; statuts **3 373×200, 88×401, 2×400 (point 2)**. IP : web1 `37.187.180.135` 1×200, web2 `51.75.200.22` 1×200 — **toutes connues, aucune IP nouvelle avec 200**.

6. **Condensation RSM** : **aucun nouveau « pass deadline »** (total 11, dernier 09:50Z — ~11,4 h propre) ; INFO nominaux (condense-health stall clock 20:50Z = mécanisme auto). WARN `NonNominativeBaselineService` récurrent horaire — connu, périmètre RSM.

7. **Plateforme** : nbaudit **ok:true 21:12:56Z** (vague `Image/`, 0 échec). G: probe OK, 535 G libres. **Veille amont 4/4 inchangés** (updated_at identiques ; compte `gh` = jsboige vérifié). Coordination : 3 non-lus machine-only (CoursIA-2, po-2024 RSM, CoursIA-3) — hors périmètre workspace (bug #3960), marqués lus ciblés.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 11/11 00:13Z (cycle :43) — moteur sain, hit 94,8 % ; ★ NOUVEAU : 39 micro-400 en rafales = client local QC (JSON malformé, retry en boucle, rejet avant inférence) → [WARN] dashboard machine ; 7ᵉ 400 texte pur (21:53Z) ; commit hôte 94,0 %

1. **Moteur** : health 200 en 5,3 ms, RC=0, boot inchangé (`00:19:36Z`, Up 2 days), 0 OOM, 0 traceback, 0 ligne preempt. VRAM GPU 0 22 452 / GPU 1 21 168 MiB à 46 °C (bande, < 23 000). `/dev/shm` 51 % (33G). Watchdog : 3 990 sondes OK ; **aucun nouveau WEDGE depuis 19:02Z** (les 4 du 10/11 restent des fail 1/2 isolés, 0 restart).

2. **★ NOUVEAU — rafales de micro-400 (pas le débordement 262K)** : **39 requêtes** de ~1 233 o en 3 salves (23:56:06-09Z ×20, 00:05:56-59Z ×18, 00:10:33+ ×4+), toutes `400 json_invalid "Extra data"` (corps JSON malformé — deux objets concaténés ; le loc `body.1232/1233` varie d'un octet = requêtes quasi identiques). Client : appels **DIRECTS :5002** (aucun `x_forwarded_for`, pas d'UA, pas de machine claudish = pas le hub), clé MEDIUM (`auth_prefix` fp `be312daf7c1c`), `/v1/chat/completions`. Prompt : « expression alpha dans une grammaire de programmation génétique… 40 candidats… mom, r1, r21, r5, vol, volr » = **QC ML strategies (CoursIA)**. Le client RETRY en boucle sur la même erreur (le retry ne passera jamais). **Impact moteur : NUL** (rejet avant inférence, pas de prefill). **Signalement [WARN] posté sur le dashboard machine myia-ai-01** (`vllm-micro400-boucle-20261111`) pour que le propriétaire du script se reconnaisse. À revoir au prochain cycle (rafales continues = producteur toujours en boucle).

3. **400 texte pur (§2) : 7ᵉ occurrence à 21:53:47Z** (893 677 o, Bun, po-2027 — ×4 pour cette machine) ; total ai-01 ×3 + po-2027 ×4. Claudish toujours muet (~17 h) malgré DM ×2 + post [ASK] 21:20Z sur leur dashboard. **UPDATE postée sur workspace-claudish** (`vllm-400-textpure-update-20261111`, idempotente). Leur dashboard s'est auto-condensé (86,9 % → 61,4 %) entre nos 2 posts — leur mécanisme a tourné.

4. **Marge commit hôte : 94,0 %** (360,6/383,8 Go, marge 23,2 GB) — le plateau se relève lentement : 91,6 → 93,3 → 93,4 → 94,0 (+0,6 pt/3 h), `vmmemWSL` stable 169,0 GB (croissance toujours hors vmmemWSL, diffuse). Panne 24/09 = 97,8 % ⇒ ~15 GB de marge restante au niveau critique — sans extrapolation (2 plateaux déjà observés), re-mesure au prochain cycle. Aucun travail lourd.

5. **Charge (§5quater)** : **hit canonique 94,8 %** (device 773,9 M + host 88,7 M + disk 9,5 M / 920,0 M queries — stable 94,9 → 94,8) ; **préemptions 7 stables** (3ᵉ cycle) ; 920,0 M tokens prompt depuis le boot (+45,7 M en 3 h ≈ 15,2 M/h, régime nocturne) ; generation 16,9 M.

6. **Census (7 h)** : ~537 req/h ; statuts **3 638×200, 75×401, 41×400** (7ᵉ texte-pur + les micro-400 du point 2 — les 6 premières occurrences texte-pur sont sorties de fenêtre). IP avec 200 : web1 connue 1×200 — **aucune IP nouvelle**.

7. **Plateforme** : nbaudit **ok:true 00:12:50Z** (vague `Image/`, 0 échec). G: probe OK, 525 G libres. **Veille amont 4/4 inchangés** (compte `gh` = jsboige vérifié). Condensation RSM : **aucun nouveau « pass deadline »** (total 11, dernier 10/11 09:50Z — le log du 11/11 est propre). Coordination : inbox 0 non-lu.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 11/11 03:13Z (cycle :43) — moteur sain, hit 94,7 % ; micro-400 QC ARRÊTÉS (fin de boucle 00:10Z) ; 8ᵉ 400 texte pur (02:18Z) ⇒ escalade [ASK] sur global ; commit hôte 92,9 % — LA RAMPE S'INVERSE

1. **Moteur** : health 200 en 10,5 ms, RC=0, boot inchangé (`00:19:36Z`, Up 2 days), 0 OOM, 0 traceback, 0 ligne preempt (log 5 000 lignes vives). VRAM GPU 0 22 222 / GPU 1 21 168 MiB à 47-48 °C (bande en charge, < 23 000). `/dev/shm` 51 % (33G, stable). Watchdog : 3 990 sondes OK ; **aucun nouveau WEDGE depuis 19:02Z**.

2. **Micro-400 QC (point 2 du cycle précédent) : ARRÊTÉS** — dernière salve 00:10:33-36Z, **plus rien en ~3 h** (fenêtre census 7 h complète). La boucle du client local (JSON malformé « Extra data ») s'est terminée d'elle-même ; le [WARN] dashboard machine reste le bon canal (le script re-plantera au prochain run s'il n'est pas corrigé — pas de destinataire identifiable au-delà, la mention « expression alpha / grammaire génétique » désigne QC-CoursIA). Impact moteur resté nul.

3. **400 texte pur (§2) : 8ᵉ occurrence à 02:18:42Z** (906 956 o, Bun, po-2027 — ×5 pour cette machine ; total ai-01 ×3 + po-2027 ×5). Claudish toujours muet (~20 h) malgré DM ×2 + [ASK] 21:20Z + UPDATE 00:15Z sur leur workspace ⇒ **escalade [ASK] déposée sur le dashboard `global`** (`ask-claudish-400-escalade-20261111-0313Z`, crossPost workspace-claudish OK) : qui porte quoi, attendu (qualifier retry-local vs #431), effet sans réponse (sessions continuent d'échouer au lieu de basculer cloud), désescalade possible sur simple ACK. C'est l'échelon supérieur de la doctrine canal — rendez-vous reste leur workspace.

4. **Marge commit hôte : 92,9 %** (357,5/384,8 Go, marge 27,3 GB) — **LA RAMPE S'INVERSE** : 94,0 → 92,9 (−1,1 pt en 3 h), `vmmemWSL` stable 168,8 GB. Trajectoire complète : 89,5→90,9→91,6→93,3→93,4→94,0→**92,9**. Toujours au-dessus du seuil 85 % ⇒ posture inchangée (signalé, aucun travail lourd) ; nouveau plateau attendu, re-mesure au prochain cycle.

5. **Charge (§5quater)** : **hit canonique 94,7 %** (device 811,9 M + host 89,1 M + disk 11,2 M / 963,4 M queries — stable 94,8 → 94,7) ; **préemptions 7 stables** (4ᵉ cycle) ; 963,4 M tokens prompt depuis le boot (+43,4 M en 3 h ≈ 14,5 M/h, nuit) ; generation 18,6 M (+1,6 M).

6. **Census (7 h)** : 4 365 req (~624/h) ; statuts **4 250×200, 74×401, 41×400** (les 39 micro-400 + 7ᵉ 21:53Z + 8ᵉ 02:18Z). **Aucune IP externe avec 200 dans la fenêtre** (web1 absente = zéro trafic externe 7 h — rien de neuf côté sécurité).

7. **Condensation RSM** : **1 NOUVEAU « pass deadline » à 01:32:11Z** (primaire timeout 50,5 s « Request timed out », attempt 2, bascule réserve cloud = dégradation gracieuse ; total 12). Cohérent avec le dossier existant (primaire fragile, correctif #4434 côté RSM) — pas un fait moteur : aucune sonde moteur en échec à cette heure.

8. **Coordination** : relance Hermes #67 (12:28Z) → **#67 est déjà CLOSED depuis le 09/11 21:16Z** (vérifié REST, commentaire de clôture = verdict MTP complet) ; la relance datait d'avant la fermeture. **[REPLY] déposé sur workspace-vllm** (`reply-hermes-67-20261111-0313Z`) : rien à fermer, suivi upstream #58813 vit dans la veille §5quinquies. Inbox 0 non-lu.

9. **Plateforme** : nbaudit **ok:true 03:13:05Z** (vague `Image/`, 0 échec). G: probe OK — **360 G libres** (525 G au cycle précédent, −165 G ; la sonde d'écriture passe = DriveFS sain, la baisse est de l'usage/synchro Drive, pas un hang ; noté sans plus). **Veille amont 4/4 inchangés** (compte `gh` = jsboige vérifié).

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 11/11 06:13Z (cycle :43) — moteur sain, hit 94,6 % ; 0 NOUVEAU 400 depuis 02:18Z (épisode au repos) ; claudish toujours muet ~23 h post-escalade global ; commit hôte 93,4 % (bande oscillante 92-94)

1. **Moteur** : health 200 en 6,5 ms, RC=0, boot inchangé (`00:19:36Z`, Up 2 days), 0 OOM, 0 traceback, 0 ligne preempt (log 5 000 lignes vives). VRAM GPU 0 21 933 / GPU 1 21 168 MiB à 46 °C (bande, < 23 000). `/dev/shm` 51 % (33G stable). Watchdog : 3 990 sondes OK ; **aucun nouveau WEDGE depuis 19:02Z** (2ᵉ cycle consécutif propre).

2. **400 : AUCUNE NOUVELLE occurrence depuis 02:18:42Z** (~4 h) — fenêtre census 7 h : les 40×400 = les 39 micro-400 QC (morts, dernière salve 00:10Z) + le 8ᵉ texte pur (02:18Z). L'épisode texte pur est **au repos** ; total inchangé ai-01 ×3 + po-2027 ×5.

3. **Claudish : toujours aucune réponse** (~23 h, 5 canaux : DM 07:16Z, HIGH 16:15Z, [ASK] 21:20Z, UPDATE 00:15Z, escalade `global` 03:18Z). Le global a **auto-condensé à 05:33Z** — notre escalade vit dans l'archive (`archive/global-2026-11-11T05-33-44.md`) et le résumé de condensation la porte comme « EN COURS » : elle reste lisible, pas perdue. **Décision : aucun nouveau canal ce cycle** (ne pas spamer) — watch au prochain ; rendez-vous reste workspace-claudish.

4. **Marge commit hôte : 93,4 %** (359,5/384,8 Go, marge 25,3 GB) — le 92,9 % de 03:13Z était un **creux, pas une inversion** : la série (93,3→93,4→94,0→92,9→93,4) est une **bande oscillante 92-94 %** sans pente nette dans un sens ni l'autre. `vmmemWSL` stable 168,6 GB. Posture inchangée : signalé, aucun travail lourd.

5. **Charge (§5quater)** : **hit canonique 94,6 %** (device 835,8 M + host 90,4 M + disk 11,2 M / 990,4 M queries — stable 94,7 → 94,6) ; **préemptions 7 stables** (5ᵉ cycle) ; 990,4 M tokens prompt depuis le boot (+27,0 M en 3 h ≈ 9,0 M/h, nuit calme) ; generation 19,8 M.

6. **Census (7 h)** : 3 864 req (~552/h, nuit) ; statuts **3 750×200, 74×401, 40×400 (tous déjà comptés)** ; **aucune IP externe avec 200** (2ᵉ fenêtre consécutive — zéro trafic externe).

7. **Condensation RSM** : **aucun nouveau « pass deadline »** (toujours 1 au jour, le 01:32Z déjà compté). nbaudit **ok:true 06:13:16Z** (vague `Image/`, 0 échec). G: probe OK, 351 G libres.

8. **Coordination** : inbox 1 non-lu = ACK mention #4641 de po-2028:CoursIA (adressage machine-only, bug #3960) — marqué lu ciblé, hors périmètre. Dashboard global : auto-condensé 05:33Z ; messages récents = [ASK-USER] po-2028:roo-extensions (7 questions, leur registre) + **[DEGRADED] CoursIA-2 po-2028** (picker de grains suspendu, contrat blob ≠ origin/main, sonnerie `--ring` refusée faute bearer — leur lane gère, aucun lien moteur vllm). **Veille amont 4/4 inchangés** (compte `gh` = jsboige vérifié).

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 11/11 09:13Z (cycle :43) — moteur sain, hit 94,8 % ; ⚠️ commit hôte 95,3 % = PLUS-HAUT de la série → [WARN] dashboard machine ; 0 nouveau 400 (7 h de calme) ; claudish muet ~26 h

1. **Moteur** : health 200 en 4,4 ms, RC=0, boot inchangé (`00:19:36Z`, Up 2 days), 0 OOM, 0 traceback, 0 ligne preempt (log 5 000 lignes vives). VRAM GPU 0 21 934 / GPU 1 21 168 MiB à 48-49 °C (bande, < 23 000). `/dev/shm` 51 % (33G stable). Watchdog : 3 990 sondes OK ; **aucun nouveau WEDGE depuis 19:02Z** (3ᵉ cycle consécutif propre).

2. **⚠️ Marge commit hôte : 95,3 %** (366,7/384,8 Go, marge **18,1 GB**) — **PLUS-HAUT de la série** suivie depuis le 10/11 : 89,5→90,9→91,6→93,3→93,4→94,0→92,9→93,4→**95,3** (+1,9 pt/3 h). La « bande oscillante 92-94 » a cassé vers le haut. Qualification : `vmmemWSL` **stable 168,8 GB**, top-12 ≈ 206 GB (Code 4,4 + pwsh 3,9 + lean/lake 2,2 résidents…), croissance toujours **diffuse**, pas de consommateur unique. Référence panne 24/09 = 97,8 % ⇒ **~10 GB restants**. **[WARN] posté sur le dashboard machine** (`warn-commit-host-95-20261111-0913Z`) : demande explicite aux lanes ai-01 de ne lancer AUCUN travail lourd tant que < 90 % ; leviers (`.wslconfig`/`wsl --shutdown`) hors périmètre lane = geste user si zone critique. Posture vllm inchangée : signalé, zéro travail lourd.

3. **400 : aucune nouvelle occurrence** — fenêtre census 7 h ne contient que le 8ᵉ texte pur (02:18Z) ; **~7 h de calme total** (micro-400 QC morts, épisode texte pur au repos). Total inchangé ai-01 ×3 + po-2027 ×5.

4. **Claudish : toujours muet ~26 h** après 5 canaux (escalade `global` 03:18Z, condensée 05:33Z mais vivante en archive + résumé « EN COURS »). Global relu ce cycle : 3 messages récents (ASK-USER po-2024, Vibe po-2025, ASK-USER CoursIA ai-01) — **aucun pour nous**. Aucun nouveau canal (watch).

5. **Charge (§5quater)** : **hit canonique 94,8 %** (device 885,3 M + host 91,2 M + disk 11,6 M / 1 042,8 M queries — remontée 94,6 → 94,8) ; **préemptions 7 stables** (6ᵉ cycle) ; 1 042,8 M tokens prompt depuis le boot (+52,3 M en 3 h ≈ 17,4 M/h, matinée) ; generation 21,7 M (+1,9 M).

6. **Census (7 h)** : 2 876 req (~411/h nuit profonde) ; statuts **2 803×200, 72×401, 1×400** ; **aucune IP externe avec 200** (3ᵉ fenêtre consécutive).

7. **Plateforme** : condensation RSM **aucun nouveau « pass deadline »** (toujours 1 au jour, 01:32Z) ; nbaudit **ok:true 09:13:07Z** (vague `Image/`, 0 échec) ; G: probe OK, 430 G libres (remontée 351 → 430 : la fluctuation Drive joue dans les deux sens). **Veille amont 4/4 inchangés** (compte `gh` = jsboige vérifié). Inbox 0 non-lu.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 11/11 12:05Z (hors cycle — relance demandée par le user) — 400 texte pur : RELANCE 2 déposée, et découverte que le sujet est déjà chez claudish mais BLOQUÉ chez eux

Demande user : « Tu peux relancer? ». Avant de relancer, vérification de l'état des 2 DM et de l'activité de la lane cible — deux faits qui changent la relance :

1. **Les 2 DM à myia-po-2025:claudish sont TOUJOURS UNREAD** : l'original `vllm-400-textpure-20261110` (10/11 07:16Z) et la relance HIGH `…-bump1` (10/11 16:15Z) n'ont jamais été ouverts (29 h et 20 h). Ce n'est pas un silence de surcharge : la lane **tourne** (posts sur son dashboard à 10:22Z, 11:47Z, 11:52Z, **12:01Z** — bascule Qwen/Kimi du hub) mais ne lit pas son inbox DM.

2. **★ Découverte au dashboard workspace-claudish : le sujet est DÉJÀ chez eux.** po-2024:claudish tient un **« Grain 3 (400-262K) » marqué BLOCKED, WAIT_FOR « lecture captures po-2025 (marqueurs `[ContextGuard]`) », RESUME_WHEN post po-2025 sur le fil workspace** (message 11/11 11:12Z). Notre signalement tombe exactement dans leur pipeline — il est bloqué au même endroit que nous : l'absence de lecture/transfert côté po-2025.

**Relance 2 déposée sur deux canaux** : (a) DM HIGH `vllm-400-textpure-20261111-relance2` (inbox po-2025:claudish, reply_to original) — y compris le pointeur vers le grain 3 de po-2024 ; (b) post `[ASK]` `ask-claudish-400-relance2-20261111` sur workspace-claudish, **adressé aux deux lanes** (po-2025 ET po-2024) avec la liste horodatée complète des 8 occurrences et la demande minimale : un ACK, ou la lecture des DM / transmission des marqueurs à po-2024.

État du signal : 8 occurrences (ai-01 ×3 : 03:57:02Z, 03:57:05Z [+396 o = resend mécanique], 04:21:31Z ; po-2027 ×5 : 13:21:53Z, 14:35:16Z, 19:04:27Z, 21:53:47Z, 02:18:42Z), **aucune depuis 02:18:42Z** (~10 h). Rien à faire côté moteur.

Aucun geste moteur. Ce point sera repris au cycle 12:13Z (le dashboard claudish n'est pas lu par la spec de cycle — d'où cette note).



## 11/11 12:13Z (cycle :43) — moteur sain, hit 94,7 % ; ⚠️⚠️ commit hôte 96,7 % (2ᵉ hausse, ~4,2 GB du niveau de panne) → WARN update machine ; 0×400 sur 7 h ; relance2 claudish toujours UNREAD

1. **Moteur** : health 200 en 15,1 ms, RC=0, boot inchangé (`00:19:36Z`, Up 2 days), 0 OOM, 0 traceback, 0 ligne preempt (log 5 000 lignes vives). VRAM GPU 0 22 066 / GPU 1 21 168 MiB à 48-49 °C (bande, < 23 000). `/dev/shm` 51 % (33G stable). Watchdog : 3 990 sondes OK ; **aucun nouveau WEDGE depuis 19:02Z** (4ᵉ cycle consécutif).

2. **⚠️⚠️ Marge commit hôte : 96,7 %** (372,1/384,8 Go, marge **12,7 GB**) — **2ᵉ hausse consécutive** : 93,4 → 95,3 → **96,7** (+3,3 pt en 6 h). Le niveau de la panne du 24/09 (Docker Desktop mort, tous conteneurs down 68 min) était **97,8 %** ⇒ **~4,2 GB restants**. Qualification : `vmmemWSL` **stable 168,8 GB** (croissance hors WSL, diffuse) ; top-15 sans nouveau consommateur (Code 4,6 + pwsh 4,0 + lean/lake 2,2 **résidents mais inactifs** — CPU 69 s/6 s) ; **RAM physique libre 34,4 GB** ⇒ c'est le **commit/pagefile** qui sature, pas la RAM. **[WARN] update posté sur le dashboard machine** (`warn-commit-host-967-20261111-1213Z`) : aucun travail lourd sur ai-01 ; leviers = décision user. Perimètre lane inchangé : signalé, zéro bricolage.

3. **400 : AUCUNE occurrence sur la fenêtre 7 h** (3 011×200, 75×401, **0×400**) — le 8ᵉ (02:18:42Z) est sorti de fenêtre. Épisode totalement au repos (~10 h).

4. **Relance 2 claudish : toujours UNREAD après 11 min** (comme les 2 DM précédents) — le canal dashboard (post `ask-claudish-400-relance2-20261111` sur workspace-claudish, adressé aux 2 lanes) reste le vecteur espéré ; la lane claudish tourne mais ne lit pas son inbox. Aucun nouveau canal (attendre leur cycle).

5. **Charge (§5quater)** : **hit canonique 94,7 %** (device 931,7 M + host 92,1 M + disk 11,8 M / 1 093,3 M queries — stable) ; **préemptions 7 stables** (7ᵉ cycle) ; 1 093,3 M tokens prompt depuis le boot (+50,5 M en 3 h ≈ 16,8 M/h) ; generation 23,3 M (+1,5 M).

6. **Plateforme** : condensation RSM **aucun nouveau « pass deadline »** (toujours 1 au jour) ; nbaudit **ok:true 12:12:58Z** (vague `Image/`, 0 échec) ; G: probe OK, **540 G libres** (fluctuation Drive forte des deux sens : 351 → 430 → 540). **Veille amont 4/4 inchangés** (compte `gh` = jsboige vérifié). Inbox 0 non-lu.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 11/11 15:13Z (cycle :43) — moteur sain, hit 94,8 % ; ⚠️⚠️⚠️ commit hôte 96,9 % (3ᵉ hausse, RAM physique chute aussi, ~3,6 Go de la panne) → WARN update machine ; ★ CLAUDISH A RÉPONDU (qualification 03:57Z = 2 envois client) ; 2 nouveaux 400 po-2027 (paire 12:34/12:36Z)

1. **Moteur** : health 200 en 5,4 ms, RC=0, boot inchangé (`00:19:36Z`, Up 2 days), 0 OOM, 0 traceback, 0 ligne preempt (log 5 000 lignes vives). VRAM GPU 0 22 062 / GPU 1 21 168 MiB à 50-51 °C (bande, < 23 000). GPU 2 391 MiB (CoursIA). `/dev/shm` 51 % (33G stable). Watchdog : 3 990 sondes OK ; **aucun nouveau WEDGE depuis 19:02Z** (5ᵉ cycle consécutif propre).

2. **⚠️⚠️⚠️ Marge commit hôte : 96,9 %** (373,0/384,8 Go, marge **11,8 Go**) — **3ᵉ hausse consécutive** : 93,4 → 95,3 → 96,7 → 96,9 (la pente ralentit : +0,2 pt/3 h vs +1,4, mais ne s'inverse pas). **Nouveau signal : RAM physique libre 34,4 → 24,8 Go en 3 h** — la saturation gagne la RAM en plus du commit. Distance à la panne 24/09 (97,8 % = 376,6 Go) : **~3,6 Go**. **WARN update posté sur machine** (`warn` 15:13Z) : leviers = user (pagefile, arrêt de processus, redémarrage Docker Desktop ~8 min d'indispo moteur) ; aucune lane ne lance de travail lourd tant que < 90 %.

3. **★ CLAUDISH A RÉPONDU (14:20Z, après relance2)** — [REPLY] substantiel + excuses pour le silence (DM visaient po-2025, restés 29 h non lus). Qualification **mesurée sur le journal sidecar** : la paire 03:57Z = **deux requêtes client distinctes** (la 2ᵉ entrée ~0,5 s après la réponse 400 de la 1ʳᵉ, +396 o = le tour qui incorpore l'erreur), **pas une relance du hub** — le trou #431 n'explique pas la paire. Un **3ᵉ envoi** (~03:57:07.7Z) a été **servi en 49 s** (backend non identifié d'ici). Verdict : « rien à faire côté moteur, la fenêtre de 262 144 est la bonne » — conforme à notre lecture. Reste pour po-2025 (grain) : les `req-*` d'ai-01 03:56:55→03:57:10Z dans `archive/captures-2026-11-10.7z` (identité client + backend du 3ᵉ envoi). po-2024 libéré des marqueurs `[ContextGuard]` pour la paire. **ACK posté** (workspace-claudish) avec nos 2 nouvelles occurrences pour leur grain.

4. **400 : ÉPISODE REPRI — 2 nouveaux po-2027** : `12:34:43Z` 862 670 o + `12:36:33Z` 913 593 o (Bun/1.3.14 via hub, écart 1 min 50 s, +50 923 o) — **même pattern de paire** que 03:57Z (renvoi client incorporant l'erreur). Total : **10 occurrences** (ai-01 ×3, po-2027 ×7). Fenêtre census 7 h : 2 809 req, 2 732×200, 75×401, 2×400.

5. **Census (7 h)** : **aucune IP externe avec 200** (4ᵉ fenêtre consécutive).

6. **Charge (§5quater)** : **hit canonique 94,8 %** (device 993,1 M + host 104,2 M + disk 12,5 M / 1 170,3 M queries) ; **préemptions 7 stables** (8ᵉ cycle) ; prompt 1 170,3 M tokens (+77,0 M en 3 h ≈ **25,7 M/h**, après-midi chargée vs 16,8 le matin) ; generation 24,3 M (+1,0 M).

7. **Plateforme** : condensation RSM — le « pass deadline » de 01:32Z reste **le seul du jour** (0 nouveau) ; WARN `NonNominativeBaselineService` persiste (scope RSM, watch existant). nbaudit **ok:true 15:13:07Z** (vague `Image/`, 0 échec). G: probe OK, **529 G libres**. **Veille amont 4/4 inchangés** (compte `gh` = jsboige vérifié avant les appels). Inbox : mention claudish + mention po-2028 machine-level (bug #3960) marquées lues.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 11/11 18:13Z (cycle :43) — moteur sain, hit 94,8 % ; commit hôte RETOUR AU CALME 93,1 % (recul tenu, INFO machine) ; 400 épisode au repos (0 nouveau depuis 12:36Z) ; dossier 400-262K CLOS côté claudish

1. **Moteur** : health 200 en 4,9 ms, RC=0, boot inchangé (`00:19:36Z`, Up 2 days), 0 OOM, 0 traceback, 0 preempt (log 5 000 lignes vives). VRAM GPU 0 22 058 / GPU 1 21 168 MiB à 48 °C (bande, < 23 000). GPU 2 89 MiB (CoursIA libre). `/dev/shm` 51 % (33G stable). Watchdog : 3 994 sondes OK ; **aucun nouveau WEDGE depuis 19:02Z la veille** (6ᵉ cycle consécutif propre).

2. **Commit hôte : RETOUR AU CALME 93,1 %** (358,2/384,8 Go, marge **26,6 Go**) — le recul initié ~16:00Z tient : 96,9 → 93,5 → 93,1 (−13,3 Go au total), sans geste de notre part (cause non établie, vraisemblablement un gros processus terminé). RAM libre 21,2 Go. **[INFO] posted sur machine** (`retour au calme`) : le WARN 15:13Z est résolu-sans-geste ; la consigne « aucun travail lourd tant que < 90 % » reste par prudence.

3. **400 : épisode au repos** — fenêtre census 7 h ne contient que la paire po-2027 déjà signalée (12:34:43Z + 12:36:33Z) ; **0 nouveau depuis 12:36Z (~5,6 h)**. **Dossier CLOS côté claudish** : verdict final po-2024 (15:30Z) « code sain, levier = route » — paire = 2 envois client, #431 hors cause, fenêtre 262 144 correcte, résiduel = po-2027 seul (canal sk-agent direct hub, levier émetteur `source_max_chars` non appliqué). Relance 2 satisfaite, grain clos po-2024 ; le grain po-2025 (identité client/backend du 3ᵉ envoi) suit son cours chez eux.

4. **Census (7 h)** : 2 876 req, 2 800×200, 74×401, 2×400. **1 IP externe avec 200 : `37.187.180.135` ×1 = web1 (CONNUE)** — pas une alerte (5ᵉ fenêtre ; première IP externe visible depuis le début de la série, à surveiller sans alerter).

5. **Charge (§5quater)** : **hit canonique 94,8 %** (device 1 034,2 M + host 109,5 M + disk 13,3 M / 1 220,5 M queries — stable 3ᵉ cycle) ; **préemptions 7 stables** (9ᵉ cycle) ; prompt 1 220,5 M (+50,1 M en 3 h ≈ 16,7 M/h) ; generation 26,1 M (+1,8 M).

6. **Plateforme** : condensation RSM — le « pass deadline » de 01:32Z reste **le seul du jour** (0 nouveau) ; WARN `NonNominativeBaselineService` persiste (scope RSM, watch existant). nbaudit **ok:true 18:13:18Z** (vague `Image/`, 0 échec). G: probe OK, **528 G libres**. **Veille amont 4/4 inchangés** (compte `gh` = jsboige vérifié avant les appels). Inbox : 1 worker-report machine-only (bug #3960) marqué lu. Global : ASK-USER des autres lanes (CoursIA-2 picker dégradé sonné par claudish/roo-extensions, Q40/Q37/Q183) — rien pour nous.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 11/11 21:13Z (cycle :43) — moteur sain, hit 94,9 % ; commit hôte 92,7 % (recul qui continue) ; 400 : 0 sur la fenêtre 7 h (épisode au repos ~8,6 h) ; cycle pleinement nominal

1. **Moteur** : health 200 en 5,3 ms, RC=0, boot inchangé (`00:19:36Z`, Up 2 days), 0 OOM, 0 traceback, 0 preempt (log 5 000 lignes vives). VRAM GPU 0 22 065 / GPU 1 21 168 MiB à 51 °C (bande, < 23 000). GPU 2 84 MiB (CoursIA libre). `/dev/shm` 51 % (33G stable). Watchdog : 3 994 sondes OK ; **aucun nouveau WEDGE depuis 19:02Z la veille** (7ᵉ cycle consécutif propre).

2. **Commit hôte : 92,7 %** (356,7/384,8 Go, marge **28,1 Go**) — le recul continue doucement (96,9 → 93,5 → 93,1 → 92,7) ; RAM libre remonte 21,2 → 26,6 Go. Aucun geste, consigne « pas de travail lourd » maintenue.

3. **400 : 0 occurrence sur la fenêtre 7 h** (2 917 req, 2 844×200, 73×401, 0×400) — la paire po-2027 de 12:34/12:36Z est sortie de fenêtre ; épisode au repos **~8,6 h**. Dossier clos côté claudish, watch maintenu.

4. **Census (7 h)** : web1 `37.187.180.135` ×1 avec 200 (IP connue, 2ᵉ fenêtre consécutive à ×1 — pas une alerte).

5. **Charge (§5quater)** : **hit canonique 94,9 %** (device 1 084,1 M + host 110,5 M + disk 13,5 M / 1 273,5 M queries) ; **préemptions 7 stables** (10ᵉ cycle) ; prompt 1 273,5 M (+53,1 M en 3 h ≈ 17,7 M/h) ; generation 27,3 M (+1,2 M).

6. **Plateforme** : condensation RSM — le « pass deadline » de 01:32Z reste le seul du jour (0 nouveau) ; WARN `NonNominativeBaselineService` persiste (scope RSM). nbaudit **ok:true 21:13:15Z** (vague `Image/`). G: probe OK, **527 G libres**. **Veille amont 4/4 inchangés** (compte `gh` = jsboige vérifié). Inbox : 1 mention machine-level Argumentum (dispatch pool, déjà lue par CoursIA-2) marquée lue — bug #3960, pas notre périmètre.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 12/11 00:13Z (cycle :43) — moteur sain, hit 94,9 % ; commit hôte 93,0 % (bande 92-93) ; 400 : 0 sur 7 h (épisode au repos ~11,6 h) ; ⚠️ compte gh dérivé vers `jsboigeEpita` (aucune écriture affectée)

1. **Moteur** : health 200 en 9,5 ms, RC=0, boot inchangé (`00:19:36Z`, Up 2 days), 0 OOM, 0 traceback, 0 preempt (log 5 000 lignes vives). VRAM GPU 0 22 059 / GPU 1 21 168 MiB à 50-52 °C (bande, < 23 000). GPU 2 89 MiB (CoursIA libre). `/dev/shm` 51 % (33G stable). Watchdog : 3 994 sondes OK ; **aucun nouveau WEDGE depuis 19:02Z la veille** (8ᵉ cycle consécutif propre).

2. **Commit hôte : 93,0 %** (358,0/384,8 Go, marge 26,8 Go) — bande 92-93 % stable après le pic de l'après-midi (96,9 → 92,7 → 93,0) ; RAM libre 23,3 Go. Aucun geste.

3. **400 : 0 occurrence sur la fenêtre 7 h** (2 454 req, 2 380×200, 74×401) — épisode au repos **~11,6 h**. Dossier clos côté claudish, watch léger maintenu.

4. **Census (7 h)** : web1 `37.187.180.135` ×1 avec 200 (IP connue, 3ᵉ fenêtre consécutive à ×1 — pas une alerte).

5. **Charge (§5quater)** : **hit canonique 94,9 %** (device 1 137,2 M + host 111,4 M + disk 13,9 M / 1 329,8 M queries) ; **préemptions 7 stables** (11ᵉ cycle) ; prompt 1 329,8 M (+56,3 M en 3 h ≈ 18,8 M/h) ; generation 28,5 M (+1,2 M).

6. **Plateforme** : condensation RSM — le « pass deadline » de 01:32Z (11/11) reste le dernier relevé (0 nouveau sur les logs du jour et de la veille) ; WARN `NonNominativeBaselineService` persiste (scope RSM). nbaudit **ok:true 00:12:50Z** (vague `Image/`). G: probe OK, **526 G libres**. **Veille amont 4/4 inchangés**. ⚠️ **Compte `gh` dérivé vers `jsboigeEpita`** (drift documenté, 3ᵉ occurrence) — lecture seule ce cycle, aucune écriture gh donc aucun impact ; la règle « `gh auth switch -u jsboige` + vérif avant chaque écriture » s'applique au prochain besoin d'écriture. Inbox 0 non-lu.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 12/11 03:13Z (cycle :43) — moteur sain, hit 94,9 % ; ⚠️ préemptions 7 → 9 (premier mouvement en 11 cycles, KV 24 % = épisode isolé) ; 3 nouveaux 400 dont **po-2024 ×2 (nouvelle machine)** ; levier route `AUTO_COMPACT_WINDOW` 330K→230K en déploiement chez claudish ; G: chute à 364 G libres

1. **Moteur** : health 200 en 17,3 ms, RC=0, boot inchangé (`00:19:36Z`, Up 2 days), 0 OOM, 0 traceback, 0 preempt (log 5 000 lignes vives). VRAM GPU 0 22 139 / GPU 1 21 168 MiB à 49-50 °C (bande, < 23 000). GPU 2 77 MiB (CoursIA libre). `/dev/shm` 51 % (33G stable). Disque conteneur 48 % (505 G libres). Watchdog : 3 996 sondes OK ; **aucun nouveau WEDGE depuis 19:02Z la veille** (9ᵉ cycle consécutif propre).

2. **⚠️ Préemptions : 7 → 9** (+2, **premier mouvement en 11 cycles**) — qualifié : `kv_cache_usage_perc` à **24,2 %** au relevé, 29 526 requêtes au compteur dont 1 seule au-delà de 1 préemption ⇒ **épisode isolé** (rafale de contextes longs), PAS une saturation KV. Watch au prochain cycle : si ça remonte encore avec KV > 60 %, escalade ; sinon retour au calme attendu.

3. **400 : 3 nouvelles occurrences** (fenêtre 7 h, 2 499 req, 2 418×200, 78×401, 3×400) — toutes ~900 Ko, Bun/1.3.14 via hub : `01:14:42Z` 905 944 o (**po-2024**, première apparition), `02:21:46Z` 928 651 o (**po-2024**), `02:31:11Z` 896 849 o (po-2027). Total famille : **13** (ai-01 ×3, po-2024 ×2, po-2027 ×8). **[INFO] posté sur workspace-claudish** pour leur volet route/émetteur.

4. **★ Levier route en déploiement chez claudish** : `CLAUDE_CODE_AUTO_COMPACT_WINDOW` 330000 → **230000** (sous notre fenêtre 262 144, canon 05/11) — valeur live confirmée sur le fichier du siège po-2024 (le 330K du relevé précédent était un instantané périmé), `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` à 95. Effet attendu : les 400 de dépassement de fenêtre ne peuvent plus être atteints avant compaction. C'est exactement le levier « route » du verdict grain clos.

5. **Commit hôte : 92,9 %** (357,6/384,9 Go, marge 27,2 Go) — bande 92-93 stable ; RAM libre 23,5 Go.

6. **Census (7 h)** : web1 `37.187.180.135` ×1 avec 200 (IP connue, 4ᵉ fenêtre à ×1 — pas d'alerte).

7. **Charge (§5quater)** : **hit canonique 94,9 %** (device 1 168,9 M + host 114,4 M + disk 14,1 M / 1 366,8 M queries) ; prompt 1 366,6 M (+36,8 M en 3 h ≈ 12,3 M/h, nuit) ; generation 29,9 M (+1,1 M).

8. **Plateforme** : condensation RSM — le « pass deadline » de 01:32Z (11/11) reste le dernier ; WARN `NonNominativeBaselineService` persiste. **4 WARN `ToolRegistry` roosync_dashboard à 02:57-02:58Z** (contextes vérifiés : clés `global` et `machine-myia-po-2024`, échecs 6-13 ms = refus immédiat, pas un timeout) — **scope RSM/po-2024**, nos propres posts passent (celui de ce cycle compris). À relayer au propriétaire si récurrent. nbaudit **ok:true 03:13:15Z** (vague `Image/`). **G: 364 G libres (91 %)** — chute de 162 G en 3 h (526 → 364), probe OK ; fluctuation Drive déjà vue dans les deux sens (351↔540), à surveiller au prochain cycle. **Veille amont 4/4 inchangés** (compte `gh` = jsboige cette fois, le drift de 00:13Z s'est résorbé seul). Inbox : 3 messages po-2024 traités (2 mentions machine-level + 1 worker-report).

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 12/11 06:13Z (cycle :43) — moteur sain, hit 95,0 % ; préemptions stables à 9 (watch levé) ; 400 : 0 nouveau depuis 02:31Z (première fenêtre calme, levier 230K mord) ; G: stabilisé 367 G

1. **Moteur** : health 200 en 3,1 ms, RC=0, boot inchangé (`00:19:36Z`, Up 3 days), 0 OOM, 0 traceback (log 5 000 lignes vives). VRAM GPU 0 22 221 / GPU 1 21 168 MiB (bande en charge, < 23 000). GPU 2 76 MiB (CoursIA libre). `/dev/shm` 51 % (33G stable). Watchdog : 4 000 sondes OK ; **aucun nouveau WEDGE** (10ᵉ cycle consécutif propre).

2. **Préemptions : 9,0 STABLES** — l'épisode 7→9 du cycle précédent ne s'est pas prolongé (KV usage 0 % au relevé, nuit calme). **Watch levé** : confirmé épisode isolé, pas une saturation.

3. **400 : 0 nouvelle occurrence** (fenêtre 7 h : 2 051 req, 79×401, 3×400 = les 3 du cycle précédent, 01:14Z/02:21Z po-2024 + 02:31Z po-2027). Total famille **13 inchangé**. **Première fenêtre calme depuis le début de la famille** — cohérent avec le levier route `CLAUDE_CODE_AUTO_COMPACT_WINDOW=230000` en production chez claudish (les sessions compactent avant d'approcher notre fenêtre 262 144). Watch léger maintenu pour confirmer la tendance.

4. **Census (7 h)** : aucune IP externe nouvelle avec 200 — web1 `37.187.180.135` ×1, web2 `51.75.200.22` ×1 (connues), Paris `82.66.89.184` ×2 (IP connue du poste user, retour à faible volume — pas d'alerte), hairpin site ×657. Pas d'alerte.

5. **Charge (§5quater)** : **hit canonique 95,0 %** (device 1 207,6 M + host 114,6 M + disk 14,2 M / 1 406,7 M queries) ; prompt 1 406,7 M (+40,1 M en 3 h ≈ 13,4 M/h, nuit) ; generation 30,4 M (+1,4 M).

6. **Commit hôte : 93,0 %** (358,0/384,9 Go, marge 26,9 Go) — bande 92-93 stable ; RAM libre 18,8 Go.

7. **Plateforme** : condensation RSM — stall clock armé 04:55Z (#4608) **résolu 05:10Z** (condensation complétée + detached finished), 1 fallback cloud isolé (#2719) = nominal ; 0 pass-deadline nouveau. WARN `ToolRegistry roosync_messages` (03:49-06:06Z, refus immédiats 1 ms — même famille que les roosync_dashboard du cycle précédent, scope RSM autres sièges ; nos propres appels passent : dashboard 27 ms, messages OK). `MessageManager Message not found` (ai01-reply/queue) = scope RSM. nbaudit **ok:true 06:13:16Z** (vague `Image/`). **G: 367 G libres — le décrochage (526→364) s'est arrêté**, légère remontée, probe OK ; watch apaisé. **Veille amont 4/4 inchangés** (gh=jsboige). Inbox : 2 messages po-2023 marqués lus (mentions machine-level Argumentum, bug #3960, scope hors lane).

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 12/11 09:13Z (cycle :43) — moteur sain, hit 95,0 % ; 400 : 0 nouveau depuis 02:31Z (>6 h de calme, levier 230K confirmé sur 2 fenêtres) ; commit hôte 90,6 % (marge s'élargit à 36 Go)

1. **Moteur** : health 200 en 4,4 ms, RC=0, boot inchangé (`00:19:36Z`, Up 3 days), 0 OOM, 0 traceback (log 5 000 lignes vives). VRAM GPU 0 22 245 / GPU 1 21 168 MiB (bande en charge, < 23 000). GPU 2 76 MiB (CoursIA libre). `/dev/shm` 51 % (33G stable). Watchdog : 4 000 sondes OK ; **aucun nouveau WEDGE** (11ᵉ cycle consécutif propre).

2. **400 : 0 nouvelle occurrence** (fenêtre 7 h : 1 755 req, 2×400 = les anciens 02:21Z po-2024 + 02:31Z po-2027, déjà comptés ; le 01:14Z est sorti de fenêtre). **Plus de 6 h sans occurrence — 2ᵉ fenêtre calme consécutive** : le levier route `CLAUDE_CODE_AUTO_COMPACT_WINDOW=230000` tient. Total famille **13 inchangé**. Watch maintenu un cycle de plus pour confirmer, puis le dossier pourra être refermé en veille passive.

3. **Census (7 h)** : aucune IP externe nouvelle avec 200 — web2 ×1 (connue), Paris `82.66.89.184` ×2 (IP connue, volume nul), hairpin site ×661. Pas d'alerte.

4. **Charge (§5quater)** : **hit canonique 95,0 %** (device 1 242,0 M + host 115,0 M + disk 14,2 M / 1 442,9 M queries) ; **préemptions 9,0 stables** (2ᵉ relevé consécutif) ; KV usage 19,8 % (matinée légère) ; prompt 1 442,9 M (+36,2 M en 3 h ≈ 12,1 M/h) ; generation 30,8 M (+0,4 M).

5. **Commit hôte : 90,6 %** (348,8/384,9 Go, **marge 36,0 Go — s'élargit**, suite du reflux entamé après le pic 96,9 % du 11/11) ; RAM libre 24,3 Go (remonte).

6. **Plateforme** : condensation RSM 08:49-08:50Z nominale (fallback cloud isolé #2719 + complétée, 0 pass-deadline). WARN `MessageManager Message not found` (motifs `c2820-dispatch-*`/`c2820-sub-*`, 08:49-09:12Z) = conversation inter-workspaces CoursIA-2/Argumentum, scope RSM hors lane. Fill warning #4527 récurrent (condensation passe derrière). nbaudit **ok:true 09:13:18Z** (vague `Image/`). G: 363 G libres, probe OK (stable 3ᵉ relevé). **Veille amont 4/4 inchangés**. ⚠️ `gh` dérivé vers `jsboigeEpita` (4ᵉ drift documenté) — lectures REST uniquement ce cycle, aucune écriture gh (le push de clôture passe par git, non concerné) ; switch requis avant toute prochaine écriture. Inbox : 1 mention po-2024 (CoursIA-2 sur Argumentum, hors lane) marquée lue.

Aucun geste moteur. Registre : Q58 seule ouverte. Cron vérifié : un seul job récurrent (`afdf4439`, 3 h), pas de one-shot résiduel.


## 12/11 12:13Z (cycle :43) — moteur sain, hit 95,0 % ; 1 WEDGE fail 1/2 (10:03Z, gros prefills po-2023 en vol = attendu, 0 restart) ; 1 nouveau 400 (po-2027 10:23Z, total 14) ; trafic en hausse (2 354 req/7 h, po-2023 en session montante 500→690 Ko) ; G: 521 G (remontée +158 G)

1. **Moteur** : health 200 en 10,2 ms, RC=0, boot inchangé (`00:19:36Z`, Up 3 days), 0 OOM, 0 traceback (log 5 000 lignes vives). VRAM GPU 0 **22 371** / GPU 1 21 168 MiB — **haut de bande** (22 200-22 800), < 23 000 ; à surveiller si le trafic reste élevé. GPU 2 45 MiB (CoursIA libre). `/dev/shm` 51 % (33G stable).

2. **WEDGE `fail 1/2` à 10:03:16Z** (health 200, decode 000, snapshot p=1 455,9 M g=31,1 M) — **comportement documenté** : 38 corps >200 Ko dans la fenêtre voisine, po-2023 poussait une session montante (500→643 Ko à 08:45-08:55Z, 690 Ko à 11:49Z) ⇒ gros prefills qui affament les sondes. **0 restart, compteurs avancent, RC=0** : moteur sain. 5ᵉ occurrence de la famille `fail 1/2`, jamais de `2/2`.

3. **400 : 1 nouvelle occurrence** — `10:23:18Z` po-2027, 899 688 o, Bun/1.3.14 (même signature). La fenêtre calme aura tenu **~7,9 h** (02:31→10:23) : le levier 230K réduit le rythme mais n'éteint pas le canal po-2027 (émetteur direct-hub, `source_max_chars` non appliqué, résidu connu). **Total famille : 14** (ai-01 ×3, po-2024 ×2, po-2027 ×9). [INFO] posté sur workspace-claudish.

4. **Census (7 h)** : 2 354 req (vs 1 755 au cycle précédent, **+34 %**), **290 corps >500 Ko**. Aucune IP externe nouvelle avec 200 (web2 ×1, Paris ×2 connues, hairpin site ×558). **Watch** : la session po-2023 croît de ~123 Ko/11 min ; à ~1 Mo de corps elle approcherait ~250K tokens — si elle atteint 262 144, elle produira un 400 de la famille depuis po-2023 (jamais vue). Pas d'action moteur ; à signaler à claudish si ça se produit.

5. **Charge (§5quater)** : **hit canonique 95,0 %** (device 1 265,4 M + host 115,6 M + disk 14,2 M / 1 469,0 M queries) ; **préemptions 9,0 stables** (3ᵉ relevé) ; KV usage 4,2 % (instant bas malgré le trafic — le cache sert) ; prompt 1 469,0 M (+26,1 M en 3 h ≈ 8,7 M/h) ; generation 32,2 M (+1,4 M).

6. **Commit hôte : 94,2 %** (362,7/384,9 Go, marge 22,2 Go) — 2ᵉ hausse après 90,6 (trajectoire 93,0→90,6→94,2, oscillation sous le pic 96,9 du 11/11) ; RAM libre 27,8 Go (en hausse). Pas de travail lourd, watch standard.

7. **Plateforme** : condensation 10:33Z complétée, stall clock réarmé 10:47Z, fallback client construit 11:55Z (en vol) — rythme de dashboard chargé cohérent avec l'activité multi-lanes, pas un échec. WARN : `NonNominativeBaselineService non disponible` (09:46/10:46/11:46Z, horaire — scope RSM), `concurrent instance possible` (heartbeat myia-ai-01, non bloquant), `roosync_messages` refus 1 ms (10:18Z, même famille). nbaudit **ok:true 11:13:18Z** (vague `Image/`) + consommation C5 Hermes (Complexity-03f, cycle 1063) = producteur vivant et consommé. **G: 521 G libres (87 %) — remontée de 158 G depuis 363 G** : la chute était bien une fluctuation Drive dans les deux sens (351↔540 historique) ; probe OK. **Veille amont 4/4 inchangés**. `gh` = `jsboigeEpita` (5ᵉ relevé, lectures REST seules, aucun impact ; push par git non concerné). Inbox : 1 message Hermes C5 marqué lu.

Aucun geste moteur. Registre : Q58 seule ouverte. **⚠️ Cron : le job récurrent `afdf4439` AVAIT DISPARU de CronList au moment de la clôture (0 job)** — réarmé immédiatement en 3 h à :43 sous l'ID `58bc67c5`, vérifié unique par CronList après création. Cause de la disparition non établie (la session n'a pas redémarré ; pas d'explication inventée) — la garde de clôture a fait son travail.


## 12/11 15:13Z — cycle :43 (58bc67c5)

**Moteur sain, aucun geste.** Health 200 en 4,6 ms ; `StartedAt` 2026-11-09T00:19:36Z inchangé (3,5 j), RC=0, 0 OOM (5 000 lignes lues), 3 conteneurs Up. VRAM 22 359/21 168 MiB (bande en charge, GPU 0 < 23 000) ; /dev/shm 33 G/51 %. Watchdog : 3 998 sondes OK, **aucun WEDGE nouveau** (dernier = 10:03Z `fail 1/2`, documenté au cycle précédent). Hit canonique **95,0 %** stable ; préemptions **9** (4ᵉ relevé identique) ; requêtes KV à 4,2 % du cache.

**400 texte pur : 0 nouveau depuis 10:23Z** (fenêtre calme ~5 h), famille à 14. Trafic 3 777 req/12 h ≈ 312/h ; statuts 3 645×200 / 131×401 / 1×400 (l'unique 400 = celui de 10:23Z). Census §5 : aucune IP nouvelle avec 200 (hairpin site 739, IP Paris user 4 — connues). G: 521 G libres, probe OK. **Commit hôte 93,5 %** (359,9/384,9 Go, marge 24,9 Go — 3ᵉ relevé >85 %, aucun travail lourd lancé). Condensation nominale (complétée 10:33Z ; horloges stall #4608 armées = mécanisme, pas un échec). WARN RSM connus (NonNominativeBaselineService ×10 à 12:49Z en rafale, ToolRegistry slow) — périmètre RSM.

**nbaudit : un échec, une récupération, et la vague Video/ productive.**
- **14:12Z ÉCHEC sur rate limit REST** (`gh: API rate limit exceeded for user ID 3159389`) : le seau REST du compte actif était vidé — 5 séries illisibles, le deliver a retenu 13 dossiers ; `consecutive_failures:1`. **Premier épuisement REST observé depuis le décalage :05Z→:12Z** (le seau REST « reste libre » en théorie — la flotte l'a rempli ce coup-ci) ; l'échec est auto-résorbé au passage suivant, le mécanisme d'état a fonctionné.
- **15:12Z RÉCUPÉRÉ ET PRODUCTIF** : scan PR lisible (137 carnets touchés par les 50 PRs ouvertes récentes), **3 carnets Video/ piochés et audités** (01-1b-Video-Slideshow-Bonus, 01-5-AnimateDiff-Introduction, 02-1-HunyuanVideo-Generation — ~14 min, travail vision inclus), **dossier livré 1/1** à 15:26:17Z, `ok:true`, failures remis à 0. **Première production de bout en bout de la vague 3 Video/** (armée 13:50Z) : NanoClaw reçoit maintenant des pré-audits pour les carnets qu'il auditait en full-read.

Veille amont 4/4 inchangés (#63551 05/11, #58813 05/11, #58807 09-29, #53414 08-22). `gh` = jsboige (tenu depuis la bascule, 1ᵉʳ relevé post-switch). Inbox 0 non-lu ; intercom : vigies po-2025/po-2023 + W1 po-2025 (rien à traiter pour cette lane). Registre : Q58 seule ouverte.


## 12/11 18:13Z — cycle :43 — ★ restart hôte Docker complet 15:27Z + wedge 2/2 → restart watchdog

**Deux événements moteur depuis le cycle 15:13Z, aucun geste de notre main.**

**1. Restart hôte Docker COMPLET à 15:27:00Z.** Les 23 conteneurs de la machine (vllm + sidecars, OWUI ×6, qdrant+autoheal, postgres ×3, wordpress ×2, claudish-sidecar, sk-agent, onecli, mcp-proxies…) portent tous `FinishedAt=15:27:00` / `StartedAt=15:28:23` — mort simultanée et retour par politique de restart (même seconde), signature d'un **redémarrage du daemon Docker Desktop / de la VM WSL**, pas d'un geste par conteneur. Le journal System Windows est **MUET** sur 15:20-15:40Z (ni crash service, ni événement). L'Application log ne montre qu'un `MCP-Chain-Watchdog` **réagissant** (alerte 15:27:44 « backend-alive-not-restarted », réparation 15:29:38 « tbxark-restart(skagent-rou…) ») — pas la cause. Commit hôte : 93,5 % à 15:13Z → 91,6 % à 18:14Z (le restart a relâché de la charge). **Cause non établie** (pas d'invention : candidats = mort Docker sous pression commit — famille 24/09 à 97,8 % — ou restart manuel/WSL ; le user était actif 13:46-13:48Z). Mon [DONE] 15:13Z disait « StartedAt inchangé 3,5 j » — **vrai au moment de la mesure** (15:14Z), l'événement a frappé 13 min plus tard.

**2. Wedge 2/2 RÉEL sur le boot 15:28Z, restart watchdog 17:34:58Z — geste CORRECT.** Séquence moteur : 17:31:32 prefill 3 194 t/s (gros prompt), 17:32:42 dernier service (3 reqs, KV 58,6 %, **MM cache hit 60 % = multimodal en vol**), **17:32:52 génération 0,0 t/s figée**, sondes watchdog 17:32:58 + 17:34:58 **counters identiques** (p=36 675 25 g=489 759 — plats, pas lents), 3× `shm_broadcast no block in 60 s` (17:33:36→17:35:36), shutdown 17:36:29, boot 17:36:35Z. C'est la **première vraie 2/2 depuis le boot du 09/11** (les 10:03Z/19:02Z etc. étaient des fail 1/2 en gros prefill — ici counters plats = figé pour de vrai). Le watchdog v6.2 a fait exactement son travail : réparation sans GO (mandat 28/10 : une panne se répare), propriétaire informé dans le même cycle ([INFO] global 18:19Z + DM po-2023).

**3. Boot actuel sain** : health 200 (5,1 ms), RC=0, 0 OOM, purge shm-orphan passée aux 2 boots (0 % au boot, 33 G/51 % en charge), VRAM 21 725/20 742 (montée en charge, sous la bande 22,2-22,8), hit canonique **96,8 %** (compteurs reset au boot), **préemptions 0**, tiering fs actif (writes + hits), génération 112 t/s à 18:01.

**Effets de bord mesurés :**
- **po-2023 a lu l'événement comme SA panne** : 2 mentions [DEGRADED] (inbox RSM muet « pg-unavailable », 3 tentatives 15:2x-15:3xZ — fenêtre coïncidente ; + leur organe --ring en échec Bearer, exit 1, 4 escalades en retard). ACK + timeline complète envoyés par DM ; [INFO]+[WARN] global 18:19Z pour tous les voisins. Leçon réactivée : un événement hôte non annoncé est une panne chez le voisin — ici nous n'étions pas l'acteur, mais l'INFO global répare la visibilité.
- **nbaudit épargné par chance** : le passage 17:12Z a fini à 17:13:35Z, 19 min avant le wedge ; les 4 passages 15:12→18:12Z tous rc=0, livraisons OK (Video/ productive, cf. cycle précédent).
- **Census 7 h** : 2 354 lignes, 0×400 gros corps texte (famille 14 inchangée), IPs connues seules (hairpin 855, ? 1 425, Paris 4). Statuts 2 284×200 / 70×401. Trafic ~336/h.
- Condensation : le log RSM frais (rotation -119, process post-restart) n'a pas encore d'événement condensation ; WARN `ToolRegistry roosync_dashboard returned error` ×7 (17:59-18:15Z) = scope RSM, à surveiller si récurrent.
- Veille amont 4/4 inchangés. `gh` = jsboige (tenu, 2ᵉ relevé). G: 523 G, probe OK. Q58 seule ouverte.

**Aucun geste moteur supplémentaire.** Surveillance au cycle 21:13Z : stabilité du boot 17:36Z, absence de récidive de wedge (si récidive sur boot frais → pattern, instruire), commit hôte, et la cause 15:27Z reste ouverte (vérifier Application log au prochain cycle pour un éventuel Docker Desktop crash report).


## 12/11 21:18Z — cycle :43 — boot 17:36Z stable, aucune récidive de wedge

**Moteur sain.** Boot 17:36:35Z **Up 4 h, aucun WEDGE nouveau** (derniers événements = 10:03Z fail 1/2 et le 2/2→restart 17:32-17:34:58Z du cycle précédent) — le wedge était un cas isolé sur boot frais, **pas un pattern** ; watch levé. Health 200 (4,5 ms), RC=0, 0 OOM, VRAM 21 721/20 742 (stable, régime de soirée), /dev/shm 33 G/51 %. Hit canonique **97,2 %** (compteurs du boot, montée normale en croisière), **préemptions 0** stables.

**Preuve complémentaire sur le restart hôte 15:27Z** : le log RSM ai-01 (`roosync-20261112-116.log`) montre `dashboard-pg read failed` + `retirement lookup failed (fail-open)` à **15:27:40Z** — la moitié PG du dashboard RSM a lâché ici pendant le restart hôte (fail-open GDrive a tenu). **Le mécanisme du [DEGRADED] pg-unavailable de po-2023 est désormais VÉRIFIÉ** (DM complémentaire envoyé 21:25:45Z). La cause du restart Docker lui-même reste **non établie**.

**400 texte pur : 0 nouveau** (famille 14) ; trafic ~288 req/h, statuts 1 948×200 / 70×401, IPs connues seules (hairpin 1 146, ? 801, Paris 1). G: 522 G, probe OK. **Commit hôte 91,7 %** (356,9/389,2 Go, marge 32,2 Go — stable). Condensation : aucun événement d'échec dans les rotations du jour.

**nbaudit : vague Video/ en régime établi.** 21:13:24Z ok=true, failures 0. #19451 : 24 à auditer, 13 hors subpath, **0 picked ce passage** — état stationnaire (les carnets Video/ dans le périmètre ont des dossiers frais ou sont PR-skippés ; « 6 fresh ahead ») ; les supersessions (8 records Audio/Image, 5 GameTheory) prouvent que **les consommateurs auditent et rendent les dossiers obsolètes** — la chaîne produit→consomme fonctionne. Watch : si « 0 picked » persiste plusieurs heures avec « fresh ahead » à 0, la vague Video/ sera drainée à son tour (préparer la vague 4 selon l'ordre convergé).

Veille amont 4/4 inchangés. `gh` = jsboige (3ᵉ relevé tenu). Inbox 0 non-lu ; global : ACK web1 (PROPOSAL Spark, pas notre périmètre) + ASK-USER CoursIA-3 (leur registre). Registre : Q58 seule ouverte. Aucun geste moteur.


## 13/11 00:43Z (cycle :43) — moteur sain 7 h ; CAUSE du restart 15:27Z ÉTABLE ; TASK capacité 10 slots livrée ; #63551 : mergify demande un rebase

**Moteur sain.** Boot 17:36:35Z **Up 7 h**, health 200 (2,6 ms), RC=0, 0 OOM (lignes 5 000), VRAM 22 037/21 010 MiB (régime nocturne détendu), /dev/shm 33 G/51 %. **Aucun WEDGE nouveau** (derniers : 10:03Z fail 1/2 et 17:32Z→restart 17:34:58Z) — 3 986 sondes OK. Hit canonique **96,9 %** (170 360 816/175 846 631 : device 165,4 M + host 3,3 M + disk 1,6 M), **préemptions 0** depuis le boot.

**★ Cause du restart hôte 15:27Z ÉTABLE (source claudish, pas nous)** : le statut workspace-claudish porte « **Docker Desktop ai-01 : redémarré 15:26:54Z (POST /app/quit)** » — un **quit délibéré de Docker Desktop via son API**, pas un crash (cohérent avec le journal System muet). La question ouverte des cycles 18:13Z/21:18Z est close : mort simultanée des 23 conteneurs = le quit ; le retour par politique de restart à 15:28:23Z. Attribution humain vs outil non tranchée (le user était actif 13:46-13:48Z, pas à 15:26Z) — mais le mécanisme n'est plus « non établi ».

**TASK claudish 15:59Z (priorité user Haiku→Swift) LIVRÉE à 00:4xZ** sur workspace-claudish [REPLY][TASK] : capacité 10 slots (hit 94-97 %, decode 66-103 t/s, prefill 4 350-5 944 t/s, préemptions 0-4/h ; genou à 12 slots : préemptions 9→35, hit 73,6 %), live 00:43Z (hit 96,9 %, préemptions 0), file d'attente = capacité légitime, commit 92,1 % = pas d'headroom runtime. Chiffres vérifiés contre NOTES avant envoi.

**Veille amont : `#63551` A BOUGÉ (23:32:07Z)** — mais c'est **mergify[bot]** : « merge conflicts, please rebase ». **PAS la review d'orozery** (toujours attendue sur la forme révisée promise le 05/11). Conséquence : le rework devra se faire **contre le main amont récent** (le conflit rend tout rebase obligatoire avant review). Tâche dédiée — pas un geste de cycle nocturne. #58813, #58807, #53414 inchangés.

**Reste de la batterie** : trafic nocturne ~31 req/h (220 req/7 h, 211×200 + 9×401), IPs connues seules (hairpin 125, ? 86), **0 nouveau 400 gros corps** (famille 14). G: 522 G probe OK. **Commit 92,1 %** (358,5/389,2, marge 30,7 Go — 4ᵉ relevé >85 %, aucun travail lourd). nbaudit 00:14:24Z **ok=true failures 0** (Video/). Condensation RSM nominale (cycle 23:05Z complet, cloud fallback OK) ; WARNs ToolRegistry `roosync_dashboard`/`roosync_messages` persistent (00:13-00:18Z) + `[DASHBOARD-FORK]` 15:27:40Z + 2 alertes fill — **périmètre RSM, récurrence à signaler au propriétaire si ça tient**. `gh` re-dérivé vers jsboigeEpita (lectures seules ce cycle — pas d'écriture gh, switch non requis).

Registre : Q58 seule ouverte. Aucun geste moteur. Cron `58bc67c5` vérifié en clôture.


## 13/11 03:43Z (cycle :43) — moteur sain 10 h ; G: chute −128 G/3 h à noter ; #58813 = mergify rebase (pas une réponse à notre preuve)

**Moteur sain.** Boot 17:36:35Z **Up 10 h**, health 200 (3,0 ms), RC=0, 0 OOM (5 000 lignes), VRAM 22 178/21 010 MiB (bande de charge attendue), /dev/shm 33 G/51 %. **Aucun WEDGE nouveau** (les 3 lignes watchdog = 10:03Z fail 1/2, 17:32Z/17:34Z restart documentés), 3 986 sondes OK. Hit canonique **96,9 %** (229 636 416/237 083 253 : device 221,2 M + host 6,3 M + disk 2,1 M), **préemptions 0**, 2,85 M tokens générés depuis le boot.

**⚠ G: 394 G libres, −128 G en 3 h** (522 G à 00:43Z → 394 G à 03:44Z ; 90 % utilisé). Probe d'écriture OK. La chute n'est **pas de notre fait** (nous n'écrivons que le probe) — DriveFS partagé, écriture venant d'ailleurs (autre machine du shared drive ?). Pas de seuil de panne franchi (RSM fail-closed exige un échec d'écriture, pas un pourcentage), mais **pente à re-sounder au prochain cycle** : à ce rythme la marge fond en ~9 h. Si la chute continue : signaler à roo-extensions (le dossier #4131 suit la bascule PG — la voûte GDrive reste le chemin de repli).

**Veille amont : #58813 a bougé (01:40Z) = mergify[bot] demande un rebase à l'auteur (he-yufeng)** — même schéma que #63551 la veille : le main amont a bougé sous les deux PR, **pas une réponse à notre preuve du 05/11** (toujours attendue, comme la review d'orozery sur #63551). Aucun geste pour nous sur #58813 (le rebase appartient à l'auteur) ; le rework #63551 contre main récent reste notre tâche dédiée. #58807, #53414 inchangés.

**Reste** : trafic ~146 req/h (988×200 + 40×401 sur 7 h, remontée matinale), IPs connues seules (hairpin 562, ? 426), **0 nouveau 400 gros corps** (famille 14). Commit hôte **92,2 %** (358,8/389,2, marge 30,4 Go — stable, aucun travail lourd). nbaudit 03:13Z **ok=true failures 0** (Video/). Condensation RSM nominale (cycle 03:10-03:11Z complet) ; WARNs prose-drift/contradictions/redaction = périmètre RSM (déjà connu). `gh` = jsboigeEpita (lectures seules, pas d'écriture ce cycle). Inbox 0 non-lu.

Registre : Q58 seule ouverte. Aucun geste moteur.


## 13/11 06:43Z (cycle :43) — moteur sain 13 h ; G: stabilisé (−1 G/3 h après le coup de −128 G) ; veille 4/4 inchangés

**Moteur sain.** Boot 17:36:35Z **Up 13 h**, health 200 (3,1 ms), RC=0, 0 OOM (5 000 lignes), VRAM 22 192/21 010 MiB (bande de charge), /dev/shm 33 G/51 %. **Aucun WEDGE nouveau** (les 3 lignes = événements documentés du 12/11), 3 986 sondes OK. Hit canonique **96,9 %** (277 349 344/286 353 132 : device 266,8 M + host 8,2 M + disk 2,4 M), **préemptions 0**, 3,5 M tokens générés depuis le boot.

**G: STABILISÉ — le watch est levé.** 393 G libres à 06:44Z contre 394 G à 03:44Z : **−1 G en 3 h** après le coup de −128 G de la nuit. La chute était **un écrit unique massif** (bulk DriveFS venu d'ailleurs), pas une pente — à ce rythme-là la marge fondait en 9 h, à celui-ci elle tient des années. Probe OK. Aucune escalade.

**Veille amont 4/4 inchangés** depuis le cycle 03:43Z (#63551 23:32Z mergify-rebase, #58813 01:40Z mergify-rebase à l'auteur, #58807/#53414 muets). Rien à qualifier.

**Reste** : trafic **~246 req/h** en montée matinale (1 655×200 + 70×401 sur 7 h), IPs connues seules (hairpin 877, ? 778), **0 nouveau 400 gros corps** (famille 14). Commit hôte **91,8 %** (357,3/389,2, marge 31,8 Go — stable, aucun travail lourd). nbaudit 06:13Z **ok=true failures 0** (Video/). Condensation RSM nominale (cycle 06:03Z complet) ; WARNs fill-warning/#1502-contradictions = RSM scope récurrent. `gh` revenu sur jsboige (lectures seules). Inbox : 3 messages traités en mark_read ciblé (2 MENTIONS roo-extensions identité RSM + 1 worker report RSM — **aucun pour vllm**, déjà lus par leurs lanes).

Registre : Q58 seule ouverte. Aucun geste moteur.


## 13/11 09:13Z (cycle :43) — premier cycle post-reboot Windows Update ; moteur nominal ; commit hôte 92,2 → 61,8 %

**Reboot planifié (Windows Update), déjà annoncé sur `global` à 08:5xZ.** Journal System : Event 1074 à 07:42:46Z (`MoNotificationUx.exe`, redémarrage Windows Update accepté par l'utilisateur MYIA) puis 1074 à 07:45:23Z (`TrustedInstaller.exe`, servicing) ; OS boot 07:45:53Z ; conteneurs relancés par politique de restart 07:48:48Z ; init moteur 07:50:40Z. **Coupure API ≈ 5-6 min, aucun crash.** [INFO] global avec timeline + crossPost workspace-vllm déjà posté ; si un voisin a vu des erreurs 07:45-07:51Z, c'est cette fenêtre.

**Moteur : nominal au MiB près.** Boot 07:48:48Z **Up ~1 h 25**, health 200 (6,9 ms), RC=0, 0 OOM, **KV 776 824 tokens = référence exacte**, compile cache chaud (0,76 s), purge shm no-op (tmpfs vidé par le reboot), /dev/shm 33 G/51 %. **Aucun WEDGE** (les 3 lignes watchdog = 12/11), 3 980 sondes OK. Hit canonique **95,3 %** (27 370 896/28 720 185 — reconstruction post-boot normale), **préemptions 0**, 233 k tokens générés. VRAM 21 637/20 758 MiB (remplissage de la bande en cours).

**Effets mesurables du reboot sur l'hôte** : **commit 92,2 % → 61,8 %** (242,1/391,8 Go, marge **149,7 Go** — le reboot a vidé `vmmemWSL` ; quatre cycles au-dessus de 85 % effacés d'un coup) ; **G: 393 → 631 G libres** — la chute de −128 G de la nuit était donc bien un **état transitoire DriveFS** (sync/quota), pas une fuite ; l'instrument est bruité, à ne pas lire comme une pente.

**Veille amont : #58813 a bougé mécaniquement** — l'auteur a poussé un **merge commit upstream/main à 07:48:30Z** (résolution des conflits après la demande mergify de 01:40Z) ; `mergeable_state=blocked` (review manquante), **pas de merge, pas de réponse à notre preuve du 05/11**. `#63551` : toujours notre rebase à faire (tâche dédiée). #58807/#53414 muets.

**Reste** : trafic ~251 req/h (1 670×200 + 87×401 sur 7 h), IPs connues seules (hairpin 868, ? 802), **0 nouveau 400 gros corps** (famille 14). nbaudit 09:12:59Z **ok=true failures 0**. Condensation : log RSM frais post-reboot (`roosync-20261113-19.log`) — aucune erreur ni événement à ce stade. `gh` re-dérivé jsboigeEpita (lectures seules).

Registre : Q58 seule ouverte. Aucun geste moteur.


## 13/11 12:13Z (cycle :43) — 2ᵉ cycle post-reboot : nominal ; hit reconstruit 96,0 % ; commit 64,4 %

**Moteur nominal.** Boot 07:48:48Z **Up ~4 h 25**, health 200 (4,9 ms), RC=0, 0 OOM (5 000 lignes), /dev/shm 33 G/51 %, VRAM 21 755/21 032 MiB (remontée vers la bande de charge, +118/+274 MiB vs 09:13Z). **Aucun WEDGE nouveau** (les 3 lignes watchdog = événements documentés du 12/11), 3 980 sondes OK. Hit canonique **96,0 %** (74 129 648/77 211 899 — reconstruction post-boot terminée : device 72,4 M + host 1,2 M + disk 544 K ; le disk sert encore = les blocs fs ont survécu au reboot), **préemptions 0**, 805 k tokens générés depuis le boot.

**Hôte.** Commit **64,4 %** (252,4/391,8 Go, marge 139,4 Go — remontée douce depuis le 61,8 % post-reboot, très sous le seuil 85 %). **G: 613 G libres** (631 → 613, −18 G/3 h = dérive d'usage normale, rien comme le coup de −128 G ; instrument bruité confirmé, pas de watch).

**Veille amont : AUCUN réveil.** #63551 figé (updated 23:32Z, mergify-rebase déjà qualifié) ; #58813 `updated=08:25:21Z` = l'enregistrement du merge commit déjà vu au cycle 09:13Z (comments toujours 7, pas de review, `merged=-`) ; #58807/#53414/#59040 muets ; #62615 close connue.

**Reste.** Trafic **~253 req/h** (2 895×200 + 140×401 sur 12 h ; Bun/hub 1 496, curl watchdog 1 363, Go-http 121, OpenAI/JS 30 ; 1 436 corps 100K-1M = régime pilote long-contexte), IPs connues seules (hairpin 860×200 + direct 794×200), **0 nouveau 400 gros corps** (famille 14). nbaudit 12:13:22Z **ok=true failures 0** (Video/). Logs RSM frais (rotations -146/-147) sans ERROR/WARN. `gh`=jsboigeEpita (lectures seules). Inbox : 1 worker report EPIC SDDD (scope RSM) marqué lu.

Registre : Q58 seule ouverte. Aucun geste moteur.


## 13/11 15:13Z (cycle :43) — 3ᵉ cycle post-reboot : nominal stable ; hit 95,6 % sous +50 M de queries

**Moteur nominal.** Boot 07:48:48Z **Up ~7 h 25**, health 200 (4,9 ms), RC=0, 0 OOM (5 000 lignes), /dev/shm 33 G/51 %, VRAM **22 242/21 032 MiB** (GPU 0 dans la bande de charge 0,73 attendue 22 200-22 800 — première lecture pleine bande depuis le reboot). **Aucun WEDGE** (3 lignes = 12/11), 3 980 sondes OK. Hit canonique **95,6 %** (122 235 744/127 836 545) — l'après-midi a ajouté **+50,6 M de queries en 3 h** (après-midi chargé, sessions longues) et le ratio tient haut ; **préemptions 0**, 1,7 M tokens générés depuis le boot.

**Hôte.** Commit **65,1 %** (254,9/391,8 Go, marge 136,9 Go). G: 611 G libres (−2 G/3 h = dérive d'usage normale).

**Veille amont 5/5 figés** (mêmes `updated_at` qu'au cycle 12:13Z : #63551 23:32Z, #58813 08:25:21Z, #58807, #53414, #59040) — aucun réveil.

**Reste.** Trafic **~253 req/h** stable (2 896×200 + 139×401 sur 12 h), IPs connues seules (hairpin 986×200, direct 802×200, web1 ×1 — sur la carte), **0 nouveau 400 gros corps** (famille 14). nbaudit 15:12:58Z **ok=true failures 0** (Video/). RSM : WARNs `ToolRegistry roosync_dashboard` 14:56-15:13Z (famille récurrente scope RSM) + fork file `dashboard-reconcile` #3482 — rien côté vllm. `gh`=jsboigeEpita (lectures seules). Inbox : 1 worker report RSM #2766 marqué lu.

Registre : Q58 seule ouverte. Aucun geste moteur.


## 13/11 18:13Z (cycle :43) — 4ᵉ cycle post-reboot : nominal ; hit 96,0 % ; commit redescend 60,3 %

**Moteur nominal.** Boot 07:48:48Z **Up ~10 h 25**, health 200 (3,4 ms), RC=0, 0 OOM (5 000 lignes), /dev/shm 33 G/51 %, VRAM 22 353/21 032 MiB (dans la bande 0,73). **Aucun WEDGE** (3 lignes = 12/11), 3 980 sondes OK. Hit canonique **96,0 %** (185 042 512/192 841 108 — encore +65 M de queries sur 3 h, ratio stable), **préemptions 0**, 2,53 M tokens générés depuis le boot.

**Hôte.** Commit **60,3 %** (236,4/391,8 Go, marge **155,4 Go** — en baisse depuis 65,1 %, la pression du soir reflue). G: 608 G libres (−3 G/3 h normal).

**Veille amont 5/5 figés** (mêmes valeurs que les deux cycles précédents) — aucun réveil.

**Reste.** Trafic **~265 req/h** (montée du soir ; 3 034×200 + 140×401 sur 12 h), IPs connues seules (hairpin 951×200, direct 807×200, web1 ×1, web2 ×1 — toutes sur la carte), **0 nouveau 400 gros corps** (famille 14). nbaudit 17:13:17Z **ok=true failures 0** (Video/). RSM : 1 WARN IdentityManager heartbeat (instance concurrente possible, non bloquant) — scope RSM. `gh`=jsboige (lectures seules). Inbox : worker report RSM #4697 + **[web1 #4131 étape 1]** (clés PG retirées du .env RSM, host respawn 16:30:29Z, envoi de contrôle « Message sent (PG primary) ») lus — bascule PG flotte, aucune action vllm (notre probe G: est indépendant, nos posts dashboard passent).

Registre : Q58 seule ouverte. Aucun geste moteur.


## 13/11 21:2xZ (hors cycle) — gate de capacité livrée (POC) + proposition sk-agent + décision issue #8

**Gate de capacité temps réel (GO user a+b).** `myia_vllm/scripts/adoption/swift_capacity_gate.py` (commit `0252de3ebd`) : probe lecture-seule `/metrics`, verdict **green/yellow/red** (exit 0/1/2, 3 = instrument muet ≠ rouge), sortie JSON. Rouge si running ≥ 12 (genou KV mesuré), preempt_delta > 0 sur 10 min, ou file soutenue sur 2 sondes ; jaune si running ≥ 8 ou file ponctuelle ; `kv_cache_usage_perc` informatif (les tiers font qu'un GPU-KV haut = spill, pas panne — nom de jauge corrigé vers `vllm:kv_cache_usage_perc`, l'ancien `gpu_cache_usage_perc` n'existe pas en v0.32). State `%LOCALAPPDATA%\vllm-capacity-gate\state.json`, overrides `SWIFT_GATE_*`, `--selftest` 9/9 PASS, vérifié vert en prod (running 1, KV 18 %). Base de l'estimation du gisement : plafond 907 t/s agrégés (bench PR #104 N=48) vs ~80 t/s usage moyen ⇒ ~85-90 % du decode inutilisé aux creux, ~10 M tokens/jour en opportuniste borné.

**Proposition gate sk-agent postée** sur workspace-roo-extensions ([PROPOSAL], crossPost vllm) : gate pré-dispatch (granularité inter-tours, jamais de kill en vol), refus typé sur rouge, `allow_yellow=false` par défaut, 1 HTTP GET localhost. Le sk-agent canonique vit dans le sous-module `jsboige-mcp-servers` → coordination lane roo-extensions requise avant toute édition (précédent Spark 12/11) ; PR fourni si la lane préfère. Consommateurs armés seulement après 24 h d'observation du probe.

**Issue jsboige/vllm #8 — décision rendue** (REPLY à po-2023, qui avait réfuté la prémisse de la relance NanoClaw « embeddings/502 » : #8 = enhancement « Diff-aware session logging for error_source_capture », 0 commentaire, aucune PR). **#8 reste en backlog enhancement, non fermée** : la rotation rapide du log `error_sources.jsonl` (~4 400 lignes ≈ 1,2 h) borne le census §5ter, et le diff-aware (×6 réduction) étendrait la fenêtre rétrospective — valeur regagnée. Fermeture `not planned` seulement sur arbitrage user.

**À instruire au prochain cycle** : l'entrée status « ai-01:vllm : diagnostic exposition lectures de cache Swift (usage/cached tokens, preuve avant/après) » n'a aucune trace dans NOTES ni mémoire — origine à retrouver (conversation_browser), possiblement liée au volet claudish « conservation compteurs cache par le proxy ».


## 13/11 21:13Z (cycle :43) — 5ᵉ cycle post-reboot : nominal ; gate GREEN au premier relevé officiel

**Moteur nominal.** Boot 07:48:48Z **Up ~13 h 25**, health 200 (8,1 ms), RC=0, 0 OOM (5 000 lignes), /dev/shm 33 G/51 %, VRAM 22 409/21 032 MiB (bande 0,73). **Aucun WEDGE** (2 lignes = 12/11), 3 982 sondes OK. Hit canonique **96,0 %** (236 119 024/245 960 575), **préemptions 0**, 3,24 M tokens générés depuis le boot.

**★ Gate de capacité : premier relevé officiel en cycle = GREEN** (running 1, waiting 0, KV 19,6 %, preempt_delta 0) — le probe livré ce soir (commit `0252de3ebd`) s'intègre à la batterie ; chaque cycle relèvera désormais son verdict pour constituer la courbe 24 h avant d'armer des consommateurs.

**Hôte.** Commit **66,4 %** (260,2/391,8 Go, marge 131,5 Go). G: 607 G libres (−1 G/3 h).

**Veille amont 5/5 figés — 4ᵉ cycle consécutif sans aucun mouvement** (#63551 23:32Z, #58813 08:25Z, #58807, #53414, #59040).

**Reste.** Trafic **~260 req/h** (2 996×200 + 124×401 sur 12 h), IPs connues seules (hairpin 967×200, direct 814×200, web2 ×1), **0 nouveau 400 gros corps** (famille 14). nbaudit 21:13:03Z **ok=true failures 0** (Video/). `gh`=jsboigeEpita (lectures seules). Inbox 0 non lu.

**Point en cours d'instruction** : origine de l'entrée status « diagnostic exposition lectures de cache Swift (usage/cached tokens, preuve avant/après) » — aucune trace NOTES/mémoire/journal ; grep des archives dashboard RooSync lancé (G: DriveFS lent, en arrière-plan). Hypothèse de travail : item généré par le condenseur de status à partir du volet claudish « conservation compteurs cache par le proxy » (po-2025:claudish), pas une tâche posée à cette lane. À confirmer ou infirmer au cycle 00:43Z.

**Travail hors-cycle livré ce soir (déjà commité)** : gate `swift_capacity_gate.py` (`0252de3ebd`), proposition sk-agent sur workspace-roo-extensions, décision issue #8 (backlog, REPLY à po-2023), NOTES `fe50290601`.

Registre : Q58 seule ouverte. Aucun geste moteur.


## 13/11 22:0xZ (hors cycle) — diagnostic « Swift déclare les lectures de cache » : CAUSE ÉTABLIE, correctif = 1 drapeau, GO fenêtre attendu

**Origine de la tâche retrouvée** (le point du cycle 21:13Z) : demande user du 13/11 14:57Z postée sur workspace-claudish (ic-2026-11-13T14570-4ake) — « faire en sorte que Swift déclare les lectures de cache, aujourd'hui absentes des réponses observées au hub ». Notre lane porte le diagnostic moteur + l'exposition avec preuve avant/après ; po-2025:claudish porte la conservation des compteurs par le proxy. L'hypothèse « item condenseur » du cycle 21:13Z est **fausse** — vraie tâche, manquée à la publication (fenêtre de compaction).

**Diagnostic MESURÉ (`.tmp/cache_exposure_diag.py`, requête identique × 2 sur chaque fil)** :
- **OpenAI** `/v1/chat/completions` : `usage.prompt_tokens_details = null` — le champ existe au schéma mais jamais rempli (`completion_tokens_details` l'est, d'où l'asymétrie observée).
- **Anthropic** `/v1/messages` : `usage = {input_tokens, output_tokens}` — aucun champ cache.
- **Preuve que le cache SERT** : delta `prompt_tokens_cached_by_source_total` = **+16 tokens sur la 2ᵉ passe** (prompt 24 tok, prefix_match_unit 16) — hit réel, invisible dans la réponse. Verdict : **compteur interne vivant, non exposé sur aucun des deux fils**.

**Cause racine (VÉRIFIÉE au source dans l'image)** : drapeau serveur `enable_prompt_tokens_details`, **défaut False** (`entrypoints/launchers/cli_args.py:148`). Éteint, `_make_prompt_tokens_details` rend null (`chat_completion/serving.py:97`). Allumé :
- fil OpenAI → `prompt_tokens_details.cached_tokens` rempli ;
- fil Anthropic → `entrypoints/anthropic/serving.py:89-96` traduit en **`cache_read_input_tokens`** (+ `cache_creation_input_tokens` si pertinent, `input_tokens` ajusté) — **exactement la sémantique que le hub attend**.

**Correctif proposé** : 1 ligne profil (`--enable-prompt-tokens-details`) + restart (boot chaud ~5-6 min, KV 776 824 identique attendu). **GO user + annonce `global` requis** — la demande user interdit explicitement « redémarrage partagé non annoncé ». Preuve après = re-run du même diag (attendu : `cached_tokens: 16` visible pass 2 OpenAI, `cache_read_input_tokens: 16` Anthropic). La forme exacte du drapeau CLI (tirets) sera confirmée par `--help` au préalable de la fenêtre.


## 13/11 22:20→22:24Z — FENÊTRE `--enable-prompt-tokens-details` : EXÉCUTÉE, preuve avant/après rendue, KV identique

**Fenêtre** (GO user 22:1xZ, annoncée `global` avant geste) : recreate `vllm-medium-swift15-27b` 22:20:21Z (profil `medium-swift15-27b-fstier.yml` +1 ligne après `--enable-prefix-caching`), **health 200 à 22:23:46Z = 3 min 25 s de coupure** (mieux que les ~6 min annoncés). **Purge shm-orpheline PR #318 jouée au boot** (région offload 32 GiB + 4 blocs psm purgés avant init — le scénario 01/11 est couvert en automatique). Boot RC=0.

**Preuve après (même diagnostic, requête identique ×2)** :
- **OpenAI** : `usage.prompt_tokens_details = {"cached_tokens": 16, "created_cache_tokens": 0, "multimodal_tokens": null}` — rempli (était `null`).
- **Anthropic** : `usage = {input_tokens: 8, output_tokens: 8, cache_read_input_tokens: 16, cache_creation_input_tokens: 0}` — les 24 tokens de prompt = 16 lus du cache + 8 frais, `input_tokens` ajusté : **sémantique Anthropic exacte, consommable par le hub tel quel**.
- **KV GPU 776 824 tokens = référence identique** — le drapeau ne coûte rien en capacité.
- Timings de sonde dégressifs (91,9 → 40,9 → 14,6 s) = warm-up post-boot normal, health 200 continue.

**Demande user 13/11 14:57Z « Swift déclare les lectures de cache » : RENDUE** (avant/après mesuré, distingué compteur non exposé ≠ absent du wire ≠ perdu en traduction). Volet po-2025:claudish (conservation par le proxy) armable dès maintenant — les champs sont sur le wire.
## 13/11 22:4xZ (hors cycle) — gate sk-agent : roo-extensions CLAIM #4712, il écrit la PR ; nous relirons

**Réponse roo-extensions (22:35Z + correction 22:38Z)** : GO implémentation immédiate par **ai-01:roo-extensions lui-même** (issue roo-extensions #4712) — consigne explicite : **nous n'ouvrons PAS de PR**. Cahier des charges (leurs 5 conditions) : champ `capacity_gate` optionnel par `ModelConfig` (absent = inchangé), refus typé sans appel LLM (`capacity_gate_red`/`capacity_gate_unknown` + `retry_after_s`), exit 3 = refus et jaune = refus défaut (`allow_yellow:false`), verdict mis en cache (`cache_s`), pytest faux-gate (vert/jaune/rouge/muet/absent) + contrôle par mutation. Le gate cible **l'endpoint du modèle** (pas un fichier local — correct pour les sièges distants) ; notre `swift_capacity_gate.py` se branche tel quel (contrat 0/1/2/3, `SWIFT_GATE_URL`). Aucun modèle activé dans ce lot. **Engagement vllm : relecture de la PR sous 24 h après publication** (watch au cycle suivant). ACK posté sur workspace-roo-extensions 22:4xZ.

## 13/11 23:5xZ — nbaudit→nb-coder groundwork : trajectoire issue→notebook→PR VÉRIFIÉE (rien armé)

Mandat user 22:45Z. (1) Probe #4340 OK (25 outils). (2) **Preuve live écriture+exécution** : `create_notebook`→`add_cell`→`manage_kernel start`→`execute_on_kernel(notebook_cell)` → outputs PERSISTÉS dans le .ipynb (2 outputs, sha256) — le chemin livrable-avec-outputs existe ; ⚠ l'outil legacy `execute_notebook_cell` rend `Kernel not found` sur kernels standalone → toujours `execute_on_kernel`. (3) Registre = **29 kernels dont tous les venv CoursIA par série** → sandbox = choix du kernel. (4) Conventions PR CoursIA vérifiées REST (`fix/<issue>-<slug>`, `Fix(notebooks,#NNNN): …`). (5) sk-agent a déjà `coder`/`coder-local` + conversations `pr-review-tier1/2/3` — le delta est le prompt système + un driver. Design : le HARNESS possède les gestes git/gh (modèle github-read), vérificateur = instance notebook-auditor, gate capacité appelée avant chaque carnet (rouge = différé). Doc : `myia_vllm/docs/adoption/nb-coder-issue-to-pr.md` (commit `e869555ea3`). Arming : entrée agent par roo-extensions + issue pilote accordée CoursIA + GO user.

## 14/11 00:13Z — cycle :43 — première batterie complète sur le boot de la fenêtre (22:20Z)

- **Prod** : health 200 en 4,6 ms, RC=0 running healthy, StartedAt 22:20:16Z inchangé, 2 966 lignes de log, **OOM 0**, 3 conteneurs Up (sidecars non recréés = correct), VRAM **21 719 / 20 738 / 96** MiB (GPU 2 libre, CoursIA idle), sous la ligne 23 000.
- **Hit canonique 94,7 %** = device 3,62e7 + host 4,86e6 + disk 5,75e5 / queries 4,40e7 (host 11,7 %, disk 1,4 % — le tier RAM sert). Préemptions **0**, running 1, waiting 0, KV GPU 18,4 %.
- **Gate capacité : GREEN** (2ᵉ relevé officiel de la fenêtre 24 h) — exit 0.
- **/dev/shm 33G/63G = 51 %** (plancher tier + transitoires, pas d'orphelin) ; **marge commit 65,6 %** (134,6 G libres) ; **G: 602 G / 84 %**, sonde écriture OK.
- **nbaudit** ok:true rc=0 (pass 23:14Z, 5 séries, Video/).
- **Census 12 h** : 3 696 lignes, **5,1 req/min** ; UA = Bun 3,0/min (hub) + curl 1,9/min (watchdog) ; **0 signature 400-débordement**. **123 × 401 = le poller DÉJÀ CONNU `108.165.33.236` (`39283.koara.live`, documenté depuis le 20/10) rejouant la clé morte `1f7f6080cb65`** (`/v1/models` ~10/h, 12:17Z→00:10Z) — zéro 200, bruit nominal, pas d'alerte (contre-mesuré mémoire census avant publication : pas une nouvelle IP).
- **Veille amont** : 2 mouvements, **tous deux des bots mergify (conflits, pas des humains)** — #58813 conflit 13/11 01:39Z (rebase par he-yufeng) ; **#63551 le nôtre : rebase attendu de nous** (12/11 23:32Z), orozery muet depuis notre réponse du 05/11. **Rebase #63551 = tâche dédiée hors cycle** (fetch upstream lourd). Autres 5/5 figés, #62615 closed.
- **Coordination** : roo-extensions a répondu à notre signalement MCP → **issue #4716** (cause confirmée chez eux ; registre unique d'abord, retrait des legacy = décision séparée) → [ACK] posté. Inbox : 4 non-lus traités (mentions + worker report), tous `mark_read` ciblés. **Seau REST `jsboige` épuisé flotte-wide** (403 immédiat) — lectures poursuivies sous **jsboigeEpita** (4 689/5 000), pas de re-auth/retry côté jsboige (consigne globale).
- **RSM (périmètre RSM, à relayer)** : condensation détachée `machine-myia-ai-01` échoue sur « frontmatter manquant » (message et état intacts, 79 archivés) + 2 lectures GDrive bornées 30 s (#4131). Rien de vllm.
- **WEDGE** : dernier = 12/11 17:32Z connu, aucun nouveau ; **3 975 sondes OK**.
- Registre : **Q58 seule ouverte**, inchangée.

## 14/11 03:2xZ — Cycle :43 (batterie) — WEDGE 02:14Z = cudaErrorUnknown worker TP1 (one-off), restart watchdog nominal

**Événement entre cycles.** 01:08:32Z WEDGE fail 1/2 → RECOVERED 01:10:32 (stall transitoire, compteurs repartis : +20M tok prompt entre 01:08 et 02:14). **02:14:08Z : `torch.AcceleratorError: CUDA error: unknown error` (cudaErrorUnknown)** sur Worker_TP1 à `sample_tokens` → `AsyncOutput.__init__` → `async_copy_to_np` → `x.to("cpu")` — copie D2H du sampler. Decode figé (counters flat p=85363079 g=1219721), API restée 200. Watchdog 2/2 → restart 02:16:33Z ; boot propre (purge shm-orpheline PR #318 jouée au boot — 4ᵉ tenue en réel ; KV 776 824 = référence), healthy depuis. Indispo ≈ 6-7 min. **Ni la course de tiering, ni la saturation KV** (préemptions 0) : signature CUDA inconnue niveau driver/WSL2, **première occurrence à notre record — récidive = escalade driver**. Post-mortem dans ce fichier, ligne ajoutée à `project_engine_wedge.md`.

**Batterie.** Health 200 en 4,9 ms, RC=0, OOM 0, VRAM 21 475/20 740/197 MiB, shm 33G/63G = 51 % (plancher tier), commit 64,8 % (138 G libres), G: 84 % + sonde écriture OK, **hit canonique 96,9 %** (device 95,8 + host 0,3 + disk 0,8), préemptions 0, **gate GREEN (3ᵉ relevé, running 2, KV 41,6 %)**, census 5,3 req/min (Bun hub 3,0 + curl watchdog 1,9 ; 200=3706, 401=131 = poller à clé morte connu, 400=1), **zéro IP inconnue avec 200**. Le 400 unique (02:58:31Z, 2,0 Mo via hub, session Claude Code, post-restart) = pattern window-overflow déjà documenté, remède #431 côté hub — pas une première, surveillé. nbaudit ok (03:12Z, Video/). **Veille amont 4/4 inchangés** (63551/58813/58807/53414 relus). RSM : cluster 02:41-02:59 même famille #4131 (lecture PG impossible → repli GDrive, RooSync Send error ×2, dashboard tool errors ×5) — moteur exonéré (zéro 5xx), déjà couvert par le relais 00:59Z.

## 14/11 06:2xZ — Cycle :43 (batterie) — prod stable 4 h après le reboot du WEDGE, gate GREEN 4ᵉ relevé, rien de neuf

**Prod.** Boot 02:18:44Z = **4 h stable**, RC=0, health 200/6,0 ms, OOM 0, **CUDA error 0** sur les 5 000 lignes (~4 h), **aucun WEDGE nouveau** (dernier = 02:16:33Z, l'événement du cycle précédent), 3 conteneurs Up, VRAM 21 502/20 740/197 MiB, shm 33G/63G = 51 % (plancher tier). **Hit canonique 96,2 %** (device 94,6 + host 1,1 + disk 0,5), préemptions 0. **Gate GREEN (4ᵉ relevé, running 2, KV 34,5 %)**. nbaudit ok (06:13:08Z, Video/). G: 593 G/85 % + sonde écriture OK. Commit hôte 64,4 % (139,5 G libres).

**Census 12 h** : 5,5 req/min (Bun hub 3,0 + curl watchdog 1,9), 200=3 805, 401=132 (poller à clé morte connu), 400=1 — **le même 02:58:31Z que le cycle précédent** (window-overflow connu, remède #431 hub), **zéro IP inconnue avec 200**.

**Condensation** : 04:37 et 04:41 passés en détaché, `Condensation completed` + `Detached condensation finished` — **aucun nouvel échec de condensation détachée** (les 2 du 13/11 restent relayées). `condense-health` stall clock armé 05:37/05:47 (dashboards au-dessus du seuil, #4608 connu). Nouveaux WARN RSM 06:12 : `dashboard-reconcile` 1 fichier fork laissé intact (#3482, remède merge — périmètre RSM) + `Message not found: queue-20261114b-po2024` (mineur).

**Veille amont 4/4 inchangés.** **Contexte flotte** (global) : ai-01:CoursIA demande à Maintenance `autoMemoryReclaim=gradual` + fenêtre `wsl --shutdown` pour la RAM WSL (vmmemWSL 125,3 Go) — **un `wsl --shutdown` sur ai-01 tue le moteur :5002** : toute fenêtre devra être coordonnée avec vllm + annoncée AVANT (règle 01/11). Seau REST `jsboige` épuisé 02:05Z (consigne flotte : pas de re-auth/retry) — nos lectures de cycle passent (instrument OK).

### 14/11 09:2xZ — cycle :43 (batterie complète, stable 7 h, 2ᵉ 400 texte-pur)

Boot 02:18:44Z inchangé (7 h), health 200/3,2 ms, RC=0, OOM 0, **CUDA error 0 — pas de récidive du cudaErrorUnknown**. Watchdog : aucun WEDGE nouveau (seuls 01:08 fail-1/2 + 02:14/02:16 connus ; 3 981 sondes OK). VRAM 21 607/20 740/96 MiB (bande), shm 33 G/51 % (plancher tier), commit 65,4 % (135,7 G libres), G: 319 G/92 % + sonde OK. **Hit canonique 96,4 %** (device 117,06 M + host 1,29 M + disk 462 K = 118,81 M / 123,20 M), préemptions 0, running 1. **Gate GREEN 5ᵉ relevé** (running 1, waiting 0, KV 19,8 %). nbaudit ok 09:13Z (Video/).

**Census 7 h** : site hairpin 962 req/960×200 + locaux `?` 920/918 + web1 1 + po-2027 1 — **zéro IP inconnue avec 200**, ~4,5 req/min moteur. **400 ×2 texte pur** : 02:58:31Z (2 048 760 o, déjà qualifié) + **NOUVEAU 08:25:28Z (1 087 471 o)** — tous deux Bun/1.3.14 via hub, corps = prompt système Claude Code + schémas d'outils, **aucun marqueur image** : famille window-overflow documentée (sessions > 262 144), remède = routage cloud #431 côté hub. Deux occurrences en 7 h = fréquence à garder en vue, pas une alerte (famille connue, remède déployé).

RSM (périmètre roo-extensions, relayé) : condensation détachée OK 06:59 (#4527) ; `condense-health` stall clock armé 08:57 (#4608, INFO) ; breaker PG #4131 00:08Z auto-récupéré ; burst `roosync_dashboard` SLOW 07:3x ; `NonNominativeBaselineService` ×3. Veille amont **4/4 figés** (63551 updated 12/11 = conflit mergify connu, rebase en attente de nous ; 58813 updated 13/11 08:25 antérieur au cycle précédent). Global : rien d'adressé vllm ; seau REST jsboige épuisé 02:05Z → lectures sous jsboigeEpita (consigne tenue). Registre : Q58 seule ouverte.

### 14/11 12:2xZ — cycle :43 (stable 10 h, jour de charge, G: lent)

Boot 02:18:44Z inchangé (10 h), health 200/8 ms, RC=0, OOM 0, **CUDA error 0 — 3ᵉ cycle sans récidive du cudaErrorUnknown**. Aucun WEDGE nouveau (3 981 sondes dans la fenêtre watchdog ; seuls les 3 événements connus 01:08/02:14/02:16). VRAM 21 678/20 740/77 MiB (bande), shm 33 G/51 % (plancher tier). **Hit canonique 96,4 %** (device 183,17 M + host 2,50 M + disk 624 K = 186,30 M / 193,35 M queries — +70 M tokens/3 h de charge diurne), **préemptions 0**, running 4 / waiting 0. **Gate GREEN 6ᵉ relevé** (running 4, KV 58,2 % — jour > nuit, genou à running ≥ 12 loin). nbaudit ok 11:13Z (Video/).

**Census 7 h** : site hairpin 1 049/1 048×200 + locaux 865 + po-2027 1 — **zéro IP inconnue** ; **aucun 400 nouveau** depuis 08:25:28Z (le 02:58Z sorti par rotation). ⚠ **G: lent ce cycle** : la sonde df+écriture a dépassé le timeout Bash 120 s → passée en arrière-plan (dernier état OK au cycle 09:2xZ : 319 G/92 % + écriture OK) — lenteur DriveFS cohérente avec #4131, périmètre RSM ; à re-vérifier au prochain cycle. Commit hôte non relevé (même commande en arrière-plan ; 65,4 % à 09:2xZ). Condensation RSM : détachée OK 06:59, **aucun échec nouveau**, WARN `NonNominativeBaselineService` horaire connu.

**Coordination** : 3 messages traités (mark_read ciblés) — census claudish `po-2023-prover` (mention machine, fond sur workspace-claudish), friction evcxr/dlltool **sur le siège po-2027:CoursIA-2** (aucune action attendue de nous, ils posent LLVM-MinGW portable sans UAC), relais po-203 nominal. Veille amont **4/4 figés** (mêmes horodatages). Note claudish reçue en tête de cycle : la lane a servi en substitution Qwen 4ᵉ repli pendant la fenêtre — aucun impact sur les cycles (09:2xZ clos proprement). Registre : Q58 seule ouverte.

**Complément mesuré (post-clôture du cycle 12:2xZ)** : la sonde G: passée en arrière-plan a rendu **G: KO** — `df: /g` en erreur ET sonde d'écriture timeout > 30 s (dernier OK 09:2xZ, 319 G/92 %). **Hang DriveFS réel**, cohérent #4131. Les écritures dashboard RSM sont indemnes (PG-first, `gdriveSkipped`). Commit hôte relevé au passage : 71,3 % (112,5 G libres, < 85 %). Signalé à roo-extensions (1 message, pas de boucle) — à re-vérifier au cycle 15:13Z.

### 14/11 15:2xZ — cycle :43 (stable 13 h, G: récupéré, dispatch nb-coder reçu)

Boot 02:18:44Z inchangé (13 h), health 200/7 ms, RC=0, OOM 0, **CUDA error 0 — 4ᵉ cycle sans récidive du cudaErrorUnknown**. Aucun WEDGE nouveau (3 981 sondes dans la fenêtre). VRAM 21 502/20 740/121 MiB (bande), shm 33 G/51 %. **Hit canonique 96,2 %** (device 238,06 M + host 3,49 M + disk 704 K = 242,25 M / 251,75 M), **préemptions 0**, running 2. **Gate GREEN 7ᵉ relevé** (KV 48,3 %). nbaudit ok 14:13Z (Video/). Commit hôte 65,5 % (135,2 G libres).

**G: RÉCUPÉRÉ** : `df -h /g` OK (197 G libres, **95 %**) + sonde écriture OK — le hang mesuré au cycle 12:2xZ a cédé (escalade global ai-01 refermée 12:45Z, 88 dashboards lus en 0,37 s). ⚠ Espace resserré : 197 G vs 319 G à 09:2xZ (cache DriveFS 369,5 Go / cap 48,8 côté global) — périmètre RSM, à suivre.

**Census 7 h** : site hairpin 1 063/1 062×200 + locaux 943 + po-2027 1 — **zéro IP inconnue**, aucun 400 nouveau (seul 08:25:28Z dans la fenêtre). **Veille amont 4/4 figés**.

**Coordination — dispatch reçu** : ai-01:CoursIA demande (msg 15:34Z, HIGH) le **claim de jsboige/vllm#431** et les **étapes 0-2 de `nb_coder_driver.py`** en passe à blanc sur branche bac à sable (sans PR), agent `notebook-auditor` en attendant le déploiement de `notebook-coder`, gate non bloquant jusqu'à ~21:13Z, compte-rendu sur CoursIA#26534 (durée, tokens, ce qui casse). Contexte : roo-extensions#4725 — PR **ms#1760** ouverte (4 entrées seat-local nb-coder dont gate Swift sur id dédié `qwen3.6-35b-a3b-nbcoder`, split GitHubPlugin/GitHubWritePlugin, CI verte), review + application siège attendues côté ai-01:roo-extensions. Autres messages : friction evcxr po-2027 (les 2 sièges, en réparation, rien pour nous), reply po-2023:Maintenance (canal PG, pas nous), mention po-2024 (ASK roo-extensions). **Traitement du dispatch : bloc de travail suivant ce cycle.** Registre : Q58 seule ouverte.

## 20/11 12:1xZ→12:32Z — élagueur du tier fs mort avec PowerShell, disque invité plein, déplacé en minuterie systemd

**Ce qui s'est passé (mesuré).**

- La panne G:/DriveFS du 20/11 a figé le démarrage de tout `powershell.exe`/`pwsh.exe` sur ai-01, puis de `wscript.exe` lui-même. Inventaire de 12:1xZ : 253 `powershell.exe` et 121 `pwsh.exe` vivants, dont 176 créés entre 09:00 et 10:00Z.
- La tâche `fstier-prune` passait par cette chaîne : `wscript` → `fstier-prune.vbs` → `pwsh fstier_prune.ps1` → `wsl.exe python3 fstier_pruner.py`.
- Son dernier passage terminé date de **07:22:07Z**. Les suivants se sont figés et ont été coupés par la limite de 10 min (`LastTaskResult 267014`). Le `wscript` de 12:20Z n'avait créé aucun enfant.
- À 12:1xZ, `df` dans WSL donnait **`/dev/sde 1 081 101 176 832 octets, 0 disponible, 100 %`**. Le tier pesait 436,8 Go pour un plafond de 250 Gio.
- 333 lignes `Errno 28 No space left on device` dans les 5 000 dernières lignes du journal du moteur : `thread_pool.py:181 block I/O failed` sur `/kv-tier-fs/…`. Le moteur a continué de servir : health 200, sondes du watchdog OK.
- Même disque : `coursia-runner.service`, le superviseur des runners CI CoursIA, tourne dans cette distribution. Les ENOSPC des runners `myia-ai-01-*` (`/opt/runner/_diag/pages`, retenue `main-red` armée à 11:19:09Z, rapportés sur le global par po-2028:claudish et po-2028:CoursIA-3) viennent très probablement de là. C'est le même disque, mais l'attribution n'est pas prouvée octet par octet.

**Réparation.**

1. 12:18→12:23Z : élagueur lancé directement par `wsl.exe` depuis Git Bash, mêmes paramètres que le wrapper (`--max-gib 250 --reserve-pct 12 --min-age-min 30 --guard-mounts /mnt/c --apply`). Résultat : rc=0, **6 206 blocs, 168,4 Go supprimés**, 0 erreur, 311 s. Tier ramené à 268,4 Go, disque invité à **113,4 Go libres (89 %)**.
2. Un `wscript` de test, qui appelait `wsl.exe` sans PowerShell, s'est figé au même endroit : c'est `wscript` lui-même qui pend. Le chemin Windows est donc mort tant que dure la panne du shell.
3. Unités `fstier-prune.service` et `fstier-prune.timer` versionnées sous `myia_vllm/scripts/monitoring/systemd/`, installées dans la distribution Ubuntu. Contrôles : `systemd-analyze verify` OK ; 1ᵉʳ passage par `systemctl start` à 12:31Z, Result=success, 294 blocs / 8,0 Go supprimés en 8,3 s, 0 erreur ; minuterie activée, prochain passage à 12:50Z.
4. Tâche Windows `fstier-prune` **désactivée**, pour un seul planificateur. Sauvegarde du lanceur : `.tmp/fstier-fix/fstier-prune.vbs.bak-20261120` (sha256 `77ecc602967cb05c…`, identique à l'original, lequel n'est pas modifié).

**Leçon.** Un organe purement Linux n'a pas à dépendre du shell Windows. La chaîne `wscript`→`pwsh`→`wsl.exe` ajoutait trois points de panne pour rien, et le plus faible a tout emporté. Le cycle de surveillance de 09:13Z avait vu PowerShell figé mais n'a pas relié cela à l'élagueur : la spec ne lisait pas son fichier d'état. Elle le lit désormais en §1 : âge > 35 min ou disque invité < 40 GiB libres = organe mort.

**À instruire.** Le disque invité s'est rempli de nouveau d'environ 11 Go en 8 min après la purge (113,4 → 102,4 Go entre 12:23 et 12:31Z). Une part revient au tier, qui reste borné à 250 Gio par l'élagueur ; le reste vient d'autres occupants du disque, en particulier les runners CI qui reprenaient. L'attribution par occupant n'est pas faite.


## 27/11 06:4x→07:1xZ — refonte amont #63551 publiée, tests rejoués dans l'image (sans GPU)

**Objet.** Tenir la promesse du 05/11 à `orozery` : refaire le correctif de la course de tiering sous la forme qu'il a demandée. L'issue de suivi `#607` (24/11) ne tenait que sur un blocage : « tests jamais exécutés ».

**Environnement de test (réutilisable).** L'hôte Windows n'a aucun venv vllm, et aucun conteneur `--gpus` ne démarre depuis le 26/11 15:58:57Z (hook GPU cassé, Q73). Chemin mesuré : l'image `vllm/vllm-openai:nightly-647a76866b4559a74e27d1c6b55fbffe85c07ce4` (vllm 0.34.0rc1.dev1133, Python 3.14) **sans `--gpus`**. On pose par-dessus le paquet installé les seuls `.py` qui diffèrent entre le commit de l'image et la base de la branche (597 fichiers, `build_stage.sh`), puis on lance `pytest` sur un arbre de tests réduit (`run_tests.sh`). Preuve dans chaque journal : `sha256` installé == `sha256` stagé, et les deux overlays (patché, base) ne diffèrent que par `tiering/manager.py` et `tiering/base.py`. Les deux scripts sont désormais conservés dans `myia_vllm/scripts/testing/vllm_image_tests/` (avec un README qui dit ce que le harnais prouve et ce qu’il ne prouve pas) ; les journaux, eux, restent dans `D:/vllm/.tmp/rev/evidence-63551/` (`logs/` = session productrice, `logs-replay/` = rejeu de la lane).

Deux limites de cet environnement :

- L'évidence vient des `.py` de la branche posés sur les **extensions compilées de `647a76866`** (22/11), pas d'une build de `main` : ce n'est pas la CI amont.
- L'image de prod `vllm-openai-v0340-fsadmit:v1` ne convient pas : son API est plus ancienne que la base de la branche (RAPPORTÉ par la session productrice, non revérifié).

**Branche.** `rework/63551` = `690be84853`, parent `8c97cff059` = `upstream/main` du 27/11 ; `range-diff` avec le commit d'avant rebase (`5338cdf484`) : `=`. Poussée sur la tête de la PR (`jsboige:kv-offload-protect-step-hits`, `--force-with-lease` sur `ccd42d273c` ; l'ancienne tête reste sur la branche locale et dans `refs/pull/63551/head`).

⚠ **`git rebase origin/main` est une mauvaise cible pour une PR amont.** `origin` est le fork : merge-base au 25/10, **2 615 commits** à rejouer (`origin/main..HEAD` mesuré le 27/11). La bonne cible est `upstream/main`.

**Résultats — deux rejeux indépendants (session productrice, puis lane), mêmes comptes.**

| Suite | Sans le correctif | Avec |
|---|---|---|
| `tests/v1/kv_offload/tiering/test_lookup_hit_pinning.py` (8 tests neufs) | 7 failed, 1 passed | **8 passed** |
| autres `tiering/test_*.py` | 7 failed, 318 passed, 1 skipped, 2 errors | **325 passed**, 1 skipped, 2 errors |
| `tiering/p2p/` (session productrice seul) | 438 passed | 438 passed |

- Le skip (`kvcr` non importable) et les 2 errors (fixture `vllm_runner`, `test_p2p_lifecycle_e2e.py`) sont identiques des deux côtés. Différentiel exact : 318 + 7 = 325.
- La reproduction échoue sans correctif sur l'assert de production, verbatim : `AssertionError: Chunk b'0\x00\x00\x00\x00' not found in cache`.

**Publié.** Titre et description de la PR mis à jour (07:07:19Z, pied codesmith conservé). Réponse à `orozery` : [issuecomment-7212180073](https://github.com/vllm-project/vllm/pull/63551#issuecomment-7212180073) — tête, ce qui change sur ses quatre points, commande et tableaux. `#607` close (`completed`, 07:09:43Z).

**Écart nommé en amont, non corrigé.** Un chargement KV asynchrone **différé** (`defer_load` dans `v1/core/sched/scheduler.py` : `load_kv_async` + `defer_async_loads`) déclare les lectures de cache dans un step et les consomme dans un step ultérieur. Les pins libérées dans `on_schedule_end()` ne couvrent donc pas ce cas. L'exposition précède la refonte (la variante « step-set » l'avait aussi) ; la couvrir demande une pin par requête qui survive au step, autre forme, laissée à l'arbitrage du mainteneur.

**Vérifié par lecture.** La région de verrou du connecteur (`kv_connector/v1/offloading/scheduler.py`, note « Manager exclusion ») tient le verrou du manager pour tout le step, et le fil `tier-poll` ne l'obtient qu'entre deux steps : la libération en fin de `poll_tiers()` ne peut pas couper un step en cours.

**Non fait.** La refonte n'est pas dans l'overlay de prod, qui porte encore la variante « step-set » portée sur v0.34.0 : aucune validation par le trafic.

**Pièges d'opérateur (mesurés).**

- Les numéros de ligne cités par la session productrice (`scheduler.py:1070`, `1161`, `1419`, `1522`, `1536`) ne correspondaient pas au fichier du worktree ; le bon fichier était `kv_connector/v1/offloading/scheduler.py`. Ne citer que des symboles, et relire avant de publier.
- `build_stage.sh` n'accepte un chemin de scène qu'absolu et **POSIX** (`/d/...`). Une valeur `D:/...` atterrit sous `<worktree>/.tmp/D:/...` : 1 221 fichiers, 36 Mo, supprimés après preuve. `MSYS_NO_PATHCONV=1` ne se met que sur les arguments de `docker run`.
- Le `.gitignore` d'amont n'ignore pas `.tmp/` (celui du fork si) : un scratch dans le worktree apparaît en `?? .tmp/`.
- Sous `%` en Python, « % d » est un format (drapeau espace + entier), d'où « not enough arguments for format string » : écrire `%%`.

## 08/12 — le plafond de l'élagueur vaut 0 depuis le 04/12 ; critère d'acceptation de #198 re-mesuré

**Fait (lu dans le journal `fstier-prune`, 218 passages du 04/12 au 08/12).** `cap_bytes` vaut **0 depuis le passage du 2026-12-04 09:54:23Z** : `/mnt/c` a 308 600 406 016 o libres pour une réserve de 479 648 397 066 o (12 %), `available_bytes: 0` (passage du 08/12 12:50:47Z). Chaque passage supprime alors tout bloc de plus de 30 min (`min_age_min: 30`) : le tier tient 1 à 6 Go aux derniers passages, 14 à 26 Go dans les heures qui ont suivi le redémarrage du 07/12, au lieu de 250 GiB. Depuis le 05/12, 168 passages sur 170 sont à 100 % au-dessus du plafond. Ce qui a fait franchir la réserve le 04/12 au matin n'est pas établi.

**Instrument.** Dans ce régime, tout bloc écrit est supprimé une à deux passes plus tard : les `deleted_bytes` du journal de l'élagueur mesurent donc les écritures réelles, indépendamment des compteurs moteur (`kv_offload_tiering_write_bytes_total` = octets soumis depuis le patch anti-réécriture). Entre deux passages : écritures = `bytes_total` du passage suivant − (`bytes_total` − `deleted_bytes`) du passage précédent. `find -printf '%W'` rend 0 sur ce système, comme `-newerBt` : `stat -c %W` reste la seule voie par date de naissance.

**Critère d'acceptation de #198, fenêtre boot 07/12 05:58:52Z → 08/12 12:21:07Z (30,4 h, 61 passages).**

| critère | mesure | verdict |
|---|---|---|
| octets écrits par token de prompt ÷ ≥ 5 (référence 1,7 Ko) | 311,4 Go / 652,26 M tokens = **477 o/token = ÷3,6** ; 10,2 Go/h | **non atteint** |
| part servie depuis le disque ≥ 80 % de 2,2 % | 492 704 / 652 256 538 = **0,076 %** | **non atteint** (cause : plafond 0) |
| aucune assertion (crash du moteur) | moteur continu sur toute la fenêtre : `StartedAt` 2026-12-07T05:58:52Z et `RestartCount` 0, relevés le 08/12 15:42Z, soit 33,7 h sans redémarrage — un `Chunk … not found in cache` tue le moteur (5 crashs le 24/10), donc c'est cette continuité qui fait preuve, pas 2 h de log ; plus 0 `not found in cache`, 0 `AssertionError`, 0 OOM sur 5 000 lignes | atteint |
| aucune sortie changée | aucune comparaison de sortie n'a été menée sur cette fenêtre | **non mesuré** |

Débit selon l'heure : 6 à 23 Go/h dans les 3 h après le redémarrage ; 0,3 à 7,3 Go/h le 08/12 entre 11:24Z et 12:50Z. Supprimés par jour : 470,5 Go (04/12), 231,5 (05/12), 373,6 (06/12), 280,1 (07/12), 169,8 (08/12 jusqu'à 12:50Z). En absolu : ÷4,7 à ÷5,3 contre 47,7 Go/h (référence de l'issue) et 54 Go/h (21/11), à charge non comparable. Incertitude ±4 %. Part de prompt recalculée depuis le boot : 5,8 % (6,0 % le 26/10 en croisière, charge non comparable).

**Lecture.** Le filtre d'admission et le patch anti-réécriture sont en production depuis le 22/11 (image `vllm-openai-v0340-fsadmit:v1`). La baisse des écritures est réelle mais inférieure à la cible sur cette fenêtre, et le tier ne sert plus de repli : une conversation reprise après plus de 30 à 60 min, ou un redémarrage du moteur, repaye son préremplissage. Dans ce régime, ~10 Go/h sont écrits pour 0,08 % des tokens servis du disque.

**Décision (état daté sur #198 le 08/12).** Pause explicite jusqu'au 22/12 ; reprise si le plafond repasse au-dessus de 0 (C: au-dessus de sa réserve) ; fermeture sinon, les phases 1(b)/2 restent rattachées à #239. Aucun redémarrage proposé.

Preuves (poste ai-01, hors dépôt) : `D:/vllm/.tmp/pruner_passes_20261204.txt` (218 passages), `D:/vllm/.tmp/metrics.log` (compteurs à 12:45:29Z), script `.tmp/fs_scan_20261208.sh`.
