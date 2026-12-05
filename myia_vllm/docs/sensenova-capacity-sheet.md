# Fiche de capacité servie — SenseNova-Loop-9B-AWQ (po-2025:5003)

**Mesuré le 05/12/2026** sur le siège `myia-po-2025:vllm`, moteur démarré le 04:03:12Z
(`RestartCount=0` ; boot consécutif à la relance de Docker Desktop par le garde Maintenance à
04:01:40Z, moteur revenu en 72 s). Remplace [`frognano-capacity-sheet.md`](frognano-capacity-sheet.md),
qui décrit le modèle précédent et n'est plus servi sous aucun alias.

Destinataires : les lanes qui délèguent au tier mini (product owner du canal : `roo-extensions`).
Chaque chiffre ci-dessous est **mesuré** ; la commande de reproduction est en §7 et ce qui n'est
pas mesuré est listé en §8.

## 1. Configuration servie

| Paramètre | Valeur | Source |
|---|---|---|
| Modèle | SenseNova-Loop-9B-AWQ (quant `auto_awq`, dtype bf16) | log de boot, `quantization=auto_awq` |
| Noms servis | `sensenova-9b`, `mini`, `frognano-4b` | `--served-model-name` |
| Contexte (`max_model_len`) | **65 536 tokens** | log de boot |
| Thinking | **ON par défaut** (`default_chat_template_kwargs.enable_thinking=true`) | log de boot |
| Parseurs | raisonnement `qwen3`, outils `qwen3_coder` | log de boot |
| `max_num_seqs` / `max_num_batched_tokens` | 8 / 4 096 | log de boot |
| Cache KV total | **150 440 tokens** (8,24 GiB) | `GPU KV cache size` |
| Type de KV | `auto` (bf16) | `kv_cache_dtype=auto` |
| `block_size` | 272 | `kv_lcm block sizes 272` |
| Concurrence max au contexte plein | **2,30** | `Maximum concurrency for 65,536 tokens` |
| Préfixe partagé | activé, hash `sha256` | log de boot |
| `gpu-memory-utilization` | 0,85 (13,6 GiB visés) | log de boot |
| Empreinte moteur | **4,448 GiB** RAM / 14 GiB | `docker stats` |
| VRAM au repos (après banc) | **14 552 / 16 384 MiB**, 61 °C, 0 % util | `nvidia-smi` |

**À retenir** : à 65 536 tokens de contexte, le cache KV ne tient que **2,30 conversations
pleines**. C'est le prix du gain de contexte (FrogNano : 32 768 → 13 contextes, mais 426 K tokens
de cache fp8 sur un modèle 4B). La contrainte à l'échelle d'une horde n'est donc plus le débit
mais la **taille des contextes simultanés** : 8 requêtes de 8 K tokens occupent ~44 % du cache.

## 2. Budget de génération : `max_tokens ≥ 4096` (mesuré, à ne pas contourner)

Avec thinking ON, le raisonnement sort dans `reasoning_content` **avant** la réponse. Mesuré sur
le corpus de §3 :

| Budget | Appels | Ont produit un `content` | Verdict |
|---:|---:|---:|---|
| 1 024 | 13 | **0 / 13** | le raisonnement a consommé tout le budget, `content` vide |
| 4 096 | 13 | **13 / 13** | réponse complète, verbatim exact aux 3 niveaux |

Un `max_tokens` à 1 024 ne mesure pas la capacité du modèle, il mesure sa réflexion. La règle
`≥ 4096` est déjà portée par `.claude/agents/mini-delegator.md`.

## 3. Débit et latence (mesurés, budget 4 096)

Corpus de mesure : 32 lignes de la forme du journal du gouverneur, instruction d'extraction
verbatim des lignes contenant `WARN` (4 attendues), température 0, prompt de 1 339 tokens.
Commande en §7.

| Concurrence | Débit agrégé | Débit par requête | TTFT médian | TTFT max | Latence méd. | Latence max | Verbatim |
|---:|---:|---:|---:|---:|---:|---:|---|
| **N=1** | **43,2 tok/s** | 43,2 tok/s | 0,44 s | 0,44 s | 38,61 s | 38,61 s | 1/1 exact |
| **N=4** | **147,3 tok/s** | 36,9 tok/s | 1,23 s | 1,84 s | 45,18 s | 45,25 s | 4/4 exact |
| **N=8** | **274,3 tok/s** | 34,4 tok/s | 1,69 s | 2,83 s | 48,45 s | 48,61 s | 8/8 exact |

Les tokens comptés incluent le raisonnement (N=1 : 1 667 tokens de complétion pour 2 651
caractères de raisonnement + la réponse). La latence de 38-49 s est celle d'une extraction
**avec thinking** ; c'est le régime servi.

Portes de capacité : mono ≥ 20 tok/s → **43,2 ✓** ; N=8 ≥ 100 tok/s → **274,3 ✓**.

## 4. Latence sur charge réelle (banc 91 items, passes s42/s43 du 04/12)

| Statistique | Passe s42 | Passe s43 |
|---|---:|---:|
| Latence médiane | 6,28 s | 5,40 s |
| p95 | 24,50 s | 23,91 s |
| Maximum | 48,12 s | 47,70 s |
| Items coupés (`finish=length`) | 0 | 0 |

Une délégation courante rend la main en ~5-6 s ; les 5 % les plus longues coûtent ~25 s. Le
maximum ~48 s correspond aux items où le raisonnement est le plus long, pas à une troncature.

## 5. Qualité de référence

Adoption du 03/12, banc 91 items à oracles v2, T=1,0 : **84,0/91 en moyenne sur 6 passes**
(03/12 ×4, 04/12 s42/s43 = 84 et 83), 0 item coupé. Banc 120 items portatif à T=0 :
**116/120 thinking ON contre 88/120 OFF** (29 gagnés, 1 perdu, rejeu des 2 `length` → 118).
Ce sont ces chiffres qui justifient le tier ; ils ne dépendent pas des mesures ci-dessus.

## 6. Ce que la fiche ne couvre pas

- **Un contexte plein de 65 536 tokens** : non mesuré (le corpus de §3 en fait 1 339). La
  concurrence 2,30 est le calcul du moteur, pas une mesure de latence à 65 K.
- **N=16** : impossible, `max_num_seqs=8`.
- **Comportement à saturation du cache** : la préemption n'a jamais été observée
  (`num_preemptions_total=0` depuis le boot).
- **Multilingue et vision** : non validés sur ce modèle.

## 7. Reproduction

```powershell
# Débit / latence / verbatim, N=1,4,8, budget complet
python -c "import os,sys,runpy; os.chdir(r'D:/dev/vllm/.tmp/bench'); \
  sys.argv=['bench','--concurrency','1,4,8','--model','sensenova-9b','--max-tokens','4096']; \
  runpy.run_path(r'D:/dev/vllm/myia_vllm/scripts/adoption/bench_capacity.py', run_name='__main__')"

# Configuration servie
docker logs --tail 4000 myia_vllm-mini-sensenova-9b 2>&1 |
  Select-String 'GPU KV cache size|Maximum concurrency|non-default args'

# Empreinte
docker stats --no-stream --format '{{.Name}} {{.MemUsage}}'
nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu --format=csv,noheader
```

Le script lit `VLLM_API_KEY_MINI` dans `myia_vllm/.env`, jamais en argument, et écrit
`bench_capacity_out.json` dans le répertoire courant.

## 8. Historique

- **05/12** : fiche créée sur le modèle servi depuis le 03/12 (bascule documentée dans
  `myia_vllm/_iteration_log/`), après remplacement de FrogNano-4B.
- L'ancienne fiche (`frognano-capacity-sheet.md`, 02/11) reste comme référence du modèle
  précédent : 32 768 de contexte, 426 473 tokens de KV fp8, 13 contextes, 115,2/532,2 tok/s
  à N=1/8.
