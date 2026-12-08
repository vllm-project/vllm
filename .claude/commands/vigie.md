---
description: Cycle de surveillance court du siège mini po-2025 (cron 8h) — santé moteur, thermique, gouverneur, compteurs adoption, [DONE] workspace-vllm.
---

# VIGIE vllm po-2025 (siège mini, SenseNova-Loop-9B depuis le 03/12, issue jsboige/vllm#70)

Cycle court ~3-5 min. Porté par cron session-only `17 */8 * * *` (8 h à :17 — 4 h → 5 h par le user le 29/10, puis **8 h par le user le 30/10** ; un ré-armement à 5 h le 03/12 venait du texte de ce fichier, corrigé ici) dont le prompt est une seule ligne invoquant cette commande.

## 1. Lectures (paralléliser autant que possible)

- **Dashboard** : `roosync_dashboard(read, type workspace, workspace vllm, section all)`.
- **Inbox DM** : traiter uniquement les DM adressés à `po-2025:vllm`. Les DM machine-level sont visibles par tous les workspaces (bug #3960) → hors-lane = ignorés, laissés non lus.
- **Machine** (PowerShell) : health moteur `:5003` (200 attendu), `docker stats --no-stream` (empreinte RAM/VRAM), GPU temp + util (`nvidia-smi`), vmmem host.
- **Gouverneur thermique** : se prononcer via SES PROPRES artefacts (`_logs/gpu-governor.log` heartbeat, `gpu-governor-state.json`, `governor-install-result.txt`) — jamais via l'énumération schtasks non élevée, qui est aveugle aux tâches SYSTEM. Les heartbeats de `gpu-thermal.log` sont ceux du logger (monitor-only), pas du gouverneur.

## 2. Seuils

- WARN empreinte moteur > 12/14 Gio (limite du conteneur).
- Critique : temp GPU ≥ 85 °C. WARN : temp ≥ 75 °C ET util < 10 % (signature pompe défaillante). Commit vmmem > 20 Go → WARN (le compteur de commit du CSV `commit-pressure` — pas le jeu de travail `vmmemWSL` du Gestionnaire des tâches, qui est de nature différente : rapporter les deux).
- Gouverneur muet/hb stale → WARN sur le dashboard, JAMAIS réinstallation (UAC unique de la lane déjà consommé le 06/10).

## 3. Adoption (mandat flotte — voir mémoire project-fleet-adoption-mandate)

- Compteurs moteur (`request_success_total`, finish reasons, erreurs) : delta depuis le cycle précédent.
- Qualifier chaque requête : **interne flotte** (sondes, gates, autres sièges, ai-01 T2/T3) vs **EXTERNE** (hors sièges vllm). Identifier l'origine via `claudish_traffic` le cas échéant.
- Nouveau consommateur externe détecté → ACK sur workspace-vllm (qui consomme, volume, régularité).
- **Un appel de délégation RÉEL par cycle** (mandat user 08/10 : « faire tourner le modèle de délégation en schedule »). Une micro-mission **utile au cycle** sur un preset `mini-*` — p.ex. résumer les derniers messages du dashboard, ou pré-trier un fichier sous `_logs/`. **Les quatre presets visent l'entrée `frognano-4b-thinking`** (le thinking twin ; l'entrée `frognano-4b` est le bras rapide, sans thinking), que le hub route vers SenseNova-Loop-9B : contrôler `model_used` dans la réponse. Le **thinking est ON** pour les presets (bascule du 03/12 07:31Z, le seul mode qui bat l'incumbent : +7,5 items à 2048, p = 0,0029) avec `max_tokens` 4096 côté presets — c'est le mode que les presets reçoivent, donc celui à exercer, et la délégation porte de l'usage réel sur le bras mesuré. Une réponse vide se **diagnostique** (lire `finish_reason` et `reasoning` : à `length` le raisonnement a mangé le budget), ce n'est pas une chaîne cassée ; et une micro-mission qui n'a pas besoin de délibérer passe `chat_template_kwargs: {"enable_thinking": false}` au **premier** niveau du corps. **Hôte de session périmé** : sk-agent charge sa config une seule fois au démarrage, donc `mcp__sk-agent__call_agent` prouve le câblage du lancement de la session, pas le câblage courant — une délégation qui doit prouver le câblage **courant** se joue depuis un **processus hôte neuf** (client stdio), la preuve se lit dans son journal. Consigner le résultat dans la ligne adoption ; un échec se rend en **WARN** (c'est un signal de chaîne cassée, pas un détail). Raison : ça fait bouger `request_success_total` par un **usage réel** au lieu d'une sonde, et ça prouve la chaîne sk-agent × sous-agents à chaque cycle. Coût : quelques centaines de tokens, aucune fenêtre de charge à annoncer.
- **… ET SA VÉRIFICATION, par un étage distinct du producteur** (mandat user 08/10 : « il faut des agents derrière qui vérifient que ce qui est produit est valable »). Une production du mini ne compte **que** vérifiée — le producteur n'est jamais son propre vérificateur. Deux modes, par ordre de force :
  1. **Exécution** — le plus fort, à préférer : choisir une micro-mission dont le résultat est **comptable** (« liste les items `[ASK]` et les questions ouvertes des 20 derniers messages du dashboard »), puis **recompter soi-même dans la source** (lecture du dashboard / `grep`). Le verdict **cite** ce qui a été exécuté, et le **nombre attendu vs obtenu**.
  2. **Étage distinct** — si la production n'est pas comptable (un résumé, un diagnostic) : la faire juger par un **autre** agent (`analyst`, tier médium), jamais par le même modèle. Voir le type `.claude/agents/mini-verifier.md`.
  **Interdit : accepter un « c'est exact » ou un « c'est fait » sans trace d'exécution.** Précédent mesuré (pilote d'audit de notebooks ai-01, 22/09) : appels d'outil sur **1 notebook sur 9**, verdict « exact » affirmé **sans que rien n'ait été exécuté**. Le verdict va dans la ligne adoption **avec sa source** ; un verdict sans source se rend en **WARN**.

## 4. Rendu

- **[DONE]** sur workspace-vllm : santé + thermique + ligne adoption (req interne/externe depuis dernier cycle) + points de watch.
- Qualificateurs systématiques : VERIFIÉ / RAPPORTE / SUPPOSE — jamais propager un fait non vérifié.
- Timestamps : le dashboard est en UTC, mes labels en locale — **UTC+1 en décembre** (le +2 vaut en heure d'été, piège mesuré le 03/12) — le préciser en cas d'ambiguïté.

## 5. Garde-fous

- JAMAIS de restart Docker sans cadre user.
- Si du travail de code a été fait dans le cycle : commit + push AVANT le rapport [DONE].
- Fin de cycle : `CronList` → si le cron vigie n'existe plus, re-créer `17 */8 * * *` (recurring, session-only) avec pour prompt une ligne invoquant `/vigie` — **un seul cron**, et 8 h est la cadence décidée par le user le 30/10.
