# Lane po-2025:vllm — instructions du siège (tier mini : SenseNova-Loop-9B depuis le 03/12)

## Migration du 03/12/2026 — SenseNova-Loop-9B-AWQ remplace FrogNano-4B

**Décision par règle pré-enregistrée, pas par impression.** Règle v2 figée le 03/12 ~01:30Z
**avant** la lecture du premier score candidat : chaque passe candidate ≥ moyenne de
l'incumbent, gain moyen ≥ +5 items sur 91 (oracles exécutables), test de signe exact poolé
p ≤ 0,05, deux passes minimum ; portes d'usage ≥ 20 tok/s mono-flux, ≥ 100 tok/s à N=8, ≤ 5 %
d'items coupés.

| Modèle | Passes (v2) | Moyenne | Gain | Signe poolé | Verdict |
| --- | --- | --- | --- | --- | --- |
| **SenseNova-Loop-9B** (thinking) | 85 / 87 / 85 / 80 | **84,2** | **+8,2** | +49/−20, **p = 0,00064** | **ADOPTÉ** |
| MiMo-V2.6-9B (thinking) | 82 / 79 / 76 / 77 | 78,5 | +2,5 | p = 0,54 | rejeté |
| Bielik-11B-v3.2 | 71 | — | −5 | p = 0,031 contre | rejeté |
| Mellum-2.1-12B-A2.5B (thinking, po-2026) | 74 / 77 / 77 / 74 | 75,5 | **−8,0** | +11/−27, **p = 0,0139 contre** | rejeté (05/12) |
| FrogNano-4B (incumbent) | 81 / 75 / 78 / 74 / 74 / 74 | 76,0 | — | plancher de bruit 7 | référence |

### Banc Mellum 2.1-12B du 05/12 — rejeté sur la règle figée, avec deux faits à retenir

Passes jouées par `po-2026:vllm` sur **son** Mellum (`:5027`, AWQ INT4, contexte 131 072, KV 276 171)
avec le runner de la lane à son empreinte annoncée (`5F165EA4F5F06DF3`), graines 42-45,
`--max-tokens 8192 --niah-max-tokens 4096`. **Re-scorées ici, item par item, avec les oracles du
même instrument : 364 verdicts, 0 désaccord** — les scores du producteur sont exacts.
Appariement contre l'incumbent en configuration identique (`sense91-on8192-s42/s43` = 84/83) :
delta poolé **−16**, discordants **+11 / −27**, `p = 0,0139` **contre** le candidat ; gain moyen
**−8,0** ; contre la distribution d'adoption (84,2) le gain est **−8,7**. Règle v2 : **échec sur les
deux critères** (chaque passe sous la moyenne incumbent, gain < +5).

- **By-section** : Mellum **meilleur en code** (0,99 vs 0,90) et à parité en qa (1,00 vs 1,00) et fr
  (0,82 vs 0,80) ; **effondré en outils (0,27 vs 0,93)** et en niah (0,86 vs 1,00).
- **L'échec outils est un défaut de service, pas de capacité (RAPPORTÉ par po-2026, cohérent avec
  les sorties)** : après un retour d'outil, le gabarit Qwen3 laisse le bloc `think` ouvert, le
  parseur `qwen3` met toute la sortie dans `reasoning` et `content` revient **vide** sur 39 des 60
  items. Leur rejeu avec un gabarit qui ferme le bloc donne **11/12/11/12 sur 15** (contre 2-5/15),
  soit une projection **83/84/83/82 = 83,0** — **à parité, pas au-dessus**. Le correctif n'est pas
  appliqué (recreate attendu, siège de po-2026).
- **Ce que Mellum a réellement en plus** : débit **139,5 tok/s à N=1** (vs 43,9 ici), 273,4 à N=4,
  266,1 à N=8, contexte 131 072. Ce n'est **pas** le critère figé ; une ré-évaluation qui
  l'intégrerait serait un protocole neuf, à figer avant toute lecture de score.

**Condition de réouverture** : gabarit corrigé **et** re-passe 91 items ≥ 84,2 avec section outils
≥ 13/15 — sinon le sujet est clos côté po-2025.

**Y rester** : nouveau profil `mini-sensenova-9b-po2025.yml`, image
`vllm-openai-v0320-sensenova:v1` (overlay **reproductible** dans
`configs/docker/overlay_v0320_sensenova/`, base épinglée par digest = le `v0.32.0` déjà
servi), checkpoint `C:\Users\jsboi\.cache\myia-checkpoints\sensenova-awq-92509028`
(préserve, preuve SHA-256 dans `.tmp/sensenova-move-proof-20261129.md`).
**Rollback armé** : `docker compose -f mini-sensenova-9b-po2025.yml --env-file myia_vllm/.env down`
puis `… -f mini-frognano-4b-po2025.yml … up -d` (conteneur et volumes FrogNano conservés).
**Alias servis** : `sensenova-9b`, `mini`, **`frognano-4b`** — les quatre presets flotte
`mini-*` référencent ce dernier par son nom ; ils ne cassent pas à la bascule. À repointer
vers `sensenova-9b` quand roo-extensions l'aura décidé.
**État des presets au 06/12 (VÉRIFIÉ sur le config sk-agent en vigueur, lu depuis un hôte neuf)** :
les quatre `mini-*` visent désormais `model=frognano-4b-thinking` — donc le nom servi
`frognano-4b`, **thinking ON** — avec `max_tokens` global **4096** (la demande de relèvement
depuis 2048 est satisfaite), `temp 0,70 / top_p 0,95 / presence_penalty 1,5 / top_k 20`. Ils
passent par le hub `192.168.0.50:3000`, qui route `frognano-4b → frognano@frognano-4b`.
**Piège d'hôte périmé** : sk-agent charge sa config **une fois**, à l'initialisation
(`sk_agent.py:5244-5249`). Un hôte MCP démarré avant une édition garde l'ancien état
(`diagnostics.config_loaded.stale`) : une délégation qui doit prouver le câblage **courant** se
joue depuis un **processus hôte neuf**, et la preuve se lit dans son journal
(`Agent created: <preset> (model=frognano-4b-thinking, …)`, `12 models ready`).
**Banc 5 bras du 06/12 — le prompt de résumeur porte l'écart ; la chaîne atteint le direct dès
qu'elle cesse de se présenter comme un résumeur.** Point de départ : une mission comptable sur un
item (filtrage à deux conditions sur 62 lignes du journal du hub, 6 réponses attendues, un hôte
neuf par passe) donnait **1 passe exacte sur 3** en chaîne de presets contre **3/3** en direct —
rappel 6/6 partout, mais 2 puis 4 lignes **parasites** dans la chaîne, toutes ne remplissant
qu'une des deux conditions. Le banc a tranché sur les **76 items texte** (code 30, fr 15, qa 20,
niah 11 ; les 15 items outils exigent des définitions OpenAI `tools` que `call_agent` ne transporte
pas), instrument figé `mech_bench_v3b_20261203.py` (sha256 `5f165ea4…`), 2 passes par bras,
graines 62/63, `--max-tokens` 4096 = le budget réel des presets, 1 worker, critère figé **avant**
lecture des scores (« retenu si moyenne ≥ (a) − 7 **et** aucun `content` vide ») :

| bras | configuration de la chaîne | passes | moyenne /76 | écart à (a) | vides | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| (a) | direct aux réglages servis | 72 · 70 | 71,0 | — | 1 (f07 coupé) | référence |
| (b) | preset tel quel : prompt résumeur + T 0,70 / pp 1,5 | 68 · 66 | 67,0 | −4,0 | 1 (f03) | WARN |
| (c) | prompt résumeur + échantillonnage servi (T 1,0 / top_p 0,95 / pp 0) | 64 · 63 | 63,5 | −7,5 | 0 | WARN |
| (d) | prompt **neutre** + réglages du preset | 70 · 70 | 70,0 | −1,0 | 3 (runaways) | WARN |
| (e) | prompt **neutre** + réglages servis | 74 · 66 | **70,0** | −1,0 | **0** | **RETAINED** |

**Les deux facteurs du preset se paient séparément.** Le **prompt système de résumeur** coûte
3,0 items à réglages du preset ((b) → (d)) et 6,5 items à réglages servis ((c) → (e)) ; c'est
**le** porteur de l'écart. L'**échantillonnage du preset** (`temperature 0,70` +
`presence_penalty 1,5`) coûte 3,5 items sous le prompt de résumeur ((b) → (c)) et **0** avec un
prompt neutre ((d) → (e)) — la piste d'échantillonnage seule était donc une fausse piste.
**Mécanisme lu dans les sorties** : le prompt de résumeur **raccourcit** les réponses (p90 = 307
tokens en (b) contre 577-645 en (d)/(e) ; total 14 849 tokens en (b) contre 22 401-28 715 en
(d)/(e)), et c'est cette brièveté qui perd les items de recopie et de comptage : table des chiffres
romains re-tapée avec « X » dupliqué dans les **quatre** bras à prompt résumeur ou à
échantillonnage du preset (juste 2/2 en direct), comptage exact (5 mots, 10 voyelles) qui glisse
sous le prompt de résumeur, hallucination factuelle (« la Terre ») à T 1,0 **sous** le prompt de
résumeur, **refus** sur un NIAH (« je ne peux pas fournir le code d'accès ») en (c). Pertes
stables (échec dans les 2 passes du bras, réussite dans les 2 passes directes) : (b) {c09, q16} ·
(c) {c09, f06, f11, q11} · (d) {c09} · **(e) aucune**. Réserve de bruit : les 2 passes de (e) sont
74 et 66 — écart 8, soit le plancher de bruit connu de 7 items ; « RETENU » est la lettre de la
règle, la lecture honnête est « aucune perte stable, aucun vide », pas « égal au direct ». Un
`content` vide reste un runaway qui a consommé les 4096 tokens (96-99 s) ; en (d) il ne se rejoue
pas (c19 : 2/2), en (b) il se rejoue (f03 : answered en 124 tokens, autre passe).
**Demande à roo-extensions (#362, leur infra)** : au repointage des 4 presets vers l'alias `mini`,
mettre aussi leur prompt système en cohérence avec le rôle réel — un prompt **d'instruction**
(« Answer the user's request exactly and concisely ») et `presence_penalty 0` pour les presets qui
extraient des listes verbatim ; le prompt de résumeur et le `pp 1,5` restent justes pour un
résumé. `top_k` n'est **pas** settable par `agent_spec` (`SamplingSpec` en `extra="forbid"`, et un
`top_k` refusé **rejette le spec entier**) : il reste dans l'`extra_body` global (serveur en
`top_k 20`). Portée : **seul `mini-summarizer` est mesuré** ; les 3 autres presets partagent le
même prompt de résumeur, donc le constat leur est *probablement* applicable — inférence, pas
mesure. En pratique, la règle du 29/11 tient toujours : **un seul critère par appel**.
**Thinking ON par défaut — deuxième mesure du 03/12, qui corrige le réglage de 06:20Z.** C'est
le défaut du template vendeur (`chat_template.jinja:149` ne code que la branche `false`) et le
**seul** mode où SenseNova bat FrogNano :

| Bras (91 items à oracle exécutable, règle v2) | Passes | Moyenne | Gain vs 76,0 | Signe poolé |
| --- | --- | --- | --- | --- |
| thinking **OFF**, `max_tokens` 2048 (le réglage servi de 06:20Z à 07:31Z) | 72 / 74 | 73,0 | **−3,0** | — (français 0,50 contre 0,76) |
| thinking **ON**, `max_tokens` 2048 (= budget des presets `mini-*`) | 84 / 83 / 85 / 82 | 83,5 | **+7,5** | +49/−23, p = 0,0029 |
| thinking ON, `max_tokens` 16384 (bras d'adoption) | 85 / 87 / 85 / 80 | 84,2 | +8,2 | p = 0,00064 |

Le mode servi entre 06:20Z et 07:31Z ne rapportait donc **rien** : à 2048 tokens le
raisonnement était coupé et `content` revenait vide. **Coût mesuré du raisonnement**
(364 items) : médiane **178 tokens** par item, latence médiane **5,4 s** contre 2,4 s sans
thinking ; **1,6 %** des items (6/364) partent en raisonnement long et sont coupés à 2048
(`finish_reason=length`, `content` vide, le raisonnement est dans `reasoning`). Un plafond
client de **4096** en supprime l'essentiel — demandé à roo-extensions pour les presets
`mini-*`, qui sont à 2048. Un consommateur qui veut la réponse sans délibération l'obtient
**par requête** : `chat_template_kwargs: {"enable_thinking": false}` (champ de **PREMIER**
niveau). Sampling par défaut = celui du bras mesuré (`temperature 1.0, top_p 0.95, top_k 20`).
Capacité mesurée : **43,9 tok/s mono-flux, 282,3 tok/s agrégés à N=8**, TTFT médian 0,87 s,
VRAM max **14 819 MiB**, 78 °C, 0 erreur, 0 fuite de balise de raisonnement, KV 150 175
tokens à gpu-util 0,85.
**Preuve de bout en bout à la bascule** (VÉRIFIÉ, 07:31Z) : génération réelle sans kwarg →
raisonnement 404 caractères **et** `content` non vide en 3,0 s ; opt-out par requête →
0 raisonnement, 0,5 s ; appel d'outil `get_weather {"city":"Paris"}` parsé avec thinking ;
puis un preset flotte `mini-summarizer` servi localement — delta de compteurs moteur
**586 / 72 tokens exactement** égaux à l'`usage` rapporté par sk-agent, +1 `request_success`.
⚠ Le mini **duplique une entrée** dans une liste (le `f10` sorti deux fois pour 3 items) :
tout consommateur recompte, ne fait pas confiance au compte annoncé.

### Suite du 03/12 (après la bascule) — trois faits à connaître

- **Les arrêts de la VM WSL ont une cause nommée (03/12), et ce n'est pas une panne.** Le journal
  `commit-pressure` en note trois (01:03:47Z, 01:58:48Z, 06:28:46Z). **Les 2ᵉ et 3ᵉ sont l'œuvre de la
  garde de famine mémoire de la machine**, qui journalise elle-même son geste dans
  `C:\ProgramData\maint-scripts\logs\guard_commit_famine.log` : mémoire **disponible** sous ~3 Go
  pendant deux passes consécutives (cadence ~13 s) sans coupable dans sa liste de tuables ⇒
  `wsl --shutdown` puis relance de Docker Desktop (runners et claudish coupés ~5 min, backstop de la
  garde de logon). Les deux arrêts sont datés **36 s et 56 s** après ses propres captures de
  forensique. Le 1ᵉʳ (01:03Z) n'a **pas** cette signature : cause non établie. Conséquence
  opérationnelle : **avant une fenêtre de boot, mesurer la mémoire DISPONIBLE** (seuil ~3 Go), pas le
  seul pourcentage de commit — à 72 % de commit on peut n'avoir que 2,9 Go d'utilisable, et la garde
  ne regarde pas le pourcentage. État courant VÉRIFIÉ : `StartedAt 07:31:09Z`, boot **3 min 11 s**,
  `Application startup complete` 07:34:31Z, **KV 150 175 tokens identique** au boot précédent,
  0 erreur, `RestartCount=0`, générations réelles. Ce boot-là a été précédé de la vérification
  (6,5 Go disponibles) et suivi d'un échantillonnage mémoire continu (5 s, 96 prises) :
  **minimum 6,96 Go disponibles, commit max 76,7 %, aucun arrêt de VM** — marge de 2,3× sur le
  seuil de la garde. Fichier `.tmp/boot-memsample-20261203.txt` (non suivi). Les conteneurs
  reviennent seuls après un arrêt de VM
  (`unless-stopped`). **Piège de lecture** : `RestartCount=0` ne prouve rien après un arrêt de
  moteur, et les lignes d'un boot antérieur disparaissent de `docker logs`.
- **Drafter MTP : piste fermée, ce n'est pas un paramètre.** L'implémentation servie (= PR amont
  [vllm#64832](https://github.com/vllm-project/vllm/pull/64832), toujours ouverte) **lève `ValueError`
  dès que `speculative_config` est renseigné** (`sensenova_loop.py:194-206`) et saute les poids `mtp.` ;
  la fiche modèle annonce le MTP **sans réglage de lancement** ; le checkpoint local n'a pas `mtp/`.
  Détail et conditions de réouverture : mémoire `reference-sensenova-mtp-drafter-status`.
- **Cron vigie ramené à 8 h** (décision user du 30/10) : il tournait à 5 h parce que le texte de
  `.claude/commands/vigie.md` portait encore l'ancienne cadence ; les deux sont alignés.

### 05-06/12 — deux consommateurs externes du mini : la condensation RSM (coupée) et l'étage b de la façade Voltron (qui marche)

Mesuré sur le hub `claudish-proxy` (journal + capture SSE) puis recoupé aux compteurs moteur.
La cause que j'avais écrite le 06/12 à 01:2xZ (le thinking) est **rectifiée en fin de section**.

- **Qui** : la **condensation de dashboards du RooSync** (roo-extensions). Signature au hub :
  `model=frognano-4b`, `src=direct`, `sync`, `msgs=1`, **`max_tokens=6400`**,
  `ua=OpenAI/JS 4.104.0` ; le prompt système est celui du synthétiseur de dashboards
  (« Tu es un expert en synthèse de dashboards de coordination multi-agents… »), et les dashboards
  condensés sont identifiables dans la réponse capturée. ⇒ **`ua=OpenAI/JS 4.104.0` EST un
  consommateur du mini** : 5 condensations le 05/12 au soir, une 6ᵉ le 06/12 à 01:19:47Z.
- **Ce qui se passe** : le client appelle en **non-stream** ; le hub interroge le moteur **en flux**
  et ne plafonne rien (aucun cap par modèle dans `customEndpoints.frognano`, et le plafond
  dynamique #441 vaut ici ≈ 64 312 ≫ 6 400 — **zéro ligne de clamp** dans le journal). Le moteur
  génère le résumé lui-même à ~43 tok/s (**pas du raisonnement : rectifié ci-dessous**) ; vers
  **36-39 s** le client est parti ; le hub annule l'amont et
  journalise `[ClientGone] … upstream cancelled after 36 356-39 654 ms`. Côté moteur la requête est
  **abandonnée** : `request_success_total` ne bouge pas.
- **Le libellé trompe** : `openai-sse.ts:833-853` étiquette `max_tokens` tout tour sans
  `finish_reason` mais avec du texte (`lastFinishReason == null && hasContent`). On lit donc
  `stop=max_tokens` alors qu'aucun plafond n'a coupé quoi que ce soit — cela m'a fait chasser un cap
  inexistant. Signalé à po-2025:claudish (propriétaire du hub), avec la suggestion de nommer
  distinctement `client_gone` / `truncated`.
- **Coût mesuré** (fenêtre du 05/12 au soir → 06/12 01:19Z) : **6/6 sans aucune sortie
  utilisable** pour le consommateur, ~37 s de calcul
  moteur par appel, ~35 s de latence ajoutée avant le repli cloud. Le 6ᵉ appel (06/12 01:19:47Z)
  est chiffré par différence de compteurs, la délégation du cycle étant comptée exactement par
  ailleurs (`usage` 1 557/447 = delta moteur) : ≈ **4 491 tokens de prompt + ≈ 1 488 générés**
  brûlés pour rien. ⇒ **un abandon n'est pas gratuit côté moteur** — nuance à ma sonde du 05/12
  qui, coupée à 4 s, ne bougeait aucun compteur (la part exacte du seul appel abandonné reste
  SUPPOSÉE : elle est obtenue par soustraction, deux requêtes seulement étaient sur le fil).
- **Ce qui est demandé, et à qui** : roo-extensions (propriétaire du RSM) — retirer le mini de
  `FALLBACK_LLM_MODEL_ID` sur le siège qui l'appelle (le retrait du 28/11 a tenu sur po-2025 et
  web1 ; il reste au moins un siège de la LAN, **SUPPOSÉ**) ou relever le délai client au-delà de
  la durée réelle de génération (roo-extensions, 06/12 : il ne sera pas relevé, la décision user
  garde le mini hors condensation). **Je ne l'applique pas** : infra d'un autre workspace, donc
  demande, pas geste.
- **06/12 08:xxZ — rectificatif mesuré (fenêtre 01:23→07:49Z, 62 requêtes sur le mini, 62 POST
  moteur, 1:1)** :
  - **La cause n'est pas le thinking.** La condensation du RSM envoie `enable_thinking:false`
    (`dashboard.ts:742`, « thinking mode disabled at every call site ») alors que le défaut du
    moteur est ON (`--default-chat-template-kwargs {"enable_thinking": true}` ; sonde directe :
    12 tokens de raisonnement pour 18). Sur la condensation aboutie, le moteur rapporte 2 584
    tokens de sortie et son `/tokenize` compte 2 583 pour le texte visible ⇒ **0 token de
    raisonnement**. La cause est la **vitesse de décodage du 9B (~43 tok/s à N=1, fiche de
    capacité du siège) multipliée par la longueur du résumé** : 2 584 tokens pour 9 messages, soit
    60 s, dans une fenêtre client de 35-41 s. FrogNano-4B (~115 tok/s) y tenait. Ma formule de
    01:2xZ (« thinking ON ⇒ impossible par construction ») était donc fausse, et les « ~1 500
    tokens » étaient la part coupée, pas le résumé.
  - **Une condensation a abouti** : 01:32:03Z, `src=37.187.180.135` (relais public ; ce n'est pas
    l'adresse publique de ce siège, 90.65.170.144), `end_turn` en **60,4 s**, 2 818 entrée /
    2 584 sortie. Ce client attend au moins 60 s ; les 6 coupées sont toutes `src=direct`.
    Le dashboard résumé porte les messages de `myia-po-2025:roo-extensions` : piste d'attribution
    pour roo-extensions, pas une identification.
  - **Second consommateur externe, et il marche** : `ua=voltron-harness/stage-b`,
    `max_tokens=400`, **55 appels** de 01:42Z à 07:08Z, par rafales de 9-20 : **55/55 `end_turn`,
    55/55 JSON valides**, 11-63 tokens de sortie, 0,7-2,1 s par appel, aucun bloc de raisonnement
    dans les captures (arithmétique de tokens sur 2 échantillons : 50/51 et 28/29). Deux
    sous-tâches : classe thématique + ligne clé (32) et référence
    GitHub `numero/genre/étiquette` (22), plus 1 montant. Puis **10 appels** de plus à
    08:41-08:42Z, 10/10 terminés ; au total **65 appels, 65 terminés**.
  - **Qui appelle** : `voltron-harness/stage-b` est **l'étage b de la façade Voltron de po-2028**.
    C'est le contrat d'en-tête que po-2028 a documenté sur jsboige/vllm#651 le 28/11 (la façade
    demande `frognano-4b` au hub, réflexion coupée, quand l'étage a ne passe pas le gate), et les
    tâches lues dans les captures sont ses contrats `classify` et `extract`. Trois rafales sont
    suivies d'un appel `voltron-harness/stage-c` vers `swift-1.5-27b`. Les rafales coïncident avec
    des condensations de dashboards (une occurrence recoupée dans le temps : 20 appels, puis la
    condensation de `workspace-roo-extensions` à 07:04:45Z) : qui appelle la façade est **SUPPOSÉ**.
  - **Après 06:26:49Z, plus aucune condensation RSM sur le mini** (relevé à 09:15Z, confirmé
    jusqu'à 10:01Z) : celles vues
    sur le hub vont sur `glm-4.7` (08:09Z ×3) et `deepseek-v4-flash` (08:55Z ×2).
  - **Piège de lecture du journal du hub** : après la ligne `[Request]`, le hub recopie le corps de
    la requête (`[system]`, `[msg:0]`). Un prompt qui **cite** le journal du hub y fait donc
    apparaître de fausses lignes `[Request] model=…` : mes 3 délégations ont ainsi produit 3
    fausses « condensations » à 08:27:59, 08:29:20 et 08:29:32Z. Filtrer sur
    `[claudish] [Request] model=`, et recouper aux POST du moteur avant de conclure.

## Identité

- **Ce siège** (clone `D:\dev\vllm`, branche de travail `po2025/frognano-seat`)
  = lane **FrogNano-4B / tier mini de la flotte**, sibling #1 sur le fork
  `jsboige/vllm` (cf. `../../../FLEET-WORKSPACE.md` — le lire d'abord, il porte
  les conventions flotte).
- **Mission** : héberger `microsoft/FrogNano-4B-2609` sur po-2025 « à haute
  vitesse, disponibilité et parallélisme » avec garde thermale obligatoire,
  puis le faire utiliser à la hauteur de sa capacité (issue
  [jsboige/vllm#70](https://github.com/jsboige/vllm/issues/70) = suivi unique).
- Inauguré le 2026-10-06 (mandat user). Phases : P0 inventaire (faite) · P1
  workspace+profil+garde · P2 déploiement+gates · P3 bench capacités · P4
  exposition flotte (claudish + domaine Mini + sk-agent dédié) · P5 adoption.
- **Modèle servi depuis le 2026-10-08** : `capyctl/FrogNano-4B-2609-NVFP4`
  (modelopt 0.47.0 MIXED_PRECISION — MLP en NVFP4, projections attention/GDN en
  FP8, reste BF16), servi en **W4A16 via les noyaux Marlin** parce que notre
  SM 8.6 n'a **pas** de tensor cores FP4 (le producteur a mesuré la même chose
  sur SM 8.9). **+ FP8 KV depuis l'après-midi du 08/10** (`--kv-cache-dtype
  fp8`, backend FLASHINFER — validé sur SM 8.6 par essai). Cumulé mesuré sur la
  journée, mêmes script et machine que la référence BF16 : **KV 91 853 →
  391 748 tok (×4,26, 11,96× pleine longueur)**, N=16 561,6 → **1 073,4 t/s
  (×1,91)**, N=32 938,0 → **1 642,4 t/s (×1,75)**, 68 °C max, tool-calling OK,
  0 erreur, capture CUDA graph OK. **Tier RAM offload : évalué et REFUSÉ**
  (libre hôte 7,2 Go mesuré < garde 4 Go + besoin ~9 Go ; un tier abordable
  serait < KV GPU = puits write-only). **Leçons** : (1) la décision du 06/10
  « NVFP4 = Blackwell, donc inexploitable » reposait sur une hypothèse trop
  large — la garde réelle de vLLM est `has_device_capability(75)` ; (2) le
  fp8 KV « à tester » sur SM 8.6 passe proprement. Rollbacks armés :
  **1 pas** `mini-frognano-4b-po2025-kvauto-rollback.yml` (NVFP4, KV auto) ·
  **2 pas** `…-bf16-rollback.yml`. Détail et limites :
  `_iteration_log/nvfp4_trial_po2025/NOTES.md` + `_iteration_log/fp8kv_trial_po2025/NOTES.md`.
  **+ thinking désactivé par défaut** le 08/10 après-midi (KV re-mesurée
  **421 582** tok, 12,87×) — voir la section Surveillance ; dossier
  `_iteration_log/thinking_default_fix_po2025/NOTES.md`.

## Surveillance

- **Cron vigie siège : 8 h à :17** (`17 */8 * * *`, session-only — CronList
  d'abord, réarmer si absent après un reboot ; le prompt du cron porte la
  check-list complète). Cadence relevée de 4 h à **5 h** par le user le 29/10
  après le reboot de po-2025 (mesure #207), puis portée à **8 h** le 30/10.
  Cron courant au 05/12 (après la rotation de conversations) : **`4b313f62`, un seul**
  (`CronList` = 1 à 15:31Z ; les précédents `48ce8243`, `5a547920`, `b3ccfc28`, `321d3a38`
  sont morts avec leur session) — un doublon se supprime dans la session qui le porte,
  on ne laisse jamais deux tireurs. **Le cron est session-only : il meurt avec la session**
  — le re-armement après reboot est une action de la session, pas du système.
- **Un `/health` 200 ne prouve pas la vivacité du moteur** (30/10, instance
  recréée) : entre **05:03Z et 09:04Z** le GPU est resté à **100 % / 55-56 °C
  / 66 W** alors que **zéro** requête n'atteignait le moteur (dernier POST
  **04:58:36Z**) et que `/metrics` expirait (> 25 s) pendant que `/health`
  répondait **200**. Cause **non établie** (SUPPOSÉ : contexte CUDA bloqué
  sous la crise RAM de la nuit, ou blocage du worker pendant le teardown).
  Effet mesuré : les compteurs repartent à **0** (instance recréée) et le
  **boot hôte est 10:29:41Z** — les deux conteneurs (moteur + hub claudish)
  sont revenus à **10:32:02Z**, soit **141 s** après le boot, conforme au
  ~211 s documenté. Discriminant à retoucher à la prochaine occurrence :
  `nvidia-smi` **util 100 % + ~66 W** = rotation à vide ; une charge réelle
  tire 200-300 W sur cette carte. Et le reboot **machine** — pas un restart
  de conteneur — est le geste qui a rendu le siège.
- Rapports → **dashboard `workspace-vllm`** (RDV des 3 sièges vllm). DM
  toujours adressés `machine:workspace` (bug RooSync #3960). Escalade
  cross-workspace → dashboard `global` + crossPost.
- Télémétrie thermique : task user-level `vllm-po2025-thermal-logger`
  (log `myia_vllm/_logs/gpu-thermal.log` ; battements à :03, **horaires en
  pratique** alors que la doc d'origine dit /5 min — à réconcilier).
  **Gouverneur SYSTEM VIVANT depuis le 06/10 15:53 locale** (VÉRIFIÉ le 08/10
  13:04 via **ses propres artefacts** : 69 heartbeats continus dans
  `_logs/gpu-governor.log`, `cap_applied=OK (210,1800)`,
  `governor-install-result.txt` Running/Ready, `hot=0` — il a observé la porte
  NVFP4 à 68 °C en restant `mode=normal`). **Se prononcer sur le gouverneur
  UNIQUEMENT via ses artefacts** (`gpu-governor.log`, `gpu-governor-state.json`,
  `governor-install-result.txt`), **JAMAIS via `Get-ScheduledTask` non élevé** :
  l'énumération est aveugle aux tâches SYSTEM — le 08/10 ce piège a fait
  propager « gouverneur absent » (faux) du matin au soir. Discriminant si
  besoin : `schtasks /query /tn GPU-Thermal-Governor-po2025` → **« Accès
  refusé » = la tâche existe** (protégée) ; « fichier introuvable » = absente.
  Le logger user-level est **gardé volontairement** : il logue
  `engine=up`/`max24h`/util%, que le gouverneur ne logue pas. Scripts :
  `scripts/gpu-thermal-{logger,governor}-po2025.ps1`.
- **⚠ HISTORIQUE FrogNano (superseded le 03/12 par le tableau du haut : SenseNova est servi
  avec thinking ON, seul mode où il bat l'incumbent).** Cette entrée garde la raison du
  réglage FrogNano et sa mesure.
  **Thinking DÉSACTIVÉ PAR DÉFAUT depuis le 08/10 après-midi**
  (`--default-chat-template-kwargs '{"enable_thinking": false}'`) — correction
  d'**utilité**, pas de performance : le tier mini sert du travail mécanique, le
  raisonnement y est un coût pur. **Mesuré AVANT correctif**, même question et
  même moteur : thinking ON → **2,78 s / 200 tok** ; OFF → **0,08 s / 2 tok**
  (×34 en latence, ×100 en tokens pour la même réponse) ; et **`content` VIDE**
  sous un plafond client courant (`finish_reason=length`,
  `reasoning_tokens = completion_tokens`). C'est le pire cas de promotion : le
  tier « bon marché » se présentait 30× plus lent, 100× plus cher et **muet**.
  Un consommateur qui veut délibérer l'active **par requête**
  (`chat_template_kwargs: {"enable_thinking": true}` — champ de **PREMIER**
  niveau du corps, jamais dans `extra_body`). **Vérifié après correctif** :
  sans kwarg `Paris` en 2 tokens / 0,43 s ; `max_tokens=16` ne vide plus la
  réponse ; `enable_thinking:true` fait bien revenir la réflexion (200 tok) ;
  tool-calling `qwen3_coder` intact (`get_weather {"city":"Paris"}`) ; KV
  **421 582** (12,87×). Dossier :
  `_iteration_log/thinking_default_fix_po2025/NOTES.md`.
- **Doctrine qui RESTE (un défaut serveur ne dispense pas de lire juste).** Une
  sonde (vigie, watchdog) lit `reasoning` **autant que** `content` : un `content`
  vide avec `reasoning_tokens = completion_tokens` et `finish_reason=length`
  reste un signal à interpréter, pas une panne — et il redeviendra courant dès
  qu'un appelant active le thinking.
  **Limite mesurée le 05/12 : elle vaut pour le MOTEUR, pas pour sk-agent.** Un
  appel direct `:5003` rend `reasoning` non nul **et**
  `usage.completion_tokens_details.reasoning_tokens` (48 pour 52 jetons mesurés) ;
  le même appel via `call_agent` ne rend **ni l'un ni l'autre** — `sk_agent.py`
  ne lit pas le champ (0 occurrence). ⇒ **l'absence de `reasoning` dans une
  réponse sk-agent ne prouve pas que le thinking est OFF** ; se mesurer par
  `completion_tokens` nettement au-dessus de la sortie visible, plus une sonde
  directe sur le moteur. Pass-through demandé à roo-extensions (propriétaire du
  sous-module).
  **Précision du 06/12, qui corrige la portée de ma propre sonde.** La preuve « sk-agent ne rend
  pas `reasoning` » repose sur le code (0 occurrence) **et** sur une mesure à hôte frais faite par
  roo-extensions ; ma sonde de 16:3xZ du 05/12 tournait dans un hôte chargé à 15:36:48Z, donc
  **passée par le bras thinking OFF** du config de l'époque — elle ne pouvait pas voir un
  `reasoning`, et son « thinking perdu » ne prouve donc que ce que le code dit déjà. Et le hub rend
  `completion_tokens_details: null` (mesuré sur un appel réel du 06/12) : l'absence de
  `reasoning_tokens` n'ajoute rien à l'absence de `reasoning`.

## GGUF ↔ llama.cpp (06/12/2026) — banc apparié vLLM vs llama.cpp (demande d'ai-01:vllm)

**La demande.** ai-01:vllm veut trancher pourquoi llama.cpp est 3 à 3,7× plus
rapide en mono-flux (Qwen2.5-1.5B : vLLM 123 tok/s contre llama.cpp 455 en
tg128 ; OLMoE : 202 contre 601). Sa demande : « un GGUF Q4 de votre modèle
s'il existe, puis `llama-bench -p 0 -n 128` contre votre c1 vLLM mesuré,
même carte, même jour ».

**Un GGUF officiel existe.** `sensenova/SenseNova-Loop-9B-GGUF` (sha
`921744aa…`, Apache-2.0, maj 30/11/2026) : Q4_K_M 5 818 631 168 B, Q5_K_M
6 668 502 016 B, Q8_0 9 798 648 832 B, BF16 18 419 909 632 B (les quatre
textes portent le MTP) + `mmproj` F16 918 165 984 B (projecteur vision
partagé, pas un modèle de texte).

**Mais les binaires d'ai-01 ne peuvent pas le charger.** L'architecture
`sensenova_loop` n'existe que dans la PR amont
[`ggml-org/llama.cpp#32588`](https://github.com/ggml-org/llama.cpp/pull/32588)
— **ouverte** au 06/12 (head `b7146929e8`), suivie par l'issue #31571
(ouverte). La release b12977 (04/12) ne la contient pas ; le README du
vendeur l'écrit : « Requires a llama.cpp build with `sensenova_loop`
architecture and MTP support ». ⇒ `llama-bench -p 0 -n 128` **n'est pas
exécutable avec les binaires b12977** ; il faut un build patché.

**Build patché, fait sur ce siège (06/12, ~30 min, sans toucher au service)**
- Source : `git clone` puis `git fetch origin pull/32588/head:pr32588`, build
  de la branche (`b7146929e8`).
- Prérequis vérifiés ici : `nvcc` 13.3 (`C:\Program Files\NVIDIA GPU
  Computing Toolkit\CUDA\v13.3`), VS 2022 BuildTools, `cmake`, `git`.
- CMake : `-G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=86` (**86 = sm_86 de la 3080 Ti**) ;
  `-DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release`.
- Sortie : `build/bin/Release/llama-bench.exe` + `ggml-cuda.dll` ;
  `llama-bench --list-devices` → `CUDA0: NVIDIA GeForce RTX 3080 Ti Laptop
  GPU (16383 MiB)`, cc 8.6.
- Sans conteneur : le poste a déjà la pile CUDA, un conteneur n'apporte rien.

**Le fichier et le chargeur sont compatibles (vérifié sur l'en-tête, sans
charger les poids)** : GGUF v3, 490 tenseurs, `general.architecture =
sensenova_loop`, `file_type = 15` (Q4_K_M), `block_count = 57`, contexte
524 288 (YaRN ×2, original 262 144), `loop.start=4 / end=28 / count=2`,
`hyper_connection.count=2 / sinkhorn_iterations=20 / pre_scale=1.0`,
`nextn_predict_layers=1`. **Les 32 clés `sensenova_loop.*` du fichier sont
exactement la liste lue par `src/models/sensenova-loop.cpp`** ⇒ aucun
prérequis manquant. Blocs physiques 0-27 et 52-56 ; **tête MTP dans
`blk.56`** (`nextn.eh_proj/enorm/hnorm/shared_head_norm` ⇒ les poids MTP
sont bien dans le Q4_K_M ; ils s'appellent `nextn.*`, pas `mtp.*`).

**⚠️ Piège mesuré : la VRAM libre lue par un processus hôte est fausse sous
WSL2/DXG.** `llama-bench` annonce **12 349 Mio libres** alors que le moteur
WSL en tient **14 534** (`nvidia-smi` hôte : 14 534 / 16 384) ⇒ il ne
reste en réalité qu'**≈ 1,85 Gio**. Ne pas croire le « free » du binaire, et
ne pas lancer le banc en parallèle du moteur : il le tuerait.

**La fenêtre de mesure** (règle de siège : préavis ≥ 1 cycle, garde
suspendue, deux sondes avant relance) : moteur arrêté ~10-15 min, banc
`llama-bench -m <Q4_K_M> -p 0 -n 128` sur la même 3080 Ti, puis relance par
`docker start` (jamais `docker compose up` : dérive de hash de config).
Référence c1 vLLM à comparer : **43,9 tok/s en N=1** (05/12, contexte
65 536, KV 150 440). Créneau annoncé : 06/12 23:47Z.

## Non-négociables

1. **Garde thermale AVANT toute charge GPU soutenue** (incidents passés :
  83 °C en banc, 85 °C à vide en avril). Chaque fenêtre de charge est
  **annoncée sur workspace-vllm avant le geste**, effets de bord compris.
2. **Le hub claudish (même machine) est prioritaire** CPU/RAM — moteur plafonné
  (OMP_NUM_THREADS=4, mem limit 14 Go, RAM **disponible** hôte ≥ ~3 Go : c'est le seuil
  de la garde de famine, pas un confort). gpu-util : 0.80 valait pour le 4B ; **0.85
  assumé pour le 9B**, mesuré à N=8 à 14 819 MiB sur 16 384 et **78 °C** — sous le seuil
  thermique de 85 °C et sous les 12/16 Gio de la vigie, gouverneur en place.
3. **Clés dans `myia_vllm/.env` (gitignored) — JAMAIS dans un commit, dashboard
  ou DM** ; distribution par DM privé autodestructif uniquement.
4. Jamais de restart Docker automatisé sans cadre user ; jamais de suppression
  sans preuve de preservation.
5. Un chiffre cité est mesuré, avec sa source ; qualifier VERIFIIE / RAPPORTE /
  SUPPOSE. Commits conventionnels ; PR vers `jsboige/vllm` (`--merge`, jamais
  squash) ; jamais pousser vers `upstream`.
6. Convention flotte : écrire **po-2023/po-2024** (jamais po-203/po-204).

## Documents & chemins du siège

- **Profil canonique depuis le 03/12 : `configs/docker/profiles/mini-sensenova-9b-po2025.yml`**
  (SenseNova-Loop-9B-AWQ ; verdict, alias, piège du thinking et rollback en en-tête — le
  lire avant tout geste). Overlay image : `configs/docker/overlay_v0320_sensenova/`.
- Profil FrogNano (production du 08/10 au 03/12, **rollback armé**) :
  `configs/docker/profiles/mini-frognano-4b-po2025.yml`
  (= le modèle **NVFP4** ; contrat + mesures + rollback en
  en-tête — le lire avant tout geste). Son propre rollback :
  `…-bf16-rollback.yml` (même `container_name`, même volume de cache).
- Essai qui a mené à la promotion : `_iteration_log/nvfp4_trial_po2025/`
  (NOTES.md + rapports de porte + réponses A/B versionnés).
- Faits modèle : config décodée + paysage quants dans la mémoire du siège
  (`~/.claude/projects/d--dev-vllm/memory/`) — ⚠ la ligne « NVFP4 (Blackwell) »
  du paysage des 17 quants est **corrigée** : le NVFP4 se sert en W4A16 Marlin
  dès SM 7.5 (cf. la promotion du 08/10 ci-dessus).
- Logs runtime : `myia_vllm/_logs/` (gitignored — **gitignoré veut dire non
  versionné** : toute preuve qu'on veut garder se recopie dans
  `_iteration_log/<essai>/`).
- Modèle : cache HF Windows `C:\Users\jsboi\.cache\huggingface` (pattern twin
  po-2026) ; image `vllm/vllm-openai:v0.32.0` (bump 19/10, PR #125 ; était
  v0.31.0 — trouvé par le sweep entropie fan-out du 25/10, issue #205).
- Registre questions user : mémoire siège `user-question-registry.md`
  (licence Apache/mit, UAC gouverneur, alias servi).
- Banc GGUF ↔ llama.cpp (06/12) : artefacts **hors dépôt** dans
  `d:\dev\vllm\.tmp\chain3\` (GGUF Q4_K_M 5 818 631 168 B, source llama.cpp
  patchée PR #32588, `build_llamacpp.sh`, `gguf_header.py`, journal
  `llamacpp-build.log`). Préliminaire : section « GGUF ↔ llama.cpp » ci-dessus.
