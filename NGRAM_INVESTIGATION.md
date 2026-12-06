# Investigation n-gram / PLE — Qwen4-35B-A3B sur caspar (session 2026-12-06)

Question de départ : **pourquoi Qwen4-35B régresse nettement sur une petite machine (caspar :
15 GiB RAM, GTX 1070 8 GiB, SSD SATA), alors que Qwen3.6-35B tient bien ?** Qwen4 introduit
une table n-gram (PLE / « engram ») de 11,5 Go chargée paresseusement (lazy) depuis le SSD.
Hypothèse initiale : contention entre cette table et le cache d'experts MoE de Niche.

**Réponse courte (mesurée)** : l'hypothèse initiale est **fausse comme cause dominante**.
La régression se décompose en (1) un surcoût **structurel** d'architecture (~17-19 %, irreductible
par la gestion mémoire), (2) un **bank MoE sous-dimensionné** pour les prompts divers (~10 %
récupérable, changement de config seul), (3) un coût **I/O à froid** de l'engram mineur (-3,5 %).
À bank 5632 MiB, le décodage Qwen4 devient **strictement sans I/O disque** (0 majflt, 0 lecture)
et atteint 32,0 tok/s sur prompt divers — le page cache absorbe l'engram sans contestation.

Toutes les mesures ci-dessous proviennent de runs réels sur caspar (sorties dans
`/tmp/ngram-probe/<run>/`). Les hypothèses non validées sont marquées **[H]**.

---

## 1. Chemin d'exécution des accès n-gram (analyse de code)

### 1.1 Le modèle
- Shard 2 (`-00002-of-00002.gguf`, 11 520 258 240 B) contient **un seul tenseur** :
  `per_layer_token_embd.weight`, 160 003 584 lignes × 128 valeurs, IQ4_NL, **72 B/ligne**,
  ~57 lignes par page 4 KiB. C'est la table PLE (« engram »).
- Métadonnées GGUF : `qwen4exp.ple.ngram_size=3`, `heads_per_ngram=8` (n-grammes 2 et 3 →
  16 têtes), 3 multiplicateurs de hash (`ple.layer_multipliers`), vocabulaire par tête ~10 M
  (`ple.head_vocab_sizes`), **`ple.layers=[1]`** — la PLE n'est utilisée que par la couche 1.
- Qwen4 est **hybride** : 30/41 couches SSM récurrentes, attention pleine tous les 4 couches,
  GQA 16/2 + indexeur 4 têtes, 256 experts / 8 actifs, hyper-connexions `hc_dim=260` →
  largeur résiduelle 8192 (4× celle de Qwen3.6).

### 1.2 Le chemin à chaud (par ubatch)
1. `llm_graph_input_qwen4exp_ple::set_input()` — `src/models/qwen4exp.cpp:1311-1382` :
   les indices de lignes sont calculés **côté hôte, par ubatch** (hash : multiplicateurs,
   modulo par tête, + offsets de tête), avec coupe de la fenêtre EOS.
2. `src/models/qwen4exp.cpp:1375-1377` : si `model.can_prefetch.count(ple)` (enregistré pour
   `per_layer_tok_embd` en `src/llama-model.cpp:1994`), appel à `llama_prefetch_rows()`
   (`src/llama-impl.cpp:22`) sur les lignes du batch → advise/readahead sur les pages correspondantes.
3. Gather via `ggml_get_rows` sur le tenseur lazy (mmap), exécuté dans le graphe.
4. **Point d'attention** : `res->set_inputs(&ubatch)` (`src/llama-context.cpp:1922`) s'exécute
   **avant** `graph_compute` — le prefetch des lignes est séquentiel du calcul, pas chevauché.

### 1.3 Chargement lazy et mmap
- La table > 4 GiB → lazy par défaut (`--lazy-mode auto`). `src/llama-model-loader.h:88-117` :
  « lazy tensors are gathered on the host, so no offload setting applies » — **aucun offload
  GPU possible**, tout passe par le cache de pages noyau.
- `src/llama-mmap.cpp:708-750` (`impl::impl`) : `MAP_POPULATE` n'est posé que si
  `lazy_ranges` est **vide** (ligne 719) → le shard 2 n'est **jamais préchargé** au load ;
  le complément non-prefetch reçoit `POSIX_MADV_RANDOM` (ligne 748) — indice correct pour
  des accès éparpillés.
- Le graphe MTP (`src/models/qwen4exp.cpp:590-679`) **n'utilise pas** la table PLE : le draft
  n'ajoute aucun accès engram.

### 1.4 Cache MoE de Niche (rappel)
- `src/llama-moe-cache.cpp:140` `plan()` : slot map LRU par couche ; bank = **VRAM**
  (`CUDA0 MoE cache size = … MiB for 8880.00 MiB of host experts`), experts hôtes mmapés
  depuis le SSD, upload RAM→VRAM via `tensor_set_async`.
- `src/llama-moe-cache.cpp:432` `cache_complement()` : fault en RAM du « complément »
  (non-experts), pin mlock, drop des pages résidentes excédentaires. Appelée en
  `src/llama-moe-cache.cpp:1019`.

---

## 2. Audit de la gestion mémoire Niche vs table n-gram

| Mécanisme Niche | Effet sur l'engram | Verdict |
|---|---|---|
| `cache_complement()` « rest » | Shard 2 isolé (un seul tenseur lazy, pas d'experts) → la logique « rest » n'y touche pas | Pas de conflit |
| `MAP_POPULATE` sauté si lazy ranges (`llama-mmap.cpp:719`) | Shard 2 jamais préchargé au démarrage ; lectures à la demande | Neutre à froid, correct à chaud |
| `POSIX_MADV_RANDOM` sur le complément (`llama-mmap.cpp:748`) | Adaptable à des lignes éparpillées | Correct |
| mlock / pin (RLIMIT ~1975 MiB mesuré) | Granularité page ; impossible de pinner 11,5 Go ; pin réservé aux experts | Pas d'application à l'engram |
| `set_inputs` avant `graph_compute` (`llama-context.cpp:1922`) | Prefetch synchrone par ubatch, pas chevauché | **[H]** gâche du délai à froid, mesuré nul à chaud (0 I/O) |
| Bank VRAM + buffers de calcul | Plafond réel : bank 6144 → `failed to allocate compute pp buffers` (OOM) ; 5888 = plafond calibré | Contrainte du knob, pas spécifique engram |

**Liste d'incompatibilités retenues** : aucune incompatibilité *correctness*. Les seuls
points de friction sont (a) l'absence de chevauchement prefetch/calcul, (b) l'absence de
traitement *dédié* à la famille « table lazy » (elle dépend entièrement du page cache),
(c) le plafond VRAM qui borne le bank et donc indirectement la pression mémoire totale.

---

## 3. Instrumentation ajoutée (cette session)

- `tools/ngram_probe.py` — lance `llama-server`, échantillonne à 100 ms les compteurs
  `/proc/<pid>/stat` (minflt/majflt), `/proc/<pid>/io` (read_bytes), `MemAvailable`,
  `diskstats` (sdb SSD / sda HDD), et résumé par fenêtre de requête (warmup/pp/tg/tg2).
- `tools/ngram_profile.py` — simulation **hors-ligne** du hash PLE sur un texte (modes
  `--tokens-json` / `--synthetic N`) : accès distincts, réutilisation de pages, distances de
  réutilisation, **courbes de couverture** (top-K MiB → % d'accès couverts).
- `tools/fadvise_evict.py` — éviction ciblée `POSIX_FADV_DONTNEED` (test shard 2 à froid).
- `tools/majflt.py` — **bug corrigé** : lisait `f[6], f[7]` (flags, minflt) au lieu de
  `f[7], f[9]` → les anciens chiffres « majflt » du WORKLOG étaient en réalité des *minor* faults.

---

## 4. Matrice expérimentale et résultats

Config commune : `-ngl 99 -cmoe --moe-cache-static --moe-cache-pin-mib 1975 -c 8192 -fa on
--cache-type-k q4_0 --cache-type-v q4_0 -ub 512 -t 8 --parallel 1 --temp 0 -s 42`.
Prompt pp = 4909 tokens divers (`/tmp/ngram-probe/diverse-pp.txt`) ; prompt tg = essai
historique des mathématiques (26 tokens) ; tg2 = même prompt repassé (chaud).

### 4.1 Sweep bank MoE (Qwen4, prompt divers) — résultat principal

| bank (MiB) | experts résidents | hit rate | tg | tg2 | majflt tg | lecture tg |
|---|---|---|---|---|---|---|
| 3584 | 4128 | — | 27,56 | 28,25 | 0 | 15,0 MiB |
| 4096 | 4718 | — | 28,78 | 28,64 | 0 | 0 |
| **4864** (calibré) | 5604 | 93,90 % (163 487/10 622, upl. 9068 MiB) | 29,03 | 31,04 | 193 | 75,5 MiB |
| 5376 | 6194 | 95,68 % (166 593/7 516, upl. 6422 MiB) | 29,80 | 30,07 | 0 | 0 |
| **5632** | 6485 | (non flushé) | **31,99** | **32,05** | 0 | 0 |
| 5632 (revérif.) | 6485 | — | **31,95** | 31,92 | 0 | 0 |
| 5888 (plafond calib.) | — | — | 31,65 | 31,73 | 0 | 0 |
| 6144 | — | — | **OOM** compute buffers | | | |

Lectures : **bank ≥ 5376 → décodage strictement sans I/O disque** (0 majflt, 0 lecture,
les deux runs 5632 vérifiés). Le saut 5376→5632 (+2,2 %) correspond à un **effet de seuil**
: les experts chauds tiennent tous, les uploads scratch disparaissent. **[H]** le mécanisme
exact du seuil (coverage par groupe de couches vs concurrence d'uploads) n'est pas isolé.

Budget mémoire mesuré (run 4864) : `MoE complement: 5130.53 MiB faulted into RAM,
2446.34 MiB of the rest faulted into RAM, 1449.83 MiB pinned in 4887 experts,
3749.47 MiB of resident pages dropped`. `MemAvailable` reste ≥ 12,9 GiB même à bank 5888 :
**la table engram (page cache) survit à un bank de 5,6 GiB** — pas de thrashing observable.

### 4.2 Froid / chaud, long / court, MTP, off (Qwen4 bank 4864 sauf mention)

| Run | tg | majflt décode | lecture décode |
|---|---|---|---|
| q4-static, prompt répétitif (= calibrate.sh 32,09/31,99) | 32,44 | 0 | 0 |
| q4-static-diverse (chaud) | 29,03 → tg2 31,04 | 193 | 75,5 MiB |
| q4-coldengram (shard 2 évicté avant run) | 28,01 | 439 | 95,9 MiB |
| q4-longgen (2048 tok) | 28,65 / 28,24 | — | — |
| q4-mtp (draft actif) | 29,10 | — | — |
| q4-off (auto-split, pas de -ngl) | 23,85 / 24,60 | — | — |

### 4.3 Référence Qwen3.6-35B-A3B-UD-Q2_K_XL (bank 6144)

| Run | tg | majflt décode | lecture décode |
|---|---|---|---|
| q36-static-diverse | 38,28 → tg2 38,51 | 1333 | 129 MiB |
| q36-longgen (2048 tok) | 34,34 / 33,84 | — | — |
| q36-off | 26,69 / 27,24 | — | — |

Hit rate Q36 à bank 6144 : 93,96 % (163 855/10 539) — **quasi identique** à Q4 (93,90 %).

### 4.4 Simulation hors-ligne de la distribution d'accès (`tools/ngram_profile.py`)

- Texte divers réel (usr_02.txt vim, 6375 tokens) : 102 000 accès, 68 462 pages distinctes
  (267 MiB), 32,9 % de réutilisation, distance de réutilisation médiane 1904 accès.
  **Top 64 MiB → 48,9 % ; top 256 MiB → 97,1 %** → distribution **plate**.
- Experts MoE (pour comparaison) : top 25 % des experts couvre 83-96 % des accès → **concentré**.
- Texte répétitif (concat spec-ref, artefact : 14× duplication) : 93,9 % de réutilisation de
  pages, workspace 18,8 MiB — **artefact du corpus, pas représentatif**.

**Conclusion** : contrairement aux experts MoE, l'engram n'a **pas** de concentration qui
justifierait un préchargement calibré par profil. Le page cache est le bon mécanisme par défaut.

---

## 5. Hypothèses, classées par evidence

1. **[VALIDÉ, dominante] Surcoût structurel d'architecture.** Comparaison à chaud strict
   (0 I/O) : Q4 31,0-32,0 vs Q36 38,5 tok/s → **−17 à −19 %** qui persiste en génération
   longue (q4-longgen 28,2-28,7 vs q36-longgen 33,8-34,3) et en mode off (23,9-24,6 vs
   26,7-27,2, −10 %). Causes candidates : couches SSM, hyper-connexions 4× plus larges
   (8192 vs 2048 résiduel), motif d'attention. Non réductible par la gestion mémoire.
2. **[VALIDÉ, ~10 % récupérable] Bank MoE sous-dimensionné pour prompts divers.** 4864 a été
   calibré sur prompt répétitif ; le sweep montre 5632 = +10 % sur divers (29,03 → 31,99),
   vérifié 2×, avec 0 I/O décode. 5888 légèrement moins bon (31,65), 6144 OOM.
3. **[VALIDÉ, mineur] I/O à froid de l'engram.** Pénalité mesurée −3,5 % (28,01 vs 29,03)
   pour shard 2 évicté ; absorbée par le page cache dès le run suivant (tg2 31,04, 0 lecture).
   La latence de lecture aléatoire SSD borne le décodage à froid, mais le volume est faible.
4. **[RÉFUTÉE comme cause dominante] Contention bank MoE ↔ engram.** Hit rates quasi égaux
   (93,90 vs 93,96 %) ; à bank 5632 le page cache engram survit (0 majflt, MemAvailable ≥ 13 GiB).
   La contention existe en théorie (RAM 15 GiB) mais n'est pas le facteur limitant mesuré.
5. **[RÉFUTÉE] Le draft MTP comme cause ou solution.** q4-mtp 29,10 ≈ q4-static-diverse 29,03 :
   pas de gain sur cette workload ; le draft (40 couches lourdes/token) consomme au lieu de gagner.
6. **[H, non isolée] Mécanisme exact du seuil bank 5632** (coverage par groupe de couches,
   disparition des uploads scratch). À instrumenter si l'on veut généraliser la règle.

---

## 6. Propositions d'optimisation (classées)

1. **P0 — Recalibrer le bank Qwen4 à 5632 MiB** (config seule, zéro code). +10 % tg sur
   prompts divers, vérifié 2×, sans I/O décode. Mettre à jour `tools/machine-qwen4.env`
   (valeur BANK) et rejouer `tools/calibrate.sh` avec un prompt divers pour figer la règle.
   Condition : documenter que le plafond utile est 5632 (5888 ≈ neutre, 6144 OOM).
2. **P1 — Chevaucher prefetch et calcul.** `set_inputs` (hôte, calcule les lignes +
   `llama_prefetch_rows`) précède `graph_compute` (`llama-context.cpp:1922`). Préfetcher les
   lignes de l'ubatch courant pendant le calcul du précédent. Gain attendu faible à chaud
   (0 I/O mesuré) mais réel à froid / gros prefill. Changeable isolément et réversible.
3. **P2 — Fenêtre pinnée LRU pour l'engram (faible priorité).** Distribution plate → pas de
   préchargement par profil ; mais une petite fenêtre LRU (256 MiB ≈ 97 % de couverture
   mesurée) des lignes récemment accédées éliminerait la pénalité à froid résiduelle (−3,5 %).
   Nécessite un mécanisme de pin par plage (mlock existe déjà, `llama-mmap.cpp:1052`).
4. **P3 — Politique mémoire par famille de tenseurs** (`RESIDENT_WEIGHTS` / `MOE_EXPERTS` /
   `LAZY_NGRAM_EMBEDDINGS`). Refactor d'architecture ; **non justifié par les mesures actuelles**
   (l'engram se comporte bien avec le page cache). À n'envisager que si des modèles futurs
   embarquent des tables plus grosses ou sur machine < 15 GiB.
5. **Non justifié** : préchargement d'engram type calibration (distribution plate), drop
   global du page cache (nuirait à la couverture 97 %), suppression du MTP (neutre ici).

---

## 7. Plan d'implémentation incrémental

- **Phase 1 (immédiat, sans code)** : recalibrage bank 5632 ; mise à jour env + doc ;
  rejouer la matrice pour confirmer sur d'autres prompts.
- **Phase 2 (petit, réversible)** : compteurs de majflt **par famille** (engram vs MoE vs
  poids) derrière un flag, pour isoler le seuil bank (hypothèse 6) et valider P1.
- **Phase 3 (conditionnel)** : implémenter P1 (chevauchement prefetch) si Phase 2 montre un
  coût à froid significatif ; P2/P3 seulement si de nouveaux modèles aggravent la pénalité engram.

---

## 8. Reproduction

```bash
# sweep bank (remplacer B par 3584..5888)
M=/ssd/niche/models/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
TG="Write a long detailed essay about the history of mathematics from ancient Greece to the modern era, with many names, dates and events."
python3 tools/ngram_probe.py --name q4-bank$B --model $M \
  --flags "-ngl 99 -cmoe --moe-cache-mib $B --moe-profile tools/prof-qwen4.csv --moe-cache-static --moe-cache-pin-mib 1975" \
  --pp-file /tmp/ngram-probe/diverse-pp.txt --pp-n 4909 --tg-prompt "$TG" --tg-n 256 --port 8013

# simulation d'accès PLE hors-ligne
python3 tools/ngram_profile.py --tokens-json /tmp/ngram-probe/tokens-diverse.txt

# test à froid (éviction ciblée shard 2)
python3 tools/fadvise_evict.py /ssd/niche/models/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf
```

Sorties par run : `/tmp/ngram-probe/<name>/{summary.txt,samples.csv,server.log,stats.csv,requests.json}`.