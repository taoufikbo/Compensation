# Pipeline tri-référentielle — "Compenser, pas conformer"
## Validation empirique NLP — Distance sémantique offres × Scrum Guide × référentiels nationaux

---

## Objectif scientifique

Mesurer trois distances sémantiques pour chaque marché de l'emploi (FR, US, DE, JP) :

| Distance | Sens | Signal théorique |
|----------|------|-----------------|
| **A** | offres ↔ Scrum Guide | Dérive canonique — adaptation trompeuse |
| **B** | référentiel national ↔ Scrum Guide | Écart structurel culture/méthode |
| **C** | offres ↔ référentiel national | Convergence culturelle plutôt que méthodologique |

### Prédictions de la thèse de compensation (Taoufik, 2025)

| Pays | A (dérive) | B (écart) | C (convergence) | Diagnostic |
|------|-----------|-----------|-----------------|------------|
| **US** | Faible ↓ | Faible ↓ | Variable | Compensation efficace |
| **FR** | Élevée ↑ | Intermédiaire | Faible ↓ | Adaptation trompeuse |
| **DE** | Intermédiaire | Intermédiaire | Faible ↓ | Adoption disciplinée |
| **JP** | Modérée | Maximale ↑↑ | Élevée ↑ | Scrum procédural |

---

## Architecture de la pipeline

```
corpus_jsearch__2_.csv          (164 offres existantes)
embeddings_bge.npy              (164 × 1024, BGE-M3, L2-normalisé)
        │
        ├─ phase0_enrich_corpus.py    → corpus_enriched.csv (~350 offres)
        │                               collection_log.json
        │
        ├─ phase0b_embed_corpus.py    → embeddings_enriched.npy
        │
        └─ phase1_referentiels.py     → results/
                                           distances_ABC.csv
                                           heatmap_distances_ABC.png
                                           violin_distributions.png
                                           umap_corpus_anchors.png
                                           radar_compensation.png
                                           interpretation.json
                                           params.json
                                           ref_texts.json
                                           ref_embeddings.npy
                                           scrum_embeddings.npy
```

---

## Installation

```bash
pip install sentence-transformers torch transformers \
            numpy pandas scipy umap-learn hdbscan \
            matplotlib seaborn requests pypdf tqdm
```

---

## Exécution complète

### Étape 1 — Enrichir le corpus (200 requêtes RapidAPI)
```bash
export RAPIDAPI_KEY="ta_clé_ici"
python phase0_enrich_corpus.py
# Sortie : corpus_enriched.csv (~350 offres), collection_log.json
```

### Étape 2 — Embedder le corpus enrichi
```bash
python phase0b_embed_corpus.py \
  --corpus corpus_enriched.csv \
  --old_corpus corpus_jsearch__2_.csv \
  --old_embs embeddings_bge.npy \
  --output embeddings_enriched.npy
# Ne ré-embedd que les nouvelles offres (économise ~30 min)
```

### Étape 3 — Pipeline tri-référentielle
```bash
python phase1_referentiels.py \
  --corpus corpus_enriched.csv \
  --embeddings embeddings_enriched.npy \
  --output_dir results/
```

### Raccourci : corpus initial sans enrichissement
```bash
python phase1_referentiels.py \
  --corpus corpus_jsearch__2_.csv \
  --embeddings embeddings_bge.npy \
  --output_dir results_initial/
```

### Re-lancer uniquement les visualisations (skip embedding)
```bash
python phase1_referentiels.py \
  --corpus corpus_enriched.csv \
  --embeddings embeddings_enriched.npy \
  --output_dir results/ \
  --skip_embed
```

---

## Référentiels utilisés

| Pays | Rôle | Source | Identifiant |
|------|------|--------|-------------|
| Scrum Guide | SM + PO | scrumguides.org | 2020, CC BY-SA 4.0 |
| **FR** | SM = PO | France Travail ROME | M1805 |
| **US** | SM | O*NET | 15-1299.09 |
| **US** | PO | O*NET | 11-3021.00 |
| **DE** | SM + PO | ESCO v1.2 | ICT project manager |
| **JP** | SM + PO | MHLW O*NET-JP | 09-02 |

---

## Paramètres de reproductibilité

Tous les paramètres sont loggués dans `results/params.json` :
- Modèle : `BAAI/bge-m3` (float16, CLS token, L2-normalisé)
- Métrique : cosine distance
- UMAP : n_neighbors=15, min_dist=0.1, metric=cosine, random_state=42
- Seuils : HIGH_DRIFT=0.35, LOW_CONV=0.30, HIGH_STRUCT=0.40

---

## Outputs pour annexe de preprint

| Fichier | Usage |
|---------|-------|
| `distances_ABC.csv` | Tableau des résultats, citeable directement |
| `heatmap_distances_ABC.png` | Figure principale — 3 distances × 4 pays × 2 rôles |
| `umap_corpus_anchors.png` | Figure espace sémantique ancré |
| `radar_compensation.png` | Figure synthétique par pays |
| `ref_texts.json` | Textes référentiels (audit, transparence) |
| `params.json` | Paramètres complets (section Méthodes) |
| `collection_log.json` | Log collecte API (transparence méthodologique) |

---

## Note sur la stratégie d'embedding des référentiels

Les textes référentiels (Scrum Guide sections SM/PO, fiches nationales)
sont encodés comme **textes uniques** via le pooling CLS de BGE-M3.

Ce choix est justifié par :
1. **Cohérence avec le corpus** — les offres d'emploi sont aussi encodées
   en passages uniques (max 512 tokens)
2. **Interprétabilité** — un vecteur par référentiel = un point ancre
   dans l'espace UMAP
3. **Conservatisme** — le pooling CLS capture la cohérence sémantique
   globale du texte, pas seulement la moyenne des termes

Alternative documentée dans la littérature (non retenue ici pour cohérence) :
mean-pooling des phrases individuelles du référentiel, qui pondère plus
uniformément chaque aspect de la définition.
