"""
=============================================================================
PHASE 0 — Enrichissement corpus JSearch
Objectif : muscler le corpus JP et DE pour équilibrer la représentation
           pays avant l'analyse tri-référentielle.

Prérequis :
  pip install requests pandas tqdm

Usage :
  export RAPIDAPI_KEY="ta_clé_ici"
  python phase0_enrich_corpus.py

Sortie :
  corpus_enriched.csv   — corpus consolidé (existant + nouvelles offres)
  collection_log.json   — log de collecte pour reproductibilité

Stratégie de requêtes (200 credits) :
  JP × SM  : 6 queries × ~3 pages = ~60 offres cibles  → ~18 credits
  JP × PO  : 6 queries × ~3 pages = ~60 offres cibles  → ~18 credits
  DE × SM  : 4 queries × ~3 pages = ~40 offres cibles  → ~12 credits
  DE × PO  : 4 queries × ~3 pages = ~40 offres cibles  → ~12 credits
  Total : ~60 requêtes API / ~200 nouvelles offres brutes (après dédup.)

Paramètres fixes (reproductibilité) :
  - date_posted : month (last 30 days)
  - employment_type : FULLTIME,CONTRACTOR
=============================================================================
"""

import os
import json
import time
import hashlib
import requests
import pandas as pd
from datetime import datetime

# ─── CONFIGURATION ─────────────────────────────────────────────────────────────

RAPIDAPI_KEY = os.environ.get("RAPIDAPI_KEY", "")
CORPUS_FILE  = "corpus_jsearch__2_.csv"
OUTPUT_FILE  = "corpus_enriched.csv"
LOG_FILE     = "collection_log.json"

JSEARCH_URL  = "https://jsearch.p.rapidapi.com/search"
HEADERS      = {
    "X-RapidAPI-Key":  RAPIDAPI_KEY,
    "X-RapidAPI-Host": "jsearch.p.rapidapi.com"
}

COLLECTION_DATE = datetime.now().strftime("%Y-%m-%d")

# ─── MATRICE DE REQUÊTES ────────────────────────────────────────────────────────
# (pays, role, query_string, country_code, language, num_pages)

QUERY_MATRIX = [
    # ── JAPON (SM) ────────────────────────────────────────────────────────────
    ("JP", "SM", "Scrum Master",                 "JP", "ja_JP", 3),
    ("JP", "SM", "スクラムマスター",               "JP", "ja_JP", 3),
    ("JP", "SM", "Agile Coach Scrum",             "JP", "en_US", 2),
    ("JP", "SM", "アジャイルコーチ",               "JP", "ja_JP", 2),
    ("JP", "SM", "Scrum Master agile Japan",      "JP", "en_US", 2),
    ("JP", "SM", "スクラム ファシリテーター",       "JP", "ja_JP", 2),

    # ── JAPON (PO) ────────────────────────────────────────────────────────────
    ("JP", "PO", "Product Owner",                 "JP", "ja_JP", 3),
    ("JP", "PO", "プロダクトオーナー",             "JP", "ja_JP", 3),
    ("JP", "PO", "Product Manager agile Japan",   "JP", "en_US", 2),
    ("JP", "PO", "プロダクトマネージャー スクラム", "JP", "ja_JP", 2),
    ("JP", "PO", "Product Owner agile Tokyo",     "JP", "en_US", 2),
    ("JP", "PO", "プロダクト バックログ",          "JP", "ja_JP", 2),

    # ── ALLEMAGNE (SM) ────────────────────────────────────────────────────────
    ("DE", "SM", "Scrum Master",                  "DE", "de_DE", 3),
    ("DE", "SM", "Scrum Master agile",            "DE", "de_DE", 2),
    ("DE", "SM", "Agile Coach Scrum",             "DE", "de_DE", 2),
    ("DE", "SM", "Scrum Master Berlin Munich",    "DE", "en_US", 2),

    # ── ALLEMAGNE (PO) ────────────────────────────────────────────────────────
    ("DE", "PO", "Product Owner",                 "DE", "de_DE", 3),
    ("DE", "PO", "Product Owner agile",           "DE", "de_DE", 2),
    ("DE", "PO", "Produktverantwortlicher Scrum", "DE", "de_DE", 2),
    ("DE", "PO", "Product Owner agile Berlin",    "DE", "en_US", 2),
]

# ─── FONCTIONS ─────────────────────────────────────────────────────────────────

def make_job_id(title, company, location):
    """ID déterministe pour déduplification cross-corpus."""
    raw = f"{title}|{company}|{location}".lower().strip()
    return hashlib.md5(raw.encode()).hexdigest()[:22]


def fetch_jobs(query, country, language, page=1):
    """Appel JSearch avec retry exponentiel."""
    params = {
        "query":            query,
        "page":             str(page),
        "num_pages":        "1",
        "country":          country,
        "language":         language,
        "date_posted":      "month",
        "employment_types": "FULLTIME,CONTRACTOR",
    }
    for attempt in range(3):
        try:
            r = requests.get(JSEARCH_URL, headers=HEADERS, params=params, timeout=20)
            r.raise_for_status()
            return r.json().get("data", [])
        except Exception as e:
            print(f"    [attempt {attempt+1}/3] {e}")
            time.sleep(2 ** attempt)
    return []


def parse_job(job, pays, role, query):
    """Normalise une offre JSearch au schéma du corpus."""
    desc = (job.get("job_description") or "").strip()
    if len(desc) < 150:
        return None
    title   = job.get("job_title", "")
    company = job.get("employer_name", "")
    city    = job.get("job_city") or job.get("job_state") or job.get("job_country", "")
    return {
        "collection_date": COLLECTION_DATE,
        "pays":            pays,
        "role":            role,
        "query":           query,
        "job_id":          make_job_id(title, company, city),
        "title":           title,
        "company":         company,
        "location":        f"{city}, {pays}",
        "description":     desc,
    }


# ─── MAIN ───────────────────────────────────────────────────────────────────────

def main():
    if not RAPIDAPI_KEY:
        raise ValueError(
            "\nRAPIDAI_KEY non défini.\n"
            "Lancez : export RAPIDAPI_KEY='votre_clé_ici'\n"
        )

    # Charger corpus existant
    if os.path.exists(CORPUS_FILE):
        existing = pd.read_csv(CORPUS_FILE)
    else:
        existing = pd.DataFrame()
    existing_ids = set(existing["job_id"].tolist()) if not existing.empty else set()

    print(f"Corpus existant : {len(existing)} offres")
    if not existing.empty:
        print(existing.groupby(["pays", "role"]).size().rename("n").to_string())

    new_rows = []
    credits_used = 0
    log = {
        "collection_date":  COLLECTION_DATE,
        "parameters": {
            "date_posted":      "month",
            "employment_types": "FULLTIME,CONTRACTOR",
            "bge_model":        "BAAI/bge-m3",
        },
        "queries": []
    }

    print(f"\n{'='*60}")
    print(f"Collecte — {len(QUERY_MATRIX)} séries")
    print(f"{'='*60}")

    for pays, role, query, country_code, language, num_pages in QUERY_MATRIX:
        q_total = 0
        q_new   = 0

        for page in range(1, num_pages + 1):
            jobs = fetch_jobs(query, country_code, language, page)
            credits_used += 1
            q_total += len(jobs)

            for job in jobs:
                row = parse_job(job, pays, role, query)
                if row and row["job_id"] not in existing_ids:
                    new_rows.append(row)
                    existing_ids.add(row["job_id"])
                    q_new += 1

            time.sleep(0.5)  # courtesy delay

        log["queries"].append({
            "pays": pays, "role": role, "query": query,
            "num_pages": num_pages, "total_fetched": q_total,
            "new_added": q_new, "credits": num_pages,
        })
        print(f"  [{pays}/{role}] '{query}' ({num_pages}p) → {q_total} récup. | {q_new} nouvelles")

    # ── Consolidation ───────────────────────────────────────────────────────────
    new_df = pd.DataFrame(new_rows) if new_rows else pd.DataFrame()
    print(f"\n{'='*60}")
    print(f"Nouvelles offres : {len(new_df)} | Credits utilisés : ~{credits_used}")

    combined = pd.concat([existing, new_df], ignore_index=True) if not new_df.empty else existing.copy()
    combined.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"Corpus consolidé : {OUTPUT_FILE} ({len(combined)} offres)")

    print("\nDistribution finale :")
    print(combined.groupby(["pays", "role"]).size().rename("n").to_string())

    log["total_new"]     = len(new_df)
    log["total_corpus"]  = len(combined)
    log["credits_used"]  = credits_used
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print(f"\nLog : {LOG_FILE}")
    print("\n✅ Phase 0 terminée → lancez ensuite : python phase1_referentiels.py")


if __name__ == "__main__":
    main()
