"""
=============================================================================
PHASE 0b — Re-embedding du corpus enrichi
À lancer APRÈS phase0_enrich_corpus.py si le corpus a été enrichi.

Ce script génère embeddings_enriched.npy pour le corpus_enriched.csv.

Usage :
  python phase0b_embed_corpus.py \
    --corpus corpus_enriched.csv \
    --output embeddings_enriched.npy

Si tu ajoutes de nouvelles offres, ce script n'embedd QUE les nouvelles
et fusionne avec les embeddings existants pour économiser du temps.
=============================================================================
"""

import argparse
import numpy as np
import pandas as pd
import os


def load_bge_model():
    from transformers import AutoTokenizer, AutoModel
    import torch
    print("Chargement BGE-M3...")
    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    mdl = AutoModel.from_pretrained(
        "BAAI/bge-m3",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    mdl.eval()
    return tok, mdl


def encode_texts(texts, tokenizer, model, batch_size=4):
    import torch
    all_embs = []
    n = len(texts)
    for i in range(0, n, batch_size):
        batch = texts[i:i + batch_size]
        if i % 20 == 0:
            print(f"  [{i}/{n}]...")
        enc = tokenizer(batch, padding=True, truncation=True,
                        max_length=512, return_tensors="pt")
        with torch.no_grad():
            out = model(**enc)
        emb = out.last_hidden_state[:, 0, :].float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        all_embs.append(emb.numpy())
    return np.vstack(all_embs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus",      default="corpus_enriched.csv")
    parser.add_argument("--output",      default="embeddings_enriched.npy")
    parser.add_argument("--old_corpus",  default="corpus_jsearch__2_.csv",
                        help="Corpus précédent (pour éviter de re-embedder)")
    parser.add_argument("--old_embs",    default="embeddings_bge.npy",
                        help="Embeddings du corpus précédent")
    args = parser.parse_args()

    # Charger corpus enrichi
    df_new = pd.read_csv(args.corpus).reset_index(drop=True)
    print(f"Corpus enrichi : {len(df_new)} offres")

    # Charger corpus et embeddings anciens
    old_ids = set()
    old_embs = None
    old_df = None
    if os.path.exists(args.old_corpus) and os.path.exists(args.old_embs):
        old_df   = pd.read_csv(args.old_corpus)
        old_embs = np.load(args.old_embs)
        old_ids  = set(old_df["job_id"].tolist())
        print(f"Corpus précédent : {len(old_df)} offres avec embeddings existants")

    # Identifier les nouvelles offres à embedder
    is_new = ~df_new["job_id"].isin(old_ids)
    df_to_embed = df_new[is_new].reset_index(drop=True)
    print(f"Nouvelles offres à embedder : {len(df_to_embed)}")

    if len(df_to_embed) == 0:
        print("Rien à embedder — copie des embeddings existants.")
        np.save(args.output, old_embs)
        return

    # Embedder les nouvelles offres
    tok, mdl = load_bge_model()
    texts    = df_to_embed["description"].fillna("").tolist()
    new_embs = encode_texts(texts, tok, mdl)
    print(f"Nouveaux embeddings : {new_embs.shape}")

    # Fusionner : les embeddings doivent être dans l'ordre du corpus_enriched
    # Pour chaque ligne du corpus enrichi, soit on a l'embedding ancien, soit le nouveau
    if old_df is not None and old_embs is not None:
        old_id_to_idx = {jid: i for i, jid in enumerate(old_df["job_id"])}
        new_id_to_idx = {jid: i for i, jid in enumerate(df_to_embed["job_id"])}

        all_embs = np.zeros((len(df_new), 1024), dtype=np.float32)
        for i, row in df_new.iterrows():
            jid = row["job_id"]
            if jid in old_id_to_idx:
                all_embs[i] = old_embs[old_id_to_idx[jid]]
            elif jid in new_id_to_idx:
                all_embs[i] = new_embs[new_id_to_idx[jid]]
    else:
        all_embs = new_embs

    np.save(args.output, all_embs)
    print(f"\n✅ Embeddings sauvegardés : {args.output} {all_embs.shape}")
    print("   Lancez ensuite : python phase1_referentiels.py "
          f"--corpus {args.corpus} --embeddings {args.output}")


if __name__ == "__main__":
    main()
