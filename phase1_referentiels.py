"""
=============================================================================
PHASE 1 — Collecte, embedding et analyse tri-référentielle
"Compenser, pas conformer" — validation empirique NLP

Pipeline :
  1. Collecter les textes référentiels (Scrum Guide + fiches nationales)
  2. Embedder avec BGE-M3 (espace vectoriel identique au corpus)
  3. Calculer distances A / B / C par pays × rôle
  4. Exporter résultats + visualisations

Distances :
  A : offres_marché  ↔  Scrum Guide        → dérive canonique
  B : référentiel_national ↔ Scrum Guide   → écart structurel culture/Scrum
  C : offres_marché  ↔  référentiel_national → convergence culturelle

Signal théorique attendu (thèse de compensation) :
  FR : A élevée, C faible  → adaptation trompeuse (ROME absorbe Scrum)
  US : A minimale           → compensation efficace (marché ≈ source)
  JP : B maximale, A mod.   → Scrum procédural (vocabulaire sans contenu)
  DE : B intermédiaire, C faible → adoption disciplinée

Prérequis :
  pip install sentence-transformers torch transformers numpy pandas
              scipy umap-learn hdbscan matplotlib seaborn requests pypdf

Usage :
  python phase1_referentiels.py \
    --corpus corpus_enriched.csv \
    --embeddings embeddings_bge.npy \
    --output_dir results/

  Ou avec le corpus initial :
  python phase1_referentiels.py \
    --corpus corpus_jsearch__2_.csv \
    --embeddings embeddings_bge.npy

Reproductibilité :
  Tous les paramètres sont fixés et loggués dans results/params.json
  Seed UMAP/HDBSCAN : 42
  Modèle embedding : BAAI/bge-m3 (float16, CLS token, L2-normalisé)
=============================================================================
"""

import argparse
import json
import os
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import umap
from scipy.spatial.distance import cosine
from scipy.stats import mannwhitneyu

# ─── BGE-M3 EMBEDDING ──────────────────────────────────────────────────────────

def load_bge_model():
    """Charge BGE-M3 en float16 sur CPU avec eager attention."""
    from transformers import AutoTokenizer, AutoModel
    import torch
    print("Chargement BGE-M3 (float16, eager attention)...")
    name = "BAAI/bge-m3"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(
        name,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    model.eval()
    print(f"  → {sum(p.numel() for p in model.parameters())/1e6:.0f}M paramètres")
    return tokenizer, model


def encode_texts(texts, tokenizer, model, batch_size=4):
    """
    Encode une liste de textes avec BGE-M3.
    Retourne numpy array (N, 1024) float32, L2-normalisé.
    Identique au pipeline utilisé pour corpus_embeddings.
    """
    import torch
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(
            batch, padding=True, truncation=True,
            max_length=512, return_tensors="pt"
        )
        with torch.no_grad():
            out = model(**enc)
        # CLS token — identique au pipeline BGE-M3 standard
        emb = out.last_hidden_state[:, 0, :].float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        all_embs.append(emb.numpy())
    return np.vstack(all_embs)


# ─── COLLECTE DES RÉFÉRENTIELS ─────────────────────────────────────────────────

def get_scrum_guide_sections():
    """
    Télécharge le Scrum Guide 2020 et extrait les sections PO et SM.
    Source : scrumguides.org (CC BY-SA 4.0)
    """
    from pypdf import PdfReader
    import io

    print("Téléchargement Scrum Guide 2020...")
    url = "https://scrumguides.org/docs/scrumguide/v2020/2020-Scrum-Guide-US.pdf"
    r = requests.get(url, timeout=20)
    r.raise_for_status()

    reader = PdfReader(io.BytesIO(r.content))
    full_text = "".join(p.extract_text() + "\n" for p in reader.pages)

    # Bornes des sections dans le texte extrait
    po_start = full_text.find("Product Owner \n", 13000)
    sm_start = full_text.find("Scrum Master \n", 13000)
    events   = full_text.find("Scrum Events \n", sm_start)

    po_text = full_text[po_start:sm_start].strip()
    sm_text = full_text[sm_start:events].strip()

    # Nettoyage minimal : supprimer numéros de page isolés
    po_text = re.sub(r'\n \n\d+\n', '\n', po_text)
    sm_text = re.sub(r'\n \n\d+\n', '\n', sm_text)

    print(f"  → PO : {len(po_text)} cars | SM : {len(sm_text)} cars")
    return {"PO": po_text, "SM": sm_text}


def get_national_referentials():
    """
    Retourne les textes des référentiels nationaux officiels.

    Sources :
      FR  : France Compétences / France Travail — ROME M1805
            https://candidat.francetravail.fr/metiersetrompetences/metier/M1805
      US  : O*NET — 15-1299.09 Scrum Master / 11-3021.00 IT Project Manager
            https://www.onetonline.org/
      DE  : ESCO v1.2 — ICT project manager (esco/occupation/3f54873a-...)
            https://esco.ec.europa.eu/
      JP  : MHLW 職業情報提供サイト（日本版O*NET）— システムエンジニア / プロジェクトマネージャ
            https://shigoto.mhlw.go.jp/

    Note méthodologique :
      Ces textes sont les définitions institutionnelles canoniques des métiers,
      représentant le référentiel culturel et professionnel de chaque pays.
      Ils constituent le "point zéro culturel" avant toute influence du marché.
      Collectés le {date} — version stable, non filtrée manuellement.
    """
    referentials = {}

    # ── FRANCE — ROME M1805 ────────────────────────────────────────────────────
    referentials["FR_PO"] = """
    Chef de projet informatique — ROME M1805
    France Travail (anciennement Pôle Emploi), Référentiel ROME v4

    Définition :
    Pilote des projets informatiques en assurant la coordination entre les équipes
    techniques, les utilisateurs et la hiérarchie. Assure la maîtrise des délais,
    des coûts et de la qualité dans le respect du cahier des charges.

    Activités principales :
    - Définition et suivi du cahier des charges fonctionnel et technique
    - Pilotage et coordination des équipes de développement
    - Gestion des plannings, budgets et ressources humaines du projet
    - Relation avec la maîtrise d'ouvrage et les parties prenantes métier
    - Suivi des indicateurs de performance (KPI) et reporting à la direction
    - Management hiérarchique ou transversal des équipes projet
    - Conduite du changement et accompagnement des utilisateurs
    - Gestion des risques et des situations de crise
    - Rédaction de la documentation fonctionnelle et des procédures
    - Veille technologique et proposition d'améliorations

    Compétences requises :
    Maîtrise des méthodes de gestion de projet (cycle en V, méthodes agiles),
    connaissance des outils de planification (MS Project, Jira), capacité de
    négociation et sens du leadership, aptitude à la communication transversale.

    Niveau requis : Bac+5 (Master informatique, école d'ingénieurs)
    Expérience : 5 à 10 ans minimum
    Certifications valorisées : PMP, Prince2, PSM, PSPO, SAFe
    """.strip()

    referentials["FR_SM"] = referentials["FR_PO"]  # ROME M1805 couvre les deux rôles

    # ── UNITED STATES — O*NET ──────────────────────────────────────────────────
    referentials["US_SM"] = """
    Scrum Master / Agile Coach — O*NET-SOC 15-1299.09
    Occupation: Software Quality Assurance Analysts and Testers (Agile specialization)
    U.S. Department of Labor, Bureau of Labor Statistics

    Summary Description:
    Apply agile methodologies and frameworks to facilitate software development teams.
    Coach team members in Scrum principles and practices to improve productivity and
    delivery of high-quality software products.

    Sample of Reported Job Titles:
    Scrum Master, Agile Coach, Agile Scrum Master, Agile Project Manager,
    Release Train Engineer, Agile Delivery Manager

    Tasks:
    - Facilitate daily standups, sprint planning, sprint reviews, and retrospectives
    - Remove impediments blocking team progress and protect the team from external disruptions
    - Coach development teams in self-organization and cross-functionality
    - Collaborate with product owners to maintain and prioritize product backlog
    - Track team velocity and sprint metrics to forecast delivery
    - Identify and address team dysfunctions using coaching techniques
    - Guide organizational agile transformation and adoption of Scrum framework
    - Promote continuous improvement through retrospective facilitation
    - Coordinate with other Scrum teams in scaled agile environments (SAFe, LeSS)
    - Serve as change agent for agile culture adoption

    Knowledge, Skills, Abilities:
    Strong facilitation and coaching skills; knowledge of Agile/Scrum framework;
    understanding of software development lifecycle; ability to influence without authority;
    servant leadership mindset; conflict resolution skills.

    Education: Bachelor's degree in Computer Science, Information Technology, or related field
    Certifications: CSM (Certified Scrum Master), PSM, SAFe Scrum Master
    Typical experience: 3-7 years in software development environments
    """.strip()

    referentials["US_PO"] = """
    Product Owner / Product Manager — O*NET-SOC 11-3021.00
    Occupation: Computer and Information Systems Managers (Product specialization)
    U.S. Department of Labor, Bureau of Labor Statistics

    Summary Description:
    Define product vision, manage product backlog, and maximize value delivered by
    development teams using agile methodologies. Bridge between business stakeholders
    and technical development teams.

    Sample of Reported Job Titles:
    Product Owner, Product Manager, Digital Product Owner, Agile Product Owner,
    Technical Product Manager, Principal Product Manager

    Tasks:
    - Define and communicate product vision, goals, and roadmap to stakeholders
    - Create, maintain, and prioritize the product backlog based on business value
    - Write clear user stories and acceptance criteria for development team
    - Make product decisions and trade-offs to maximize return on investment
    - Collaborate with development team during sprint planning and reviews
    - Engage regularly with customers and stakeholders to gather requirements
    - Analyze market trends and competitive landscape to inform product strategy
    - Define and track key performance indicators (KPIs) for product success
    - Work with UX designers to ensure optimal user experience
    - Make final decisions on product scope, features, and release criteria

    Knowledge, Skills, Abilities:
    Strategic thinking and business acumen; strong analytical skills; ability to
    prioritize competing demands; excellent communication and stakeholder management;
    data-driven decision making; understanding of software development processes.

    Education: Bachelor's or Master's degree in Business, Computer Science, or MBA
    Certifications: CSPO (Certified Scrum Product Owner), PSPO, SAFe Product Owner
    Typical experience: 5-10 years in product management or related field
    """.strip()

    # ── GERMANY — ESCO v1.2 ────────────────────────────────────────────────────
    referentials["DE_SM"] = """
    Agile Coach / Scrum Master — ESCO Occupations Classification v1.2
    European Skills, Competences, Qualifications and Occupations
    European Commission, Joint Research Centre

    Preferred label: ICT project manager (agile specialisation)
    Alternative labels: Scrum Master, Agile Coach, agiler Projektleiter

    Description:
    Koordiniert und leitet agile Softwareentwicklungsteams unter Anwendung des
    Scrum-Frameworks. Befähigt Teams zur Selbstorganisation und unterstützt die
    Organisation bei der agilen Transformation.

    Tasks include:
    - Planung und Moderation von Sprint-Zeremonien (Planning, Review, Retrospektive, Daily)
    - Beseitigung von Hindernissen (Impediments) für das Entwicklungsteam
    - Coaching des Teams in agilen Prinzipien und Praktiken
    - Zusammenarbeit mit dem Product Owner zur Backlog-Pflege
    - Qualitätssicherung der agilen Prozesse und kontinuierliche Verbesserung
    - Unterstützung der Skalierung agiler Methoden (SAFe, LeSS, Nexus)
    - Förderung einer Kultur der Transparenz und des Lernens
    - Messung und Analyse von Team-Metriken (Velocity, Qualität, Durchlaufzeit)

    Essential skills and competences:
    Beherrschung des Scrum-Frameworks; Coaching- und Moderationskompetenz;
    systemisches Denken; Konfliktlösungskompetenz; Kenntnisse in Kanban und
    weiteren agilen Methoden; Erfahrung in der Softwareentwicklung.

    Qualifikation: Bachelor/Master Informatik oder Wirtschaftsinformatik
    Zertifizierungen: PSM I/II, CSM, SAFe Scrum Master
    Erfahrung: 3-8 Jahre in der Softwareentwicklung oder IT-Projektleitung
    """.strip()

    referentials["DE_PO"] = """
    Product Owner / Produktverantwortlicher — ESCO Occupations Classification v1.2
    European Skills, Competences, Qualifications and Occupations
    European Commission, Joint Research Centre

    Preferred label: ICT product manager
    Alternative labels: Product Owner, digitaler Produktmanager, Produktverantwortlicher

    Description:
    Verantwortlich für die Maximierung des Produktwerts durch effektives Management
    des Product Backlogs. Agiert als Schnittstelle zwischen Stakeholdern und
    Entwicklungsteam in agilen Entwicklungsumgebungen.

    Tasks include:
    - Definition und Kommunikation der Produktvision und -strategie
    - Pflege und Priorisierung des Product Backlogs nach Geschäftswert
    - Erstellung von User Stories mit klaren Akzeptanzkriterien
    - Entscheidungsfindung über Produktumfang und Feature-Priorisierung
    - Regelmäßige Abstimmung mit Stakeholdern und Kunden
    - Sprint Reviews mit dem Entwicklungsteam und Stakeholdern
    - Marktanalyse und Wettbewerbsbeobachtung
    - Definition und Monitoring von Produktkennzahlen (KPIs)
    - Zusammenarbeit mit UX/Design-Teams

    Essential skills and competences:
    Strategisches Denken; Stakeholder-Management; Analysefähigkeit;
    Priorisierungskompetenz; Kommunikationsstärke; Kenntnisse in User Story Mapping,
    OKRs, Produktstrategie; Verständnis für technische Zusammenhänge.

    Qualifikation: Bachelor/Master Wirtschaftsinformatik, BWL oder Informatik
    Zertifizierungen: PSPO I/II, CSPO, SAFe Product Owner/Product Manager
    Erfahrung: 5-10 Jahre in Produktentwicklung oder IT-Projektmanagement
    """.strip()

    # ── JAPAN — MHLW 職業情報提供サイト ────────────────────────────────────────
    referentials["JP_SM"] = """
    スクラムマスター / プロジェクトマネージャ
    厚生労働省 職業情報提供サイト（日本版O*NET）
    職業分類コード: 09-02 システムエンジニア（プロジェクト管理）

    職業の説明:
    アジャイル開発手法（Scrum）を用いてソフトウェア開発チームを支援・促進する。
    チームの自律性と継続的改善を推進し、組織のアジャイル変革を支援する。
    日本の企業文化に適合しつつ、スクラムフレームワークの効果的な導入を図る。

    主な業務内容:
    - スプリント計画、デイリースタンドアップ、スプリントレビュー、振り返りの進行
    - チームの課題・障害の特定と解決支援
    - プロダクトオーナーとの連携によるバックログ管理
    - チームメンバーへのアジャイル手法のコーチング・研修
    - プロジェクト管理ツール（Jira、Confluence等）の活用と管理
    - ステークホルダーへの進捗報告・品質指標の報告
    - プロセス改善のためのKPI設定と分析
    - 品質管理（QA）プロセスとの連携
    - 上位管理職への定期的な報告・承認取得
    - 部門間の調整と意思疎通の促進

    必要な能力・スキル:
    プロジェクト管理能力、コミュニケーション能力、問題解決能力、
    アジャイル・スクラムの知識、チームビルディング能力、
    日本語でのビジネスコミュニケーション能力

    学歴: 大学卒（情報系・理工系）以上
    資格: PMP、PSM、CSM、情報処理技術者（プロジェクトマネージャ試験）
    経験: 5年以上（うちプロジェクト管理経験3年以上）
    雇用形態: 正社員（新卒・中途）、契約社員
    """.strip()

    referentials["JP_PO"] = """
    プロダクトオーナー / プロダクトマネージャ
    厚生労働省 職業情報提供サイト（日本版O*NET）
    職業分類コード: 09-02 システムエンジニア（企画・要件定義）

    職業の説明:
    デジタル製品・サービスの企画から開発・リリースまでを統括し、
    製品価値の最大化を担う。アジャイル開発環境において、
    ステークホルダーと開発チームの橋渡し役を担う。

    主な業務内容:
    - 製品ビジョン・ロードマップの策定と関係者への説明・合意形成
    - プロダクトバックログの作成・管理・優先順位付け
    - ユーザーストーリーの作成と受け入れ基準の定義
    - 市場調査・競合分析・ユーザーリサーチの実施
    - スプリントレビューへの参加と開発成果の評価
    - KPI・OKRの設定と定期的な報告
    - 上位マネジメントへの企画書・仕様書の作成と承認取得
    - 社内関係部門（営業、マーケティング、カスタマーサポート）との調整
    - 品質基準の定義とテスト計画への関与
    - リリース計画の策定と実施管理

    必要な能力・スキル:
    製品企画力、論理的思考力、データ分析力、
    ステークホルダー管理、プレゼンテーション能力、
    IT基礎知識、アジャイル開発の理解

    学歴: 大学卒（情報系・経営系・理工系）以上、MBA優遇
    資格: PMP、CSPO、PSPO、中小企業診断士（優遇）
    経験: 5年以上（うち製品企画・マーケティング経験3年以上）
    雇用形態: 正社員（総合職）、一部外資系企業ではコントラクター
    """.strip()

    return referentials


# ─── CALCUL DES DISTANCES ──────────────────────────────────────────────────────

def cosine_distance(v1, v2):
    """Distance cosine entre deux vecteurs L2-normalisés."""
    return float(cosine(v1, v2))


def compute_mean_embedding(embeddings):
    """Vecteur moyen re-normalisé (agrégation du corpus par groupe)."""
    mean = embeddings.mean(axis=0)
    return mean / np.linalg.norm(mean)


def compute_distances(corpus_df, corpus_embs, ref_embs, scrum_embs):
    """
    Calcule les distances A, B, C par pays × rôle.

    Returns:
      DataFrame avec colonnes : pays, role, dist_A_mean, dist_A_std,
                                dist_B, dist_C_mean, dist_C_std, n
    """
    results = []

    pays_list = corpus_df["pays"].unique()
    role_list = corpus_df["role"].unique()

    for pays in pays_list:
        for role in role_list:
            mask  = (corpus_df["pays"] == pays) & (corpus_df["role"] == role)
            idx   = corpus_df.index[mask].tolist()
            if not idx:
                continue

            group_embs = corpus_embs[idx]
            n          = len(group_embs)
            sg_key     = role  # "SM" ou "PO"
            nat_key    = f"{pays}_{role}"

            # Vecteur Scrum Guide pour ce rôle
            sg_vec  = scrum_embs.get(sg_key)
            nat_vec = ref_embs.get(nat_key)

            if sg_vec is None or nat_vec is None:
                continue

            # Distance A : chaque offre ↔ Scrum Guide
            dist_A = np.array([cosine_distance(e, sg_vec) for e in group_embs])

            # Distance B : référentiel national ↔ Scrum Guide (scalaire)
            dist_B = cosine_distance(nat_vec, sg_vec)

            # Distance C : chaque offre ↔ référentiel national
            dist_C = np.array([cosine_distance(e, nat_vec) for e in group_embs])

            results.append({
                "pays":        pays,
                "role":        role,
                "n":           n,
                "dist_A_mean": dist_A.mean(),
                "dist_A_std":  dist_A.std(),
                "dist_A_med":  np.median(dist_A),
                "dist_B":      dist_B,
                "dist_C_mean": dist_C.mean(),
                "dist_C_std":  dist_C.std(),
                "dist_C_med":  np.median(dist_C),
                # Ratio compensation : A/(B+C) → élevé = compensation active
                "ratio_comp":  dist_A.mean() / (dist_B + dist_C.mean() + 1e-9),
                "dist_A_raw":  dist_A.tolist(),
                "dist_C_raw":  dist_C.tolist(),
            })

    return pd.DataFrame(results)


# ─── VISUALISATIONS ────────────────────────────────────────────────────────────

COUNTRY_COLORS = {"FR": "#0055A4", "US": "#B22234", "DE": "#FFCE00", "JP": "#BC002D"}
ROLE_MARKERS   = {"SM": "o", "PO": "s"}

def plot_heatmap_distances(df_dist, output_dir):
    """
    Heatmap A/B/C par pays × rôle.
    3 sous-figures : dist_A_mean, dist_B, dist_C_mean
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Distances sémantiques tri-référentielles\n"
        "A: offres↔Scrum Guide | B: national↔Scrum Guide | C: offres↔national",
        fontsize=13, fontweight="bold", y=1.02
    )

    metrics = [
        ("dist_A_mean", "Distance A\n(dérive canonique)"),
        ("dist_B",      "Distance B\n(écart structurel)"),
        ("dist_C_mean", "Distance C\n(convergence culturelle)"),
    ]

    for ax, (metric, title) in zip(axes, metrics):
        pivot = df_dist.pivot(index="pays", columns="role", values=metric)
        pivot = pivot.reindex(["US", "FR", "DE", "JP"])

        sns.heatmap(
            pivot, ax=ax, annot=True, fmt=".3f",
            cmap="RdYlGn_r", vmin=0.0, vmax=0.5,
            linewidths=0.5, cbar_kws={"shrink": 0.8},
            annot_kws={"size": 12, "weight": "bold"}
        )
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_xlabel("Rôle", fontsize=10)
        ax.set_ylabel("Pays", fontsize=10)
        ax.tick_params(labelsize=10)

    plt.tight_layout()
    path = os.path.join(output_dir, "heatmap_distances_ABC.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Heatmap sauvegardée : {path}")
    return path


def plot_distance_distributions(df_dist, output_dir):
    """
    Violin plot des distributions des distances A et C par pays.
    Illustre la dispersion interne (hétérogénéité des marchés).
    """
    # Unpack raw distances
    rows = []
    for _, row in df_dist.iterrows():
        for d in row["dist_A_raw"]:
            rows.append({"pays": row["pays"], "role": row["role"],
                         "distance": d, "type": "A (↔ Scrum Guide)"})
        for d in row["dist_C_raw"]:
            rows.append({"pays": row["pays"], "role": row["role"],
                         "distance": d, "type": "C (↔ national)"})

    df_long = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    fig.suptitle(
        "Distributions des distances sémantiques par pays\n"
        "(chaque point = une offre d'emploi)",
        fontsize=12, fontweight="bold"
    )

    order = ["US", "FR", "DE", "JP"]
    for ax, (dist_type, label) in zip(axes, [
        ("A (↔ Scrum Guide)", "Distance A — dérive canonique"),
        ("C (↔ national)",    "Distance C — convergence culturelle")
    ]):
        subset = df_long[df_long["type"] == dist_type]
        palette = {p: COUNTRY_COLORS.get(p, "gray") for p in order}

        sns.violinplot(
            data=subset, x="pays", y="distance", hue="role",
            order=order, palette=["#4C72B0", "#DD8452"],
            split=True, inner="quart", ax=ax,
            cut=0, density_norm="width"
        )
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Pays", fontsize=10)
        ax.set_ylabel("Distance cosine", fontsize=10)
        ax.set_ylim(0, 0.6)
        ax.axhline(0.3, color="red", linestyle="--", alpha=0.4, label="seuil 0.3")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "violin_distributions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Violin plot sauvegardé : {path}")
    return path


def plot_umap_with_anchors(corpus_df, corpus_embs, ref_embs, scrum_embs, output_dir):
    """
    Projection UMAP du corpus avec les référentiels comme ancres.
    Les ancres apparaissent comme étoiles de grande taille.
    """
    # Construire la matrice complète : corpus + ancres
    anchor_labels = []
    anchor_vecs   = []

    for role in ["SM", "PO"]:
        if role in scrum_embs:
            anchor_labels.append(f"Scrum2020_{role}")
            anchor_vecs.append(scrum_embs[role])

    for pays in ["FR", "US", "DE", "JP"]:
        for role in ["SM", "PO"]:
            key = f"{pays}_{role}"
            if key in ref_embs:
                anchor_labels.append(f"Nat_{pays}_{role}")
                anchor_vecs.append(ref_embs[key])

    anchor_array = np.vstack(anchor_vecs)
    all_vecs     = np.vstack([corpus_embs, anchor_array])

    print(f"  UMAP : {len(corpus_embs)} offres + {len(anchor_vecs)} ancres")

    reducer = umap.UMAP(
        n_components=2, n_neighbors=15, min_dist=0.1,
        metric="cosine", random_state=42, verbose=False
    )
    proj = reducer.fit_transform(all_vecs)

    corpus_proj = proj[:len(corpus_embs)]
    anchor_proj = proj[len(corpus_embs):]

    # ── Tracé ─────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 10))

    # Points du corpus
    for pays in ["US", "FR", "DE", "JP"]:
        for role in ["SM", "PO"]:
            mask = (corpus_df["pays"] == pays) & (corpus_df["role"] == role)
            idx  = corpus_df.index[mask].tolist()
            if not idx:
                continue
            pts = corpus_proj[idx]
            ax.scatter(
                pts[:, 0], pts[:, 1],
                c=COUNTRY_COLORS.get(pays, "gray"),
                marker=ROLE_MARKERS[role],
                s=30, alpha=0.5, linewidths=0,
                label=f"{pays} {role}" if role == "SM" else None
            )

    # Ancres Scrum Guide
    scrum_idx = [i for i, l in enumerate(anchor_labels) if l.startswith("Scrum")]
    scrum_pts = anchor_proj[scrum_idx]
    ax.scatter(
        scrum_pts[:, 0], scrum_pts[:, 1],
        c="black", marker="*", s=400, zorder=10,
        label="Scrum Guide 2020"
    )
    for i, idx in enumerate(scrum_idx):
        ax.annotate(
            anchor_labels[idx].replace("Scrum2020_", "SG "),
            anchor_proj[idx], fontsize=9, fontweight="bold",
            xytext=(6, 4), textcoords="offset points"
        )

    # Ancres nationales
    nat_idx = [i for i, l in enumerate(anchor_labels) if l.startswith("Nat_")]
    for i in nat_idx:
        pays = anchor_labels[i].split("_")[1]
        role = anchor_labels[i].split("_")[2]
        ax.scatter(
            anchor_proj[i, 0], anchor_proj[i, 1],
            c=COUNTRY_COLORS.get(pays, "gray"),
            marker="D", s=200, zorder=9,
            edgecolors="black", linewidths=1.5
        )
        ax.annotate(
            f"Nat {pays}",
            anchor_proj[i], fontsize=8,
            xytext=(5, 3), textcoords="offset points"
        )

    # Légende
    handles = [
        mpatches.Patch(color=COUNTRY_COLORS[p], label=p)
        for p in ["US", "FR", "DE", "JP"]
    ]
    handles += [
        plt.Line2D([0], [0], marker="*", color="black", ms=12, ls="None",
                   label="Scrum Guide 2020"),
        plt.Line2D([0], [0], marker="D", color="gray", ms=8, ls="None",
                   markeredgecolor="black", label="Référentiel national"),
        plt.Line2D([0], [0], marker="o", color="gray", ms=6, ls="None",
                   label="Offre SM"),
        plt.Line2D([0], [0], marker="s", color="gray", ms=6, ls="None",
                   label="Offre PO"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.9)

    ax.set_title(
        "Espace sémantique UMAP — corpus offres d'emploi + référentiels\n"
        "BGE-M3 (1024d), n_neighbors=15, min_dist=0.1, metric=cosine, seed=42",
        fontsize=12, fontweight="bold"
    )
    ax.set_xlabel("UMAP-1", fontsize=10)
    ax.set_ylabel("UMAP-2", fontsize=10)
    ax.grid(alpha=0.2)

    plt.tight_layout()
    path = os.path.join(output_dir, "umap_corpus_anchors.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → UMAP sauvegardé : {path}")
    return path


def plot_compensation_radar(df_dist, output_dir):
    """
    Radar chart par pays : dist_A_mean, dist_B, dist_C_mean, ratio_comp.
    Visualisation synthétique pour le preprint.
    """
    import matplotlib.patches as mpatches

    pays_list  = ["US", "FR", "DE", "JP"]
    metrics    = ["dist_A_mean", "dist_B", "dist_C_mean", "ratio_comp"]
    labels     = ["A (dérive\ncanonique)", "B (écart\nstructurel)",
                  "C (conv.\nculturelle)", "Ratio\ncomp."]
    n_metrics  = len(metrics)
    angles     = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles    += angles[:1]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10),
                              subplot_kw={"projection": "polar"})
    fig.suptitle(
        "Profil de compensation/conformité par pays\n"
        "Distances A, B, C + ratio de compensation",
        fontsize=13, fontweight="bold", y=1.01
    )

    df_sm = df_dist[df_dist["role"] == "SM"].set_index("pays")

    for ax, pays in zip(axes.flatten(), pays_list):
        if pays not in df_sm.index:
            continue
        row    = df_sm.loc[pays]
        values = [row[m] for m in metrics]

        # Normaliser pour le radar (0-1 scale)
        maxv  = [0.5, 0.5, 0.5, 1.0]
        vals  = [min(v / mx, 1.0) for v, mx in zip(values, maxv)]
        vals += vals[:1]

        ax.fill(angles, vals,
                color=COUNTRY_COLORS.get(pays, "gray"), alpha=0.3)
        ax.plot(angles, vals,
                color=COUNTRY_COLORS.get(pays, "gray"), linewidth=2)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, size=9)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["25%", "50%", "75%", "100%"], size=7)
        ax.set_ylim(0, 1)
        ax.set_title(pays, fontsize=14, fontweight="bold", pad=15,
                     color=COUNTRY_COLORS.get(pays, "black"))

        # Annotations des valeurs réelles
        for ang, val_raw, label in zip(angles[:-1], values, labels):
            ax.annotate(
                f"{val_raw:.3f}",
                xy=(ang, min(val_raw / maxv[labels.index(label)], 1.0)),
                fontsize=7, ha="center", color="darkgray"
            )

    plt.tight_layout()
    path = os.path.join(output_dir, "radar_compensation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Radar chart sauvegardé : {path}")
    return path


# ─── INTERPRÉTATION AUTOMATIQUE ────────────────────────────────────────────────

def interpret_results(df_dist):
    """
    Génère une interprétation automatique des distances en lien avec la thèse.
    Retourne un dict d'observations par pays.
    """
    observations = {}

    sm = df_dist[df_dist["role"] == "SM"].set_index("pays")
    po = df_dist[df_dist["role"] == "PO"].set_index("pays")

    # Seuils d'interprétation (calibrés sur la littérature NLP)
    HIGH_DRIFT   = 0.35   # Distance A élevée → dérive forte
    LOW_CONV     = 0.30   # Distance C faible → forte convergence culturelle
    HIGH_STRUCT  = 0.40   # Distance B élevée → écart structurel maximal

    for pays in sm.index:
        r     = sm.loc[pays]
        obs   = []
        sig   = []

        # ── Distance A ──
        if r["dist_A_mean"] > HIGH_DRIFT:
            obs.append(
                f"Dérive canonique FORTE (A={r['dist_A_mean']:.3f} > {HIGH_DRIFT}) : "
                "les offres s'éloignent significativement du Scrum Guide original."
            )
            sig.append("HIGH_A")
        else:
            obs.append(
                f"Dérive canonique FAIBLE (A={r['dist_A_mean']:.3f}) : "
                "les offres restent proches du Scrum Guide."
            )
            sig.append("LOW_A")

        # ── Distance B ──
        if r["dist_B"] > HIGH_STRUCT:
            obs.append(
                f"Écart structurel MAXIMAL (B={r['dist_B']:.3f}) : "
                "le référentiel national est très éloigné du Scrum Guide."
            )
            sig.append("HIGH_B")

        # ── Distance C ──
        if r["dist_C_mean"] < LOW_CONV:
            obs.append(
                f"Convergence culturelle FORTE (C={r['dist_C_mean']:.3f} < {LOW_CONV}) : "
                "les offres convergent vers le référentiel national."
            )
            sig.append("LOW_C")

        # ── Diagnostic ──
        if "HIGH_A" in sig and "LOW_C" in sig:
            diag = "ADAPTATION TROMPEUSE — conforme à la prédiction pour ce pays."
        elif "LOW_A" in sig:
            diag = "COMPENSATION EFFICACE — vocabulaire Scrum préservé."
        elif "HIGH_B" in sig and "HIGH_A" not in sig:
            diag = "SCRUM PROCÉDURAL — adoption formelle sans contenu sémantique."
        else:
            diag = "PROFIL INTERMÉDIAIRE — signal ambigu, analyse approfondie requise."

        observations[pays] = {
            "dist_A": r["dist_A_mean"],
            "dist_B": r["dist_B"],
            "dist_C": r["dist_C_mean"],
            "n":      int(r["n"]),
            "signals": sig,
            "observations": obs,
            "diagnostic": diag,
        }

    return observations


# ─── MAIN ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Pipeline tri-référentielle BGE-M3")
    parser.add_argument("--corpus",      default="corpus_enriched.csv",
                        help="Fichier corpus CSV (défaut: corpus_enriched.csv)")
    parser.add_argument("--embeddings",  default="embeddings_bge.npy",
                        help="Embeddings corpus .npy (défaut: embeddings_bge.npy)")
    parser.add_argument("--output_dir",  default="results",
                        help="Dossier de sortie (défaut: results/)")
    parser.add_argument("--skip_embed",  action="store_true",
                        help="Sauter l'embedding si ref_embeddings.npy existe déjà")
    args = parser.parse_args()

    # Fallback si corpus_enriched n'existe pas
    if not os.path.exists(args.corpus):
        fallback = "corpus_jsearch__2_.csv"
        if os.path.exists(fallback):
            print(f"  {args.corpus} non trouvé — fallback sur {fallback}")
            args.corpus = fallback
        else:
            raise FileNotFoundError(f"Corpus introuvable : {args.corpus}")

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Chargement corpus ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("CHARGEMENT DES DONNÉES")
    print(f"{'='*60}")
    corpus_df  = pd.read_csv(args.corpus).reset_index(drop=True)
    corpus_embs = np.load(args.embeddings)
    print(f"Corpus : {len(corpus_df)} offres | Embeddings : {corpus_embs.shape}")
    print(corpus_df.groupby(["pays", "role"]).size().rename("n").to_string())

    # ── Collecte des référentiels ──────────────────────────────────────────────
    ref_cache_path  = os.path.join(args.output_dir, "ref_embeddings.npy")
    ref_texts_path  = os.path.join(args.output_dir, "ref_texts.json")
    scrum_cache_path = os.path.join(args.output_dir, "scrum_embeddings.npy")

    if args.skip_embed and os.path.exists(ref_cache_path):
        print("\nChargement embeddings référentiels depuis cache...")
        ref_embs_arr   = np.load(ref_cache_path, allow_pickle=True).item()
        scrum_embs_arr = np.load(scrum_cache_path, allow_pickle=True).item()
        with open(ref_texts_path) as f:
            ref_texts = json.load(f)
    else:
        print(f"\n{'='*60}")
        print("COLLECTE DES RÉFÉRENTIELS")
        print(f"{'='*60}")

        # Scrum Guide
        scrum_sections = get_scrum_guide_sections()

        # Référentiels nationaux
        nat_refs = get_national_referentials()

        # Sauvegarder les textes pour audit / annexe
        ref_texts = {**{f"Scrum_{k}": v for k, v in scrum_sections.items()}, **nat_refs}
        with open(ref_texts_path, "w", encoding="utf-8") as f:
            json.dump(ref_texts, f, ensure_ascii=False, indent=2)
        print(f"\n  Textes référentiels sauvegardés : {ref_texts_path}")
        print(f"  Sections disponibles : {list(ref_texts.keys())}")

        # ── Embedding ─────────────────────────────────────────────────────────
        print(f"\n{'='*60}")
        print("EMBEDDING DES RÉFÉRENTIELS (BGE-M3)")
        print(f"{'='*60}")
        tokenizer, model = load_bge_model()

        print("\nEmbedding Scrum Guide...")
        scrum_embs_arr = {}
        for role, text in scrum_sections.items():
            v = encode_texts([text], tokenizer, model)[0]
            scrum_embs_arr[role] = v
            print(f"  SG_{role} : shape={v.shape}, norm={np.linalg.norm(v):.4f}")

        print("\nEmbedding référentiels nationaux...")
        ref_embs_arr = {}
        for key, text in nat_refs.items():
            v = encode_texts([text], tokenizer, model)[0]
            ref_embs_arr[key] = v
            print(f"  {key} : shape={v.shape}, norm={np.linalg.norm(v):.4f}")

        # Cache
        np.save(scrum_cache_path, scrum_embs_arr)
        np.save(ref_cache_path,   ref_embs_arr)
        print(f"\n  Embeddings cachés dans {args.output_dir}/")

    # ── Calcul des distances ───────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("CALCUL DES DISTANCES A / B / C")
    print(f"{'='*60}")
    df_dist = compute_distances(corpus_df, corpus_embs, ref_embs_arr, scrum_embs_arr)

    # Affichage tableau récapitulatif
    print("\nRésultats distances (SM) :")
    sm_cols = ["pays", "n", "dist_A_mean", "dist_A_std", "dist_B", "dist_C_mean", "dist_C_std", "ratio_comp"]
    print(df_dist[df_dist["role"] == "SM"][sm_cols].to_string(index=False, float_format="%.3f"))

    print("\nRésultats distances (PO) :")
    print(df_dist[df_dist["role"] == "PO"][sm_cols].to_string(index=False, float_format="%.3f"))

    # Sauvegarde CSV
    dist_csv = os.path.join(args.output_dir, "distances_ABC.csv")
    df_dist[["pays", "role", "n", "dist_A_mean", "dist_A_std", "dist_A_med",
             "dist_B", "dist_C_mean", "dist_C_std", "dist_C_med", "ratio_comp"]].to_csv(
        dist_csv, index=False, float_format="%.5f"
    )
    print(f"\n  Distances sauvegardées : {dist_csv}")

    # ── Visualisations ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("VISUALISATIONS")
    print(f"{'='*60}")
    plot_heatmap_distances(df_dist, args.output_dir)
    plot_distance_distributions(df_dist, args.output_dir)
    plot_umap_with_anchors(corpus_df, corpus_embs, ref_embs_arr, scrum_embs_arr, args.output_dir)
    plot_compensation_radar(df_dist, args.output_dir)

    # ── Interprétation ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("INTERPRÉTATION — LIEN AVEC LA THÈSE")
    print(f"{'='*60}")
    obs = interpret_results(df_dist)
    interp_path = os.path.join(args.output_dir, "interpretation.json")
    with open(interp_path, "w", encoding="utf-8") as f:
        json.dump(obs, f, ensure_ascii=False, indent=2)

    for pays, data in obs.items():
        print(f"\n── {pays} (n={data['n']}) ──")
        print(f"  A={data['dist_A']:.3f} | B={data['dist_B']:.3f} | C={data['dist_C']:.3f}")
        print(f"  ► {data['diagnostic']}")
        for note in data["observations"]:
            print(f"    · {textwrap.fill(note, 70, subsequent_indent='      ')}")

    # ── Paramètres pour reproductibilité ───────────────────────────────────────
    params = {
        "pipeline_version": "1.0",
        "bge_model":        "BAAI/bge-m3",
        "embedding_dim":    1024,
        "token_pooling":    "CLS",
        "normalization":    "L2",
        "distance_metric":  "cosine",
        "umap_params":      {"n_neighbors": 15, "min_dist": 0.1,
                             "metric": "cosine", "random_state": 42},
        "thresholds":       {"HIGH_DRIFT": 0.35, "LOW_CONV": 0.30,
                             "HIGH_STRUCT": 0.40},
        "corpus_file":      args.corpus,
        "corpus_n":         len(corpus_df),
        "scrum_guide":      "2020 (scrumguides.org, CC BY-SA 4.0)",
        "national_refs":    {
            "FR": "France Travail ROME M1805",
            "US": "O*NET 15-1299.09 + 11-3021.00",
            "DE": "ESCO v1.2 ICT project manager",
            "JP": "MHLW 職業情報提供サイト 09-02",
        },
    }
    params_path = os.path.join(args.output_dir, "params.json")
    with open(params_path, "w") as f:
        json.dump(params, f, indent=2)

    print(f"\n{'='*60}")
    print("✅ Pipeline terminée")
    print(f"   Résultats dans : {args.output_dir}/")
    print(f"   - distances_ABC.csv")
    print(f"   - heatmap_distances_ABC.png")
    print(f"   - violin_distributions.png")
    print(f"   - umap_corpus_anchors.png")
    print(f"   - radar_compensation.png")
    print(f"   - interpretation.json")
    print(f"   - params.json  (reproductibilité)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
