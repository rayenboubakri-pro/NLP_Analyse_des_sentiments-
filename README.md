# 📊 NLP Studio — Analyse de Sentiment & Influence sur Twitter (Graph-RAG)

![NLP Studio](img.png)

> Projet NLP complet : classification de sentiment, analyse de réseaux d'influence et interrogation du corpus via Graph-RAG.

---

## 📖 Table des matières

- [Présentation](#-présentation)
- [Fonctionnalités](#-fonctionnalités)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Pipeline détaillé](#-pipeline-détaillé)
- [Dataset](#-dataset)
- [Résultats](#-résultats)
- [Structure du projet](#-structure-du-projet)
- [Technologies](#-technologies)
- [Limites et perspectives](#-limites-et-perspectives)
- [Auteur](#-auteur)

---

## 🎯 Présentation

**NLP Studio** est une application interactive (Streamlit) qui analyse des tweets pour :

1. **Détecter le sentiment** (positif / négatif) via des modèles de classification NLP.
2. **Comprendre les relations d'influence** entre utilisateurs grâce à un graphe hétérogène (utilisateurs + tweets).
3. **Interroger le corpus** en langage naturel via un système **Graph-RAG** (Retrieval-Augmented Generation enrichi par le graphe).

Techniques explorées :
- **NLP** : Vectorisation TF-IDF, classifieurs linéaires (Logistic Regression, SVM, SGD, Naive Bayes), embeddings sémantiques (`all-MiniLM-L6-v2`).
- **GNN** : Graphe hétérogène utilisateur-tweet avec arêtes `posted` et `mentioned`.
- **GTN** : Détection de communautés (Louvain) et centralité de degré pour identifier les influenceurs.
- **Graph-RAG** : Recherche sémantique + enrichissement par le graphe, avec synthèse LLM optionnelle (Groq).

---

## ✨ Fonctionnalités

| Module | Description |
|--------|-------------|
| **Données** | Chargement du dataset Sentiment140, prétraitement (nettoyage, lemmatisation, extraction des mentions), statistiques du corpus. |
| **Modèle** | Entraînement de 4 classifieurs linéaires (Naive Bayes, SGD, SVM, Régression Logistique) avec TF-IDF. Prédiction en temps réel. |
| **Évaluation** | Comparaison des modèles (Accuracy, Précision, Rappel, F1, ROC-AUC), matrice de confusion, interprétation des coefficients/LLR, courbe d'apprentissage, benchmark d'inférence. |
| **Graphe** | Construction du réseau utilisateur-tweet, détection de communautés (Louvain), visualisation interactive, identification des influenceurs, analyse Groq optionnelle. |
| **Graph-RAG** | Recherche sémantique dans les tweets, enrichissement par le graphe (voisins, influenceurs), réponse synthétique fondée sur les sources. |

---

## 🏗 Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Sentiment140  │────▶│  Prétraitement  │────▶│  Classification │
│    (Data.csv)   │     │  preprocessing  │     │     model.py    │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                                │                        │
                                ▼                        ▼
                        ┌─────────────────┐     ┌─────────────────┐
                        │  Graphe hétéro  │────▶│  Détection de   │
                        │  graph_builder  │     │   communautés   │
                        └─────────────────┘     └─────────────────┘
                                │
                                ▼
                        ┌─────────────────┐     ┌─────────────────┐
                        │    Graph-RAG    │────▶│  Réponse LLM    │
                        │   graph_rag.py  │     │ groq_service.py │
                        └─────────────────┘     └─────────────────┘
```

---

## ⚙️ Installation

### Prérequis

- **Python 3.9+**
- **pip**
- (Optionnel) Clé API **Groq** pour l'analyse LLM du graphe

### Étapes

```bash
# 1. Cloner le dépôt
git clone https://github.com/<votre-utilisateur>/nlp-studio.git
cd nlp-studio

# 2. Créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate    # Linux/Mac
# ou
.venv\Scripts\activate       # Windows

# 3. Installer les dépendances
pip install -r requirements.txt
```

### `requirements.txt`

```txt
streamlit>=1.30
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
nltk>=3.8
networkx>=3.0
matplotlib>=3.7
sentence-transformers>=2.2
joblib>=1.3
```

### Dataset

Téléchargez **Sentiment140** sur Kaggle :
🔗 [https://www.kaggle.com/datasets/kazanova/sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140)

Placez le fichier dans `Data/Data.csv` :

```
Data/
└── Data.csv
```

> ⚠️ Le dataset contient 1,6 million de tweets. Le pipeline en échantillonne **50 000** aléatoirement (modifiable dans `preprocessing.py`).

### Configuration Groq (optionnelle)

Créez `.streamlit/secrets.toml` :

```toml
GROQ_API_KEY = "gsk_votre_cle_ici"
```

Ou exportez la variable d'environnement :

```bash
export GROQ_API_KEY="gsk_votre_cle_ici"
```

---

## 🚀 Utilisation

### Application Streamlit (recommandé)

```bash
streamlit run app.py
```

L'application se lance sur [http://localhost:8501](http://localhost:8501). Parcourez les 5 sections dans l'ordre :

1. **Données** — Charger et explorer le corpus
2. **Modèle** — Entraîner un classifieur
3. **Évaluation** — Comparer les modèles et analyser les performances
4. **Graphe** — Construire et explorer le réseau
5. **Graph-RAG** — Poser des questions en langage naturel

### Pipeline en ligne de commande

```bash
python main.py
```

Exécute le pipeline complet : prétraitement → entraînement → construction du graphe → interrogation Graph-RAG.

---

## 🔬 Pipeline détaillé

### 1. Prétraitement NLP (`preprocessing.py`)

- **Nettoyage** : suppression des URLs, remplacement des `@mentions` par `user`, conversion des émoticônes en tokens `emotpos`/`emotneg`, suppression de la ponctuation.
- **Tokenisation & lemmatisation** : NLTK (`WordNetLemmatizer`), suppression des stopwords anglais.
- **Extraction des mentions** : conservation des `@mentions` brutes pour le graphe.
- **Binarisation des labels** : `target=4` → `1` (positif), sinon `0` (négatif).

### 2. Classification (`model.py`)

- **Vectorisation TF-IDF** : 30 000 features max, n-grams (1,2), `min_df=2`, `sublinear_tf`.
- **Modèles disponibles** :
  - `MultinomialNB(alpha=0.5)`
  - `SGDClassifier(loss="log_loss", alpha=5e-7)`
  - `LinearSVC(C=1.0, class_weight="balanced")`
  - `LogisticRegression(max_iter=1500, C=2.0)`
- **Split stratifié** : 80% train / 20% test (`random_state=42`).

### 3. Graphe utilisateur-tweet (`graph_builder.py`)

- **Nœuds** :
  - `U_<user>` : utilisateurs
  - `T_<idx>` : tweets (attributs : `sentiment`, `text`)
- **Arêtes** :
  - `posted` : utilisateur → tweet
  - `mentioned` : utilisateur → utilisateur
- **Détection de communautés** : algorithme de **Louvain** (natif NetworkX ≥ 3.0).
- **Influenceurs** : classement par **centralité de degré** sur le sous-graphe des utilisateurs.

### 4. Graph-RAG (`graph_rag.py`)

1. **Retrieval** : encodage de la question + tweets via `all-MiniLM-L6-v2`, similarité cosinus, top-k tweets.
2. **Enrichissement** : ajout des infos du graphe (utilisateur, nombre de connexions, sentiment).
3. **Génération** : réponse synthétique basée sur le contexte (comptage des sentiments, utilisateur le plus connecté).

### 5. Analyse LLM du graphe (`groq_service.py`)

Envoie les statistiques agrégées du graphe (nœuds, arêtes, sentiments, influenceurs, communautés) à l'API **Groq** (`openai/gpt-oss-120b`) pour une analyse en français : structure, équilibre des sentiments, limites, pistes d'action.

---

## 📊 Dataset

| Dataset | Source | Taille | Usage |
|---------|--------|--------|-------|
| **Sentiment140** | [Kaggle](https://www.kaggle.com/datasets/kazanova/sentiment140) | 1,6M tweets | Entraînement & évaluation |

**Format** (sans en-tête) : `target, ids, date, flag, user, text`

> 💡 Le graphe s'enrichit automatiquement des `@mentions` extraites des tweets. Aucun dataset de relations n'est nécessaire.

---

## 📈 Résultats

| Modèle | Accuracy | F1 | ROC-AUC |
|--------|----------|-----|---------|
| Régression Logistique | ~0.78 | ~0.78 | ~0.86 |
| SVM Linéaire | ~0.77 | ~0.77 | ~0.85 |
| SGD Logistique | ~0.76 | ~0.76 | ~0.84 |
| Naive Bayes | ~0.75 | ~0.75 | ~0.82 |

> Les scores varient selon l'échantillon aléatoire. Le pipeline privilégie la **rapidité** (modèles linéaires sur TF-IDF) tout en restant compétitif.

**Livrables** :
- 📁 Graphe des utilisateurs et tweets avec communautés et influenceurs identifiés.
- 🤖 Modèle capable de prédire le sentiment et de suggérer des interactions influentes.
- 💬 Interface Graph-RAG pour l'interrogation en langage naturel.

---

## 📂 Structure du projet

```
nlp-studio/
├── app.py                  # Application Streamlit (5 sections)
├── main.py                 # Pipeline CLI complet
├── preprocessing.py        # Chargement, nettoyage, tokenisation, mentions
├── model.py                # TF-IDF + classifieurs linéaires
├── graph_builder.py        # Graphe hétérogène + Louvain + influenceurs
├── graph_rag.py            # Retrieval sémantique + enrichissement graphe
├── groq_service.py         # Client API Groq (analyse LLM)
├── requirements.txt        # Dépendances Python
├── README.md               # Ce fichier
├── img.png                 # Aperçu de l'application
├── Data/
│   └── Data.csv            # Dataset Sentiment140 (à télécharger)
└── .streamlit/
    └── secrets.toml        # Clé API Groq (optionnel)
```

---

## 🛠 Technologies

| Catégorie | Outils |
|-----------|--------|
| **NLP** | NLTK, scikit-learn (TF-IDF, classifieurs), SentenceTransformers |
| **Graphes** | NetworkX (Louvain, centralité), Matplotlib |
| **Interface** | Streamlit |
| **LLM** | Groq API (`openai/gpt-oss-120b`) |
| **Data** | pandas, NumPy |
| **Visualisation** | Matplotlib |

---

## ⚠️ Limites et perspectives

### Limites actuelles
- **Pas de fine-tuning Transformer** : les modèles linéaires plafonnent à ~78% d'accuracy (vs ~85% pour un DistilBERT fine-tuné).
- **Graphe simplifié** : seules les mentions directes sont capturées ; les retweets et citations ne sont pas modélisés.
- **Graph-RAG sans LLM** : la génération est une synthèse algorithmique (comptage), pas une vraie génération de texte.
- **Échantillonnage** : 50 000 tweets sur 1,6M pour rester rapide.

### Perspectives
- 🔧 **Fine-tuning DistilBERT** sur Sentiment140.
- 🕸️ **GNN** (GraphSAGE, GAT) pour la classification de nœuds et la prédiction de liens.
- 📈 **GTN** (Graph Transformer Networks) pour la propagation d'information multi-relations.
- 🤖 **Graph-RAG avec LLM** (Groq, Mistral, LLaMA) pour des réponses génératives fondées sur le graphe.
- 🌐 **Déploiement** : Docker + Streamlit Cloud / Hugging Face Spaces.


## 🙏 Remerciements

- **Sentiment140** (Go, Bhayani, Huang, 2009) pour le dataset.
- **NetworkX** pour l'implémentation native de Louvain.
- **SentenceTransformers** pour les embeddings `all-MiniLM-L6-v2`.
- **Groq** pour l'accès rapide aux LLM.

---
