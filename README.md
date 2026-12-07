# 📊 NLP Studio — Analyse de Sentiment & Influence sur Twitter

## 📝 Description du projet

**NLP Studio** est une application d'analyse de sentiments et de réseaux sociaux appliquée aux tweets. Elle combine **traitement automatique du langage (NLP)**, **analyse de graphes** et **Retrieval-Augmented Generation (RAG)** pour répondre à un double objectif : classifier le sentiment d'un tweet et comprendre la dynamique d'influence entre utilisateurs.

Concrètement, le projet prend en entrée le dataset **Sentiment140** (1,6 million de tweets annotés positifs/négatifs) et construit un pipeline complet allant du nettoyage textuel jusqu'à une interface interactive permettant d'explorer le corpus, d'entraîner des modèles, de visualiser les communautés d'utilisateurs et d'interroger le graphe en langage naturel.

---

## 🎯 Problématique

Sur les réseaux sociaux, le sentiment exprimé par un utilisateur n'est pas isolé : il circule, se propage et s'influence mutuellement entre comptes connectés par des mentions. **Comment détecter automatiquement le sentiment d'un tweet et identifier les utilisateurs qui jouent un rôle clé dans la diffusion d'une opinion ?**

Le projet répond à cette question en articulant trois briques :

1. **Classification de sentiment** — déterminer si un tweet est positif ou négatif.
2. **Modélisation du réseau** — construire un graphe hétérogène utilisateurs/tweets et détecter les communautés et influenceurs.
3. **Interrogation augmentée** — permettre à l'utilisateur de poser une question en langage naturel et d'obtenir une réponse fondée sur les tweets et le graphe.

---

## 🧩 Ce que fait le projet

### 1. Prétraitement NLP
Nettoyage des tweets (URLs, ponctuation, émoticônes), tokenisation, suppression des stopwords, lemmatisation, et extraction des `@mentions` pour alimenter le graphe.

### 2. Classification de sentiment
Vectorisation **TF-IDF** (n-grams 1-2, 30 000 features) couplée à quatre classifieurs linéaires : **Naive Bayes**, **SGD logistique**, **SVM linéaire** et **Régression logistique**. L'application permet de comparer leurs performances (Accuracy, Précision, Rappel, F1, ROC-AUC), d'afficher la matrice de confusion, d'interpréter les mots les plus discriminants et de tester une prédiction en temps réel sur texte libre.

### 3. Analyse de graphe
Construction d'un graphe hétérogène où :
- les **nœuds** sont des utilisateurs (`U_<user>`) et des tweets (`T_<idx>`) ;
- les **arêtes** représentent la publication (`posted`) et les mentions (`mentioned`).

Le graphe permet de **détecter les communautés** (algorithme de Louvain), d'**identifier les influenceurs** (centralité de degré) et de **visualiser le réseau** avec un code couleur distinguant communautés et sentiments.

### 4. Graph-RAG
Un système de **Retrieval-Augmented Generation** enrichi par le graphe : la question de l'utilisateur est encodée avec `all-MiniLM-L6-v2`, comparée aux tweets du corpus par similarité cosinus, puis le contexte est enrichi par les informations du graphe (auteur, nombre de connexions, sentiment). Une synthèse est générée à partir des sources retrouvées, et une **analyse LLM optionnelle** via l'API **Groq** peut être déclenchée sur les statistiques du graphe.

### 5. Interface interactive
Une application **Streamlit** en 5 étapes guidées : Données → Modèle → Évaluation → Graphe → Graph-RAG. Chaque section débloque la suivante pour accompagner l'utilisateur dans le parcours complet.

---

## 🛠 Stack technique

| Brique | Outils |
|--------|--------|
| **NLP** | NLTK, scikit-learn, SentenceTransformers |
| **Graphes** | NetworkX (Louvain, centralité), Matplotlib |
| **Interface** | Streamlit |
| **LLM** | Groq API (`openai/gpt-oss-120b`) |
| **Data** | pandas, NumPy |

---

## 📦 Livrables

- 🤖 Un **modèle de classification** de sentiment entraîné et réutilisable (`.pkl`).
- 🕸️ Un **graphe utilisateur-tweet** avec communautés et influenceurs identifiés.
- 📊 Une **visualisation interactive** du réseau.
- 💬 Une **interface Graph-RAG** pour interroger le corpus en langage naturel.
- 📈 Un **tableau comparatif** des performances des quatre classifieurs.

---

## 🚧 Limites et perspectives

Le projet privilégie la **rapidité d'exécution** (modèles linéaires sur TF-IDF) au détriment d'une précision maximale : un fine-tuning de **DistilBERT** permettrait de gagner plusieurs points d'accuracy. Le graphe ne modélise pour l'instant que les mentions directes (pas les retweets ni les citations). Enfin, le Graph-RAG produit une synthèse algorithmique ; l'intégration d'un LLM pour la génération ouvre la voie à des réponses plus riches. Des extensions naturelles seraient l'usage de **GNN** (GraphSAGE, GAT) pour la prédiction de liens et le déploiement via Docker ou Hugging Face Spaces.

---
