"""
graph_rag.py
------------
Système Graph-RAG simplifié (Chapitre 4 : Architecture RAG).
- Retrieval : sélectionne les nœuds pertinents du graphe
- Génération : formule une réponse à partir du contexte du graphe
"""

import networkx as nx
from sentence_transformers import SentenceTransformer, util


class GraphRAG:
    def __init__(self, graph: nx.Graph, df, embedder=None):
        self.graph = graph
        self.df = df
        self.embedder = embedder or SentenceTransformer("all-MiniLM-L6-v2")
        # Pré-encoder les textes des tweets pour la recherche sémantique
        tweets = df["clean_text"].tolist()
        self.tweet_embeddings = self.embedder.encode(tweets, convert_to_tensor=True)

    def retrieve(self, question: str, top_k: int = 5):
        """Étape 1 : Retrieval sémantique dans les tweets."""
        q_emb = self.embedder.encode(question, convert_to_tensor=True)
        scores = util.cos_sim(q_emb, self.tweet_embeddings)[0]
        top_idx = scores.argsort(descending=True)[:top_k]
        result = self.df.iloc[top_idx.cpu().numpy()].copy()
        result["score"] = scores[top_idx].cpu().numpy()
        return result

    def enrich_with_graph(self, retrieved_df):
        """Étape 2 : Enrichissement par le graphe (voisins, influenceurs)."""
        context = []
        for idx, row in retrieved_df.iterrows():
            user_node = f"U_{row['user']}"
            if user_node in self.graph:
                neighbors = list(self.graph.successors(user_node))
                context.append({
                    "text": row["clean_text"],
                    "sentiment": "POSITIF" if row["label"] == 1 else "NÉGATIF",
                    "user": row["user"],
                    "num_connections": len(neighbors),
                })
        return context

    def answer(self, question: str):
        """Pipeline complet : Retrieval -> Reasoning -> Réponse."""
        retrieved = self.retrieve(question)
        context = self.enrich_with_graph(retrieved)

        if not context:
            return "Aucun contexte exploitable trouvé dans le graphe."

        # Réponse synthétique (simulée, sans LLM externe)
        pos = sum(1 for c in context if c["sentiment"] == "POSITIF")
        neg = len(context) - pos
        response = (
            f"D'après le graphe, sur {len(context)} tweets pertinents, "
            f"{pos} sont positifs et {neg} négatifs. "
            f"L'utilisateur le plus connecté est "
            f"{max(context, key=lambda c: c['num_connections'])['user']}."
        )
        return response
