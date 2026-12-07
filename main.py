"""
main.py
-------
Point d'entrée du projet : Sujet 2 — Analyse des sentiments et influence.
Pipeline :
1. Prétraitement NLP (Chapitre 1)
2. Classification de sentiment (Chapitre 2)
3. Construction du graphe (Chapitre 1 & 2)
4. Graph-RAG (Chapitre 4)
"""

import os
from preprocessing import preprocess
from model import train_baseline, predict_sentiment
from graph_builder import build_graph, detect_communities, find_influencers, visualize_graph
from graph_rag import GraphRAG

DATA_PATH = r"C:\Users\bouba\Desktop\NLP\Projet\Data\Data.csv"

def main():
    print("=" * 60)
    print("🚀 PROJET : Analyse des sentiments et influence")
    print("=" * 60)

    # 1. Prétraitement
    print("\n[1/4] Prétraitement NLP...")
    df = preprocess(DATA_PATH)

    # 2. Classification
    print("\n[2/4] Entraînement du modèle de sentiment...")
    model, vectorizer = train_baseline(df)
    print("\nTest de prédiction :")
    print(predict_sentiment("i love this product it is amazing", model, vectorizer))

    # 3. Graphe
    print("\n[3/4] Construction du graphe...")
    G = build_graph(df, max_rows=2000)
    partition = detect_communities(G)
    find_influencers(G, top_k=5)
    visualize_graph(G, partition)

    # 4. Graph-RAG
    print("\n[4/4] Interrogation Graph-RAG...")
    rag = GraphRAG(G, df)
    rag.answer("Quels utilisateurs influencent le plus cette opinion ?")
    rag.answer("Quels tweets parlent de sentiment positif ?")


if __name__ == "__main__":
    main()