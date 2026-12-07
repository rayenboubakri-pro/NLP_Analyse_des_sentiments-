"""
graph_builder.py
----------------
Construction du graphe utilisateur-tweet (Chapitres 1 & 2).
- Nœuds : utilisateurs + tweets
- Arêtes : publications, mentions
- Détection de communautés (Louvain intégré à NetworkX)
- Identification des influenceurs (centralité)
- Visualisation
"""

import networkx as nx
import matplotlib.pyplot as plt


def build_graph(df, max_rows=5000):
    """
    Construit un graphe hétérogène :
      - Nœud utilisateur (id = U_user)
      - Nœud tweet (id = T_idx)
      - Arête : user -> tweet (auteur)
      - Arête : user -> user (mention)
    """
    G = nx.DiGraph()
    df_sample = df.head(max_rows)

    for idx, row in df_sample.iterrows():
        user_node = f"U_{row['user']}"
        tweet_node = f"T_{idx}"

        # Ajouter les nœuds
        G.add_node(user_node, type="user")
        G.add_node(
            tweet_node,
            type="tweet",
            sentiment=int(row["label"]),
            text=row["clean_text"],
        )

        # Arête auteur -> tweet
        G.add_edge(user_node, tweet_node, relation="posted")

        # Arêtes mention (user -> user)
        for mention in row["mentions"]:
            mention_node = f"U_{mention}"
            G.add_node(mention_node, type="user")
            G.add_edge(user_node, mention_node, relation="mentioned")

    print(f"✅ Graphe construit : {G.number_of_nodes()} nœuds, {G.number_of_edges()} arêtes.")
    return G


def detect_communities(G):
    """
    Détection de communautés avec l'algorithme de Louvain.
    Utilise la fonction native nx.community.louvain_communities (NetworkX >= 3.0).
    Pas besoin du package python-louvain.
    """
    G_undirected = G.to_undirected()
    communities = nx.community.louvain_communities(G_undirected, seed=42)

    # Convertir en dictionnaire {node: community_id}
    partition = {}
    for i, comm in enumerate(communities):
        for node in comm:
            partition[node] = i

    print(f"✅ {len(communities)} communautés détectées (Louvain).")
    return partition


def find_influencers(G, top_k=10):
    """
    Identifie les influenceurs par centralité de degré (sur les utilisateurs).
    """
    # Filtrer uniquement les nœuds utilisateurs
    user_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "user"]
    user_subgraph = G.subgraph(user_nodes)

    centrality = nx.degree_centrality(user_subgraph)
    top = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:top_k]

    print("🏆 Top influenceurs (par degré) :")
    for user, score in top:
        print(f"  - {user} : {score:.4f}")
    return top


def graph_summary(G, partition=None, top_k=8):
    """Return compact, factual graph statistics suitable for an LLM analysis."""
    users = [n for n, d in G.nodes(data=True) if d.get("type") == "user"]
    tweets = [n for n, d in G.nodes(data=True) if d.get("type") == "tweet"]
    mentions = [(u, v) for u, v, d in G.edges(data=True) if d.get("relation") == "mentioned"]
    sentiments = [G.nodes[n].get("sentiment") for n in tweets if G.nodes[n].get("sentiment") in (0, 1)]
    communities = {}
    if partition:
        for node in users:
            cid = partition.get(node)
            if cid is not None: communities[cid] = communities.get(cid, 0) + 1
    influencers = [{"user": u.removeprefix("U_"), "centrality": round(float(s), 4)}
                   for u, s in find_influencers(G, top_k)]
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "users": len(users),
            "tweets": len(tweets), "mention_edges": len(mentions),
            "positive_tweets": sentiments.count(1), "negative_tweets": sentiments.count(0),
            "community_count": len(communities), "largest_communities": sorted(communities.values(), reverse=True)[:8],
            "top_users": influencers}


def visualize_graph(G, partition=None, max_nodes=150):
    """
    Visualisation simple du graphe (sous-échantillonné).
    Les couleurs des nœuds correspondent aux communautés détectées.
    """
    sub_nodes = list(G.nodes())[:max_nodes]
    subG = G.subgraph(sub_nodes)

    plt.figure(figsize=(14, 10))
    pos = nx.spring_layout(subG, seed=42, k=0.3)

    # Couleurs des nœuds
    if partition:
        colors = [partition.get(n, 0) for n in subG.nodes()]
    else:
        colors = [0 for _ in subG.nodes()]

    # Taille des nœuds : utilisateurs plus gros que les tweets
    sizes = [80 if subG.nodes[n].get("type") == "user" else 20 for n in subG.nodes()]

    nx.draw(
        subG,
        pos,
        node_color=colors,
        node_size=sizes,
        with_labels=False,
        cmap=plt.cm.tab20,
        arrows=True,
        alpha=0.8,
    )

    plt.title("Graphe utilisateur-tweet (communautés Louvain)")
    plt.tight_layout()
    plt.savefig("graph_visualization.png", dpi=150)
    print("📊 Visualisation sauvegardée : graph_visualization.png")
    plt.close()


if __name__ == "__main__":
    # Test rapide autonome avec un faux DataFrame
    import pandas as pd

    fake_df = pd.DataFrame({
        "user": ["alice", "bob", "alice", "charlie", "bob"],
        "clean_text": [
            "love this product",
            "terrible experience",
            "great service",
            "not bad",
            "amazing quality",
        ],
        "mentions": [["bob"], ["alice", "charlie"], [], ["alice"], ["charlie"]],
        "label": [1, 0, 1, 0, 1],
    })

    G = build_graph(fake_df)
    partition = detect_communities(G)
    find_influencers(G)
    visualize_graph(G, partition)
