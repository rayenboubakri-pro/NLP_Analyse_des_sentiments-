import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

from preprocessing import preprocess, clean_text, load_data
from model import train_baseline, compare_models
from graph_builder import build_graph, detect_communities, find_influencers, graph_summary
from graph_rag import GraphRAG
from groq_service import get_api_key, analyze_graph

st.set_page_config(page_title="NLP Studio | Sentiment & Graph-RAG", page_icon="◈", layout="wide")
st.markdown("""<style>
.stApp {background:#f5f7fb;color:#14213d} [data-testid="stSidebar"]{background:#101a2c}
[data-testid="stSidebar"] *{color:#e8edf7} h1,h2,h3{letter-spacing:-.03em}
div[data-testid="stMetric"]{background:white;border:1px solid #e4e9f2;padding:16px;border-radius:14px}
.hero{padding:25px 28px;border-radius:18px;background:linear-gradient(120deg,#14213d,#244d78);color:white;margin-bottom:20px}
.hero p{color:#d5e2f2;margin-bottom:0}
</style>""", unsafe_allow_html=True)

for key, default in {"step":1,"df":None,"model":None,"vectorizer":None,"graph":None,
                     "evaluation_done":False,"rag":None,"rag_key":None}.items():
    if key not in st.session_state: st.session_state[key] = default
DATA_PATH = Path(__file__).parent / "Data" / "Data.csv"

st.sidebar.markdown("## NLP Studio")
st.sidebar.caption("Sentiment · Réseau · Recherche augmentée")
sections = ["Données", "Modèle", "Évaluation", "Graphe", "Tester le Graph-RAG"]
for i, label in enumerate(sections, 1):
    if st.sidebar.button(f"{i:02d}  {label}", use_container_width=True): st.session_state.step = i
st.sidebar.divider()
st.sidebar.caption(f"Parcours · {st.session_state.step}/5")

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

if st.session_state.step == 1:
    hero("Explorer les données", "Préparez le corpus et vérifiez sa qualité avant l’entraînement.")
    if st.button("Charger et prétraiter le corpus", type="primary"):
        with st.spinner("Préparation des données…"):
            raw = load_data(str(DATA_PATH)); st.session_state.df = preprocess(str(DATA_PATH))
        st.success(f"{len(raw):,} lignes brutes chargées et prétraitées.")
    if st.session_state.df is not None:
        df=st.session_state.df
        a,b,c=st.columns(3); a.metric("Tweets",f"{len(df):,}"); b.metric("Utilisateurs",f"{df.user.nunique():,}"); c.metric("Textes vides",f"{(df.clean_text=='').sum():,}")
        st.subheader("Répartition des sentiments")
        counts=df.label.map({0:"Négatif",1:"Positif"}).value_counts()
        st.bar_chart(counts, color="#3983c5")
        st.dataframe(df[[c for c in ["user","text","clean_text","label"] if c in df]].head(12),use_container_width=True)
elif st.session_state.step == 2:
    hero("Entraîner le modèle", "Baseline TF-IDF et régression logistique pour la classification de sentiment.")
    if st.session_state.df is None: st.warning("Chargez d’abord le corpus dans Données.")
    else:
        model_name=st.selectbox("Modèle à entraîner",["Naive Bayes","SGD logistique","SVM linéaire","Régression logistique"])
    if st.session_state.df is not None and st.button("Lancer l’entraînement",type="primary"):
        with st.spinner("Entraînement…"):
            st.session_state.model,st.session_state.vectorizer=train_baseline(st.session_state.df,model_name)
            st.session_state.model_name=model_name
            st.session_state.evaluation_done=False
        st.success("Modèle entraîné et sauvegardé.")
    if st.session_state.model is not None:
        st.subheader("Essayer une phrase")
        text=st.text_area("Texte à analyser", "I love this product, it's amazing!")
        if st.button("Analyser le sentiment") and text.strip():
            cleaned=clean_text(text); vec=st.session_state.vectorizer.transform([cleaned]); pred=st.session_state.model.predict(vec)[0]; proba=st.session_state.model.predict_proba(vec)[0]
            st.success(f"{'Positif' if pred==1 else 'Négatif'} · confiance {proba[pred]:.1%}")
            st.progress(float(proba[pred]),text="Confiance du modèle")
            st.caption(f"Texte analysé : {cleaned}")
elif st.session_state.step == 3:
    hero("Évaluer les performances", "Métriques détaillées et matrice de confusion sur un jeu de test réservé.")
    if st.session_state.model is None or st.session_state.df is None: st.warning("Entraînez d’abord le modèle.")
    if st.session_state.df is not None and st.button("Comparer les quatre algorithmes"):
        with st.spinner("Comparaison sur le même jeu de test…"):
            table, fitted, vec, xt, yt = compare_models(st.session_state.df)
            st.session_state.comparison = table
            st.session_state.models = fitted
            st.session_state.comparison_vectorizer = vec
            st.session_state.comparison_X_test = xt
            st.session_state.comparison_y_test = yt
    if "comparison" in st.session_state:
        st.subheader("Comparaison des modèles")
        st.dataframe(st.session_state.comparison.style.format({c:"{:.3f}" for c in ["Accuracy","Précision","Rappel","F1","ROC-AUC"]}),hide_index=True,use_container_width=True)
        st.bar_chart(st.session_state.comparison.set_index("Modèle")[["Accuracy","F1","ROC-AUC"]])
        pick=st.selectbox("Modèle à examiner",list(st.session_state.models))
        selected=st.session_state.models[pick]; yt=st.session_state.comparison_y_test; xt=st.session_state.comparison_X_test; yp=selected.predict(xt)
        report=classification_report(yt,yp,output_dict=True,zero_division=0)
        st.caption(f"Rapport détaillé — {pick}")
        st.dataframe(pd.DataFrame(classification_report(yt,yp,output_dict=True,zero_division=0)).T,use_container_width=True)
        fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay(confusion_matrix(yt,yp),display_labels=["Négatif","Positif"]).plot(ax=ax,cmap="Blues",colorbar=False); st.pyplot(fig); plt.close(fig)
        if hasattr(selected,"coef_"):
            terms=st.session_state.comparison_vectorizer.get_feature_names_out(); weights=selected.coef_[0]; order=weights.argsort()
            st.subheader("Mots les plus associés à chaque sentiment")
            left,right=st.columns(2)
            left.dataframe(pd.DataFrame({"Terme":terms[order[:15]],"Poids":weights[order[:15]]}),hide_index=True)
            right.dataframe(pd.DataFrame({"Terme":terms[order[-15:][::-1]],"Poids":weights[order[-15:][::-1]]}),hide_index=True)
        elif hasattr(selected,"feature_log_prob_"):
            st.subheader("Interprétation LLR — Naive Bayes")
            st.caption("Le rapport des log-vraisemblances met en évidence les termes les plus caractéristiques de chaque sentiment.")
            terms=st.session_state.comparison_vectorizer.get_feature_names_out()
            llr=selected.feature_log_prob_[1]-selected.feature_log_prob_[0]
            n=min(15,len(terms)); pos_idx=llr.argsort()[-n:][::-1]; neg_idx=llr.argsort()[:n]
            table=pd.DataFrame({"Top 15 positif":terms[pos_idx],"LLR (+)":llr[pos_idx].round(2),"Top 15 négatif":terms[neg_idx],"LLR (−)":llr[neg_idx].round(2)},index=range(1,n+1))
            st.dataframe(table,use_container_width=True)
            fig,axes=plt.subplots(1,2,figsize=(12,5))
            axes[0].barh(terms[pos_idx][::-1],llr[pos_idx][::-1],color="#27ae60"); axes[0].set_title("Mots les plus positifs"); axes[0].set_xlabel("LLR")
            axes[1].barh(terms[neg_idx][::-1],llr[neg_idx][::-1],color="#c0392b"); axes[1].set_title("Mots les plus négatifs"); axes[1].set_xlabel("LLR")
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        if st.button("Utiliser ce modèle dans l’application"):
            st.session_state.model=selected; st.session_state.vectorizer=st.session_state.comparison_vectorizer; st.session_state.model_name=pick
            joblib.dump(selected,"sentiment_model.pkl"); joblib.dump(st.session_state.vectorizer,"tfidf_vectorizer.pkl")
            st.success(f"{pick} sélectionné et sauvegardé.")
        st.divider()
        st.subheader("Courbe d’apprentissage")
        st.caption("Mesure l’évolution de l’exactitude lorsque le modèle reçoit davantage de données d’entraînement.")
        if st.button("Calculer la courbe d’apprentissage"):
            with st.spinner("Entraînement sur plusieurs tailles d’échantillon…"):
                from sklearn.linear_model import SGDClassifier
                Xtr_all, Xte = st.session_state.comparison_vectorizer.transform(
                    st.session_state.df.clean_text
                ), None
                # Recreate the same stratified split used for model comparison.
                texts = st.session_state.df.clean_text.fillna("")
                labels = st.session_state.df.label.astype(int)
                tr_text, te_text, ytr, yte = train_test_split(texts, labels, test_size=.2, random_state=42, stratify=labels)
                vec = st.session_state.comparison_vectorizer
                Xtr, Xte = vec.transform(tr_text), vec.transform(te_text)
                fractions = [.05, .15, .3, .5, .75, 1.0]
                curve=[]
                for fraction in fractions:
                    n=max(2,int(Xtr.shape[0]*fraction))
                    estimator=SGDClassifier(loss="log_loss",alpha=5e-7,max_iter=15,tol=None,random_state=42,class_weight="balanced")
                    estimator.fit(Xtr[:n],ytr.iloc[:n])
                    curve.append({"Exemples d’entraînement":n,"Accuracy test":estimator.score(Xte,yte)})
                st.session_state.learning_curve=pd.DataFrame(curve)
        if "learning_curve" in st.session_state:
            st.line_chart(st.session_state.learning_curve.set_index("Exemples d’entraînement"),y="Accuracy test")
            st.dataframe(st.session_state.learning_curve.style.format({"Accuracy test":"{:.1%}"}),hide_index=True)
        st.divider()
        st.subheader("Vitesse d’inférence")
        st.caption("Temps de prédiction sur un lot de textes représentatif du jeu de test.")
        if st.button("Mesurer la vitesse"):
            with st.spinner("Mesure en cours…"):
                sample=st.session_state.df.clean_text.dropna().head(min(10000,len(st.session_state.df))).tolist()
                model=st.session_state.model or st.session_state.models[pick]
                vectorizer=st.session_state.vectorizer or st.session_state.comparison_vectorizer
                start=time.perf_counter(); batch=vectorizer.transform(sample); model.predict(batch); elapsed=time.perf_counter()-start
                st.session_state.inference_benchmark={"n":len(sample),"seconds":elapsed,"rate":len(sample)/max(elapsed,1e-9)}
        if "inference_benchmark" in st.session_state:
            bench=st.session_state.inference_benchmark
            a,b,c=st.columns(3); a.metric("Textes mesurés",f"{bench['n']:,}"); b.metric("Durée",f"{bench['seconds']:.3f} s"); c.metric("Débit estimé",f"{bench['rate']:,.0f} textes/s")
    elif st.button("Calculer l’évaluation",type="primary"):
        df=st.session_state.df; X=st.session_state.vectorizer.transform(df.clean_text); y=df.label
        _,Xt,_,yt=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
        yp=st.session_state.model.predict(Xt); st.session_state.report=classification_report(yt,yp,output_dict=True,zero_division=0); st.session_state.y_test=yt; st.session_state.y_pred=yp; st.session_state.evaluation_done=True
    if st.session_state.evaluation_done:
        r=st.session_state.report
        cols=st.columns(4)
        for col,label,key in zip(cols,["Exactitude","Précision positif","Rappel positif","F1 positif"],["accuracy","1","1","1"]):
            sub= r[key]; val=sub if key=="accuracy" else sub[label.split()[0].lower()] if False else None
        cols[0].metric("Exactitude",f"{r['accuracy']:.1%}")
        for col,name,metric in zip(cols[1:], ["Précision positif","Rappel positif","F1 positif"],["precision","recall","f1-score"]): col.metric(name,f"{r['1'][metric]:.1%}")
        fig,ax=plt.subplots(figsize=(6,4)); ConfusionMatrixDisplay(confusion_matrix(st.session_state.y_test,st.session_state.y_pred),display_labels=["Négatif","Positif"]).plot(ax=ax,cmap="Blues",colorbar=False); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
elif st.session_state.step == 4:
    hero("Lire le réseau", "Explorez les liens entre auteurs et tweets avec une vue synthétique et lisible.")
    if st.session_state.df is None: st.warning("Chargez d’abord le corpus.")
    else:
        limit=st.slider("Tweets inclus dans le graphe",100,min(5000,len(st.session_state.df)),min(1000,len(st.session_state.df)),step=100)
        if st.button("Construire / actualiser le graphe",type="primary"):
            st.session_state.graph=build_graph(st.session_state.df.head(limit),max_rows=limit); st.session_state.partition=None
        if st.session_state.graph is not None:
            G=st.session_state.graph; users=[n for n,d in G.nodes(data=True) if d.get("type")=="user"]
            a,b,c=st.columns(3); a.metric("Nœuds",f"{G.number_of_nodes():,}"); b.metric("Relations",f"{G.number_of_edges():,}"); c.metric("Auteurs",f"{len(users):,}")
            top=find_influencers(G,top_k=8); st.subheader("Auteurs les plus connectés"); st.bar_chart(pd.Series({u.removeprefix("U_"):s for u,s in top},name="Centralité"),color="#3983c5")
            if st.button("Calculer les communautés"):
                st.session_state.partition=detect_communities(G)
            if st.session_state.partition:
                st.subheader("Carte du réseau")
                node_limit=st.slider("Nombre de nœuds affichés",40,240,120,step=20)
                nodes=sorted(G.nodes(),key=lambda n:G.degree(n),reverse=True)[:node_limit]; sub=G.subgraph(nodes).to_undirected(); pos=nx.spring_layout(sub,seed=42,k=0.65/
                    max(1,len(sub)**0.5),iterations=80)
                fig,ax=plt.subplots(figsize=(12,7),facecolor="#f5f7fb"); ax.set_facecolor("#f5f7fb")
                nx.draw_networkx_edges(sub,pos,ax=ax,alpha=.16,width=.75,edge_color="#62748a")
                user_nodes=[n for n in sub if G.nodes[n].get("type")=="user"]
                tweet_nodes=[n for n in sub if G.nodes[n].get("type")=="tweet"]
                community_ids=sorted({st.session_state.partition.get(n,0) for n in user_nodes})
                palette=plt.cm.get_cmap("tab20",max(1,len(community_ids)))
                for idx,cid in enumerate(community_ids):
                    group=[n for n in user_nodes if st.session_state.partition.get(n,0)==cid]
                    nx.draw_networkx_nodes(sub,pos,nodelist=group,node_color=[palette(idx)],node_size=[150+min(450,G.degree(n)*30) for n in group],label=f"Communauté {cid+1}",edgecolors="white",linewidths=1.2,ax=ax)
                nx.draw_networkx_nodes(sub,pos,nodelist=tweet_nodes,node_color=["#f2b84b" if G.nodes[n].get("sentiment")==1 else "#e56b6f" for n in tweet_nodes],node_shape="s",node_size=38,alpha=.9,edgecolors="white",linewidths=.4,ax=ax)
                ax.set_title("Auteurs par communauté · tweets positifs en or · négatifs en corail",color="#14213d",pad=14); ax.legend(loc="upper left",frameon=False,ncol=2,fontsize=8); ax.axis("off"); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
                st.markdown("**Légende :** cercles = auteurs (taille selon les connexions) · carrés or = tweets positifs · carrés corail = tweets négatifs · couleur des cercles = communauté.")
            summary=graph_summary(G,st.session_state.partition)
            st.subheader("Analyse du réseau")
            left,right=st.columns(2)
            left.markdown(f"- **{summary['mention_edges']:,}** relations de mention détectées\n- **{summary['positive_tweets']:,}** tweets positifs et **{summary['negative_tweets']:,}** négatifs\n- **{summary['community_count'] or '—'}** communautés calculées")
            right.dataframe(pd.DataFrame(summary["top_users"]),hide_index=True,use_container_width=True)
            if st.button("Analyser le graphe avec Groq",type="primary"):
                api_key=get_api_key(st.secrets)
                if not api_key:
                    st.warning("Clé absente : définissez GROQ_API_KEY dans l’environnement ou dans .streamlit/secrets.toml. La clé reste côté serveur.")
                else:
                    try:
                        analysis=analyze_graph(summary,api_key)
                        st.session_state.graph_analysis=analysis
                    except RuntimeError as exc: st.error(f"Échec de l’analyse Groq : {exc}")
            if st.session_state.get("graph_analysis"): st.markdown(st.session_state.graph_analysis)
elif st.session_state.step == 5:
    hero("Tester le Graph-RAG", "Posez une question, inspectez les passages retrouvés et leur pertinence.")
    if st.session_state.graph is None or st.session_state.df is None: st.warning("Construisez d’abord le graphe.")
    else:
        question=st.text_input("Votre question", "Quels sont les tweets positifs ?"); k=st.slider("Nombre de sources à récupérer",1,10,5)
        if st.button("Rechercher dans le corpus",type="primary") and question.strip():
            with st.spinner("Recherche sémantique dans le corpus…"):
                key=(id(st.session_state.graph),len(st.session_state.df))
                if st.session_state.rag is None or st.session_state.rag_key!=key:
                    st.session_state.rag=GraphRAG(st.session_state.graph,st.session_state.df.head(5000)); st.session_state.rag_key=key
                rag=st.session_state.rag; results=rag.retrieve(question,top_k=k); answer=rag.answer(question)
            st.subheader("Synthèse fondée sur les sources"); st.info(answer)
            st.subheader("Sources retrouvées")
            view=results.copy(); view["Pertinence"]=view.score.map(lambda x:f"{x:.1%}"); view["Sentiment"]=view.label.map({0:"Négatif",1:"Positif"})
            st.dataframe(view[[c for c in ["user","Sentiment","Pertinence","clean_text"] if c in view]],use_container_width=True,hide_index=True)
