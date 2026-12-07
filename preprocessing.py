"""
preprocessing.py
----------------
Nettoyage et prétraitement des tweets (Chapitre 1 : Introduction au NLP).
- Chargement du CSV
- Nettoyage (URLs, mentions, hashtags, ponctuation)
- Tokenisation, suppression des stopwords, lemmatisation
- Extraction des entités pour le graphe (mentions, utilisateurs)
"""

import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Téléchargement des ressources NLTK (à faire une seule fois)
for res in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{res}")
    except LookupError:
        nltk.download(res)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))


def load_data(filepath: str) -> pd.DataFrame:
    """Charge le CSV (Sentiment140 n'a pas d'en-têtes)."""
    df = pd.read_csv(
        filepath,
        encoding="latin-1",
        header=None,
        names=["target", "ids", "date", "flag", "user", "text"],
    )
    return df


def clean_text(text: str) -> str:
    """Nettoie un tweet pour l'analyse de sentiment."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)   # URLs
    text = re.sub(r"@\w+", " user ", text)                # preserve mention signal
    text = re.sub(r"(:-?\)|:-?\]|:d|;-)", " emotpos ", text, flags=re.I)
    text = re.sub(r"(:-?\(|:-?\[|:'\(|:-/)", " emotneg ", text, flags=re.I)
    text = re.sub(r"#", "", text)                         # hashtags (garde le mot)
    text = re.sub(r"[^a-z\s]", "", text)                  # ponctuation/chiffres
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 2]
    return " ".join(tokens)


def extract_mentions(text: str) -> list:
    """Extrait les @mentions (nécessaires pour le graphe)."""
    if pd.isna(text):
        return []
    return re.findall(r"@(\w+)", str(text))


def preprocess(filepath: str) -> pd.DataFrame:
    """Pipeline complet de prétraitement."""
    df = load_data(filepath)
    print(f"✅ {len(df)} tweets chargés.")
    print(f"Colonnes : {list(df.columns)}")

    # Nettoyage (sur un échantillon si trop lourd)
    df = df.sample(n=min(50000, len(df)), random_state=42).reset_index(drop=True)
    df["clean_text"] = df["text"].apply(clean_text)
    df["mentions"] = df["text"].apply(extract_mentions)

    # Convertir target (0,4) en (0,1)
    df["label"] = df["target"].apply(lambda x: 1 if x == 4 else 0)

    # Supprimer les tweets vides après nettoyage
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

    print(f"✅ Après nettoyage : {len(df)} tweets.")
    return df


if __name__ == "__main__":
    df = preprocess(r"C:\Users\bouba\Desktop\NLP\Projet\Data\Data.csv")
    print(df[["text", "clean_text", "mentions", "label"]].head())
