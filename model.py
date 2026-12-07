"""
model.py
--------
Classification de sentiment avec Transformers (Chapitre 2).
- Vectorisation TF-IDF (baseline rapide) 
- Modèle supervisé (Régression logistique) 
- Option : Fine-tuning d'un modèle BERT/DistilBERT
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import f1_score, roc_auc_score
import joblib
import pandas as pd


def train_baseline(df, model_name="SGD logistique"):
    """TF-IDF et modèle linéaire sélectionnable, comme dans le notebook."""
    print("🔧 Vectorisation TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2,
                                 sublinear_tf=True, strip_accents="unicode",
                                 token_pattern=r"(?u)\b\w+\b")
    X = vectorizer.fit_transform(df["clean_text"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("🤖 Entraînement de la Régression Logistique...")
    models = {
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "SGD logistique": SGDClassifier(loss="log_loss", alpha=5e-7, max_iter=15,
                                         tol=None, random_state=42, class_weight="balanced"),
        "SVM linéaire": LinearSVC(C=1.0, class_weight="balanced", random_state=42),
        "Régression logistique": LogisticRegression(max_iter=1500, class_weight="balanced", C=2.0),
    }
    model = models[model_name]
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"✅ Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred))

    # Sauvegarde
    joblib.dump(model, "sentiment_model.pkl")
    joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
    print("💾 Modèle sauvegardé (sentiment_model.pkl).")
    return model, vectorizer


def compare_models(df, max_features=30000):
    """Compare fast linear classifiers with one shared, leakage-safe split."""
    from sklearn.metrics import precision_score, recall_score
    X_text = df["clean_text"].fillna("")
    y = df["label"].astype(int)
    text_train, text_test, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2),
                                 min_df=2, sublinear_tf=True,
                                 strip_accents="unicode", token_pattern=r"(?u)\b\w+\b")
    X_train = vectorizer.fit_transform(text_train)
    X_test = vectorizer.transform(text_test)
    candidates = {
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "SGD logistique": SGDClassifier(loss="log_loss", alpha=5e-7, max_iter=15,
                                         tol=None, random_state=42, class_weight="balanced"),
        "SVM linéaire": LinearSVC(C=1.0, class_weight="balanced", random_state=42),
        "Régression logistique": LogisticRegression(max_iter=1500, class_weight="balanced", C=2.0),
    }
    results, fitted = [], {}
    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        scores = estimator.predict_proba(X_test)[:, 1] if hasattr(estimator, "predict_proba") else estimator.decision_function(X_test)
        results.append({"Modèle": name, "Accuracy": accuracy_score(y_test, pred),
                        "Précision": precision_score(y_test, pred, zero_division=0),
                        "Rappel": recall_score(y_test, pred, zero_division=0),
                        "F1": f1_score(y_test, pred, zero_division=0),
                        "ROC-AUC": roc_auc_score(y_test, scores)})
        fitted[name] = estimator
    return pd.DataFrame(results).sort_values("F1", ascending=False), fitted, vectorizer, X_test, y_test


def predict_sentiment(text: str, model, vectorizer) -> str:
    """Prédit le sentiment d'un texte nettoyé."""
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    return "POSITIF 😊" if pred == 1 else "NÉGATIF 😞"
