"""Server-side Groq client for evidence-based graph summaries."""

import json
import os
import urllib.error
import urllib.request


API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"


def get_api_key(st_secrets=None):
    """Read the key from process environment or Streamlit secrets."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key
    if st_secrets is not None:
        try:
            return str(st_secrets["GROQ_API_KEY"]).strip()
        except (KeyError, FileNotFoundError):
            pass
    return ""


def analyze_graph(summary, api_key, model=DEFAULT_MODEL, timeout=45):
    """Send aggregate graph statistics to Groq and return its French analysis."""
    if not api_key:
        raise ValueError("Clé Groq absente. Configurez GROQ_API_KEY côté serveur.")
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 700,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Tu es analyste de réseaux sociaux. Réponds en français, clairement et "
                    "de façon concise. Analyse uniquement les statistiques fournies, distingue "
                    "observations et hypothèses, et n'invente aucune causalité."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Analyse ce graphe de tweets : structure et portée, équilibre des sentiments, "
                    "rôle des principaux auteurs, limites des données et deux pistes d'action.\n"
                    + json.dumps(summary, ensure_ascii=False)
                ),
            },
        ],
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        answer = data.get("choices", [{}])[0].get("message", {}).get("content")
        if not answer:
            raise RuntimeError("Groq a renvoyé une réponse vide.")
        return answer
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8")).get("error", {}).get("message", str(exc))
        except (ValueError, AttributeError):
            detail = str(exc)
        raise RuntimeError(f"Erreur API Groq ({exc.code}) : {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connexion à Groq impossible : {exc.reason}") from exc
