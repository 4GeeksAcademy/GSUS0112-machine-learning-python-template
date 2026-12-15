"""Pipeline de inferencia en producción — Análisis de Sentimiento WeLoveReviews (`src/app.py`).

Carga una sola vez el modelo preentrenado fijado (`nlptown/bert-base-multilingual-uncased-sentiment`
en revisión `8f6f4e3a8f70be4b65d3a4a8762b6d781cda240d`) mediante `transformers.pipeline()`, procesa
las 500 reseñas de `data/raw/reviews.csv`, mapea las predicciones de 1–5 estrellas a bandas de
sentimiento (`Negativo`, `Neutral`, `Positivo`) y guarda el resultado enriquecido en
`data/processed/reviews_with_sentiment.csv`.
"""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
from transformers import pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV_PATH = REPO_ROOT / "data" / "raw" / "reviews.csv"
OUTPUT_CSV_PATH = REPO_ROOT / "data" / "processed" / "reviews_with_sentiment.csv"

MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"
MODEL_REVISION = "8f6f4e3a8f70be4b65d3a4a8762b6d781cda240d"


def stars_to_sentiment_band(stars: int) -> str:
    """Mapea una puntuación de 1 a 5 estrellas a banda de sentimiento."""
    if stars <= 2:
        return "Negativo"
    if stars == 3:
        return "Neutral"
    return "Positivo"


def parse_nlptown_stars(label: str) -> int:
    """Extrae el número entero de estrellas desde etiquetas como `'4 stars'` o `'1 star'`."""
    match = re.search(r"(\d)", str(label))
    if not match:
        raise ValueError(f"Etiqueta inesperada del modelo nlptown: {label!r}")
    return int(match.group(1))


def load_and_clean_reviews(input_path: Path = INPUT_CSV_PATH) -> pd.DataFrame:
    """Carga el CSV crudo y aplica limpieza mínima preservando contexto lingüístico."""
    df = pd.read_csv(input_path)
    required_cols = {"review_id", "rating", "review_text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en {input_path}: {sorted(missing)}")

    cleaned = df.dropna(subset=["review_id", "rating", "review_text"]).copy()
    cleaned["review_text"] = cleaned["review_text"].astype(str).str.strip()
    cleaned = cleaned[cleaned["review_text"] != ""].reset_index(drop=True)
    cleaned["rating"] = cleaned["rating"].astype(int)
    return cleaned


def run_sentiment_inference(
    df: pd.DataFrame,
    *,
    model_name: str = MODEL_NAME,
    model_revision: str = MODEL_REVISION,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Carga el pipeline una sola vez y ejecuta inferencia sobre todas las reseñas."""
    sentiment_clf = pipeline(
        task="sentiment-analysis",
        model=model_name,
        revision=model_revision,
        truncation=True,
        max_length=512,
    )

    texts = df["review_text"].tolist()
    predictions = sentiment_clf(texts, batch_size=batch_size)

    out = df.copy()
    out["predicted_stars"] = [parse_nlptown_stars(pred["label"]) for pred in predictions]
    out["confidence_score"] = [round(float(pred["score"]), 4) for pred in predictions]
    out["sentiment_band"] = [stars_to_sentiment_band(stars) for stars in out["predicted_stars"]]
    out["human_band"] = [stars_to_sentiment_band(stars) for stars in out["rating"]]
    out["is_false_negative"] = (out["rating"] >= 4) & (out["predicted_stars"] <= 2)
    return out


def main() -> int:
    reviews_df = load_and_clean_reviews(INPUT_CSV_PATH)
    enriched_df = run_sentiment_inference(reviews_df)

    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_csv(OUTPUT_CSV_PATH, index=False)

    dist = enriched_df["sentiment_band"].value_counts().to_dict()
    fn_count = int(enriched_df["is_false_negative"].sum())
    print(f"Procesadas {len(enriched_df)} reseñas -> {OUTPUT_CSV_PATH}")
    print(f"Rating humano promedio: {enriched_df['rating'].mean():.2f} / 5")
    print(f"Estrellas predichas promedio: {enriched_df['predicted_stars'].mean():.2f} / 5")
    print(f"Distribución predicha: {dist}")
    print(f"Falsos negativos (rating>=4, pred<=2): {fn_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
