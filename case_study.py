"""Run the real HTTP routes in-process with generated data and disposable model files."""
import json
import sys
import tempfile
from pathlib import Path
from importlib.metadata import version

from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, f1_score
from backend import main, forecasting, sentiment

if not (forecasting.HAS_SKLEARN and sentiment.HAS_SKLEARN):
    raise RuntimeError("Install the scikit-learn dependencies for this case study")

cases = [
    ("positive", "A sturdy stand and fast delivery"),
    ("positive", "Great value and a lovely screen"),
    ("positive", "البطارية ممتازة وتستاهل كل جنيه"),
    ("positive", "وصلت بدري والتغليف تحفة"),
    ("negative", "The replacement cable broke on day two"),
    ("negative", "Late delivery and unhelpful support"),
    ("negative", "السماعة باظت من أول أسبوع"),
    ("negative", "الشحن اتأخر والعلبة مكسورة"),
    ("neutral", "The box contains two adapters"),
    ("neutral", "Average quality for the price"),
    ("neutral", "اللون رمادي وفيه مدخلين"),
    ("neutral", "المنتج عادي زي الوصف"),
]
with tempfile.TemporaryDirectory() as root:
    main.ROOT_DIR = root
    forecasting.MODELS_DIR = sentiment.MODELS_DIR = str(Path(root) / "models")
    with TestClient(main.app) as api:
        def get(path):
            return api.get(path).raise_for_status().json()

        summary = get("/")
        sales = get("/api/kpis")
        model = get("/api/forecast?days=7")
        actual = forecasting.daily_series(main.STATE["sales"])["y"]
        holdout = model["comparison"]
        assert len(holdout) == 60 and len(model["forecast"]) == 7
        assert all(abs(a - b["Actual"]) < .011 for a, b in zip(actual.tail(60), holdout))
        weekly = (actual - actual.shift(7)).abs().tail(60).mean()
        assert not set(main.STATE["reviews"].review) & {text for _, text in cases}
        truth, predicted = [], []
        for label, text in cases:
            response = api.post("/api/sentiment/predict", json={"text": text})
            predicted.append(response.raise_for_status().json()["sentiment"])
            truth.append(label)
        result = {
            "python": sys.version.split()[0],
            "packages": {n: version(n) for n in ("pandas","numpy","scikit-learn","fastapi","httpx")},
            "sample": summary, "kpis": sales["kpis"], "leader": sales["top_products"][0],
            "one_day": model["metrics"], "seasonal_naive_mae": round(float(weekly),2),
            "next_week_illustrative": model["forecast"],
            "random_review_split": get("/api/sentiment")["metrics"],
            "new_reviews": {"accuracy": accuracy_score(truth,predicted),
                            "macro_f1": f1_score(truth,predicted,average="macro"),
                            "predictions": predicted},
        }
        print(json.dumps(result, indent=2))
