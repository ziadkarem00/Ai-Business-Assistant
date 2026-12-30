# AI Business Assistant

**A bilingual retail analytics, forecasting and review-intelligence application.** Combines applied machine learning with a Streamlit dashboard and optional FastAPI service.

منصة لتحليل المبيعات والتنبؤ بالطلب وتحليل آراء العملاء، مع مساعد أعمال باللغتين العربية والإنجليزية.

![AI Business Assistant dashboard using generated synthetic store data](docs/preview.jpg)

*Actual local Streamlit application using the built-in synthetic data. The displayed financial figures are illustrative, not real business revenue.*

## What it demonstrates

| Module | Implementation |
| --- | --- |
| Sales analytics | Pandas KPIs, monthly revenue trends, product and region rankings, Plotly charts |
| Forecasting | Random Forest regressor vs. mean Dummy baseline; lag, rolling and calendar features; chronological holdout and recursive forecast |
| Review intelligence | TF-IDF with unigrams/bigrams and balanced Logistic Regression; negative/neutral/positive labels; class probabilities and complaint extraction |
| Business assistant | Bilingual, rule/intent-based answers grounded in calculated KPIs, product trends, reviews and forecasts; no external LLM API required |
| Recommendations | Computed low-performing products, complaint patterns and projected trends |

The demo includes a seeded synthetic retail transaction dataset and generated Arabic/English reviews; no external dataset download or API key is needed.

## Quick start

Python 3.9+ as documented by the project (verified locally with Python 3.12); use an isolated environment.

```bash
git clone https://github.com/ziadkarem00/Ai-Business-Assistant.git
cd Ai-Business-Assistant
python -m venv .venv
```

Activate on Windows PowerShell: `.venv\Scripts\Activate.ps1`, or macOS/Linux: `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python -m streamlit run frontend/app.py
```

Open `http://localhost:8501`. The dashboard trains the models from the built-in data on first load, caches results and saves model artifacts locally. Select English or Arabic in the sidebar; explore Chatbot, Sales Analytics, Sales Forecasting, Sentiment Analysis and Recommendations.

### Optional REST API

The Streamlit app directly uses the backend modules. The separate API is useful for exploring integrations; it is not required to run the dashboard.

```bash
python -m uvicorn backend.main:app --reload --port 8000
```

Visit `http://127.0.0.1:8000/docs` for Swagger UI.

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/` | API status and record counts |
| GET | `/api/kpis` | KPIs, product rankings, monthly and country summaries |
| GET | `/api/forecast?days=30` | Evaluation, daily forecast and feature importances (7–90 days) |
| GET | `/api/sentiment` | Review metrics, distribution and complaints |
| POST | `/api/sentiment/predict` | Classify a review (`{"text":"Great delivery"}`) |
| POST | `/api/chat` | Bilingual metric lookup (`{"question":"What are the top products?","lang":"en"}`) |
| GET | `/api/recommendations?lang=en` | Actionable recommendations |

## Bring your own data

Use the Streamlit sidebar to upload sales CSV/XLSX and reviews CSV. Start with enough historical days to build the lagged features and evaluate a holdout.

| Sales column | Meaning |
| --- | --- |
| InvoiceNo | Order/invoice identifier |
| Description | Product name |
| Quantity | Positive units sold |
| InvoiceDate | Parseable transaction date |
| UnitPrice | Positive price per unit |
| CustomerID | Optional customer identifier |
| Country | Optional country/region |

Reviews need `review` (text) and `sentiment` (negative, neutral, positive). Use a sufficiently large, varied labeled dataset with all classes. Custom data may require cleaning and produces different metrics.

## Evaluation on generated data

The repository contains an earlier metrics snapshot in [models/metrics.json](models/metrics.json). A fresh local run using Python 3.12.16, pandas 2.2.3 and scikit-learn 1.8.0 produced the following **synthetic-data results** (12,545 transaction rows, 1,600 generated reviews):

| Forecast model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Random Forest | 652.75 | 821.52 | 0.563 |
| Mean baseline | 1,077.07 | 1,404.35 | -0.278 |

The generated-review holdout produced 1.000 accuracy and 1.000 macro F1 in this run. This reflects the very regular generated language patterns; it is **not evidence of real-world classification accuracy**. Versions, data, split and training settings affect results. A practical deployment needs external temporal validation, diverse labeled reviews, uncertainty estimates and data-quality checks.

The forecasting model uses lag features (1, 2, 3, 7, 14 days), rolling statistics and calendar signals. The sentiment pipeline uses TF-IDF and Logistic Regression. Fall-back implementations exist when scikit-learn is unavailable; use the listed dependency for the documented ML workflow.

### Reproduce the retail case study

See the [case study](docs/case-study.md) for a repeatable FastAPI walkthrough on synthetic data, including a same-weekday forecasting baseline and twelve separately written English and Egyptian Arabic reviews. The broader review test achieved 6/12 correct (macro F1 about 0.499); use human review for complaints. The forecast holdout measures rolling one-day predictions with prior actuals, not verified multi-day forecast accuracy.

## Structure

```
backend/
  main.py          FastAPI routes
  data_prep.py     cleaning + synthetic data generation
  analytics.py     KPIs and aggregations
  forecasting.py   features, model training and predictions
  sentiment.py     review classification and complaint extraction
  assistant.py     data-driven Q&A and recommendations
  i18n.py          EN/AR translations
frontend/app.py    Streamlit application and bilingual dashboard
models/            saved metrics and generated model artifacts
notebook/main.ipynb  exploratory/training notebook
requirements.txt
```

The notebook documents EDA, training and evaluation. To run it, install Jupyter separately in the environment and open `notebook/main.ipynb`.

## Verification and limitations

The built-in data generator, forecast, sentiment pipeline, KPI calculations, rule-based assistant and Streamlit Analytics/Forecast/Sentiment tabs were exercised locally. No private customer dataset or deployed service was tested. The current upload workflow and shared model caches are designed for local use, not a public multi-user deployment; use only synthetic data in a hosted demo until upload isolation and artifact retention are addressed. The optional API is intended for local development; add authentication, stricter CORS, storage/data-retention safeguards and robust dataset validation before exposing it publicly.

## Licensing

The project is publicly viewable but there is no explicit project license file yet. The original project and any contributors should agree on licensing before a license is added; dependencies retain their respective licenses.
