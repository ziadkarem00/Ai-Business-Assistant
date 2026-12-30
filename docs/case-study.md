# Can the store plan next week from its dashboard?

A fictional retailer has 7,887 orders across 365 days. The Smart Fitness Watch Pro leads with 314,167 of 1,270,826.48 revenue units. The seven-day outlook peaks on October 3 at 5,721.61, but a one-day error test cannot justify a week of extra stock. Review the next day first and check fresh orders before committing inventory.

## Reproduce the API demo

Use a clean Python 3.12 environment from the repository root.

```sh
python -m pip install -r requirements.txt httpx
python case_study.py
```

The [script](../case_study.py) starts the actual FastAPI application through TestClient. It uses the default seed 42, no keys or external datasets, and a temporary directory for fitted models. It exercises the root, KPI, forecast, sentiment overview and single-review prediction routes. Compare the printed JSON to [the recorded run](case-study.json), which includes package versions. Floating point results can vary by library version.

## Forecasting

The last 60 days form a chronological test window. Prior days' actual sales enter lag and rolling features, so these are rolling one-day predictions. Error is in daily revenue units. Lower is better.

| Method | Mean absolute error |
| --- | ---: |
| Training mean | 1,077.07 |
| Same weekday one week earlier | 1,081.95 |
| Random forest | 653.08 |

The forest lowered error by 39.4% relative to the training mean. This generator has pronounced weekly patterns. The API also returns seven recursive future estimates. No observed sales exist for those dates in this fixture.

## Review triage

The model scored 320/320 on a random split of templated reviews. Repeated wording can occur across the split. On twelve separately written English and Egyptian Arabic reviews, four per class, accuracy fell to 6/12 with macro F1 of 0.499. The model marked a late delivery with unhelpful support as positive. Use human review for complaint handling. This tiny synthetic test cannot establish generalization or business impact.
