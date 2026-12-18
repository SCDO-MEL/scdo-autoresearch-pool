# Kaggle Squares in Squares Campaign (`openevolve`)

External-bounty campaign template for [Kaggle Squares in Squares](https://www.kaggle.com/competitions/squares-in-squares), adapted to the `scdo-autoresearch-pool` `openevolve` track.

## Problem & Scoring
- Pack `n` unit squares (side length `1`) into the smallest axis-aligned square container of side length `L_n` for every `n = 1..1000`.
- Official competition score (lower is better):
  `score = sum_{n=1..1000} (L_n / sqrt(n) - 1)`
- Trivial axis-aligned grid baseline (`L_n = ceil(sqrt(n))`): `28.937670`.
- Kaggle submission CSV format:
  - Header: `id,n,square_id,x,y,angle`
  - Rows: `500,500` data rows (`id` from `0` to `500499`, `n` from `1` to `1000`, `square_id` from `0` to `n-1`).
  - `x, y`: unit square center coordinates; `angle`: rotation in **radians**.
  - Disjoint interiors enforced by exact Separating Axis Theorem (SAT).

## Components
- `verifier.py`: Exact spatial-hashed SAT overlap checker, bounding-square side length `L_n`, score calculator, and CSV round-trip verifier.
- `baseline.py`: Deterministic trivial `ceil(sqrt(n))` grid baseline.
- `solver.py`: Optimization solver combining exact `n=5` rotated packing, parametric Gobel / Erdos-Graham 45-degree diagonal bands with greedy corner fill and integer L-layer expansion, tilted-block constructions, and seeded local compaction.
- `export_csv.py`: Writes a Kaggle-format submission CSV and re-verifies it with `verifier.verify_csv`.
- `evaluator.py`: `openevolve` track evaluator emitting `SCDO_RECEIPT` JSON.
- `campaign_config.json`: Ready-to-register coordinator campaign specification.

## Quick Run
```bash
python campaigns/squares_in_squares/evaluator.py campaigns/squares_in_squares/solver.py
python campaigns/squares_in_squares/export_csv.py --output submission_squares_in_squares.csv
```
