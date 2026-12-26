# Navapur Food Delivery Time

AI Confluence 2026 Hackathon, IIT Guwahati. The task is to predict how many minutes each food order took to arrive. The score is RMSE in minutes, and lower is better.

| Model | 20% hidden training orders | Out-of-fold, all training orders |
|---|---|---|
| Always guess the average | 18.43 | – |
| Physical model only | 4.53 | 4.50 |
| Final blend without later-order features | 4.45 | 4.43 |
| **Final blend** | **4.42** | **4.40** |

**How honest are these scores?** The hidden 20% were kept out of every step that learns from delivery times inside the notebook, and were predicted exactly like the test file. The river line, the evening traffic areas, the rules listed below and the model settings were found earlier using all training orders, so the scores may be slightly optimistic.

## Idea

The dataset hides a small city and the 150 people who ride in it. We rebuild both, then describe a delivery the way it happens:

`time = max(kitchen, rider arrival) + road distance x pace + handover`

LightGBM and CatBoost then learn what this physical model misses.

## Discoveries and evidence

![Six charts of the main discoveries](docs/discoveries.png)

1. **A river with three bridges.** Trips under 1.5 km take 27.5 minutes on one side of the river and 50.4 minutes across it. `scripts/fit_river.py` finds the river and all three bridges from delivery times alone.
2. **Exactly 150 riders.** Rider IDs were removed, but a rating changes once a week and follows `min(5, c + 0.06 sin(2π(week/9 + φ)))`, rounded by each partner in its own way. The smallest set of waves that explains all ratings gives 75 riders for partner A, 62 for B and 13 for C.
3. **Every rider has a home and a daily shift start.** After a long break the next pickup is close to a fixed point, not to the last drop. Homes estimated from two separate halves of the data agree (correlation 0.97).
4. **Riders warm up, then tire.** In the first 1½ hours of a shift they get about 17% faster. After about 6⅓ hours they drop back to normal pace at once.
5. **The first order of a shift waits for the rider.** A quick kitchen then waits until about 14 to 16 minutes after the order.
6. **Nine riders press "delivered" early** on about 70% of their orders, just after leaving the kitchen. Nothing we tried predicts which orders. These riders have about 7% of the orders and cause about 37% of the remaining squared error.
7. **Two kinds of large building.** Most are ordinary. About a fifth add 7½ minutes to every handover.
8. **Kitchens slow down for 15 minutes.** Only orders from the previous 15 minutes add cooking time, and restaurants within about 15 m of each other share one kitchen.
9. **Partner systems differ.** Partner C logs time in UTC. Partner B rounds ratings to 0.5 and has no age for some riders.
10. **Evening traffic areas.** Three areas are slow from 6:00 pm to 9:30 pm.

## Files

| File | Purpose |
|---|---|
| `Navapur_Solution.ipynb` | The full solution, with its output. It creates `submission.csv` |
| `riders/` | Saved rider reconstructions written by the notebook, so a rerun takes minutes instead of hours |
| `scripts/fit_river.py` | Finds the river and bridges from the raw data |
| `submission/submission.csv` | Main predictions |
| `submission/submission_without_later_orders.csv` | Same method without features taken from a rider's later orders |
| `docs/project_description.md` | Method, discoveries and steps to reproduce |
| `requirements.txt` | Python packages |
| `data/` | Place for `train.csv` and `test.csv` |

## Reproduce

1. Open `Navapur_Solution.ipynb` in Google Colab and choose a **GPU** runtime.
2. Upload `train.csv`, `test.csv` and the `riders_*.npz` files from `riders/` in the Files panel.
3. Choose **Runtime → Run all**. To skip the hold-out check and halve the time, set `VALIDATE = False` in the first cell.
4. Download `submission.csv`.

The rider files are not hand-made and hold no outside data: the notebook writes them itself. To rebuild them from the two CSV files, set `RECOMPUTE_RIDERS = True` (or leave them out). This takes about 15 minutes per run on 16 fast threads, and hours on Colab's two.

Seeds are fixed. A different GPU, processor or package version can still change predictions slightly.

To repeat the river search, put the two CSV files in `data/` and run `python scripts/fit_river.py` (about 3 minutes).

## Rules

- No external data and no hand labels were used.
- The inputs of `test.csv` were used to count orders and find patterns, which the guidelines allow. A rider's chain is rebuilt from all orders in the period, earlier and later ones, in both versions of the submission.
- The main version also gives the boosting models features from a rider's later orders and from errors on nearby later training orders. A live system would not have them at order time, so the second file leaves them out.
- Delivery times of test orders are never used, because they are unknown. For hidden training orders they were removed before anything in the notebook was fitted.
- An AI coding assistant was used, which the guidelines also allow.
