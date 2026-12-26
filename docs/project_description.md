# Project description

**Title:** Rebuilding Navapur: predicting delivery time from a hidden river, kitchens and 150 riders

## Method

We model each delivery as `max(kitchen, rider arrival) + road distance x pace + handover`. Each part has small learned effects for the restaurant, time of day, day, rider and building. Effects with little data are pulled towards zero. LightGBM and CatBoost then learn the remaining error, and the final prediction is an average over two independent rider reconstructions.

Before modelling, we clean three partner formats, recover restaurants and buildings by clustering coordinates, measure road distance through the nearest bridge, and count recent orders per kitchen.

The key step is finding out who delivered each order. Weekly rating patterns tell us how many riders share a vehicle, age and partner. Gibbs sampling then assigns orders to riders so that ratings, distances from the last drop or from home, free time, shift hours and known delivery times fit together.

## Discoveries

- A hidden river splits the city and has only three crossings. Trips under 1.5 km take 27.5 minutes on the same side and 50.4 minutes across it.
- Ratings follow an exact 9-week wave, which reveals 150 riders.
- Every rider has a home and a personal shift start. They speed up by about 17% in the first 1½ hours and return to normal pace after about 6⅓ hours.
- On the first order of a shift, a quick kitchen has to wait for the rider.
- Nine riders mark about 70% of their orders as delivered early. Nothing we tried predicts which ones. They cause about 37% of the remaining squared error.
- About a fifth of large buildings add 7½ minutes to every handover.
- Only orders from the previous 15 minutes slow a kitchen. Neighbouring restaurants share one.
- One partner logs time in UTC. Three areas have evening traffic.

## Validation

We hid 20% of the training orders from every fitting step and predicted them the same way as the test file. RMSE was 4.42 minutes, against 18.43 for always guessing the average. Without features from a rider's later orders it was 4.45. The river line, the traffic areas, the rules above and the model settings were found earlier using all training orders, so these scores may be slightly optimistic.

## Reproduction

1. Open the Colab notebook on a GPU runtime. Upload `train.csv`, `test.csv` and the `riders_*.npz` files from the repository.
2. Choose Runtime → Run all.
3. The notebook writes `submission.csv`.

The rider files are written by the notebook itself and can be rebuilt from the two CSV files with `RECOMPUTE_RIDERS = True`. Seeds and the versions of LightGBM and CatBoost are fixed. No external data was used.
