# Recovering Missing Environmental Sensor Data

**A benchmark of univariate imputation methods under realistic sensor failure patterns**

MSc Data Science dissertation project, University of Wolverhampton (2026) · Python · pandas · NumPy · scikit-learn · SciPy · matplotlib

Weather stations lose data all the time: radio packets drop, batteries die, loggers freeze. Linear interpolation is the default way to fill those gaps, because it is fast and needs no training. But a straight line cannot follow the curved daily temperature cycle across a multi-hour outage.

This project builds a reproducible benchmark to find out **when that simple default stops being good enough**, and what to use instead.

![A 6-hour outage over the daily peak: linear interpolation misses the true temperature by 3.6 °C](docs/figures/linear_interpolation_problem.png)

## Key findings

- **Ridge lag regression was the most accurate method overall.** In spring and summer it cut RMSE by **13–27%** against linear interpolation. The gain was statistically significant at 15% missingness and above (Wilcoxon signed-rank test, Holm-adjusted p < 0.05).
- **Linear interpolation lost its edge on gaps of about 4 hours** on average. The real threshold depends on where the gap falls in the day. Ridge was better even on 1–3 hour gaps spanning the night-time minimum, while linear stayed as good or better on the steadily rising and falling parts of the day.
- **Knowing the time of day mattered more than memory alone.** A plain AR(12) model was never significantly better than linear interpolation. Ridge, which adds time-of-day features, was.
- **Using both sides of a gap was the biggest single factor.** The forward-only AR(12) was significantly worse than linear interpolation in every season and at every missing rate.
- **The benefit of modelling rises with the daily temperature range** (Spearman ρ = 0.94 across six periods). In a 2013 winter cold spell the models drifted towards their training mean and did worse than linear interpolation. The final recommendation is therefore conditional, not a universal rule.

## Approach

**Data.** The public [Jena Climate dataset](https://www.bgc-jena.mpg.de/wetter/) from the Max Planck Institute for Biogeochemistry: 10-minute readings from 2009 to 2016. The data is audited for duplicates, sentinel error codes and real recording gaps, then resampled to hourly air temperature.

**Evaluation periods.** Three 21-day windows from 2015 (mid-winter, spring and summer). Each has 28 days of clean history to fit the models. The whole experiment is replicated on the same dates in 2013.

**Failure simulator.** This removes exactly 5%, 15%, 30% or 50% of each window. It blends isolated dropouts (random packet loss) with 4–6 hour burst outages (battery or logger failures). Each condition is repeated over 30 random failure patterns, giving 360 patterns and 2,160 imputations for 2015. Every method is scored on exactly the same patterns, which makes paired statistical tests valid.

![The four severity tiers of simulated failures on the summer window](docs/figures/failure_patterns.png)

**Methods compared**

| Method | Type | Uses data after the gap |
|---|---|---|
| LOCF (last observation carried forward) | Naive baseline | No |
| Seasonal naive (same hour yesterday) | Naive baseline | No |
| Linear interpolation | Standard default | Yes |
| AR(12) | Autoregressive model, 12 hourly lags | Yes (run in both directions) |
| AR(12) forward-only | Ablation | No |
| Ridge lag regression | 12 lags + same hour yesterday + time-of-day terms, cross-validated L2 penalty | Yes (run in both directions) |

**Evaluation.** RMSE and MAE are calculated only on the hidden values. Paired Wilcoxon signed-rank tests compare each method with linear interpolation, with Holm correction for multiple comparisons. The analysis also breaks errors down by gap length, gap position and daily temperature range, and checks how well each method reconstructs daily maximum and minimum temperatures.

## Results

Error as missing data increases. Ridge (green) pulls away from the other methods in spring and summer, when the daily cycle is strong:

![Mean RMSE by missing rate for each season, with 95% confidence intervals](docs/figures/error_vs_missing_rate.png)

Error by gap length. Linear interpolation (blue) is hard to beat on short gaps but falls behind quickly on longer outages:

![RMSE by gap length for each season](docs/figures/error_by_gap_length.png)

Mean RMSE (°C) at 30% missing data, 2015:

| Season | Linear | AR(12) | Ridge lag |
|---|---|---|---|
| Winter | 0.446 | 0.442 | 0.424 |
| Spring | 1.163 | 1.100 | **0.973** |
| Summer | 0.990 | 1.020 | **0.865** |

A close-up of the reconstructions. Note how linear interpolation cuts straight across the night-time dip on 18 July:

![Reconstructions over four summer days at 30% missingness](docs/figures/reconstruction_example.png)

## Practical recommendation

- Use **linear interpolation** for short gaps on the rising or falling parts of the day, and when the daily temperature range is small (e.g. in winter).
- Use a **time-aware model such as ridge lag regression** for longer outages, for gaps covering the daily peak or minimum, and when the daily range is large.
- **Always fill gaps using data on both sides** when it is available.

Ridge is still fast: about 1 ms per imputation after a one-off 0.4 s fit.

## Run it yourself

```bash
git clone https://github.com/Oghenomaro/missing-sensor-data-imputation.git
cd missing-sensor-data-imputation
pip install -r requirements.txt
```

Download `jena_climate_2009_2016.csv` (or the `.zip`) from the [Max Planck Institute's weather page](https://www.bgc-jena.mpg.de/wetter/) or the [TensorFlow mirror](https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip). Put it next to the notebook, then run `imputation_benchmark.ipynb` from top to bottom.

All settings live in one configuration cell and every random pattern is seeded, so the results are exactly reproducible. The notebook runs its unit tests before the experiment and stops if any fail. Every table and figure is exported to `outputs/`. A full run takes a few minutes on a laptop.

## Repository structure

```
├── imputation_benchmark.ipynb   # complete pipeline: data audit → simulator → methods → tests → results
├── docs/figures/                # key figures used in this README
├── requirements.txt
└── LICENSE
```

## Author

**Oghenomaro Ese-Ejakpovi**, MSc Data Science, University of Wolverhampton

[LinkedIn](https://www.linkedin.com/in/oghenomaro-ese-ejakpovi-6816a82b0) · [GitHub](https://github.com/Oghenomaro) · oghenomaroejakpovi@gmail.com

Data: Jena Climate dataset, Max Planck Institute for Biogeochemistry, Jena, Germany. Code released under the MIT licence.
