# Data provenance and simulation design

## What this project analyzes

The main analysis uses a newly generated, spend-only dataset from
`src/simulate.py`, with its complete settings in `config/simulation.json`.
It does not fit the supplied sample, execute siMMMulator, simulate sales,
or estimate advertising effectiveness. The question is whether a Bayesian
spending model can distinguish persistent budget changes from ordinary
variation and occasional reporting shocks.

The original topic covered five spending patterns. This project narrows the
statistical study to persistent step changes, including small changes and
series with no change. This allows explicit uncertainty about the size and
timing of changes, a comparison of observation models, and evaluation on
future days. The other pattern types remain motivation, not claimed outputs.

The budget scale, five market names, and six channel names are inspired by
the configuration in the user's supplied
`bayesian-marketing-pattern-detection-main` archive. The new generator code
and stochastic design are independent of its R simulator. Market sizes and
channel shares define convenient synthetic scales; they are not estimates
of any country's or advertiser's actual budget. The unit is an arbitrary
currency unit.

## Fixed design

There are 30 series: five markets (AT, CH, DE, FI, US) and six channels (TV,
Radio, Google Discovery, Facebook, Instagram, Google Search). Each series
has 28 calibration days and 180 analysis days.

| Split | Analysis day index | Dates, inclusive | Rows |
|---|---|---|---:|
| Calibration | -28 through -1 | 2026-01-01 through 2026-01-28 | 840 |
| Training | 0 through 139 | 2026-01-29 through 2026-06-17 | 4,200 |
| Future evaluation | 140 through 179 | 2026-06-18 through 2026-07-27 | 1,200 |
| Total | -28 through 179 | 2026-01-01 through 2026-07-27 | 6,240 |

The modeling scale is `log(spend/reference)`, where each series' reference
is its calibration-period median. That normalization belongs in the model
preparation, not in the generator. Future observations and event truth must
not enter the reference calculation.

For series j, channel c, and day t, the generating equation is

```text
log(spend[j,t] / base[j]) =
    weekly_sin[c] * sin(2*pi*t/7)
  + weekly_cos[c] * cos(2*pi*t/7)
  + 0.12*t/179
  + log(ratio[j]) * I(t >= tau[j])
  + sigma[c] * Normal(0,1)
  + Bernoulli(0.02) * Normal(0,0.8).
```

The two normal errors and the Bernoulli indicators are independent across
series and days. The weekly cycle's phase is anchored at analysis day zero.
The step term is zero for a null series. Positive and negative log shocks
are possible. Exponentiation makes all spend strictly positive. The common
trend changes its log level by 0.12 over the analysis horizon. Channel error
scales range from 0.10 to 0.22. The benchmark is deliberately simple enough
to inspect; it does not reproduce all dependencies in real marketing data.

The 30 assignments are shuffled once using the fixed seed:

| Group | Series | Multipliers |
|---|---:|---|
| Null | 12 | 1 |
| Small | 6 | Three at 1.1, three at 1/1.1 |
| Moderate | 6 | Three at 1.35, three at 1/1.35 |
| Large | 6 | Three at 1.8, three at 1/1.8 |

For each changed series, the first affected day is drawn uniformly from
analysis days 35 through 104, inclusive. The step then persists to the end
of the series. Thus all changes occur in training, and the future holdout
evaluates continuation of a spending regime already observed in training.
It does not measure advance prediction of a new, unseen budget change.
Calibration contains no steps, but retains ordinary noise and shocks.

The NumPy `SeedSequence` root is 20261128. Its three children control
assignment, change dates, and observation noise. The noise child has three
further children for ordinary errors, spike indicators, and spike
amplitudes. Assignments and change dates are therefore unchanged if noise
settings change. No realization was rejected or selected for a better
result.

## Observation and answer files

- `data/media.csv` contains only date, day, market, channel, series, spend,
  and split. It is the only observation input to the models.
- `data/truth.csv` contains all 30 series, their change indicator, first
  affected day, persistent multiplier, and magnitude group. Null onsets
  are blank. This file is for evaluation, not model construction or tuning.
- `data/injected_spikes.csv` records the 124 realized shocks: 20 in
  calibration, 84 in training, and 20 in future evaluation. It is an audit
  file, not a model input.
- `data/manifest.json` records row counts, the seed, CSV and configuration
  SHA-256 hashes, and NumPy/pandas versions.
- `data/audit.json` records the independent input checks and comparison
  with the supplied media file.

The generated data have no missing values, duplicate series-day keys, or
nonpositive spend. The four tests in `tests/test_simulate.py` verify split
boundaries and schema, reproducible CSV bytes and noise-independent truth,
the exact onset and persistence of noiseless steps, and reconstruction of
the shock effect from the audit file.

To regenerate observations and the manifest, run from the project root:

```bash
python -m src.simulate
python -m pytest -q tests/test_simulate.py
```

NumPy and pandas versions used for the distributed CSVs are recorded in the
manifest. Numeric bytes can differ across other versions; the archived
CSV files are the definitive data for the reported analysis.

## Audit of the supplied reference material

The user's second archive, `data-science-project-sellforte-main`, contains
a detector application, benchmark code, and a four-page Sellforte project
brief. It is related prior work, not the new analysis. Its reported detector
scores are not adopted as results here. Its full generated benchmark data
are absent from the archive.

The two archives have byte-identical `media.csv`, `sales.csv`, and
`true_roi.csv` files. They also share identical R generator code, Python
reformatter, and main simulation configuration. However, the Bayesian
archive removes the US Instagram delayed-launch event from its YAML and
ground-truth CSV without changing the observations. Its actual data still
contain 90 initial zero-spend days for that series. That omission makes
its answer key incomplete.

Both supplied media files contain 21,900 rows: 730 dates by five markets by
six channels, from 2024-01-01 through 2025-12-30. Their 654 zero-spend rows
are exactly explained by the inserted dark period (330), single-channel
period (150), holdout (42), pulse components (42), and omitted launch (90).
The clean exact-zero example offers little uncertainty about pauses.

The supplied sales table has 14,600 rows, formed by splitting 3,650
market-day totals into four synthetic customer/outlet combinations.
These are not independent repetitions of total daily sales. The
reformatter also synthesizes whichever of clicks or impressions the R
simulator did not generate; those measurements are not independent
confirmation of a real pause. Its `true_roi` is simulated attributed
revenue divided by spend, not an estimated marginal causal return.

The legacy truth files normally use an exclusive end date. The supplied
reformatter clamps an event ending at the dataset boundary to the final
observed date, which breaks that convention for such events. The new
benchmark uses an integer first-affected day and a persistent step, so
that legacy boundary ambiguity does not enter this analysis.

The new media SHA-256 is
`483b86544eb0cc5791ff51e01b790c3283b7851f3d2c8c40150d8a466bbab15c`.
The common supplied media SHA-256 is
`e6fe0339206b772a6e5286281c6cc2e8c2d176ba2d34cc0308d3b79066e38b98`.
The new observations have different dates, dimensions, values, and
generating mechanism; they do not reuse the earlier course dataset.

## Sources

1. User-supplied `bayesian-marketing-pattern-detection-main` archive:
   `synthetic_data_generator/config.yaml`, `events_config.yaml`,
   `generate_with_simmmulator.R`, `reformat.py`, `DETAILS.md`, and CSVs.
2. User-supplied `data-science-project-sellforte-main` archive:
   `group-4-sellforte.pdf`, corresponding generator files,
   `detection/README.md`, `team/pulse/README.md`, and
   `benchmark/BENCHMARK.md`.
3. Original simulator referenced by that prior work:
   <https://github.com/facebookexperimental/siMMMulator>.
4. BDA project requirements:
   <https://avehtari.github.io/BDA_course_Aalto/project.html>.
   This page's restriction on datasets used in other CS courses is an
   additional reason to keep the main benchmark separate from the
   supplied reference data.
