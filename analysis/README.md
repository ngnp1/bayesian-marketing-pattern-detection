# Python analysis

The code uses Python 3.12. Run the commands from this directory.

```bash
python -m pip install -r requirements.txt
python -m src.figures
python presentation/latex/make_figures.py
python -m pytest -q
```

The figure commands use the included data and evaluated results. They do not fit
models. Report figures are written to `figures/`, and the two slide figures go
to `presentation/latex/figures/`.

The following command fits all four models and regenerates the evaluation, figures, and report tables.

```bash
python run_analysis.py
```

This small bundle omits the posterior NetCDF files. The full project archive
includes them. With those files present, the same command reuses the saved fits.
Use `--refit` to replace existing fits or `--regenerate` to recreate the data.
New MCMC runs can differ slightly from the archived results.

## Files

| File | Purpose |
|---|---|
| `src/simulate.py` | Generates observations and separate truth records |
| `src/models.py` | Prepares the data and defines the models and priors |
| `src/fit.py` | Fits the models and records sampling diagnostics |
| `src/evaluate.py` | Computes predictive checks, forecasts, detection results, and prior sensitivity |
| `src/figures.py` | Draws the report graphs |
| `src/report_tables.py` | Writes the LaTeX tables and model listing |
| `presentation/latex/make_figures.py` | Draws the two slide graphs |
| `tests/` | Checks the likelihood, predictions, and data |

The analysis uses positive spending and at most one persistent step per series.
The data are synthetic, and the results do not estimate causal advertising effects.
See `docs/provenance.md` for attribution and the data audit.
