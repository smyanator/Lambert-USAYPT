# USAYPT 2027: Friction On a Roll, braking slip model

All data are the **reverse** runs at wheel radius **0.33 m**.

## Folders

- `code/`
  - `digitize_plots.py`: step 1. Turns the team's PNG plots (Drive folder `Radius=0.33`) into numbers. Writes `data/digitized_braking_points.csv` (per-run scatter points) and `data/aggregated_means.csv` (the dashed Mean line from each Aggregated plot).
  - `fit_slip_model.py`: step 2. Fits the model to every run, summarizes each condition and prints the statistical tests.
  - `make_figures.py`: step 3. Draws the six final graphs into `figures/`.
  - `braking_slip_model.py`: the same model run directly on raw PocketLab `front.csv` and `back.csv` files. Use it once raw data exists again; it is more accurate than digitizing.
- `data/`: the digitized points, the aggregated means, the per-run fits and the condition summary.
- `figures/`: three fitted graphs (`reverse_by_*`) and three aggregated-mean graphs (`aggregated_by_*`).

## The model

a(s) = A·(1 − e^(−B(s − s₀))) − C·(s − s₀)

This is the Burckhardt tire-friction curve plus a slip offset s₀.
- k₀ = A·B − C is the initial slip stiffness.
- s* = ln(A·B/C)/B is the slip at the peak.
- For rear-only braking, the tire's μ is a / (g·f_r − a·h/L). Here f_r is the rear wheel's share of the weight and h/L is the centre-of-mass height over the wheelbase. Both are **assumed** to be 0.6 and 1.0 until measured.

## Run it

```bash
pip install numpy pandas scipy matplotlib seaborn pillow opencv-python pytesseract
brew install tesseract                      # OCR engine for digitize_plots.py
cd code
python digitize_plots.py "/path/to/Radius=0.33"   # only if you re-digitize
python fit_slip_model.py
python make_figures.py
# with raw data instead:
python braking_slip_model.py front.csv back.csv --start 153 --end 223
```

`data/` already holds the digitized CSVs, so steps 2 and 3 run without re-digitizing.
