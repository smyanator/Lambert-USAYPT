# Standing Waves Figure Captions & Colour Key

All six figures are generated directly from the original Excel workbooks in `raw_data/standing_waves/` via `code/make_sw_*.py` using the exact same `/pro-figures` (`pubstyle.py`, `"poster"` mode, `180 × 130 mm`, 300 dpi PNG + TrueType PDF, CVD-verified Okabe-Ito palette + secondary marker channel) style as the Friction On a Roll figure set. Cleaned CSVs for each plot are saved in `data/standing_waves/`.

## Colour & Marker Key (CVD-Verified Okabe-Ito)

| Hex | Colour | Marker | SW1 (Sets) | SW2 (Linear Mass Density) | SW3 (Harmonics) | SW4 (Guitar Strings) |
|---|---|---|---|---|---|---|
| `#0072B2` | Blue | ○ | Set 1 | $\mu = 0.778\text{ g/m}$ | $n = 2$ | 1st (E4) |
| `#E69F00` | Orange | □ | Set 2 | $\mu = 0.697\text{ g/m}$ | $n = 3$ | 2nd (B3) |
| `#000000` | Black | ✚ | — | $\mu = 0.647\text{ g/m}$ | — | 3rd (G3) |
| `#009E73` | Bluish green | △ | Set 3 | $\mu = 0.295\text{ g/m}$ | $n = 4$ | 4th (D3) |
| `#CC79A7` | Reddish purple | ◇ | — | $\mu = 0.151\text{ g/m}$ | — | 5th (A2) |
| `#D55E00` | Vermilion | ▽ | — | $\mu = 0.028\text{ g/m}$ | — | 6th (E2) |

---

## Captions

**Figure SW1 (`sw1_mass_vs_base_freq.png` / `sw1_mass_vs_base_freq.pdf`). Hanging mass versus base frequency.**
Measured base frequency $f_0$ (Hz) versus hanging mass $m$ (g) across three data blocks (`Set 1`: $N = 12$; `Set 2`: $N = 17$; `Set 3`: $N = 5$; total $N = 34$) from `USAYPT Standing Waves - Tension vs Frequency Scaling Law .xlsx`. The dashed grey curve shows the nonlinear least-squares power-law fit $f_0 = (1.773 \pm 0.043)\,m^{0.478 \pm 0.006}$ ($R^2 = 0.9962$, $\text{RMSE} = 0.160\text{ Hz}$).

**Figure SW2 (`sw2_mass_density2_vs_base_freq.png` / `sw2_mass_density2_vs_base_freq.pdf`). Mass Density-2 ($\mu^{-1/2}$) versus base frequency.**
Base frequency $f_0$ (Hz) versus $\mu^{-1/2}$ ($\text{m}^{1/2}\,\text{kg}^{-1/2}$) across six strings (`D18:E79` of `USAYPT Standing Waves - Mass Density vs Frequency Scaling Law .xlsx`, $N = 62$ points). Open markers show individual harmonics; filled markers with error bars show string means ± 1 SD. The dashed grey line shows the linear fit $f_0 = (0.1231 \pm 0.0008)\,\mu^{-1/2} + (0.41 \pm 0.06)\text{ Hz}$ ($R^2 = 0.9972$, $\text{RMSE} = 0.249\text{ Hz}$, $p = 1.9\times 10^{-78}$).

**Figure SW3 (`sw3_inv_length_vs_freq.png` / `sw3_inv_length_vs_freq.pdf`). Inverse string length versus frequency.**
Measured standing-wave frequency $f$ (Hz) versus inverse string length $1/L$ ($\text{m}^{-1}$) for harmonics $n = 2, 3, 4$ ($N = 13$ lengths per harmonic; total $N = 39$, from `USAYPT Standing Waves - Length vs Frequency Scaling Law .xlsx`). Dashed lines show per-harmonic linear fits: $n = 2$: $f = 44.69(1/L) - 1.27\text{ Hz}$ ($R^2 = 0.9915$); $n = 3$: $f = 63.68(1/L) + 0.17\text{ Hz}$ ($R^2 = 0.9945$); $n = 4$: $f = 86.58(1/L) - 1.03\text{ Hz}$ ($R^2 = 0.9957$).

**Figure SW4 (`sw4_guitar_pct_dev.png` / `sw4_guitar_pct_dev.pdf`). Guitar fretting percent deviation across all 6 strings.**
Fret-to-fret percent deviation (`% Dev.`, column U of `Guitar Data` in `USAYPT Data Standing Waves.xlsx`) across Frets `1`–`12` for all six guitar strings (`1st E4` through `6th E2`; $N = 72$ points). The dashed grey line marks `0%` deviation; pooled mean = `+0.090%`, SD = `1.358%` ($t = 0.561$, $p = 0.577$).

**Figure SW5 (`sw5_fret_vs_pct_dev_base.png` / `sw5_fret_vs_pct_dev_base.pdf`). Fret number versus `% Dev. f. Base` (all 6 strings).**
Pooled scatter of `% Dev. f. Base` versus fret number (`A151:B222` of `Guitar Data`, $N = 72$ points). Open blue circles show individual string-fret measurements; dark-grey diamonds with error bars show per-fret means ± 1 SD (`n = 6` strings per fret). Linear slope vs. fret = `+0.044 ± 0.046 %/fret` ($R^2 = 0.013$, $p = 0.346$).

**Figure SW6 (`sw6_length_vs_range_base_freq.png` / `sw6_length_vs_range_base_freq.pdf`). Range in base frequency versus string length.**
Range in base frequency $\Delta f_0$ (Hz) across harmonics $n = 2\text{–}4$ versus string length $L$ (`S2:T14` of `Length vs Frequency` in `USAYPT Data Standing Waves.xlsx`, $N = 13$ lengths from `1.20` to `1.80 m`). The dashed grey line shows the mean range (`0.28 Hz`, SD = `0.16 Hz`; linear trend vs. $L$: $p = 0.797$).
