# Same Opponents, Different Shapes

Code and data for the IF2123 Linear Algebra and Geometry paper
**"Same Opponents, Different Shapes, and the Hidden Geometry Behind Real Madrid's Transformation from Arbeloa to Mourinho Using Homography, Eigenvalue Decomposition, and Delaunay Triangulation"**
by Sulthan Dhiyazka Suwandi (13525124), Institut Teknologi Bandung, 2026.

Real Madrid met Barcelona (away), Real Sociedad (home) and Real Betis (away) under both Álvaro Arbeloa and José Mourinho in 2026. This repository measures how the team's shape differed in those six La Liga matches using only linear algebra and geometry.

![Average positions, Delaunay triangulation and covariance ellipse of the six matches](figures/fig_shapes.png)

## Main results

| Measure | Arbeloa | Mourinho | Note |
| --- | --- | --- | --- |
| Team width per 15-minute window | 44.4 ± 5.2 m | 48.8 ± 3.8 m | Welch p = 0.009 |
| Width at equal possession (OLS) | | +4.35 m | SE 1.48 m, p = 0.006 |
| Largest Delaunay triangle | 165.6–233.5 m² | 155.9–198.8 m² | smaller in all three pairs |
| Defensive convex hull | 1014 / 1487 / 1137 m² | 841 / 1145 / 686 m² | 17–40% smaller in all three pairs |

The sample is three pairs of matches, so the results describe these matches rather than prove a general rule. See Section V-J of the paper for the limitations.

## What the code does

| Step | Linear algebra | Function |
| --- | --- | --- |
| Provider coordinates (0–100) to metres on a 105 × 68 m pitch | Homography by the normalized Direct Linear Transform, solved with SVD | `fit_homography`, `apply_homography` |
| Spread and direction of the team | Covariance matrix, eigenvalues from the characteristic polynomial, eigenvectors | `covariance`, `eig2x2_symmetric` |
| Coverage and gaps between players | Delaunay triangulation (Bowyer–Watson) with orientation and in-circle determinants, triangle areas from determinants | `bowyer_watson`, `triangle_area`, `shoelace_hull_area` |
| How well the shape holds together | Eigenvalues of the weighted graph Laplacian (algebraic connectivity, Fiedler vector) | `laplacian_info` in `analysis.py` |
| Coach effect at equal possession | Least squares through the normal equations and QR | section 5c of `analysis.py` |

All routines are written by hand in `src/geomtactics.py` and checked against NumPy and SciPy in `tests/`.

## Repository layout

```
.
├── src/
│   ├── geomtactics.py        # homography, covariance + eigen, Delaunay, shape metrics
│   └── analysis.py           # runs every experiment in the paper, writes results/ and figures/
├── tests/
│   └── test_geomtactics.py   # 56 checks against known answers, NumPy and SciPy
├── scripts/
│   └── whoscored_extract.js  # browser-console script that produced data/raw/m_*.txt
├── data/raw/
│   ├── m_<opponent>_<coach>.txt  # per-player, per-15-minute average event locations
│   ├── team_stats.csv            # passes and defensive actions per match
│   └── game_state.csv            # goal minutes and Madrid's pass share per window
├── results/                  # JSON output of analysis.py
├── figures/                  # PNG figures used in the paper
└── paper/                    # the paper as PDF
```

## How to run

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
python -m pytest tests -v      # 56 tests, under a second
python src/analysis.py         # a few seconds; prints a summary and rewrites results/ and figures/
```

The summary printed by `analysis.py` ends like this:

```
Window width: Arbeloa 44.4 +/- 5.2 m (n=17), Mourinho 48.8 +/- 3.8 m (n=18), Welch p = 0.009
OLS width ~ pass share + coach: coach effect 4.35 m (SE 1.48, p = 0.006), R^2 = 0.28
Defensive convex hull (m^2), Arbeloa -> Mourinho:
  bar:    1014 ->     841  (-17%)
  rso:    1487 ->    1145  (-23%)
  bet:    1137 ->     686  (-40%)
```

## Data

| File | Match | Coach | WhoScored ID |
| --- | --- | --- | --- |
| `m_bar_arb.txt` | Barcelona 2–0 Real Madrid, 10 May 2026 | Arbeloa | 1914198 |
| `m_bar_mou.txt` | Barcelona 1–2 Real Madrid, 25 Oct 2026 | Mourinho | 1993934 |
| `m_rso_arb.txt` | Real Madrid 4–1 Real Sociedad, 14 Feb 2026 | Arbeloa | 1914100 |
| `m_rso_mou.txt` | Real Madrid 4–1 Real Sociedad, 26 Aug 2026 | Mourinho | 1993904 |
| `m_bet_arb.txt` | Real Betis 1–1 Real Madrid, 24 Apr 2026 | Arbeloa | 1914193 |
| `m_bet_mou.txt` | Real Betis 1–0 Real Madrid, 4 Sep 2026 | Mourinho | 1993928 |

Each player line is `id|name|position|starter|sub_in|sub_out|cells`, and each cell is `<window><phase>:<events>,<mean x>,<mean y>` with window 0–5 (15 minutes each) and phase `P` (on-ball) or `D` (defensive). The first line of each file (`META|...`) records the date, teams, score, side, WhoScored ID, coach and opponent.

To add a match, open its WhoScored match centre page, paste `scripts/whoscored_extract.js` into the browser console, save the output as a new `data/raw/m_<key>.txt`, add a `META` line in the same format, and add the key to `MATCHES` in `src/analysis.py`.

The files contain aggregates derived from Opta event data published on [WhoScored](https://www.whoscored.com). They are shared for educational, non-commercial use only. This project is not affiliated with WhoScored, Opta (Stats Perform), or any club.

## Citation

```
S. D. Suwandi, "Same Opponents, Different Shapes, and the Hidden Geometry Behind Real Madrid's
Transformation from Arbeloa to Mourinho Using Homography, Eigenvalue Decomposition, and Delaunay
Triangulation," IF2123 Linear Algebra and Geometry paper, Institut Teknologi Bandung, 2026.
```

## License

The code (`src/`, `tests/`, `scripts/`) is released under the MIT License. See `LICENSE`. The data in `data/raw/` is not covered by this license.
