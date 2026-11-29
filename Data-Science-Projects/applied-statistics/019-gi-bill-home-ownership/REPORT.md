# Report · 019 GI Bill mortgage subsidies and home ownership

## Question
Did veteran status (and mortgage-subsidy eligibility) raise home ownership, using
the Korean War service cutoff by quarter of birth?

## Data
214,144 men, 84 birth quarters (−54.5 to +28.5 relative to the cutoff). Census
year/age not in the extract.

## Results
- Veteran share ~50% → ~38% across the cutoff; local linear first stage −12.1 pp.
- Fuzzy RD (h = 12, triangular, clustered by quarter): +18.6 pp (4.7–32.6);
  with state FE and race +17.6 pp.
- Bandwidth: 15.9–18.6 pp for h ≥ 12; unstable below (first stage → −2.8 pp at h = 4).
- Quadratic: 48.6 (weak FS −5.0); donut: 12.5; white 20.6; nonwhite −8.8 (imprecise).
- Placebos: 2/7 significant, all |jump| ≤ 1.6 pp. Race balance and density fine.
- RKD: veteran slope change −1.80 pp/quarter; ownership slope change −0.05
  (−0.42 to 0.31) → implied effect 2.9 pp (≈ −17 to 23).

## Interpretation
RD says large, RKD says small. The gradual first stage and the steep age gradient
in ownership make the RD fragile; the extract alone cannot settle the effect.

## Limitations
No census year or age; combined WWII/Korea veteran status; coarse running variable.
