# Report — 085 State of the Union topics

**Question.** Which themes rise and fall in presidential addresses?

**Answer.** Over 1945–2006, addresses moved away from economic management (labour, farm prices, production) and international affairs (trade, peace and the Middle East, energy programmes), and towards education and families and taxation. They also became more conversational in register. Eight of 20 stable NMF topics have trends that survive false-discovery-rate control with president-clustered standard errors.

- **How k was chosen.** k was set by reproducibility, not by fit. Stability was not monotone in k; at the chosen k=20, 14 topics were stable (cosine ≥ 0.9). The diffuse ceremonial topic was unstable (0.37) and should not be interpreted.
- **Party.** Party effects are mostly an artefact of address-level inference. With 11 presidents, only 2 topics differ after clustering, and these rest on a handful of Republican presidencies.
- **Caveats.**
  - The corpus mixes annual messages with other joint-session addresses.
  - Eleven clusters can make p-values anti-conservative.
  - Linear trends simplify the history: welfare reform, for example, is concentrated in the 1990s.

Full tables are in `reports/results.md`. The manuscript is `paper/main.pdf`.
