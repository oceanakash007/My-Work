// SkinVerdict decision engine. Pure functions, runs in the browser and in Node (tests).
// Input: YouCam Skin Analysis scores (0-100, higher = healthier).
// Not medical advice; it encodes widely used cosmetic-ingredient conventions.
(function (root) {
  const CONCERNS = {
    acne: { label: "Breakouts", short: "acne" },
    wrinkle: { label: "Fine lines", short: "fine lines" },
    redness: { label: "Redness", short: "redness" },
    dark_circle_v2: { label: "Dark circles", short: "dark circles" },
    pore: { label: "Visible pores", short: "pores" },
    texture: { label: "Texture", short: "texture" },
    age_spot: { label: "Dark spots", short: "dark spots" },
    moisture: { label: "Hydration", short: "hydration" },
    eye_bag: { label: "Eye puffiness", short: "eye bags" },
    oiliness: { label: "Oil balance", short: "oiliness" },
    radiance: { label: "Radiance", short: "dullness" },
    firmness: { label: "Firmness", short: "firmness" },
  };

  // Score bands (higher = healthier).
  const ATTENTION = 65; // below: needs attention
  const WATCH = 78; // below: worth watching

  function band(score) {
    if (score < ATTENTION) return "attention";
    if (score < WATCH) return "watch";
    return "good";
  }

  // Actives: which measured concerns they help (weight 1 = strong evidence/typical use, 0.5 = supporting).
  const ACTIVES = [
    { id: "bha", name: "Salicylic acid (BHA)", match: /salicylic acid|betaine salicylate|\bbha\b|willow bark/, helps: { acne: 1, pore: 1, oiliness: 0.5, texture: 0.5 }, strong: "exfoliant", note: "unclogs pores" },
    { id: "bpo", name: "Benzoyl peroxide", match: /benzoyl peroxide/, helps: { acne: 1 }, strong: "drying", note: "kills acne bacteria" },
    { id: "azelaic", name: "Azelaic acid", match: /azelaic acid|potassium azeloyl diglycinate/, helps: { acne: 1, redness: 1, age_spot: 0.5 }, note: "calms redness and breakouts" },
    { id: "niacinamide", name: "Niacinamide", match: /niacinamide|nicotinamide/, helps: { oiliness: 1, pore: 1, redness: 0.5, age_spot: 0.5, texture: 0.5 }, note: "balances oil, refines pores" },
    { id: "zinc", name: "Zinc", match: /zinc pca|zinc gluconate|zinc sulfate/, helps: { oiliness: 1, acne: 0.5 }, note: "controls sebum" },
    { id: "retinoid", name: "Retinoid", match: /retinol|retinal\b|retinaldehyde|retinyl|adapalene|hydroxypinacolone retinoate|tretinoin/, helps: { wrinkle: 1, texture: 1, age_spot: 0.5, acne: 0.5, pore: 0.5, firmness: 0.5 }, strong: "retinoid", note: "speeds cell turnover" },
    { id: "bakuchiol", name: "Bakuchiol", match: /bakuchiol/, helps: { wrinkle: 0.5, texture: 0.5 }, note: "gentle retinol alternative" },
    { id: "aha", name: "AHA (glycolic/lactic/mandelic)", match: /glycolic acid|lactic acid|mandelic acid|\baha\b|gluconolactone|lactobionic acid/, helps: { texture: 1, radiance: 1, age_spot: 0.5 }, strong: "exfoliant", note: "smooths and brightens" },
    { id: "vitc", name: "Vitamin C", match: /ascorbic acid|ascorbyl|ascorbate|3-o-ethyl ascorb/, helps: { age_spot: 1, radiance: 1, wrinkle: 0.5 }, note: "brightens and fades spots" },
    { id: "brightener", name: "Spot brighteners", match: /tranexamic acid|alpha-arbutin|arbutin|kojic acid|glycyrrhiza glabra|licorice/, helps: { age_spot: 1, radiance: 0.5 }, note: "fades pigmentation" },
    { id: "ha", name: "Hyaluronic acid", match: /hyaluronic acid|sodium hyaluronate|hydrolyzed hyaluronic/, helps: { moisture: 1 }, note: "binds water" },
    { id: "barrier", name: "Barrier lipids (ceramides/squalane)", match: /ceramide|squalane|phytosphingosine|cholesterol/, helps: { moisture: 1, redness: 0.5 }, note: "repairs the skin barrier" },
    { id: "humectant", name: "Humectants (urea/panthenol/glycerin)", match: /\burea\b|panthenol|glycerin|betaine\b/, helps: { moisture: 0.5 }, note: "adds hydration" },
    { id: "soothing", name: "Soothing botanicals", match: /centella asiatica|madecassoside|asiaticoside|allantoin|bisabolol|camellia sinensis|green tea|colloidal oatmeal|avena sativa/, helps: { redness: 1 }, note: "calms irritation" },
    { id: "peptides", name: "Peptides", match: /palmitoyl|peptide|acetyl hexapeptide|copper tripeptide|matrixyl/, helps: { wrinkle: 0.5, firmness: 1 }, note: "supports firmness" },
    { id: "caffeine", name: "Caffeine", match: /\bcaffeine\b/, helps: { eye_bag: 1, dark_circle_v2: 0.5 }, note: "de-puffs" },
    { id: "spf", name: "Sunscreen filters", match: /zinc oxide|titanium dioxide|avobenzone|octinoxate|homosalate|octocrylene|ethylhexyl methoxycinnamate|bis-ethylhexyloxyphenol|tinosorb|uvinul/, helps: { age_spot: 1, wrinkle: 0.5, redness: 0.5 }, note: "prevents new spots" },
  ];

  // Watch-outs: trigger only when the user's own scores show the related vulnerability.
  const WATCHOUTS = [
    { id: "fragrance", name: "Fragrance / essential oils", match: /\bparfum\b|\bfragrance\b|limonene|linalool|citral|geraniol|eugenol|citronellol|lavandula|lavender oil|mentha piperita|peppermint|citrus .*oil|bergamot/, risk: { redness: "fragrance is a common trigger for sensitive, reddened skin", moisture: "fragrance can further irritate a dehydrated barrier" } },
    { id: "alcohol", name: "Drying alcohol", match: /alcohol denat|sd alcohol|denatured alcohol|\bethanol\b|isopropyl alcohol/, risk: { moisture: "drying alcohol pulls water from already-dehydrated skin", redness: "drying alcohol can worsen redness" } },
    { id: "comedogenic", name: "Pore-clogging ingredients", match: /cocos nucifera|coconut oil|isopropyl myristate|isopropyl palmitate|theobroma cacao|cocoa butter|triticum vulgare germ oil|wheat germ oil|algae extract|laureth-4|myristyl myristate/, risk: { acne: "it is known to clog pores, and your breakout score is low", pore: "it can congest pores that already read as enlarged", oiliness: "a heavy, pore-clogging base on already oily skin" } },
  ];

  function parseIngredients(text) {
    return String(text || "")
      .toLowerCase()
      .replace(/ingredients?\s*:/g, "")
      .replace(/\([^)]*\)/g, (m) => m.replace(/,/g, " ")) // keep "(and)" groups intact
      .split(/,|\n|•|·|;/)
      .map((s) => s.trim())
      .filter(Boolean);
  }

  // Shared by the verdict and the shopping list: concerns ordered by need (lowest score first).
  function priorities(scores) {
    return Object.keys(scores)
      .filter((k) => CONCERNS[k])
      .map((k) => ({ key: k, score: scores[k], band: band(scores[k]), label: CONCERNS[k].label }))
      .sort((a, b) => a.score - b.score);
  }

  function need(score) {
    // 0 when healthy (>= WATCH), rising to 1 as the score drops.
    return Math.max(0, Math.min(1, (WATCH - score) / 40));
  }

  function evaluateProduct(scores, ingredientText) {
    const list = parseIngredients(ingredientText);
    const found = [];
    for (const a of ACTIVES) {
      const idx = list.findIndex((ing) => a.match.test(ing));
      if (idx === -1) continue;
      const late = idx >= 10; // past ~10th ingredient: probably a small amount
      found.push({ ...a, position: idx + 1, late, factor: late ? 0.5 : 1 });
    }

    const pri = priorities(scores);
    const top = pri.filter((p) => p.band !== "good").slice(0, 3);

    const helps = [];
    for (const p of top) {
      const hitters = found.filter((a) => a.helps[p.key]);
      if (!hitters.length) continue;
      const strength = Math.max(...hitters.map((a) => a.helps[p.key] * a.factor));
      helps.push({ concern: p.key, label: p.label, score: p.score, strength, by: hitters.map((a) => a.name) });
    }

    const cautions = [];
    for (const w of WATCHOUTS) {
      const idx = list.findIndex((ing) => w.match.test(ing));
      if (idx === -1) continue;
      for (const [concern, why] of Object.entries(w.risk)) {
        if (scores[concern] !== undefined && scores[concern] < WATCH) {
          cautions.push({ id: w.id, name: w.name, concern, score: scores[concern], why, severity: scores[concern] < ATTENTION ? 2 : 1 });
          break; // one reason per ingredient is enough
        }
      }
    }
    // Strong actives on reactive skin.
    const strongs = found.filter((a) => a.strong);
    const reactive = (scores.redness ?? 100) < ATTENTION || (scores.moisture ?? 100) < ATTENTION;
    if (strongs.length && reactive) {
      const which = (scores.redness ?? 100) < (scores.moisture ?? 100) ? "redness" : "moisture";
      cautions.push({
        id: "strong-on-reactive",
        name: strongs.map((s) => s.name).join(" + "),
        concern: which,
        score: scores[which],
        why: `strong actives can sting when ${which === "redness" ? "redness" : "hydration"} is already low. Start 2-3 nights a week and moisturize after`,
        severity: strongs.length > 1 ? 2 : 1,
      });
    }

    const benefit = helps.reduce((s, h) => s + h.strength * (1 + need(h.score)), 0);
    const risk = cautions.reduce((s, c) => s + c.severity, 0);

    let verdict, headline;
    if (!top.length) {
      verdict = "neutral";
      headline = "Your skin is in good shape. This is a nice-to-have, not a need.";
    } else if (benefit === 0) {
      verdict = "skip";
      headline = `It doesn't target your top concerns (${top.map((t) => t.label.toLowerCase()).join(", ")}).`;
    } else if (risk >= 3 || (risk >= 2 && benefit < 2)) {
      verdict = "skip";
      headline = "It might help, but the risks outweigh the benefits for your skin right now.";
    } else if (risk > 0 || benefit < 1.5) {
      verdict = "caution";
      headline = risk > 0 ? "It targets your skin's needs, but it comes with a catch." : "It helps a little: a partial match.";
    } else {
      verdict = "good";
      headline = `A strong match for your ${helps.map((h) => h.label.toLowerCase()).join(" and ")}.`;
    }

    const missing = top.filter((t) => !helps.find((h) => h.concern === t.key));
    return {
      verdict,
      headline,
      helps,
      cautions,
      found: found.map(({ id, name, position, late, note }) => ({ id, name, position, late, note })),
      missing,
      targets: helps.map((h) => h.concern),
      parsedCount: list.length,
    };
  }

  // "What should I look for?" A per-user shopping list from the scan alone.
  function shoppingList(scores) {
    const pri = priorities(scores).filter((p) => p.band !== "good").slice(0, 3);
    return pri.map((p) => {
      const actives = ACTIVES.filter((a) => a.helps[p.key] === 1).map((a) => a.name);
      const avoid = WATCHOUTS.filter((w) => w.risk[p.key]).map((w) => w.name);
      return { ...p, lookFor: actives.slice(0, 3), avoid };
    });
  }

  // "Is it working?" Compares a baseline scan with a follow-up scan on the product's target concerns.
  const NOISE = 3; // score changes within ±3 are treated as normal photo-to-photo variation
  function evaluateProgress(baseline, followup, targets, days) {
    const keys = targets && targets.length ? targets : Object.keys(followup.scores);
    const deltas = keys
      .filter((k) => baseline.scores[k] !== undefined && followup.scores[k] !== undefined)
      .map((k) => ({ key: k, label: CONCERNS[k]?.label || k, before: baseline.scores[k], after: followup.scores[k], delta: followup.scores[k] - baseline.scores[k] }));
    const avg = deltas.length ? deltas.reduce((s, d) => s + d.delta, 0) / deltas.length : 0;

    // Irritation check on sensitive markers, even if not targeted.
    const irritation = ["redness", "acne"]
      .filter((k) => baseline.scores[k] !== undefined && followup.scores[k] !== undefined)
      .map((k) => ({ key: k, label: CONCERNS[k].label, delta: followup.scores[k] - baseline.scores[k] }))
      .filter((d) => d.delta <= -8);

    let verdict, headline, detail;
    if (irritation.length) {
      verdict = "stop";
      headline = "Pause it: possible reaction";
      detail = `${irritation.map((i) => `${i.label} dropped ${Math.abs(i.delta)} pts`).join(", ")} since you started. Stop for a week and rescan. If it recovers, the product was the likely cause.`;
    } else if (avg >= NOISE) {
      verdict = "keep";
      headline = "It's working, so keep going";
      detail = `Your target concerns improved by an average of ${avg.toFixed(1)} pts in ${days} days.`;
    } else if (avg <= -NOISE) {
      verdict = "stop";
      headline = "Getting worse, so reconsider it";
      detail = `Your target concerns fell by ${Math.abs(avg).toFixed(1)} pts on average. Check that you're scanning in the same light, then consider switching.`;
    } else if (days < 28) {
      verdict = "wait";
      headline = "Too early to tell, so give it time";
      detail = `${days} day${days === 1 ? "" : "s"} in. Most actives need 4 to 8 weeks (retinoids 8 to 12) before skin visibly changes. Rescan around day 28.`;
    } else {
      verdict = "switch";
      headline = "Not doing much, so consider switching";
      detail = `After ${days} days your target concerns are flat (${avg >= 0 ? "+" : ""}${avg.toFixed(1)} pts). Your money may be better spent elsewhere.`;
    }
    return { verdict, headline, detail, deltas, avg, irritation };
  }

  const api = { CONCERNS, ACTIVES, WATCHOUTS, band, priorities, parseIngredients, evaluateProduct, shoppingList, evaluateProgress, ATTENTION, WATCH };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SkinEngine = api;
})(typeof window !== "undefined" ? window : globalThis);
