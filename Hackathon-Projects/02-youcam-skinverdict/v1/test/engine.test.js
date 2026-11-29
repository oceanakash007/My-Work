// Quick sanity tests for the decision engine: `npm test`
const assert = require("assert");
const E = require("../public/engine.js");
global.window = {};
require("../public/products.js");
const P = Object.fromEntries(window.SAMPLE_PRODUCTS.map((p) => [p.name, p.ingredients]));

// Oily, acne-prone, slightly red skin (same as the demo fixture).
const oily = { acne: 58, wrinkle: 84, redness: 63, dark_circle_v2: 71, pore: 61, texture: 69, age_spot: 77, moisture: 66, eye_bag: 80, oiliness: 55, radiance: 72, firmness: 88 };

let r = E.evaluateProduct(oily, P["2% BHA Clarifying Toner"]);
console.log("BHA toner  ->", r.verdict, "|", r.headline, "| cautions:", r.cautions.map((c) => c.name));
assert.ok(["good", "caution"].includes(r.verdict));
assert.ok(r.targets.includes("acne") && r.targets.includes("oiliness"));

r = E.evaluateProduct(oily, P["Rich Coconut Night Balm"]);
console.log("Coconut    ->", r.verdict, "|", r.headline);
assert.strictEqual(r.verdict, "skip");

r = E.evaluateProduct(oily, P["Caffeine Eye Gel"]);
console.log("Eye gel    ->", r.verdict, "|", r.headline);
// (eye gel contains niacinamide, so it can legitimately match oily skin)

// Dry, sensitive skin.
const dry = { ...oily, acne: 85, oiliness: 88, pore: 80, redness: 55, moisture: 50 };
r = E.evaluateProduct(dry, P["Barrier Repair Cream"]);
console.log("Barrier    ->", r.verdict, "|", r.headline);
assert.strictEqual(r.verdict, "good");
r = E.evaluateProduct(dry, P["Glow Vitamin C Serum"]);
console.log("Vit C dry  ->", r.verdict, "|", r.headline, "|", r.cautions.map((c) => c.why));
// (eye gel contains niacinamide, so it can legitimately match oily skin)

console.log("Shopping   ->", JSON.stringify(E.shoppingList(oily).map((s) => [s.label, s.lookFor])));

// Progress
const base = { scores: oily };
let p = E.evaluateProgress(base, { scores: { ...oily, acne: 66, pore: 65, oiliness: 60 } }, ["acne", "pore", "oiliness"], 30);
console.log("Progress+  ->", p.verdict, p.detail);
assert.strictEqual(p.verdict, "keep");
p = E.evaluateProgress(base, { scores: { ...oily, acne: 59 } }, ["acne"], 10);
assert.strictEqual(p.verdict, "wait");
p = E.evaluateProgress(base, { scores: { ...oily, redness: 52 } }, ["acne"], 20);
assert.strictEqual(p.verdict, "stop");
p = E.evaluateProgress(base, { scores: { ...oily } }, ["acne"], 45);
assert.strictEqual(p.verdict, "switch");
console.log("All engine tests passed.");
