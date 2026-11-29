require("dotenv").config();
const path = require("path");
const express = require("express");
const { startSkinAnalysis, checkSkinAnalysis, YouCamError } = require("./lib/youcam");
const { normalize } = require("./lib/normalize");
const demo = require("./fixtures/demo-result.json");

const app = express();
app.set("trust proxy", true);
app.use(express.json({ limit: "12mb" }));
app.use(express.static(path.join(__dirname, "public")));

const PER_IP_LIMIT = Number(process.env.SCAN_LIMIT_PER_IP || 10);
const DAILY_LIMIT = Number(process.env.SCAN_LIMIT_PER_DAY || 40);
const LIVE = Boolean(process.env.YOUCAM_API_KEY);

// Protects the free API units: per-visitor and global daily caps (in memory, reset daily).
let day = new Date().toISOString().slice(0, 10);
let total = 0;
const perIp = new Map();
function allowScan(ip) {
  const today = new Date().toISOString().slice(0, 10);
  if (today !== day) {
    day = today;
    total = 0;
    perIp.clear();
  }
  const n = perIp.get(ip) || 0;
  if (n >= PER_IP_LIMIT || total >= DAILY_LIMIT) return false;
  perIp.set(ip, n + 1);
  total += 1;
  return true;
}

const FRIENDLY = {
  error_src_face_too_small: "Your face is too small in the photo. Move closer so your face fills most of the frame.",
  error_src_face_out_of_bound: "Part of your face is outside the photo. Center your whole face: forehead, cheeks and chin.",
  error_lighting_dark: "The lighting is too dark. Face a window or a bright light and try again.",
  error_below_min_image_size: "The photo is too small. Use a photo at least 480px on its short side.",
  error_exceed_max_image_size: "The photo is too large. Try a smaller photo.",
  error_no_face: "We couldn't find a face. Use a front-facing selfie with eyes open and mouth closed.",
};

function sendError(res, err) {
  const status = err instanceof YouCamError ? err.status : 500;
  const message = (err.code && FRIENDLY[err.code]) || err.message || "Something went wrong.";
  if (err.raw) console.error("[youcam]", JSON.stringify(err.raw).slice(0, 800));
  else console.error(err);
  res.status(status).json({ error: message, code: err.code || null });
}

app.get("/api/config", (_req, res) => {
  res.json({ live: LIVE, perIpLimit: PER_IP_LIMIT });
});

// 1) Upload the selfie to YouCam and start a Skin Analysis task.
app.post("/api/scan", async (req, res) => {
  try {
    if (!LIVE) return res.json({ taskId: "demo" });
    const m = /^data:(image\/(?:jpeg|png));base64,(.+)$/.exec(req.body?.image || "");
    if (!m) return res.status(400).json({ error: "Send a JPG or PNG image." });
    const buffer = Buffer.from(m[2], "base64");
    if (buffer.length > 10 * 1024 * 1024) return res.status(400).json({ error: "Image must be under 10 MB." });
    if (!allowScan(req.ip)) {
      return res.status(429).json({ error: "Daily scan limit reached for this demo. Try the sample scan instead." });
    }
    const taskId = await startSkinAnalysis(buffer, m[1]);
    res.json({ taskId });
  } catch (err) {
    sendError(res, err);
  }
});

// 2) Poll the task. The browser calls this every ~2s until it's done.
app.get("/api/scan/:taskId", async (req, res) => {
  try {
    if (req.params.taskId === "demo") return res.json({ status: "success", result: normalize(demo), sample: true });
    const r = await checkSkinAnalysis(req.params.taskId);
    if (r.status !== "success") return res.json({ status: "running" });
    const result = normalize(r.raw);
    if (!Object.keys(result.scores).length) {
      console.error("[youcam] success but no scores:", JSON.stringify(r.raw).slice(0, 1500));
      return res.status(502).json({ error: "The analysis finished but returned no scores. Check server logs." });
    }
    res.json({ status: "success", result });
  } catch (err) {
    sendError(res, err);
  }
});

// Sample result so anyone can explore the app without spending API units.
app.get("/api/demo", (req, res) => {
  const result = normalize(demo);
  if (req.query.followup) {
    // A plausible 4-week follow-up for showing the "Is it working?" flow.
    const bump = { acne: 8, pore: 5, oiliness: 7, redness: 2, texture: 3 };
    for (const [k, v] of Object.entries(bump)) if (result.scores[k] !== undefined) result.scores[k] += v;
    const vals = Object.values(result.scores);
    result.overall = Math.round(vals.reduce((a, b) => a + b, 0) / vals.length);
  }
  res.json({ status: "success", result, sample: true });
});

const PORT = process.env.PORT || 3000;
if (require.main === module) {
  app.listen(PORT, () => console.log(`SkinVerdict on http://localhost:${PORT} (${LIVE ? "LIVE YouCam API" : "demo mode: no YOUCAM_API_KEY"})`));
}
module.exports = app;
