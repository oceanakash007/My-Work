const path = require("path");
// Load .env from the project folder even if the server is started from another directory.
require("dotenv").config({ path: path.join(__dirname, ".env") });
const express = require("express");
const { startSkinAnalysis, checkSkinAnalysis, verifyKey, getKey, YouCamError } = require("./lib/youcam");
const { normalize } = require("./lib/normalize");
const demo = require("./fixtures/demo-result.json");

const app = express();
app.set("trust proxy", true);
app.use(express.json({ limit: "12mb" }));
app.use(express.static(path.join(__dirname, "public")));

const PER_IP_LIMIT = Number(process.env.SCAN_LIMIT_PER_IP || 10);
const DAILY_LIMIT = Number(process.env.SCAN_LIMIT_PER_DAY || 40);

// Key status: checked at startup (free call) and re-checked on demand.
let keyStatus = { ok: false, reason: getKey() ? "checking" : "missing" };
async function refreshKey() {
  keyStatus = await verifyKey();
  if (keyStatus.ok) console.log(`✅ YouCam API key OK (server: ${keyStatus.base}). Scans are LIVE.`);
  else if (keyStatus.reason === "missing") console.log("⚠️  No YOUCAM_API_KEY found. Put it in .env (local) or in Render > Environment. Only the sample scan will work.");
  else console.log("❌ YouCam rejected the API key:\n   " + (keyStatus.details || []).join("\n   "));
  return keyStatus;
}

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
const scansLeft = (ip) => Math.max(0, Math.min(PER_IP_LIMIT - (perIp.get(ip) || 0), DAILY_LIMIT - total));

const FRIENDLY = {
  error_src_face_too_small: "Your face is too small in the photo. Move closer so your face fills most of the frame.",
  error_src_face_out_of_bound: "Part of your face is outside the photo. Center your whole face: forehead, cheeks and chin.",
  error_lighting_dark: "The lighting is too dark. Face a window or a bright light and try again.",
  error_below_min_image_size: "The photo is too small. Use a photo at least 480px on its short side.",
  error_exceed_max_image_size: "The photo is too large. Try a smaller photo.",
  error_no_face: "We couldn't find a face. Use a front-facing selfie with eyes open and mouth closed.",
  error_face_not_found: "We couldn't find a face. Use a front-facing selfie with eyes open and mouth closed.",
};

function sendError(res, err) {
  const status = err instanceof YouCamError ? err.status : 500;
  let message = (err.code && FRIENDLY[err.code]) || err.message || "Something went wrong.";
  if (status === 401) message = "YouCam rejected the API key. Check YOUCAM_API_KEY on the server.";
  if (/insufficient|credit|unit/i.test(JSON.stringify(err.raw || ""))) message = "Your YouCam account seems to be out of units. Check the API console.";
  if (err.raw) console.error("[youcam]", JSON.stringify(err.raw).slice(0, 800));
  else console.error(err);
  res.status(status).json({ error: message, code: err.code || null });
}

app.get("/api/config", (req, res) => {
  res.json({ live: keyStatus.ok, keyStatus: keyStatus.reason || "ok", scansLeft: scansLeft(req.ip) });
});

// 1) Upload the selfie to YouCam and start a Skin Analysis task.
app.post("/api/scan", async (req, res) => {
  try {
    if (!keyStatus.ok) {
      await refreshKey(); // maybe the key was fixed since startup
      if (!keyStatus.ok) {
        return res.status(503).json({
          error:
            keyStatus.reason === "missing"
              ? "This server has no YouCam API key, so it can't analyze real photos. Add YOUCAM_API_KEY and restart (see README). Meanwhile, use the sample scan."
              : "YouCam rejected the server's API key. Check YOUCAM_API_KEY (copy it again from the API console) and restart.",
          code: "no_key",
        });
      }
    }
    const m = /^data:(image\/(?:jpeg|png));base64,(.+)$/.exec(req.body?.image || "");
    if (!m) return res.status(400).json({ error: "Send a JPG or PNG image." });
    const buffer = Buffer.from(m[2], "base64");
    if (buffer.length > 10 * 1024 * 1024) return res.status(400).json({ error: "Image must be under 10 MB." });
    if (!allowScan(req.ip)) {
      return res.status(429).json({ error: "Daily scan limit reached for this demo. Try the sample scan instead." });
    }
    const taskId = await startSkinAnalysis(buffer, m[1]);
    console.log(`[scan] task started ${taskId} (${Math.round(buffer.length / 1024)} KB)`);
    res.json({ taskId, scansLeft: scansLeft(req.ip) });
  } catch (err) {
    sendError(res, err);
  }
});

// 2) Poll the task. The browser calls this every ~2s until it's done.
app.get("/api/scan/:taskId", async (req, res) => {
  try {
    const r = await checkSkinAnalysis(req.params.taskId);
    if (r.status !== "success") return res.json({ status: "running" });
    const result = normalize(r.raw);
    if (!Object.keys(result.scores).length) {
      console.error("[youcam] success but no scores:", JSON.stringify(r.raw).slice(0, 1500));
      return res.status(502).json({ error: "The analysis finished but returned no scores. Check server logs." });
    }
    console.log(`[scan] ${req.params.taskId} done: overall ${result.overall}, ` + Object.entries(result.scores).map(([k, v]) => `${k}=${v}`).join(" "));
    res.json({ status: "success", result, live: true });
  } catch (err) {
    sendError(res, err);
  }
});

// Sample result so anyone can explore the app without a camera or API units.
app.get("/api/demo", (_req, res) => res.json({ status: "success", result: normalize(demo), sample: true }));

const PORT = process.env.PORT || 3000;
if (require.main === module) {
  app.listen(PORT, () => {
    console.log(`SkinVerdict running on http://localhost:${PORT}`);
    refreshKey();
  });
}
module.exports = app;
