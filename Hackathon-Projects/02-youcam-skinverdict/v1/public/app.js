/* SkinVerdict front end: scan -> decide -> track. Vanilla JS, no build step. */
(() => {
  const E = window.SkinEngine;
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  // ---------- local storage (scores only, never photos) ----------
  const store = {
    get(k, d) {
      try { return JSON.parse(localStorage.getItem("sv_" + k)) ?? d; } catch { return d; }
    },
    set(k, v) {
      try { localStorage.setItem("sv_" + k, JSON.stringify(v)); } catch { /* storage unavailable */ }
    },
  };
  let scans = store.get("scans", []);
  let trials = store.get("trials", []);
  let current = scans[scans.length - 1] || null; // latest scan
  let photoURL = null; // this session's photo only
  let masks = {};
  let config = { live: false };

  const toast = (msg) => {
    const t = $("#toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => t.classList.remove("show"), 2600);
  };
  const daysBetween = (a, b) => Math.max(0, Math.round((new Date(b) - new Date(a)) / 86400000));
  const fmtDate = (d) => new Date(d).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });

  // ---------- navigation ----------
  function go(view) {
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + view));
    $$("#steps button").forEach((b) => b.classList.toggle("active", b.dataset.go === view));
    if (view === "decide") $(".needs-scan").hidden = !!current;
    if (view === "track") renderTrack();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-go]");
    if (b) go(b.dataset.go);
  });

  // ---------- image capture ----------
  let stream = null;
  // Phones: the live camera (with a permission prompt) only works on HTTPS or localhost.
  // On plain http (e.g. http://192.168.x.x:3000) we open the phone's own camera app instead,
  // via <input capture="user">, never the photo gallery.
  function openCamera() {
    const canLive = window.isSecureContext && navigator.mediaDevices && navigator.mediaDevices.getUserMedia;
    if (!canLive) {
      $("#file-cam").click(); // must run synchronously inside the tap
      return;
    }
    startLiveCamera();
  }
  async function startLiveCamera() {
    $("#scan-error").hidden = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1920 }, height: { ideal: 1440 } },
        audio: false,
      });
      const v = $("#video");
      v.srcObject = stream;
      v.setAttribute("playsinline", "");
      await v.play();
      $("#camera-box").classList.add("live");
      $("#camera-box").scrollIntoView({ behavior: "smooth", block: "center" });
    } catch (e) {
      const denied = e && (e.name === "NotAllowedError" || e.name === "SecurityError");
      const msg = denied
        ? "Camera permission was blocked. Allow it from the 🔒 / ⓘ icon next to the address bar (Site settings → Camera → Allow), then tap Try again. Or use your phone's camera app."
        : "Couldn't start the camera on this device. Use your phone's camera app or upload a photo instead.";
      showError(msg, [
        { label: "Try again", primary: true, onClick: startLiveCamera },
        { label: "Use camera app", file: "file-cam" },
        { label: "Upload a photo", file: "file" },
      ]);
    }
  }
  function closeCamera() {
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
    $("#camera-box").classList.remove("live");
  }
  function snap() {
    const v = $("#video");
    // Crop the centre to a 3:4 portrait so the face fills the frame (YouCam wants face width > 60%).
    const vw = v.videoWidth, vh = v.videoHeight;
    let ch = vh, cw = Math.round((vh * 3) / 4);
    if (cw > vw) { cw = vw; ch = Math.round((vw * 4) / 3); }
    const sx = (vw - cw) / 2, sy = (vh - ch) / 2;
    const c = $("#canvas");
    c.width = cw; c.height = ch;
    const ctx = c.getContext("2d");
    ctx.translate(cw, 0); ctx.scale(-1, 1); // un-mirror for natural selfie
    ctx.drawImage(v, sx, sy, cw, ch, 0, 0, cw, ch);
    closeCamera();
    precheck(c.toDataURL("image/jpeg", 0.92));
  }
  function fromFile(file) {
    if (!file) return;
    const img = new Image();
    img.onload = () => {
      const max = 2048;
      const scale = Math.min(1, max / Math.max(img.width, img.height));
      const w = Math.round(img.width * scale), h = Math.round(img.height * scale);
      if (Math.min(w, h) < 480) return showError("That photo is too small. Use one at least 480px on its short side.");
      const c = $("#canvas");
      c.width = w; c.height = h;
      c.getContext("2d").drawImage(img, 0, 0, w, h);
      URL.revokeObjectURL(img.src);
      precheck(c.toDataURL("image/jpeg", 0.92));
    };
    img.onerror = () => showError("Couldn't read that image. Try a JPG or PNG.");
    img.src = URL.createObjectURL(file);
  }

  // ---------- scanning (YouCam AI Skin Analysis via our server) ----------
  const STAGES = ["Uploading securely to YouCam AI…", "Mapping your face…", "Scoring 12 skin concerns…", "Building your skin profile…"];
  function setLoading(on, title) {
    $("#loading").hidden = !on;
    $("#scan-error").hidden = true;
    $$("#scan-intro .btn").forEach((b) => (b.disabled = on));
    if (title) $("#loading-title").textContent = title;
  }
  function showError(msg, actions) {
    setLoading(false);
    const el = $("#scan-error");
    const acts = actions || [{ label: "Use a sample scan instead", onClick: () => runSample() }];
    el.innerHTML = `<b>Scan didn't work.</b> ${esc(msg)}<div class="actions"></div>`;
    const box = el.querySelector(".actions");
    acts.forEach((a) => {
      // File pickers must open from a direct tap, so those are <label for=…> elements.
      const b = document.createElement(a.file ? "label" : "button");
      b.className = "btn sm " + (a.primary ? "primary" : "ghost");
      b.textContent = a.label;
      if (a.file) b.htmlFor = a.file;
      else b.onclick = a.onClick;
      box.appendChild(b);
    });
    el.hidden = false;
    el.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  // Cheap pre-check before spending API units: average brightness of the photo.
  function brightness(dataURL) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        const c = document.createElement("canvas");
        c.width = 48; c.height = 64;
        const ctx = c.getContext("2d");
        ctx.drawImage(img, 0, 0, 48, 64);
        const d = ctx.getImageData(0, 0, 48, 64).data;
        let sum = 0;
        for (let i = 0; i < d.length; i += 4) sum += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
        resolve(sum / (d.length / 4));
      };
      img.onerror = () => resolve(128);
      img.src = dataURL;
    });
  }

  async function precheck(dataURL) {
    const lum = await brightness(dataURL);
    if (lum < 55) {
      photoURL = dataURL;
      return showError("This photo looks quite dark, and YouCam may reject it or score it unreliably. Face a window or a lamp for the most accurate result.", [
        { label: "Retake", primary: true, onClick: openCamera },
        { label: "Scan anyway", onClick: () => runScan(dataURL) },
      ]);
    }
    runScan(dataURL);
  }

  async function runScan(dataURL) {
    photoURL = dataURL;
    setLoading(true, "Analyzing your skin…");
    let stage = 0;
    $("#loading-sub").textContent = STAGES[0];
    const ticker = setInterval(() => ($("#loading-sub").textContent = STAGES[Math.min(++stage, STAGES.length - 1)]), 2500);
    try {
      const start = await fetch("/api/scan", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image: dataURL }) });
      const sj = await start.json();
      if (!start.ok) {
        clearInterval(ticker);
        if (sj.code === "no_key") return showError(sj.error, [{ label: "Use a sample scan instead", primary: true, onClick: () => runSample() }]);
        throw new Error(sj.error || "Upload failed.");
      }
      const t0 = Date.now();
      while (Date.now() - t0 < 120000) {
        await new Promise((r) => setTimeout(r, 2000));
        const res = await fetch("/api/scan/" + encodeURIComponent(sj.taskId));
        const j = await res.json();
        if (!res.ok) throw new Error(j.error || "Analysis failed.");
        if (j.status === "success") {
          clearInterval(ticker);
          return finishScan(j.result, !j.live);
        }
      }
      throw new Error("The analysis is taking too long. Please try again.");
    } catch (e) {
      clearInterval(ticker);
      showError(e.message);
    }
  }

  async function runSample(followup = false) {
    setLoading(true, followup ? "Loading sample follow-up scan…" : "Loading sample scan…");
    photoURL = null;
    const j = await (await fetch("/api/demo" + (followup ? "?followup=1" : ""))).json();
    await new Promise((r) => setTimeout(r, 700));
    finishScan(j.result, true);
  }

  function finishScan(result, sample) {
    setLoading(false);
    masks = result.masks || {};
    const scan = {
      id: "s" + Date.now(),
      date: new Date().toISOString(),
      scores: result.scores,
      overall: result.overall,
      skinAge: result.skinAge,
      sample,
    };
    scans.push(scan);
    store.set("scans", scans);
    current = scan;
    renderResults(scan, result.baseImage);
    // Auto-check any product being tracked.
    const active = trials.filter((t) => t.baselineScanId !== scan.id);
    if (active.length) toast(`Scan saved. Check "Is it working?" for ${active.length} tracked product${active.length > 1 ? "s" : ""}.`);
  }

  // ---------- results ----------
  function renderResults(scan, baseImage) {
    $("#results").hidden = false;
    $("#sample-tag").hidden = !scan.sample;
    $("#live-tag").hidden = !!scan.sample;
    $("#overall").textContent = scan.overall ?? "--";
    $("#ring").style.setProperty("--p", scan.overall ?? 0);
    const pri = E.priorities(scan.scores);
    const att = pri.filter((p) => p.band === "attention");
    $("#summary-title").textContent = att.length ? `Focus on ${att.slice(0, 2).map((p) => p.label.toLowerCase()).join(" & ")}` : "Your skin is in good balance";
    $("#summary-sub").textContent = [scan.skinAge ? `Estimated skin age ${scan.skinAge}.` : "", `${att.length} concern${att.length === 1 ? "" : "s"} need${att.length === 1 ? "s" : ""} attention, ${pri.filter((p) => p.band === "watch").length} to watch.`].join(" ");

    $("#bars").innerHTML = pri
      .map((p) => `<div class="bar"><span>${esc(p.label)}</span><div class="track"><div class="fill ${p.band}" style="width:${p.score}%"></div></div><span class="num">${p.score}</span></div>`)
      .join("");

    // Photo + YouCam detection masks
    const img = $("#photo-img"), mask = $("#photo-mask");
    const base = baseImage || photoURL;
    $(".photo-card").hidden = !base;
    if (base) img.src = base;
    mask.classList.remove("on");
    const keys = pri.map((p) => p.key).filter((k) => masks[k]);
    $("#mask-hint").textContent = keys.length ? "Tap a concern to see where YouCam detected it on your face." : "";
    $("#mask-chips").innerHTML = keys.map((k) => `<button class="chip" data-mask="${k}">${esc(E.CONCERNS[k].label)}</button>`).join("");
    $$("#mask-chips .chip").forEach((c) =>
      c.addEventListener("click", () => {
        const on = !c.classList.contains("on");
        $$("#mask-chips .chip").forEach((x) => x.classList.remove("on"));
        if (on) { c.classList.add("on"); mask.src = masks[c.dataset.mask]; mask.classList.add("on"); }
        else mask.classList.remove("on");
      })
    );

    // Shopping list
    const list = E.shoppingList(scan.scores);
    $("#shop").innerHTML = list.length
      ? list.map((s) => `<div class="shop-item"><h3>${esc(s.label)} <span>${s.score}</span></h3>
          <div class="lbl">Look for</div>${s.lookFor.map((x) => `<span class="pill yes">${esc(x)}</span>`).join("")}
          ${s.avoid.length ? `<div class="lbl">Avoid</div>${s.avoid.map((x) => `<span class="pill no">${esc(x)}</span>`).join("")}` : ""}
        </div>`).join("")
      : `<p class="muted">Nothing urgent. A gentle cleanser, moisturizer and daily SPF will keep you here.</p>`;
    $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // ---------- decide ----------
  let lastVerdict = null;
  $("#samples").innerHTML = window.SAMPLE_PRODUCTS.map((p, i) => `<button class="chip" data-sample="${i}">${esc(p.name)}</button>`).join("");
  $("#samples").addEventListener("click", (e) => {
    const c = e.target.closest("[data-sample]");
    if (!c) return;
    const p = window.SAMPLE_PRODUCTS[c.dataset.sample];
    $("#p-name").value = p.name;
    $("#p-ing").value = p.ingredients;
    $$("#samples .chip").forEach((x) => x.classList.toggle("on", x === c));
    check();
  });

  const BADGE = { good: "Good match: buy it", caution: "Use with caution", skip: "Skip it", neutral: "Optional" };
  function check() {
    if (!current) { go("scan"); return toast("Scan your skin first."); }
    const ing = $("#p-ing").value.trim();
    if (E.parseIngredients(ing).length < 3) return toast("Paste the full ingredient list (at least a few ingredients).");
    const name = $("#p-name").value.trim() || "This product";
    const r = E.evaluateProduct(current.scores, ing);
    lastVerdict = { name, ingredients: ing, ...r };
    const el = $("#verdict");
    el.className = "card verdict-card v-" + r.verdict;
    el.innerHTML = `
      <span class="verdict-badge">${BADGE[r.verdict]}</span>
      <h2>${esc(name)}</h2>
      <p>${esc(r.headline)}</p>
      <ul class="reasons">
        ${r.helps.map((h) => `<li class="plus">✓ <b>${esc(h.by.join(" + "))}</b> targets your <b>${esc(h.label.toLowerCase())}</b> (score ${h.score}).</li>`).join("")}
        ${r.cautions.map((c) => `<li class="minus">! <b>${esc(c.name)}</b>: ${esc(c.why)} (your ${esc(E.CONCERNS[c.concern].label.toLowerCase())}: ${c.score}).</li>`).join("")}
        ${r.missing.map((m) => `<li class="gap">– Won't help your <b>${esc(m.label.toLowerCase())}</b> (${m.score}). Look for ${esc(E.shoppingList({ [m.key]: m.score })[0]?.lookFor.slice(0, 2).join(" or ") || "a targeted active")}.</li>`).join("")}
      </ul>
      <p class="found">${r.found.length ? "Actives found: " + r.found.map((f) => `${esc(f.name)} (#${f.position}${f.late ? ", likely a small amount" : ""})`).join(", ") : "No recognised actives found."} · ${r.parsedCount} ingredients read.</p>
      <div class="actions">
        ${r.verdict !== "skip" && r.targets.length ? `<button class="btn primary" id="btn-track">I bought it: track if it works</button>` : ""}
        <button class="btn ghost" id="btn-clear-p">Check another</button>
      </div>`;
    el.hidden = false;
    $("#verdict-empty").hidden = true;
    $("#btn-track") && ($("#btn-track").onclick = startTrial);
    $("#btn-clear-p").onclick = () => { $("#p-name").value = ""; $("#p-ing").value = ""; $("#p-ing").focus(); };
    if (window.innerWidth < 820) el.scrollIntoView({ behavior: "smooth" });
  }
  $("#btn-check").addEventListener("click", check);

  function startTrial() {
    const v = lastVerdict;
    trials.push({ id: "t" + Date.now(), name: v.name, ingredients: v.ingredients, targets: v.targets, verdict: v.verdict, baselineScanId: current.id, startDate: current.date.slice(0, 10) });
    store.set("trials", trials);
    toast("Tracking started. Rescan in 2 to 4 weeks.");
    go("track");
  }

  // ---------- track ----------
  function renderTrack() {
    const el = $("#trials");
    if (!trials.length) {
      el.innerHTML = `<div class="trial"><p class="muted" style="margin:0">No products tracked yet. Get a verdict on a product, then tap <b>"I bought it: track if it works"</b>.</p></div>`;
    } else {
      el.innerHTML = trials.map((t) => {
        const base = scans.find((s) => s.id === t.baselineScanId);
        const later = scans.filter((s) => base && new Date(s.date) > new Date(base.date));
        const follow = later.find((s) => s.id === t.followupScanId) || later[later.length - 1];
        let body = `<p class="muted" style="margin:6px 0 0">Waiting for a follow-up scan. Rescan in the same spot and light, then come back here.</p>`;
        if (base && follow) {
          const days = daysBetween(t.startDate, follow.date.slice(0, 10));
          const p = E.evaluateProgress(base, follow, t.targets, days);
          body = `<div class="progress p-${p.verdict}"><h4>${esc(p.headline)}</h4><p style="margin:0 0 6px">${esc(p.detail)}</p>
            ${p.deltas.map((d) => {
              const cls = d.delta >= 3 ? "up" : d.delta <= -3 ? "down" : "flat";
              const lo = Math.min(d.before, d.after), hi = Math.max(d.before, d.after);
              return `<div class="delta-row"><span>${esc(d.label)}</span><div class="mini"><i style="left:${lo}%;width:${Math.max(1, hi - lo)}%;background:${cls === "down" ? "var(--attention)" : "var(--good)"}"></i></div><span class="${cls}">${d.before}→${d.after}</span></div>`;
            }).join("")}</div>`;
        }
        return `<div class="trial" data-trial="${t.id}">
          <div class="trial-head"><h3>${esc(t.name)}</h3><button class="btn sm ghost" data-del="${t.id}">Remove</button></div>
          <div class="trial-meta">
            <span>Targets: ${t.targets.map((k) => esc(E.CONCERNS[k].label)).join(", ")}</span>
            <label>Started <input type="date" value="${t.startDate}" data-start="${t.id}" /></label>
            ${later.length > 1 ? `<label>Compare with <select data-follow="${t.id}">${later.map((s) => `<option value="${s.id}" ${s.id === follow?.id ? "selected" : ""}>${fmtDate(s.date)}${s.sample ? " (sample)" : ""}</option>`).join("")}</select></label>` : ""}
          </div>
          ${body}
          <div class="actions"><button class="btn sm primary" data-go="scan">Rescan now</button>${base ? `<button class="btn sm ghost" data-demo-follow="${t.id}" title="For demos: backdates the start 28 days and adds a simulated follow-up scan, clearly marked as sample">Demo: simulate 4 weeks later</button>` : ""}</div>
        </div>`;
      }).join("");
    }

    el.querySelectorAll("[data-del]").forEach((b) => (b.onclick = () => { trials = trials.filter((t) => t.id !== b.dataset.del); store.set("trials", trials); renderTrack(); }));
    el.querySelectorAll("[data-start]").forEach((i) => (i.onchange = () => { const t = trials.find((x) => x.id === i.dataset.start); t.startDate = i.value; store.set("trials", trials); renderTrack(); }));
    el.querySelectorAll("[data-follow]").forEach((s) => (s.onchange = () => { const t = trials.find((x) => x.id === s.dataset.follow); t.followupScanId = s.value; store.set("trials", trials); renderTrack(); }));
    el.querySelectorAll("[data-demo-follow]").forEach((b) => (b.onclick = () => {
      // Demo helper: backdate this trial by 28 days and add a simulated follow-up (marked "sample")
      // built from the real baseline, with modest gains on the product's target concerns.
      const t = trials.find((x) => x.id === b.dataset.demoFollow);
      const base = scans.find((s) => s.id === t.baselineScanId);
      const d = new Date(); d.setDate(d.getDate() - 28);
      t.startDate = d.toISOString().slice(0, 10);
      const scores = { ...base.scores };
      t.targets.forEach((k, i) => { if (scores[k] !== undefined) scores[k] = Math.min(100, scores[k] + [8, 6, 5][i % 3]); });
      const vals = Object.values(scores);
      const s = { id: "s" + Date.now(), date: new Date().toISOString(), scores, overall: Math.round(vals.reduce((a, c) => a + c, 0) / vals.length), skinAge: base.skinAge, sample: true };
      scans.push(s);
      t.followupScanId = s.id;
      store.set("scans", scans); store.set("trials", trials);
      renderTrack();
      toast("Added a simulated follow-up scan (marked as sample).");
    }));

    $("#history").innerHTML = scans.length
      ? `<table class="hist"><tr><th>Date</th><th>Skin score</th><th>Lowest</th><th></th></tr>${scans.slice().reverse().map((s) => {
          const low = E.priorities(s.scores)[0];
          return `<tr><td>${fmtDate(s.date)}</td><td><b>${s.overall ?? "--"}</b></td><td>${low ? esc(low.label) + " " + low.score : ""}</td><td>${s.sample ? '<span class="tag">Sample</span>' : ""}</td></tr>`;
        }).join("")}</table>`
      : `<p class="muted">No scans yet.</p>`;
  }
  $("#btn-clear").addEventListener("click", () => {
    if (!window.confirm || window.confirm("Delete all scans and tracked products from this device?")) {
      scans = []; trials = []; current = null;
      store.set("scans", scans); store.set("trials", trials);
      $("#results").hidden = true;
      renderTrack();
      toast("All data cleared.");
    }
  });

  // ---------- wire up ----------
  $("#btn-camera").addEventListener("click", openCamera);
  $("#btn-snap").addEventListener("click", snap);
  $("#btn-cancel-cam").addEventListener("click", closeCamera);
  ["#file", "#file-cam"].forEach((id) => $(id).addEventListener("change", (e) => { fromFile(e.target.files[0]); e.target.value = ""; }));
  $("#btn-sample").addEventListener("click", () => runSample());
  $("#btn-rescan").addEventListener("click", () => { $("#results").hidden = true; window.scrollTo({ top: 0, behavior: "smooth" }); });

  fetch("/api/config").then((r) => r.json()).then((c) => {
    config = c;
    const banner = $("#key-banner");
    if (c.live) {
      $("#mode-note").textContent = "Live: every scan is analyzed by the YouCam AI Skin Analysis API.";
    } else {
      banner.className = "banner bad";
      banner.innerHTML = c.keyStatus === "missing"
        ? "<b>Real scans are off:</b> this server has no YouCam API key. Selfies and uploads won't be analyzed until <code>YOUCAM_API_KEY</code> is set. The sample scan still works."
        : "<b>Real scans are off:</b> YouCam rejected this server's API key. Check <code>YOUCAM_API_KEY</code> and restart the server.";
      banner.hidden = false;
      $("#mode-note").textContent = "";
    }
  }).catch(() => {});

  if (current) renderResults(current, null);
})();
