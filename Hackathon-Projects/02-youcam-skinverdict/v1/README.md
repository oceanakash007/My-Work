# SkinVerdict: *Should I buy this, and is it working?*

**SkinVerdict turns a 10-second selfie into a product decision.** It uses the **YouCam AI Skin Analysis API** to score 12 skin concerns. It then checks any product's ingredient list against *your* scores and gives a verdict: **Good match / Use with caution / Skip**. After you buy, it compares follow-up scans to tell you whether the product is actually working: **Keep it / Give it time / Switch / Stop**.

Built for the YouCam API Skin AI & eCommerce VTO Hackathon (Skin AI track).

## The problem

People don't think about their skin in the abstract. They think about it at three moments:

1. **Before a purchase:** "Will this serum actually help *my* skin, or is it hype?"
2. **After a breakout:** "What should I even look for?"
3. **In front of the mirror, 3 weeks in:** "Is this working, or am I wasting money?"

Today, shoppers answer these with generic "for oily skin" labels, influencer reviews and guesswork. That leads to wasted spend, returns, and irritation from products that clash with their skin.

## What it does

| Moment | Feature | How |
|---|---|---|
| Know your skin | **Scan** | Selfie (camera with face guide, or upload) → YouCam AI Skin Analysis → 12 concern scores, skin score, skin age, and per-concern detection masks drawn over your face |
| Before buying | **Skin shopping list** | Your 3 lowest scores → which actives to look for and which ingredients to avoid |
| Before buying | **Should I buy it?** | Paste any ingredient list → the engine matches actives to *your* weak concerns, flags clashes (fragrance on reactive skin, pore-cloggers on acne-prone skin, strong acids on low hydration), notes actives listed too late to matter, and says what the product **won't** fix |
| After buying | **Is it working?** | Start tracking from your baseline scan → rescan later → compares only the product's target concerns, ignores ±3-point photo noise, checks for irritation (redness/acne drops), and accounts for how long actives normally take to work |

Privacy: photos are never stored. Only scores are saved, in the browser's localStorage. The API key stays on the server.

## YouCam API used

**AI Skin Analysis (v2.0, SD)**, called from `lib/youcam.js`:

1. `POST /s2s/v2.0/file/skin-analysis` to get a `file_id` and a pre-signed upload URL
2. `PUT` the image bytes to that URL
3. `POST /s2s/v2.0/task/skin-analysis` with `src_file_id` and 12 `dst_actions`: `acne, wrinkle, redness, dark_circle_v2, pore, texture, age_spot, moisture, eye_bag, oiliness, radiance, firmness`
4. `GET /s2s/v2.0/task/skin-analysis/{task_id}`: the browser polls through our server until `task_status: success`
5. `lib/normalize.js` maps `ui_score` and `mask_urls` per concern, plus the overall score and skin age

Each scan costs 14 units (9–12 concerns, SD). The server limits scans per visitor and per day so the demo can't drain the key.

## Project structure

```
skinverdict/
├── server.js              Express server: static site + 3 API routes
├── lib/
│   ├── youcam.js          YouCam Skin Analysis client (upload → task → poll)
│   └── normalize.js       Raw YouCam JSON → { scores, masks, overall, skinAge }
├── public/                The web app (no build step)
│   ├── index.html         3 views: Scan · Should I buy it? · Is it working?
│   ├── styles.css
│   ├── app.js             Camera/upload, polling, rendering, localStorage
│   ├── engine.js          Decision engine: ingredient matching, verdicts, progress
│   └── products.js        Sample (unbranded) products with realistic ingredient lists
├── fixtures/demo-result.json   Sample result for "Try a sample scan" / no-key demo mode
├── scripts/test-api.js    Check your key with one real scan from the command line
└── test/
    ├── engine.test.js     Engine unit tests (npm test)
    └── mock-youcam.js     Local fake YouCam server for testing without spending units
```

API routes: `POST /api/scan` (upload + start task) · `GET /api/scan/:taskId` (poll) · `GET /api/demo` (sample) · `GET /api/config`

## Run it locally

Requires Node.js 18+.

```bash
npm install
cp .env.example .env        # then paste your key into YOUCAM_API_KEY
npm start                   # http://localhost:3000
```

With no key, the app runs in **demo mode** (sample results), so anyone can try the full flow.

Check your key with one real scan (about 14 units):

```bash
node scripts/test-api.js path/to/selfie.jpg
```

Run the tests: `npm test`

### Troubleshooting

- **The terminal must say `✅ YouCam API key OK … Scans are LIVE.`** If it says `⚠️ No YOUCAM_API_KEY found`, the `.env` file is missing, misnamed (`.env.txt`), or the key line is empty. If it says `❌ YouCam rejected the API key`, copy the key again from the API console. The app shows a red banner when real scans are off, and it never shows sample data for your own photo.
- Every live result shows a green **✓ Live YouCam AI analysis** tag. Sample results show a yellow **Sample data** tag. The terminal also logs each scan's scores.
- **Phones:** browsers only allow the in-page camera (with the permission prompt) on **HTTPS** or localhost. On the deployed Render URL (HTTPS), **Take a selfie** asks for camera permission and opens the live camera with a face guide. On a plain `http://192.168.x.x:3000` address, it opens the phone's own front camera app instead. If you denied permission earlier, re-allow it from the 🔒 icon in the address bar.

## Deploy (Render, free)

1. Push this repo to GitHub.
2. On render.com: **New → Web Service →** pick the repo.
3. Build command `npm install` · Start command `npm start` · Instance type **Free**.
4. **Environment:** add `YOUCAM_API_KEY` (and optionally `SCAN_LIMIT_PER_IP`, `SCAN_LIMIT_PER_DAY`).
5. Deploy. You get an `https://….onrender.com` URL, and the camera needs HTTPS, which Render provides.

## Testing instructions for judges

- Open the live URL. Tap **Take a selfie** (or **Upload a photo**) for a live YouCam scan, or **Try a sample scan** to explore without a camera.
- Go to **Should I buy it?** → tap the sample products to see different verdicts, or paste any real ingredient list.
- Tap **I bought it: track if it works** → **Is it working?** Rescan for a real comparison, or tap **Demo: simulate 4 weeks later**, which adds a clearly labelled sample follow-up.

## Disclaimer

SkinVerdict gives cosmetic guidance based on widely used ingredient conventions. It is not medical advice.

## License

MIT
