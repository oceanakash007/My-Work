# SkinVerdict: AI skin analysis and product-fit checker (YouCam hackathon)

**Topic:** Analyse a face photo with the YouCam skin-analysis API, then score how well skincare products and their ingredients fit that skin, as an installable web app.

Built for the YouCam (Perfect Corp) hackathon. The project went through five iterations, all kept here so you can see how it evolved. **`v4/` is the final version.**

| Version | Highlights |
|---|---|
| [`v0/`](v0/) | First working build: Node server, YouCam API client, rule engine, single-page UI |
| [`v1/`](v1/) | Refined API handling and UI |
| [`v2/`](v2/) | Installable PWA (manifest + service worker), HTTPS dev server, rate limiting, logging, product lookup, server tests |
| [`v3/`](v3/) | Ingredient scanner and expanded ingredient knowledge base |
| [`v4/`](v4/) **(final)** | OCR and barcode scanning, sync, shareable results, embeddable shop widget demo, calibration notes, rule export script |

## Run (final version)

```bash
cd v4
cp .env.example .env      # add your own YouCam API credentials
npm install
npm start                 # see v4/README.md for details
npm test
```

Each version folder has its own `README.md` and `SUBMISSION.md` (the hackathon write-up). Secrets (`.env`, TLS keys and certificates) are **not** in the repo. Use `.env.example`.
