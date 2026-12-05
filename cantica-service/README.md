# homr-rs note maps

Generate a PDF note map with the pinned [homr-rs] implementation. The adapter
rasterizes each PDF page, runs recognition, and converts the recognized pitches
and original image positions into Cantica's normalized note coordinates.
Page indices are zero-based and include pages with no recognized staff.

## Deploy separately on a VPS

Copy this whole directory to the VPS, or place it in your homr-rs fork as
`cantica-service/`. It builds against the homr-rs revision pinned in
`Cargo.toml`. If the fork should also supply the engine code, change that
dependency to `homr-rs = { path = ".." }` and regenerate `Cargo.lock`
before building from the fork.

Install Node.js 22+, PM2, Rust 1.98+, and Poppler (`poppler-utils` on Ubuntu).
Extract the full segnet 308, encoder 509, and decoder 509 files from the
[homr model checkpoints]. Place them in `models/` and set their paths in `.env`.

1. Deploy the updated Cantica Cloudflare Worker through your normal Worker
   deployment process. Set the Worker values below in **Settings → Variables
   and Secrets**. Use a fresh, random shared secret for this process.

   | Worker setting | Value |
   | --- | --- |
   | `HOMR_SERVICE_TOKEN` | Shared secret. Use the same value in the VPS `.env`. |
   | `HOMR_ORG_ID` | Choir ID whose `organizations/<id>/music/` PDFs should be scanned. |
   | `HOMR_SCAN_LEGACY` | Optional. Set to `true` for a VPS authorized to process the entire shared `music/` prefix, including scores uploaded through the existing library upload path. Legacy keys do not encode a choir ID. |

2. On the VPS, from the copied directory, create `.env` and set the Worker URL,
   shared secret, and local model paths.

   ```sh
   cp .env.example .env
   chmod 600 .env
   cargo build --release --locked
   pm2 start ecosystem.config.cjs --only cantica-homr
   pm2 logs cantica-homr
   ```

   Once the process is healthy, run `pm2 save` if your VPS uses PM2 startup
   restoration. On config changes, use `pm2 restart cantica-homr`.

The process uses outbound HTTPS and requires no VPS listening port.
It scans for missing or outdated maps, processes one PDF at a time, and
publishes results to the existing Worker. Failed PDFs are retried with backoff.
PDFs over 50 MiB are skipped. The service writes only homr-rs maps, and
the Worker rejects results for PDFs that changed during processing.

## Generate and publish a score manually

Install Rust 1.98 or later and Poppler (`pdftoppm`). Use the original
[homr model checkpoints] supported by the pinned engine. Extract the full
segnet 308, encoder 509, and decoder 509 archives before running the adapter.

From this directory, generate a map for the same PDF version stored in Cantica:

```sh
cargo run --locked --release -- score.pdf segnet.onnx encoder.onnx decoder.onnx > score.homr.json
```

Use a Worker URL that includes homr note-map support, the active organization
ID, and a Firebase ID token for a user with score write permission. Use the
score's actual storage path, replacing its final `.pdf` with `-homr`.

```sh
curl --fail-with-body -X PUT \
  -H "Authorization: Bearer $FIREBASE_ID_TOKEN" \
  -H "X-Org-Id: $ORG_ID" \
  -H "Content-Type: application/json" \
  --data-binary @score.homr.json \
  "$WORKER_URL/notemap/organizations/$ORG_ID/music/$SCORE_ID/score-homr"
```

In **Global Users**, a super admin can set **OMR engine access** to
**Let user choose**. The user can then switch engines from the PDF viewer
header. Choices apply to the open score. When a score has no homr-rs map,
the viewer reports that the map is unavailable. The VPS service produces
a new map when the source PDF changes.

## Export MusicXML with lyrics

The PDF must have selectable text, and Poppler's `pdftotext` must be installed.
Run the adapter with an explicit export directory:

```sh
cargo run --locked --release -- score.pdf segnet.onnx encoder.onnx decoder.onnx \
  --lyrics-dir ./musicxml > score.notemap.json
```

This writes one `page-N.musicxml` file per recognized page. Syllables from the
PDF text layer are matched by position to a nearby note. Ambiguous placements
are skipped. Scanned PDFs without a text layer produce MusicXML without lyrics.
Review the export for verse alignment and syllables sung across several notes.

The optional export takes place after note-map generation for each page.
PM2 uses the standard command without the export flag. Both commands keep
the same note-map JSON on stdout, and lyric extraction or file-write failures
are reported separately on stderr.

Inference runs on the machine hosting the executable. This directory and its upstream dependency are
licensed under AGPL-3.0-only.

[homr-rs]: https://github.com/pzfreo/homr-rs/tree/5a781a1b77e9a767c1769209b5141fdf3a493630
[homr model checkpoints]: https://github.com/liebharc/homr/releases/tag/onnx_checkpoints
