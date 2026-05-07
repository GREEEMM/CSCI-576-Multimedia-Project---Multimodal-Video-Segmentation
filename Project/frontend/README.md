# Multimodal Video Content Map Player — Spring Boot

Browser-based player for `analyzer_v3` outputs. Wraps the Python pipeline in
a thin REST surface and serves a vanilla HTML/CSS/JS SPA (no React/Vue/bundler).

## Architecture

```
Browser ── HTTP ──▶ Spring Boot 3 (Java 17, embedded Tomcat, port 8080)
                       │
                       ├─ REST /api/{upload, process, jobs, segments, video, ...}
                       │
                       ├─ JobService     (in-memory FIFO queue, 1-thread executor,
                       │                  in-memory ConcurrentHashMap + Deque)
                       └─ AnalyzerRunner (subprocess + stdout stage parser)
                            │
                            ▼
                          .venv/bin/python -m analyzer_v3.run <video_id>
                            (cwd = Project/, captures stdout for stage progress)
```

### Lifecycle of an upload

1. User clicks **Upload Video** → multipart POST to `/api/upload`
2. File saved to `<base>/videos/<id>.mp4` + `.meta.json` sidecar (original
   filename). `<base>` = the jar's parent dir, except when the jar lives
   in a `target/` dir (mvn build output) we step up one level so videos
   survive `mvn clean`. Override via `BASE_DIR` env var. **No analyzer
   triggered**, video is immediately playable.
3. User clicks **Process Videos** → POST `/api/process` scans `<base>/videos/`,
   skips entries with existing `<base>/segments/<id>.json`, queues the rest
4. Single-thread executor spawns
   `python -m analyzer_v3.run <id> --video-path <abs> --segments-out <abs>`
   so the analyzer reads from `<base>/videos/<id>.mp4` and mirrors its
   `segments.json` to `<base>/segments/<id>.json`. Stdout parsed for stage
   progress (`[silence_black]`, `[ads]`, `[content]`, …) → polled via
   `/api/jobs`. The analyzer ALSO writes its own canonical copies under
   `Project/analyzer_v3/output/<id>/` (and the flat `_all_segments/` mirror)
   for the maintainer's CLI workflow; the frontend doesn't read those.
5. On exit, worker checks `<base>/segments/<id>.json` exists and writes
   `<base>/segments/<id>.processing.json` (`{startedAt, finishedAt, processingMs}`)
   so "processed in M:SS" survives a server restart.

### JSON-attached flow (no analyzer needed)

Upload mp4 + matching `.json` (filename basename match, e.g. `test_001.mp4` ↔
`test_001.json`) → JSON handler calls `PUT /api/segments/<id>` to persist GT
to the analyzer's segments path → "Process Videos" sees it exists and skips.
If the JSON has a `processingMs` field, the "processed in M:SS" badge appears
too (Java side parses + writes `.processing.json` sidecar).

**Batch JSON upload supported**: select N JSONs in the file picker → handler
persists each in turn (matching by basename), refreshes the catalog so all
"· raw" suffixes drop, and shows a one-line summary toast. The displayed
video doesn't auto-switch in batch mode (that would be jarring with N
swaps); use the dropdown to navigate.

Pre-baked demo JSONs live in `Project Material/demo_segments/test_NNN.json`
— each is the analyzer's `segments.json` output, embedded with the real
`processingMs` from when it was generated.

### CC subtitles activate mid-processing

The CC button enables as soon as Whisper writes its transcript (~10s into
the analyzer pipeline), not when the full run completes. `pollJobs` queries
`/api/transcript/{id}` independently of `/api/segments/{id}` so the badge
flips early.

## Build

```bash
cd Project/frontend
mvn -DskipTests package
java -jar target/player-1.0.3.jar
# open http://localhost:8080
```

For dev:

```bash
mvn spring-boot:run
```

## Configuration

`src/main/resources/application.yml` — paths are jar-relative by default,
no env vars needed for the demo flow. Overrides:

| env var       | default                                                                 |
|---------------|-------------------------------------------------------------------------|
| `BASE_DIR`    | jar's parent dir (or one level up if it's `target/`)                    |
| `VIDEOS_DIR`  | `<base>/videos`                                                         |
| `SEGMENTS_DIR`| `<base>/segments`                                                       |
| `PROJECT_ROOT`| `..` (relative to JVM cwd; only matters when running the analyzer)      |
| `PYTHON_BIN`  | auto: `<project-root>/.venv/bin/python` (mac/linux), `Scripts/python.exe` (win) |

`server.port` is `8080` — change in `application.yml` or pass `--server.port=N`.

`videos-search-dirs` extends `/api/video/{id}` lookup beyond `<base>/videos/`
(maintainer-only fallback to `Project Material/videos_with_ads/` for the
course's `test_NNN.mp4`). `gt-search-dirs` is read by the analyzer's eval
phase only — frontend uploads have no GT and the analyzer skips eval
gracefully when none is found, so demo users don't need this dir to exist.

## REST API

| Method | Path                              | Purpose                                              |
|--------|-----------------------------------|------------------------------------------------------|
| POST   | `/api/upload`                     | multipart upload of N mp4s; mints `upload_NNNNN` ids |
| GET    | `/api/uploads`                    | list of all uploads (incl. `hasSegments`, `processingMs` from sidecar) |
| DELETE | `/api/uploads/{id}`               | nuke video + meta + GT stub + output dirs + caches  |
| POST   | `/api/reset-all`                  | cancel-all + nuke every upload + reset counter       |
| POST   | `/api/process`                    | scan uploads, queue every entry without `segments.json` |
| GET    | `/api/jobs`                       | all jobs in arrival order                            |
| GET    | `/api/jobs/{id}`                  | full job DTO incl. stdout tail                       |
| GET    | `/api/jobs/done`                  | done jobs only                                       |
| DELETE | `/api/jobs/{id}`                  | dismiss an ERROR job                                 |
| POST   | `/api/jobs/clear-errors`          | dismiss all ERROR jobs                               |
| POST   | `/api/cancel-all`                 | kill RUNNING + dequeue QUEUED + clear errors         |
| POST   | `/api/demo`                       | re-run analyzer on `test_001`                        |
| GET    | `/api/segments/{videoId}`         | proxied `segments.json` from analyzer_v3 output      |
| PUT    | `/api/segments/{videoId}`         | persist user-uploaded JSON GT to analyzer's path (refuses 409 if RUNNING). If body contains a top-level `processingMs` (or `processing_ms`), also writes a matching `.processing.json` sidecar so the "processed in M:SS" badge appears for offline-prepared JSONs |
| GET    | `/api/verdicts/{videoId}`         | per-candidate VLM verdicts (`brand_hint`, `reason`, `is_ad`) — used by UI to show *why* a sponsorship was flagged |
| GET    | `/api/transcript/{videoId}`       | Whisper transcript for CC overlay                    |
| GET    | `/api/video/{videoId}`            | streams the .mp4 with HTTP Range support             |

`/api/video/{id}` honors `Range: bytes=START-END` and returns
`206 Partial Content` so HTML5 `<video>` can seek. Without this, Safari
won't load the file at all and Chrome can't scrub.

## Frontend functionality

- **Click on video**: play/pause; **double-click**: fullscreen toggle (the
  `.video-stage` container goes fullscreen so the CC overlay travels)
- **Custom timeline**: 6-color segment bar replaces native seekbar; click
  to seek; drag to scrub; **hover anywhere** to see a 160×90 thumbnail
  + segment name (YouTube-style, frame extracted via a hidden `<video>`)
- **Dropdown video selector** + **per-video ✕ delete** to the left of the
  filename
- **Volume**: speaker icon = mute toggle; slider sets level (auto-unmutes on drag)
- **CC button**: shows Whisper transcript as a centered overlay; disabled
  with tooltip if transcript not yet generated
- **Action buttons**: Play Content Only (skip non-content automatically) /
  Skip Non-Content (jump to next content block) / Previous & Next Segment
- **Right-side Segment Control Panel**: lists all segments grouped by type;
  current segment auto-expands and shows VLM verdict reason (for sponsorship)
  + top signal contributions
- **Status bar**: idle / processing / done / error states per job; spinner
  + elapsed time; queue dots; "processed in M:SS" badge per video
- **Timeline shimmer**: animated diagonal stripe sweeps left→right while
  the analyzer is running for the currently-loaded video
- **Idempotent rendering**: timeline / status badge / queue dots only
  rebuild DOM on actual state change so animations don't restart on every
  poll tick

## Don'ts

- Don't introduce a JS framework — vanilla `addEventListener` + `fetch` is
  intentional, keeps the static SPA self-contained
- Don't bypass the per-videoId guard on `PUT /api/segments` — racing a
  user's JSON upload with a running analyzer write produces nondeterministic
  results
