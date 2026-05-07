/* Multimodal Video Content Map Player — frontend logic (v2).
 *
 * Behavior contract (rev 2026-05-01):
 *   - "Upload Video" stores the file and IMMEDIATELY plays it. No analyzer
 *     run, no status badge change. Timeline stays grey until processed.
 *   - "Upload Metadata JSON" attaches segments to the currently loaded video
 *     if the JSON's video_id matches; otherwise stashes them as "pending"
 *     to be paired with the next matching upload, and renders standalone.
 *   - "Process Videos" (renamed from "Process Demo") POSTs /api/process which
 *     queues every uploaded mp4 that has no segments.json yet. Status badge
 *     starts ticking through stages then.
 *
 * Sections:
 *   §1  helpers (TYPE_LABEL, fmt)
 *   §2  state
 *   §3  rendering (timeline, list, stats, header, queue dots, status badge)
 *   §4  playback (real <video> element)
 *   §5  timeline drag/click + tooltip
 *   §6  segment-control actions (Play Content Only, Skip Non-Content, prev/next)
 *   §7  catalog: fetch uploads + jobs, build carousel list
 *   §8  wiring (buttons, file pickers, polling)
 *   §9  init
 */

// ────────────────────────────────────────────────────────────────
// §1  Helpers
// ────────────────────────────────────────────────────────────────

const TYPE_LABEL = {
  chapter: "Core Content",
  sponsorship: "Advertisement",
  intro: "Intro",
  outro: "Outro",
  silence_black: "Silence",
  repetition: "Repetition",
};

function displayName(seg, chapterIndex) {
  if (seg.type === "chapter") return `Chapter ${chapterIndex}`;
  return TYPE_LABEL[seg.type] || seg.type;
}
function displayDesc(seg) {
  if (seg.type === "sponsorship") {
    // Strip the "Ad: " prefix if present. Empty brand_hint case: title is
    // literally "Advertisement" — call this out so users don't think it's
    // a render bug. (Honest signal that the VLM flagged but didn't extract
    // a brand — these are often signal-reviewer rescues without strong VLM
    // text grounding, see the segment's "Note" below.)
    const stripped = (seg.title || "").replace(/^Ad:\s*/i, "").trim();
    if (!stripped || stripped.toLowerCase() === "advertisement") {
      return "(no brand identified — see VLM verdict for context)";
    }
    return stripped;
  }
  if (seg.type === "silence_black") return `Silent / black frame (${(seg.end-seg.start).toFixed(1)}s)`;
  if (seg.type === "repetition")    return `Repeated content from ${fmt(seg.ref_start || 0)}`;
  return seg.title || "";
}
function fmt(t) {
  if (!isFinite(t) || t < 0) t = 0;
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}
function fmtDur(t) {
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}
function escapeHtml(s) {
  return String(s == null ? "" : s)
    .replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}
/** Strip trailing extension (.mp4 / .mov / etc) so we can match a JSON's
 *  video_id against an uploaded file's original filename basename. */
function basenameNoExt(filename) {
  return (filename || "").replace(/\.[^/.]+$/, "");
}
/** True if catalog entry e matches the JSON's video_id by either videoId
 *  (analyzer-side ID like "test_001") or by the original filename basename
 *  (uploaded videos have videoId "upload_NNNNN" but filename "test_001.mp4"). */
function entryMatchesVideoId(e, videoId) {
  if (!e || !videoId) return false;
  return e.videoId === videoId || basenameNoExt(e.filename) === videoId;
}

// ────────────────────────────────────────────────────────────────
// §2  State
// ────────────────────────────────────────────────────────────────

const state = {
  /** Currently displayed video. Either an uploaded entry, a done-job entry,
   *  or a metadata-only standalone view. Shape:
   *    { videoId, filename, duration, segments[], hasFile, source } */
  video: null,
  /** Carousel = uploads ∪ done-jobs (deduped by videoId). Built in §7. */
  catalog: [],
  /** Index into catalog of currently loaded video; -1 when nothing. */
  videoIdx: -1,
  /** All jobs (queued/running/done). For status badge + queue dots. */
  allJobs: [],
  /** Pending metadata waiting for a matching video upload. Shape: {videoId, segments[], duration}. */
  pendingMetadata: null,
  /** Segment-control state. */
  currentSegIdx: 0,
  playContentOnly: false,
  /** CC toggle. Independent of whether transcript is loaded. */
  captionsOn: false,
};

let videoEl = null;
let pollHandle = null;

// ────────────────────────────────────────────────────────────────
// §3  Rendering
// ────────────────────────────────────────────────────────────────

function chapterIndexFor(idx) {
  if (!state.video || !state.video.segments) return 0;
  let n = 0;
  for (let i = 0; i <= idx; i++) {
    if (state.video.segments[i].type === "chapter") n++;
  }
  return n;
}

/**
 * Match a segment to its originating verdict by maximum time overlap.
 * Boundary refine may shift segment.start/end by a few seconds vs the
 * candidate, so exact equality won't work — we pick the verdict whose
 * candidate range overlaps the segment most.
 */
function findBestVerdict(seg, verdicts) {
  if (!Array.isArray(verdicts)) return null;
  let best = null, bestOverlap = 0;
  for (const v of verdicts) {
    const c = v.candidate;
    if (!c || typeof c.start !== "number" || typeof c.end !== "number") continue;
    const overlap = Math.max(0, Math.min(seg.end, c.end) - Math.max(seg.start, c.start));
    if (overlap > bestOverlap) { bestOverlap = overlap; best = v; }
  }
  return bestOverlap > 0 ? best : null;
}

// Fix #2 v2: idempotent timeline. The empty (`.seg-block-empty`) block is
// kept across renders so its CSS shimmer animation isn't restarted on every
// poll (2s rebuild was causing visible jitter). Segment blocks are still
// rebuilt when the segment list itself changes — keyed by a digest of the
// segments + duration.
let _lastTimelineKey = "";
function renderTimeline() {
  const track = document.getElementById("timelineTrack");
  if (!state.video) {
    track.querySelectorAll(".seg-block, .seg-block-empty").forEach(n => n.remove());
    _lastTimelineKey = "";
    return;
  }
  const dur = state.video.duration || 0;
  const segs = state.video.segments || [];
  const runningHere = state.allJobs.find(j => j.status === "running"
                                            && j.videoId === state.video.videoId);

  if (segs.length === 0) {
    // Empty state: ensure exactly one .seg-block-empty exists; just toggle
    // its .processing class (keyframe stays alive across polls).
    track.querySelectorAll(".seg-block").forEach(n => n.remove());
    let empty = track.querySelector(".seg-block-empty");
    if (!empty) {
      empty = document.createElement("div");
      empty.className = "seg-block-empty";
      track.appendChild(empty);
    }
    empty.classList.toggle("processing", !!runningHere);
    empty.title = runningHere
        ? `Processing… ${runningHere.stage || ""}`
        : "No segments yet — click \"Process Videos\" to analyze.";
    _lastTimelineKey = `empty:${!!runningHere}`;
    return;
  }
  // Real segments: rebuild only if segment list actually changed.
  const key = `${dur}|` + segs.map(s => `${s.type}:${s.start}:${s.end}`).join(",");
  if (key === _lastTimelineKey) return;
  _lastTimelineKey = key;
  track.querySelectorAll(".seg-block, .seg-block-empty").forEach(n => n.remove());
  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    const left = (s.start / dur) * 100;
    const width = ((s.end - s.start) / dur) * 100;
    const blk = document.createElement("div");
    blk.className = `seg-block t-${s.type}`;
    blk.style.left = left + "%";
    blk.style.width = width + "%";
    const name = displayName(s, chapterIndexFor(i));
    blk.title = `${name} — ${displayDesc(s)}\n${fmt(s.start)} – ${fmt(s.end)}  (${fmtDur(s.end-s.start)})`;
    blk.dataset.idx = i;
    track.appendChild(blk);
  }
}

function renderList() {
  const list = document.getElementById("segList");
  list.innerHTML = "";
  if (!state.video || !state.video.segments || state.video.segments.length === 0) {
    list.innerHTML = '<div class="empty">No segments yet. Click <b>Process Videos</b> to run analyzer, or upload a metadata JSON.</div>';
    return;
  }
  for (let i = 0; i < state.video.segments.length; i++) {
    const s = state.video.segments[i];
    const row = document.createElement("div");
    row.className = "seg-row";
    row.dataset.idx = i;
    row.onclick = () => {
      if (state.currentSegIdx === i) row.classList.remove("current");
      else jumpTo(i);
    };

    const name = displayName(s, chapterIndexFor(i));
    const desc = displayDesc(s);
    const showDesc = s.type !== "silence_black" && s.type !== "repetition";

    const head = document.createElement("div");
    head.className = "seg-row-head";
    head.innerHTML = `
      <span class="seg-dot dot-${s.type}"></span>
      <div class="seg-main">
        <div class="seg-name-row">
          <span class="seg-name">${escapeHtml(name)}</span>
        </div>
        ${showDesc ? `<span class="seg-desc">${escapeHtml(desc)}</span>` : ""}
      </div>
      <div class="seg-meta-r">
        <span class="seg-time">${fmt(s.start)}</span>
        <span class="seg-conf">${(((s.confidence ?? 0)*100).toFixed(0))}%</span>
      </div>`;

    const detail = document.createElement("div");
    detail.className = "seg-detail";
    let extra = "";
    if (s.type === "sponsorship" && s._orig_duration) {
      extra += `<div class="row"><div class="lbl">Pre-refine</div><div class="val">${s._orig_duration.toFixed(1)}s → refined to ${(s.end-s.start).toFixed(1)}s</div></div>`;
    }
    if (s.type === "repetition" && s.ref_start !== undefined) {
      extra += `<div class="row"><div class="lbl">Repeats from</div><div class="val">${fmt(s.ref_start)} – ${fmt(s.ref_end)}</div></div>
                <div class="extra-action" data-action="seek-ref" data-t="${s.ref_start}">→ Jump to source segment</div>`;
    }
    // For sponsorship, show the matching VLM verdict from verdicts.json —
    // explains "Advertisement" empty-brand cases (signal-reviewer kept the
    // segment after the VLM voted no_ad).
    if (s.type === "sponsorship" && state.video && state.video.verdicts) {
      const v = findBestVerdict(s, state.video.verdicts);
      if (v) {
        const isAd = v.is_ad;
        const conf = Math.round((v.ad_confidence || 0) * 100);
        const brand = v.brand_hint && v.brand_hint.trim() ? v.brand_hint : "(empty)";
        const reason = v.reason || "(no reason given)";
        const verdictBadge = isAd
            ? `<span style="color:#34d399;">✓ is_ad</span>`
            : `<span style="color:#f87171;">✗ NOT ad</span>`;
        extra += `<div class="row"><div class="lbl">VLM verdict</div><div class="val">${verdictBadge} <span style="color:#94a3b8;">(conf ${conf}%)</span></div></div>`;
        extra += `<div class="row"><div class="lbl">Brand hint</div><div class="val">${escapeHtml(brand)}</div></div>`;
        extra += `<div class="row"><div class="lbl">VLM reason</div><div class="val" style="font-style: italic; color: #cbd5e1;">${escapeHtml(reason)}</div></div>`;
        if (!isAd) {
          // Honest framing: VLM voted no_ad, but the signal reviewer's
          // unified score crossed threshold and kept it. We can't tell TP
          // vs FP from the frontend (no GT) — show the user the strongest
          // signal contributions so they can sanity-check.
          extra += `<div class="row"><div class="lbl">Note</div><div class="val" style="color:#fbbf24;">⚠ VLM voted "not ad", but the signal reviewer (unified score ≥ 4.7) kept it. Could be a true ad VLM missed, or a false positive. Check the signal contributions below to decide.</div></div>`;
          // Show the strongest signal contributions for debugging.
          const c = v.candidate || {};
          const contrib = c.contributions || {};
          const top = Object.entries(contrib)
              .sort((a,b) => b[1] - a[1]).slice(0, 4)
              .map(([k,v2]) => `${k}=${v2.toFixed(2)}`).join(", ");
          if (top) {
            extra += `<div class="row"><div class="lbl">Top signals</div><div class="val" style="color:#94a3b8;font-family:Menlo,monospace;font-size:11px;">${escapeHtml(top)}</div></div>`;
          }
        }
      }
    }
    detail.innerHTML = `
      <div class="row"><div class="lbl">Time</div><div class="val">${fmt(s.start)} – ${fmt(s.end)} (${fmtDur(s.end-s.start)})</div></div>
      <div class="row"><div class="lbl">Confidence</div><div class="val">${(((s.confidence ?? 0)*100).toFixed(0))}%</div></div>
      <div class="row"><div class="lbl">Category</div><div class="val">${s.category || "—"}</div></div>
      ${extra}`;

    detail.querySelectorAll('[data-action="seek-ref"]').forEach(el => {
      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        seekTo(parseFloat(el.dataset.t || "0"));
      });
    });

    row.appendChild(head);
    row.appendChild(detail);
    list.appendChild(row);
  }
}

function renderStats() {
  const els = ["stat-total","stat-core","stat-nc"].map(id => document.getElementById(id));
  if (!state.video || !state.video.segments || state.video.segments.length === 0) {
    els[0].textContent = state.video ? fmt(state.video.duration || 0) : "0:00";
    els[1].textContent = "0:00";
    els[2].textContent = "0:00";
    document.getElementById("breakdown").innerHTML = "<b>Non-content breakdown:</b> —";
    return;
  }
  let core = 0, nc = 0;
  const counts = { intro:0, outro:0, sponsorship:0, silence_black:0, repetition:0 };
  const durs   = { intro:0, outro:0, sponsorship:0, silence_black:0, repetition:0 };
  for (const s of state.video.segments) {
    const d = s.end - s.start;
    if (s.category === "core-content") core += d;
    else { nc += d; if (s.type in counts) { counts[s.type]++; durs[s.type] += d; } }
  }
  els[0].textContent = fmt(state.video.duration);
  els[1].textContent = fmt(core);
  els[2].textContent = fmt(nc);
  const bd = ["intro","outro","sponsorship","silence_black","repetition"]
    .map(t => `${counts[t]} ${TYPE_LABEL[t].toLowerCase()} ${counts[t] ? `(${Math.round(durs[t])}s)` : ""}`)
    .join(" · ");
  document.getElementById("breakdown").innerHTML = `<b>Non-content breakdown:</b> ${bd}`;
}

function renderHeader() {
  const v = state.video;
  const nameEl = document.getElementById("vid-name");
  const delBtn = document.getElementById("vidDelete");
  if (v) {
    nameEl.textContent = v.filename || `${v.videoId}.mp4`;
    if (delBtn) delBtn.style.display = v.hasFile ? "inline-flex" : "none";
  } else {
    nameEl.textContent = "—";
    if (delBtn) delBtn.style.display = "none";
  }
  renderVideoSelector();
  document.getElementById("vid-dur").textContent  = v ? fmt(v.duration || 0) : "0:00";
  document.getElementById("vid-segs").textContent = v && v.segments ? `${v.segments.length} segments` : "0 segments";
  document.getElementById("ctl-tot").textContent  = v ? fmt(v.duration || 0) : "0:00";
  document.getElementById("t-tot").textContent    = v ? fmt(v.duration || 0) : "0:00";

  // "processed in M:SS" — prefer in-memory Job (fresh runs), fall back to
  // catalog entry's processingMs (read from .processing.json sidecar — survives
  // server restart). So an upload processed yesterday still shows its time.
  const procEl = document.getElementById("vid-proctime");
  let pms = null;
  if (v) {
    const j = state.allJobs.find(x => x.videoId === v.videoId
                                       && x.status === "done"
                                       && x.processingMs != null);
    if (j) pms = j.processingMs;
    else {
      const e = state.catalog.find(x => x.videoId === v.videoId);
      if (e && e.processingMs) pms = e.processingMs;
    }
  }
  if (pms != null) {
    const sec = Math.round(pms / 1000);
    const mm = Math.floor(sec / 60), ss = sec % 60;
    procEl.textContent = mm > 0 ? `processed in ${mm}m ${ss}s` : `processed in ${ss}s`;
    procEl.style.display = "";
  } else {
    procEl.textContent = "";
    procEl.style.display = "none";
  }
}

/** Fix #6: populate the dropdown with the catalog. Only rebuilds when the
 *  catalog "shape" (videoIds) changes — selecting a different option doesn't
 *  trigger a rebuild, just updates the .value. */
let _lastSelectKey = "";
function renderVideoSelector() {
  const sel = document.getElementById("vidSelect");
  if (!sel) return;
  if (state.catalog.length === 0) {
    sel.innerHTML = '<option value="">(no videos)</option>';
    sel.disabled = true;
    _lastSelectKey = "";
    return;
  }
  sel.disabled = false;
  // Key includes hasSegments so the option text refreshes "… · raw" → "" when
  // a job completes for an entry already in the dropdown. Also includes
  // filename — without it, a poll race could cache the catalog with a
  // fallback "upload_NNNNN.mp4" name (mp4 visible on disk but meta.json
  // not yet written), and then a later poll's correct filename wouldn't
  // re-render the dropdown.
  const key = state.catalog.map(e => `${e.videoId}:${e.hasSegments?1:0}:${e.filename||""}`).join("|");
  if (key !== _lastSelectKey) {
    _lastSelectKey = key;
    sel.innerHTML = "";
    state.catalog.forEach((e, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `${i+1}. ${e.filename || e.videoId}${e.hasSegments ? "" : "  ·  raw"}`;
      sel.appendChild(opt);
    });
  }
  sel.value = String(Math.max(0, state.videoIdx));
}

// Fix #3: idempotent dot rendering. We only rebuild the DOM when the actual
// job-set "shape" changes (id+status+stage). Otherwise the .dot.running pulse
// keyframe restarts every 2s when poll fires → looks jittery. Cached key is
// compared on every call; a no-op early-returns leaving the running animation
// untouched.
let _lastDotsKey = "";
function renderQueueDots() {
  const dots = document.getElementById("queue-dots");
  const count = document.getElementById("queue-count");
  const jobs = state.allJobs;
  // Count text always updates (cheap, not animated).
  if (jobs.length === 0) {
    count.textContent = state.catalog.length > 0 ? `${state.videoIdx + 1} / ${state.catalog.length}` : "0 / 0";
  } else {
    const done = jobs.filter(j => j.status === "done").length;
    count.textContent = `${done} / ${jobs.length}`;
  }
  // Arrow enable always updates (also cheap, no animation).
  const enable = state.catalog.length >= 2
              || (state.catalog.length >= 1 && state.videoIdx < 0);
  document.getElementById("btnPrevVideo").disabled = !enable;
  document.getElementById("btnNextVideo").disabled = !enable;
  // Dots: rebuild only on actual change.
  const key = jobs.map(j => `${j.id}:${j.status}:${j.stage||""}`).join("|");
  if (key === _lastDotsKey) return;
  _lastDotsKey = key;
  dots.innerHTML = "";
  for (const j of jobs) {
    const d = document.createElement("span");
    d.className = "dot " + (j.status === "done" ? "done"
                            : j.status === "running" ? "running"
                            : j.status === "error" ? "error" : "queued");
    d.title = `${j.videoId} · ${j.status}${j.stage ? " · " + j.stage : ""}`;
    dots.appendChild(d);
  }
}

/** Status badge precedence (most → least urgent):
 *    1. running job (any)            → blue spinner
 *    2. error job (most recent)      → red, with dismiss "x"
 *    3. video loaded with segments   → green "Segmentation Ready"
 *    4. video loaded, no segments    → idle "Loaded — click Process"
 *    5. nothing                      → idle "No video loaded"
 *
 *  The "Dismiss" button hits DELETE /api/jobs/{id} so the user can clear a
 *  one-off failure without losing other queued/done jobs.
 */
// Fix #3: idempotent badge — only rebuild the DOM when the "kind" or job
// identity changes. The 1s elapsed ticker re-runs this at 1Hz; rebuilding
// .spinner each time made the rotation appear to skip. Cache the last shape
// and only mutate text nodes for elapsed updates.
let _lastBadgeKey = "";
function renderStatusBadge() {
  const b = document.getElementById("status");
  const running = state.allJobs.find(j => j.status === "running");
  const errors  = state.allJobs.filter(j => j.status === "error");
  const error   = errors.length === 0 ? null
              : errors.reduce((a, b2) => (b2.createdAt > a.createdAt ? b2 : a));

  // Decide kind + key (id of running/error job + state of video).
  let kind, key;
  if (running) {
    kind = "running";
    key = `running:${running.id}`;
  } else if (error) {
    kind = "error";
    key = `error:${error.id}`;
  } else if (state.video && state.video.segments && state.video.segments.length > 0) {
    kind = "ready";
    key = `ready:${state.video.videoId}`;
  } else if (state.video) {
    kind = "idle-loaded";
    key = `idle-loaded:${state.video.videoId}`;
  } else {
    kind = "idle-empty";
    key = "idle-empty";
  }

  if (key !== _lastBadgeKey) {
    _lastBadgeKey = key;
    if (kind === "running") {
      b.className = "status-badge running";
      b.innerHTML = `<span class="spinner"></span> <span class="badge-text"></span>`;
    } else if (kind === "error") {
      b.className = "status-badge error";
      b.innerHTML = `<span class="badge-text"></span><button class="badge-x" title="Dismiss">×</button>`;
      b.querySelector(".badge-x").addEventListener("click", (e) => {
        e.stopPropagation();
        dismissJob(error.id);
      });
    } else if (kind === "ready") {
      b.className = "status-badge ready";
      b.innerHTML = `<span class="badge-text"></span>`;
    } else if (kind === "idle-loaded") {
      b.className = "status-badge idle";
      b.innerHTML = `<span class="badge-text"></span>`;
    } else {
      b.className = "status-badge idle";
      b.innerHTML = `<span class="badge-text"></span>`;
    }
  }

  // Always update the text — cheap, doesn't touch the spinner.
  const text = b.querySelector(".badge-text");
  if (kind === "running") {
    // Round to whole seconds so the displayed value matches a wall clock
    // (Math.floor + drift was making 1-second gaps look like 2-second skips).
    let elapsedSec = null;
    if (running.startedAt)               elapsedSec = Math.round((Date.now()-running.startedAt)/1000);
    else if (running.processingMs != null) elapsedSec = Math.round(running.processingMs/1000);
    const elapsedStr = elapsedSec != null ? ` [${fmt(elapsedSec)}]` : "";
    text.textContent = `Processing ${running.videoId}: ${running.stage || "starting"}${elapsedStr}`;
  } else if (kind === "error") {
    text.textContent = `Error processing ${error.videoId}: ${error.error || "unknown"}`;
  } else if (kind === "ready") {
    text.textContent = "Segmentation Ready";
  } else if (kind === "idle-loaded") {
    text.textContent = `Loaded — click "Process Videos" to analyze`;
  } else {
    text.textContent = "No video loaded";
  }
}

async function dismissJob(jobId) {
  try {
    const r = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
    if (!r.ok && r.status !== 404) {
      const j = await r.json().catch(() => ({}));
      throw new Error(j.error || `HTTP ${r.status}`);
    }
    // Refresh state so badge clears immediately, don't wait for next poll.
    await refreshCatalog();
    renderStatusBadge();
    renderQueueDots();
  } catch (e) {
    showToast(`Dismiss failed: ${e.message}`);
  }
}

// ────────────────────────────────────────────────────────────────
// §4  Playback (real <video> element wiring)
// ────────────────────────────────────────────────────────────────

function mountVideoElement(videoId) {
  const stage = document.getElementById("videoStage");
  const old = stage.querySelector("video");
  if (old) { old.removeAttribute("src"); old.load(); old.remove(); }
  videoEl = null;

  if (!videoId) {
    document.getElementById("placeholderText").style.display = "block";
    document.getElementById("playOverlay").style.display = "none";
    thumbSetSrc(null);
    // Reset caption state — without this, the last subtitle text + the
    // captionsOn flag survive a Clear All / Delete and the stale text
    // sits on top of the empty placeholder.
    updateCCButton();
    return;
  }
  document.getElementById("placeholderText").style.display = "none";
  document.getElementById("playOverlay").style.display = "flex";

  const v = document.createElement("video");
  v.id = "player";
  v.preload = "metadata";
  v.playsInline = true;
  v.controls = false;
  v.src = `/api/video/${encodeURIComponent(videoId)}`;
  stage.insertBefore(v, stage.firstChild);
  videoEl = v;
  thumbSetSrc(videoId);

  v.addEventListener("loadedmetadata", () => {
    if (isFinite(v.duration)) {
      if (!state.video.duration || Math.abs(v.duration - state.video.duration) > 0.5) {
        state.video.duration = v.duration;
        renderHeader();
        renderTimeline();
        renderStats();
      }
    }
  });
  v.addEventListener("timeupdate", onTimeUpdate);
  v.addEventListener("play",  () => updatePlayIcon(true));
  v.addEventListener("pause", () => updatePlayIcon(false));
  v.addEventListener("ended", () => { v.currentTime = 0; updatePlayIcon(false); });
  v.addEventListener("error", () => {
    const code = v.error ? v.error.code : "?";
    showToast(`Video error (code ${code}) — ${videoId}`);
  });
  // Fix #1: clicking the video itself toggles play/pause (classic player UX).
  v.addEventListener("click", togglePlay);
  // Double-click on the video toggles fullscreen on the stage container
  // (so the caption overlay travels with the picture). Dblclick also fires
  // the two click events first → play state ends up back where it started,
  // no visible play/pause flicker for the user.
  v.addEventListener("dblclick", toggleFullscreen);

  const vol = document.getElementById("volume");
  v.volume = (parseInt(vol.value, 10) || 0) / 100;
  v.addEventListener("volumechange", updateVolumeIcon);
  updateVolumeIcon();
}

function togglePlay() {
  if (!videoEl) {
    showToast("No video loaded.");
    return;
  }
  if (videoEl.paused) {
    videoEl.play().catch((e) => showToast(`Playback failed: ${e.message}`));
  } else {
    videoEl.pause();
  }
}

function updatePlayIcon(playing) {
  document.getElementById("iconPlay").innerHTML = playing
    ? '<path d="M6 5h4v14H6zm8 0h4v14h-4z"/>'
    : '<path d="M8 5v14l11-7z"/>';
  document.getElementById("playOverlay").style.display = playing ? "none" : "flex";
}

function onTimeUpdate() {
  if (!videoEl || !state.video) return;
  const t = videoEl.currentTime;
  if (state.playContentOnly && isInNonContent(t)) {
    const next = nextCoreContentStartFrom(t);
    if (next === null) {
      videoEl.pause();
      videoEl.currentTime = state.video.duration;
    } else {
      videoEl.currentTime = next + 0.05;
    }
    return;
  }
  updateAllPositionUI();
  if (state.captionsOn) updateCaption(t);
}

/** Fix #1: find the transcript segment containing time t, render text. */
function updateCaption(t) {
  const overlay = document.getElementById("captionOverlay");
  if (!state.video || !state.video.transcript || state.video.transcript.length === 0) {
    overlay.textContent = "";
    return;
  }
  let cur = "";
  for (const s of state.video.transcript) {
    if (t >= s.start && t < s.end) { cur = s.text; break; }
  }
  overlay.textContent = cur;
}

/** CC button enabled state + tooltip. Disabled when no transcript on disk —
 *  hints to the user that processing is required to generate it. */
function updateCCButton() {
  const btn = document.getElementById("btnCC");
  const overlay = document.getElementById("captionOverlay");
  if (!btn || !overlay) return;
  const has = state.video && Array.isArray(state.video.transcript)
              && state.video.transcript.length > 0;
  btn.disabled = !has;
  if (!has) {
    btn.title = state.video
        ? "Subtitles unavailable — click \"Process Videos\" to generate transcript"
        : "Subtitles unavailable — load a video first";
    state.captionsOn = false;
    btn.classList.remove("active");
    overlay.style.display = "none";
    overlay.textContent = "";
  } else {
    btn.title = state.captionsOn ? "Hide subtitles" : "Show subtitles";
    btn.classList.toggle("active", state.captionsOn);
    overlay.style.display = state.captionsOn ? "block" : "none";
    if (state.captionsOn && videoEl) updateCaption(videoEl.currentTime);
  }
}

/** Enter / exit fullscreen on the videoStage container so the caption + play
 *  overlays travel with the picture. Used by both the fullscreen button and
 *  double-click on the video. */
function toggleFullscreen() {
  const stage = document.getElementById("videoStage");
  if (!stage) return;
  if (document.fullscreenElement) document.exitFullscreen();
  else stage.requestFullscreen().catch(() => {});
}

function toggleCaptions() {
  if (!state.video || !Array.isArray(state.video.transcript)
      || state.video.transcript.length === 0) {
    showToast("No transcript yet. Click \"Process Videos\" to generate it.");
    return;
  }
  state.captionsOn = !state.captionsOn;
  updateCCButton();
}

/** Swap volume icon between speaker / muted-speaker based on videoEl state. */
function updateVolumeIcon() {
  const ic = document.getElementById("iconVol");
  if (!ic) return;
  const muted = !videoEl || videoEl.muted || videoEl.volume === 0;
  ic.innerHTML = muted
    // muted speaker (with diagonal slash)
    ? '<path d="M16.5 12c0-1.77-1.02-3.29-2.5-4.03v2.21l2.45 2.45c.03-.2.05-.41.05-.63zm2.5 0c0 .94-.2 1.82-.54 2.64l1.51 1.51C20.63 14.91 21 13.5 21 12c0-4.28-2.99-7.86-7-8.77v2.06c2.89.86 5 3.54 5 6.71zM4.27 3L3 4.27 7.73 9H3v6h4l5 5v-6.73l4.25 4.25c-.67.52-1.42.93-2.25 1.17v2.06c1.38-.31 2.63-.95 3.69-1.81L19.73 21 21 19.73l-9-9L4.27 3zM12 4L9.91 6.09 12 8.18V4z"/>'
    // normal speaker
    : '<path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z"/>';
}

function isInNonContent(t) {
  if (!state.video || !state.video.segments) return false;
  for (const s of state.video.segments) {
    if (t >= s.start && t < s.end) return s.category === "non-content";
  }
  return false;
}
function nextCoreContentStartFrom(t) {
  if (!state.video || !state.video.segments) return null;
  let entered = false;
  for (let i = 0; i < state.video.segments.length; i++) {
    const s = state.video.segments[i];
    if (t >= s.start && t < s.end) entered = true;
    if (entered && s.category === "core-content" && s.start > t) return s.start;
  }
  return null;
}

function seekTo(t) {
  if (!state.video) return;
  const d = state.video.duration || 0;
  const target = Math.max(0, Math.min(d, t));
  if (videoEl) videoEl.currentTime = target;
  updateAllPositionUI(target);
}
function jumpTo(idx) {
  if (!state.video || !state.video.segments) return;
  state.currentSegIdx = idx;
  seekTo(state.video.segments[idx].start + 0.05);
  highlightCurrent(idx);
}

function updateAllPositionUI(forceT) {
  const t = forceT !== undefined ? forceT : (videoEl ? videoEl.currentTime : 0);
  const dur = state.video ? state.video.duration || 0 : 0;
  const pct = dur > 0 ? (t / dur * 100) + "%" : "0%";
  document.getElementById("indicator").style.left = pct;
  document.getElementById("knob").style.left      = pct;
  document.getElementById("t-cur").textContent    = fmt(t);
  document.getElementById("ctl-cur").textContent  = fmt(t);
  // Detect entered segment
  if (state.video && state.video.segments) {
    let idx = -1;
    for (let i = 0; i < state.video.segments.length; i++) {
      const s = state.video.segments[i];
      if (t >= s.start && t < s.end) { idx = i; break; }
    }
    if (idx >= 0 && idx !== state.currentSegIdx) {
      state.currentSegIdx = idx;
      highlightCurrent(idx);
    }
  }
}

function highlightCurrent(idx) {
  document.querySelectorAll(".seg-row").forEach(r => r.classList.remove("current"));
  if (!state.video || !state.video.segments) return;
  const row = document.querySelector(`.seg-row[data-idx="${idx}"]`);
  if (row) {
    row.classList.add("current");
    // Manually scroll the seg-list container only. row.scrollIntoView()
    // can propagate to the document scroll when the panel is sticky,
    // jumping the whole page on segment transitions.
    const list = row.closest(".seg-list");
    if (list) {
      const target = Math.max(
        0,
        row.offsetTop - (list.clientHeight - row.clientHeight) / 2,
      );
      list.scrollTo({ top: target, behavior: "smooth" });
    }
  }
  const s = state.video.segments[idx];
  if (!s) return;
  document.getElementById("pf-current-name").textContent = displayName(s, chapterIndexFor(idx));
  document.getElementById("pf-current-badge").innerHTML =
    `<span class="seg-badge type-${s.type}">${TYPE_LABEL[s.type]}</span>`;
  document.getElementById("pf-skip").style.display =
    s.category === "non-content" ? "block" : "none";
  updateActionButtons();
}

// ────────────────────────────────────────────────────────────────
// §5  Timeline drag/click + tooltip
// ────────────────────────────────────────────────────────────────

// YouTube-style hover thumbnail extractor. A hidden <video> element seeks
// to the requested time; on `seeked` we draw the current frame onto the
// tip canvas. We never run two seeks in parallel — if the user moves the
// mouse to a new time while a seek is in flight, we just remember the
// latest target and seek to it after the current draw completes. That
// naturally throttles without dropping the user's most recent intent.
const thumb = {
  vid: null, canvas: null, ctx: null,
  currentSrc: null, busy: false, pending: null, hasFrame: false,
};
function thumbInit() {
  if (thumb.vid) return;
  thumb.canvas = document.getElementById("tip-thumb");
  if (!thumb.canvas) return;
  thumb.ctx = thumb.canvas.getContext("2d");
  thumb.vid = document.createElement("video");
  thumb.vid.muted = true;
  thumb.vid.preload = "auto";
  thumb.vid.playsInline = true;
  thumb.vid.style.cssText = "position:absolute;width:1px;height:1px;left:-9999px;top:-9999px;";
  document.body.appendChild(thumb.vid);
  thumb.vid.addEventListener("seeked", () => {
    if (thumb.ctx && thumb.vid.videoWidth > 0) {
      thumb.ctx.drawImage(thumb.vid, 0, 0, thumb.canvas.width, thumb.canvas.height);
      thumb.hasFrame = true;
      thumb.canvas.classList.remove("empty");
      document.getElementById("tip")?.classList.remove("no-thumb");
    }
    if (thumb.pending != null) {
      const t = thumb.pending; thumb.pending = null;
      thumb.vid.currentTime = t;
    } else {
      thumb.busy = false;
    }
  });
  thumb.vid.addEventListener("error", () => { thumb.busy = false; thumb.pending = null; });
}
function thumbSetSrc(videoId) {
  thumbInit();
  if (!thumb.vid) return;
  const url = videoId ? `/api/video/${encodeURIComponent(videoId)}` : "";
  if (thumb.currentSrc === url) return;
  thumb.currentSrc = url;
  thumb.busy = false; thumb.pending = null; thumb.hasFrame = false;
  if (thumb.canvas) {
    thumb.canvas.classList.add("empty");
    thumb.ctx?.clearRect(0, 0, thumb.canvas.width, thumb.canvas.height);
  }
  document.getElementById("tip")?.classList.add("no-thumb");
  if (url) thumb.vid.src = url; else thumb.vid.removeAttribute("src");
}
function thumbSeekTo(t) {
  thumbInit();
  if (!thumb.vid || !thumb.currentSrc) return;
  if (!isFinite(t) || t < 0) return;
  if (thumb.busy) {
    thumb.pending = t;
  } else {
    thumb.busy = true;
    try { thumb.vid.currentTime = t; }
    catch (_) { thumb.busy = false; }
  }
}

(function initTimelineDrag() {
  const tl = document.getElementById("timeline");
  const tip = document.getElementById("tip");
  const tipName = document.getElementById("tip-name");
  const tipMeta = document.getElementById("tip-meta");
  let dragging = false;
  let resumeAfter = false;

  function timeAtClient(clientX) {
    const r = tl.getBoundingClientRect();
    const dur = state.video ? state.video.duration || 0 : 0;
    const pct = Math.max(0, Math.min(1, (clientX - r.left) / r.width));
    return pct * dur;
  }
  function segmentAt(t) {
    if (!state.video || !state.video.segments) return -1;
    for (let i = 0; i < state.video.segments.length; i++) {
      if (t >= state.video.segments[i].start && t < state.video.segments[i].end) return i;
    }
    return -1;
  }
  function showTip(t, clientX) {
    const idx = segmentAt(t);
    if (idx < 0) {
      // Unprocessed: show just the time hint.
      if (state.video) {
        tipName.textContent = "Unprocessed";
        tipMeta.textContent = fmt(t);
      } else {
        tip.classList.remove("show");
        return;
      }
    } else {
      const s = state.video.segments[idx];
      tipName.textContent = displayName(s, chapterIndexFor(idx));
      tipMeta.textContent = `${fmt(t)} · ${TYPE_LABEL[s.type]}`;
    }
    // Clamp the tip box so it never overflows the timeline horizontally
    // (the right-side Segment Control Panel was clipping the thumbnail
    // when the cursor was near the end of the video). The arrow stays
    // pointed at the real hover position via a CSS variable.
    const r = tl.getBoundingClientRect();
    const targetPx = Math.max(0, Math.min(r.width, clientX - r.left));
    const tipW = tip.offsetWidth || 168;
    const half = tipW / 2;
    const clampedCenter = Math.max(half, Math.min(r.width - half, targetPx));
    tip.style.left = clampedCenter + "px";
    tip.style.setProperty("--arrow-x", (targetPx - clampedCenter + half) + "px");
    tip.classList.add("show");
    thumbSeekTo(t);
  }
  function hideTip() { tip.classList.remove("show"); }

  function start(e) {
    if (!state.video) return;
    dragging = true;
    tl.classList.add("dragging");
    if (videoEl && !videoEl.paused) { resumeAfter = true; videoEl.pause(); }
    else                            { resumeAfter = false; }
    seekTo(timeAtClient(e.clientX));
    showTip(timeAtClient(e.clientX), e.clientX);
    e.preventDefault();
  }
  function move(e) {
    if (dragging) {
      seekTo(timeAtClient(e.clientX));
      showTip(timeAtClient(e.clientX), e.clientX);
    } else if (state.video) {
      const r = tl.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right ||
          e.clientY < r.top  || e.clientY > r.bottom) { hideTip(); return; }
      showTip(timeAtClient(e.clientX), e.clientX);
    }
  }
  function end() {
    if (!dragging) return;
    dragging = false;
    tl.classList.remove("dragging");
    if (resumeAfter && videoEl) videoEl.play().catch(() => {});
    resumeAfter = false;
    hideTip();
  }

  tl.addEventListener("mousedown", start);
  tl.addEventListener("mouseleave", () => { if (!dragging) hideTip(); });
  document.addEventListener("mousemove", move);
  document.addEventListener("mouseup", end);
  tl.addEventListener("touchstart", (e) =>
    start({ clientX: e.touches[0].clientX, preventDefault: () => e.preventDefault() }));
  document.addEventListener("touchmove", (e) => {
    if (dragging) { move({ clientX: e.touches[0].clientX }); e.preventDefault(); }
  }, { passive: false });
  document.addEventListener("touchend", end);
})();

// ────────────────────────────────────────────────────────────────
// §6  Segment-control actions
// ────────────────────────────────────────────────────────────────

function togglePlayContentOnly() {
  state.playContentOnly = !state.playContentOnly;
  document.getElementById("btnPCO").classList.toggle("active", state.playContentOnly);
  if (state.playContentOnly && videoEl && isInNonContent(videoEl.currentTime)) {
    const next = nextCoreContentStartFrom(videoEl.currentTime);
    if (next !== null) seekTo(next + 0.05);
  }
}
function skipNonContent() {
  if (!videoEl) return;
  if (!isInNonContent(videoEl.currentTime)) return;
  const next = nextCoreContentStartFrom(videoEl.currentTime);
  if (next !== null) seekTo(next + 0.05);
}
function updateActionButtons() {
  const inNC = videoEl ? isInNonContent(videoEl.currentTime) : false;
  document.getElementById("btnSNC").disabled = !inNC;
}
function prevSegment() {
  if (!state.video || !state.video.segments) return;
  if (state.currentSegIdx > 0) jumpTo(state.currentSegIdx - 1);
}
function nextSegment() {
  if (!state.video || !state.video.segments) return;
  if (state.currentSegIdx < state.video.segments.length - 1) jumpTo(state.currentSegIdx + 1);
}
function prevVideo() {
  if (state.catalog.length === 0) return;
  // Metadata-only view (videoIdx === -1) needs an escape hatch: pressing
  // prev/next should drop into the catalog. Without this, a user who
  // uploaded a non-matching JSON onto a 1-entry catalog is stranded.
  if (state.videoIdx < 0) { loadCatalogEntry(state.catalog.length - 1); return; }
  if (state.catalog.length < 2) return;
  const next = (state.videoIdx - 1 + state.catalog.length) % state.catalog.length;
  loadCatalogEntry(next);
}
function nextVideo() {
  if (state.catalog.length === 0) return;
  if (state.videoIdx < 0) { loadCatalogEntry(0); return; }
  if (state.catalog.length < 2) return;
  const next = (state.videoIdx + 1) % state.catalog.length;
  loadCatalogEntry(next);
}

// ────────────────────────────────────────────────────────────────
// §7  Catalog (uploads ∪ done jobs)
// ────────────────────────────────────────────────────────────────

/** Refresh state.catalog from /api/uploads + /api/jobs.
 *  Returns the new catalog so caller can pick what to load.
 *
 *  Atomicity: BOTH fetches must succeed to commit a state update. A
 *  transient failure on either endpoint used to clobber state.allJobs /
 *  state.catalog with [], which then made any subsequent renderHeader()
 *  hide the per-video "processed in M:SS" badge — and pollJobs only
 *  re-issues renderHeader() on the empty→non-empty segments transition,
 *  so the badge stayed gone until the user manually refreshed. Now we
 *  only commit on full success; on failure we keep last-good state. */
async function refreshCatalog() {
  let uploads, jobs;
  try {
    uploads = (await fetchJson("/api/uploads")).uploads || [];
    jobs = (await fetchJson("/api/jobs")).jobs || [];
  } catch (e) {
    return state.catalog;
  }
  state.allJobs = jobs;

  // Build catalog: every upload + every done-job not in uploads (e.g. test_001 demo).
  const byId = new Map();
  for (const u of uploads) {
    byId.set(u.videoId, {
      videoId: u.videoId,
      filename: u.filename || `${u.videoId}.mp4`,
      hasFile: true,
      hasSegments: u.hasSegments,
      processingMs: u.processingMs || null,   // survives server restart
      source: "upload",
    });
  }
  for (const j of jobs) {
    if (!j.segmentsAvailable) continue;
    const existing = byId.get(j.videoId);
    if (existing) {
      existing.hasSegments = true;
    } else {
      byId.set(j.videoId, {
        videoId: j.videoId,
        filename: j.filename || `${j.videoId}.mp4`,
        hasFile: true,        // analyzer wouldn't have run without a file
        hasSegments: true,
        source: "job",
      });
    }
  }
  state.catalog = [...byId.values()];

  // Maintain videoIdx pointer if currently loaded video still in catalog.
  if (state.video) {
    const idx = state.catalog.findIndex(e => e.videoId === state.video.videoId);
    if (idx >= 0) state.videoIdx = idx;
  }
  return state.catalog;
}

/** Load a catalog entry by index. Mounts video + fetches segments if available. */
async function loadCatalogEntry(idx) {
  if (idx < 0 || idx >= state.catalog.length) return;
  const e = state.catalog[idx];
  state.videoIdx = idx;
  state.video = {
    videoId: e.videoId,
    filename: e.filename,
    duration: 0,
    segments: [],
    hasFile: e.hasFile,
    source: e.source,
  };
  state.currentSegIdx = 0;

  // Pending JSON match → attach inline.
  if (state.pendingMetadata && entryMatchesVideoId(e, state.pendingMetadata.videoId)) {
    state.video.segments = state.pendingMetadata.segments;
    state.video.duration = state.pendingMetadata.duration || 0;
    state.pendingMetadata = null;
  }
  // Parallel fetch: segments + verdicts + transcript. All independent files
  // on disk; serial awaiting was wasting ~3× one-fetch latency. Promise.all
  // races them and we settle on the first paint with whichever return.
  state.video.verdicts = null;
  state.video.transcript = null;
  const fetches = [];
  if (state.video.segments.length === 0 && e.hasSegments) {
    fetches.push(fetchJson(`/api/segments/${encodeURIComponent(e.videoId)}`)
      .then(seg => {
        state.video.segments = Array.isArray(seg.segments) ? seg.segments : [];
        state.video.duration = seg.duration || 0;
      })
      .catch(() => {}));
  }
  if (e.hasSegments) {
    fetches.push(fetchJson(`/api/verdicts/${encodeURIComponent(e.videoId)}`)
      .then(v => { state.video.verdicts = v; })
      .catch(() => {}));
  }
  fetches.push(fetchJson(`/api/transcript/${encodeURIComponent(e.videoId)}`)
    .then(t => {
      if (Array.isArray(t.segments)) {
        state.video.transcript = t.segments
          .filter(s => !s.hallucination && s.text && s.text.trim())
          .map(s => ({ start: s.start, end: s.end, text: s.text.trim() }));
      }
    })
    .catch(() => {}));
  await Promise.all(fetches);
  updateCCButton();

  renderHeader();
  renderTimeline();
  renderList();
  renderStats();
  renderStatusBadge();
  renderQueueDots();

  if (e.hasFile) mountVideoElement(e.videoId);
  else           mountVideoElement(null);

  if (state.video.segments.length > 0) {
    highlightCurrent(0);
  } else {
    // Fix #3: clear control panel footer when switching to a video without
    // segments (otherwise stale "Current: <prev video name>" sticks around).
    document.getElementById("pf-current-name").textContent = "—";
    document.getElementById("pf-current-badge").innerHTML = "";
    document.getElementById("pf-skip").style.display = "none";
  }
  updateActionButtons();
}

/** Render a metadata-only standalone view (no video file). */
function loadMetadataOnly(seg, sourceLabel) {
  state.video = {
    videoId: seg.video_id || sourceLabel,
    filename: sourceLabel || `${seg.video_id}.json`,
    duration: seg.duration || 0,
    segments: Array.isArray(seg.segments) ? seg.segments : [],
    hasFile: false,
    source: "metadata-only",
  };
  state.videoIdx = -1;
  state.currentSegIdx = 0;
  renderHeader();
  renderTimeline();
  renderList();
  renderStats();
  renderStatusBadge();
  // Re-render queue dots so the carousel arrows pick up the videoIdx=-1
  // escape-hatch enable rule (otherwise a user who came from a 1-entry
  // catalog stays with disabled arrows and is stranded in metadata-only).
  renderQueueDots();
  mountVideoElement(null);
  document.getElementById("placeholderText").textContent =
    "Metadata-only view (no video file). Timeline + segments are interactive.";
  if (state.video.segments.length > 0) highlightCurrent(0);
}

// ────────────────────────────────────────────────────────────────
// §8  Wiring (buttons, file pickers, polling)
// ────────────────────────────────────────────────────────────────

function showToast(msg, ms = 3000) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(showToast._h);
  showToast._h = setTimeout(() => t.classList.remove("show"), ms);
}

async function fetchJson(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(`${url} → ${r.status}`);
  return r.json();
}

/** Persist a JSON-attached segments payload to the backend so a refresh,
 *  carousel switch, or /api/process re-run all see it. Soft-fails (toast
 *  only) so the in-memory attachment still works if the disk write 500s.
 *  Also flips the catalog entry's hasSegments flag locally so the next
 *  refreshCatalog won't think this video is unprocessed. */
async function persistSegments(videoId, rawJsonText) {
  if (!videoId) return;
  try {
    const r = await fetch(`/api/segments/${encodeURIComponent(videoId)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: rawJsonText,
    });
    if (!r.ok) {
      const j = await r.json().catch(() => ({}));
      throw new Error(j.error || `HTTP ${r.status}`);
    }
    // Flip hasSegments locally so the immediate next render / refresh sees
    // this entry as processed (skips re-process, doesn't show "Loaded" badge
    // briefly during the next poll). Re-render the dropdown right away so
    // the "· raw" suffix disappears immediately rather than waiting up to
    // 2s for the next poll tick.
    const e = state.catalog.find(x => x.videoId === videoId);
    if (e) {
      e.hasSegments = true;
      renderVideoSelector();
    }
  } catch (e) {
    // Don't blow away the in-memory attachment — just warn the user that
    // refreshing the page will lose it.
    showToast(`Heads up: couldn't persist JSON to disk (${e.message}). Attachment is in-memory only.`);
  }
}

let pollInFlight = false;
async function pollJobs() {
  // Re-entrance guard — slow networks can stack overlapping polls otherwise,
  // which makes the badge flicker between stale + fresh states.
  if (pollInFlight) return;
  pollInFlight = true;
  try {
    await refreshCatalog();
    renderQueueDots();
    renderVideoSelector();   // catalog may have changed (new upload, deletion)
    renderStatusBadge();
    // Refresh timeline so the .processing shimmer turns on/off as jobs change.
    if (state.video) renderTimeline();
    // Auto-attach transcript as soon as Whisper writes it (early in the
    // pipeline, well before segments). Independent of segments arrival so
    // the CC button enables mid-processing instead of waiting for the full
    // analyzer run to finish.
    if (state.video && (!state.video.transcript || state.video.transcript.length === 0)) {
      try {
        const t = await fetchJson(`/api/transcript/${encodeURIComponent(state.video.videoId)}`);
        if (Array.isArray(t.segments)) {
          state.video.transcript = t.segments
            .filter(s => !s.hallucination && s.text && s.text.trim())
            .map(s => ({ start: s.start, end: s.end, text: s.text.trim() }));
          updateCCButton();
        }
      } catch (_) { /* not ready yet — silent; we re-poll */ }
    }
    // Re-run header after every tick so the per-video "processed in M:SS"
    // badge picks up freshly-fetched processingMs (from state.allJobs's
    // done-job entry or state.catalog's sidecar field) — even when
    // state.video.segments is already populated and the auto-attach
    // branch below doesn't fire. renderHeader is idempotent + cheap
    // (just textContent / display toggles, no DOM rebuild).
    if (state.video) renderHeader();
    // Auto-attach segments when a job completes for a video we're already viewing.
    if (state.video && (!state.video.segments || state.video.segments.length === 0)) {
      const e = state.catalog.find(x => x.videoId === state.video.videoId);
      if (e && e.hasSegments) {
        try {
          const seg = await fetchJson(`/api/segments/${encodeURIComponent(state.video.videoId)}`);
          state.video.segments = Array.isArray(seg.segments) ? seg.segments : [];
          state.video.duration = seg.duration || state.video.duration;
          // Also pull verdicts (per-candidate VLM reason / brand_hint /
          // signal contributions) so the segment-card "VLM verdict" panel
          // populates without a manual refresh. loadCatalogEntry already
          // does this on a fresh select, but pollJobs needs to do it for
          // the in-place job-done transition too.
          try {
            const v = await fetchJson(`/api/verdicts/${encodeURIComponent(state.video.videoId)}`);
            state.video.verdicts = v;
          } catch (_) { /* no verdicts (e.g., user-uploaded JSON) — fine */ }
          // Also pull transcript now that processing is done — enables CC.
          try {
            const t = await fetchJson(`/api/transcript/${encodeURIComponent(state.video.videoId)}`);
            if (Array.isArray(t.segments)) {
              state.video.transcript = t.segments
                .filter(s => !s.hallucination && s.text && s.text.trim())
                .map(s => ({ start: s.start, end: s.end, text: s.text.trim() }));
            }
          } catch (_) {}
          renderHeader();
          renderTimeline();
          renderList();
          renderStats();
          renderStatusBadge();   // "Loaded" → "Segmentation Ready"
          updateCCButton();      // disabled → enabled if transcript present
          if (state.video.segments.length > 0) highlightCurrent(0);
        } catch (err) {}
      }
    }
  } finally {
    pollInFlight = false;
  }
}
function startPolling() {
  if (pollHandle) return;
  pollHandle = setInterval(pollJobs, 2000);
}

function wireUI() {
  document.getElementById("btnPlay").addEventListener("click", togglePlay);
  document.getElementById("playOverlay").addEventListener("click", togglePlay);
  document.getElementById("btnPrevSeg").addEventListener("click", prevSegment);
  document.getElementById("btnNextSeg").addEventListener("click", nextSegment);
  document.getElementById("btnPCO").addEventListener("click", togglePlayContentOnly);
  document.getElementById("btnSNC").addEventListener("click", skipNonContent);
  document.getElementById("btnPrevVideo").addEventListener("click", prevVideo);
  document.getElementById("btnNextVideo").addEventListener("click", nextVideo);

  document.getElementById("volume").addEventListener("input", (e) => {
    const v = (parseInt(e.target.value, 10) || 0) / 100;
    if (videoEl) {
      videoEl.volume = v;
      if (v > 0) videoEl.muted = false;   // dragging up auto-unmutes
    }
    updateVolumeIcon();
  });

  // Mute toggle (click speaker icon). Slider snaps to 0 on mute (visual
  // feedback) and restores its prior position on unmute. The prior
  // position is stashed on btnMute itself so it survives across renders.
  document.getElementById("btnMute").addEventListener("click", () => {
    if (!videoEl) return;
    const slider = document.getElementById("volume");
    const btn = document.getElementById("btnMute");
    if (videoEl.muted || videoEl.volume === 0) {
      // Unmute: restore stashed value (or 100 if no stash)
      const restore = parseInt(btn.dataset.preMuteVolume || "100", 10);
      videoEl.muted = false;
      slider.value = String(restore);
      videoEl.volume = restore / 100;
    } else {
      // Mute: stash current slider position, slide to 0
      btn.dataset.preMuteVolume = slider.value;
      videoEl.muted = true;
      slider.value = "0";
      videoEl.volume = 0;
    }
    updateVolumeIcon();
  });

  // Fullscreen button + double-click both call this. Wrap into one helper
  // so behavior is identical regardless of trigger.
  document.getElementById("btnFullscreen").addEventListener("click", toggleFullscreen);

  // Fix #1: CC toggle.
  document.getElementById("btnCC").addEventListener("click", toggleCaptions);

  // Fix #6: dropdown video selector — change handler.
  document.getElementById("vidSelect").addEventListener("change", (e) => {
    const idx = parseInt(e.target.value, 10);
    if (!isNaN(idx) && idx >= 0 && idx < state.catalog.length && idx !== state.videoIdx) {
      loadCatalogEntry(idx);
    }
  });

  // ─── Upload Video: save file, mount video immediately, no analyzer ──
  const fv = document.getElementById("fileVideo");
  document.getElementById("btnUpload").addEventListener("click", () => fv.click());
  fv.addEventListener("change", async () => {
    if (!fv.files || fv.files.length === 0) return;
    const fd = new FormData();
    for (const f of fv.files) fd.append("files", f);
    showToast(`Uploading ${fv.files.length} file${fv.files.length > 1 ? "s" : ""}...`);
    try {
      const r = await fetch("/api/upload", { method: "POST", body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
      const uploaded = j.uploaded || [];
      showToast(`Uploaded ${uploaded.length}. Click "Process Videos" to analyze.`);
      await refreshCatalog();
      // Auto-load the FIRST newly-uploaded one (Fix #4 mental model:
      // "I just dropped in N files, show me #1, I'll arrow through").
      if (uploaded.length > 0) {
        const firstNew = uploaded[0].videoId;
        const idx = state.catalog.findIndex(e => e.videoId === firstNew);
        if (idx >= 0) loadCatalogEntry(idx);
      }
      renderStatusBadge();
    } catch (e) {
      showToast(`Upload failed: ${e.message}`);
    } finally {
      fv.value = "";
    }
  });

  // ─── Upload Metadata JSON: pair with current video if matches ──
  // Supports batch upload (N JSONs at once) — each persisted via PUT to its
  // matched upload_NNNNN. Single-file upload behavior is preserved (loads
  // the matched video, shows full toast). For batch, we just persist + show
  // a count summary, since switching the displayed video N times would be
  // jarring.
  const fj = document.getElementById("fileJson");
  document.getElementById("btnUploadJson").addEventListener("click", () => fj.click());
  fj.addEventListener("change", async () => {
    const files = Array.from(fj.files || []);
    if (files.length === 0) return;
    const isBatch = files.length > 1;

    let attached = 0, failed = [], stashed = 0;

    for (const file of files) {
      try {
        const rawText = await file.text();
        const seg = JSON.parse(rawText);
        const segments = Array.isArray(seg.segments) ? seg.segments : [];
        const targetId = seg.video_id;
        const matchesCurrent = state.video && entryMatchesVideoId(state.video, targetId);
        const otherIdx = state.catalog.findIndex(e => entryMatchesVideoId(e, targetId));

        // Case 1: matches currently loaded video → attach inline (no reload).
        if (matchesCurrent) {
          state.video.segments = segments;
          if (seg.duration) state.video.duration = seg.duration;
          renderHeader(); renderTimeline(); renderList(); renderStats(); renderStatusBadge();
          if (segments.length > 0) highlightCurrent(0);
          await persistSegments(state.video.videoId, rawText);
          if (!isBatch) showToast(`Attached ${segments.length} segments to ${state.video.filename}`);
          attached++;
        }
        // Case 2: matches some other catalog entry → persist; for single
        // upload also load it. For batch, skip the load — switching N
        // videos in a row would be jarring; user picks via dropdown.
        else if (otherIdx >= 0) {
          const targetEntry = state.catalog[otherIdx];
          if (!isBatch) {
            state.pendingMetadata = { videoId: targetId, segments, duration: seg.duration || 0 };
            loadCatalogEntry(otherIdx);
            showToast(`Loaded segments + paired with ${targetEntry.filename || targetId}`);
          }
          await persistSegments(targetEntry.videoId, rawText);
          attached++;
        }
        // Case 3: no match yet → stash. In batch only the last stash wins
        // (we can't render N standalone previews); persistence not possible
        // without a videoId. A future matching upload will hit Case 1/2.
        else {
          state.pendingMetadata = { videoId: targetId, segments, duration: seg.duration || 0 };
          if (!isBatch) {
            loadMetadataOnly(seg, file.name);
            showToast(`Loaded ${segments.length} segments. Will pair when video "${targetId}" is uploaded.`);
          }
          stashed++;
        }
      } catch (e) {
        failed.push(`${file.name}: ${e.message}`);
      }
    }

    if (isBatch) {
      const parts = [];
      if (attached) parts.push(`${attached} attached`);
      if (stashed)  parts.push(`${stashed} stashed (no matching upload)`);
      if (failed.length) parts.push(`${failed.length} failed`);
      showToast(`Batch JSON: ${parts.join(", ")}`);
      if (failed.length) console.warn("[json batch] failures:", failed);
      // Refresh dropdown so newly-paired entries lose their "· raw" suffix
      await refreshCatalog();
      renderVideoSelector();
    }

    fj.value = "";
  });

  // ─── Process Videos: queue every unprocessed upload ──
  // Quality selector — persists in localStorage so the user's choice
  // survives a page refresh. Default = standard.
  const qSel = document.getElementById("qualitySelect");
  if (qSel) {
    const saved = localStorage.getItem("analyzerQuality");
    if (saved === "fast" || saved === "standard" || saved === "high") qSel.value = saved;
    qSel.addEventListener("change", () => {
      localStorage.setItem("analyzerQuality", qSel.value);
    });
  }

  document.getElementById("btnProcess").addEventListener("click", async () => {
    const btn = document.getElementById("btnProcess");
    if (btn.disabled) return;   // belt-and-suspenders against double-fire
    btn.disabled = true;
    try {
      const quality = (qSel && qSel.value) || "standard";
      const r = await fetch(`/api/process?quality=${encodeURIComponent(quality)}`,
                             { method: "POST" });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
      const queued  = j.queued  || [];
      const skipped = j.skipped || [];
      const qLabel = j.quality === "fast"
          ? "Qwen3-VL-4B-Instruct-MLX-4bit"
          : j.quality === "high"
          ? "Qwen3-VL-8B-Instruct-MLX-6bit"
          : "Qwen3-VL-8B-Instruct-4bit";
      if (queued.length === 0 && skipped.length === 0) {
        showToast("No uploads found. Click \"Upload Video\" to add one.");
      } else if (queued.length === 0) {
        // All skipped — could be already-processed OR already-queued (the
        // latter happens on rapid double-click). Surface the breakdown.
        const dupQueued = skipped.filter(s => s.reason === "already-queued").length;
        if (dupQueued > 0) {
          showToast(`Already queued — ${dupQueued} job${dupQueued>1?"s":""} still in flight.`);
        } else {
          showToast(`Nothing to do — ${skipped.length} upload${skipped.length>1?"s":""} already processed.`);
        }
      } else {
        const skipMsg = skipped.length > 0 ? ` (${skipped.length} already done)` : "";
        showToast(`Queued ${queued.length} video${queued.length > 1 ? "s" : ""} for ${qLabel} analysis${skipMsg}.`);
        startPolling();
        pollJobs();
      }
    } catch (e) {
      showToast(`Process failed: ${e.message}`);
    } finally {
      btn.disabled = false;
    }
  });

  // ─── Delete current video (✕ next to filename) ──────────────
  document.getElementById("vidDelete").addEventListener("click", async () => {
    const v = state.video;
    if (!v) return;
    if (!confirm(`Delete "${v.filename || v.videoId}"? This removes the mp4, segments, and analyzer caches. Cannot be undone.`)) return;
    try {
      const r = await fetch(`/api/uploads/${encodeURIComponent(v.videoId)}`, { method: "DELETE" });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
      showToast(`Deleted ${v.videoId} (${j.filesDeleted} files removed).`);
      // Drop frontend's view of this video; init-style: load the next catalog
      // entry if any, else show "no video".
      state.video = null;
      state.videoIdx = -1;
      state.currentSegIdx = 0;
      mountVideoElement(null);
      await refreshCatalog();
      if (state.catalog.length > 0) {
        await loadCatalogEntry(state.catalog.length - 1);
      } else {
        renderHeader(); renderTimeline(); renderList(); renderStats();
        renderQueueDots(); renderStatusBadge();
      }
    } catch (e) {
      showToast(`Delete failed: ${e.message}`);
    }
  });

  // ─── Clear All Videos: nuke every upload + reset counter ──────
  document.getElementById("btnClearAll").addEventListener("click", async () => {
    if (!confirm("Delete EVERY uploaded video, all segments, and all caches? "
                 + "This is irreversible.")) return;
    try {
      const r = await fetch("/api/reset-all", { method: "POST" });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
      showToast(`Cleared ${j.videosDeleted} video${j.videosDeleted!==1?"s":""} (${j.filesDeleted} files).`);
      state.video = null;
      state.videoIdx = -1;
      state.currentSegIdx = 0;
      state.pendingMetadata = null;
      mountVideoElement(null);
      await refreshCatalog();
      renderHeader(); renderTimeline(); renderList(); renderStats();
      renderQueueDots(); renderStatusBadge();
    } catch (e) {
      showToast(`Clear failed: ${e.message}`);
    }
  });

  // ─── Cancel All: kill running analyzer + drop queued/errored jobs ──
  document.getElementById("btnCancel").addEventListener("click", async () => {
    if (!confirm("Cancel all processing? Running analyzer will be killed; "
                 + "queued jobs cleared. Already-completed videos are kept.")) return;
    try {
      const r = await fetch("/api/cancel-all", { method: "POST" });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
      const parts = [];
      if (j.killed)        parts.push(`${j.killed} killed`);
      if (j.dequeued)      parts.push(`${j.dequeued} dequeued`);
      if (j.errorsCleared) parts.push(`${j.errorsCleared} error${j.errorsCleared>1?"s":""} cleared`);
      showToast(parts.length === 0 ? "Nothing to cancel."
                                   : `Cancel: ${parts.join(", ")}.`);
      pollJobs();
    } catch (e) {
      showToast(`Cancel failed: ${e.message}`);
    }
  });

  // Spacebar = play/pause, ←/→ = ±5s.
  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input, textarea")) return;
    if (e.code === "Space")        { e.preventDefault(); togglePlay(); }
    else if (e.code === "ArrowLeft"  && videoEl) seekTo(videoEl.currentTime - 5);
    else if (e.code === "ArrowRight" && videoEl) seekTo(videoEl.currentTime + 5);
  });
}

// Elapsed-time ticker: 250ms instead of 1000ms so visible counter never lags
// the wall clock by more than a quarter-second (1s tick + drift used to feel
// like 2s gaps). Cheap — just a textContent update; spinner unaffected.
setInterval(() => {
  if (state.allJobs.find(j => j.status === "running")) {
    renderStatusBadge();
  }
}, 250);

// ────────────────────────────────────────────────────────────────
// §9  Init
// ────────────────────────────────────────────────────────────────

async function init() {
  wireUI();
  renderHeader();
  renderTimeline();
  renderList();
  renderStats();
  renderQueueDots();

  await refreshCatalog();
  renderVideoSelector();
  updateCCButton();
  // Fix #4: load FIRST upload (oldest by upload-counter), not last.
  // This matches user mental model: "I uploaded 5, want to watch from #1".
  if (state.catalog.length > 0) {
    await loadCatalogEntry(0);
  } else {
    renderStatusBadge();
  }
  // Start polling unconditionally — if nothing is processing the badge
  // stays "ready / idle"; cheap call on idle (~2 ms).
  startPolling();
}

init();
