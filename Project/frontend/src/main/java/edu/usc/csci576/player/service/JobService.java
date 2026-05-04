package edu.usc.csci576.player.service;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedDeque;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import edu.usc.csci576.player.config.AnalyzerProperties;
import edu.usc.csci576.player.model.Job;
import edu.usc.csci576.player.model.JobStatus;

/**
 * In-memory FIFO job queue with a single-thread executor — the analyzer is
 * GPU/MLX-bound, so concurrency would just thrash. Order of submission is
 * preserved via {@link #order} so /api/jobs returns jobs in arrival order.
 *
 * <p>Job lifecycle hooks beyond pure queuing:
 * <ul>
 *   <li>On submit: clear any previous ERROR job for the same videoId so the
 *       status badge doesn't keep showing the stale failure.
 *   <li>On submit: ensure a stub GT JSON exists for uploads (the analyzer's
 *       eval phase reads {@code Project Material/video_info*}/<videoId>.json
 *       and crashes if missing — we stub an empty one so it's a no-op eval).
 *   <li>Treat non-zero exit as DONE iff segments.json was still produced —
 *       the eval-phase exception is informational, not fatal for our UI.
 * </ul>
 */
@Service
public class JobService {
    private static final Logger log = LoggerFactory.getLogger(JobService.class);
    private static final Pattern UPLOAD_ID_RE = Pattern.compile("^upload_(\\d{5})\\.mp4$");

    private final ConcurrentHashMap<String, Job> jobs = new ConcurrentHashMap<>();
    /** Linked deque preserves insertion order without locking. */
    private final ConcurrentLinkedDeque<String> order = new ConcurrentLinkedDeque<>();
    /** Single worker — analyzer is GPU-bound and we don't want to thrash. */
    private final ExecutorService worker = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "analyzer-worker");
        t.setDaemon(true);
        return t;
    });
    /** Monotonic counter for upload-id minting; initialized from disk on startup. */
    private final AtomicInteger uploadCounter = new AtomicInteger(1);

    private final AnalyzerRunner runner;
    private final PathResolver paths;
    private final AnalyzerProperties props;

    @Autowired
    public JobService(AnalyzerRunner runner, PathResolver paths, AnalyzerProperties props) {
        this.runner = runner;
        this.paths = paths;
        this.props = props;
    }

    /**
     * Initialize the upload counter from the highest existing upload_NNNNN.mp4
     * on disk so a server restart doesn't clobber prior uploads.
     */
    @PostConstruct
    public void initUploadCounter() {
        Path uploads = Paths.get(props.getVideosUploadedDir());
        if (!Files.isDirectory(uploads)) {
            return;
        }
        int max = 0;
        try (var stream = Files.list(uploads)) {
            for (Path p : stream.toList()) {
                Matcher m = UPLOAD_ID_RE.matcher(p.getFileName().toString());
                if (m.matches()) {
                    max = Math.max(max, Integer.parseInt(m.group(1)));
                }
            }
        } catch (IOException e) {
            log.warn("could not scan uploads dir {} for counter init: {}",
                     uploads, e.toString());
            return;
        }
        if (max > 0) {
            uploadCounter.set(max + 1);
            log.info("upload counter initialized to {} (next id: upload_{})",
                     max + 1, String.format("%05d", max + 1));
        }
    }

    /**
     * Submit a job for the given videoId. Caller must have already placed
     * the .mp4 in a directory that {@link PathResolver#findVideo} can see.
     *
     * <p>If a previous job for the same videoId is in ERROR state, it's
     * removed first — otherwise the badge would keep showing the stale error
     * even after a successful retry kicks off.
     */
    public Job submit(String videoId, String filename) {
        return submit(videoId, filename, "standard");
    }

    /** Submit with explicit quality ("fast", "standard", or "high"). The
     *  analyzer subprocess loads the matching VLM via VLM_MODEL env var. */
    public Job submit(String videoId, String filename, String quality) {
        clearJobsByVideoId(videoId, JobStatus.ERROR);
        ensureStubGtIfNeeded(videoId);
        Job job = new Job(videoId, filename, quality);
        jobs.put(job.getId(), job);
        order.add(job.getId());
        worker.submit(() -> runJob(job));
        log.info("queued job {} for video {} (quality={})",
                 job.getId(), videoId, job.getQuality());
        return job;
    }

    /** Mint the next {@code upload_NNNNN} id (5 zero-padded digits). */
    public String mintUploadId() {
        int n = uploadCounter.getAndIncrement();
        return String.format("upload_%05d", n);
    }

    /** Returns jobs in arrival order — frontend renders queue dots from this. */
    public List<Job> snapshot() {
        return order.stream()
                .map(jobs::get)
                .filter(j -> j != null)
                .sorted(Comparator.comparingLong(Job::getCreatedAt))
                .toList();
    }

    public Job get(String id) { return jobs.get(id); }

    /**
     * Forget a single job. Returns true if removed. Used by
     * {@code DELETE /api/jobs/{id}} for the "dismiss error" button.
     * RUNNING jobs are not removable — let them finish first.
     */
    public boolean remove(String id) {
        Job j = jobs.get(id);
        if (j == null) return false;
        if (j.getStatus() == JobStatus.RUNNING) return false;
        jobs.remove(id);
        order.remove(id);
        return true;
    }

    /**
     * Clear all jobs in ERROR status. Returns count removed. Used by
     * {@code POST /api/jobs/clear-errors}.
     */
    public int clearAllErrors() {
        int n = 0;
        for (Job j : new ArrayList<>(jobs.values())) {
            if (j.getStatus() == JobStatus.ERROR) {
                jobs.remove(j.getId());
                order.remove(j.getId());
                n++;
            }
        }
        return n;
    }

    /**
     * Cancel ALL non-DONE jobs: kill any RUNNING subprocess (destroyForcibly)
     * and remove QUEUED + ERROR jobs from the list. DONE jobs are preserved.
     * Used by {@code POST /api/cancel-all}. Returns counts per category.
     */
    public CancelResult cancelAll() {
        int killed = 0, dequeued = 0, errorsCleared = 0;
        for (Job j : new ArrayList<>(jobs.values())) {
            switch (j.getStatus()) {
                case RUNNING:
                    Process p = j.getProcess();
                    if (p != null && p.isAlive()) {
                        p.destroyForcibly();
                        killed++;
                    }
                    j.setStatus(JobStatus.ERROR);
                    j.setStage("Cancelled");
                    j.setError("cancelled by user");
                    jobs.remove(j.getId());
                    order.remove(j.getId());
                    break;
                case QUEUED:
                    jobs.remove(j.getId());
                    order.remove(j.getId());
                    dequeued++;
                    break;
                case ERROR:
                    jobs.remove(j.getId());
                    order.remove(j.getId());
                    errorsCleared++;
                    break;
                default:
                    break;
            }
        }
        log.info("cancelAll: killed={}, dequeued={}, errorsCleared={}",
                 killed, dequeued, errorsCleared);
        return new CancelResult(killed, dequeued, errorsCleared);
    }

    public record CancelResult(int killed, int dequeued, int errorsCleared) {}

    /**
     * Drop ALL jobs for the given videoId regardless of status (incl. DONE).
     * Used by {@code DELETE /api/uploads/{videoId}} to fully forget a video.
     * RUNNING jobs should be killed beforehand by the caller (otherwise the
     * worker thread will reference a removed Job, but it's idempotent).
     */
    public int removeJobsByVideoId(String videoId) {
        int n = 0;
        for (Job j : new ArrayList<>(jobs.values())) {
            if (videoId.equals(j.getVideoId())) {
                jobs.remove(j.getId());
                order.remove(j.getId());
                n++;
            }
        }
        return n;
    }

    /**
     * Reset the upload counter to 1 (next upload becomes upload_00001).
     * Used by {@code POST /api/reset-all} after wiping all uploads.
     */
    public void resetUploadCounter() {
        uploadCounter.set(1);
        log.info("upload counter reset to 1");
    }

    /** Most recent job for a videoId in the given status, or null. */
    public Job latestByVideoId(String videoId, JobStatus status) {
        Job latest = null;
        for (Job j : jobs.values()) {
            if (!videoId.equals(j.getVideoId())) continue;
            if (j.getStatus() != status) continue;
            if (latest == null || j.getCreatedAt() > latest.getCreatedAt()) {
                latest = j;
            }
        }
        return latest;
    }

    /** Any active (QUEUED or RUNNING) job for this videoId, or null.
     *  Used by ProcessController to dedupe rapid re-clicks of "Process
     *  Videos" — a second click shouldn't queue a duplicate job for a
     *  video that's already in flight. */
    public Job activeByVideoId(String videoId) {
        for (Job j : jobs.values()) {
            if (!videoId.equals(j.getVideoId())) continue;
            JobStatus s = j.getStatus();
            if (s == JobStatus.QUEUED || s == JobStatus.RUNNING) return j;
        }
        return null;
    }

    /** Drop all jobs for the given videoId in the given status. */
    private void clearJobsByVideoId(String videoId, JobStatus status) {
        for (Job j : new ArrayList<>(jobs.values())) {
            if (videoId.equals(j.getVideoId()) && j.getStatus() == status) {
                jobs.remove(j.getId());
                order.remove(j.getId());
                log.info("cleared prior {} job {} for video {}", status, j.getId(), videoId);
            }
        }
    }

    /**
     * Write an empty stub GT json next to the analyzer's GT search path so
     * {@code analyzer_v3.eval} doesn't crash when run on user uploads (which
     * have no ground truth). No-op if a real GT already exists.
     *
     * <p>The schema is the v3 video_info JSON: {@code inserted_ads},
     * {@code non_content_segments}, {@code output_duration_seconds}. An
     * empty stub yields zeroed P/R/F1 in the eval report — harmless.
     */
    private void ensureStubGtIfNeeded(String videoId) {
        Path existing = paths.findGt(videoId);
        if (existing != null) {
            return;
        }
        Path stub = paths.uploadedGtPath(videoId);
        try {
            Files.createDirectories(stub.getParent());
            String json = "{\"video_id\":\"" + videoId + "\","
                        + "\"inserted_ads\":[],"
                        + "\"non_content_segments\":[],"
                        + "\"output_duration_seconds\":0}\n";
            Files.writeString(stub, json, StandardCharsets.UTF_8);
            log.info("wrote stub GT for upload {} → {}", videoId, stub);
        } catch (IOException e) {
            log.warn("could not write stub GT for {}: {}", videoId, e.toString());
        }
    }

    @PreDestroy
    public void shutdown() { worker.shutdownNow(); }

    // ─── worker body ─────────────────────────────────────────────────────
    private void runJob(Job job) {
        // Check the job is still alive in the registry before launching the
        // subprocess. If cancelAll() / remove() dropped it while it sat in
        // the queue, the user expects "cancelled" to mean "the analyzer
        // doesn't run" — not "the analyzer runs but its job is hidden".
        // Without this guard a queued-then-cancelled job would still spawn
        // a Python subprocess (and consume GPU) on its turn.
        if (!jobs.containsKey(job.getId())) {
            log.info("[job {}] cancelled before start — skipping launch", job.getId());
            return;
        }
        try {
            job.setStatus(JobStatus.RUNNING);
            job.setStage("Starting");
            int rc = runner.run(job, (j, stage) -> {
                j.setStage(stage);
                log.info("[job {}] stage → {}", j.getId(), stage);
            });

            // Truth source = does segments.json exist on disk? The analyzer's
            // eval phase happens AFTER segments.json is written and may throw
            // (e.g., on stub GT corner cases) — in that case rc != 0 but the
            // segmentation result is still valid for our UI. Be lenient.
            boolean produced = Files.isRegularFile(paths.segmentsPath(job.getVideoId()));

            if (produced) {
                job.setSegmentsAvailable(true);
                job.setStatus(JobStatus.DONE);
                job.setStage(rc == 0 ? "Done" : "Done (eval skipped)");
                if (rc != 0) {
                    log.info("[job {}] segments.json present despite rc={}; "
                             + "treating as success", job.getId(), rc);
                }
                writeProcessingSidecar(job);
                return;
            }

            // No segments.json — genuine failure.
            job.setStatus(JobStatus.ERROR);
            job.setStage("Error");
            String tail = lastNonBlank(job.snapshotStdout());
            if (rc != 0) {
                job.setError("analyzer exited with code " + rc
                              + (tail == null ? "" : ": " + tail));
                log.warn("[job {}] non-zero exit: {}", job.getId(), rc);
            } else {
                job.setError("analyzer exited 0 but segments.json is missing"
                              + (tail == null ? "" : ": " + tail));
            }
        } catch (Exception e) {
            log.error("[job {}] failed", job.getId(), e);
            job.setError(e.getClass().getSimpleName() + ": " + e.getMessage());
            job.setStatus(JobStatus.ERROR);
            job.setStage("Error");
        }
    }

    /**
     * Persist {startedAt, finishedAt, processingMs} so the UI can show
     * "processed in N seconds" even after a server restart wipes in-memory
     * Job records. Best-effort: failures are logged, not thrown.
     */
    private void writeProcessingSidecar(Job job) {
        if (job.getStartedAt() == null || job.getFinishedAt() == null) return;
        writeProcessingSidecar(job.getVideoId(),
                                job.getStartedAt(), job.getFinishedAt());
    }

    /**
     * Public overload for callers that have a known processingMs but no Job
     * record (e.g. user-uploaded segments.json that includes a
     * pre-computed {@code processingMs} from a prior offline analyzer run).
     * Synthesizes startedAt = now - ms, finishedAt = now so the sidecar
     * shape matches the in-process write.
     */
    public void writeProcessingSidecar(String videoId, long processingMs) {
        long now = System.currentTimeMillis();
        writeProcessingSidecar(videoId, now - processingMs, now);
    }

    private void writeProcessingSidecar(String videoId,
                                         long startedAt, long finishedAt) {
        Path p = paths.processingMetaPath(videoId);
        long ms = finishedAt - startedAt;
        String json = String.format(
            "{\"startedAt\":%d,\"finishedAt\":%d,\"processingMs\":%d}",
            startedAt, finishedAt, ms);
        try {
            Files.createDirectories(p.getParent());
            Files.writeString(p, json, StandardCharsets.UTF_8);
        } catch (IOException e) {
            log.warn("could not write processing sidecar {} for {}: {}",
                     p, videoId, e.toString());
        }
    }

    /** Last non-blank line of stdout — used to surface the analyzer's
     *  own error message into the job-error string. */
    private static String lastNonBlank(List<String> lines) {
        for (int i = lines.size() - 1; i >= 0; i--) {
            String s = lines.get(i);
            if (s != null && !s.isBlank()) return s.trim();
        }
        return null;
    }
}
