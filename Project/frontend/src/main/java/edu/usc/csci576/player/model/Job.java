package edu.usc.csci576.player.model;

import java.time.Instant;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.UUID;

import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.annotation.JsonProperty;

/**
 * One per upload (or demo invocation). Mutated by JobService on the executor
 * thread; read by the polling REST endpoint. Volatile fields keep the read
 * side cheap without a full lock.
 */
public class Job {
    private final String id = UUID.randomUUID().toString();
    private final String videoId;
    private final String filename;
    /** "fast", "standard", or "high" — picks the VLM model the analyzer
     *  subprocess loads. Set by ProcessController from the user's frontend
     *  choice. Maps to (4B-4bit / 8B-4bit / 8B-6bit) in AnalyzerRunner. */
    private final String quality;
    private final long createdAt = System.currentTimeMillis();

    private volatile JobStatus status = JobStatus.QUEUED;
    /** UI-friendly current stage, e.g. "Whisper transcription". */
    private volatile String stage = "Waiting in queue";
    private volatile String error;
    private volatile Long startedAt;     // set when status flips to RUNNING
    private volatile Long finishedAt;
    private volatile boolean segmentsAvailable;
    /** Live subprocess reference so we can cancel via destroyForcibly().
     *  Marked volatile so the cancel thread sees the latest value. */
    @JsonIgnore
    private volatile Process process;

    /**
     * Rolling tail of stdout (last ~80 lines) for /api/jobs/{id} debugging.
     * Wrapped by JobService access; the queue itself is unsynchronized but
     * the consumer reads under the same lock that the producer writes under.
     */
    @JsonIgnore
    private final Deque<String> stdoutTail = new ArrayDeque<>();
    private static final int STDOUT_TAIL_MAX = 80;

    public Job(String videoId, String filename) {
        this(videoId, filename, "standard");
    }

    public Job(String videoId, String filename, String quality) {
        this.videoId = videoId;
        this.filename = filename;
        this.quality = (quality == null || quality.isBlank()) ? "standard" : quality;
    }

    /** Append a stdout line, capped to {@link #STDOUT_TAIL_MAX}. */
    public synchronized void appendStdout(String line) {
        if (stdoutTail.size() >= STDOUT_TAIL_MAX) {
            stdoutTail.pollFirst();
        }
        stdoutTail.addLast(line);
    }

    public synchronized java.util.List<String> snapshotStdout() {
        return new java.util.ArrayList<>(stdoutTail);
    }

    // ─── getters (all serialized) ─────────────────────────────────────────
    public String getId() { return id; }
    public String getVideoId() { return videoId; }
    public String getFilename() { return filename; }
    public String getQuality() { return quality; }
    @JsonProperty("createdAt") public long getCreatedAt() { return createdAt; }
    public JobStatus getStatus() { return status; }
    public String getStage() { return stage; }
    public String getError() { return error; }
    public Long getStartedAt() { return startedAt; }
    public Long getFinishedAt() { return finishedAt; }
    public boolean isSegmentsAvailable() { return segmentsAvailable; }

    /** Wall-clock processing duration (ms): from RUNNING until DONE/ERROR.
     *  While still RUNNING, returns elapsed-so-far. Null until startedAt set. */
    @JsonProperty("processingMs")
    public Long getProcessingMs() {
        if (startedAt == null) return null;
        long end = (finishedAt != null) ? finishedAt : System.currentTimeMillis();
        return end - startedAt;
    }

    // ─── setters (mutated by JobService only) ────────────────────────────
    public void setStatus(JobStatus status) {
        this.status = status;
        if (status == JobStatus.RUNNING && this.startedAt == null) {
            this.startedAt = System.currentTimeMillis();
        }
        if (status == JobStatus.DONE || status == JobStatus.ERROR) {
            this.finishedAt = System.currentTimeMillis();
        }
    }
    public void setStage(String stage) { this.stage = stage; }
    public void setError(String error) { this.error = error; }
    public void setSegmentsAvailable(boolean v) { this.segmentsAvailable = v; }

    @JsonIgnore public Process getProcess() { return process; }
    public void setProcess(Process p) { this.process = p; }

    /** Convenience for human-readable timestamps if a future client wants them. */
    @JsonProperty("createdAtIso")
    public String getCreatedAtIso() { return Instant.ofEpochMilli(createdAt).toString(); }
}
