package edu.usc.csci576.player.controller;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import edu.usc.csci576.player.model.Job;
import edu.usc.csci576.player.service.JobService;

/** Read-only views of the in-memory job queue, plus dismissal endpoints. */
@RestController
@RequestMapping("/api")
public class JobsController {
    private final JobService jobs;

    @Autowired
    public JobsController(JobService jobs) { this.jobs = jobs; }

    /** All jobs in arrival order. The frontend polls this every 2s. */
    @GetMapping("/jobs")
    public Map<String, Object> list() {
        return Map.of("jobs", jobs.snapshot());
    }

    /** Full DTO including the stdout tail — useful for debugging from the UI. */
    @GetMapping("/jobs/{id}")
    public ResponseEntity<Map<String, Object>> get(@PathVariable String id) {
        Job j = jobs.get(id);
        if (j == null) return ResponseEntity.notFound().build();
        // LinkedHashMap so the JSON keeps a stable, readable field order.
        Map<String, Object> dto = new LinkedHashMap<>();
        dto.put("id", j.getId());
        dto.put("videoId", j.getVideoId());
        dto.put("filename", j.getFilename());
        dto.put("status", j.getStatus());
        dto.put("stage", j.getStage());
        dto.put("error", j.getError());
        dto.put("segmentsAvailable", j.isSegmentsAvailable());
        dto.put("createdAt", j.getCreatedAt());
        dto.put("createdAtIso", j.getCreatedAtIso());
        dto.put("finishedAt", j.getFinishedAt());
        dto.put("stdoutTail", j.snapshotStdout());
        return ResponseEntity.ok(dto);
    }

    /** Convenience for "is there at least one done job we can show?" */
    @GetMapping("/jobs/done")
    public Map<String, Object> done() {
        List<Job> all = jobs.snapshot();
        return Map.of("jobs", all.stream()
                .filter(j -> j.isSegmentsAvailable())
                .toList());
    }

    /**
     * Dismiss a single job. RUNNING jobs cannot be dismissed (let them
     * finish). Returns 404 if no such job, 409 if it's currently running.
     */
    @DeleteMapping("/jobs/{id}")
    public ResponseEntity<Map<String, Object>> remove(@PathVariable String id) {
        Job j = jobs.get(id);
        if (j == null) return ResponseEntity.notFound().build();
        if (!jobs.remove(id)) {
            return ResponseEntity.status(409).body(Map.of(
                    "error", "cannot dismiss a running job — wait for it to finish"));
        }
        return ResponseEntity.ok(Map.of("removed", id));
    }

    /** Drop every job currently in ERROR. Returns the count cleared. */
    @PostMapping("/jobs/clear-errors")
    public Map<String, Object> clearErrors() {
        return Map.of("cleared", jobs.clearAllErrors());
    }

    /**
     * Cancel everything: kill running subprocess, drop queued + errored jobs.
     * DONE jobs (with segments.json) are preserved so the user keeps the
     * results of completed runs. Returns counts per category.
     */
    @PostMapping("/cancel-all")
    public Map<String, Object> cancelAll() {
        JobService.CancelResult r = jobs.cancelAll();
        return Map.of("killed", r.killed(),
                      "dequeued", r.dequeued(),
                      "errorsCleared", r.errorsCleared());
    }
}
