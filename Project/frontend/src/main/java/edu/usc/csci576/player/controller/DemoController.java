package edu.usc.csci576.player.controller;

import java.util.List;
import java.util.Map;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import edu.usc.csci576.player.model.Job;
import edu.usc.csci576.player.service.JobService;
import edu.usc.csci576.player.service.PathResolver;

/**
 * Re-run the analyzer on the canonical demo video {@code test_001}. This is
 * mostly useful for first-time visitors with no upload of their own — the
 * existing analyzer cache makes this cheap (warm-run typically &lt; 2 min).
 */
@RestController
@RequestMapping("/api")
public class DemoController {
    private static final String DEMO_ID = "test_001";

    private final JobService jobs;
    private final PathResolver paths;

    @Autowired
    public DemoController(JobService jobs, PathResolver paths) {
        this.jobs = jobs;
        this.paths = paths;
    }

    @PostMapping("/demo")
    public ResponseEntity<?> demo() {
        if (paths.findVideo(DEMO_ID) == null) {
            return ResponseEntity.status(404).body(Map.of(
                    "error", "demo video " + DEMO_ID + ".mp4 not found in any "
                            + "configured videos-search-dirs"));
        }
        Job j = jobs.submit(DEMO_ID, DEMO_ID + ".mp4");
        return ResponseEntity.ok(Map.of("jobs", List.of(j)));
    }
}
