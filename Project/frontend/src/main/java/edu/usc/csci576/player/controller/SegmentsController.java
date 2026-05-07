package edu.usc.csci576.player.controller;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import edu.usc.csci576.player.model.JobStatus;
import edu.usc.csci576.player.service.JobService;
import edu.usc.csci576.player.service.PathResolver;

/**
 * Proxies the on-disk {@code segments.json} produced by analyzer_v3. We
 * stream the bytes verbatim so the frontend sees exactly what the analyzer
 * wrote — no re-serialization, no field renaming.
 *
 * <p>The {@code PUT} endpoint accepts a user-supplied metadata JSON and
 * writes it to the same on-disk location the analyzer would write to. This
 * lets a JSON upload survive a page refresh, a carousel switch, and (most
 * importantly) makes /api/process correctly skip the video on re-run since
 * the on-disk segments.json already exists.
 */
@RestController
@RequestMapping("/api")
public class SegmentsController {
    private static final Logger log = LoggerFactory.getLogger(SegmentsController.class);

    private final PathResolver paths;
    private final JobService jobs;
    private final ObjectMapper mapper = new ObjectMapper();

    @Autowired
    public SegmentsController(PathResolver paths, JobService jobs) {
        this.paths = paths;
        this.jobs = jobs;
    }

    @GetMapping("/segments/{videoId}")
    public ResponseEntity<String> segments(@PathVariable String videoId) {
        return readJson(paths.segmentsPath(videoId));
    }

    /**
     * Persist a user-supplied metadata JSON for {@code videoId}. The body is
     * written verbatim to the analyzer's segments.json location, so subsequent
     * GETs return the same bytes and /api/process treats the video as already
     * segmented (skipping it).
     *
     * <p>Frontend invokes this after a successful Case 1/Case 2 JSON-pairing
     * to remove the "ephemeral attachment" footgun (refresh / arrow-switch
     * dropping the data).
     */
    @PutMapping("/segments/{videoId}")
    public ResponseEntity<?> putSegments(@PathVariable String videoId,
                                         @RequestBody String body) {
        if (body == null || body.isBlank()) {
            return ResponseEntity.badRequest().body(Map.of("error", "empty body"));
        }
        // Refuse if the analyzer is currently writing to the same target —
        // otherwise our PUT and the analyzer's final write race, and the user
        // ends up with whichever finished last (typically the analyzer's).
        if (jobs.latestByVideoId(videoId, JobStatus.RUNNING) != null) {
            return ResponseEntity.status(409).body(Map.of(
                    "error", "video " + videoId + " is currently being analyzed; "
                           + "cancel the run first or wait for it to finish"));
        }
        Path target = paths.segmentsPath(videoId);
        try {
            Files.createDirectories(target.getParent());
            Files.writeString(target, body, StandardCharsets.UTF_8);
            log.info("persisted user JSON for {} → {} ({} bytes)",
                     videoId, target, body.length());
            // Demo helper: if the user-supplied JSON includes a top-level
            // numeric `processingMs` (or snake-case `processing_ms`), write a
            // matching .processing.json sidecar so the "processed in M:SS"
            // badge appears for this video too. Lets the demo flow "run one
            // video for real, cancel the rest, then upload pre-computed
            // JSONs that still show their offline elapsed time".
            Long pms = extractProcessingMs(body);
            if (pms != null && pms > 0) {
                jobs.writeProcessingSidecar(videoId, pms);
                log.info("wrote .processing.json sidecar for {} ({} ms)", videoId, pms);
            }
            return ResponseEntity.ok(Map.of(
                    "videoId", videoId,
                    "path", target.toString(),
                    "bytes", body.length(),
                    "processingMs", pms == null ? -1L : pms));
        } catch (IOException e) {
            log.warn("persist segments for {} failed: {}", videoId, e.toString());
            return ResponseEntity.internalServerError()
                    .body(Map.of("error", "write failed: " + e.getMessage()));
        }
    }

    private Long extractProcessingMs(String body) {
        try {
            JsonNode root = mapper.readTree(body);
            for (String name : new String[]{"processingMs", "processing_ms"}) {
                JsonNode v = root.get(name);
                if (v != null && v.isNumber()) return v.asLong();
            }
        } catch (Exception ignored) {
            // body might be malformed JSON; the file write above already
            // succeeded, so we just skip the sidecar.
        }
        return null;
    }

    /**
     * Per-candidate VLM verdicts (full reason text, brand_hint, etc.) from
     * the ad pipeline. Useful for the frontend to show WHY the analyzer
     * called something an ad — especially valuable when the segment title
     * fell back to plain "Advertisement" because brand_hint was empty.
     */
    @GetMapping("/verdicts/{videoId}")
    public ResponseEntity<String> verdicts(@PathVariable String videoId) {
        return readJson(paths.verdictsPath(videoId));
    }

    /**
     * Whisper ASR transcript for the video — used by the frontend's CC
     * (closed-caption) toggle. Same file the intro/outro detector reads.
     */
    @GetMapping("/transcript/{videoId}")
    public ResponseEntity<String> transcript(@PathVariable String videoId) {
    Path p = paths.transcriptPath(videoId);

    if (!Files.isRegularFile(p)) {
        String empty = """
        {
          "text": "",
          "language": "unknown",
          "segments": [],
          "asr_gaps": []
        }
        """;

        return ResponseEntity.ok()
                .contentType(MediaType.APPLICATION_JSON)
                .body(empty);
    }

    return readJson(p);
}

    private static ResponseEntity<String> readJson(Path p) {
        if (!Files.isRegularFile(p)) {
            return ResponseEntity.notFound().build();
        }
        try {
            String body = Files.readString(p, StandardCharsets.UTF_8);
            return ResponseEntity.ok()
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(body);
        } catch (Exception e) {
            return ResponseEntity.status(500).body("{\"error\":\"" + e.getMessage() + "\"}");
        }
    }
}
