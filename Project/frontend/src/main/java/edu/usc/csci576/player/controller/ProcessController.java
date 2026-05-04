package edu.usc.csci576.player.controller;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import edu.usc.csci576.player.config.AnalyzerProperties;
import edu.usc.csci576.player.model.Job;
import edu.usc.csci576.player.service.JobService;
import edu.usc.csci576.player.service.PathResolver;

/**
 * "Process Videos" trigger. Scans the uploads dir for .mp4 files that don't
 * yet have segments.json and queues them as analyzer jobs. The user can also
 * pass {@code ?ids=upload_00001,upload_00002} to limit which uploads to run.
 *
 * <p>Returns a richer DTO than just {@code queued}: also reports {@code skipped}
 * (already-segmented) so the user can see why a click had "no effect" when
 * everything is up-to-date. ERROR jobs for the same videoId are auto-cleared
 * by {@link JobService#submit} on retry.
 */
@RestController
@RequestMapping("/api")
public class ProcessController {
    private static final Logger log = LoggerFactory.getLogger(ProcessController.class);

    private final JobService jobs;
    private final AnalyzerProperties props;
    private final PathResolver paths;

    @Autowired
    public ProcessController(JobService jobs, AnalyzerProperties props, PathResolver paths) {
        this.jobs = jobs;
        this.props = props;
        this.paths = paths;
    }

    @PostMapping("/process")
    public ResponseEntity<?> processAll(
            @RequestParam(value = "ids", required = false) String ids,
            @RequestParam(value = "quality", required = false) String quality) {
        Path uploadsDir = Paths.get(props.getVideosUploadedDir());
        if (!Files.isDirectory(uploadsDir)) {
            return ResponseEntity.ok(Map.of("queued", List.of(),
                                            "skipped", List.of(),
                                            "message", "no uploads dir yet"));
        }
        List<String> idFilter = ids == null || ids.isBlank()
                ? null
                : List.of(ids.split(","));
        // Normalize quality. Accept "fast" / "standard" / "high"; default = standard.
        String chosenQuality;
        if ("fast".equalsIgnoreCase(quality)) {
            chosenQuality = "fast";
        } else if ("high".equalsIgnoreCase(quality)) {
            chosenQuality = "high";
        } else {
            chosenQuality = "standard";
        }

        List<Job> queued = new ArrayList<>();
        List<Map<String, String>> skipped = new ArrayList<>();
        try (var stream = Files.list(uploadsDir)) {
            // Sort by filename ASC so multi-upload batches process in
            // intuitive order (upload_00001 before upload_00002), not
            // whatever order Files.list happens to yield from the FS.
            var sorted = stream.filter(x -> x.getFileName().toString().endsWith(".mp4"))
                                .sorted(java.util.Comparator.comparing(p -> p.getFileName().toString()))
                                .toList();
            for (Path p : sorted) {
                String videoId = stripMp4(p.getFileName().toString());
                if (idFilter != null && !idFilter.contains(videoId)) continue;
                if (Files.exists(paths.segmentsPath(videoId))) {
                    log.info("skipping {} — segments.json already exists", videoId);
                    Map<String, String> entry = new LinkedHashMap<>();
                    entry.put("videoId", videoId);
                    entry.put("reason", "already-processed");
                    skipped.add(entry);
                    continue;
                }
                // Dedupe: if a QUEUED / RUNNING job already exists for this
                // videoId (e.g. user double-clicked Process Videos), skip
                // re-queuing instead of stacking duplicates in the executor.
                if (jobs.activeByVideoId(videoId) != null) {
                    log.info("skipping {} — already queued/running", videoId);
                    Map<String, String> entry = new LinkedHashMap<>();
                    entry.put("videoId", videoId);
                    entry.put("reason", "already-queued");
                    skipped.add(entry);
                    continue;
                }
                String origName = readOriginalName(uploadsDir.resolve(videoId + ".meta.json"))
                                  .orElse(videoId + ".mp4");
                queued.add(jobs.submit(videoId, origName, chosenQuality));
            }
        } catch (IOException e) {
            return ResponseEntity.internalServerError()
                    .body(Map.of("error", "cannot scan uploads: " + e.getMessage()));
        }
        log.info("/api/process queued {} jobs (quality={}), skipped {}",
                 queued.size(), chosenQuality, skipped.size());
        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("queued", queued);
        resp.put("skipped", skipped);
        resp.put("quality", chosenQuality);
        return ResponseEntity.ok(resp);
    }

    private static String stripMp4(String name) {
        return name.endsWith(".mp4") ? name.substring(0, name.length() - 4) : name;
    }

    private static java.util.Optional<String> readOriginalName(Path metaJson) {
        if (!Files.isRegularFile(metaJson)) return java.util.Optional.empty();
        try {
            String s = Files.readString(metaJson, StandardCharsets.UTF_8);
            int i = s.indexOf("\"originalName\"");
            if (i < 0) return java.util.Optional.empty();
            int colon = s.indexOf(':', i);
            int q1 = s.indexOf('"', colon + 1);
            int q2 = s.indexOf('"', q1 + 1);
            if (q1 < 0 || q2 < 0) return java.util.Optional.empty();
            return java.util.Optional.of(s.substring(q1 + 1, q2));
        } catch (IOException e) {
            return java.util.Optional.empty();
        }
    }
}
