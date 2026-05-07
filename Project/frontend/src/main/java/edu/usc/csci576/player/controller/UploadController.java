package edu.usc.csci576.player.controller;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

import edu.usc.csci576.player.config.AnalyzerProperties;
import edu.usc.csci576.player.model.UploadedVideo;
import edu.usc.csci576.player.model.JobStatus;
import edu.usc.csci576.player.model.Job;
import edu.usc.csci576.player.service.JobService;
import edu.usc.csci576.player.service.PathResolver;

/**
 * Upload + list endpoints. Uploads do NOT trigger the analyzer automatically;
 * the user calls {@code POST /api/process} (see {@link ProcessController}) to
 * run analyzer_v3 on uploaded videos. Until then the file is just playable.
 *
 * <p>Sidecar JSON next to each upload preserves the original filename:
 * {@code upload_00001.meta.json} → {@code {"originalName":"foo.mp4"}}.
 */
@RestController
@RequestMapping("/api")
public class UploadController {
    private static final Logger log = LoggerFactory.getLogger(UploadController.class);

    private final JobService jobs;
    private final AnalyzerProperties props;
    private final PathResolver paths;

    @Autowired
    public UploadController(JobService jobs, AnalyzerProperties props, PathResolver paths) {
        this.jobs = jobs;
        this.props = props;
        this.paths = paths;
    }

    @PostMapping("/upload")
    public ResponseEntity<?> upload(@RequestParam("files") MultipartFile[] files) {
        if (files == null || files.length == 0) {
            return ResponseEntity.badRequest().body(Map.of("error", "no files"));
        }
        Path uploadsDir = Paths.get(props.getVideosDir());
        try {
            Files.createDirectories(uploadsDir);
        } catch (IOException e) {
            return ResponseEntity.internalServerError()
                    .body(Map.of("error", "cannot create uploads dir: " + e.getMessage()));
        }

        List<UploadedVideo> uploaded = new ArrayList<>();
        for (MultipartFile f : files) {
            if (f.isEmpty()) continue;
            String videoId = jobs.mintUploadId();
            Path mp4Dest = uploadsDir.resolve(videoId + ".mp4");
            Path metaDest = uploadsDir.resolve(videoId + ".meta.json");
            try {
                // Write the .meta.json sidecar FIRST (it's tiny — microseconds),
                // then stream the mp4 body. The /api/uploads listing keys off
                // .mp4 presence, so when a poll fires mid-upload it now sees
                // the mp4 with its proper original-filename sidecar already
                // in place — instead of falling back to "upload_NNNNN.mp4"
                // and stickying that wrong name into the dropdown cache
                // (the cache key in app.js was bumped too, but writing in
                // this order also kills the race at the source).
                String origName = f.getOriginalFilename() == null ? videoId + ".mp4"
                                                                  : f.getOriginalFilename();
                String json = "{\"originalName\":" + jsonString(origName) + "}";
                Files.writeString(metaDest, json, StandardCharsets.UTF_8);
                Files.copy(f.getInputStream(), mp4Dest, StandardCopyOption.REPLACE_EXISTING);
                long sz = Files.size(mp4Dest);
                boolean hasSeg = Files.exists(paths.segmentsPath(videoId));
                uploaded.add(new UploadedVideo(videoId, origName, sz, hasSeg,
                        readProcessingMs(videoId)));
                log.info("uploaded {} → {} ({} bytes)", origName, mp4Dest, sz);
            } catch (IOException e) {
                log.error("upload failed for {}: {}", f.getOriginalFilename(), e.toString());
                return ResponseEntity.internalServerError()
                        .body(Map.of("error", "upload write failed: " + e.getMessage()));
            }
        }
        return ResponseEntity.ok(Map.of("uploaded", uploaded));
    }

    /**
     * List uploaded videos in the uploads dir, sorted by mtime ASC. The
     * frontend uses this on init to populate the carousel even after a
     * server restart (so reloading the page doesn't lose your videos).
     */
    @GetMapping("/uploads")
    public ResponseEntity<?> list() {
        Path uploadsDir = Paths.get(props.getVideosDir());
        if (!Files.isDirectory(uploadsDir)) {
            return ResponseEntity.ok(Map.of("uploads", List.of()));
        }
        List<UploadedVideo> result = new ArrayList<>();
        try (var stream = Files.list(uploadsDir)) {
            var mp4s = stream.filter(p -> p.getFileName().toString().endsWith(".mp4"))
                              .sorted(Comparator.comparing(p -> {
                                  try { return Files.getLastModifiedTime(p); }
                                  catch (IOException e) { return null; }
                              }))
                              .toList();
            for (Path p : mp4s) {
                String videoId = stripMp4(p.getFileName().toString());
                String origName = readOriginalName(uploadsDir.resolve(videoId + ".meta.json"))
                                  .orElse(videoId + ".mp4");
                long sz = Files.size(p);
                boolean hasSeg = Files.exists(paths.segmentsPath(videoId));
                result.add(new UploadedVideo(videoId, origName, sz, hasSeg,
                        readProcessingMs(videoId)));
            }
        } catch (IOException e) {
            log.error("list uploads failed", e);
            return ResponseEntity.internalServerError()
                    .body(Map.of("error", "cannot list: " + e.getMessage()));
        }
        return ResponseEntity.ok(Map.of("uploads", result));
    }

    /**
     * Delete a single uploaded video and ALL its derived files (mp4 + meta +
     * stub GT + final segments output + ad-pipeline intermediates + caches).
     * Refuses if a job for this videoId is currently RUNNING — user should
     * Cancel All first or wait. Returns count of deleted files.
     */
    @DeleteMapping("/uploads/{videoId}")
    public ResponseEntity<?> deleteOne(@PathVariable String videoId) {
        Job running = jobs.latestByVideoId(videoId, JobStatus.RUNNING);
        if (running != null) {
            return ResponseEntity.status(409).body(Map.of(
                    "error", "video " + videoId + " is currently processing — "
                           + "Cancel All first or wait for it to finish"));
        }
        int deleted = nukeVideo(videoId);
        // Drop any DONE/QUEUED/ERROR jobs so the UI fully forgets it.
        jobs.removeJobsByVideoId(videoId);
        return ResponseEntity.ok(Map.of("videoId", videoId, "filesDeleted", deleted));
    }

    /**
     * "Reset to factory" — kill any running analyzer, clear all jobs, delete
     * every uploaded mp4 + meta + stub GT + per-video output dir + caches.
     * Counter resets so next upload is upload_00001.
     *
     * <p>Does NOT touch the dev set (test_001-005, ext_*, spl_*) or the
     * analyzer cache for those — only files matching {@code upload_*}.
     */
    @PostMapping("/reset-all")
    public ResponseEntity<?> resetAll() {
        // Kill any running subprocess + clear all queued/error jobs first.
        jobs.cancelAll();
        // Now safe to delete files (no analyzer holding handles).
        Path uploadsDir = Paths.get(props.getVideosDir());
        List<String> videoIds = new ArrayList<>();
        if (Files.isDirectory(uploadsDir)) {
            try (var stream = Files.list(uploadsDir)) {
                for (Path p : stream.toList()) {
                    String n = p.getFileName().toString();
                    if (n.endsWith(".mp4")) videoIds.add(stripMp4(n));
                }
            } catch (IOException e) {
                return ResponseEntity.internalServerError()
                        .body(Map.of("error", "scan failed: " + e.getMessage()));
            }
        }
        int totalFiles = 0;
        for (String vid : videoIds) {
            totalFiles += nukeVideo(vid);
            jobs.removeJobsByVideoId(vid);
        }
        jobs.resetUploadCounter();
        log.info("/api/reset-all deleted {} videos, {} files total",
                 videoIds.size(), totalFiles);
        return ResponseEntity.ok(Map.of(
                "videosDeleted", videoIds.size(),
                "filesDeleted", totalFiles));
    }

    /**
     * Best-effort recursive deletion of every file/dir tied to one videoId.
     * Returns count of files+dirs deleted. Errors per-file are logged but
     * don't abort the operation.
     */
    private int nukeVideo(String videoId) {
        Path projectRoot = Paths.get(props.getProjectRoot());
        Path videosDir = Paths.get(props.getVideosDir());
        Path segmentsDir = Paths.get(props.getSegmentsDir());
        // Single files to remove. The first 4 are user-visible (jar-relative
        // by default); the last 5 are analyzer-internal cache files that only
        // exist if the user actually ran the full pipeline.
        Path[] singleFiles = {
            videosDir.resolve(videoId + ".mp4"),
            videosDir.resolve(videoId + ".meta.json"),
            segmentsDir.resolve(videoId + ".json"),
            segmentsDir.resolve(videoId + ".processing.json"),
            projectRoot.resolve("analyzer_v3/cache/transcripts").resolve(videoId + ".json"),
            projectRoot.resolve("analyzer_v3/cache/clip_embeddings").resolve("clip_img_emb_" + videoId + ".npz"),
            projectRoot.resolve("analyzer_v3/cache/clap_embeddings").resolve("clap_emb_" + videoId + ".npz"),
            projectRoot.resolve("analyzer_v3/cache/shots").resolve(videoId + ".shots.json"),
            projectRoot.resolve("analyzer_v3/cache/ts_signals").resolve(videoId + ".json"),
        };
        // Analyzer's own per-video output dirs (only present if Process Videos
        // ran). Demo-only users won't have these.
        Path[] dirs = {
            projectRoot.resolve("analyzer_v3/output").resolve(videoId),
            projectRoot.resolve("analyzer_v3/output").resolve("v3_" + videoId),
        };
        // Glob patterns: frame_match_hash files have suffix-encoded params
        Path frameMatchDir = projectRoot.resolve("analyzer_v3/cache/frame_match_hashes");
        int count = 0;
        for (Path p : singleFiles) {
            try {
                if (Files.deleteIfExists(p)) count++;
            } catch (IOException e) {
                log.warn("delete {} failed: {}", p, e.toString());
            }
        }
        for (Path d : dirs) {
            count += deleteRecursive(d);
        }
        if (Files.isDirectory(frameMatchDir)) {
            try (var stream = Files.list(frameMatchDir)) {
                String prefix = "frame_match_hash_" + videoId + "_";
                for (Path p : stream.toList()) {
                    if (p.getFileName().toString().startsWith(prefix)) {
                        try { if (Files.deleteIfExists(p)) count++; }
                        catch (IOException e) { log.warn("delete {} failed", p); }
                    }
                }
            } catch (IOException e) {
                log.warn("scan frame_match_hashes failed: {}", e.toString());
            }
        }
        return count;
    }

    private int deleteRecursive(Path root) {
        if (!Files.exists(root)) return 0;
        int[] count = {0};
        try {
            Files.walk(root)
                 .sorted(java.util.Comparator.reverseOrder())   // children before parent
                 .forEach(p -> {
                     try { if (Files.deleteIfExists(p)) count[0]++; }
                     catch (IOException e) { log.warn("rm {} failed: {}", p, e.toString()); }
                 });
        } catch (IOException e) {
            log.warn("walk {} failed: {}", root, e.toString());
        }
        return count[0];
    }

    private static String stripMp4(String name) {
        return name.endsWith(".mp4") ? name.substring(0, name.length() - 4) : name;
    }

    /** Read processingMs from .processing.json sidecar; null if missing. */
    private Long readProcessingMs(String videoId) {
        Path p = paths.processingMetaPath(videoId);
        if (!Files.isRegularFile(p)) return null;
        try {
            String s = Files.readString(p, java.nio.charset.StandardCharsets.UTF_8);
            int i = s.indexOf("\"processingMs\"");
            if (i < 0) return null;
            int colon = s.indexOf(':', i);
            int end = s.length();
            for (int j = colon + 1; j < s.length(); j++) {
                char c = s.charAt(j);
                if (c == ',' || c == '}') { end = j; break; }
            }
            String num = s.substring(colon + 1, end).trim();
            return Long.parseLong(num);
        } catch (Exception e) {
            return null;
        }
    }

    private static java.util.Optional<String> readOriginalName(Path metaJson) {
        if (!Files.isRegularFile(metaJson)) return java.util.Optional.empty();
        try {
            String s = Files.readString(metaJson, StandardCharsets.UTF_8);
            // Tiny ad-hoc parse — sidecar is always {"originalName":"..."}.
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

    /** Bare-bones JSON string escape — sidecar only stores the filename. */
    private static String jsonString(String s) {
        StringBuilder sb = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            if (c == '"' || c == '\\') sb.append('\\').append(c);
            else if (c < 0x20) sb.append(' ');
            else sb.append(c);
        }
        return sb.append('"').toString();
    }
}
