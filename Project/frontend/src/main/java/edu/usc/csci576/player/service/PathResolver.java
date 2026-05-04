package edu.usc.csci576.player.service;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import edu.usc.csci576.player.config.AnalyzerProperties;

/**
 * Resolves on-disk paths for everything the frontend reads or writes.
 *
 * <p>Two anchor dirs:
 * <ul>
 *   <li>{@code baseDir} (default = jar's parent) holds user-visible files:
 *     uploaded videos, uploaded segments JSONs, processing-time sidecars.
 *     Cross-platform; created on first startup if missing.</li>
 *   <li>{@code projectRoot} (default = {@code ../}) holds analyzer-internal
 *     artifacts: per-candidate VLM verdicts, ASR transcript cache. These only
 *     exist if the user has the full Python pipeline + has clicked "Process
 *     Videos" — a demo-only user (jar + pre-baked JSONs) doesn't need them.</li>
 * </ul>
 */
@Service
public class PathResolver {
    private final AnalyzerProperties props;

    @Autowired
    public PathResolver(AnalyzerProperties props) { this.props = props; }

    /**
     * @return the absolute path to {@code <videoId>.mp4} or {@code null} if none
     *         of the configured search dirs hold it. The user uploads dir
     *         ({@code <baseDir>/videos/}) is always searched first; additional
     *         {@link AnalyzerProperties#getVideosSearchDirs} entries (e.g. the
     *         maintainer's {@code Project Material/videos_with_ads/}) are
     *         tried after.
     */
    public Path findVideo(String videoId) {
        for (String d : props.getVideosSearchDirs()) {
            Path p = Paths.get(d, videoId + ".mp4");
            if (Files.isRegularFile(p)) return p;
        }
        return null;
    }

    /**
     * @return the path where this video's {@code segments.json} is stored.
     *         File may not exist yet (analyzer hasn't run, or user hasn't
     *         uploaded a JSON for this id). Used both for reads (GET
     *         /api/segments) and writes (analyzer subprocess + PUT
     *         /api/segments).
     */
    public Path segmentsPath(String videoId) {
        return Paths.get(props.getSegmentsDir(), videoId + ".json");
    }

    /**
     * @return existing GT json path or {@code null} if none exists. Searches
     *         the maintainer-side dirs in {@link AnalyzerProperties#getGtSearchDirs}.
     *         Demo-only users can ignore this — it only feeds the analyzer's
     *         eval phase.
     */
    public Path findGt(String videoId) {
        for (String d : props.getGtSearchDirs()) {
            Path p = Paths.get(d, videoId + ".json");
            if (Files.isRegularFile(p)) return p;
        }
        return null;
    }

    /**
     * @return where the v2 ad-pipeline writes its per-candidate VLM verdicts
     *         ({@code Project/analyzer_v3/output/v3_<videoId>/verdicts.json}).
     *         File may not exist (analyzer never ran, or only a JSON was
     *         uploaded). This is project-root-anchored — only relevant when
     *         the analyzer is set up.
     */
    public Path verdictsPath(String videoId) {
        return Paths.get(props.getProjectRoot(), "analyzer_v3", "output",
                "v3_" + videoId, "verdicts.json");
    }

    /**
     * Whisper ASR cache produced by the analyzer. File may not exist for
     * videos that were never processed.
     */
    public Path transcriptPath(String videoId) {
        return Paths.get(props.getProjectRoot(), "analyzer_v3", "cache",
                "transcripts", videoId + ".json");
    }

    /**
     * Sidecar written next to segments.json when a job completes. Stores
     * {startedAt, finishedAt, processingMs} so the "processed in N seconds"
     * badge survives a server restart.
     */
    public Path processingMetaPath(String videoId) {
        return Paths.get(props.getSegmentsDir(), videoId + ".processing.json");
    }
}
