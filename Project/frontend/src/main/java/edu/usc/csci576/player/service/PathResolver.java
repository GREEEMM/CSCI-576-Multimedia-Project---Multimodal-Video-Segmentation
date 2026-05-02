package edu.usc.csci576.player.service;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import edu.usc.csci576.player.config.AnalyzerProperties;

/**
 * "First-match-wins" lookup across all known video / GT directories. Mirrors
 * {@code analyzer_v3.config.video_path()} and {@code .gt_path()} so the Java
 * side resolves files exactly like the Python pipeline.
 */
@Service
public class PathResolver {
    private final AnalyzerProperties props;

    @Autowired
    public PathResolver(AnalyzerProperties props) { this.props = props; }

    /**
     * @return the absolute path to {@code <videoId>.mp4} or {@code null} if none
     *         of the configured search dirs hold it.
     */
    public Path findVideo(String videoId) {
        for (String d : props.getVideosSearchDirs()) {
            Path p = Paths.get(d, videoId + ".mp4");
            if (Files.isRegularFile(p)) return p;
        }
        return null;
    }

    /**
     * @return the path where analyzer_v3 writes {@code segments.json} for this
     *         video (file may not yet exist).
     */
    public Path segmentsPath(String videoId) {
        return Paths.get(props.getProjectRoot(), "analyzer_v3", "output",
                videoId, "segments.json");
    }

    /**
     * @return existing GT json path (Python-side {@code video_info*} dirs)
     *         or {@code null} if no GT exists for this videoId. Mirrors the
     *         analyzer's {@code gt_path()} search order.
     */
    public Path findGt(String videoId) {
        for (String d : props.getGtSearchDirs()) {
            Path p = Paths.get(d, videoId + ".json");
            if (Files.isRegularFile(p)) return p;
        }
        return null;
    }

    /**
     * @return where to write a stub GT for an upload (always {@code video_info_uploaded/}).
     *         The Python {@code analyzer_v3.config.gt_path} searches GT_DIRS in
     *         order, so as long as this dir is in the list, the stub will be
     *         picked up.
     */
    public Path uploadedGtPath(String videoId) {
        return Paths.get(props.getGtUploadedDir(), videoId + ".json");
    }

    /**
     * @return the path where the v2 ad-pipeline writes its per-candidate
     *         VLM verdicts ({@code analyzer_v3/output/v3_<videoId>/verdicts.json}).
     *         File may not exist; caller checks.
     */
    public Path verdictsPath(String videoId) {
        return Paths.get(props.getProjectRoot(), "analyzer_v3", "output",
                "v3_" + videoId, "verdicts.json");
    }

    /**
     * Whisper ASR cache produced by the analyzer. Contains
     * {@code {segments: [{start, end, text, hallucination?}], language, ...}}.
     * File may not exist for videos that were never processed.
     */
    public Path transcriptPath(String videoId) {
        return Paths.get(props.getProjectRoot(), "analyzer_v3", "cache",
                "transcripts", videoId + ".json");
    }

    /**
     * Sidecar written next to segments.json when a job completes successfully.
     * Stores {startedAt, finishedAt, processingMs} so the "processed in N
     * seconds" badge survives a server restart (in-memory Job records die).
     */
    public Path processingMetaPath(String videoId) {
        return Paths.get(props.getProjectRoot(), "analyzer_v3", "output",
                videoId, ".processing.json");
    }
}
