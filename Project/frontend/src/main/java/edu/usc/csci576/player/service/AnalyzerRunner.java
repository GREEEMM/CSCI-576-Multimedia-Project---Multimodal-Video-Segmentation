package edu.usc.csci576.player.service;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.function.BiConsumer;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import edu.usc.csci576.player.config.AnalyzerProperties;
import edu.usc.csci576.player.model.Job;
import java.nio.file.Path;

/**
 * Wraps the {@code python -m analyzer_v3.run <video_id>} subprocess. The
 * Python pipeline prints prefixed lines per stage; we map those to UI labels
 * and push them onto the {@link Job} via the supplied stage-callback.
 *
 * <p>This class is stateless — one shared instance across the executor.
 */
@Service
public class AnalyzerRunner {
    private static final Logger log = LoggerFactory.getLogger(AnalyzerRunner.class);

    /**
     * Ordered list (most-specific prefix first) of stdout-prefix → UI-label
     * mappings. The matcher walks the list in order and uses the first hit
     * so {@code "  [intro_outro] candidate"} doesn't collide with
     * {@code "  [intro_outro] transcript"}.
     */
    private static final List<Map.Entry<String, String>> STAGE_RULES = List.of(
            // [parallel] is checked FIRST and matches the wrapper print emitted
            // by run.py's parallel pre-process (silence_black + repetition +
            // Whisper running concurrently). Keep this above the per-detector
            // rules — the inner detectors still emit `[silence_black]` /
            // `[repetition]` / `[intro_outro] transcript` lines from their
            // worker threads, but those are consumed AFTER the [parallel]
            // banner so the badge briefly cycles through them, then settles
            // on the next stage. Set DISABLE_PARALLEL_PREPROCESS=1 to skip.
            Map.entry("  [parallel]",               "Pre-process (silence_black + repetition + whisper, parallel)"),
            Map.entry("  [silence_black]",          "Detecting silence + black frames"),
            Map.entry("  [repetition]",             "Detecting repetitions"),
            Map.entry("  [intro_outro] transcript", "Whisper transcription"),
            Map.entry("  [intro_outro] candidate",  "Intro/outro VLM scan"),
            Map.entry("  [intro_outro] intro sub",  "Intro/outro VLM scan"),
            Map.entry("  [intro_outro] outro sub",  "Intro/outro VLM scan"),
            Map.entry("  [intro_outro]",            "Intro/outro detection"),
            Map.entry("  [ad_refine]",              "Refining ad boundaries"),
            Map.entry("  [ads]",                    "Ad pipeline"),
            Map.entry("  [content]",                "Generating chapter titles"),
            Map.entry("  wrote:",                   "Done")
    );

    private final AnalyzerProperties props;
    private final PathResolver paths;

    @Autowired
    public AnalyzerRunner(AnalyzerProperties props, PathResolver paths) {
        this.props = props;
        this.paths = paths;
    }

    /**
     * Run the analyzer to completion.
     *
     * @param job          job whose state we update
     * @param onStageChange notified once per UI-stage transition with
     *                      {@code (job, newStageLabel)}
     * @return process exit code (0 == success, non-zero == failure)
     */
    public int run(Job job, BiConsumer<Job, String> onStageChange)
            throws IOException, InterruptedException {

        // Pass the input video's abs path + the segments output abs path
        // explicitly. This decouples the analyzer from the frontend's storage
        // layout — uploaded videos live in baseDir/videos/, segments go to
        // baseDir/segments/, and the analyzer doesn't need to know either.
        Path videoIn = paths.findVideo(job.getVideoId());
        Path segmentsOut = paths.segmentsPath(job.getVideoId());
        List<String> cmd = new ArrayList<>(List.of(
                props.getPythonBin(),
                "-u",                             // unbuffered stdout = real-time stages
                "-m", "analyzer_v3.run",
                job.getVideoId(),
                "--segments-out", segmentsOut.toAbsolutePath().toString()
        ));
        if (videoIn != null) {
            cmd.add("--video-path");
            cmd.add(videoIn.toAbsolutePath().toString());
        }
        // Otherwise let the analyzer fall back to its own VIDEOS_DIRS lookup
        // (covers the maintainer-CLI test_NNN flow with files in
        // Project Material/videos_with_ads/).
        log.info("[job {}] launching: {} (cwd={})", job.getId(),
                String.join(" ", cmd), props.getProjectRoot());

        ProcessBuilder pb = new ProcessBuilder(cmd)
                .directory(new File(props.getProjectRoot()))
                .redirectErrorStream(true);   // stderr → stdout for unified stage parsing
        // Plumb the user's quality choice → VLM_MODEL env var so the analyzer
        // (config.py reads `os.environ["VLM_MODEL"]`) loads the right model.
        // Default ("standard") matches config.py's hardcoded default; we still
        // set it explicitly so logs show what was used.
        pb.environment().put("VLM_MODEL", vlmModelFor(job.getQuality()));

        Process p = pb.start();
        // Stash on the Job so JobService.cancelAll() can destroyForcibly().
        job.setProcess(p);

        try (BufferedReader r = new BufferedReader(
                new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            String currentStage = job.getStage();
            // Parallel-mode state: while inside the analyzer's parallel
            // pre-process block (silence_black + repetition + Whisper running
            // concurrently), worker threads still emit their per-detector
            // [silence_black] / [repetition] / [intro_outro] transcript lines
            // — without this state, the badge would flicker through those
            // labels mid-block. We swallow them while in parallel mode and
            // exit on the first line that maps to a stage outside the
            // parallel set (e.g. [intro_outro] candidate / [ads]).
            boolean inParallel = false;
            while ((line = r.readLine()) != null) {
                job.appendStdout(line);
                String mapped = matchStage(line);
                if (mapped == null) continue;
                if (mapped.startsWith("Pre-process")) {
                    if (line.contains("running")) inParallel = true;
                    // "all done" line: badge already shows Pre-process; no transition needed.
                } else if (inParallel) {
                    if (mapped.equals("Detecting silence + black frames")
                            || mapped.equals("Detecting repetitions")
                            || mapped.equals("Whisper transcription")) {
                        continue;   // suppress, stay on Pre-process (parallel)
                    }
                    inParallel = false;   // a real next-stage marker — leave parallel mode
                }
                if (!mapped.equals(currentStage)) {
                    currentStage = mapped;
                    onStageChange.accept(job, mapped);
                }
            }
        }

        // Cap process wait — analyzer should finish in single-digit minutes
        // per video; if it hangs longer, kill it and let the caller mark error.
        boolean exited = p.waitFor(30, TimeUnit.MINUTES);
        if (!exited) {
            p.destroyForcibly();
            throw new IOException("analyzer subprocess timeout (>30 min)");
        }
        return p.exitValue();
    }

    /** First matching prefix from {@link #STAGE_RULES} or {@code null}. */
    private static String matchStage(String line) {
        for (Map.Entry<String, String> e : STAGE_RULES) {
            if (line.startsWith(e.getKey())) return e.getValue();
        }
        return null;
    }

    /**
     * Map the user-facing quality label to an MLX VLM model identifier.
     * Both pre-downloaded; see RELEASE.md for the speed/F1 sweep numbers.
     */
    private static String vlmModelFor(String quality) {
        if ("fast".equalsIgnoreCase(quality)) {
            return "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit";
        }
        if ("high".equalsIgnoreCase(quality)) {
            return "lmstudio-community/Qwen3-VL-8B-Instruct-MLX-6bit";
        }
        return "mlx-community/Qwen3-VL-8B-Instruct-4bit";
    }

    /**
     * Read segments.json from disk. Returns {@code null} if missing or
     * unreadable; the caller decides how to surface that to the user.
     */
    public String readSegmentsJson(java.nio.file.Path segmentsPath) {
        if (!Files.isRegularFile(segmentsPath)) return null;
        try {
            return Files.readString(segmentsPath, StandardCharsets.UTF_8);
        } catch (IOException e) {
            log.warn("failed to read {}: {}", segmentsPath, e.toString());
            return null;
        }
    }

    // exposed for testing
    static String matchStageForTest(String line) { return matchStage(line); }
    static List<String> stagesForLines(List<String> lines) {
        List<String> out = new ArrayList<>();
        String last = null;
        for (String l : lines) {
            String m = matchStage(l);
            if (m != null && !m.equals(last)) { out.add(m); last = m; }
        }
        return out;
    }
}
