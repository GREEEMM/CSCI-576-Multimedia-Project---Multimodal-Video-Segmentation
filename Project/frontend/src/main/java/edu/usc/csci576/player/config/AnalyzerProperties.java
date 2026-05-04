package edu.usc.csci576.player.config;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

import jakarta.annotation.PostConstruct;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.context.annotation.Configuration;

/**
 * All filesystem layout, bound from {@code analyzer.*} in application.yml +
 * env-var overrides + sensible cross-platform defaults at startup.
 *
 * <p>Layout philosophy (1.0.2+): user-facing files (uploaded videos, uploaded
 * segments JSONs, processing-time sidecars) live next to the running jar so
 * the same jar works on macOS / Linux / Windows without env vars or hard-
 * coded paths. Analyzer-internal artifacts (cache, ad-pipeline intermediates)
 * stay under {@code Project/analyzer_v3/} and are only relevant when the user
 * has the full Python pipeline installed (i.e., clicks "Process Videos").
 *
 * <p>Resolution order for each path: explicit yml/env value &gt; auto-derived
 * from {@link #baseDir} or {@link #projectRoot}. Final values are logged at
 * startup for debugging.
 */
@Configuration
@ConfigurationProperties(prefix = "analyzer")
public class AnalyzerProperties {
    private static final Logger log = LoggerFactory.getLogger(AnalyzerProperties.class);

    /**
     * Root for user-visible state. Default = parent dir of the running jar.
     * Override via {@code BASE_DIR} env var or {@code analyzer.base-dir} in
     * yml. In dev mode (mvn spring-boot:run, no jar) defaults to JVM cwd.
     */
    private String baseDir;

    /** Where uploaded mp4s + their .meta.json sidecars live. Default = {@code <baseDir>/videos}. */
    private String videosDir;

    /**
     * Where uploaded "Metadata JSON" files + analyzer-produced segments.json
     * are stored, plus the {@code <id>.processing.json} sidecars. Default =
     * {@code <baseDir>/segments}.
     */
    private String segmentsDir;

    /**
     * Where the Python analyzer source + venv live. Used only when the user
     * triggers the full analyzer (Process Videos). Default = {@code ..}
     * (i.e., one level up from JVM cwd; convention is to launch the jar from
     * {@code Project/frontend/}).
     */
    private String projectRoot;

    /**
     * Path to the Python interpreter inside the analyzer's venv. Default
     * auto-detects per OS: {@code <projectRoot>/.venv/bin/python} on
     * mac/linux, {@code <projectRoot>/.venv/Scripts/python.exe} on Windows.
     */
    private String pythonBin;

    /**
     * Extra video search dirs (besides {@link #videosDir}, which is always
     * searched first). Used by {@code /api/video/{id}} to find the .mp4. The
     * default list lets the maintainer's dev workflow pick up
     * {@code Project Material/videos_with_ads/test_NNN.mp4} too.
     */
    private List<String> videosSearchDirs = new ArrayList<>();

    /**
     * Lookup order for ground-truth JSON, mirrors
     * {@code analyzer_v3.config.GT_DIRS}. Maintainer-only (real GT for the
     * 8 course videos at {@code Project Material/video_info/test_NNN.json});
     * demo users / frontend uploads have no GT and the analyzer skips eval
     * gracefully when none is found.
     */
    private List<String> gtSearchDirs = new ArrayList<>();

    @PostConstruct
    public void init() {
        if (isBlank(baseDir)) baseDir = resolveBaseDir();
        Path base = Paths.get(baseDir).toAbsolutePath().normalize();

        if (isBlank(videosDir))   videosDir   = base.resolve("videos").toString();
        if (isBlank(segmentsDir)) segmentsDir = base.resolve("segments").toString();
        // projectRoot + pythonBin are passed to ProcessBuilder as cwd /
        // executable. Java resolves the executable path against the child's
        // intended cwd (not the parent's), so a relative `../` here gets
        // applied twice (once by JVM resolving cwd, once by exec resolving
        // the binary), pointing at a non-existent location. Normalize both
        // to absolute up-front.
        if (isBlank(projectRoot)) projectRoot = "..";
        projectRoot = Paths.get(projectRoot).toAbsolutePath().normalize().toString();
        if (isBlank(pythonBin))   pythonBin   = resolvePythonBin(projectRoot);
        pythonBin = Paths.get(pythonBin).toAbsolutePath().normalize().toString();

        // Ensure the uploads dir is always searched first when /api/video/{id}
        // resolves a videoId — without this, an extra search-dir listed in yml
        // could shadow a user's upload.
        String uploadsAbs = Paths.get(videosDir).toAbsolutePath().normalize().toString();
        videosSearchDirs = new ArrayList<>(videosSearchDirs);
        videosSearchDirs.removeIf(d -> Paths.get(d).toAbsolutePath().normalize().toString().equals(uploadsAbs));
        videosSearchDirs.add(0, uploadsAbs);

        try {
            Files.createDirectories(Paths.get(videosDir));
            Files.createDirectories(Paths.get(segmentsDir));
        } catch (java.io.IOException e) {
            log.warn("could not create base dirs: {}", e.toString());
        }

        log.info("AnalyzerProperties resolved:");
        log.info("  base-dir       = {}", baseDir);
        log.info("  videos-dir     = {}", videosDir);
        log.info("  segments-dir   = {}", segmentsDir);
        log.info("  project-root   = {}", projectRoot);
        log.info("  python-bin     = {}", pythonBin);
        log.info("  videos-search  = {}", videosSearchDirs);
        log.info("  gt-search      = {}", gtSearchDirs);
    }

    /**
     * Resolve baseDir from the running jar's location. When launched as
     * {@code java -jar foo.jar}, the JVM sets {@code java.class.path} to
     * just the jar argument (everything else goes through the launcher's
     * own internal classloader), so we can read it directly. In dev mode
     * (mvn spring-boot:run / IDE) the classpath is a {@code File.pathSeparator}-
     * joined list of dirs and jars, so we fall back to JVM cwd.
     *
     * <p>We deliberately don't use {@code ProtectionDomain.getCodeSource()
     * .getLocation()} here — Spring Boot's executable-jar layout returns a
     * nested URI like {@code jar:nested:/path/to/jar.jar/!BOOT-INF/classes!/}
     * that {@code Paths.get(URI)} refuses to parse.
     */
    private static String resolveBaseDir() {
        String cp = System.getProperty("java.class.path", "");
        if (!cp.isEmpty() && !cp.contains(File.pathSeparator) && cp.endsWith(".jar")) {
            Path jar = Paths.get(cp).toAbsolutePath().normalize();
            if (Files.isRegularFile(jar) && jar.getParent() != null) {
                Path parent = jar.getParent();
                // Maven build-output convention: jar is at .../<project>/target/.
                // Step up so videos/ and segments/ live at the project root and
                // survive `mvn clean`. For a downloaded jar in ~/Downloads/ the
                // parent name is not "target", so this no-ops.
                if ("target".equals(parent.getFileName().toString()) && parent.getParent() != null) {
                    return parent.getParent().toString();
                }
                return parent.toString();
            }
        }
        // Dev mode (mvn / IDE classpath) — base dir = JVM cwd.
        return Paths.get("").toAbsolutePath().toString();
    }

    /**
     * Per-OS venv layout: macOS/Linux put the interpreter at {@code bin/python},
     * Windows puts it at {@code Scripts/python.exe}.
     */
    private static String resolvePythonBin(String projectRoot) {
        boolean win = System.getProperty("os.name", "").toLowerCase().startsWith("windows");
        Path projRoot = Paths.get(projectRoot);
        if (win) {
            return projRoot.resolve(".venv").resolve("Scripts").resolve("python.exe").toString();
        }
        return projRoot.resolve(".venv").resolve("bin").resolve("python").toString();
    }

    private static boolean isBlank(String s) { return s == null || s.isBlank(); }

    public String getBaseDir() { return baseDir; }
    public void setBaseDir(String baseDir) { this.baseDir = baseDir; }

    public String getVideosDir() { return videosDir; }
    public void setVideosDir(String videosDir) { this.videosDir = videosDir; }

    public String getSegmentsDir() { return segmentsDir; }
    public void setSegmentsDir(String segmentsDir) { this.segmentsDir = segmentsDir; }

    public String getProjectRoot() { return projectRoot; }
    public void setProjectRoot(String projectRoot) { this.projectRoot = projectRoot; }

    public String getPythonBin() { return pythonBin; }
    public void setPythonBin(String pythonBin) { this.pythonBin = pythonBin; }

    public List<String> getVideosSearchDirs() { return videosSearchDirs; }
    public void setVideosSearchDirs(List<String> videosSearchDirs) {
        this.videosSearchDirs = videosSearchDirs;
    }

    public List<String> getGtSearchDirs() { return gtSearchDirs; }
    public void setGtSearchDirs(List<String> gtSearchDirs) {
        this.gtSearchDirs = gtSearchDirs;
    }
}
