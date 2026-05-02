package edu.usc.csci576.player.config;

import java.util.ArrayList;
import java.util.List;

import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.context.annotation.Configuration;

/**
 * All analyzer-side filesystem layout, bound from {@code analyzer.*} in
 * application.yml. We keep this as a mutable POJO (Spring Boot relaxed
 * binding) rather than a record to allow env-var overrides at startup.
 */
@Configuration
@ConfigurationProperties(prefix = "analyzer")
public class AnalyzerProperties {
    /** cwd for the python subprocess; the analyzer expects {@code Project/} as cwd. */
    private String projectRoot;
    /** Absolute path to the Python interpreter inside Project/.venv. */
    private String pythonBin;
    /** Where /api/upload writes new mp4s. Must be one of {@link #videosSearchDirs}. */
    private String videosUploadedDir;
    /** Lookup order for /api/video/{id} streaming, mirrors analyzer_v3.config.VIDEOS_DIRS. */
    private List<String> videosSearchDirs = new ArrayList<>();
    /** Lookup order for ground-truth JSON, mirrors analyzer_v3.config.GT_DIRS. */
    private List<String> gtSearchDirs = new ArrayList<>();
    /** Where we write stub GTs for user uploads (no real GT). Must be in gtSearchDirs. */
    private String gtUploadedDir;

    public String getProjectRoot() { return projectRoot; }
    public void setProjectRoot(String projectRoot) { this.projectRoot = projectRoot; }

    public String getPythonBin() { return pythonBin; }
    public void setPythonBin(String pythonBin) { this.pythonBin = pythonBin; }

    public String getVideosUploadedDir() { return videosUploadedDir; }
    public void setVideosUploadedDir(String videosUploadedDir) {
        this.videosUploadedDir = videosUploadedDir;
    }

    public List<String> getVideosSearchDirs() { return videosSearchDirs; }
    public void setVideosSearchDirs(List<String> videosSearchDirs) {
        this.videosSearchDirs = videosSearchDirs;
    }

    public List<String> getGtSearchDirs() { return gtSearchDirs; }
    public void setGtSearchDirs(List<String> gtSearchDirs) {
        this.gtSearchDirs = gtSearchDirs;
    }

    public String getGtUploadedDir() { return gtUploadedDir; }
    public void setGtUploadedDir(String gtUploadedDir) {
        this.gtUploadedDir = gtUploadedDir;
    }
}
