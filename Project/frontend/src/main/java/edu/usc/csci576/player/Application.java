package edu.usc.csci576.player;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * Entry point.
 *
 * <p>This module wraps {@code analyzer_v3} (Python pipeline) in a thin REST
 * surface and serves a static SPA. The analyzer itself is unchanged — we
 * shell out to {@code .venv/bin/python -m analyzer_v3.run <video_id>} and
 * parse stdout for stage progress.
 */
@SpringBootApplication
public class Application {
    public static void main(String[] args) {
        SpringApplication.run(Application.class, args);
    }
}
