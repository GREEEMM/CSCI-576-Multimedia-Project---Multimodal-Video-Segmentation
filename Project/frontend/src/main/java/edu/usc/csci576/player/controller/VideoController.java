package edu.usc.csci576.player.controller;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.channels.WritableByteChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import edu.usc.csci576.player.service.PathResolver;

/**
 * Streams an .mp4 with HTTP byte-range support (RFC 7233 §4.1).
 *
 * <p>Without {@code Accept-Ranges: bytes} + {@code 206 Partial Content},
 * Safari refuses to load the video at all and Chrome can't seek. The full
 * spec is more elaborate (multipart byteranges) but HTML5 {@code <video>}
 * only ever sends a single range, so we handle just that.
 */
@RestController
@RequestMapping("/api")
public class VideoController {
    private static final Logger log = LoggerFactory.getLogger(VideoController.class);
    private static final int CHUNK = 64 * 1024;

    private final PathResolver paths;

    @Autowired
    public VideoController(PathResolver paths) { this.paths = paths; }

    @GetMapping("/video/{videoId}")
    public void stream(@PathVariable String videoId,
                       HttpServletRequest req,
                       HttpServletResponse resp) throws IOException {
        Path file = paths.findVideo(videoId);
        if (file == null || !Files.isRegularFile(file)) {
            resp.sendError(HttpServletResponse.SC_NOT_FOUND, "video not found: " + videoId);
            return;
        }

        long total = Files.size(file);
        String rangeHeader = req.getHeader(HttpHeaders.RANGE);

        // Always set these — they apply to both 200 and 206 responses.
        resp.setHeader(HttpHeaders.ACCEPT_RANGES, "bytes");
        resp.setContentType("video/mp4");
        resp.setHeader(HttpHeaders.CACHE_CONTROL, "no-cache");

        if (rangeHeader == null || rangeHeader.isBlank()) {
            // Full-content response — used by some preflight probes.
            resp.setStatus(HttpServletResponse.SC_OK);
            resp.setHeader(HttpHeaders.CONTENT_LENGTH, Long.toString(total));
            try (InputStream in = Files.newInputStream(file)) {
                copy(in, resp.getOutputStream());
            }
            return;
        }

        long[] range = parseRange(rangeHeader, total);
        if (range == null) {
            // RFC 7233 says malformed Range MUST get 416 with a Content-Range
            // header that advertises the full extent.
            resp.setHeader(HttpHeaders.CONTENT_RANGE, "bytes */" + total);
            resp.setStatus(HttpStatus.REQUESTED_RANGE_NOT_SATISFIABLE.value());
            return;
        }
        long start = range[0], end = range[1];
        long len = end - start + 1;

        resp.setStatus(HttpStatus.PARTIAL_CONTENT.value());
        resp.setHeader(HttpHeaders.CONTENT_LENGTH, Long.toString(len));
        resp.setHeader(HttpHeaders.CONTENT_RANGE,
                "bytes " + start + "-" + end + "/" + total);

        // FileChannel#transferTo is faster than InputStream#read for large
        // ranges — it can use sendfile on supported platforms (Linux/macOS)
        // and avoids a userspace bounce buffer.
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.READ);
             WritableByteChannel out = Channels.newChannel(resp.getOutputStream())) {
            long remaining = len;
            long pos = start;
            while (remaining > 0) {
                long n = ch.transferTo(pos, Math.min(remaining, 8L * 1024 * 1024), out);
                if (n <= 0) break;   // client disconnected
                pos += n;
                remaining -= n;
            }
        } catch (IOException e) {
            // Common: client closed the connection (seek). Don't spam logs.
            log.debug("stream interrupted for {}: {}", videoId, e.toString());
        }
    }

    /**
     * Parse a single-range "bytes=START-END" header (END optional). Returns
     * {@code null} for unparseable / multi-range / out-of-bounds headers so
     * the caller can return 416.
     */
    private static long[] parseRange(String header, long total) {
        if (!header.startsWith("bytes=")) return null;
        String spec = header.substring(6);
        // Multi-range support is unnecessary for HTML5 <video>; reject it.
        if (spec.contains(",")) return null;
        int dash = spec.indexOf('-');
        if (dash < 0) return null;
        try {
            String s = spec.substring(0, dash).trim();
            String e = spec.substring(dash + 1).trim();
            long start, end;
            if (s.isEmpty()) {
                // Suffix range "-N" = last N bytes.
                long n = Long.parseLong(e);
                if (n <= 0) return null;
                start = Math.max(0, total - n);
                end = total - 1;
            } else {
                start = Long.parseLong(s);
                end = e.isEmpty() ? total - 1 : Long.parseLong(e);
            }
            if (start < 0 || end >= total || start > end) return null;
            return new long[]{start, end};
        } catch (NumberFormatException ex) {
            return null;
        }
    }

    private static void copy(InputStream in, OutputStream out) throws IOException {
        byte[] buf = new byte[CHUNK];
        int n;
        while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
    }
}
