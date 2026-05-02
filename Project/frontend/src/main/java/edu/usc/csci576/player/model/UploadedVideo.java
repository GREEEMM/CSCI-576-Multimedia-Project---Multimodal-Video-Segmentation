package edu.usc.csci576.player.model;

/**
 * A video file sitting in the uploads directory. Plain DTO — not tied to
 * any analyzer state. The caller decides whether to {@code POST /api/process}
 * to convert one of these into a {@link Job}.
 */
public class UploadedVideo {
    private final String videoId;
    private final String filename;
    private final long sizeBytes;
    private final boolean hasSegments;
    /** Survives server restart via .processing.json sidecar; null if never
     *  processed by THIS or any prior server session. */
    private final Long processingMs;

    public UploadedVideo(String videoId, String filename, long sizeBytes,
                         boolean hasSegments, Long processingMs) {
        this.videoId = videoId;
        this.filename = filename;
        this.sizeBytes = sizeBytes;
        this.hasSegments = hasSegments;
        this.processingMs = processingMs;
    }

    public String  getVideoId()      { return videoId; }
    public String  getFilename()     { return filename; }
    public long    getSizeBytes()    { return sizeBytes; }
    public boolean isHasSegments()   { return hasSegments; }
    public Long    getProcessingMs() { return processingMs; }
}
