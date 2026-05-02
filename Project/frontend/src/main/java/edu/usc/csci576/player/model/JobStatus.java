package edu.usc.csci576.player.model;

import com.fasterxml.jackson.annotation.JsonValue;

/**
 * Coarse job lifecycle. The fine-grained {@code stage} string is separate.
 *
 * <p>{@link JsonValue} forces JSON to emit the lowercase form so the
 * frontend can compare with bare string literals like {@code "running"}.
 */
public enum JobStatus {
    QUEUED,
    RUNNING,
    DONE,
    ERROR;

    @JsonValue
    public String toJson() { return name().toLowerCase(); }

    @Override public String toString() { return name().toLowerCase(); }
}
