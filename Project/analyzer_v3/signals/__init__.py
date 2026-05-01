from .base import SignalTrack, Signal
from . import (scene_cuts, audio_loudness, black_frames, repetition,
               speech_music, encoding_discontinuity, clap_audio,
               frame_match, clip_novelty, clap_novelty)

REGISTRY = {
    "scene_cuts": scene_cuts.extract,
    "audio_loudness": audio_loudness.extract,
    "black_frames": black_frames.extract,
    "repetition": repetition.extract,
    "speech_music": speech_music.extract,
    "encoding_discontinuity": encoding_discontinuity.extract,
    "clap_audio": clap_audio.extract,
    "frame_match": frame_match.extract,
    # v3 additions — video-adaptive novelty (CLIP image + CLAP audio)
    # against this video's own background centroid. Targets cases where
    # prompt-based signals collapse (animation, lectures); reuses cached
    # embeddings, no new compute.
    "clip_novelty": clip_novelty.extract,
    "clap_novelty": clap_novelty.extract,
}
