from .base import SignalTrack, Signal
from . import (scene_cuts, audio_loudness, black_frames, repetition,
               speech_music, encoding_discontinuity, clap_audio,
               frame_match)

REGISTRY = {
    "scene_cuts": scene_cuts.extract,
    "audio_loudness": audio_loudness.extract,
    "black_frames": black_frames.extract,
    "repetition": repetition.extract,
    "speech_music": speech_music.extract,
    "encoding_discontinuity": encoding_discontinuity.extract,
    "clap_audio": clap_audio.extract,
    "frame_match": frame_match.extract,
}
