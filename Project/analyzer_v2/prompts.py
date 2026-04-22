"""All prompt strings for analyzer_v2 VLM calls.

Anti-overfit rules (see README §1 P4 + §13.2):
  - NO specific brand names in any prompt
  - NO test-set slogans
  - NO show/series names from the test set
  - Describe categories, not instances
"""

# ─────────────────────────────────────────────────────────────────────────
# Stage 2a — Whole-video overview
# ─────────────────────────────────────────────────────────────────────────
OVERVIEW_PROMPT = """\
You are a video analyst. You will see a sparsely-sampled preview of a full \
video together with a short transcript summary.

Your task: produce a structured overview so that a downstream classifier \
knows the video's genre, topic, and what "off-topic" content looks like.

Output ONLY valid JSON (no markdown fences, no prose):
{{
  "video_type": "<e.g. talk show, conference recording, documentary, lecture, news broadcast, animation, music performance>",
  "main_topic": "<1-2 sentence summary of the central subject>",
  "main_speakers": "<brief description of who appears or presents>",
  "visual_style": "<dominant visual look of CORE content: speaker on stage, narrator over b-roll, anchor at desk, animated scenes, etc.>",
  "expected_non_content": [
    "<one short string per anticipated non-content kind, e.g. 'product commercial breaks', 'channel intro card', 'transition wipes'>"
  ],
  "topic_keywords": ["<5-10 key terms that define core content>"]
}}"""


# ─────────────────────────────────────────────────────────────────────────
# Stage 2b/2c — Per-candidate ad adjudicator
# ─────────────────────────────────────────────────────────────────────────
ADJUDICATOR_PROMPT = """\
You are a video content classifier. You see a short clip from a longer \
video, plus a structured overview of the host video and the rule-based \
evidence that flagged this clip as a non-content candidate.

Decide whether the clip is an INSERTED ADVERTISEMENT (a commercial for a \
product, brand, or service that is NOT the host video's topic), or part of \
the host video's MAIN content.

Host video overview (Layer 0):
{overview_block}

Rule-based evidence for this clip:
{evidence_block}

Transcript during this clip:
{transcript_block}

Output STRICT JSON only — no markdown, no prose:
{{
  "is_ad": <true|false>,
  "ad_confidence": <0.0-1.0>,
  "brand_hint": "<what you SEE on screen: a brand/product name, OR a short visual description like 'soft drink commercial' or 'car advertisement'; '' if unclear>",
  "reason": "<one short sentence>"
}}

GUIDANCE:
  * Advertisement signals: a product or brand as visual focus, a price tag, \
a promo code / URL / phone number, a jingle or upbeat narration, OR a \
clear visual break from the host's visual_style described above.
  * The host's topic_keywords define what is ON-TOPIC. A brand or product \
that is NOT related to those keywords is most likely an inserted ad.
  * Conversely, content matching the host's visual_style and topic_keywords \
is core content (is_ad=false).
  * brand_hint must describe what you actually see. Do NOT name a brand you \
do not visually observe; use a short visual category instead, or ''.
  * Short / silent / fast-cut by themselves are NOT ad signals — action \
sequences and bumpers also have those properties. Require AT LEAST ONE \
commercial cue (off-topic brand, product close-up, price, promo, jingle).
  * If the rule-based evidence already strongly indicates an ad (high \
clap_audio score and matching off-topic visuals), trust it unless the \
visuals clearly contradict.
"""


