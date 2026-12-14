from pathlib import Path

# Quality levels, ordered from best audio to fastest. All but "normal" are lossy.
# RTF/first-audio are measured on an M4 (see RESULTS.md); other chips scale with
# memory bandwidth.
#   normal    fp16 depth, 8-bit backbone, 32 codebooks   (audio-preserving)  RTF ~0.8
#   medium    8-bit depth                                                    RTF ~0.6
#   low       4-bit depth                                                    RTF ~0.5
#   very_low  4-bit depth + 4-bit backbone (all 32 codebooks)                 RTF ~0.4
#   (the num_codebooks cut is a separate opt-in override, not part of any preset)
QUALITY_LEVELS = {
    "normal": dict(depth_bits=None, backbone_bits=None, num_codebooks=None),
    "medium": dict(depth_bits=8, backbone_bits=None, num_codebooks=None),
    "low": dict(depth_bits=4, backbone_bits=None, num_codebooks=None),
    "very_low": dict(depth_bits=4, backbone_bits=4, num_codebooks=None),
}


def load_live(
    repo: str | Path = "aruntemme/maya2-native-mlx-8bit",
    quality: str = "low",
    warmup: bool = True,
    *,
    depth_bits: int | None = ...,
    backbone_bits: int | None = ...,
    num_codebooks: int | None = ...,
    voice: str = "Siddhant",
    lang_code: str = "en",
    first_streaming_interval: float | None = 0.16,
    **load_kwargs,
):
    """Load Maya2 configured for low-latency live streaming (opt-in).

    ``quality`` is one of ``"normal"``, ``"medium"``, ``"low"`` (default),
    ``"very_low"`` (see ``QUALITY_LEVELS``). ``depth_bits``, ``backbone_bits`` and
    ``num_codebooks`` override the level's individual settings when given.

    Applies optional lossy depth quantization (and optional backbone
    requantization) and runs two short warm-up generates with the default
    ``depth_temperature`` / ``depth_top_k`` so Mimi loading, ``mx.compile`` of
    ``DepthDecoder``, and Metal kernel warmup happen at startup rather than on
    the first user turn.

    Example:
        >>> from mlx_audio.tts.models.maya2.live import load_live
        >>> model = load_live("aruntemme/maya2-native-mlx-8bit", quality="low")
        >>> for chunk in model.generate(
        ...     "Before we go deeper, how would you shard that table?",
        ...     voice="Siddhant",
        ...     stream=True,
        ...     streaming_interval=0.32,
        ...     first_streaming_interval=0.16,
        ... ):
        ...     play(chunk.audio)
    """
    from mlx_audio.tts.utils import load

    if quality not in QUALITY_LEVELS:
        raise ValueError(f"quality must be one of {', '.join(QUALITY_LEVELS)}")
    cfg = dict(QUALITY_LEVELS[quality])
    for key, val in (
        ("depth_bits", depth_bits),
        ("backbone_bits", backbone_bits),
        ("num_codebooks", num_codebooks),
    ):
        if val is not ...:
            cfg[key] = val
    depth_bits, backbone_bits = cfg["depth_bits"], cfg["backbone_bits"]

    model = load(repo, **load_kwargs)
    model.live_quality = quality
    model.default_num_codebooks = cfg["num_codebooks"]
    if depth_bits is not None:
        model.depth.quantize(depth_bits)
    if backbone_bits is not None:
        model.quantize_backbone(backbone_bits)
    if warmup:
        for text in ("Warm up sentence for the kernels.", "Another warm up."):
            for _ in model.generate(
                text,
                voice=voice,
                lang_code=lang_code,
                stream=True,
                streaming_interval=0.32,
                first_streaming_interval=first_streaming_interval,
            ):
                pass
    return model
