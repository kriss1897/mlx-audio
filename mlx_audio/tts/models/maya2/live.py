from pathlib import Path


def load_live(
    repo: str | Path = "aruntemme/maya2-native-mlx-8bit",
    depth_bits: int | None = 4,
    warmup: bool = True,
    *,
    backbone_bits: int | None = None,
    voice: str = "Siddhant",
    lang_code: str = "en",
    first_streaming_interval: float | None = 0.16,
    **load_kwargs,
):
    """Load Maya2 configured for low-latency live streaming (opt-in).

    Applies optional lossy depth quantization (and optional backbone
    requantization) and runs two short warm-up generates with the default
    ``depth_temperature`` / ``depth_top_k`` so Mimi loading, ``mx.compile`` of
    ``DepthDecoder``, and Metal kernel warmup happen at startup rather than on
    the first user turn.

    Example:
        >>> from mlx_audio.tts.models.maya2.live import load_live
        >>> model = load_live("aruntemme/maya2-native-mlx-8bit", depth_bits=4)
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

    model = load(repo, **load_kwargs)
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
