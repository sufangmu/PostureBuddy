from __future__ import annotations

import pytest

from posturebuddy.models import PromptConfig
from posturebuddy.prompts import (
    MAX_PROMPT_AUDIO_BYTES,
    PromptLibrary,
    normalize_audio_mime,
    prompt_config_from_payload,
    prompt_config_to_payload,
    validate_prompt_config,
)

WEBM = b"\x1a\x45\xdf\xa3" + b"fake-webm-audio"
OGG = b"OggS" + b"fake-ogg-audio"
M4A = b"\x00\x00\x00\x18ftypM4A " + b"fake-audio"
MP3 = b"ID3" + b"fake-mp3-audio"
WAV = b"RIFF\x10\x00\x00\x00WAVE" + b"fake-wav-audio"


def test_prompt_config_defaults_and_validation():
    default = PromptConfig()
    assert default.too_close == "default" and default.posture == "default"
    payload = prompt_config_to_payload(default)
    assert payload == {"too_close": "default", "posture": "default"}
    assert prompt_config_from_payload(payload) == default

    custom = prompt_config_from_payload(
        {"too_close": "custom", "posture": "default"}
    )
    assert custom.too_close == "custom" and custom.posture == "default"
    validate_prompt_config(custom)

    for bad in (
        None,
        [],
        {"too_close": "default"},
        {"too_close": "default", "posture": "default", "extra": "default"},
        {"too_close": "loud", "posture": "default"},
        {"too_close": True, "posture": "default"},
    ):
        with pytest.raises(ValueError):
            prompt_config_from_payload(bad)
    with pytest.raises(ValueError):
        validate_prompt_config({"too_close": "default"})  # type: ignore[arg-type]


def test_normalize_audio_mime_accepts_browser_recording_variants():
    assert normalize_audio_mime("audio/webm;codecs=opus") == ("webm", "audio/webm")
    assert normalize_audio_mime("audio/ogg; codecs=opus") == ("ogg", "audio/ogg")
    assert normalize_audio_mime("audio/mp4") == ("m4a", "audio/mp4")
    assert normalize_audio_mime("audio/x-m4a") == ("m4a", "audio/mp4")
    assert normalize_audio_mime("audio/mpeg") == ("mp3", "audio/mpeg")
    assert normalize_audio_mime("audio/x-wav") == ("wav", "audio/wav")
    with pytest.raises(ValueError):
        normalize_audio_mime("text/html")
    with pytest.raises(ValueError):
        normalize_audio_mime(None)


def test_prompt_library_save_replace_delete_and_resolve(tmp_path):
    library = PromptLibrary(tmp_path / "prompts")

    clip = library.save_audio("too_close", WEBM, "audio/webm;codecs=opus")
    assert clip.category == "too_close"
    assert clip.mime_type == "audio/webm"
    assert clip.extension == "webm"
    assert clip.path.read_bytes() == WEBM
    assert clip.path.parent.stat().st_mode & 0o777 == 0o700
    assert clip.path.stat().st_mode & 0o777 == 0o600
    assert library.clip("too_close") is not None
    assert library.clip("posture") is None

    # Saving a different container for the same category keeps only one clip.
    clip2 = library.save_audio("posture", OGG, "audio/ogg")
    assert clip2.extension == "ogg"
    assert library.clip("posture").path == clip2.path

    replacement = library.save_audio("too_close", M4A, "audio/mp4")
    assert replacement.extension == "m4a"
    assert sorted(p.name for p in (tmp_path / "prompts").iterdir()) == [
        "posture.ogg",
        "too_close.m4a",
    ]

    config_default = PromptConfig()
    assert library.resolve_event("too_close", config_default) is None
    config_custom = PromptConfig(too_close="custom", posture="default")
    assert library.resolve_event("too_close", config_custom) == replacement.path
    assert library.resolve_event("side_view", config_custom) is None
    config_posture = PromptConfig(too_close="default", posture="custom")
    assert library.resolve_event("side_view", config_posture) == clip2.path
    assert library.resolve_event("head_tilt", config_posture) == clip2.path

    assert library.delete("too_close") == 1
    assert library.clip("too_close") is None
    assert library.resolve_event("too_close", config_custom) is None
    assert library.delete("too_close") == 0

    # Other supported containers are accepted and old extension is removed.
    for mime, payload, ext in (
        ("audio/mpeg", MP3, "mp3"),
        ("audio/wav", WAV, "wav"),
        ("audio/ogg", OGG, "ogg"),
        ("audio/mp4", M4A, "m4a"),
    ):
        saved = library.save_audio("too_close", payload, mime)
        assert saved.extension == ext
        assert library.clip("too_close").extension == ext


def test_prompt_library_clear_all_removes_every_category(tmp_path):
    library = PromptLibrary(tmp_path / "prompts")
    library.save_audio("too_close", WEBM, "audio/webm")
    library.save_audio("posture", OGG, "audio/ogg")
    leftover = tmp_path / "prompts" / ".too_close.webm.tmp"
    leftover.write_bytes(b"partial")
    assert library.clear_all() == 3
    assert library.clip("too_close") is None
    assert library.clip("posture") is None
    assert list((tmp_path / "prompts").iterdir()) == []
    assert library.clear_all() == 0


def test_prompt_library_rejects_invalid_uploads(tmp_path):
    library = PromptLibrary(tmp_path / "prompts")
    with pytest.raises(ValueError, match="未知的提示音分类"):
        library.save_audio("unknown", WEBM, "audio/webm")
    with pytest.raises(ValueError, match="录音内容为空"):
        library.save_audio("too_close", b"", "audio/webm")
    with pytest.raises(ValueError, match="格式无效"):
        library.save_audio("too_close", b"<html>not audio</html>", "audio/webm")
    with pytest.raises(ValueError, match="不支持"):
        library.save_audio("too_close", WEBM, "text/html")
    with pytest.raises(ValueError, match="过大"):
        library.save_audio(
            "too_close", b"\x1a\x45\xdf\xa3" + b"x" * MAX_PROMPT_AUDIO_BYTES, "audio/webm"
        )
    assert library.clip("too_close") is None
