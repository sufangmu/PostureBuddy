from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

from posturebuddy import audio as audio_module
from posturebuddy.audio import (
    BUNDLED_VOICE_FILES,
    NullSpeaker,
    VoicePlayer,
    build_player_commands,
    bundled_voice_path,
    speech_available,
)


def _ok_result():
    return SimpleNamespace(returncode=0, stderr="")


def test_bundled_voice_clips_are_packaged():
    assert set(BUNDLED_VOICE_FILES) == {"too_close", "posture"}
    for category in BUNDLED_VOICE_FILES:
        path = bundled_voice_path(category)
        assert path is not None and path.is_file()
        data = path.read_bytes()
        assert len(data) > 1000
        assert data[:3] == b"ID3" or data[0] == 0xFF
    assert bundled_voice_path("unknown") is None


def test_build_player_commands_and_speech_availability(monkeypatch):
    def which(name):
        return {"mpv": "/usr/bin/mpv", "ffplay": "/usr/bin/ffplay"}.get(name)

    monkeypatch.setattr(audio_module.shutil, "which", which)
    commands = build_player_commands(Path("/tmp/voice.mp3"))
    assert commands == [
        [
            "/usr/bin/mpv",
            "--no-config",
            "--no-video",
            "--no-terminal",
            "--really-quiet",
            "--",
            "/tmp/voice.mp3",
        ],
        [
            "/usr/bin/ffplay",
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "error",
            "/tmp/voice.mp3",
        ],
    ]
    assert speech_available() is True

    monkeypatch.setattr(
        audio_module.shutil,
        "which",
        lambda name: "/usr/bin/ffprobe" if name == "ffprobe" else None,
    )
    assert build_player_commands("voice.mp3") == []
    assert speech_available() is False

    monkeypatch.setattr(audio_module.shutil, "which", lambda name: None)
    assert speech_available() is False


def test_voice_player_plays_bundled_voice_by_event_and_text():
    commands: list[list[str]] = []

    def runner(command):
        commands.append(list(command))
        return _ok_result()

    player = VoicePlayer(
        runner=runner,
        player_builder=lambda path: [["mpv", "--", str(path)]],
    )
    too_close = bundled_voice_path("too_close")
    posture = bundled_voice_path("posture")
    assert too_close is not None and posture is not None
    try:
        assert player.speak_now("宝贝，坐远一点看。", event="too_close") is True
        assert player.speak_now("宝贝：眼睛正过来看。", event="side_view") is True
        assert player.speak_now("宝贝：眼睛正过来看。", event="head_tilt") is True
        # When no event is supplied, known default phrases still map to clips.
        assert player.speak_now("宝贝：眼睛正过来看。") is True
        assert player.play_category("too_close") is True
        assert commands == [
            ["mpv", "--", str(too_close)],
            ["mpv", "--", str(posture)],
            ["mpv", "--", str(posture)],
            ["mpv", "--", str(posture)],
            ["mpv", "--", str(too_close)],
        ]
        assert player.speak_now("", event=None) is False
        assert player.speak_now("没有对应语音的文字") is False
        assert player.speak_now("没有对应语音的文字", event="unknown") is False
        assert len(commands) == 5
    finally:
        player.close()


def test_voice_player_queue_runs_in_background_and_closes():
    lock = threading.Lock()
    commands: list[list[str]] = []

    def fake_runner(command):
        with lock:
            commands.append(list(command))
        return _ok_result()

    player = VoicePlayer(
        runner=fake_runner,
        player_builder=lambda path: [["mpv", "--", str(path)]],
    )
    player.speak("宝贝，坐远一点看。", event="too_close")
    player.speak("  ")
    player.speak("宝贝：眼睛正过来看。", event="head_tilt")
    player.wait_idle()
    assert len(commands) == 2
    assert all(command[0] == "mpv" for command in commands)
    assert commands[0][-1] == str(bundled_voice_path("too_close"))
    assert commands[1][-1] == str(bundled_voice_path("posture"))
    player.close()
    player.close()  # idempotent
    player.speak("宝贝，坐远一点看。", event="too_close")
    assert len(commands) == 2
    assert player._thread.is_alive() is False


def test_custom_prompt_is_preferred_then_falls_back_to_bundled(tmp_path):
    custom_path = tmp_path / "too_close.webm"
    custom_path.write_bytes(b"custom-audio")
    missing_path = tmp_path / "missing.ogg"
    commands: list[list[str]] = []

    def runner(command):
        commands.append(list(command))
        return _ok_result()

    def resolver(event):
        if event == "too_close":
            return custom_path
        if event == "missing":
            return missing_path
        if event == "explode":
            raise RuntimeError("resolver failed")
        return None

    player = VoicePlayer(
        runner=runner,
        player_builder=lambda path: [["mpv", "--", str(path)]],
        custom_prompt_resolver=resolver,
    )
    too_close = bundled_voice_path("too_close")
    posture = bundled_voice_path("posture")
    assert too_close is not None and posture is not None
    try:
        assert player.speak_now("默认太近话术", event="too_close") is True
        assert commands[-1] == ["mpv", "--", str(custom_path)]

        assert player.speak_now("宝贝：眼睛正过来看。", event="head_tilt") is True
        assert commands[-1] == ["mpv", "--", str(posture)]

        assert player.speak_now("宝贝，坐远一点看。", event="explode") is True
        assert commands[-1] == ["mpv", "--", str(too_close)]

        assert player.speak_now("宝贝，坐远一点看。", event="missing") is True
        assert commands[-1] == ["mpv", "--", str(too_close)]
    finally:
        player.close()


def test_custom_prompt_playback_failure_reverts_to_default(tmp_path):
    custom_path = tmp_path / "too_close.ogg"
    custom_path.write_bytes(b"custom-audio")
    commands: list[list[str]] = []

    def runner(command):
        commands.append(list(command))
        if custom_path.name in " ".join(command):
            return SimpleNamespace(returncode=1, stderr="bad codec")
        return _ok_result()

    player = VoicePlayer(
        runner=runner,
        player_builder=lambda path: [["mpv", "--", str(path)]],
        custom_prompt_resolver=lambda event: custom_path,
    )
    try:
        assert player.speak_now("默认话术", event="too_close") is True
        assert commands[0] == ["mpv", "--", str(custom_path)]
        assert commands[1] == ["mpv", "--", str(bundled_voice_path("too_close"))]
    finally:
        player.close()


def test_bundled_playback_failure_tries_other_player_then_returns_false():
    commands: list[list[str]] = []

    def failing_runner(command):
        commands.append(list(command))
        return SimpleNamespace(returncode=1, stderr="audio device failed")

    player = VoicePlayer(
        runner=failing_runner,
        player_builder=lambda path: [
            ["mpv", "--", str(path)],
            ["ffplay", "-nodisp", str(path)],
        ],
    )
    try:
        assert player.speak_now("宝贝，坐远一点看。", event="too_close") is False
        assert [command[0] for command in commands] == ["mpv", "ffplay"]
    finally:
        player.close()

    commands.clear()
    ok_ffplay = iter(
        [
            SimpleNamespace(returncode=1, stderr="mpv failed"),
            _ok_result(),
        ]
    )

    def mixed_runner(command):
        commands.append(list(command))
        return next(ok_ffplay)

    player2 = VoicePlayer(
        runner=mixed_runner,
        player_builder=lambda path: [
            ["mpv", "--", str(path)],
            ["ffplay", "-nodisp", str(path)],
        ],
    )
    try:
        assert player2.speak_now("宝贝，坐远一点看。", event="too_close") is True
        assert [command[0] for command in commands] == ["mpv", "ffplay"]
    finally:
        player2.close()


def test_missing_bundled_audio_and_runner_exceptions_return_false(tmp_path):
    calls: list[list[str]] = []

    def runner(command):
        calls.append(list(command))
        if command[0] == "explode":
            raise OSError("player missing")
        return _ok_result()

    player = VoicePlayer(
        runner=runner,
        player_builder=lambda path: [["mpv", "--", str(path)]],
        bundled_resolver=lambda category: None,
    )
    try:
        assert player.play_category("too_close") is False
        assert player.speak_now("宝贝，坐远一点看。", event="too_close") is False
        assert calls == []
    finally:
        player.close()

    player2 = VoicePlayer(
        runner=runner,
        player_builder=lambda path: [["explode", str(path)]],
    )
    try:
        assert player2.speak_now("宝贝，坐远一点看。", event="too_close") is False
    finally:
        player2.close()

    # A custom prompt can still play even when bundled default resolution fails.
    custom_path = tmp_path / "custom.mp3"
    custom_path.write_bytes(b"custom")
    commands: list[list[str]] = []
    player3 = VoicePlayer(
        runner=lambda command: (commands.append(list(command)) or _ok_result()),
        player_builder=lambda path: [["mpv", "--", str(path)]],
        custom_prompt_resolver=lambda event: custom_path,
        bundled_resolver=lambda category: None,
    )
    try:
        assert player3.speak_now("默认话术", event="too_close") is True
        assert commands == [["mpv", "--", str(custom_path)]]
    finally:
        player3.close()


def test_null_speaker():
    speaker = NullSpeaker()
    speaker.speak("hello")
    speaker.close()
    assert isinstance(speech_available(), bool)
