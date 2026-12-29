from __future__ import annotations

import pytest

from posturebuddy.cli import (
    _default_reminder_texts,
    _parse_roi,
    _web_auth_for,
    build_parser,
)


def test_parse_roi_valid_and_invalid():
    assert _parse_roi(None) is None
    assert _parse_roi("0.1, 0.2, 0.9, 1.0") == (0.1, 0.2, 0.9, 1.0)
    for bad in (
        "1,2,3",
        "a,b,c,d",
        "0.8,0.1,0.2,0.9",
        "-0.1,0.1,0.9,0.9",
        "0.1,0.1,1.2,0.9",
        "0.1,0.1,0.1,0.9",
        "0.1,0.9,0.9,0.1",
    ):
        with pytest.raises(ValueError):
            _parse_roi(bad)


def test_web_auth_auto_generates_only_for_non_loopback(monkeypatch, capsys):
    monkeypatch.delenv("POSTUREBUDDY_WEB_PASSWORD", raising=False)

    auth, generated = _web_auth_for("0.0.0.0", None)
    assert auth is not None
    assert generated is not None
    assert len(generated) >= 8
    assert auth.check_password(generated)

    auth, generated = _web_auth_for("192.168.0.112", None)
    assert auth is not None and generated is not None

    auth, generated = _web_auth_for("127.0.0.1", None)
    assert auth is None and generated is None
    auth, generated = _web_auth_for("localhost", None)
    assert auth is None and generated is None

    auth, generated = _web_auth_for("0.0.0.0", "my-secret")
    assert auth is not None and generated is None
    assert auth.check_password("my-secret")


def test_web_auth_env_var(monkeypatch):
    monkeypatch.setenv("POSTUREBUDDY_WEB_PASSWORD", "env-secret")
    auth, generated = _web_auth_for("0.0.0.0", None)
    assert auth is not None and generated is None
    assert auth.check_password("env-secret")
    # Explicit argument wins over environment.
    auth, generated = _web_auth_for("0.0.0.0", "arg-secret")
    assert auth is not None and generated is None
    assert auth.check_password("arg-secret")


def test_parser_defaults_and_web_options():
    parser = build_parser()
    args = parser.parse_args(["run"])
    assert args.func.__name__ == "cmd_run"
    assert args.web_host == "0.0.0.0"
    assert args.web_port == 8765
    assert args.web_password is None
    assert args.width == 1280 and args.height == 720
    assert args.process_fps == 6.0
    assert args.face_fps == 3.0
    assert args.pose_fps == 3.0
    assert args.camera == "0"
    assert args.duration == 0.0
    assert args.face_roi is None
    assert args.prompts_dir == "data/prompts"
    assert args.faces_file == "data/faces.json"
    assert args.retention_days == 30

    prompts_args = parser.parse_args(["run", "--prompts-dir", "/tmp/prompts"])
    assert prompts_args.prompts_dir == "/tmp/prompts"

    roi_args = parser.parse_args(["run", "--face-roi", "0.2,0.1,0.8,0.9"])
    assert roi_args.face_roi == "0.2,0.1,0.8,0.9"
    # Backwards-compatible alias for the old option name.
    legacy_roi_args = parser.parse_args(["run", "--sofa-roi", "0.2,0.1,0.8,0.9"])
    assert legacy_roi_args.face_roi == "0.2,0.1,0.8,0.9"

    args = parser.parse_args(
        [
            "run",
            "--web-host",
            "127.0.0.1",
            "--web-port",
            "9000",
            "--web-password",
            "pw",
            "--no-web",
            "--no-tts",
            "--tv-off",
        ]
    )
    assert args.web_host == "127.0.0.1"
    assert args.web_port == 9000
    assert args.web_password == "pw"
    assert args.no_web and args.no_tts and args.tv_off

    web_args = parser.parse_args(["web"])
    assert web_args.func.__name__ == "cmd_web"
    assert web_args.host == "0.0.0.0"
    assert web_args.port == 8765
    assert web_args.password is None
    web_args = parser.parse_args(["web", "--host", "127.0.0.1", "--port", "9999", "--password", "pw"])
    assert (web_args.host, web_args.port, web_args.password) == ("127.0.0.1", 9999, "pw")

    voice_args = parser.parse_args(["run", "--no-voice"])
    assert voice_args.no_tts is True
    for removed_command in (
        ["calibrate", "--seconds", "4"],
        ["test-speech"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(removed_command)


def test_removed_cli_operations_are_not_documented():
    from pathlib import Path

    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    for removed in ("posturebuddy calibrate", "calibrate --seconds", "test-speech"):
        assert removed not in readme


def test_default_reminder_texts_cover_too_close_and_head_posture():
    texts = _default_reminder_texts()
    assert texts == ["宝贝，坐远一点看。", "宝贝：眼睛正过来看。"]
    assert all("离开沙发" not in text and "回到沙发" not in text for text in texts)
    assert all(text.strip() for text in texts)
    assert all(not text.startswith("请") for text in texts)
