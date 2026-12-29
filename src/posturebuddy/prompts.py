"""Local selectable/recordable reminder prompt clips.

The settings page can keep the shipped default clips or record an audio clip
locally (browser microphone on localhost/HTTPS, or upload a phone/system
recorder file). Clips are stored under ``data/prompts/`` with
permissions 600; the prompt-source selection lives in SQLite.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import Event, PromptConfig, default_policy_config

log = logging.getLogger(__name__)

PROMPT_CATEGORY_IDS: tuple[str, ...] = ("too_close", "posture")
PROMPT_MODES: tuple[str, ...] = ("default", "custom")
MAX_PROMPT_AUDIO_BYTES = 4 * 1024 * 1024
MAX_PROMPT_RECORD_SECONDS = 8

# canonical extension + MIME type used when serving files back to the browser
_MIME_TO_FORMAT: dict[str, tuple[str, str]] = {
    "audio/webm": ("webm", "audio/webm"),
    "audio/ogg": ("ogg", "audio/ogg"),
    "audio/mp4": ("m4a", "audio/mp4"),
    "audio/x-m4a": ("m4a", "audio/mp4"),
    "audio/mpeg": ("mp3", "audio/mpeg"),
    "audio/mp3": ("mp3", "audio/mpeg"),
    "audio/wav": ("wav", "audio/wav"),
    "audio/x-wav": ("wav", "audio/wav"),
    "audio/wave": ("wav", "audio/wav"),
}
_EXTENSION_ORDER: tuple[tuple[str, str], ...] = (
    ("webm", "audio/webm"),
    ("m4a", "audio/mp4"),
    ("ogg", "audio/ogg"),
    ("mp3", "audio/mpeg"),
    ("wav", "audio/wav"),
)

_DEFAULT_POLICY = default_policy_config()
_TILT_PHRASE = _DEFAULT_POLICY.rules[Event.HEAD_TILT].messages[0]

PROMPT_CATEGORIES: dict[str, dict[str, Any]] = {
    "too_close": {
        "label": "距离太近提醒",
        "description": "触发“太近了”提醒时使用；可选择默认或自定义录音。",
        "events": ("too_close",),
        "default_phrases": tuple(_DEFAULT_POLICY.rules[Event.TOO_CLOSE].messages),
    },
    "posture": {
        "label": "转头/侧身与偏头/歪头提醒",
        "description": "转头/侧身和偏头/歪头共用；可选择默认或自定义录音。",
        "events": ("side_view", "head_tilt"),
        "default_phrases": (_TILT_PHRASE,),
    },
}
CATEGORY_FOR_EVENT: dict[str, str] = {
    event: category
    for category, spec in PROMPT_CATEGORIES.items()
    for event in spec["events"]
}


def validate_prompt_config(config: PromptConfig) -> None:
    if not isinstance(config, PromptConfig):
        raise ValueError("提示音配置类型无效")
    for category in PROMPT_CATEGORY_IDS:
        value = getattr(config, category)
        if value not in PROMPT_MODES:
            label = PROMPT_CATEGORIES[category]["label"]
            raise ValueError(f"{label}的提示音来源必须是 default 或 custom")


def prompt_config_to_payload(config: PromptConfig) -> dict[str, str]:
    validate_prompt_config(config)
    return {category: getattr(config, category) for category in PROMPT_CATEGORY_IDS}


def prompt_config_from_payload(payload: Any) -> PromptConfig:
    if not isinstance(payload, dict):
        raise ValueError("提示音设置必须是 JSON 对象")
    unknown = sorted(set(payload) - set(PROMPT_CATEGORY_IDS))
    if unknown:
        raise ValueError(f"未知提示音设置项：{', '.join(unknown)}")
    missing = [key for key in PROMPT_CATEGORY_IDS if key not in payload]
    if missing:
        raise ValueError(f"缺少提示音设置项：{', '.join(missing)}")
    values: dict[str, str] = {}
    for category in PROMPT_CATEGORY_IDS:
        value = payload[category]
        if not isinstance(value, str) or value not in PROMPT_MODES:
            label = PROMPT_CATEGORIES[category]["label"]
            raise ValueError(f"{label}的提示音来源必须是 default 或 custom")
        values[category] = value
    config = PromptConfig(**values)
    validate_prompt_config(config)
    return config


def normalize_audio_mime(mime_type: Any) -> tuple[str, str]:
    """Return ``(extension, canonical_mime)`` for a supported audio MIME."""

    if not isinstance(mime_type, str):
        raise ValueError("音频 MIME 类型无效")
    base = mime_type.split(";", 1)[0].strip().lower()
    if base not in _MIME_TO_FORMAT:
        raise ValueError(
            "不支持的音频格式；请使用 WebM/Opus、Ogg、M4A/MP4、MP3 或 WAV"
        )
    return _MIME_TO_FORMAT[base]


def _looks_like_audio(extension: str, data: bytes) -> bool:
    if extension == "webm":
        return data.startswith(b"\x1a\x45\xdf\xa3")
    if extension == "ogg":
        return data.startswith(b"OggS")
    if extension == "m4a":
        return b"ftyp" in data[:64]
    if extension == "mp3":
        return data.startswith(b"ID3") or (
            len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0
        )
    if extension == "wav":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    return False


@dataclass(frozen=True, slots=True)
class PromptClip:
    category: str
    path: Path
    mime_type: str
    extension: str
    size_bytes: int
    updated_at: float


class PromptLibrary:
    """Manage locally stored custom prompt clips (never uploaded anywhere)."""

    def __init__(self, directory: str | os.PathLike[str] = "data/prompts") -> None:
        self.directory = Path(directory)
        self._lock = threading.RLock()

    def clip(self, category: str) -> PromptClip | None:
        if category not in PROMPT_CATEGORIES:
            return None
        with self._lock:
            candidates: list[PromptClip] = []
            for extension, mime_type in _EXTENSION_ORDER:
                path = self.directory / f"{category}.{extension}"
                try:
                    stat = path.stat()
                except OSError:
                    continue
                if not path.is_file() or stat.st_size <= 0:
                    continue
                candidates.append(
                    PromptClip(
                        category=category,
                        path=path,
                        mime_type=mime_type,
                        extension=extension,
                        size_bytes=int(stat.st_size),
                        updated_at=float(stat.st_mtime),
                    )
                )
            if not candidates:
                return None
            candidates.sort(key=lambda item: (item.updated_at, item.size_bytes), reverse=True)
            return candidates[0]

    def audio_path(self, category: str) -> Path | None:
        clip = self.clip(category)
        return clip.path if clip is not None else None

    def save_audio(self, category: str, data: bytes, mime_type: str) -> PromptClip:
        if category not in PROMPT_CATEGORIES:
            raise ValueError("未知的提示音分类")
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise ValueError("录音内容为空")
        raw = bytes(data)
        if len(raw) > MAX_PROMPT_AUDIO_BYTES:
            raise ValueError("音频文件过大（上限 4 MB，建议录入不超过 8 秒）")
        extension, canonical_mime = normalize_audio_mime(mime_type)
        if not _looks_like_audio(extension, raw):
            raise ValueError("音频格式无效或文件已损坏")
        with self._lock:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                os.chmod(self.directory, 0o700)
            except OSError:
                pass
            target = self.directory / f"{category}.{extension}"
            tmp = self.directory / (
                f".{category}.{extension}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            try:
                fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    os.write(fd, raw)
                    os.fsync(fd)
                finally:
                    os.close(fd)
                try:
                    os.chmod(tmp, 0o600)
                except OSError:
                    pass
                os.replace(tmp, target)
                try:
                    os.chmod(target, 0o600)
                except OSError:
                    pass
            finally:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
            # Only one clip per category is kept.
            for other_ext, _ in _EXTENSION_ORDER:
                if other_ext == extension:
                    continue
                try:
                    (self.directory / f"{category}.{other_ext}").unlink(missing_ok=True)
                except OSError:
                    pass
            stat = target.stat()
            log.info(
                "已保存自定义提示音：%s（%s，%s 字节）",
                category,
                canonical_mime,
                len(raw),
            )
            return PromptClip(
                category=category,
                path=target,
                mime_type=canonical_mime,
                extension=extension,
                size_bytes=int(stat.st_size),
                updated_at=float(stat.st_mtime),
            )

    def clear_all(self) -> int:
        """Delete every custom prompt clip (all categories).

        Used by the admin full-data-clear action. Returns the number of audio
        files removed; the directory itself stays in place.
        """

        removed = 0
        with self._lock:
            for category in PROMPT_CATEGORY_IDS:
                for extension, _ in _EXTENSION_ORDER:
                    try:
                        (self.directory / f"{category}.{extension}").unlink()
                        removed += 1
                    except FileNotFoundError:
                        pass
                    except OSError:
                        log.warning("删除自定义提示音失败：%s", category, exc_info=True)
            if self.directory.is_dir():
                for child in list(self.directory.iterdir()):
                    if (
                        child.is_file()
                        and child.name.startswith(".")
                        and child.name.endswith(".tmp")
                    ):
                        try:
                            child.unlink()
                            removed += 1
                        except OSError:
                            pass
        if removed:
            log.info("已清除所有自定义提示音：%s 个文件", removed)
        return removed

    def delete(self, category: str) -> int:
        if category not in PROMPT_CATEGORIES:
            raise ValueError("未知的提示音分类")
        removed = 0
        with self._lock:
            for extension, _ in _EXTENSION_ORDER:
                try:
                    (self.directory / f"{category}.{extension}").unlink()
                    removed += 1
                except FileNotFoundError:
                    pass
                except OSError:
                    log.warning("删除自定义提示音失败：%s", category, exc_info=True)
        if removed:
            log.info("已删除自定义提示音：%s（%s 个文件）", category, removed)
        return removed

    def resolve_event(self, event: Any, config: PromptConfig) -> Path | None:
        """Return the custom clip path to play for an event, if selected."""

        value = event.value if isinstance(event, Event) else str(event)
        category = CATEGORY_FOR_EVENT.get(value)
        if category is None:
            return None
        try:
            validate_prompt_config(config)
        except ValueError:
            return None
        if getattr(config, category) != "custom":
            return None
        return self.audio_path(category)
