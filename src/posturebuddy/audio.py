"""Local playback for bundled reminder voice clips and custom prompts.

Default reminder voices are pre-generated MP3 files shipped with the package
under ``assets/voices/``. They are played locally with ``mpv`` or ``ffplay``;
custom prompt recordings are played the same way. No network requests and no
runtime voice generation happen here.
"""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable, Protocol, Sequence

from .prompts import CATEGORY_FOR_EVENT, PROMPT_CATEGORIES

log = logging.getLogger(__name__)

PLAYER_TIMEOUT_S = 30.0
_BUNDLED_VOICE_DIR = Path(__file__).resolve().parent / "assets" / "voices"
BUNDLED_VOICE_FILES: dict[str, str] = {
    "too_close": "too_close.mp3",
    "posture": "posture.mp3",
}


class Speaker(Protocol):
    def speak(self, text: str, event: str | None = None) -> None: ...

    def close(self) -> None: ...


class NullSpeaker:
    """No-op speaker for tests or ``--no-voice`` runs."""

    def speak(self, text: str, event: str | None = None) -> None:
        if text:
            log.debug("语音已禁用，跳过：%s", text)

    def close(self) -> None:
        return None


def _valid_audio_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def bundled_voice_path(category: str) -> Path | None:
    """Return the shipped MP3 for a prompt category when it is present."""

    filename = BUNDLED_VOICE_FILES.get(category)
    if not filename:
        return None
    path = _BUNDLED_VOICE_DIR / filename
    return path if _valid_audio_file(path) else None


def build_player_commands(audio_path: str | Path) -> list[list[str]]:
    """Build local playback argv candidates for an audio file."""

    path = str(audio_path)
    commands: list[list[str]] = []
    mpv = shutil.which("mpv")
    if mpv:
        commands.append(
            [
                mpv,
                "--no-config",
                "--no-video",
                "--no-terminal",
                "--really-quiet",
                "--",
                path,
            ]
        )
    ffplay = shutil.which("ffplay")
    if ffplay:
        commands.append(
            [ffplay, "-nodisp", "-autoexit", "-loglevel", "error", path]
        )
    return commands


def _command_ok(result: object | None) -> bool:
    return result is not None and getattr(result, "returncode", 0) in (0, None)


class VoicePlayer:
    """Queue reminder requests and play bundled or custom local audio."""

    def __init__(
        self,
        *,
        runner: Callable[..., object] | None = None,
        player_builder: Callable[[Path], Sequence[Sequence[str]]] | None = None,
        custom_prompt_resolver: Callable[[str], Path | None] | None = None,
        bundled_resolver: Callable[[str], Path | None] | None = None,
    ) -> None:
        self._runner = runner or subprocess.run
        self._player_builder = player_builder or build_player_commands
        self._custom_prompt_resolver = custom_prompt_resolver
        self._bundled_resolver = bundled_resolver or bundled_voice_path
        self._queue: queue.Queue[tuple[str, str | None] | None] = queue.Queue()
        self._closed = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._worker, name="posturebuddy-voice", daemon=True
        )
        self._thread.start()

    def _run_command(self, command: list[str], *, timeout: float) -> object | None:
        try:
            if self._runner is subprocess.run:
                result = self._runner(
                    command,
                    check=False,
                    timeout=timeout,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            else:
                result = self._runner(command)
        except FileNotFoundError:
            log.warning("找不到音频播放命令：%s", command[0])
            return None
        except subprocess.TimeoutExpired:
            log.warning("音频播放命令超时：%s", command[0])
            return None
        except Exception:
            log.exception("音频播放命令执行失败：%s", command[0])
            return None
        if not _command_ok(result):
            code = getattr(result, "returncode", None)
            detail = (getattr(result, "stderr", "") or "").strip()
            log.warning(
                "音频播放命令失败（%s，退出码 %s）：%s",
                command[0],
                code,
                detail,
            )
        return result

    def _play_audio(self, path: Path) -> bool:
        commands = self._player_builder(path)
        if not commands:
            log.warning("未找到本地音频播放器（请安装 mpv 或 ffplay）")
            return False
        for command in commands:
            if _command_ok(self._run_command(list(command), timeout=PLAYER_TIMEOUT_S)):
                return True
        return False

    def _resolve_custom_prompt(self, event: str | None) -> Path | None:
        if not event or self._custom_prompt_resolver is None:
            return None
        try:
            path = self._custom_prompt_resolver(str(event))
        except Exception:
            log.exception("读取自定义提示音失败，将使用默认提示音")
            return None
        if path is None:
            return None
        path = Path(path)
        if not _valid_audio_file(path):
            log.warning("自定义提示音文件缺失或为空，将使用默认提示音：%s", path)
            return None
        return path

    def _resolve_bundled(self, category: str | None) -> Path | None:
        if not category:
            return None
        try:
            path = self._bundled_resolver(category)
        except Exception:
            log.exception("读取内置提示音失败：%s", category)
            return None
        if path is None:
            return None
        path = Path(path)
        if not _valid_audio_file(path):
            log.warning("内置提示音文件缺失或为空：%s", path)
            return None
        return path

    @staticmethod
    def _category_for(text: str, event: str | None) -> str | None:
        if event:
            key = str(event)
            if key in PROMPT_CATEGORIES:
                return key
            category = CATEGORY_FOR_EVENT.get(key)
            if category:
                return category
        stripped = text.strip()
        if not stripped:
            return None
        for category, spec in PROMPT_CATEGORIES.items():
            if stripped in spec.get("default_phrases", ()):
                return category
        return None

    def play_category(self, category: str) -> bool:
        """Play the shipped default prompt for a category (for CLI previews)."""

        path = self._resolve_bundled(category)
        if path is None:
            log.warning("内置提示音不可用：%s", category)
            return False
        return self._play_audio(path)

    def _execute(self, text: str, event: str | None = None) -> bool:
        text = text.strip()
        custom_path = self._resolve_custom_prompt(event)
        if custom_path is not None:
            if self._play_audio(custom_path):
                return True
            log.warning("自定义提示音播放失败，回退到默认提示音：%s", custom_path.name)
        category = self._category_for(text, event)
        if category is None:
            log.warning("没有匹配的内置提示音：event=%s，text=%s", event, text)
            return False
        path = self._resolve_bundled(category)
        if path is None:
            log.warning("内置默认提示音不可用：%s", category)
            return False
        return self._play_audio(path)

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            text, event = item
            try:
                self._execute(text, event)
            except Exception:
                log.exception("语音处理失败")
            finally:
                self._queue.task_done()

    def speak(self, text: str, event: str | None = None) -> None:
        """Queue a reminder for speaking; returns immediately."""

        text = (text or "").strip()
        if not text and event is None:
            return
        with self._lock:
            if self._closed:
                log.debug("语音器已关闭，跳过：%s", text)
                return
            self._queue.put((text, event))

    def speak_now(self, text: str, event: str | None = None) -> bool:
        """Speak synchronously (used by tests and simple callers)."""

        text = (text or "").strip()
        if not text and event is None:
            return False
        return self._execute(text, event)

    def wait_idle(self) -> None:
        """Wait until all queued speech has been processed."""

        self._queue.join()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        self._thread.join(timeout=2.0)


def speech_available() -> bool:
    """Whether a local player and all shipped default voice clips are usable."""

    if not build_player_commands("unused"):
        return False
    return all(bundled_voice_path(category) is not None for category in BUNDLED_VOICE_FILES)
