"""Local child face library for filtering out other people in the frame.

Only names, timestamps and L2-normalized SFace feature vectors are written to
a local JSON file (no face images, no cloud upload). The file is rewritten
atomically and limited to the current user's read/write permissions.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_FACES_FILE = "data/faces.json"
FACE_LIBRARY_VERSION = 1
MAX_FACE_NAME_LENGTH = 20
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def validate_face_name(name: Any) -> str:
    """Return a trimmed, safe child name/label or raise ``ValueError``."""

    if not isinstance(name, str):
        raise ValueError("请输入孩子的姓名或称呼")
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("请输入孩子的姓名或称呼")
    if _CONTROL_RE.search(cleaned):
        raise ValueError("姓名或称呼不能包含换行或控制字符")
    if len(cleaned) > MAX_FACE_NAME_LENGTH:
        raise ValueError(f"姓名或称呼不能超过 {MAX_FACE_NAME_LENGTH} 个字符")
    return cleaned


def normalize_embedding(values: Iterable[float] | np.ndarray) -> np.ndarray:
    """L2-normalize a feature vector and validate it is finite/non-zero."""

    try:
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("人脸特征格式无效") from exc
    if arr.size == 0:
        raise ValueError("人脸特征不能为空")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("人脸特征必须是有限数值")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-8:
        raise ValueError("人脸特征无效（范数为零）")
    return arr / norm


@dataclass(frozen=True, slots=True)
class FacePerson:
    name: str
    embedding: np.ndarray
    updated_at: float | None = None


@dataclass(frozen=True, slots=True)
class FaceMatchConfig:
    """Snapshot of the face library used during one perception step."""

    filter_enabled: bool = False
    names: tuple[str, ...] = ()
    embeddings: np.ndarray | None = None
    load_error: str | None = None

    @property
    def has_people(self) -> bool:
        return bool(self.names) and self.embeddings is not None and len(self.embeddings) > 0


def _load_people(raw: Any) -> tuple[bool, list[FacePerson]]:
    if not isinstance(raw, dict):
        raise ValueError("人脸库文件格式无效")
    version = raw.get("version", FACE_LIBRARY_VERSION)
    if version != FACE_LIBRARY_VERSION:
        raise ValueError(f"不支持的人脸库文件版本：{version}")
    filter_enabled = raw.get("filter_enabled", False)
    if not isinstance(filter_enabled, bool):
        raise ValueError("人脸库筛选开关格式无效")
    raw_people = raw.get("people", [])
    if not isinstance(raw_people, list):
        raise ValueError("人脸库名单格式无效")
    people: list[FacePerson] = []
    seen: set[str] = set()
    for item in raw_people:
        if not isinstance(item, dict):
            raise ValueError("人脸库名单项格式无效")
        name = validate_face_name(item.get("name"))
        if name in seen:
            raise ValueError(f"人脸库包含重复姓名：{name}")
        seen.add(name)
        embedding = normalize_embedding(item.get("embedding"))
        updated_raw = item.get("updated_at")
        updated_at: float | None = None
        if updated_raw is not None:
            if isinstance(updated_raw, bool) or not isinstance(updated_raw, (int, float)):
                raise ValueError("人脸库更新时间格式无效")
            updated_at = float(updated_raw)
            if not math.isfinite(updated_at):
                raise ValueError("人脸库更新时间格式无效")
        people.append(FacePerson(name=name, embedding=embedding, updated_at=updated_at))
    return filter_enabled, people


class FaceLibrary:
    """Small JSON-backed face template store safe to share across threads.

    The file is re-read for every operation so the web process and monitor
    process immediately see each other's changes without a restart.
    """

    def __init__(self, path: str | os.PathLike[str] = DEFAULT_FACES_FILE) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()

    # ------------------------------------------------------------- persistence
    def _empty_raw(self) -> dict[str, Any]:
        return {"version": FACE_LIBRARY_VERSION, "filter_enabled": False, "people": []}

    def _read_raw(self) -> tuple[dict[str, Any], bool]:
        if not self.path.is_file():
            return self._empty_raw(), False
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"人脸库文件无法读取：{exc}") from exc
        filter_enabled, people = _load_people(raw)
        # Return a canonical structure so unknown fields do not get written back.
        return (
            {
                "version": FACE_LIBRARY_VERSION,
                "filter_enabled": filter_enabled,
                "people": [
                    {
                        "name": person.name,
                        "embedding": [float(v) for v in person.embedding],
                        "updated_at": person.updated_at,
                    }
                    for person in people
                ],
            },
            True,
        )

    def _write_raw(self, raw: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(raw, ensure_ascii=False, separators=(",", ":")) + "\n"
        tmp = self.path.with_name(
            f".{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, text.encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, self.path)
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    # --------------------------------------------------------------- public API
    def state(self) -> dict[str, Any]:
        """Public, JSON-serializable state (never includes raw embeddings)."""

        with self._lock:
            try:
                raw, exists = self._read_raw()
            except ValueError as exc:
                return {
                    "exists": self.path.is_file(),
                    "filter_enabled": False,
                    "people": [],
                    "count": 0,
                    "load_error": str(exc),
                }
        people = raw["people"]
        return {
            "exists": bool(exists),
            "filter_enabled": bool(raw["filter_enabled"]),
            "people": [
                {
                    "name": item["name"],
                    "updated_at": item.get("updated_at"),
                }
                for item in people
            ],
            "count": len(people),
            "load_error": None,
        }

    def load_for_match(self) -> FaceMatchConfig:
        """Read templates for one perception step; never raises."""

        with self._lock:
            try:
                raw, _ = self._read_raw()
                filter_enabled, people = _load_people(raw)
            except ValueError as exc:
                log.warning("读取人脸库失败，本次不测量任何人脸（安全兜底）：%s", exc)
                return FaceMatchConfig(load_error=str(exc))
        if not people:
            return FaceMatchConfig(filter_enabled=filter_enabled)
        lengths = {int(person.embedding.size) for person in people}
        if len(lengths) != 1:
            log.warning("人脸库特征维度不一致，本次不测量任何人脸（安全兜底）")
            return FaceMatchConfig(load_error="人脸库特征维度不一致")
        names = tuple(person.name for person in people)
        embeddings = np.stack([person.embedding for person in people]).astype(np.float32)
        # Re-normalize after stacking for numerical certainty.
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-8)
        return FaceMatchConfig(
            filter_enabled=filter_enabled,
            names=names,
            embeddings=embeddings,
        )

    def best_match(
        self,
        embedding: Iterable[float] | np.ndarray,
        *,
        threshold: float = 0.40,
        config: FaceMatchConfig | None = None,
    ) -> tuple[str, float] | None:
        """Return ``(name, cosine_similarity)`` for the best matching child."""

        cfg = config or self.load_for_match()
        if not cfg.has_people or cfg.embeddings is None:
            return None
        try:
            vector = normalize_embedding(embedding)
        except ValueError:
            return None
        if vector.size != cfg.embeddings.shape[1]:
            return None
        scores = cfg.embeddings @ vector
        if scores.size == 0:
            return None
        index = int(np.argmax(scores))
        score = float(scores[index])
        if not math.isfinite(score):
            return None
        if score < float(threshold):
            return None
        return cfg.names[index], score

    def enroll(
        self,
        name: Any,
        embedding: Iterable[float] | np.ndarray,
    ) -> tuple[FacePerson, bool]:
        """Add/update a child template and enable filtering.

        Returns ``(person, replaced_existing)``. Enrolling turns on filtering
        so that after the first enrollment only matching children are tracked.
        """

        clean_name = validate_face_name(name)
        vector = normalize_embedding(embedding)
        stamp = time.time()
        with self._lock:
            raw, _ = self._read_raw()
            people: list[dict[str, Any]] = list(raw["people"])
            replaced = False
            for index, item in enumerate(people):
                if item["name"] == clean_name:
                    people[index] = {
                        "name": clean_name,
                        "embedding": [float(v) for v in vector],
                        "updated_at": stamp,
                    }
                    replaced = True
                    break
            if not replaced:
                people.append(
                    {
                        "name": clean_name,
                        "embedding": [float(v) for v in vector],
                        "updated_at": stamp,
                    }
                )
            raw["people"] = people
            raw["filter_enabled"] = True
            self._write_raw(raw)
        return FacePerson(clean_name, vector, stamp), replaced

    def remove(self, name: Any) -> bool:
        """Remove one child; removing the last person disables filtering."""

        clean_name = validate_face_name(name)
        with self._lock:
            raw, _ = self._read_raw()
            people = [item for item in raw["people"] if item["name"] != clean_name]
            if len(people) == len(raw["people"]):
                return False
            raw["people"] = people
            if not people:
                raw["filter_enabled"] = False
            self._write_raw(raw)
        return True

    def clear(self) -> int:
        """Delete every enrolled face and disable filtering."""

        with self._lock:
            try:
                raw, _ = self._read_raw()
                count = len(raw["people"])
            except ValueError:
                # Clearing a corrupt local library should still be possible.
                count = 0
            self._write_raw(self._empty_raw())
        return count

    def set_filter_enabled(self, enabled: bool) -> bool:
        if not isinstance(enabled, bool):
            raise ValueError("筛选开关必须是布尔值")
        with self._lock:
            raw, _ = self._read_raw()
            raw["filter_enabled"] = enabled
            self._write_raw(raw)
        return enabled

    def people(self) -> list[FacePerson]:
        """Return enrolled people (for tests and internal callers)."""

        with self._lock:
            raw, _ = self._read_raw()
            filter_enabled, people = _load_people(raw)
            return people
