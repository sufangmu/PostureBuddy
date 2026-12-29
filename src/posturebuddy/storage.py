"""Local SQLite storage and snapshot files for the dashboard.

Only metadata and alert-time snapshots are stored. There is no continuous
video recording. The database is shared between the monitor process (writer)
and the dashboard process (reader) through SQLite WAL mode.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from .models import (
    EVENT_PRIORITY,
    AnalyzerConfig,
    Event,
    PromptConfig,
    RetentionConfig,
    ScheduleConfig,
    TvDetectionConfig,
)
from .policy import Reminder
from .tv import (
    tv_config_from_payload,
    tv_config_to_payload,
    validate_tv_config,
)
from .prompts import (
    prompt_config_from_payload,
    prompt_config_to_payload,
    validate_prompt_config,
)
from .settings import (
    analyzer_config_from_payload,
    analyzer_config_to_payload,
    migrate_legacy_analyzer_config_payload,
    retention_config_from_payload,
    retention_config_to_payload,
    retention_defaults_payload,
    schedule_config_from_payload,
    schedule_config_to_payload,
    schedule_defaults_payload,
    validate_analyzer_config,
    validate_retention_config,
    validate_schedule_config,
)

log = logging.getLogger(__name__)

_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_STATUS_MEASUREMENT_KEYS = (
    "distance_ratio",
    "face_visible",
    "head_yaw_deg",
    "head_roll_deg",
    "head_pitch_deg",
    "torso_roll_deg",
    "torso_yaw_deg",
    "gaze_at_tv",
)
_STATUS_BOOLEAN_MEASUREMENT_KEYS = ("face_visible", "gaze_at_tv")


def _normalize_status_measurements(
    payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Keep only finite numeric and boolean live measurements for /api/status."""

    if not isinstance(payload, dict):
        return None
    normalized: dict[str, Any] = {}
    for key in _STATUS_MEASUREMENT_KEYS:
        if key not in payload:
            continue
        value = payload[key]
        if value is None:
            normalized[key] = None
        elif key in _STATUS_BOOLEAN_MEASUREMENT_KEYS:
            if isinstance(value, bool):
                normalized[key] = value
        elif not isinstance(value, bool) and isinstance(value, (int, float)):
            number = float(value)
            if math.isfinite(number):
                normalized[key] = number
    return normalized if normalized else None


def _local_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now().astimezone()
    if now.tzinfo is None:
        return now.astimezone()
    return now.astimezone()


def _coerce_local_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return _local_now(value).date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError("日期格式应为 YYYY-MM-DD") from exc


def _event_values() -> list[str]:
    return [event.value for event in EVENT_PRIORITY]


class MonitorStorage:
    """Small, dependency-free persistence layer used by monitor and web UI."""

    def __init__(
        self,
        db_path: str | os.PathLike[str] = "data/monitor.sqlite3",
        snapshots_dir: str | os.PathLike[str] = "data/snapshots",
        snapshot_retention_days: int = 30,
    ) -> None:
        self.db_path = Path(db_path)
        self.snapshots_dir = Path(snapshots_dir)
        self.snapshot_retention_days = max(1, int(snapshot_retention_days))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        # Avoid repeating the migration notice on every ~1s engine poll.
        self._legacy_config_logged: set[tuple[int, str]] = set()
        self._init_schema()

    # ------------------------------------------------------------------ setup
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    local_date TEXT NOT NULL,
                    local_hour INTEGER NOT NULL,
                    event TEXT NOT NULL,
                    message TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    snapshot_path TEXT,
                    meta_json TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_reminders_date_event "
                "ON reminders (local_date, event)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_reminders_created "
                "ON reminders (created_at)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS status (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    updated_at REAL NOT NULL,
                    camera_ok INTEGER NOT NULL,
                    tv_on INTEGER NOT NULL,
                    active_events TEXT NOT NULL,
                    fps REAL,
                    note TEXT,
                    measurements_json TEXT
                )
                """
            )
            status_columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(status)")
            }
            if "measurements_json" not in status_columns:
                conn.execute("ALTER TABLE status ADD COLUMN measurements_json TEXT")
            for table in (
                "analyzer_config",
                "retention_config",
                "monitoring_schedule",
                "prompt_config",
                "camera_config",
                "tv_config",
            ):
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {table} (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        revision INTEGER NOT NULL,
                        updated_at REAL NOT NULL,
                        config_json TEXT NOT NULL
                    )
                    """
                )

    # --------------------------------------------------------------- reminders
    def add_reminder(
        self,
        reminder: Reminder,
        snapshot_jpeg: bytes | None = None,
        meta: dict[str, Any] | None = None,
        *,
        created_at: datetime | None = None,
    ) -> int:
        """Persist one reminder and optional alert-time JPEG.

        ``reminder.timestamp`` is normally a monotonic clock value, so the
        wall-clock time is taken from ``created_at`` (or now).
        """

        local_dt = _local_now(created_at)
        local_date = local_dt.date().isoformat()
        snapshot_rel: str | None = None

        if snapshot_jpeg:
            day_dir = self.snapshots_dir / local_date
            day_dir.mkdir(parents=True, exist_ok=True)
            stamp = local_dt.strftime("%H%M%S")
            suffix = local_dt.strftime("%f")[:-3]
            base = f"{stamp}_{suffix}_{reminder.event.value}_{reminder.attempt}"
            target = day_dir / f"{base}.jpg"
            counter = 1
            while target.exists():
                target = day_dir / f"{base}_{counter}.jpg"
                counter += 1
            tmp = target.with_suffix(".jpg.tmp")
            tmp.write_bytes(snapshot_jpeg)
            os.replace(tmp, target)
            snapshot_rel = f"{local_date}/{target.name}"

        meta_json = json.dumps(meta or {}, ensure_ascii=False, separators=(",", ":"))
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO reminders
                    (created_at, local_date, local_hour, event, message, attempt,
                     snapshot_path, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    local_dt.timestamp(),
                    local_date,
                    local_dt.hour,
                    reminder.event.value,
                    reminder.text,
                    reminder.attempt,
                    snapshot_rel,
                    meta_json,
                ),
            )
            new_id = int(cur.lastrowid)
        # Keep the newest configured number of records (and their screenshots).
        try:
            self._trim_to_record_limit(self.get_retention_config().max_reminder_records)
        except Exception:
            log.exception("按记录上限清理历史提醒失败")
        return new_id

    def list_reminders(
        self,
        *,
        limit: int = 50,
        date_str: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        event: str | None = None,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        clauses: list[str] = []
        params: list[Any] = []
        if date_str:
            clauses.append("local_date = ?")
            params.append(date_str)
        if start_date:
            clauses.append("local_date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("local_date <= ?")
            params.append(end_date)
        if event:
            clauses.append("event = ?")
            params.append(event)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT id, created_at, local_date, local_hour, event, message,
                   attempt, snapshot_path, meta_json
            FROM reminders
            {where}
            ORDER BY created_at DESC, id DESC
            LIMIT ?
        """
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._reminder_row(row) for row in rows]

    def get_reminder(self, reminder_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, created_at, local_date, local_hour, event, message,
                       attempt, snapshot_path, meta_json
                FROM reminders WHERE id = ?
                """,
                (int(reminder_id),),
            ).fetchone()
        return self._reminder_row(row) if row is not None else None

    def _reminder_row(self, row: sqlite3.Row) -> dict[str, Any]:
        snap = row["snapshot_path"]
        snapshot_available = bool(
            snap and (self.snapshots_dir / snap).is_file()
        )
        try:
            meta = json.loads(row["meta_json"]) if row["meta_json"] else {}
        except json.JSONDecodeError:
            meta = {}
        return {
            "id": int(row["id"]),
            "occurred_at": float(row["created_at"]),
            "local_date": row["local_date"],
            "local_hour": int(row["local_hour"]),
            "event": row["event"],
            "message": row["message"],
            "attempt": int(row["attempt"]),
            "snapshot_path": snap if snapshot_available else None,
            "snapshot_available": snapshot_available,
            "meta": meta,
        }

    # ------------------------------------------------------ analyzer settings
    def save_analyzer_config(self, config: AnalyzerConfig) -> tuple[int, float]:
        """Validate and persist admin-page threshold settings atomically.

        Returns ``(revision, updated_at)``; the revision increments on each save
        so the monitor engine can detect and apply changes without restarting.
        """

        validate_analyzer_config(config)
        raw = json.dumps(
            analyzer_config_to_payload(config),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        stamp = time.time()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT revision FROM analyzer_config WHERE id = 1"
            ).fetchone()
            revision = (int(row["revision"]) if row is not None else 0) + 1
            conn.execute(
                """
                INSERT INTO analyzer_config (id, revision, updated_at, config_json)
                VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    revision = excluded.revision,
                    updated_at = excluded.updated_at,
                    config_json = excluded.config_json
                """,
                (revision, stamp, raw),
            )
        return revision, stamp

    def get_analyzer_config_state(
        self,
    ) -> tuple[AnalyzerConfig | None, int, float | None]:
        """Return ``(saved_config_or_None, revision, updated_at)``.

        No saved row means callers should use ``AnalyzerConfig()`` defaults.
        A corrupt row is logged and treated like no saved override, while its
        revision is preserved so a later save still changes the revision.
        """

        with self._connect() as conn:
            row = conn.execute(
                "SELECT revision, updated_at, config_json "
                "FROM analyzer_config WHERE id = 1"
            ).fetchone()
        if row is None:
            return None, 0, None
        revision = int(row["revision"])
        updated_at = float(row["updated_at"])
        try:
            raw_payload = json.loads(row["config_json"])
            try:
                config = analyzer_config_from_payload(raw_payload)
            except ValueError:
                config = migrate_legacy_analyzer_config_payload(raw_payload)
                key = (revision, row["config_json"])
                if key not in self._legacy_config_logged:
                    self._legacy_config_logged.add(key)
                    log.info(
                        "检测到旧版阈值配置（修订 %s），保留其它阈值并改用距离提醒默认值",
                        revision,
                    )
        except (TypeError, ValueError, json.JSONDecodeError):
            log.exception("数据库中的坐姿阈值无效，改用默认值")
            return None, revision, updated_at
        return config, revision, updated_at

    # ------------------------------------------------------ schedule settings
    def save_schedule_config(
        self, config: ScheduleConfig
    ) -> tuple[int, float]:
        """Validate and persist automatic detection-period settings."""

        validate_schedule_config(config)
        raw = json.dumps(
            schedule_config_to_payload(config),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        stamp = time.time()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT revision FROM monitoring_schedule WHERE id = 1"
            ).fetchone()
            revision = (int(row["revision"]) if row is not None else 0) + 1
            conn.execute(
                """
                INSERT INTO monitoring_schedule
                    (id, revision, updated_at, config_json)
                VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    revision = excluded.revision,
                    updated_at = excluded.updated_at,
                    config_json = excluded.config_json
                """,
                (revision, stamp, raw),
            )
        return revision, stamp

    def get_schedule_config_state(
        self,
    ) -> tuple[ScheduleConfig | None, int, float | None]:
        """Return ``(saved_config_or_None, revision, updated_at)``."""

        with self._connect() as conn:
            row = conn.execute(
                "SELECT revision, updated_at, config_json "
                "FROM monitoring_schedule WHERE id = 1"
            ).fetchone()
        if row is None:
            return None, 0, None
        revision = int(row["revision"])
        updated_at = float(row["updated_at"])
        try:
            config = schedule_config_from_payload(json.loads(row["config_json"]))
        except (TypeError, ValueError, json.JSONDecodeError):
            log.exception("数据库中的自动检测时段设置无效，改用默认值")
            return None, revision, updated_at
        return config, revision, updated_at

    def get_schedule_config(self) -> ScheduleConfig:
        saved, _, _ = self.get_schedule_config_state()
        return saved if saved is not None else ScheduleConfig()

    # ---------------------------------------------------------- TV settings
    def save_tv_config(
        self, config: TvDetectionConfig
    ) -> tuple[int, float]:
        """Validate and persist TV on/off detection settings atomically."""

        validate_tv_config(config)
        raw = json.dumps(
            tv_config_to_payload(config),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        stamp = time.time()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT revision FROM tv_config WHERE id = 1"
            ).fetchone()
            revision = (int(row["revision"]) if row is not None else 0) + 1
            conn.execute(
                """
                INSERT INTO tv_config (id, revision, updated_at, config_json)
                VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    revision = excluded.revision,
                    updated_at = excluded.updated_at,
                    config_json = excluded.config_json
                """,
                (revision, stamp, raw),
            )
        return revision, stamp

    def get_tv_config_state(
        self,
    ) -> tuple[TvDetectionConfig | None, int, float | None]:
        """Return ``(saved_config_or_None, revision, updated_at)``."""

        with self._connect() as conn:
            row = conn.execute(
                "SELECT revision, updated_at, config_json "
                "FROM tv_config WHERE id = 1"
            ).fetchone()
        if row is None:
            return None, 0, None
        revision = int(row["revision"])
        updated_at = float(row["updated_at"])
        try:
            config = tv_config_from_payload(json.loads(row["config_json"]))
        except (TypeError, ValueError, json.JSONDecodeError):
            log.exception("数据库中的电视检测设置无效，改用默认值")
            return None, revision, updated_at
        return config, revision, updated_at

    def get_tv_config(self) -> TvDetectionConfig:
        saved, _, _ = self.get_tv_config_state()
        return saved if saved is not None else TvDetectionConfig()

    # ----------------------------------------------------- retention settings
    def save_retention_config(
        self, config: RetentionConfig
    ) -> tuple[int, float]:
        """Validate and persist data-retention settings atomically."""

        validate_retention_config(config)
        raw = json.dumps(
            retention_config_to_payload(config),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        stamp = time.time()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT revision FROM retention_config WHERE id = 1"
            ).fetchone()
            revision = (int(row["revision"]) if row is not None else 0) + 1
            conn.execute(
                """
                INSERT INTO retention_config (id, revision, updated_at, config_json)
                VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    revision = excluded.revision,
                    updated_at = excluded.updated_at,
                    config_json = excluded.config_json
                """,
                (revision, stamp, raw),
            )
        return revision, stamp

    def get_retention_config_state(
        self,
    ) -> tuple[RetentionConfig | None, int, float | None]:
        """Return ``(saved_config_or_None, revision, updated_at)``."""

        with self._connect() as conn:
            row = conn.execute(
                "SELECT revision, updated_at, config_json "
                "FROM retention_config WHERE id = 1"
            ).fetchone()
        if row is None:
            return None, 0, None
        revision = int(row["revision"])
        updated_at = float(row["updated_at"])
        try:
            config = retention_config_from_payload(json.loads(row["config_json"]))
        except (TypeError, ValueError, json.JSONDecodeError):
            log.exception("数据库中的数据保留设置无效，改用默认值")
            return None, revision, updated_at
        return config, revision, updated_at

    def get_retention_config(self) -> RetentionConfig:
        """Saved retention settings, or the CLI/constructor fallback."""

        saved, _, _ = self.get_retention_config_state()
        if saved is not None:
            return saved
        defaults = RetentionConfig()
        # ``snapshot_retention_days`` preserves --retention-days as the
        # initial fallback before the admin page saves its own value.
        return RetentionConfig(
            history_retention_days=max(
                1, min(365, int(self.snapshot_retention_days))
            ),
            max_reminder_records=defaults.max_reminder_records,
        )

    # ------------------------------------------------------ prompt audio settings
    def save_prompt_config(self, config: PromptConfig) -> tuple[int, float]:
        """Validate and persist the selected reminder prompt source."""

        validate_prompt_config(config)
        raw = json.dumps(
            prompt_config_to_payload(config),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        stamp = time.time()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT revision FROM prompt_config WHERE id = 1"
            ).fetchone()
            revision = (int(row["revision"]) if row is not None else 0) + 1
            conn.execute(
                """
                INSERT INTO prompt_config
                    (id, revision, updated_at, config_json)
                VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    revision = excluded.revision,
                    updated_at = excluded.updated_at,
                    config_json = excluded.config_json
                """,
                (revision, stamp, raw),
            )
        return revision, stamp

    def get_prompt_config_state(
        self,
    ) -> tuple[PromptConfig | None, int, float | None]:
        """Return ``(saved_config_or_None, revision, updated_at)``."""

        with self._connect() as conn:
            row = conn.execute(
                "SELECT revision, updated_at, config_json "
                "FROM prompt_config WHERE id = 1"
            ).fetchone()
        if row is None:
            return None, 0, None
        revision = int(row["revision"])
        updated_at = float(row["updated_at"])
        try:
            config = prompt_config_from_payload(json.loads(row["config_json"]))
        except (TypeError, ValueError, json.JSONDecodeError):
            log.exception("数据库中的提示音设置无效，改用默认值")
            return None, revision, updated_at
        return config, revision, updated_at

    def get_prompt_config(self) -> PromptConfig:
        saved, _, _ = self.get_prompt_config_state()
        return saved if saved is not None else PromptConfig()

    # ---------------------------------------------------- camera preference
    def save_camera_source(self, source: str | int) -> tuple[int, float]:
        """Persist the camera selected from the device page."""

        value = str(source).strip()
        if not value or len(value) > 512:
            raise ValueError("摄像头来源不能为空且长度不能超过 512")
        raw = json.dumps({"source": value}, ensure_ascii=False, separators=(",", ":"))
        stamp = time.time()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT revision FROM camera_config WHERE id = 1"
            ).fetchone()
            revision = (int(row["revision"]) if row is not None else 0) + 1
            conn.execute(
                """
                INSERT INTO camera_config (id, revision, updated_at, config_json)
                VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    revision = excluded.revision,
                    updated_at = excluded.updated_at,
                    config_json = excluded.config_json
                """,
                (revision, stamp, raw),
            )
        return revision, stamp

    def get_camera_source_state(
        self,
    ) -> tuple[str | None, int, float | None]:
        """Return ``(saved_source_or_None, revision, updated_at)``."""

        with self._connect() as conn:
            row = conn.execute(
                "SELECT revision, updated_at, config_json "
                "FROM camera_config WHERE id = 1"
            ).fetchone()
        if row is None:
            return None, 0, None
        revision = int(row["revision"])
        updated_at = float(row["updated_at"])
        try:
            payload = json.loads(row["config_json"])
            source = payload.get("source") if isinstance(payload, dict) else None
            if not isinstance(source, str) or not source.strip():
                raise ValueError("invalid camera source")
            return source.strip(), revision, updated_at
        except (TypeError, ValueError, json.JSONDecodeError):
            log.exception("数据库中的摄像头选择无效，改用启动参数")
            return None, revision, updated_at

    def get_camera_source(self) -> str | None:
        source, _, _ = self.get_camera_source_state()
        return source

    def _delete_snapshot_rel(self, relative: str | None) -> int:
        if not relative:
            return 0
        path = self.snapshot_file(relative)
        if path is None:
            return 0
        try:
            path.unlink(missing_ok=True)
        except OSError:
            return 0
        return 1

    def _cleanup_empty_dirs(self) -> None:
        if not self.snapshots_dir.is_dir():
            return
        for entry in list(self.snapshots_dir.iterdir()):
            if not entry.is_dir() or not _DATE_DIR_RE.match(entry.name):
                continue
            try:
                entry.rmdir()
            except OSError:
                pass

    def _trim_to_record_limit(self, max_records: int) -> int:
        """Delete oldest reminder rows beyond ``max_records`` and snapshots."""

        limit = max(1, int(max_records))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, snapshot_path FROM reminders "
                "ORDER BY created_at DESC, id DESC LIMIT -1 OFFSET ?",
                (limit,),
            ).fetchall()
            if not rows:
                return 0
            ids = [(int(row["id"]),) for row in rows]
            conn.executemany("DELETE FROM reminders WHERE id = ?", ids)
        removed_files = 0
        for row in rows:
            removed_files += self._delete_snapshot_rel(row["snapshot_path"])
        self._cleanup_empty_dirs()
        if removed_files:
            log.info("按记录上限清理了 %s 条历史记录、%s 张截图", len(rows), removed_files)
        else:
            log.info("按记录上限清理了 %s 条历史记录", len(rows))
        return len(rows)

    def purge_legacy_events(self) -> dict[str, int]:
        """Physically remove historical sofa rows and their snapshot files.

        Older versions kept ``event='left_sofa'`` rows for display; the
        interface now shows only the three active posture events. This method
        is safe to call repeatedly and is also run by :meth:`apply_retention`.
        """

        legacy_values = ("left_sofa",)
        placeholders = ",".join("?" for _ in legacy_values)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, snapshot_path FROM reminders "
                f"WHERE event IN ({placeholders})",
                legacy_values,
            ).fetchall()
            if rows:
                conn.executemany(
                    "DELETE FROM reminders WHERE id = ?",
                    [(int(row["id"]),) for row in rows],
                )
        removed_snapshots = 0
        for row in rows:
            removed_snapshots += self._delete_snapshot_rel(row["snapshot_path"])
        self._cleanup_empty_dirs()
        if rows:
            log.info(
                "已清理旧版“离开沙发”历史数据：%s 条记录、%s 张截图",
                len(rows),
                removed_snapshots,
            )
        return {"records": len(rows), "snapshots": removed_snapshots}

    # ----------------------------------------------------------- full data wipe
    def clear_all_data(self) -> dict[str, int]:
        """Delete every reminder/status/settings row and all snapshot files.

        Used by the admin "clear all data" action. Face templates, custom
        prompts and calibration files are managed by their own modules and
        cleared by the web handler as part of the same action.
        """

        with self._connect() as conn:
            record_count = int(
                conn.execute("SELECT COUNT(*) FROM reminders").fetchone()[0]
            )
            for table in (
                "reminders",
                "status",
                "analyzer_config",
                "retention_config",
                "monitoring_schedule",
                "prompt_config",
                "camera_config",
                "tv_config",
            ):
                conn.execute(f"DELETE FROM {table}")
            try:
                conn.execute("DELETE FROM sqlite_sequence WHERE name = 'reminders'")
            except sqlite3.OperationalError:
                pass

        removed_snapshots = 0
        if self.snapshots_dir.is_dir():
            def clear_dir(directory: Path) -> None:
                nonlocal removed_snapshots
                for child in list(directory.iterdir()):
                    if child.is_dir() and not child.is_symlink():
                        clear_dir(child)
                        try:
                            child.rmdir()
                        except OSError:
                            pass
                    else:
                        try:
                            child.unlink()
                            removed_snapshots += 1
                        except OSError:
                            log.warning("清除截图失败：%s", child, exc_info=True)

            clear_dir(self.snapshots_dir)
        log.info(
            "已清除所有提醒与设置数据：%s 条记录、%s 张截图",
            record_count,
            removed_snapshots,
        )
        return {
            "removed_records": record_count,
            "removed_snapshots": removed_snapshots,
        }

    def apply_retention(
        self,
        config: RetentionConfig | None = None,
        *,
        now: datetime | None = None,
    ) -> dict[str, int]:
        """Prune reminder rows/snapshots by age and by the record limit.

        Called when settings are saved and by the monitor periodically. The
        configured ``history_retention_days`` applies to both records and
        screenshots so totals in the dashboard correspond to retained history.
        """

        chosen = config or self.get_retention_config()
        validate_retention_config(chosen)
        today = _local_now(now).date()
        cutoff = (today - timedelta(days=max(0, chosen.history_retention_days - 1))).isoformat()
        removed_records = 0
        removed_snapshots = 0
        legacy = self.purge_legacy_events()
        removed_records += legacy["records"]
        removed_snapshots += legacy["snapshots"]
        with self._connect() as conn:
            old_rows = conn.execute(
                "SELECT id, snapshot_path FROM reminders WHERE local_date < ?",
                (cutoff,),
            ).fetchall()
            if old_rows:
                conn.executemany(
                    "DELETE FROM reminders WHERE id = ?",
                    [(int(row["id"]),) for row in old_rows],
                )
                removed_records += len(old_rows)
                for row in old_rows:
                    removed_snapshots += self._delete_snapshot_rel(row["snapshot_path"])
        # Drop any orphaned/old snapshot folders as well.
        if self.snapshots_dir.is_dir():
            for entry in list(self.snapshots_dir.iterdir()):
                if not entry.is_dir() or not _DATE_DIR_RE.match(entry.name):
                    continue
                if entry.name >= cutoff:
                    continue
                for child in sorted(entry.rglob("*")):
                    if child.is_file():
                        try:
                            child.unlink(missing_ok=True)
                            removed_snapshots += 1
                        except OSError:
                            pass
        self._cleanup_empty_dirs()
        trim_config = RetentionConfig(
            history_retention_days=chosen.history_retention_days,
            max_reminder_records=chosen.max_reminder_records,
        )
        # enforce max via a temporary connection-aware call
        with self._connect() as conn:
            excess = conn.execute(
                "SELECT id, snapshot_path FROM reminders "
                "ORDER BY created_at DESC, id DESC LIMIT -1 OFFSET ?",
                (trim_config.max_reminder_records,),
            ).fetchall()
            if excess:
                conn.executemany(
                    "DELETE FROM reminders WHERE id = ?",
                    [(int(row["id"]),) for row in excess],
                )
                removed_records += len(excess)
                for row in excess:
                    removed_snapshots += self._delete_snapshot_rel(row["snapshot_path"])
        self._cleanup_empty_dirs()
        if removed_records or removed_snapshots:
            log.info(
                "已按保留设置清理历史数据：%s 条记录、%s 张截图（保留 %s 天 / 最多 %s 条）",
                removed_records,
                removed_snapshots,
                chosen.history_retention_days,
                chosen.max_reminder_records,
            )
        return {
            "removed_records": removed_records,
            "removed_snapshots": removed_snapshots,
            "retained_records": int(self.stats()["reminders"]),
            "history_retention_days": chosen.history_retention_days,
            "max_reminder_records": chosen.max_reminder_records,
        }

    # ----------------------------------------------------------------- summary
    def summary(
        self,
        *,
        days: int = 7,
        now: datetime | None = None,
        start_date: str | date | None = None,
        end_date: str | date | None = None,
    ) -> dict[str, Any]:
        """Counts for today, a trend/range and all-time totals.

        By default the trend window ends today and covers ``days`` days. When
        ``start_date``/``end_date`` are provided, the trend and ``range`` totals
        cover that inclusive custom date range instead.
        """

        days = max(1, min(int(days), 31))
        today = _local_now(now).date()
        if start_date is not None or end_date is not None:
            end = _coerce_local_date(end_date if end_date is not None else start_date)
            start = _coerce_local_date(start_date if start_date is not None else end_date)
            if start > end:
                raise ValueError("开始日期不能晚于结束日期")
            if (end - start).days > 365:
                raise ValueError("时间范围不能超过 366 天")
            window_start, window_end = start, end
        else:
            window_end = today
            window_start = today - timedelta(days=days - 1)
        date_count = (window_end - window_start).days + 1
        date_keys = [
            (window_start + timedelta(days=i)).isoformat()
            for i in range(date_count)
        ]

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT local_date, event, COUNT(*) AS n
                FROM reminders
                WHERE local_date >= ? AND local_date <= ?
                GROUP BY local_date, event
                """,
                (window_start.isoformat(), window_end.isoformat()),
            ).fetchall()
            today_rows = conn.execute(
                "SELECT event, COUNT(*) AS n FROM reminders "
                "WHERE local_date = ? GROUP BY event",
                (today.isoformat(),),
            ).fetchall()
            all_rows = conn.execute(
                "SELECT event, COUNT(*) AS n FROM reminders GROUP BY event"
            ).fetchall()

        events = _event_values()
        zero_counts = {event: 0 for event in events}
        by_day: dict[str, dict[str, int]] = {
            key: dict(zero_counts) for key in date_keys
        }
        for row in rows:
            day_key = row["local_date"]
            if day_key in by_day and row["event"] in by_day[day_key]:
                by_day[day_key][row["event"]] = int(row["n"])

        trend = []
        for key in date_keys:
            counts = by_day[key]
            trend.append(
                {
                    "date": key,
                    "counts": counts,
                    "total": sum(counts.values()),
                }
            )

        today_counts = {event: 0 for event in events}
        for row in today_rows:
            if row["event"] in today_counts:
                today_counts[row["event"]] = int(row["n"])
        all_counts = {event: 0 for event in events}
        for row in all_rows:
            if row["event"] in all_counts:
                all_counts[row["event"]] = int(row["n"])
        range_counts = {event: 0 for event in events}
        for key in date_keys:
            for event in events:
                range_counts[event] += by_day[key][event]

        today_total = sum(today_counts.values())
        reminder_days = len({row["local_date"] for row in rows})
        return {
            "date": today.isoformat(),
            "today": {
                "counts": today_counts,
                "total": today_total,
            },
            "trend": trend,
            "range": {
                "start_date": window_start.isoformat(),
                "end_date": window_end.isoformat(),
                "days": len(date_keys),
                "counts": range_counts,
                "total": sum(range_counts.values()),
            },
            "all_time": {
                "counts": all_counts,
                "total": sum(all_counts.values()),
            },
            "reminder_days": reminder_days,
        }

    # ------------------------------------------------------------------ status
    def set_status(
        self,
        *,
        camera_ok: bool,
        tv_on: bool,
        active_events: Iterable[Event | str] = (),
        fps: float | None = None,
        note: str | None = None,
        measurements: dict[str, Any] | None = None,
        updated_at: datetime | None = None,
    ) -> None:
        stamp = _local_now(updated_at).timestamp()
        active = [
            ev.value if isinstance(ev, Event) else str(ev) for ev in active_events
        ]
        normalized_measurements = _normalize_status_measurements(measurements)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO status
                    (id, updated_at, camera_ok, tv_on, active_events, fps, note,
                     measurements_json)
                VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    camera_ok = excluded.camera_ok,
                    tv_on = excluded.tv_on,
                    active_events = excluded.active_events,
                    fps = excluded.fps,
                    note = excluded.note,
                    measurements_json = excluded.measurements_json
                """,
                (
                    stamp,
                    1 if camera_ok else 0,
                    1 if tv_on else 0,
                    json.dumps(active, ensure_ascii=False),
                    float(fps) if fps is not None else None,
                    note,
                    (
                        json.dumps(normalized_measurements, ensure_ascii=False)
                        if normalized_measurements is not None
                        else None
                    ),
                ),
            )

    def get_status(self, *, now: datetime | None = None) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT updated_at, camera_ok, tv_on, active_events, fps, note, "
                "measurements_json FROM status WHERE id = 1"
            ).fetchone()
        if row is None:
            return None
        try:
            active = json.loads(row["active_events"])
        except json.JSONDecodeError:
            active = []
        measurements: dict[str, Any] | None = None
        raw_measurements = row["measurements_json"]
        if raw_measurements:
            try:
                measurements = _normalize_status_measurements(
                    json.loads(raw_measurements)
                )
            except (TypeError, json.JSONDecodeError):
                measurements = None
        now_ts = _local_now(now).timestamp()
        return {
            "updated_at": float(row["updated_at"]),
            "age_s": max(0.0, now_ts - float(row["updated_at"])),
            "camera_ok": bool(row["camera_ok"]),
            "tv_on": bool(row["tv_on"]),
            "active_events": active,
            "fps": row["fps"],
            "note": row["note"],
            "measurements": measurements,
        }

    # --------------------------------------------------------------- snapshots
    def snapshot_file(self, relative_path: str) -> Path | None:
        """Resolve a DB snapshot path safely inside ``snapshots_dir``."""

        candidate = (self.snapshots_dir / relative_path).resolve()
        root = self.snapshots_dir.resolve()
        if candidate != root and root not in candidate.parents:
            return None
        if not candidate.is_file():
            return None
        return candidate

    def purge_expired_snapshots(self, *, now: datetime | None = None) -> int:
        """Delete snapshot files for days older than the retention window.

        Reminder counts and rows stay in SQLite; only snapshot images expire.
        """

        today = _local_now(now).date()
        cutoff = (today - timedelta(days=self.snapshot_retention_days)).isoformat()
        removed = 0
        if self.snapshots_dir.is_dir():
            for entry in list(self.snapshots_dir.iterdir()):
                if not entry.is_dir() or not _DATE_DIR_RE.match(entry.name):
                    continue
                if entry.name >= cutoff:
                    continue
                for child in entry.rglob("*"):
                    if child.is_file():
                        child.unlink(missing_ok=True)
                        removed += 1
                try:
                    entry.rmdir()
                except OSError:
                    pass
        with self._connect() as conn:
            conn.execute(
                "UPDATE reminders SET snapshot_path = NULL "
                "WHERE local_date < ? AND snapshot_path IS NOT NULL",
                (cutoff,),
            )
        return removed

    def stats(self) -> dict[str, Any]:
        """Lightweight diagnostics for tests and the status panel."""

        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM reminders").fetchone()[0]
        return {
            "db_path": str(self.db_path),
            "snapshots_dir": str(self.snapshots_dir),
            "reminders": int(count),
            "snapshot_retention_days": self.snapshot_retention_days,
            "checked_at": time.time(),
        }
