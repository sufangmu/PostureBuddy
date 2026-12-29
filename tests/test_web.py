from __future__ import annotations

import base64
import http.client
import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from urllib.parse import urlencode

import numpy as np

from posturebuddy.live import FrameHub
from posturebuddy.models import (
    AnalyzerConfig,
    Event,
    RetentionConfig,
    ScheduleConfig,
    SchedulePeriod,
    TvDetectionConfig,
)
from posturebuddy.perception import (
    Calibration,
    CaptureInProgressError,
    FaceEnrollInProgressError,
)
from posturebuddy.policy import Reminder
from posturebuddy.storage import MonitorStorage
from posturebuddy.faces import FaceLibrary
from posturebuddy.prompts import PromptConfig, PromptLibrary
from posturebuddy.web import (
    WebAuth,
    access_urls,
    generate_access_code,
    start_in_thread,
    stop_server,
)


def make_storage(tmp_path) -> tuple[MonitorStorage, dict]:
    storage = MonitorStorage(tmp_path / "db.sqlite3", tmp_path / "snapshots")
    storage.set_status(camera_ok=True, tv_on=True, note="运行中")
    reminder_id = storage.add_reminder(
        Reminder(timestamp=1.0, event=Event.TOO_CLOSE, text="太近了，往后退一点。", attempt=1),
        b"\xff\xd8fake-jpeg\xff\xd9",
        meta={"fps": 8.0},
    )
    row = storage.get_reminder(reminder_id)
    assert row is not None
    return storage, row


@contextmanager
def running(storage: MonitorStorage, auth: WebAuth | None = None, frames=None, **kwargs):
    server, thread, _ = start_in_thread(
        storage, host="127.0.0.1", port=0, auth=auth, frames=frames, **kwargs
    )
    port = int(server.server_address[1])
    try:
        yield port
    finally:
        stop_server(server, thread)


def http_request(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, http.client.HTTPMessage, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    req_headers = {"Connection": "close"}
    if headers:
        req_headers.update(headers)
    if isinstance(body, str):
        body = body.encode("utf-8")
    try:
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, resp.headers, data
    finally:
        conn.close()


def login(port: int, password: str):
    body = urlencode({"password": password})
    return http_request(
        port,
        "POST",
        "/login",
        body=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )


def cookie_from_headers(headers: http.client.HTTPMessage) -> str:
    raw = headers.get("Set-Cookie", "")
    assert "posturebuddy_session=" in raw
    return raw.split(";", 1)[0]


def json_body(data: bytes) -> dict:
    return json.loads(data.decode("utf-8"))


def test_no_auth_loopback_serves_five_page_admin_and_api(tmp_path):
    storage, row = make_storage(tmp_path)
    with running(storage) as port:
        status, headers, body = http_request(port, "GET", "/")
        assert status == 200
        assert "text/html" in headers.get("Content-Type", "")
        page = body.decode("utf-8")
        assert "电视" in page
        assert "PostureBuddy" in page and "坐姿助手" in page
        assert "检测开关" in page and "摄像头开关" in page and "/api/monitoring" in page
        assert 'id="monitor-toggle"' in page and 'id="camera-toggle"' in page
        assert 'id="theme-toggle"' in page
        assert "data-theme" in page and "posturebuddy-theme" in page
        assert "深色模式" in page and "浅色模式" in page
        assert "不在自动检测时段，摄像头已自动关闭。需要查看画面时打开“摄像头”开关（仅预览）。" in page
        assert "不在自动检测时段，摄像头已自动关闭以省电和保护隐私" not in page
        assert 'id="manual-camera-btn"' not in page
        assert 'id="camera-off-btn"' not in page and 'id="camera-on-btn"' not in page
        assert 'id="monitor-toggle-btn"' not in page
        for marker in (
            'id="page-home"',
            'id="page-stats"',
            'id="page-params"',
            'id="page-device"',
            'id="page-settings"',
            'id="home-live-panel"',
            'id="live-img"',
            'id="live-toggle"',
            "/api/live.mjpg",
            'id="active-events"',
            'id="lightbox"',
            'id="lightbox-img"',
            'data-mobile-tab="home"',
        ):
            assert marker in page, marker
        assert page.count('data-mobile-tab="') == 5
        assert "返回看板" not in page
        assert 'href="/admin">设置</a>' not in page
        assert "left_sofa" not in page and "离开沙发" not in page
        assert headers.get("Content-Security-Policy")
        assert headers.get("X-Content-Type-Options") == "nosniff"

        status, headers, body = http_request(port, "GET", "/admin")
        assert status == 200 and body.decode("utf-8") == page
        status, headers, _ = http_request(port, "GET", "/index.html")
        assert status == 303 and headers.get("Location") == "/"

        status, headers, body = http_request(port, "GET", "/api/summary?days=7")
        assert status == 200
        payload = json_body(body)
        assert payload["auth_enabled"] is False
        assert payload["summary"]["today"]["total"] == 1
        assert len(payload["summary"]["trend"]) == 7
        assert payload["status"] is not None

        status, headers, body = http_request(port, "GET", "/api/status")
        assert status == 200
        status_payload = json_body(body)
        assert status_payload["auth_enabled"] is False
        assert "measurements" in status_payload["status"]

        status, headers, body = http_request(port, "GET", "/api/reminders?limit=5")
        assert status == 200
        items = json_body(body)["items"]
        assert len(items) == 1
        assert items[0]["message"] == "太近了，往后退一点。"
        assert items[0]["event"] == "too_close"

        day = items[0]["local_date"]
        status, _, body = http_request(port, "GET", f"/api/reminders?date={day}")
        assert status == 200 and len(json_body(body)["items"]) == 1
        status, _, body = http_request(port, "GET", "/api/reminders?date=2000-01-01")
        assert status == 200 and json_body(body)["items"] == []

        snapshot_path = row["snapshot_path"]
        status, headers, body = http_request(port, "GET", f"/snapshots/{snapshot_path}")
        assert status == 200
        assert headers.get("Content-Type") == "image/jpeg"
        assert body == b"\xff\xd8fake-jpeg\xff\xd9"

        status, _, body = http_request(port, "GET", "/healthz")
        assert status == 200 and json_body(body)["ok"] is True
        assert json_body(body)["auth_enabled"] is False

        status, headers, body = http_request(port, "GET", "/manifest.webmanifest")
        assert status == 200 and "manifest" in headers.get("Content-Type", "")
        manifest = json_body(body)
        assert manifest["name"] == "PostureBuddy（坐姿助手）"
        assert manifest["short_name"] == "坐姿助手"
        assert "PostureBuddy" in manifest["description"]
        status, headers, body = http_request(port, "GET", "/sw.js")
        assert status == 200 and headers.get("Service-Worker-Allowed") == "/"
        assert b"posturebuddy-shell-v30" in body
        status, headers, body = http_request(port, "GET", "/icon.svg")
        assert status == 200 and headers.get("Content-Type", "").startswith("image/svg+xml")

        # Loopback no-auth mode: /login simply redirects to the dashboard.
        status, headers, _ = http_request(port, "GET", "/login")
        assert status == 303 and headers.get("Location") == "/"
        status, headers, _ = http_request(port, "GET", "/logout")
        assert status == 303 and headers.get("Location") == "/"


def test_api_parameter_validation_and_unknown_routes(tmp_path):
    storage, _ = make_storage(tmp_path)
    with running(storage) as port:
        for path in (
            "/api/summary?days=0",
            "/api/summary?days=32",
            "/api/summary?days=abc",
            "/api/reminders?limit=0",
            "/api/reminders?limit=201",
            "/api/reminders?limit=x",
            "/api/reminders?date=2026-1-1",
            "/api/reminders?event=bad",
        ):
            status, _, body = http_request(port, "GET", path)
            assert status == 400, path
            assert "error" in json_body(body)

        status, _, body = http_request(port, "GET", "/api/reminders?event=left_sofa&date=2026-12-26")
        assert status == 400 and "error" in json_body(body)
        status, _, body = http_request(port, "GET", "/api/nope")
        assert status == 404
        status, _, body = http_request(port, "GET", "/nope")
        assert status == 404

        # Read-only API: writes are rejected.
        status, _, _ = http_request(port, "POST", "/api/reminders", body=b"{}")
        assert status == 405
        status, _, _ = http_request(port, "PUT", "/api/reminders", body=b"{}")
        assert status == 405
        status, _, _ = http_request(port, "DELETE", "/api/reminders")
        assert status == 405


def test_snapshot_route_rejects_traversal_and_non_jpeg(tmp_path):
    storage, _ = make_storage(tmp_path)
    outside = tmp_path / "secret.jpg"
    outside.write_bytes(b"secret")
    (storage.snapshots_dir / "note.txt").write_text("not image", encoding="utf-8")
    with running(storage) as port:
        for path in (
            "/snapshots/../secret.jpg",
            "/snapshots/%2e%2e/secret.jpg",
            "/snapshots/" + str(outside),
            "/snapshots/note.txt",
            "/snapshots/",
            "/snapshots/missing.jpg",
        ):
            status, _, _ = http_request(port, "GET", path)
            assert status == 404, path


def test_auth_gate_and_login_session_lifecycle(tmp_path):
    storage, row = make_storage(tmp_path)
    auth = WebAuth("TEST-CODE-1234", max_failures=3)
    with running(storage, auth=auth) as port:
        # Unauthenticated page -> redirect to login; API/snapshot -> 401.
        status, headers, _ = http_request(port, "GET", "/")
        assert status == 303 and headers.get("Location") == "/login"
        status, _, body = http_request(port, "GET", "/api/summary")
        assert status == 401 and json_body(body)["auth_required"] is True
        status, _, _ = http_request(port, "GET", "/api/status")
        assert status == 401
        status, _, _ = http_request(port, "GET", "/api/reminders")
        assert status == 401
        status, _, _ = http_request(port, "GET", f"/snapshots/{row['snapshot_path']}")
        assert status == 401
        status, _, _ = http_request(port, "GET", "/healthz")
        assert status == 200

        status, headers, body = http_request(port, "GET", "/login")
        login_html = body.decode("utf-8")
        assert status == 200 and "登录" in login_html
        assert "PostureBuddy" in login_html and "坐姿助手" in login_html
        assert 'id="theme-toggle"' in login_html and "posturebuddy-theme" in login_html

        # Wrong password does not set a session cookie.
        status, headers, _ = login(port, "wrong")
        assert status == 303 and headers.get("Location") == "/login?error=invalid"
        assert not headers.get("Set-Cookie")
        status, _, _ = http_request(port, "GET", "/api/summary", headers={"Cookie": "posturebuddy_session=bogus"})
        assert status == 401

        # Correct password sets an HttpOnly session cookie and redirects home.
        status, headers, _ = login(port, "TEST-CODE-1234")
        assert status == 303 and headers.get("Location") == "/"
        set_cookie = headers.get("Set-Cookie", "")
        assert "HttpOnly" in set_cookie and "SameSite=Lax" in set_cookie
        assert "Path=/" in set_cookie and "Max-Age=" in set_cookie
        cookie = cookie_from_headers(headers)

        status, headers, body = http_request(port, "GET", "/", headers={"Cookie": cookie})
        assert status == 200
        page = body.decode("utf-8")
        assert "电视" in page and 'id="page-home"' in page
        status, _, body = http_request(port, "GET", "/api/summary", headers={"Cookie": cookie})
        assert status == 200
        payload = json_body(body)
        assert payload["auth_enabled"] is True
        assert payload["summary"]["today"]["total"] == 1
        status, _, body = http_request(
            port, "GET", f"/snapshots/{row['snapshot_path']}", headers={"Cookie": cookie}
        )
        assert status == 200 and body.startswith(b"\xff\xd8")

        # Logged-in user visiting /login is sent to the dashboard.
        status, headers, _ = http_request(port, "GET", "/login", headers={"Cookie": cookie})
        assert status == 303 and headers.get("Location") == "/"

        # Logout revokes the server-side session and expires the cookie.
        status, headers, _ = http_request(port, "GET", "/logout", headers={"Cookie": cookie})
        assert status == 303 and headers.get("Location") == "/login"
        assert "Max-Age=0" in headers.get("Set-Cookie", "")
        assert headers.get("Set-Cookie", "").startswith("posturebuddy_session=;")
        status, _, _ = http_request(port, "GET", "/api/summary", headers={"Cookie": cookie})
        assert status == 401
        status, headers, _ = http_request(port, "GET", "/", headers={"Cookie": cookie})
        assert status == 303 and headers.get("Location") == "/login"

        # Public assets contain no private data and remain reachable for login UI.
        status, _, _ = http_request(port, "GET", "/icon.svg")
        assert status == 200
        # POST other than /login must not bypass auth.
        status, _, _ = http_request(port, "POST", "/api/summary", body=b"x")
        assert status == 401


def test_login_rate_limit_locks_temporarily(tmp_path):
    storage, _ = make_storage(tmp_path)
    auth = WebAuth("RIGHT", max_failures=2, failure_window_s=60.0)
    with running(storage, auth=auth) as port:
        for _ in range(2):
            status, headers, _ = login(port, "wrong")
            assert status == 303 and headers.get("Location") == "/login?error=invalid"
        # The third attempt is rejected before checking the password, even if correct.
        status, headers, _ = login(port, "RIGHT")
        assert status == 303 and headers.get("Location") == "/login?error=locked"
        # A successful login clears the failure history for that client; simulate
        # window reset by clearing directly via the auth object.
        auth.clear_failures("127.0.0.1")
        status, headers, _ = login(port, "RIGHT")
        assert status == 303 and headers.get("Location") == "/"


def test_live_preview_unavailable_without_monitor(tmp_path):
    storage, _ = make_storage(tmp_path)
    with running(storage) as port:
        status, headers, body = http_request(port, "GET", "/api/live.mjpg")
        assert status == 503
        assert "实时画面" in json_body(body)["error"]

        # HEAD is supported and also reports unavailability without a stream.
        status, headers, body = http_request(port, "HEAD", "/api/live.mjpg")
        assert status == 503
        assert body == b""


def test_live_mjpeg_streams_new_frames(tmp_path):
    storage, _ = make_storage(tmp_path)
    hub = FrameHub(max_width=160, max_fps=30.0, initial_timeout_s=1.0)
    stop = threading.Event()
    frame = np.zeros((120, 240, 3), dtype=np.uint8)
    frame[:, :, 2] = 200

    def publisher():
        while not stop.is_set():
            hub.publish(frame)
            time.sleep(0.02)

    thread = threading.Thread(target=publisher, daemon=True)
    thread.start()
    try:
        with running(storage, frames=hub) as port:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/live.mjpg", headers={"Connection": "close"})
            response = conn.getresponse()
            assert response.status == 200
            assert response.getheader("Content-Type", "").startswith(
                "multipart/x-mixed-replace"
            )
            assert response.getheader("Cache-Control", "").startswith("no-store")
            data = b""
            deadline = time.monotonic() + 3.0
            while b"\xff\xd9" not in data and time.monotonic() < deadline:
                chunk = response.read1(4096)
                if not chunk:
                    break
                data += chunk
            assert b"--frame\r\n" in data
            assert b"Content-Type: image/jpeg" in data
            assert b"\xff\xd8" in data
            assert b"\xff\xd9" in data
            response.close()
            conn.close()
    finally:
        stop.set()
        thread.join(timeout=2.0)
    deadline = time.monotonic() + 2.0
    while hub.viewer_count and time.monotonic() < deadline:
        time.sleep(0.02)
    assert hub.viewer_count == 0


def test_auth_protects_live_stream(tmp_path):
    storage, _ = make_storage(tmp_path)
    auth = WebAuth("RIGHT")
    hub = FrameHub()
    with running(storage, auth=auth, frames=hub) as port:
        # Unauthenticated: even HEAD/GET must be rejected before streaming.
        status, _, _ = http_request(port, "GET", "/api/live.mjpg")
        assert status == 401
        status, _, _ = http_request(port, "HEAD", "/api/live.mjpg")
        assert status == 401
        status, headers, _ = login(port, "RIGHT")
        assert status == 303
        cookie = cookie_from_headers(headers)
        # Authenticated HEAD reports the stream route exists; no publisher is
        # needed because HEAD does not open the stream.
        status, headers, body = http_request(
            port, "HEAD", "/api/live.mjpg", headers={"Cookie": cookie}
        )
        assert status == 200
        assert headers.get("Content-Type", "").startswith("multipart/x-mixed-replace")
        assert body == b""

    # Auth still applies to GET with a valid cookie once a frame arrives; use a
    # publisher to prove it streams successfully when authorised.
    stop = threading.Event()
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    def publisher():
        while not stop.is_set():
            hub.publish(frame)
            time.sleep(0.02)

    thread = threading.Thread(target=publisher, daemon=True)
    thread.start()
    try:
        with running(storage, auth=auth, frames=hub) as port:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "GET",
                "/api/live.mjpg",
                headers={"Cookie": cookie, "Connection": "close"},
            )
            response = conn.getresponse()
            assert response.status == 200
            data = response.read1(4096)
            assert b"--frame" in data
            response.close()
            conn.close()
    finally:
        stop.set()
        thread.join(timeout=2.0)


def test_admin_page_and_analyzer_settings_roundtrip(tmp_path):
    storage, _ = make_storage(tmp_path)
    with running(storage) as port:
        status, headers, body = http_request(port, "GET", "/admin")
        assert status == 200
        assert "text/html" in headers.get("Content-Type", "")
        assert headers.get("Content-Security-Policy")
        html = body.decode("utf-8")
        assert "<h1>设置</h1>" in html and "/api/settings/analyzer" in html
        assert "自动检测时段" in html and "历史记录与截图保留" in html
        assert "孩子人脸库与多人筛选" in html and "检测开关" in html and "摄像头开关" in html
        assert "提示音选择与录入" in html and 'id="thresholds-page"' in html
        assert 'id="monitor-toggle"' in html
        assert 'id="camera-off-btn"' not in html and 'id="camera-on-btn"' not in html
        assert 'id="monitor-toggle-btn"' not in html
        assert 'class="mobile-tabbar"' in html and 'id="admin-sidebar"' in html
        assert 'id="mobile-more-btn"' in html
        assert 'id="mobile-page-title"' in html and 'class="sheet-handle"' in html
        assert 'data-admin-page="monitor"' in html and 'data-admin-page="tips"' in html
        assert "清除所有数据" in html and "/api/data/clear" in html
        assert 'id="face-hold-btn"' in html
        assert 'id="baseline-hold-btn"' in html
        assert 'id="baseline-cancel-preview-btn"' in html
        assert "left_sofa" not in html and "离开沙发" not in html
        assert "恢复默认值" in html
        assert "input.type = \"range\"" in html
        assert "input.type = \"checkbox\"" in html
        assert "type=\"number\"" not in html

        status, _, body = http_request(port, "GET", "/api/settings/analyzer")
        assert status == 200
        initial = json_body(body)
        assert initial["using_defaults"] is True
        assert initial["auth_enabled"] is False
        assert initial["revision"] == 0 and initial["updated_at"] is None
        assert len(initial["fields"]) == 18
        tilt = next(f for f in initial["fields"] if f["name"] == "tilt_enter_deg")
        assert tilt["label"] == "偏头/歪头触发角度" and tilt["unit"] == "°"
        assert initial["config"]["tilt_enter_deg"] == 18
        assert initial["config"]["tilt_exit_deg"] == 11
        assert initial["defaults"] == initial["config"]

        status, headers, body = http_request(port, "HEAD", "/api/settings/analyzer")
        assert status == 200 and body == b""
        assert headers.get("Content-Type", "").startswith("application/json")

        values = dict(initial["config"])
        values.update(
            {
                "tilt_enter_deg": 24,
                "tilt_exit_deg": 14,
                "tilt_enter_s": 3.2,
                "tilt_use_relative_to_torso": False,
                "distance_enter_percent": 65,
                "distance_exit_percent": 78,
                "distance_enter_s": 1.5,
                "distance_exit_s": 0.7,
            }
        )
        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/analyzer",
            body=json.dumps(values),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        saved = json_body(body)
        assert saved["ok"] is True
        assert saved["revision"] == 1
        assert saved["using_defaults"] is False
        assert saved["updated_at"] is not None
        assert saved["config"]["tilt_enter_deg"] == 24
        assert saved["config"]["tilt_exit_deg"] == 14
        assert saved["config"]["tilt_use_relative_to_torso"] is False
        assert saved["config"]["distance_enter_percent"] == 65
        assert saved["config"]["distance_exit_percent"] == 78
        assert saved["config"]["distance_enter_s"] == 1.5
        assert saved["config"]["distance_exit_s"] == 0.7

        status, _, body = http_request(port, "GET", "/api/settings/analyzer")
        assert status == 200
        refreshed = json_body(body)
        assert refreshed["revision"] == 1
        assert refreshed["using_defaults"] is False
        assert refreshed["updated_at"] == saved["updated_at"]
        assert refreshed["config"]["distance_enter_percent"] == 65
        assert refreshed["config"]["distance_exit_percent"] == 78
        assert refreshed["defaults"]["tilt_enter_deg"] == 18
        state_config, state_revision, _ = storage.get_analyzer_config_state()
        assert state_config is not None and state_config.tilt_enter_deg == 24.0
        assert state_revision == 1
        # Saving thresholds never deletes reminder history or snapshots.
        assert storage.stats()["reminders"] == 1

        # One-click "restore defaults" in the page POSTs the supplied defaults.
        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/analyzer",
            body=json.dumps(refreshed["defaults"]),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        restored = json_body(body)
        assert restored["ok"] is True
        assert restored["revision"] == 2
        assert restored["using_defaults"] is True
        assert restored["config"] == refreshed["defaults"]
        assert restored["config"]["tilt_enter_deg"] == 18
        state_config, state_revision, _ = storage.get_analyzer_config_state()
        assert state_config == AnalyzerConfig()
        assert state_revision == 2
        _, _, body = http_request(port, "GET", "/api/settings/analyzer")
        final_state = json_body(body)
        assert final_state["using_defaults"] is True
        assert final_state["config"]["distance_enter_percent"] == 70
        assert final_state["config"]["distance_exit_percent"] == 80
        assert final_state["config"]["distance_enter_s"] == 2
        assert final_state["config"]["distance_exit_s"] == 1


def test_analyzer_settings_post_validation_errors(tmp_path):
    storage, _ = make_storage(tmp_path)
    with running(storage) as port:
        _, _, body = http_request(port, "GET", "/api/settings/analyzer")
        base = json_body(body)["config"]

        def post(payload, *, content_type="application/json"):
            return http_request(
                port,
                "POST",
                "/api/settings/analyzer",
                body=json.dumps(payload),
                headers={"Content-Type": content_type},
            )

        missing = dict(base)
        del missing["tilt_enter_deg"]
        status, _, body = post(missing)
        assert status == 400 and "缺少设置项" in json_body(body)["error"]

        unknown = dict(base, unknown_setting=1)
        status, _, body = post(unknown)
        assert status == 400 and "未知设置项" in json_body(body)["error"]

        wrong_number = dict(base, tilt_enter_deg="20")
        status, _, body = post(wrong_number)
        assert status == 400 and "必须是数字" in json_body(body)["error"]

        bool_for_number = dict(base, tilt_enter_deg=True)
        status, _, body = post(bool_for_number)
        assert status == 400 and "必须是数字" in json_body(body)["error"]

        number_for_bool = dict(base, tilt_use_relative_to_torso=1)
        status, _, body = post(number_for_bool)
        assert status == 400 and "必须是布尔值" in json_body(body)["error"]

        too_large = dict(base, tilt_enter_deg=91)
        status, _, body = post(too_large)
        assert status == 400 and "不能大于" in json_body(body)["error"]

        negative = dict(base, tilt_exit_deg=-1)
        status, _, body = post(negative)
        assert status == 400 and "不能小于" in json_body(body)["error"]

        not_hysteresis = dict(base, tilt_exit_deg=base["tilt_enter_deg"])
        status, _, body = post(not_hysteresis)
        assert status == 400 and "解除角度必须小于触发角度" in json_body(body)["error"]

        side_bad = dict(base, side_yaw_exit_deg=40, side_yaw_enter_deg=30)
        status, _, body = post(side_bad)
        assert status == 400 and "解除角度必须小于触发角度" in json_body(body)["error"]

        distance_not_hysteresis = dict(
            base, distance_enter_percent=80, distance_exit_percent=75
        )
        status, _, body = post(distance_not_hysteresis)
        assert status == 400 and "太近解除距离必须大于触发距离" in json_body(body)["error"]

        legacy_field = dict(base, left_enter_s=4)
        status, _, body = post(legacy_field)
        assert status == 400 and "未知设置项" in json_body(body)["error"]

        nan_payload = dict(base, tilt_enter_s=float("nan"))
        status, _, body = post(nan_payload)
        assert status == 400 and "有限数字" in json_body(body)["error"]

        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/analyzer",
            body=b"{not json",
            headers={"Content-Type": "application/json"},
        )
        assert status == 400 and "JSON 格式无效" in json_body(body)["error"]

        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/analyzer",
            body=b"[]",
            headers={"Content-Type": "application/json"},
        )
        assert status == 400 and "JSON 对象" in json_body(body)["error"]

        status, _, body = post(base, content_type="text/plain")
        assert status == 415 and "application/json" in json_body(body)["error"]

        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/analyzer",
            body=b"",
            headers={"Content-Type": "application/json"},
        )
        assert status == 400 and "请求体不能为空" in json_body(body)["error"]

        # None of the failed requests created or modified a saved setting.
        assert storage.get_analyzer_config_state() == (None, 0, None)


def test_admin_page_and_analyzer_settings_require_auth(tmp_path):
    storage, _ = make_storage(tmp_path)
    auth = WebAuth("RIGHT")
    base_values = None
    with running(storage, auth=auth) as port:
        status, headers, _ = http_request(port, "GET", "/admin")
        assert status == 303 and headers.get("Location") == "/login?next=/admin"
        status, _, body = http_request(port, "GET", "/api/settings/analyzer")
        assert status == 401 and json_body(body)["auth_required"] is True
        status, _, body = http_request(port, "HEAD", "/api/settings/analyzer")
        assert status == 401 and body == b""

        status, _, body = http_request(port, "GET", "/api/summary")
        assert status == 401
        for path in (
            "/api/monitoring",
            "/api/devices",
            "/api/settings/retention",
            "/api/settings/schedule",
            "/api/settings/tv",
            "/api/settings/prompts",
            "/api/faces",
            "/api/faces/enroll",
            "/api/prompts/audio?category=too_close",
        ):
            status, _, body = http_request(port, "GET", path)
            assert status == 401, path
            assert json_body(body)["auth_required"] is True
        for path in (
            "/api/monitoring",
            "/api/devices/switch",
            "/api/settings/retention",
            "/api/settings/schedule",
            "/api/settings/tv",
            "/api/settings/prompts",
            "/api/prompts/record",
            "/api/prompts/delete",
            "/api/data/clear",
            "/api/faces/filter",
            "/api/faces/enroll",
            "/api/faces/delete",
            "/api/faces/clear",
        ):
            status, _, body = http_request(
                port,
                "POST",
                path,
                body=b"{}",
                headers={"Content-Type": "application/json"},
            )
            assert status == 401, path
            assert json_body(body)["auth_required"] is True
        # The admin write endpoint cannot be called without a valid session.
        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/analyzer",
            body=json.dumps({"x": 1}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 401 and json_body(body)["auth_required"] is True
        assert storage.get_analyzer_config_state() == (None, 0, None)

        status, headers, _ = login(port, "RIGHT")
        assert status == 303
        cookie = cookie_from_headers(headers)

        status, _, body = http_request(
            port, "GET", "/admin", headers={"Cookie": cookie}
        )
        assert status == 200 and "<h1>设置</h1>" in body.decode("utf-8")
        status, _, body = http_request(
            port, "GET", "/api/settings/analyzer", headers={"Cookie": cookie}
        )
        assert status == 200
        data = json_body(body)
        assert data["auth_enabled"] is True
        base_values = dict(data["config"], tilt_enter_deg=22, tilt_exit_deg=12)
        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/analyzer",
            body=json.dumps(base_values),
            headers={"Content-Type": "application/json", "Cookie": cookie},
        )
        assert status == 200
        assert json_body(body)["revision"] == 1
        saved, revision, _ = storage.get_analyzer_config_state()
        assert saved is not None and saved.tilt_enter_deg == 22.0
        assert revision == 1

        # A forged/absent cookie cannot write even after another user logged in.
        forged = "posturebuddy_session=bogus"
        status, _, _ = http_request(
            port,
            "POST",
            "/api/settings/analyzer",
            body=json.dumps(base_values),
            headers={"Content-Type": "application/json", "Cookie": forged},
        )
        assert status == 401
        status, _, body = http_request(
            port,
            "HEAD",
            "/api/settings/analyzer",
            headers={"Cookie": cookie},
        )
        assert status == 200 and body == b""

        http_request(port, "GET", "/logout", headers={"Cookie": cookie})
        status, _, _ = http_request(
            port, "GET", "/admin", headers={"Cookie": cookie}
        )
        assert status == 303
        status, _, _ = http_request(
            port, "GET", "/api/settings/analyzer", headers={"Cookie": cookie}
        )
        assert status == 401


def test_webauth_unit_and_access_codes():
    auth = WebAuth("secret")
    assert auth.check_password("secret") is True
    assert auth.check_password("Secret") is False
    assert auth.valid_session(None) is False
    assert auth.valid_session("nope") is False
    token = auth.create_session()
    assert auth.valid_session(token) is True
    auth.revoke(token)
    assert auth.valid_session(token) is False
    auth.revoke(None)

    assert auth.session_ttl_s == 600.0
    # Read-only validation does not slide the inactivity timeout.
    expiry = auth._sessions[token] if token in auth._sessions else None
    token2 = auth.create_session()
    expiry = auth._sessions[token2]
    assert auth.valid_session(token2) is True
    assert auth._sessions[token2] == expiry
    assert auth.touch_session(token2) is True
    assert auth._sessions[token2] >= expiry
    auth.revoke(token2)
    assert auth.touch_session(token2) is False

    expired = WebAuth("secret", session_ttl_s=60.0)
    expired.session_ttl_s = -1.0  # force expiry immediately without sleeping
    token = expired.create_session()
    assert expired.valid_session(token) is False

    idle = WebAuth("secret", session_ttl_s=60.0)
    token = idle.create_session()
    idle._sessions[token] = time.monotonic() - 1.0
    assert idle.valid_session(token) is False
    assert idle.touch_session(token) is False

    limited = WebAuth("secret", max_failures=2)
    assert limited.is_allowed("ip") is True
    limited.record_failure("ip")
    assert limited.is_allowed("ip") is True
    limited.record_failure("ip")
    assert limited.is_allowed("ip") is False
    assert limited.is_allowed("other-ip") is True
    limited.clear_failures("ip")
    assert limited.is_allowed("ip") is True

    try:
        WebAuth("")
    except ValueError:
        pass
    else:
        raise AssertionError("empty password must be rejected")

    code = generate_access_code()
    assert len(code) == 8
    assert set(code) <= set("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")
    assert generate_access_code(4) != "" and len(generate_access_code(4)) >= 6
    assert generate_access_code() != generate_access_code() or len(generate_access_code()) == 8

    assert access_urls("127.0.0.1", 8765) == [("本机地址", "http://127.0.0.1:8765/")]
    local = access_urls("0.0.0.0", 8765)
    assert local[0] == ("本机地址", "http://127.0.0.1:8765/")
    assert any(url.startswith("http://") and url.endswith(":8765/") for _, url in local)


class FakeMonitorRuntime:
    def __init__(self):
        self.paused = False
        self.camera_enabled = True
        self.manual_camera_override = False
        self.tv_on = True
        self.schedule_enabled = False
        self.schedule_active = True
        self.pause_calls: list[bool] = []
        self.camera_calls: list[bool] = []
        self.manual_preview_calls: list[bool] = []
        self.manual_release_calls = 0
        self.manual_touch_calls = 0

    def _auto_allowed(self) -> bool:
        return bool(
            not self.paused
            and self.camera_enabled
            and self.schedule_active
            and self.tv_on
        )

    def set_paused(self, paused: bool) -> bool:
        self.paused = bool(paused)
        self.pause_calls.append(self.paused)
        if not self.paused and self._auto_allowed():
            self.manual_camera_override = False
        return self.paused

    def set_camera_enabled(self, enabled: bool) -> bool:
        enabled = bool(enabled)
        self.camera_enabled = enabled
        self.manual_camera_override = enabled
        self.camera_calls.append(self.camera_enabled)
        return self.camera_enabled

    def set_manual_camera_preview(self, enabled: bool) -> bool:
        enabled = bool(enabled)
        self.manual_preview_calls.append(enabled)
        if not enabled:
            self.manual_camera_override = False
            return False
        self.camera_enabled = True
        if self._auto_allowed():
            self.manual_camera_override = False
            return False
        self.manual_camera_override = True
        return True

    def touch_manual_camera_override(self) -> bool:
        self.manual_touch_calls += 1
        return self.manual_camera_override

    def clear_manual_camera_override(self) -> bool:
        if not self.manual_camera_override:
            return False
        self.manual_camera_override = False
        self.manual_release_calls += 1
        return True

    def monitoring_state(self):
        scheduled_pause = self.schedule_enabled and not self.schedule_active
        auto_capture_allowed = self._auto_allowed()
        camera_active = self.camera_enabled and (
            auto_capture_allowed or self.manual_camera_override
        )
        detection_active = auto_capture_allowed
        return {
            "paused": self.paused,
            "manual_paused": self.paused,
            "detection_enabled": not self.paused,
            "camera_enabled": self.camera_enabled,
            "camera_active": camera_active,
            "manual_camera_override": self.manual_camera_override,
            "manual_camera_enabled": self.manual_camera_override,
            "auto_capture_allowed": auto_capture_allowed,
            "camera_scheduled_off": bool(
                self.camera_enabled
                and not self.paused
                and scheduled_pause
                and not self.manual_camera_override
            ),
            "camera_tv_off": bool(
                self.camera_enabled
                and not self.paused
                and not self.tv_on
                and not self.manual_camera_override
            ),
            "tv_on": self.tv_on,
            "active": detection_active,
            "detection_active": detection_active,
            "schedule_active": self.schedule_active,
            "schedule_enabled": self.schedule_enabled,
            "scheduled_pause": scheduled_pause,
            "effective_paused": not detection_active,
            "schedule": {
                "enabled": self.schedule_enabled,
                "active_now": self.schedule_active,
                "revision": 2,
            },
        }


class FakeBaselineRuntime:
    def __init__(self):
        self.capture_active = False
        self.enroll_active = False
        self.enroll_name = ""
        self.capture_duration = 4.0
        self.enroll_duration = 2.0

    def capture_status(self):
        return {
            "available": True,
            "active": self.capture_active,
            "finished": False,
            "ok": None,
            "error": None,
            "duration_s": self.capture_duration,
            "elapsed_s": 0.0,
            "progress": 0.0,
            "samples": 0,
            "face_samples": 0,
            "started_at": None,
            "finished_at": None,
        }

    def start_capture(self, duration_s=4.0):
        if self.enroll_active:
            raise CaptureInProgressError("正在录入人脸，请等待完成后再采集坐姿基准")
        if self.capture_active:
            raise CaptureInProgressError("已有基准采集正在进行，请等待完成")
        self.capture_active = True
        self.capture_duration = float(duration_s)
        return self.capture_status()

    def face_enroll_status(self):
        return {
            "available": True,
            "active": self.enroll_active,
            "finished": False,
            "ok": None,
            "error": None,
            "duration_s": self.enroll_duration,
            "elapsed_s": 0.0,
            "progress": 0.0,
            "name": self.enroll_name,
            "frames": 0,
            "valid_samples": 0,
            "required_samples": 3,
            "started_at": None,
            "finished_at": None,
        }

    def start_face_enroll(self, name, duration_s=2.0):
        if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
            raise ValueError("录入时长必须是数字")
        if float(duration_s) < 1.0 or float(duration_s) > 5.0:
            raise ValueError("录入时长需在 1 到 5 秒之间")
        if self.capture_active:
            raise FaceEnrollInProgressError("正在进行坐姿基准采集，请等待完成后再录入人脸")
        if self.enroll_active:
            raise FaceEnrollInProgressError("已有人脸录入正在进行，请等待完成")
        self.enroll_active = True
        self.enroll_name = name
        self.enroll_duration = float(duration_s)
        return self.face_enroll_status()


def test_monitoring_api_switch_and_schedule_fields(tmp_path):
    storage, _ = make_storage(tmp_path)
    # Without a runtime the switch is unavailable and writes return 503.
    with running(storage) as port:
        status, _, body = http_request(port, "GET", "/api/monitoring")
        assert status == 200
        data = json_body(body)
        assert data["available"] is False
        assert data["camera_enabled"] is None
        assert data["schedule"]["enabled"] is False
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"paused": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 503 and "error" in json_body(body)

    runtime = FakeMonitorRuntime()
    with running(storage, monitor_runtime=runtime) as port:
        status, _, body = http_request(port, "GET", "/api/monitoring")
        assert status == 200
        data = json_body(body)
        assert data["available"] is True
        assert data["paused"] is False and data["manual_paused"] is False
        assert data["camera_enabled"] is True
        assert data["detection_active"] is True and data["schedule_active"] is True
        assert data["scheduled_pause"] is False and data["effective_paused"] is False
        assert data["schedule"]["revision"] == 2

        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"paused": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["ok"] is True and data["paused"] is True and data["active"] is False
        assert "监测已暂停" in data["message"]
        assert runtime.pause_calls == [True]

        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"paused": False}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["paused"] is False and data["detection_active"] is True
        assert "监测已开启" in data["message"]
        assert runtime.pause_calls == [True, False]

        # When the schedule holds monitoring outside configured hours, the
        # switch may still be enabled manually but detection stays off.
        runtime.schedule_enabled = True
        runtime.schedule_active = False
        status, _, body = http_request(port, "GET", "/api/monitoring")
        data = json_body(body)
        assert data["manual_paused"] is False
        assert data["schedule_enabled"] is True
        assert data["schedule_active"] is False
        assert data["scheduled_pause"] is True
        assert data["effective_paused"] is True
        assert data["detection_active"] is False and data["active"] is False
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"paused": False}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["paused"] is False and data["scheduled_pause"] is True
        assert "不在自动检测时段" in data["message"]
        assert data["schedule_active"] is False

        for payload in ({}, {"paused": "true"}, {"paused": True, "x": 1}, []):
            status, _, body = http_request(
                port,
                "POST",
                "/api/monitoring",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, payload


def test_detection_and_manual_camera_switches_are_independent(tmp_path):
    storage, _ = make_storage(tmp_path)
    runtime = FakeMonitorRuntime()
    with running(storage, monitor_runtime=runtime) as port:
        # Detection switch off: never detects, camera defaults off.
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"detection_enabled": False}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["paused"] is True and data["detection_enabled"] is False
        assert data["detection_active"] is False
        assert data["camera_active"] is False
        assert data["manual_camera_enabled"] is False
        assert "监测已暂停" in data["message"]
        assert runtime.pause_calls == [True]

        # Camera switch only provides manual preview while detection is off.
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"manual_camera": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["paused"] is True and data["detection_enabled"] is False
        assert data["detection_active"] is False and data["active"] is False
        assert data["manual_camera_override"] is True
        assert data["manual_camera_enabled"] is True
        assert data["camera_active"] is True
        assert "手动开启" in data["message"] and "检测已关闭" in data["message"]
        assert runtime.manual_preview_calls == [True]

        # Enabling detection while automatic conditions are met takes over the
        # camera and clears the manual preview lease.
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"detection_enabled": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["paused"] is False and data["detection_enabled"] is True
        assert data["detection_active"] is True and data["camera_active"] is True
        assert data["manual_camera_override"] is False
        assert runtime.manual_camera_override is False
        assert runtime.pause_calls == [True, False]

        # Turning detection off does not clear a manually opened camera.
        http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"paused": True}),
            headers={"Content-Type": "application/json"},
        )
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"manual_camera": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["paused"] is True and data["camera_active"] is True
        assert data["manual_camera_override"] is True

        # Explicitly closing the camera stops preview even though detection is
        # already off.
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"manual_camera": False}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["camera_active"] is False
        assert data["manual_camera_override"] is False
        assert "摄像头已关闭" in data["message"]
        assert runtime.manual_preview_calls == [True, True, False]

        # Invalid/conflicting payloads are rejected.
        for payload in (
            {"paused": True, "detection_enabled": False},
            {"camera_enabled": True, "manual_camera": True},
            {"manual_camera": "yes"},
            {"detection_enabled": 1},
        ):
            status, _, body = http_request(
                port,
                "POST",
                "/api/monitoring",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, payload


def test_manual_camera_preview_outside_schedule_and_session_release(tmp_path):
    storage, _ = make_storage(tmp_path)
    runtime = FakeMonitorRuntime()
    runtime.schedule_enabled = True
    runtime.schedule_active = False
    auth = WebAuth("TEST-CODE-1234")
    with running(storage, auth=auth, monitor_runtime=runtime) as port:
        status, headers, _ = login(port, "TEST-CODE-1234")
        assert status == 303
        cookie = cookie_from_headers(headers)

        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"manual_camera": True}),
            headers={"Content-Type": "application/json", "Cookie": cookie},
        )
        assert status == 200
        data = json_body(body)
        assert data["manual_camera_override"] is True
        assert data["camera_active"] is True
        assert data["detection_active"] is False
        assert data["camera_scheduled_off"] is False
        assert "手动开启" in data["message"]
        assert "不在自动检测时段" in data["message"]

        status, _, body = http_request(
            port,
            "GET",
            "/api/live.mjpg",
            headers={"Cookie": cookie},
        )
        # Camera lease is open; without a frame hub this is 503 due frame
        # availability rather than a closed-camera rejection.
        assert status == 503
        assert "不在自动检测时段" not in json_body(body)["error"]

        status, _, body = http_request(
            port,
            "POST",
            "/api/session/leave",
            body=b"",
            headers={"Cookie": cookie},
        )
        assert status == 200 and json_body(body)["ok"] is True
        assert runtime.manual_camera_override is False
        assert runtime.manual_release_calls == 1

        status, _, body = http_request(
            port,
            "GET",
            "/api/monitoring",
            headers={"Cookie": cookie},
        )
        data = json_body(body)
        assert data["manual_camera_override"] is False
        assert data["camera_active"] is False
        assert data["camera_scheduled_off"] is True


def test_camera_switch_api_and_capture_conflicts(tmp_path):
    storage, _ = make_storage(tmp_path)
    runtime = FakeMonitorRuntime()
    baseline = FakeBaselineRuntime()
    hub = FrameHub()
    faces_file = tmp_path / "faces.json"
    with running(
        storage,
        monitor_runtime=runtime,
        baseline_runtime=baseline,
        frames=hub,
        faces_file=faces_file,
    ) as port:
        status, _, body = http_request(port, "GET", "/api/monitoring")
        assert status == 200
        data = json_body(body)
        assert data["camera_enabled"] is True
        assert data["detection_active"] is True

        # None of these invalid requests may change the camera state.
        for payload in (
            {},
            {"camera_enabled": "false"},
            {"camera_enabled": 0},
            {"camera_enabled": False, "x": 1},
        ):
            status, _, body = http_request(
                port,
                "POST",
                "/api/monitoring",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, payload
        assert runtime.camera_calls == []

        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"camera_enabled": False}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["ok"] is True and data["camera_enabled"] is False
        assert data["manual_paused"] is False and data["paused"] is False
        assert data["detection_active"] is False and data["active"] is False
        assert data["effective_paused"] is True
        assert "摄像头已关闭" in data["message"]
        assert runtime.camera_calls == [False]

        # Preview endpoint clearly reports camera off while no frames arrive.
        status, _, body = http_request(port, "GET", "/api/live.mjpg")
        assert status == 503 and "摄像头已关闭" in json_body(body)["error"]

        # While camera is off, capture/enrollment are rejected with 409.
        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/baseline/capture",
            body=json.dumps({}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 409 and "摄像头已关闭" in json_body(body)["error"]
        status, _, body = http_request(
            port,
            "POST",
            "/api/faces/enroll",
            body=json.dumps({"name": "宝贝"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 409 and "摄像头已关闭" in json_body(body)["error"]

        # Manual pause and camera state are independent; enabling monitoring
        # while the camera is off does not resume detection.
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"paused": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200 and json_body(body)["paused"] is True
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"paused": False}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["paused"] is False and data["camera_enabled"] is False
        assert data["detection_active"] is False
        assert "摄像头当前关闭" in data["message"]

        # Turn camera back on: enabled but still paused -> no detection yet.
        runtime.paused = True
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"camera_enabled": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["camera_enabled"] is True and data["manual_paused"] is True
        assert data["detection_active"] is False
        assert "手动暂停" in data["message"]
        runtime.paused = False
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"camera_enabled": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["camera_enabled"] is True and data["detection_active"] is True
        assert "已恢复实时画面" in data["message"]
        assert runtime.camera_calls == [False, True, True]

        # Active baseline capture or face enrollment blocks camera switches.
        baseline.capture_active = True
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"camera_enabled": False}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 409 and "正在采集坐姿基准" in json_body(body)["error"]
        baseline.capture_active = False
        baseline.enroll_active = True
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"camera_enabled": False}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 409 and "正在录入人脸" in json_body(body)["error"]
        assert runtime.camera_calls == [False, True, True]


def test_camera_auto_off_gating_and_manual_override_fields(tmp_path):
    storage, _ = make_storage(tmp_path)
    runtime = FakeMonitorRuntime()
    runtime.tv_on = False
    baseline = FakeBaselineRuntime()
    hub = FrameHub()
    faces_file = tmp_path / "faces.json"
    with running(
        storage,
        monitor_runtime=runtime,
        baseline_runtime=baseline,
        frames=hub,
        faces_file=faces_file,
    ) as port:
        status, _, body = http_request(port, "GET", "/api/monitoring")
        assert status == 200
        data = json_body(body)
        assert data["camera_enabled"] is True
        assert data["camera_active"] is False
        assert data["camera_tv_off"] is True
        assert data["manual_camera_override"] is False
        assert data["tv_on"] is False
        assert data["detection_active"] is False
        assert data["effective_paused"] is True
        assert data["auto_capture_allowed"] is False

        status, _, body = http_request(port, "GET", "/api/live.mjpg")
        assert status == 503 and "电视未开启" in json_body(body)["error"]
        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/baseline/capture",
            body=json.dumps({}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 409 and "电视未开启" in json_body(body)["error"]
        status, _, body = http_request(
            port,
            "POST",
            "/api/faces/enroll",
            body=json.dumps({"name": "宝贝"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 409 and "电视未开启" in json_body(body)["error"]

        # Manual camera open while TV is off enables preview only.
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"camera_enabled": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["manual_camera_override"] is True
        assert data["camera_active"] is True
        assert data["detection_active"] is False
        assert "手动开启" in data["message"]
        assert "电视未开启" in data["message"]

        # Outside the schedule, automatic camera closes again once the manual
        # override is released.
        runtime.manual_camera_override = False
        runtime.camera_enabled = True
        runtime.tv_on = True
        runtime.schedule_enabled = True
        runtime.schedule_active = False
        status, _, body = http_request(port, "GET", "/api/monitoring")
        data = json_body(body)
        assert data["camera_active"] is False
        assert data["camera_scheduled_off"] is True
        assert data["camera_tv_off"] is False
        assert data["detection_active"] is False
        status, _, body = http_request(port, "GET", "/api/live.mjpg")
        assert status == 503 and "不在自动检测时段" in json_body(body)["error"]
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"camera_enabled": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["manual_camera_override"] is True
        assert data["camera_active"] is True
        assert data["detection_active"] is False
        assert "手动开启" in data["message"]
        assert "不在自动检测时段" in data["message"]


def test_manual_camera_release_activity_and_logout_session(tmp_path):
    storage, _ = make_storage(tmp_path)
    runtime = FakeMonitorRuntime()
    auth = WebAuth("TEST-CODE-1234")
    with running(storage, auth=auth, monitor_runtime=runtime) as port:
        # Session helper endpoints require auth.
        for path in ("/api/session/activity", "/api/session/leave"):
            status, _, _ = http_request(port, "POST", path, body=b"")
            assert status == 401, path

        status, headers, _ = login(port, "TEST-CODE-1234")
        assert status == 303
        cookie = cookie_from_headers(headers)

        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"camera_enabled": True}),
            headers={"Content-Type": "application/json", "Cookie": cookie},
        )
        assert status == 200
        assert json_body(body)["manual_camera_override"] is True
        assert runtime.manual_camera_override is True

        # Explicit user activity extends the session/camera lease and refreshes
        # the cookie without requiring any automatic poll to do so.
        status, headers, body = http_request(
            port,
            "POST",
            "/api/session/activity",
            body=json.dumps({}),
            headers={"Content-Type": "application/json", "Cookie": cookie},
        )
        assert status == 200 and json_body(body)["ok"] is True
        assert runtime.manual_touch_calls == 1
        assert runtime.manual_camera_override is True
        assert "Max-Age=" in headers.get("Set-Cookie", "")
        # A fresh Set-Cookie has the same session token value.
        assert cookie_from_headers(headers) == cookie

        # Leaving the admin page releases the manual camera but keeps login.
        status, _, body = http_request(
            port,
            "POST",
            "/api/session/leave",
            body=b"",
            headers={"Cookie": cookie},
        )
        assert status == 200 and json_body(body)["ok"] is True
        assert runtime.manual_release_calls == 1
        assert runtime.manual_camera_override is False
        status, _, _ = http_request(
            port, "GET", "/api/monitoring", headers={"Cookie": cookie}
        )
        assert status == 200

        # Re-open manually, then logout releases it and revokes the session.
        http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"camera_enabled": True}),
            headers={"Content-Type": "application/json", "Cookie": cookie},
        )
        assert runtime.manual_camera_override is True
        status, headers, _ = http_request(
            port, "GET", "/logout", headers={"Cookie": cookie}
        )
        assert status == 303 and headers.get("Location") == "/login"
        assert runtime.manual_release_calls == 2
        assert runtime.manual_camera_override is False
        status, _, _ = http_request(
            port, "GET", "/api/monitoring", headers={"Cookie": cookie}
        )
        assert status == 401


def test_master_monitoring_switch_combined_camera_and_pause_request(tmp_path):
    storage, _ = make_storage(tmp_path)
    runtime = FakeMonitorRuntime()
    with running(storage, monitor_runtime=runtime) as port:
        # The UI sends both fields together from its single master switch.
        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"paused": True, "camera_enabled": False}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["paused"] is True and data["camera_enabled"] is False
        assert data["detection_active"] is False
        assert "监测已关闭" in data["message"]
        assert runtime.pause_calls == [True]
        assert runtime.camera_calls == [False]

        status, _, body = http_request(
            port,
            "POST",
            "/api/monitoring",
            body=json.dumps({"paused": False, "camera_enabled": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["paused"] is False and data["camera_enabled"] is True
        assert data["detection_active"] is True
        assert "监测已开启" in data["message"]
        assert runtime.pause_calls == [True, False]
        assert runtime.camera_calls == [False, True]


def test_retention_settings_api_and_immediate_cleanup(tmp_path):
    storage, _ = make_storage(tmp_path)
    now = datetime.now().astimezone()
    old_id = storage.add_reminder(
        Reminder(timestamp=1.0, event=Event.TOO_CLOSE, text="old", attempt=1),
        b"old-jpeg",
        created_at=now - timedelta(days=20),
    )
    old_row = storage.get_reminder(old_id)
    assert old_row is not None and old_row["snapshot_path"]
    old_file = storage.snapshots_dir / old_row["snapshot_path"]
    assert old_file.is_file()
    with running(storage) as port:
        status, _, body = http_request(port, "GET", "/api/settings/retention")
        assert status == 200
        data = json_body(body)
        assert data["config"] == {
            "history_retention_days": 30,
            "max_reminder_records": 2000,
        }
        assert data["defaults"] == data["config"]
        assert data["using_defaults"] is True and data["revision"] == 0
        assert data["record_count"] == 2 and data["fallback_days"] == 30
        assert len(data["fields"]) == 2
        assert {item["name"] for item in data["fields"]} == {
            "history_retention_days",
            "max_reminder_records",
        }

        for payload in (
            {"history_retention_days": 0, "max_reminder_records": 2000},
            {"history_retention_days": 366, "max_reminder_records": 2000},
            {"history_retention_days": 30, "max_reminder_records": 99},
            {"history_retention_days": 30, "max_reminder_records": 2001.5},
            {"history_retention_days": 30},
            {"history_retention_days": 30, "max_reminder_records": 2000, "x": 1},
        ):
            status, _, body = http_request(
                port,
                "POST",
                "/api/settings/retention",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, payload

        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/retention",
            body=json.dumps(
                {"history_retention_days": 10, "max_reminder_records": 100}
            ),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["ok"] is True and data["using_defaults"] is False
        assert data["revision"] == 1
        assert data["config"] == {
            "history_retention_days": 10,
            "max_reminder_records": 100,
        }
        assert data["applied"]["removed_records"] == 1
        assert data["applied"]["removed_snapshots"] == 1
        assert data["record_count"] == 1
        assert "本次清理 1 条记录、1 张截图" in data["message"]
        assert storage.get_reminder(old_id) is None
        assert not old_file.exists()
        assert storage.stats()["reminders"] == 1

        status, _, body = http_request(port, "GET", "/api/settings/retention")
        refreshed = json_body(body)
        assert refreshed["revision"] == 1 and refreshed["using_defaults"] is False
        assert refreshed["record_count"] == 1
        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/retention",
            body=json.dumps(refreshed["defaults"]),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        restored = json_body(body)
        assert restored["using_defaults"] is True and restored["revision"] == 2
        assert restored["config"]["history_retention_days"] == 30
        assert restored["config"]["max_reminder_records"] == 2000


def test_schedule_settings_api_roundtrip_and_validation(tmp_path):
    storage, _ = make_storage(tmp_path)
    with running(storage) as port:
        status, _, body = http_request(port, "GET", "/api/settings/schedule")
        assert status == 200
        data = json_body(body)
        assert data["config"]["enabled"] is False
        assert data["config"]["periods"] == [
            {
                "start": "08:00",
                "end": "21:00",
                "days": [1, 2, 3, 4, 5, 6, 7],
                "enabled": True,
            }
        ]
        assert data["defaults"] == data["config"]
        assert data["max_periods"] == 12
        assert len(data["weekday_labels"]) == 7
        assert data["active_now"] is True and data["using_defaults"] is True

        valid = {
            "enabled": True,
            "periods": [
                {
                    "start": "22:00",
                    "end": "06:30",
                    "days": [1, 2, 3, 4, 5],
                    "enabled": True,
                },
                {
                    "start": "09:00",
                    "end": "11:00",
                    "days": [6, 7],
                    "enabled": False,
                },
            ],
        }
        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/schedule",
            body=json.dumps(valid),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        saved = json_body(body)
        assert saved["ok"] is True and saved["revision"] == 1
        assert saved["config"] == valid and saved["using_defaults"] is False
        assert isinstance(saved["active_now"], bool)
        assert "自动检测时段已保存" in saved["message"]
        assert "1 个时段开启" in saved["message"]
        assert storage.get_schedule_config().enabled is True
        assert storage.get_schedule_config().periods[1].enabled is False

        status, _, body = http_request(port, "GET", "/api/settings/schedule")
        assert status == 200 and json_body(body)["config"] == valid

        invalid_payloads = (
            {"enabled": True, "periods": []},
            {"enabled": False, "periods": [{"start": "08:00", "end": "08:00", "days": [1]}]},
            {"enabled": False, "periods": [{"start": "08:00", "end": "09:00", "days": []}]},
            {"enabled": False, "periods": [{"start": "08:00", "end": "09:00", "days": [1, 1]}]},
            {"enabled": False, "periods": [{"start": "8:00", "end": "09:00", "days": [1]}]},
            {"enabled": False, "periods": [{"start": "08:00", "end": "09:00", "days": [0]}]},
            {"enabled": False, "periods": [{"start": "08:00", "end": "09:00", "days": [1]}] * 13},
            {"enabled": True, "periods": [{"start": "08:00", "end": "09:00", "days": [1], "enabled": False}]},
            {"enabled": False, "periods": [{"start": "08:00", "end": "09:00", "days": [1], "enabled": "yes"}]},
            {"enabled": True, "x": 1, "periods": []},
        )
        for payload in invalid_payloads:
            status, _, body = http_request(
                port,
                "POST",
                "/api/settings/schedule",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, payload
        assert storage.get_schedule_config() == ScheduleConfig(
            enabled=True,
            periods=(
                # Verify failed requests never overwrite the valid saved config.
                storage.get_schedule_config().periods[0],
                storage.get_schedule_config().periods[1],
            ),
        )

        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/schedule",
            body=json.dumps(saved["defaults"]),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        restored = json_body(body)
        assert restored["using_defaults"] is True and restored["revision"] == 2
        assert restored["config"]["enabled"] is False
        assert restored["config"]["periods"][0]["enabled"] is True


def test_faces_api_enroll_filter_library_and_mutual_exclusion(tmp_path):
    storage, _ = make_storage(tmp_path)
    faces_file = tmp_path / "faces.json"
    runtime = FakeBaselineRuntime()
    monitor = FakeMonitorRuntime()
    with running(
        storage,
        faces_file=faces_file,
        baseline_runtime=runtime,
        monitor_runtime=monitor,
    ) as port:
        status, _, body = http_request(port, "GET", "/api/faces")
        assert status == 200
        data = json_body(body)
        assert data["faces"]["count"] == 0
        assert data["faces"]["filter_enabled"] is False
        assert data["faces"]["load_error"] is None
        assert data["enroll_available"] is True
        assert data["enroll"]["available"] is True
        assert data["capture"]["active"] is False
        assert len(data["faces"]["people"]) == 0
        assert "embedding" not in json.dumps(data)

        status, _, body = http_request(
            port,
            "POST",
            "/api/faces/filter",
            body=json.dumps({"enabled": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 400 and "请先录入至少一个孩子的人脸" in json_body(body)["error"]

        for payload in (
            {},
            {"name": "   "},
            {"name": "宝贝", "duration_s": 99},
            {"name": "宝贝", "extra": 1},
        ):
            status, _, body = http_request(
                port,
                "POST",
                "/api/faces/enroll",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, payload

        status, _, body = http_request(
            port,
            "POST",
            "/api/faces/enroll",
            body=json.dumps({"name": " 宝贝 "}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["ok"] is True and data["enroll"]["active"] is True
        assert data["enroll"]["name"] == "宝贝"
        assert data["enroll"]["duration_s"] == 2.0
        assert "已开始录入" in data["message"]

        # While enrollment is active, conflicting camera captures and the
        # monitoring switch are rejected with 409.
        conflict_posts = (
            ("/api/monitoring", {"paused": True}),
            ("/api/monitoring", {"paused": False}),
            ("/api/monitoring", {"camera_enabled": False}),
            ("/api/monitoring", {"camera_enabled": True}),
            ("/api/faces/filter", {"enabled": False}),
            ("/api/faces/delete", {"name": "宝贝"}),
            ("/api/faces/clear", {}),
            ("/api/settings/baseline/capture", {}),
        )
        for path, payload in conflict_posts:
            status, _, body = http_request(
                port,
                "POST",
                path,
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 409, (path, payload, body)
            assert "error" in json_body(body)
        status, _, body = http_request(
            port,
            "POST",
            "/api/faces/enroll",
            body=json.dumps({"name": "另一个"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 409
        assert monitor.pause_calls == []

        status, _, body = http_request(port, "GET", "/api/faces/enroll")
        assert status == 200
        assert json_body(body)["enroll"]["active"] is True

        # Simulate a finished enrollment storing a template.
        runtime.enroll_active = False
        FaceLibrary(faces_file).enroll("宝贝", [1.0, 0.0])
        status, _, body = http_request(port, "GET", "/api/faces")
        data = json_body(body)
        assert data["faces"]["count"] == 1
        assert data["faces"]["filter_enabled"] is True
        assert data["faces"]["people"][0]["name"] == "宝贝"
        assert "embedding" not in json.dumps(data)

        status, _, body = http_request(
            port,
            "POST",
            "/api/faces/filter",
            body=json.dumps({"enabled": False}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["faces"]["filter_enabled"] is False
        assert "已关闭" in data["message"]
        status, _, body = http_request(
            port,
            "POST",
            "/api/faces/filter",
            body=json.dumps({"enabled": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        assert json_body(body)["faces"]["filter_enabled"] is True

        status, _, body = http_request(
            port,
            "POST",
            "/api/faces/delete",
            body=json.dumps({"name": "宝贝"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["faces"]["count"] == 0
        assert data["faces"]["filter_enabled"] is False
        assert "自动关闭" in data["message"]
        status, _, body = http_request(
            port,
            "POST",
            "/api/faces/delete",
            body=json.dumps({"name": "宝贝"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 404
        status, _, body = http_request(
            port,
            "POST",
            "/api/faces/filter",
            body=json.dumps({"enabled": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 400
        status, _, body = http_request(
            port,
            "POST",
            "/api/faces/clear",
            body=json.dumps({}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200 and json_body(body)["ok"] is True

        # During baseline capture, starting face enrollment and toggling the
        # monitoring switch are also rejected with 409.
        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/baseline/capture",
            body=json.dumps({"duration_s": 4}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200 and json_body(body)["capture"]["active"] is True
        for path, payload in (
            ("/api/monitoring", {"paused": True}),
            ("/api/monitoring", {"camera_enabled": False}),
            ("/api/faces/enroll", {"name": "宝贝"}),
        ):
            status, _, body = http_request(
                port,
                "POST",
                path,
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 409, (path, body)
        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/baseline/capture",
            body=json.dumps({}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 409


def test_prompt_settings_record_select_delete_and_audio_route(tmp_path):
    storage, _ = make_storage(tmp_path)
    prompts_dir = tmp_path / "prompts"
    with running(storage, prompts_dir=prompts_dir) as port:
        status, _, body = http_request(port, "GET", "/api/settings/prompts")
        assert status == 200
        data = json_body(body)
        assert data["config"] == {"too_close": "default", "posture": "default"}
        assert data["defaults"] == data["config"]
        assert data["using_defaults"] is True and data["revision"] == 0
        assert [item["id"] for item in data["categories"]] == ["too_close", "posture"]
        for item in data["categories"]:
            assert item["custom_available"] is False
            assert item["custom"] is None
            assert item["default_phrases"]
            assert item["effective_mode"] == "default"

        # Selecting custom before recording anything is rejected.
        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/prompts",
            body=json.dumps({"too_close": "custom", "posture": "default"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 400 and "请先录入" in json_body(body)["error"]

        raw_webm = b"\x1a\x45\xdf\xa3fake-browser-webm-audio"
        status, _, body = http_request(
            port,
            "POST",
            "/api/prompts/record",
            body=json.dumps(
                {
                    "category": "too_close",
                    "mime_type": "audio/webm;codecs=opus",
                    "audio_base64": base64.b64encode(raw_webm).decode("ascii"),
                }
            ),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        saved = json_body(body)
        assert saved["ok"] is True and saved["category"] == "too_close"
        assert saved["config"] == {"too_close": "custom", "posture": "default"}
        assert saved["revision"] == 1
        too_close = next(item for item in saved["categories"] if item["id"] == "too_close")
        assert too_close["custom_available"] is True
        assert too_close["custom"]["mime_type"] == "audio/webm"
        assert too_close["custom"]["extension"] == "webm"
        assert too_close["custom"]["size_bytes"] == len(raw_webm)
        audio_url = too_close["custom"]["audio_url"]
        assert audio_url.startswith("/api/prompts/audio?category=too_close")
        clip_path = prompts_dir / "too_close.webm"
        assert clip_path.read_bytes() == raw_webm
        assert clip_path.stat().st_mode & 0o777 == 0o600

        status, headers, body = http_request(port, "GET", audio_url)
        assert status == 200
        assert headers.get("Content-Type") == "audio/webm"
        assert body == raw_webm
        assert headers.get("Cache-Control") == "no-store"
        status, headers, body = http_request(port, "HEAD", audio_url)
        assert status == 200 and body == b""
        status, _, body = http_request(
            port, "GET", "/api/prompts/audio?category=posture"
        )
        assert status == 404
        status, _, body = http_request(
            port, "GET", "/api/prompts/audio?category=nope"
        )
        assert status == 400

        # Selecting default keeps the recording available for later reuse.
        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/prompts",
            body=json.dumps({"too_close": "default", "posture": "default"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["config"] == {"too_close": "default", "posture": "default"}
        too_close = next(item for item in data["categories"] if item["id"] == "too_close")
        assert too_close["custom_available"] is True and too_close["mode"] == "default"
        assert too_close["effective_mode"] == "default"

        status, _, body = http_request(
            port,
            "POST",
            "/api/prompts/delete",
            body=json.dumps({"category": "too_close"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        deleted = json_body(body)
        assert deleted["config"] == {"too_close": "default", "posture": "default"}
        assert next(
            item for item in deleted["categories"] if item["id"] == "too_close"
        )["custom_available"] is False
        assert not clip_path.exists()
        status, _, body = http_request(
            port, "GET", "/api/prompts/audio?category=too_close"
        )
        assert status == 404

        invalid_uploads = (
            {"category": "nope", "mime_type": "audio/webm", "audio_base64": "AAAA"},
            {"category": "posture", "mime_type": "text/html", "audio_base64": "AAAA"},
            {"category": "posture", "mime_type": "audio/webm", "audio_base64": "not base64"},
            {"category": "posture", "mime_type": "audio/webm", "audio_base64": ""},
            {
                "category": "posture",
                "mime_type": "audio/webm",
                "audio_base64": base64.b64encode(b"<html>bad</html>").decode("ascii"),
            },
            {
                "category": "posture",
                "mime_type": "audio/webm",
                "audio_base64": base64.b64encode(raw_webm).decode("ascii"),
                "extra": 1,
            },
        )
        for payload in invalid_uploads:
            status, _, body = http_request(
                port,
                "POST",
                "/api/prompts/record",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, payload

        # Invalid settings payloads never overwrite valid selections.
        for payload in (
            {"too_close": "default"},
            {"too_close": "loud", "posture": "default"},
            {"too_close": "default", "posture": "default", "x": 1},
        ):
            status, _, body = http_request(
                port,
                "POST",
                "/api/settings/prompts",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, payload
        assert storage.get_prompt_config() == PromptConfig()


def test_summary_and_reminders_date_range_filters(tmp_path):
    storage, _ = make_storage(tmp_path)
    when = datetime.now().astimezone()
    target_day = (when - timedelta(days=2)).date()
    storage.add_reminder(
        Reminder(timestamp=3.0, event=Event.SIDE_VIEW, text="范围测试", attempt=1),
        b"\xff\xd8range\xff\xd9",
        created_at=when - timedelta(days=2),
    )
    start = (when - timedelta(days=3)).date().isoformat()
    end = (when - timedelta(days=1)).date().isoformat()
    with running(storage) as port:
        status, _, body = http_request(
            port, "GET", f"/api/summary?start_date={start}&end_date={end}"
        )
        assert status == 200
        summary = json_body(body)["summary"]
        assert summary["range"]["start_date"] == start
        assert summary["range"]["end_date"] == end
        assert summary["range"]["days"] == 3
        assert summary["range"]["total"] == 1
        assert summary["range"]["counts"]["side_view"] == 1
        assert len(summary["trend"]) == 3
        assert summary["trend"][0]["date"] == start
        assert summary["trend"][-1]["date"] == end

        # Query aliases and open-ended ranges work for the reminders list.
        for query in (
            f"start_date={start}&end_date={end}",
            f"start={start}&end={end}",
            f"start_date={start}",
            f"end_date={end}",
        ):
            status, _, body = http_request(
                port, "GET", f"/api/reminders?limit=50&{query}"
            )
            assert status == 200, query
            items = json_body(body)["items"]
            assert any(item["message"] == "范围测试" for item in items), query
        status, _, body = http_request(
            port,
            "GET",
            f"/api/reminders?start_date={start}&end_date={end}&event=side_view",
        )
        assert status == 200
        items = json_body(body)["items"]
        assert len(items) == 1 and items[0]["local_date"] == target_day.isoformat()

        for path in (
            f"/api/summary?start_date={start}",
            f"/api/summary?end_date={end}",
            "/api/summary?start_date=2026-1-1&end_date=2026-12-26",
            "/api/summary?start_date=2026-12-27&end_date=2026-12-26",
            "/api/summary?start_date=2025-01-01&end_date=2026-12-26",
            f"/api/reminders?start_date={start}&end_date=bad",
            f"/api/reminders?start_date={end}&end_date={start}",
            f"/api/reminders?date={target_day.isoformat()}&start_date={start}&end_date={end}",
        ):
            status, _, body = http_request(port, "GET", path)
            assert status == 400, path
            assert "error" in json_body(body)


def test_tv_settings_api_roundtrip_and_validation(tmp_path):
    storage, _ = make_storage(tmp_path)
    with running(storage) as port:
        status, _, body = http_request(port, "GET", "/api/settings/tv")
        assert status == 200
        data = json_body(body)
        assert data["config"] == {
            "method": "always_on",
            "ip_address": "192.168.0.111",
        }
        assert data["defaults"] == {
            "method": "always_on",
            "ip_address": "192.168.0.111",
        }
        assert {item["value"] for item in data["methods"]} == {
            "always_on",
            "always_off",
            "ip",
        }
        assert data["check_interval_minutes"] == 5
        assert data["using_defaults"] is True

        for payload in (
            {"method": "bad", "ip_address": "192.168.0.111"},
            {"method": "ip", "ip_address": "not-an-ip"},
            {"method": "ip", "ip_address": ""},
            {"method": "ip", "ip_address": "192.168.0.111", "extra": 1},
        ):
            status, _, body = http_request(
                port,
                "POST",
                "/api/settings/tv",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, payload
            assert "error" in json_body(body)

        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/tv",
            body=json.dumps({"method": "ip", "ip_address": "192.168.0.111"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        saved = json_body(body)
        assert saved["ok"] is True
        assert saved["config"] == {
            "method": "ip",
            "ip_address": "192.168.0.111",
        }
        assert saved["revision"] == 1
        assert saved["using_defaults"] is False
        assert "192.168.0.111" in saved["message"]
        assert storage.get_tv_config().method == "ip"

        status, _, body = http_request(port, "GET", "/api/settings/tv")
        assert status == 200
        assert json_body(body)["config"]["method"] == "ip"

        status, _, body = http_request(
            port,
            "POST",
            "/api/settings/tv",
            body=json.dumps({"method": "always_off"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        saved_off = json_body(body)
        assert saved_off["config"] == {
            "method": "always_off",
            "ip_address": "192.168.0.111",
        }
        assert saved_off["revision"] == 2


def test_clear_all_data_api_wipes_history_settings_faces_prompts_and_cache(tmp_path):
    storage, row = make_storage(tmp_path)
    when = datetime.now().astimezone()
    storage.add_reminder(
        Reminder(timestamp=2.0, event=Event.HEAD_TILT, text="第二条", attempt=1),
        b"second-jpeg",
        created_at=when,
    )
    storage.save_analyzer_config(
        AnalyzerConfig(tilt_enter_deg=24.0, tilt_exit_deg=13.0)
    )
    storage.save_retention_config(
        RetentionConfig(history_retention_days=10, max_reminder_records=500)
    )
    storage.save_schedule_config(
        ScheduleConfig(
            enabled=True,
            periods=(SchedulePeriod("22:00", "06:00", (1,)),),
        )
    )
    storage.save_tv_config(TvDetectionConfig(method="ip", ip_address="192.168.0.111"))
    storage.save_prompt_config(PromptConfig(too_close="custom", posture="default"))

    faces_file = tmp_path / "faces.json"
    FaceLibrary(faces_file).enroll("宝贝", [1.0, 0.0])
    prompts_dir = tmp_path / "prompts"
    PromptLibrary(prompts_dir).save_audio(
        "too_close", b"\x1a\x45\xdf\xa3fake-audio", "audio/webm"
    )
    calibration_path = tmp_path / "calibration.json"
    Calibration(face_width_ratio=0.2, samples=5, created_at=1.0).save(
        calibration_path
    )
    assert calibration_path.is_file()
    snapshot_path = row["snapshot_path"]
    assert (storage.snapshots_dir / snapshot_path).is_file()

    runtime = FakeMonitorRuntime()
    runtime.camera_enabled = False
    runtime.schedule_enabled = True
    runtime.schedule_active = False
    baseline = FakeBaselineRuntime()
    with running(
        storage,
        monitor_runtime=runtime,
        baseline_runtime=baseline,
        faces_file=faces_file,
        prompts_dir=prompts_dir,
        calibration_path=calibration_path,
    ) as port:
        for payload in (
            {},
            {"confirm": True},
            {"confirm": "clear"},
            {"confirm": "CLEAR_ALL_DATA", "extra": 1},
        ):
            status, _, body = http_request(
                port,
                "POST",
                "/api/data/clear",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, payload
            assert "error" in json_body(body)
        assert storage.stats()["reminders"] == 2

        # Active camera capture or face enrollment blocks the wipe.
        baseline.capture_active = True
        status, _, body = http_request(
            port,
            "POST",
            "/api/data/clear",
            body=json.dumps({"confirm": "CLEAR_ALL_DATA"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 409 and "正在采集" in json_body(body)["error"]
        baseline.capture_active = False
        baseline.enroll_active = True
        status, _, body = http_request(
            port,
            "POST",
            "/api/data/clear",
            body=json.dumps({"confirm": "CLEAR_ALL_DATA"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 409 and "录入人脸" in json_body(body)["error"]
        baseline.enroll_active = False

        status, _, body = http_request(
            port,
            "POST",
            "/api/data/clear",
            body=json.dumps({"confirm": "CLEAR_ALL_DATA"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        data = json_body(body)
        assert data["ok"] is True
        assert data["warnings"] == []
        removed = data["removed"]
        assert removed["reminder_records"] == 2
        assert removed["snapshots"] == 2
        assert removed["face_people"] == 1
        assert removed["custom_prompts"] == 1
        assert removed["calibration_removed"] == 1
        assert "已清除所有本地数据" in data["message"]
        # Runtime camera/pause state is deliberately left unchanged.
        assert runtime.camera_enabled is False
        assert runtime.paused is False

        assert storage.stats()["reminders"] == 0
        assert storage.get_status() is None
        assert storage.get_analyzer_config_state() == (None, 0, None)
        assert storage.get_retention_config_state() == (None, 0, None)
        assert storage.get_schedule_config_state() == (None, 0, None)
        assert storage.get_tv_config_state() == (None, 0, None)
        assert storage.get_tv_config() == TvDetectionConfig()
        assert storage.get_prompt_config_state() == (None, 0, None)
        assert storage.get_prompt_config() == PromptConfig()
        assert list(storage.snapshots_dir.iterdir()) == []
        assert FaceLibrary(faces_file).state()["count"] == 0
        assert FaceLibrary(faces_file).state()["filter_enabled"] is False
        assert PromptLibrary(prompts_dir).clip("too_close") is None
        assert not calibration_path.exists()

        # Fresh API reads now look like a new installation.
        status, _, body = http_request(port, "GET", "/api/settings/analyzer")
        assert status == 200
        analyzer = json_body(body)
        assert analyzer["using_defaults"] is True and analyzer["revision"] == 0
        assert analyzer["config"]["tilt_enter_deg"] == 18
        status, _, body = http_request(port, "GET", "/api/settings/retention")
        retention = json_body(body)
        assert retention["using_defaults"] is True
        assert retention["record_count"] == 0
        assert retention["config"]["history_retention_days"] == 30
        status, _, body = http_request(port, "GET", "/api/settings/schedule")
        schedule = json_body(body)
        assert schedule["using_defaults"] is True
        assert schedule["config"]["enabled"] is False
        status, _, body = http_request(port, "GET", "/api/settings/tv")
        tv_state = json_body(body)
        assert tv_state["using_defaults"] is True
        assert tv_state["config"] == {
            "method": "always_on",
            "ip_address": "192.168.0.111",
        }
        status, _, body = http_request(port, "GET", "/api/settings/prompts")
        prompts = json_body(body)
        assert prompts["config"] == {"too_close": "default", "posture": "default"}
        assert all(not item["custom_available"] for item in prompts["categories"])
        status, _, body = http_request(port, "GET", "/api/faces")
        faces = json_body(body)
        assert faces["faces"]["count"] == 0
        assert faces["faces"]["filter_enabled"] is False
        status, _, body = http_request(port, "GET", "/api/settings/baseline")
        baseline_state = json_body(body)
        assert baseline_state["source"] == "none"
        assert baseline_state["exists"] is False


class FakeCameraRuntime:
    def __init__(self):
        self.calls: list[str] = []
        self.fail: str | None = None
        self.current = "0"
        self.switching = False

    def _devices(self):
        return [
            {
                "id": "0",
                "source": "0",
                "path": "/dev/video0",
                "name": "Camera A",
                "label": "Camera A（/dev/video0）",
                "present": True,
                "is_current": self.current == "0",
            },
            {
                "id": "1",
                "source": "1",
                "path": "/dev/video1",
                "name": "Camera B",
                "label": "Camera B（/dev/video1）",
                "present": True,
                "is_current": self.current == "1",
            },
        ]

    def camera_payload(self):
        devices = self._devices()
        selected = next(item for item in devices if item["is_current"])
        return {
            "available": True,
            "current": {
                "id": selected["id"],
                "source": selected["source"],
                "path": selected["path"],
                "name": selected["name"],
                "label": selected["label"],
                "is_open": True,
                "frame_size": [1280, 720],
                "requested_width": 1280,
                "requested_height": 720,
                "requested_fps": 30,
            },
            "devices": devices,
            "switching": self.switching,
            "generation": len(self.calls),
            "last_switch_at": 1.0,
        }

    def switch_camera(self, source):
        self.calls.append(str(source))
        if self.fail == "value":
            raise ValueError("无法打开该摄像头")
        if self.fail == "timeout":
            raise TimeoutError("切换摄像头超时，请确认监控进程正在运行并重试")
        if self.fail == "boom":
            raise RuntimeError("boom")
        self.current = str(source)
        return self.camera_payload()


def test_devices_api_switch_validation_blocking_and_errors(tmp_path):
    storage, _ = make_storage(tmp_path)
    # Without a monitor runtime the API reports unavailable and writes 503.
    with running(storage) as port:
        status, _, body = http_request(port, "GET", "/api/devices")
        assert status == 200
        data = json_body(body)
        assert data["available"] is False
        assert data["current"] is None
        assert data["can_switch"] is False
        assert data["capture_active"] is False
        assert data["enroll_active"] is False
        assert "error" not in data or data.get("available") is False
        status, _, body = http_request(
            port,
            "POST",
            "/api/devices/switch",
            body=json.dumps({"source": "0"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 503 and "error" in json_body(body)

    runtime = FakeCameraRuntime()
    baseline = FakeBaselineRuntime()
    monitor = FakeMonitorRuntime()
    with running(
        storage,
        camera_runtime=runtime,
        baseline_runtime=baseline,
        monitor_runtime=monitor,
    ) as port:
        status, _, body = http_request(port, "GET", "/api/devices")
        assert status == 200
        data = json_body(body)
        assert data["available"] is True
        assert data["current"]["id"] == "0"
        assert data["current"]["frame_size"] == [1280, 720]
        assert [item["id"] for item in data["devices"]] == ["0", "1"]
        assert [item["is_current"] for item in data["devices"]] == [True, False]
        assert data["can_switch"] is True
        assert data["capture_active"] is False
        assert data["enroll_active"] is False

        for payload in (
            {},
            {"source": ""},
            {"source": "9"},
            {"source": "1", "extra": True},
            {"source": True},
            {"source": ["1"]},
        ):
            status, _, body = http_request(
                port,
                "POST",
                "/api/devices/switch",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, payload
        assert runtime.calls == []

        baseline.capture_active = True
        status, _, body = http_request(
            port,
            "POST",
            "/api/devices/switch",
            body=json.dumps({"source": "1"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 409 and "正在采集坐姿基准" in json_body(body)["error"]
        baseline.capture_active = False
        baseline.enroll_active = True
        status, _, body = http_request(
            port,
            "POST",
            "/api/devices/switch",
            body=json.dumps({"source": "1"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 409 and "正在录入人脸" in json_body(body)["error"]
        baseline.enroll_active = False
        assert runtime.calls == []

        runtime.fail = "value"
        status, _, body = http_request(
            port,
            "POST",
            "/api/devices/switch",
            body=json.dumps({"source": "Camera B（/dev/video1）"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 400
        # Labels are not switch tokens; send a known source id.
        status, _, body = http_request(
            port,
            "POST",
            "/api/devices/switch",
            body=json.dumps({"source": "1"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 400 and "无法打开该摄像头" in json_body(body)["error"]
        runtime.fail = "timeout"
        status, _, body = http_request(
            port,
            "POST",
            "/api/devices/switch",
            body=json.dumps({"source": "1"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 504 and "超时" in json_body(body)["error"]
        runtime.fail = "boom"
        status, _, body = http_request(
            port,
            "POST",
            "/api/devices/switch",
            body=json.dumps({"source": "1"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 500
        runtime.fail = None
        runtime.calls.clear()

        status, _, body = http_request(
            port,
            "POST",
            "/api/devices/switch",
            body=json.dumps({"source": "1"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        switched = json_body(body)
        assert switched["ok"] is True
        assert switched["current"]["id"] == "1"
        assert "Camera B" in switched["message"]
        assert runtime.calls == ["1"]
        assert [item["is_current"] for item in switched["devices"]] == [False, True]

        # Path and device id tokens both resolve to the listed source id.
        status, _, body = http_request(
            port,
            "POST",
            "/api/devices/switch",
            body=json.dumps({"source": "/dev/video0"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        assert json_body(body)["current"]["id"] == "0"
        assert runtime.calls == ["1", "0"]


def test_admin_page_has_five_pages_and_device_controls(tmp_path):
    storage, _ = make_storage(tmp_path)
    with running(storage) as port:
        status, _, body = http_request(port, "GET", "/admin")
        assert status == 200
        html = body.decode("utf-8")
    for marker in (
        'id="page-home"',
        'id="page-stats"',
        'id="page-params"',
        'id="page-device"',
        'id="page-settings"',
        'data-admin-page="home"',
        'data-admin-page="stats"',
        'data-admin-page="params"',
        'data-admin-page="device"',
        'data-admin-page="settings"',
        'id="home-overview-panel"',
        'id="home-today-total"',
        'id="home-current-mode"',
        'id="stats-panel"',
        'data-stats-days="30"',
        'data-stats-event="head_tilt"',
        'id="stats-trend"',
        'id="stats-list"',
        'id="stats-date-filter"',
        'id="stats-date-end"',
        'id="stats-date-clear"',
        'id="params-accordion"',
        'data-params-toggle="baseline-panel"',
        'params-item-summary',
        'type="date"',
        'id="device-panel"',
        'id="device-detail-panel"',
        'id="device-current-name"',
        'id="device-list"',
        'id="device-selected-path"',
        'id="device-switch-btn"',
        'id="settings-subnav"',
        'id="settings-hub"',
        'id="settings-subnav-schedule"',
        'id="settings-subnav-tv"',
        'id="settings-back-link"',
        'id="tv-panel"',
        'id="tv-ip-input"',
        'id="schedule-open-detail"',
        'id="schedule-summary-text"',
        'id="schedule-detail-panel"',
        'data-settings-sub="tv"',
        'data-settings-sub="prompts"',
        "/api/settings/tv",
        "192.168.0.111",
        'data-mobile-tab="home"',
        'data-mobile-tab="stats"',
        'data-mobile-tab="params"',
        'data-mobile-tab="device"',
        'data-mobile-tab="settings"',
        'href="#device"',
        "/api/devices",
        "/api/devices/switch",
        '"threshold-group": "params"',
        'id="home-live-panel"',
        'id="live-img"',
        'id="live-toggle"',
        'id="live-state"',
        'id="live-hud"',
        'id="live-hud-distance"',
        'id="live-hud-head"',
        'id="live-hud-head-yaw"',
        'id="live-hud-head-roll"',
        'id="live-hud-torso"',
        'id="live-hud-torso-yaw"',
        'id="live-hud-status"',
        'detectionAbnormalFlags',
        'id="active-events"',
        'id="lightbox"',
        'id="lightbox-img"',
        'id="lightbox-close"',
        "/api/live.mjpg",
    ):
        assert marker in html, marker
    assert "返回看板" not in html
    assert 'href="/admin"' not in html
    assert "monitor-desc" not in html
    assert 'id="monitor-state"' not in html
    assert 'id="home-detected-card"' not in html
    assert "home-detected-" not in html
    assert ">当前检测值<" not in html
    assert "live-note" not in html
    assert "<footer" not in html
    assert "首页实时画面" in html
    assert "命令行 <code>posturebuddy calibrate</code>" not in html
    assert "posturebuddy calibrate" not in html
    assert "posturebuddy web" not in html
    assert "posturebuddy run" not in html
    assert "<code>--no-voice</code>" not in html
    assert "当前参数" not in html
    assert "重新读取" not in html
    assert "多久" not in html
    assert "home-threshold-distance" not in html
    assert html.count('data-mobile-tab="') == 5
    assert 'type="number"' not in html
    assert 'input.type = "range"' in html and 'input.type = "checkbox"' in html
