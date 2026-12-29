"""Command line interface for the local TV posture monitor."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Sequence

from . import __version__
from .audio import NullSpeaker, VoicePlayer, speech_available
from .camera import CameraController, OpenCVCameraSource, parse_camera_source
from .engine import MonitorEngine
from .live import FrameHub
from .models import EVENT_PRIORITY, VideoConfig, default_policy_config
from .perception import Perception
from .prompts import PromptLibrary
from .storage import MonitorStorage
from .web import (
    WebAuth,
    access_urls,
    create_server,
    generate_access_code,
    start_in_thread,
    stop_server,
)

log = logging.getLogger(__name__)


def _add_logging_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--log-level",
        choices=("debug", "info", "warning", "error"),
        default="info",
        help="日志级别（默认 info）",
    )


def _add_camera_args(parser: argparse.ArgumentParser, *, with_soft_roi: bool = True) -> None:
    parser.add_argument(
        "--camera",
        default="0",
        help="摄像头编号（0）、/dev/video0，或 RTSP/网络地址；默认 0",
    )
    parser.add_argument("--width", type=int, default=1280, help="采集宽度（默认 1280）")
    parser.add_argument("--height", type=int, default=720, help="采集高度（默认 720）")
    parser.add_argument("--camera-fps", type=int, default=30, help="摄像头标称帧率（默认 30）")
    parser.add_argument("--process-fps", type=float, default=6.0, help="画面处理目标帧率（默认 6）")
    parser.add_argument("--face-fps", type=float, default=3.0, help="人脸关键点检测目标帧率（默认 3，中间帧复用缓存）")
    parser.add_argument("--pose-fps", type=float, default=3.0, help="姿态检测目标帧率（默认 3）")
    parser.add_argument("--model-dir", default="models", help="模型目录（默认 models）")
    parser.add_argument("--face-model", default="face_landmarker.task", help="人脸模型文件名")
    parser.add_argument("--pose-model", default="pose_landmarker_lite.task", help="姿态模型文件名")
    parser.add_argument(
        "--face-detection-model",
        default="face_detection_yunet_2023mar.onnx",
        help="人脸筛选/录入检测模型文件名（默认 face_detection_yunet_2023mar.onnx）",
    )
    parser.add_argument(
        "--face-recognition-model",
        default="face_recognition_sface_2021dec.onnx",
        help="人脸筛选/录入特征模型文件名（默认 face_recognition_sface_2021dec.onnx）",
    )
    parser.add_argument("--calibration", default="calibration.json", help="校准文件路径（默认 calibration.json）")
    if with_soft_roi:
        parser.add_argument(
            "--face-roi",
            "--sofa-roi",
            dest="face_roi",
            default=None,
            metavar="x0,y0,x1,y1",
            help="人脸/儿童检测区域归一化坐标，默认 0.10,0.08,0.90,1.00（旧参数 --sofa-roi 仍兼容）",
        )


def _add_storage_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default="data/monitor.sqlite3", help="SQLite 数据库路径")
    parser.add_argument("--snapshots", default="data/snapshots", help="提醒截图目录")
    parser.add_argument(
        "--faces-file",
        default="data/faces.json",
        help="本地人脸库路径（只保存姓名与特征向量，默认 data/faces.json）",
    )
    parser.add_argument(
        "--prompts-dir",
        default="data/prompts",
        help="自定义提示音目录（本地保存与管理页录入的提示音，默认 data/prompts）",
    )
    parser.add_argument(
        "--retention-days",
        type=int,
        default=30,
        help="未在管理页另存保留设置时的初始保留天数（默认 30；旧版截图清理也使用）",
    )


def _parse_roi(value: str | None) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--face-roi 需要 4 个逗号分隔的数字：x0,y0,x1,y1")
    try:
        x0, y0, x1, y1 = (float(part) for part in parts)
    except ValueError as exc:
        raise ValueError("--face-roi 包含非数字") from exc
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError("--face-roi 需满足 0 <= x0 < x1 <= 1 且 0 <= y0 < y1 <= 1")
    return x0, y0, x1, y1


def _video_config(args: argparse.Namespace) -> VideoConfig:
    if args.width <= 0 or args.height <= 0:
        raise ValueError("width 和 height 必须大于 0")
    if args.process_fps <= 0 or args.pose_fps <= 0 or args.face_fps <= 0:
        raise ValueError("process-fps、face-fps 和 pose-fps 必须大于 0")
    roi = _parse_roi(getattr(args, "face_roi", None))
    kwargs = {
        "camera": parse_camera_source(args.camera),
        "width": args.width,
        "height": args.height,
        "camera_fps": args.camera_fps,
        "process_fps": args.process_fps,
        "face_fps": getattr(args, "face_fps", 3.0),
        "pose_fps": args.pose_fps,
        "model_dir": args.model_dir,
        "face_model": args.face_model,
        "pose_model": args.pose_model,
        "face_detection_model": getattr(
            args, "face_detection_model", "face_detection_yunet_2023mar.onnx"
        ),
        "face_recognition_model": getattr(
            args, "face_recognition_model", "face_recognition_sface_2021dec.onnx"
        ),
        "faces_file": getattr(args, "faces_file", "data/faces.json"),
        "calibration_file": args.calibration,
    }
    if roi is not None:
        kwargs["face_roi"] = roi
    return VideoConfig(**kwargs)


def _camera_from_config(config: VideoConfig) -> OpenCVCameraSource:
    return OpenCVCameraSource(
        config.camera,
        width=config.width,
        height=config.height,
        fps=config.camera_fps,
    )


def _web_auth_for(
    host: str, password: str | None
) -> tuple[WebAuth | None, str | None]:
    """Build optional web auth; auto-generate a code for LAN exposure.

    Returns ``(auth, generated_password)``. The password is printed only when
    auto-generated; passwords supplied by the user/env are not echoed.
    """

    loopback = host in ("127.0.0.1", "localhost", "::1")
    chosen = password or os.environ.get("POSTUREBUDDY_WEB_PASSWORD")
    generated: str | None = None
    if not chosen and not loopback:
        chosen = generate_access_code()
        generated = chosen
    auth = WebAuth(chosen) if chosen else None
    return auth, generated


def _print_web_access(
    host: str,
    port: int,
    auth: WebAuth | None,
    generated_password: str | None,
) -> None:
    for label, url in access_urls(host, port):
        print(f"{label}：{url}", flush=True)
    if auth is not None:
        if generated_password:
            print(
                f"管理界面访问口令：{generated_password}（自动生成，重启后会变化）",
                flush=True,
            )
        else:
            print("管理界面已启用访问口令（使用你设置的口令）。", flush=True)
    else:
        print("仅本机访问，无需登录。", flush=True)
    if host in ("0.0.0.0", "::", ""):
        print(
            "手机需连接同一 Wi-Fi；如果手机打不开，请检查电脑防火墙是否放行该端口。",
            flush=True,
        )


# --------------------------------------------------------------------- run
def cmd_run(args: argparse.Namespace) -> int:
    try:
        video_config = _video_config(args)
    except ValueError as exc:
        log.error("%s", exc)
        return 2

    storage = MonitorStorage(
        args.db, args.snapshots, snapshot_retention_days=args.retention_days
    )
    camera_choice: int | str = video_config.camera
    # A camera selected in the admin device page persists across restarts.
    # An explicit non-default --camera argument still takes precedence.
    if str(args.camera).strip() == "0":
        try:
            saved_camera = storage.get_camera_source()
            if saved_camera:
                camera_choice = parse_camera_source(saved_camera)
                if saved_camera != "0":
                    log.info("使用管理页面保存的摄像头：%s", saved_camera)
        except (ValueError, OSError):
            log.exception("读取保存的摄像头选择失败，使用启动参数")
    source = CameraController(
        camera_choice,
        width=video_config.width,
        height=video_config.height,
        fps=video_config.camera_fps,
    )
    perception: Perception | None = None
    speaker = None
    engine: MonitorEngine | None = None
    web_server = None
    web_thread = None
    exit_code = 0

    try:
        try:
            applied = storage.apply_retention()
            if applied["removed_records"] or applied["removed_snapshots"]:
                log.info(
                    "启动时已清理 %s 条历史记录、%s 张截图（保留 %s 天 / 最多 %s 条）",
                    applied["removed_records"],
                    applied["removed_snapshots"],
                    applied["history_retention_days"],
                    applied["max_reminder_records"],
                )
        except Exception:
            log.exception("按保留设置清理历史数据失败")

        perception = Perception(video_config)
        if args.no_tts:
            speaker = NullSpeaker()
            log.info("语音提醒已禁用（--no-voice）")
        elif not speech_available():
            speaker = NullSpeaker()
            log.warning(
                "未找到可用的语音播放组件（需要 mpv 或 ffplay，且内置语音文件完整），"
                "本次仅记录提醒，不播放语音"
            )
        else:
            prompt_library = PromptLibrary(args.prompts_dir)

            def resolve_custom_prompt(event: str) -> Path | None:
                return prompt_library.resolve_event(event, storage.get_prompt_config())

            speaker = VoicePlayer(custom_prompt_resolver=resolve_custom_prompt)

        live_frames = FrameHub(
            max_width=1280,
            jpeg_quality=85,
            max_fps=8.0,
        )
        engine = MonitorEngine(
            perception=perception,
            storage=storage,
            speaker=speaker,
            tv_on=not args.tv_off,
            live_frames=live_frames,
        )

        if not args.no_web:
            auth, generated_password = _web_auth_for(
                args.web_host, args.web_password
            )
            web_server, web_thread, _ = start_in_thread(
                storage,
                host=args.web_host,
                port=args.web_port,
                auth=auth,
                frames=live_frames,
                calibration_path=video_config.calibration_file,
                baseline_runtime=perception,
                monitor_runtime=engine,
                camera_runtime=source,
                faces_file=video_config.faces_file,
                prompts_dir=args.prompts_dir,
            )
            _print_web_access(
                args.web_host, args.web_port, auth, generated_password
            )

        log.info(
            "开始监控：camera=%s，采集 %sx%s@%s，处理 %.1f fps，人脸 %.1f fps，姿态 %.1f fps，电视=%s",
            source.description,
            video_config.width,
            video_config.height,
            video_config.camera_fps,
            video_config.process_fps,
            video_config.face_fps,
            video_config.pose_fps,
            "开" if engine.tv_on else "关（测试模式，不产生提醒）",
        )

        start = time.monotonic()
        deadline = start + args.duration if args.duration and args.duration > 0 else None
        next_retry = 0.0
        next_tick = 0.0
        last_down_status = 0.0
        camera_off_statused = False
        interval = 1.0 / max(0.5, float(video_config.process_fps))

        while deadline is None or time.monotonic() < deadline:
            if source.apply_pending():
                engine.reset()
                next_retry = 0.0
                last_down_status = 0.0
                camera_off_statused = False
                next_tick = time.monotonic()
                try:
                    storage.save_camera_source(source.source_key)
                except Exception:
                    log.exception("保存切换后的摄像头选择失败")
                log.info("摄像头已切换：%s", source.description)
            now = time.monotonic()
            # Always refresh schedule settings, TV settings and TV IP reachability
            # here — including while the camera is closed — so capture reopens
            # automatically when the detection period starts or the TV turns on.
            if not engine.camera_should_capture(now):
                if source.is_opened:
                    source.close()
                    engine.reset()
                    next_retry = 0.0
                if not camera_off_statused or now - last_down_status >= 2.0:
                    engine.mark_camera_down(
                        note=engine.camera_off_note(),
                        now=now,
                    )
                    last_down_status = now
                    camera_off_statused = True
                time.sleep(0.1)
                continue
            if camera_off_statused:
                camera_off_statused = False
                next_retry = 0.0
                last_down_status = 0.0
                next_tick = time.monotonic()
            if not source.is_opened:
                if now >= next_retry:
                    if source.open():
                        engine.reset()
                        next_tick = time.monotonic()
                    else:
                        if now - last_down_status >= 1.0:
                            engine.mark_camera_down(now=now)
                            last_down_status = now
                        next_retry = time.monotonic() + 2.0
                time.sleep(0.1)
                continue

            ok, frame = source.read()
            if not ok or frame is None:
                log.warning("读取摄像头帧失败，将尝试重连：%s", source.description)
                source.close()
                engine.reset()
                engine.mark_camera_down(note="摄像头读取失败", now=time.monotonic())
                last_down_status = time.monotonic()
                next_retry = time.monotonic() + 2.0
                time.sleep(0.1)
                continue

            step_now = time.monotonic()
            engine.step(frame, step_now)
            after = time.monotonic()
            next_tick += interval
            if next_tick < after:
                next_tick = after
            sleep_for = next_tick - after
            if deadline is not None:
                sleep_for = min(sleep_for, max(0.0, deadline - after))
            if sleep_for > 0:
                time.sleep(sleep_for)

        log.info("监控时长已到，正在停止")

    except KeyboardInterrupt:
        log.info("收到中断，正在退出")
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        log.error("%s", exc)
        exit_code = 1
    finally:
        try:
            source.close()
        except Exception:
            log.exception("关闭摄像头失败")
        if speaker is not None:
            try:
                speaker.close()
            except Exception:
                log.exception("关闭语音器失败")
        if perception is not None:
            try:
                perception.close()
            except Exception:
                log.exception("关闭识别模型失败")
        if engine is not None:
            try:
                storage.set_status(
                    camera_ok=False,
                    tv_on=engine.tv_on,
                    active_events=(),
                    fps=None,
                    note="监控已停止",
                )
            except Exception:
                log.exception("写入停止状态失败")
        if web_server is not None:
            stop_server(web_server, web_thread)
    return exit_code


# ---------------------------------------------------------------------- web
def cmd_web(args: argparse.Namespace) -> int:
    storage = MonitorStorage(
        args.db, args.snapshots, snapshot_retention_days=args.retention_days
    )
    try:
        applied = storage.apply_retention()
        if applied["removed_records"] or applied["removed_snapshots"]:
            log.info(
                "启动时已清理 %s 条历史记录、%s 张截图",
                applied["removed_records"],
                applied["removed_snapshots"],
            )
    except Exception:
        log.exception("按保留设置清理历史数据失败")
    auth, generated_password = _web_auth_for(args.host, args.password)
    try:
        server = create_server(
            storage,
            host=args.host,
            port=args.port,
            auth=auth,
            faces_file=args.faces_file,
            prompts_dir=args.prompts_dir,
        )
    except OSError as exc:
        log.error("启动管理界面失败：%s", exc)
        return 1
    _, bound_port = server.server_address[:2]
    _print_web_access(args.host, int(bound_port), auth, generated_password)
    print("按 Ctrl+C 停止。", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        stop_server(server)
    return 0


# -------------------------------------------------------------------- speech
def _default_reminder_texts() -> list[str]:
    """Return unique default reminder phrases in priority order."""

    policy = default_policy_config()
    texts: list[str] = []
    for event in EVENT_PRIORITY:
        for message in policy.rules[event].messages:
            if message not in texts:
                texts.append(message)
    return texts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="posturebuddy",
        description="PostureBuddy（坐姿助手）：本地儿童看电视坐姿提醒（摄像头 + 本地识别 + 语音 + Web 管理界面）",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="启动监控和本地管理界面")
    _add_camera_args(run_parser)
    _add_storage_args(run_parser)
    run_parser.add_argument(
        "--web-host",
        default="0.0.0.0",
        help="管理界面监听地址（默认 0.0.0.0，手机可经局域网访问；设为 127.0.0.1 则仅本机）",
    )
    run_parser.add_argument("--web-port", type=int, default=8765, help="管理界面端口（默认 8765）")
    run_parser.add_argument(
        "--web-password",
        default=None,
        help="管理界面访问口令；未提供且监听非本机地址时自动生成并打印（也可用环境变量 POSTUREBUDDY_WEB_PASSWORD）",
    )
    run_parser.add_argument("--no-web", action="store_true", help="不启动管理界面，只运行监控")
    run_parser.add_argument(
        "--no-voice", dest="no_tts", action="store_true", help="禁用语音播放，只记录提醒"
    )
    run_parser.add_argument("--no-tts", dest="no_tts", action="store_true", help=argparse.SUPPRESS)
    run_parser.add_argument("--tv-off", action="store_true", help="把电视状态固定为关闭（调试摄像头，不产生提醒）")
    run_parser.add_argument("--duration", type=float, default=0.0, help="运行指定秒数后自动退出（默认持续运行）")
    _add_logging_arg(run_parser)
    run_parser.set_defaults(func=cmd_run)

    web_parser = sub.add_parser("web", help="只启动管理界面（不打开摄像头）")
    _add_storage_args(web_parser)
    web_parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="监听地址（默认 0.0.0.0，手机可经局域网访问；设为 127.0.0.1 则仅本机）",
    )
    web_parser.add_argument("--port", type=int, default=8765, help="端口（默认 8765）")
    web_parser.add_argument(
        "--password",
        default=None,
        help="访问口令；未提供且监听非本机地址时自动生成并打印（也可用环境变量 POSTUREBUDDY_WEB_PASSWORD）",
    )
    _add_logging_arg(web_parser)
    web_parser.set_defaults(func=cmd_web)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 2
    return int(func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
