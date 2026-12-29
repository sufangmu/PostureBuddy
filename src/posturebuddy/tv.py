"""TV switch detection settings and IP reachability probing."""

from __future__ import annotations

import ipaddress
import logging
import shutil
import subprocess
from typing import Any

from .models import TvDetectionConfig

log = logging.getLogger(__name__)

TV_DEFAULT_IP = "192.168.0.111"
TV_IP_CHECK_INTERVAL_S = 300.0
TV_METHODS: tuple[str, ...] = ("always_on", "always_off", "ip")
TV_METHOD_OPTIONS: tuple[dict[str, str], ...] = (
    {
        "value": "always_on",
        "label": "始终开启",
        "description": "默认方式：电视始终视为开启，在检测时段内自动开启摄像头并按监测开关识别与提醒。",
    },
    {
        "value": "always_off",
        "label": "始终关闭（测试模式）",
        "description": "电视始终视为关闭，摄像头自动关闭（可在管理界面手动开启仅作预览），不产生提醒或截图。",
    },
    {
        "value": "ip",
        "label": "IP 地址",
        "description": "每 5 分钟检测电视 IP 是否可连通（进入检测时段立即检测）；开启时自动开启摄像头并检测，关闭时自动关闭摄像头。",
    },
)
_TV_METHOD_VALUES = frozenset(TV_METHODS)


def validate_tv_ip(value: Any) -> str:
    """Validate and normalize an IPv4/IPv6 address used for TV probing."""

    if not isinstance(value, str):
        raise ValueError("电视 IP 地址必须是字符串")
    text = value.strip()
    if not text:
        raise ValueError("请填写电视 IP 地址，例如 192.168.0.111")
    if len(text) > 64:
        raise ValueError("电视 IP 地址过长")
    try:
        parsed = ipaddress.ip_address(text)
    except ValueError as exc:
        raise ValueError("电视 IP 地址格式无效，请填写例如 192.168.0.111") from exc
    return str(parsed)


def validate_tv_config(config: TvDetectionConfig) -> None:
    if not isinstance(config, TvDetectionConfig):
        raise ValueError("电视检测配置类型无效")
    if not isinstance(config.method, str) or config.method not in _TV_METHOD_VALUES:
        raise ValueError("未知的电视开关检测方式")
    validate_tv_ip(config.ip_address)


def tv_config_to_payload(config: TvDetectionConfig) -> dict[str, str]:
    validate_tv_config(config)
    return {
        "method": config.method,
        "ip_address": validate_tv_ip(config.ip_address),
    }


def tv_config_defaults_payload() -> dict[str, str]:
    return tv_config_to_payload(TvDetectionConfig())


def tv_method_options_payload() -> list[dict[str, str]]:
    return [dict(option) for option in TV_METHOD_OPTIONS]


def tv_config_from_payload(payload: Any) -> TvDetectionConfig:
    if not isinstance(payload, dict):
        raise ValueError("电视检测设置必须是 JSON 对象")
    unknown = sorted(set(payload) - {"method", "ip_address"})
    if unknown:
        raise ValueError(f"未知电视检测设置项：{', '.join(unknown)}")
    method = payload.get("method")
    if not isinstance(method, str) or method not in _TV_METHOD_VALUES:
        raise ValueError("未知的电视开关检测方式")
    raw_ip = payload.get("ip_address", TV_DEFAULT_IP)
    if raw_ip is None:
        raw_ip = ""
    if not isinstance(raw_ip, str):
        raise ValueError("电视 IP 地址必须是字符串")
    if not raw_ip.strip() and method != "ip":
        ip_address = TV_DEFAULT_IP
    else:
        ip_address = validate_tv_ip(raw_ip)
    config = TvDetectionConfig(method=method, ip_address=ip_address)
    validate_tv_config(config)
    return config


def probe_tv_ip(ip_address: str, *, timeout_s: float = 1.0) -> bool:
    """Return True when ``ip_address`` answers an ICMP ping.

    Only used in ``ip`` mode. The address is validated and passed as an
    argument list (never through a shell), so user input cannot inject
    commands. If the system has no ``ping`` executable the TV is treated as
    off and a warning is logged.
    """

    ip = validate_tv_ip(ip_address)
    ping = shutil.which("ping")
    if not ping:
        log.warning("系统未找到 ping 命令，无法检测电视 IP：%s", ip)
        return False
    wait = max(1, int(round(float(timeout_s))))
    args = [ping, "-c", "1", "-W", str(wait)]
    if ipaddress.ip_address(ip).version == 6:
        args.insert(1, "-6")
    args.append(ip)
    try:
        completed = subprocess.run(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=float(timeout_s) + 1.0,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return completed.returncode == 0
