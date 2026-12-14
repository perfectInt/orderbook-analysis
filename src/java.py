"""Подбор JVM для Spark.

Spark 4 запускает JVM с `--add-modules=jdk.incubator.vector`, поэтому нужен
полный JDK. Если системной Java нет (или это урезанный jlink-runtime без
incubator-модулей), скачиваем Temurin JDK 21 через пакет `install-jdk`.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

try:  # нужен, чтобы envzy включил install-jdk в окружение задания
    import jdk
except ImportError:  # pragma: no cover - на Windows без пакета
    jdk = None

ROOT = Path(__file__).resolve().parents[1]
JDK_DIR = ROOT / ".jdk"


def _set_home(home: Path) -> None:
    os.environ["JAVA_HOME"] = str(home)
    os.environ["PATH"] = f"{home / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"


def _has_vector_module(java: str | None) -> bool:
    if not java:
        return False
    try:
        out = subprocess.run(
            [java, "--list-modules"], capture_output=True, text=True, timeout=30
        )
    except OSError:
        return False
    return "jdk.incubator.vector" in out.stdout


def ensure_java() -> None:
    """Гарантирует JAVA_HOME с полным JDK 21."""
    if _has_vector_module(shutil.which("java")):
        return

    global jdk
    if jdk is None:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "install-jdk"], check=True
        )
        import jdk  # noqa: F811

    os_enum = (
        jdk.OperatingSystem.LINUX
        if sys.platform.startswith("linux")
        else jdk.OperatingSystem.WINDOWS
    )
    arch_enum = (
        jdk.Architecture.AARCH64
        if platform.machine().lower() in {"aarch64", "arm64"}
        else jdk.Architecture.X64
    )
    try:
        home = Path(
            jdk.install(
                "21", operating_system=os_enum, arch=arch_enum, path=str(JDK_DIR)
            )
        )
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"не удалось установить JDK 21: {exc}") from exc

    _set_home(home)
    print(f"java: {home}")
