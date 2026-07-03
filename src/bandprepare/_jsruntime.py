"""Make a JavaScript runtime (deno) available to yt-dlp for YouTube downloads.

YouTube requires solving JS signature / n-challenges for its web (and other)
player clients. yt-dlp does that with a JS runtime — **deno** — plus the
``yt-dlp-ejs`` solver scripts (a dependency). Without a JS runtime, extraction
degrades to the no-JS fallback clients, which some networks answer with
"Sign in to confirm you're not a bot" / "Requested format is not available".

The portable bundle ships a platform ``deno`` binary (see ``bandprepare.spec``);
:func:`prepare_deno_path` exposes it as a bare ``deno`` on ``PATH`` so yt-dlp
auto-detects it — mirroring :func:`bandprepare.audio.prepare_ffmpeg_path`. When
running from source, a system-installed deno (if any) is used instead; otherwise
this is a no-op and YouTube extraction just uses the less-reliable no-JS path.
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
from pathlib import Path

_deno_path_prepared = False


def _bundled_deno() -> Path | None:
    """Path to the deno binary shipped inside a frozen bundle, or ``None``.

    PyInstaller extracts bundled data under ``sys._MEIPASS`` (both onedir and
    onefile); the spec places deno at ``bandprepare/bin/deno`` there. Running
    from source there is no ``_MEIPASS`` and this returns ``None``.
    """
    base = getattr(sys, "_MEIPASS", None)
    if not base:
        return None
    name = "deno.exe" if sys.platform.startswith("win") else "deno"
    exe = Path(base) / "bandprepare" / "bin" / name
    return exe if exe.exists() else None


def prepare_deno_path() -> str | None:
    """Make a bare ``deno`` resolvable on ``PATH`` (idempotent startup hook).

    A system ``deno`` already on PATH wins (source installs). Otherwise the
    bundled deno is linked into a small shim dir under the cache (chmod +x first,
    since bundled data loses its exec bit) and that dir is prepended to ``PATH``,
    so yt-dlp — which shells out to a bare ``deno`` — resolves it. Returns the
    now-resolvable deno path, or ``None`` if none is available.
    """
    global _deno_path_prepared
    if _deno_path_prepared or shutil.which("deno"):
        _deno_path_prepared = True
        return shutil.which("deno")
    _deno_path_prepared = True

    bundled = _bundled_deno()
    if not bundled:
        return None

    # datas copies drop the exec bit; restore it before we try to run deno.
    try:
        bundled.chmod(bundled.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass

    from .separation.download import cache_root

    shim = cache_root() / "deno-bin"
    shim.mkdir(parents=True, exist_ok=True)
    link = shim / ("deno.exe" if sys.platform.startswith("win") else "deno")
    try:
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(bundled)
    except OSError:
        # e.g. Windows without symlink privilege — copy the binary instead.
        shutil.copy2(bundled, link)
    os.environ["PATH"] = str(shim) + os.pathsep + os.environ.get("PATH", "")
    return shutil.which("deno")
