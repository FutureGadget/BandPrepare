"""Open-source attribution shown in the GUI's Settings → licenses dialog.

BandPrepare bundles a number of open-source libraries and pre-trained model
weights. This module is the single source of that notice: a language-neutral
list of components (name · license · project URL) plus a small renderer that
wraps them in HTML for a ``QTextBrowser``. The component data itself does not
translate; only the surrounding headings do (they are passed in already
translated by the caller).

Keep this in sync with the "모델 출처 / 라이선스 · Model sources & licenses"
section of ``docs/REFERENCE.md``, which stays the canonical, fuller write-up.
"""

from __future__ import annotations

import html
from typing import NamedTuple


class Component(NamedTuple):
    """One attributed dependency: display name, SPDX-ish license, project URL."""

    name: str
    license: str
    url: str


# Third-party libraries shipped in the portable bundle (runtime dependencies).
# Mirrors pyproject's dependencies + their notable native pieces (ffmpeg, LAME,
# libsndfile). All permit redistribution; the LGPL ones (Qt, ffmpeg, libsndfile,
# LAME) are dynamically linked and their sources are at the linked pages.
LIBRARIES: tuple[Component, ...] = (
    Component("PyTorch (torch, torchaudio)", "BSD-3-Clause", "https://github.com/pytorch/pytorch"),
    Component("Demucs", "MIT", "https://github.com/facebookresearch/demucs"),
    Component("PySide6 / Qt", "LGPL-3.0", "https://www.qt.io"),
    Component("yt-dlp", "Unlicense", "https://github.com/yt-dlp/yt-dlp"),
    Component("FFmpeg (imageio-ffmpeg)", "LGPL-2.1+ / GPL", "https://ffmpeg.org"),
    Component("NumPy", "BSD-3-Clause", "https://numpy.org"),
    Component("SoundFile / libsndfile", "BSD-3-Clause / LGPL-2.1", "https://github.com/bastibe/python-soundfile"),
    Component("LAME (lameenc)", "LGPL-2.0", "https://lame.sourceforge.io"),
    Component("PyYAML", "MIT", "https://pyyaml.org"),
    Component("gdown", "MIT", "https://github.com/wkentaro/gdown"),
    Component("tqdm", "MPL-2.0 / MIT", "https://github.com/tqdm/tqdm"),
    Component("einops", "MIT", "https://github.com/arogozhnikov/einops"),
    Component("rotary-embedding-torch", "MIT", "https://github.com/lucidrains/rotary-embedding-torch"),
    Component("beartype", "MIT", "https://github.com/beartype/beartype"),
)

# Pre-trained model weights downloaded on first use (see registry.py). LarsNet's
# checkpoint is the one non-commercial license — surfaced prominently in the note
# the caller renders below the tables.
MODEL_WEIGHTS: tuple[Component, ...] = (
    Component("Demucs htdemucs_ft / htdemucs_6s (Meta)", "MIT", "https://github.com/facebookresearch/demucs"),
    Component("BS-RoFormer / Mel-Band RoFormer (ZFTurbo · KimberleyJensen)", "MIT (code)", "https://github.com/ZFTurbo/Music-Source-Separation-Training"),
    Component("MDX23C DrumSep (aufr33 & jarredou)", "MIT", "https://github.com/ZFTurbo/Music-Source-Separation-Training"),
    Component("DrumSep (inagoy)", "MIT", "https://github.com/inagoy/drumsep"),
    Component("LarsNet (Politecnico di Milano — ISPL)", "CC BY-NC 4.0 (non-commercial)", "https://github.com/polimi-ispl/larsnet"),
)


def _rows(items: tuple[Component, ...]) -> str:
    lines = []
    for c in items:
        url = html.escape(c.url, quote=True)
        lines.append(
            f'<li><b>{html.escape(c.name)}</b> — {html.escape(c.license)}<br>'
            f'<a href="{url}">{url}</a></li>'
        )
    return "\n".join(lines)


def render_html(*, intro: str, libs_header: str, models_header: str, note: str) -> str:
    """Render the attribution notice as HTML for a ``QTextBrowser``.

    ``intro`` / ``libs_header`` / ``models_header`` / ``note`` are already in the
    active UI language; the component rows are language-neutral. Everything is
    HTML-escaped so a stray ``&`` or ``<`` in a heading can't break the markup.
    """
    return (
        f"<p>{html.escape(intro)}</p>"
        f"<h3>{html.escape(libs_header)}</h3>"
        f"<ul>{_rows(LIBRARIES)}</ul>"
        f"<h3>{html.escape(models_header)}</h3>"
        f"<ul>{_rows(MODEL_WEIGHTS)}</ul>"
        f"<p>{html.escape(note)}</p>"
    )
