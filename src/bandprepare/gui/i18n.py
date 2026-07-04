"""GUI-only internationalization: the window's string table + language state.

The window is **Korean by default**; the user picks a language from the
Settings menu and the choice persists across launches (via :class:`QSettings`).

This layer is deliberately GUI-only. The CLI and the model :mod:`registry`
stay bilingual (``"KO / EN"``) as the project's single source of truth; where
the GUI shows a registry string (e.g. a model's description tooltip) it splits
out one language with :meth:`Translator.pick`.
"""

from __future__ import annotations

from PySide6.QtCore import QSettings

# Supported UI languages, in menu display order. Endonyms are shown as-is in
# the menu regardless of the active language (standard practice).
LANGUAGES: tuple[tuple[str, str], ...] = (("ko", "한국어"), ("en", "English"))
LANG_CODES: tuple[str, ...] = tuple(code for code, _ in LANGUAGES)
DEFAULT_LANG = "ko"

_SETTINGS_KEY = "ui/language"

# String separator used by bilingual registry strings ("Korean / English").
_BILINGUAL_SEP = " / "


# Stable key -> {lang: text}. Keys never change; only the shown text does.
# "&&" in a value is an escaped literal "&" for Qt titles/labels (a lone "&"
# marks a keyboard mnemonic).
_STRINGS: dict[str, dict[str, str]] = {
    "window_title": {
        "ko": "BandPrepare — 악기 분리",
        "en": "BandPrepare — Instrument separation",
    },
    # --- menu ---
    "menu_settings": {"ko": "설정", "en": "Settings"},
    "menu_language": {"ko": "언어", "en": "Language"},
    "menu_licenses": {"ko": "오픈소스 라이선스", "en": "Open-source licenses"},
    # --- licenses dialog ---
    "licenses_title": {"ko": "오픈소스 라이선스 고지", "en": "Open-source licenses"},
    "licenses_intro": {
        "ko": (
            "BandPrepare는 아래 오픈소스 라이브러리와 사전 학습된 모델 가중치를 "
            "사용합니다. 각 항목의 라이선스와 출처는 다음과 같습니다."
        ),
        "en": (
            "BandPrepare uses the open-source libraries and pre-trained model "
            "weights listed below. Each item's license and source is shown."
        ),
    },
    "licenses_libs_header": {"ko": "오픈소스 라이브러리", "en": "Open-source libraries"},
    "licenses_models_header": {"ko": "모델 가중치", "en": "Model weights"},
    "licenses_note": {
        "ko": (
            "⚠️ LarsNet 드럼 모델의 가중치는 CC BY-NC 4.0(비상업)이라, 이 모델로 "
            "만든 결과물의 상업적 이용은 제한됩니다. 그 외 모델·라이브러리는 상업적 "
            "이용이 가능합니다. 각 라이선스 전문은 위 링크에서 확인할 수 있습니다."
        ),
        "en": (
            "⚠️ The LarsNet drum model's weights are CC BY-NC 4.0 "
            "(non-commercial), so commercial use of its output is restricted. "
            "All other models and libraries permit commercial use. Full license "
            "texts are available at the linked pages."
        ),
    },
    "dlg_close": {"ko": "닫기", "en": "Close"},
    # --- input & output group ---
    "io_group": {"ko": "입출력 파일", "en": "Input & output files"},
    "input_mode": {"ko": "입력 방식", "en": "Input"},
    "file_radio": {"ko": "파일", "en": "File"},
    "url_radio": {"ko": "유튜브 링크", "en": "YouTube link"},
    "input_file": {"ko": "입력 파일", "en": "Input file"},
    # Short placeholder shown inside the (read-only) field; the full guidance is
    # a wrapping description line below it (input_ph).
    "input_empty": {"ko": "선택된 파일 없음", "en": "No file selected"},
    "input_ph": {
        "ko": "오디오 파일을 여기로 끌어다 놓거나 ‘파일 선택’을 누르세요",
        "en": "Drag an audio file here, or click “Choose file”",
    },
    "input_formats": {"ko": "지원 형식", "en": "Supported formats"},
    "choose_file": {"ko": "파일 선택…", "en": "Choose file…"},
    "url_label": {"ko": "유튜브 링크", "en": "YouTube link"},
    "url_ph": {
        "ko": "유튜브 등 링크를 붙여넣기",
        "en": "Paste a YouTube (or other) link",
    },
    "url_hint": {
        "ko": (
            "링크를 붙여넣으면 음원을 자동으로 받아 처리합니다. 유튜브뿐 아니라 "
            "사운드클라우드·비메오·밴드캠프 등 yt-dlp가 지원하는 수많은 사이트의 "
            "링크를 넣을 수 있습니다."
        ),
        "en": (
            "Paste a link and the audio is fetched automatically. Not just "
            "YouTube — SoundCloud, Vimeo, Bandcamp and the many other sites "
            "yt-dlp supports work too."
        ),
    },
    "cookie_label": {"ko": "쿠키(차단 시)", "en": "Cookies (if blocked)"},
    "cookie_none": {"ko": "사용 안 함", "en": "None"},
    "cookie_hint": {
        "ko": (
            "유튜브가 ‘로그인 / 봇 확인’을 요구하며 다운로드를 막을 때, 로그인해 둔 "
            "브라우저를 고르세요. 그 브라우저의 쿠키로 인증해 차단을 우회합니다. "
            "(macOS는 키체인/전체 디스크 접근 권한을 물을 수 있습니다.)"
        ),
        "en": (
            "If YouTube blocks the download asking to ‘sign in / confirm you’re not "
            "a bot’, pick a browser you’re logged into — its cookies authenticate "
            "the request. (macOS may prompt for Keychain / Full Disk Access.)"
        ),
    },
    "output_folder": {"ko": "출력 폴더", "en": "Output folder"},
    "choose_folder": {"ko": "폴더 선택…", "en": "Choose folder…"},
    # Short placeholder; the mode-specific detail is a wrapping description line
    # below the field (out_ph_file / out_ph_url).
    "output_empty": {"ko": "선택 안 함", "en": "Not set"},
    "out_ph_file": {
        "ko": "비워 두면 입력 파일 옆 BandPrepareOutput/<곡이름> 에 저장됩니다.",
        "en": "Leave empty to save next to the input file, in BandPrepareOutput/<name>.",
    },
    "out_ph_url": {
        "ko": (
            "비워 두면 실행 파일 옆 BandPrepareOutput/<제목> 에 저장됩니다. "
            "단, macOS에서 앱을 '다운로드' 폴더 등에서 바로 실행하면 보안상 "
            "읽기 전용으로 격리되어 실행 파일 옆에 쓸 수 없으므로, 대신 홈 폴더의 "
            "BandPrepareOutput 에 저장됩니다. 앱을 '응용 프로그램' 폴더로 옮겨 "
            "실행하면 실행 파일 옆에 저장됩니다."
        ),
        "en": (
            "Leave empty to save next to the executable, in BandPrepareOutput/<title>. "
            "On macOS, an app run straight from Downloads is isolated read-only, so it "
            "can't write next to itself — output then goes to BandPrepareOutput in your "
            "home folder instead. Move the app to Applications to save it next to the app."
        ),
    },
    "output_format": {"ko": "출력 포맷", "en": "Output format"},
    # --- stem model group ---
    "stem_group": {"ko": "스템 모델", "en": "Stem model"},
    "stem_model": {"ko": "스템 모델", "en": "Stem model"},
    "stem_model_desc": {
        "ko": (
            "입력 파일을 악기별 스템으로 분리할 때 사용하는 모델입니다. "
            "선택한 모델의 가중치는 처음 사용할 때 1회 자동 다운로드되며"
            "(인터넷 필요), 이후에는 캐시에서 오프라인으로 동작합니다."
        ),
        "en": (
            "Model used to separate the input file into instrument stems. "
            "The chosen model downloads its weights once on first use "
            "(internet required); afterwards it runs offline from cache."
        ),
    },
    "stems_to_keep": {"ko": "저장할 스템", "en": "Stems to keep"},
    "stems_to_keep_desc": {
        "ko": "입력 파일에서 선택한 스템을 분리한 음원을 각각 생성합니다.",
        "en": "Creates a separate audio file for each selected stem.",
    },
    # --- mix-minus group ---
    "minus_group": {
        "ko": "특정 악기 제외 음원 생성",
        "en": "Create a mix with chosen instruments removed",
    },
    "minus_desc": {
        "ko": "선택한 스템을 제외하고 믹스한 새로운 음원을 생성합니다.",
        "en": "Creates a new mix with the selected stems removed.",
    },
    "minus_tip": {
        "ko": "본인이 연주(또는 노래)할 파트를 체크하면 그 파트가 빠진 반주가 생깁니다",
        "en": "Check the part you'll play/sing to remove it from the mix",
    },
    "minus_stems_label": {"ko": "제외할 스템", "en": "Stems to remove"},
    # --- drum split group ---
    "drum_group": {"ko": "드럼 분리", "en": "Drum split"},
    "drum_model": {"ko": "드럼 모델", "en": "Drum model"},
    "drum_model_desc": {
        "ko": (
            "드럼 스템을 킥·스네어 등 조각으로 나눌 때 사용하는 모델입니다. "
            "선택한 모델의 가중치는 처음 사용할 때 1회 자동 다운로드되며"
            "(인터넷 필요), 이후에는 캐시에서 오프라인으로 동작합니다."
        ),
        "en": (
            "Model used to split the drums stem into kit pieces. "
            "The chosen model downloads its weights once on first use "
            "(internet required); afterwards it runs offline from cache."
        ),
    },
    "drum_desc": {
        "ko": (
            "드럼 스템을 킥/스네어 등 조각으로 나눕니다. "
            "드럼 분리를 선택한 경우에만 사용됩니다."
        ),
        "en": (
            "Splits the drums stem into kit pieces; "
            "used only when drum split is enabled."
        ),
    },
    "keep_drums": {"ko": "드럼 스템 유지", "en": "Keep drums stem"},
    "keep_drums_tip": {
        "ko": (
            "드럼 분리 시, 조각(킥·스네어 등) 외에 드럼 전체 스템 파일도 함께 "
            "저장합니다. 끄면 조각들만 남습니다."
        ),
        "en": (
            "When drum split is on, also save the full drums stem alongside the "
            "kit pieces; when off, only the pieces are kept."
        ),
    },
    # --- other group ---
    "other_group": {"ko": "기타", "en": "Other"},
    "device": {"ko": "장치", "en": "Device"},
    "device_tip": {
        "ko": (
            "연산에 사용할 장치입니다. auto는 CUDA(NVIDIA)→Apple 실리콘 MPS→CPU "
            "순으로 자동 선택합니다(인텔 맥은 CPU). 없는 장치를 직접 고르면 "
            "오류가 납니다."
        ),
        "en": (
            "Compute device. auto picks CUDA (NVIDIA) → Apple-Silicon MPS → CPU "
            "(Intel Macs use CPU); selecting an unavailable device is an error."
        ),
    },
    "overwrite": {"ko": "덮어쓰기", "en": "Overwrite"},
    "overwrite_tip": {
        "ko": "결과 폴더에 같은 이름의 파일이 이미 있으면 덮어씁니다. 끄면 기존 파일은 건너뜁니다.",
        "en": "Overwrite output files that already exist; when off, existing files are skipped.",
    },
    "verbose": {"ko": "자세히", "en": "Verbose"},
    "verbose_tip": {
        "ko": "처리 과정을 더 자세한 로그로 표시합니다.",
        "en": "Show more detailed processing logs.",
    },
    # --- actions ---
    "run": {"ko": "분리 시작", "en": "Run"},
    "open_output": {"ko": "출력 폴더 열기", "en": "Open output folder"},
    # --- dialogs ---
    "dlg_choose_audio": {"ko": "오디오 파일 선택", "en": "Choose audio file"},
    "dlg_choose_output": {"ko": "출력 폴더 선택", "en": "Choose output folder"},
    "filter_audio": {"ko": "오디오", "en": "Audio"},
    "filter_all": {"ko": "모든 파일", "en": "All files"},
    # --- log / status messages ---
    "msg_need_url": {
        "ko": "유튜브/URL 링크를 먼저 입력하세요.",
        "en": "Please paste a URL first.",
    },
    "msg_need_file": {
        "ko": "입력 파일을 먼저 선택하세요.",
        "en": "Please choose an input file first.",
    },
    "msg_need_stem": {
        "ko": "최소 한 개의 스템을 선택하세요.",
        "en": "Select at least one stem.",
    },
    "msg_output": {"ko": "출력 폴더", "en": "output"},
    "msg_done": {"ko": "완료", "en": "done"},
    "msg_exit_code": {"ko": "종료 코드", "en": "exit code"},
    "msg_error": {"ko": "오류", "en": "error"},
}


class Translator:
    """Holds the active UI language and resolves keys to display strings."""

    def __init__(self, lang: str = DEFAULT_LANG) -> None:
        self.lang = lang if lang in LANG_CODES else DEFAULT_LANG

    def t(self, key: str) -> str:
        """Translate a string key; fall back to Korean, then the key itself."""
        entry = _STRINGS.get(key)
        if entry is None:
            return key  # surface a missing key instead of raising
        return entry.get(self.lang) or entry.get(DEFAULT_LANG) or key

    def pick(self, bilingual: str) -> str:
        """Pick one half out of a ``"Korean / English"`` registry string.

        Splits on the FIRST ``" / "`` only, matching the project convention
        (English halves may contain slashes, but never ``" / "``). A string
        without the separator is returned unchanged.
        """
        ko, sep, en = bilingual.partition(_BILINGUAL_SEP)
        if not sep:
            return bilingual
        return en if self.lang == "en" else ko

    def set_lang(self, lang: str) -> bool:
        """Switch language; return True if it actually changed."""
        if lang not in LANG_CODES or lang == self.lang:
            return False
        self.lang = lang
        return True

    # ---- persistence (QSettings) -------------------------------------------

    @classmethod
    def load(cls) -> "Translator":
        stored = QSettings().value(_SETTINGS_KEY, DEFAULT_LANG)
        return cls(str(stored) if stored is not None else DEFAULT_LANG)

    def save(self) -> None:
        QSettings().setValue(_SETTINGS_KEY, self.lang)
