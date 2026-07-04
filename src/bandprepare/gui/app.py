"""Main window, Options builder, and ``main()`` entry point.

The UI is Korean by default; the user can switch to English from the Settings
menu (see :mod:`bandprepare.gui.i18n`). The window only gathers state and
displays progress; all audio work happens in :mod:`bandprepare.gui.worker` on a
background thread.
"""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, QThread, QUrl
from PySide6.QtGui import QActionGroup, QColor, QDesktopServices, QIcon, QPainter, QPalette
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QTextBrowser,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from .. import audio
from .._frozen_mp import configure_multiprocessing
from .._frozen_streams import configure_std_streams
from .._ssl_certs import configure_ssl_cert_file
from ..cli import default_output_dir
from ..device import VALID_CHOICES
from ..pipeline import Options
from ..separation import registry
from .i18n import LANGUAGES, Translator
from .licenses import render_html as render_licenses_html
from .worker import Worker

# Audio extensions accepted via drag-and-drop / file dialog. Decoding ultimately
# relies on ffmpeg for compressed formats; SUPPORTED_FORMATS covers outputs.
_AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".aiff", ".aif")
# Comma-separated, dot-less list for the "입력 파일" help (e.g. "wav, mp3, …").
_AUDIO_EXTS_LABEL = ", ".join(ext.lstrip(".") for ext in _AUDIO_EXTS)


# Small "info" glyph shown to the LEFT of a heading/label; click it to reveal
# that section's description (see _HelpButton).
_INFO_MARK = "ⓘ"

# Gap between a label's ⓘ slot and its text (see _labeled). Body rows are
# indented by (slot width + this) so their content lines up under the label text.
_LABEL_SLOT_GAP = 4

# Each section is drawn as a distinct card: a base-coloured panel with a rounded
# border, so it stands out from the window background. Palette roles keep it
# theme-aware (light/dark). Applied to the group boxes only, so their child
# widgets sit transparently on top.
_SECTION_QSS = (
    "QGroupBox {"
    " background-color: palette(base);"
    " border: 1px solid palette(mid);"
    " border-radius: 6px;"
    "}"
)


def _tip(text: str) -> str:
    """Wrap help text as rich text so Qt word-wraps it and honours line breaks.

    Qt does NOT wrap plain-text tooltips, so a long one gets clipped. Wrapping
    it as rich text (any HTML tag) makes Qt word-wrap it; newlines become
    ``<br>`` so multi-line help (e.g. a per-model list) renders as separate
    lines. ``text`` is already a single language (the split happens upstream).
    """
    return "<div>" + html.escape(text).replace("\n", "<br>") + "</div>"


class _NoScrollComboBox(QComboBox):
    """A combo box whose selection never changes on mouse-wheel scroll.

    Qt's default rolls the current item when the wheel turns while the box is
    merely hovered, so scrolling the form past a dropdown silently changes a
    setting. We drop the wheel event (leaving it un-accepted so it bubbles to the
    parent, letting the surrounding scroll area scroll instead) — the value then
    only changes on click or keyboard, which is what users expect.
    """

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt override
        event.ignore()


class _HelpButton(QToolButton):
    """A small ``ⓘ`` button that reveals its help text on click, not hover.

    Clicking pops the description as a tooltip anchored just under the icon; it
    stays while the pointer is over the icon and dismisses when it leaves. The
    help text comes from ``help_provider()``, evaluated at click time, so it
    always reflects the current language and UI state (e.g. input mode).
    """

    def __init__(self, help_provider=None) -> None:
        super().__init__()
        self.setText(_INFO_MARK)
        self.setAutoRaise(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        # Bigger, bold and in the full text colour so the click-for-help icon
        # actually stands out (the subdued grey was easy to miss).
        # Explicit color makes the icon stand out, but a stylesheet color also
        # overrides Qt's automatic disabled dimming — so add a :disabled rule to
        # grey it out with its section (else it looks clickable while disabled).
        self.setStyleSheet(
            "QToolButton { border: none; color: palette(text);"
            " font-size: 16px; font-weight: bold; }"
            "QToolButton:disabled { color: palette(mid); }"
        )
        self._help_provider = help_provider or (lambda: "")
        self.clicked.connect(self._reveal)

    @property
    def _help(self) -> str:
        """Current help text (evaluated live); handy for introspection/tests."""
        return self._help_provider()

    def _reveal(self) -> None:
        # Anchor under the icon; the rect keeps it up while the pointer stays on
        # the button so a click reliably shows it (a hover tip would need hover).
        QToolTip.showText(
            self.mapToGlobal(QPoint(0, self.height())),
            _tip(self._help_provider()),
            self,
            self.rect(),
        )


class _ToggleSwitch(QAbstractButton):
    """A small iOS-style on/off switch used to enable/disable a section.

    A drop-in for the section-gate ``QCheckBox``: being a checkable
    ``QAbstractButton`` it exposes the same ``toggled`` / ``isChecked`` /
    ``setChecked`` API, so callers and tests are unchanged. It just paints a
    rounded track + knob — off is grey with the knob left, on uses the palette
    highlight with the knob right — which reads as on/off far more clearly than
    a bare checkbox.
    """

    _TRACK_W = 40
    _TRACK_H = 22

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.toggled.connect(self.update)  # repaint when the state flips

    def sizeHint(self) -> QSize:
        return QSize(self._TRACK_W, self._TRACK_H)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt override
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(0.4)

        w, h = self._TRACK_W, self._TRACK_H
        x = (self.width() - w) / 2.0
        y = (self.height() - h) / 2.0
        radius = h / 2.0
        pal = self.palette()
        on = self.isChecked()

        track = pal.color(QPalette.ColorRole.Highlight if on else QPalette.ColorRole.Mid)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(QRectF(x, y, w, h), radius, radius)

        margin = 2.0
        knob_d = h - 2 * margin
        knob_x = x + w - knob_d - margin if on else x + margin
        p.setBrush(QColor("white"))
        p.drawEllipse(QRectF(knob_x, y + margin, knob_d, knob_d))


def build_options(
    *,
    input_path: Path | None,
    output_dir: Path | None,
    stem_model: str,
    drum_model: str,
    stems: list[str],
    minus: list[str],
    fmt: str,
    device_choice: str,
    drum_split: bool,
    keep_drums_stem: bool,
    overwrite: bool,
    verbose: bool,
    source_url: str | None = None,
    cookies_from_browser: str | None = None,
) -> Options:
    """Build an :class:`Options` from plain UI state (no widgets involved).

    Kept pure so it can be unit-tested without a display. The window calls this
    with values read from its widgets. For a URL input ``input_path`` (and,
    optionally, ``output_dir``) is None — the worker fills them in after the
    download.
    """
    return Options(
        input_path=Path(input_path) if input_path is not None else None,
        output_dir=Path(output_dir) if output_dir is not None else None,
        stems=list(stems),
        fmt=fmt,
        device_choice=device_choice,
        stem_model=stem_model,
        drum_model=drum_model,
        drum_split=drum_split,
        keep_drums_stem=keep_drums_stem,
        overwrite=overwrite,
        verbose=verbose,
        minus=list(minus),
        source_url=source_url,
        cookies_from_browser=cookies_from_browser or None,
    )


class MainWindow(QMainWindow):
    """Top-level window: pick a file + options, run, watch progress."""

    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)

        self._i18n = Translator.load()
        # (setter, key) pairs re-applied on every language change; each entry is
        # a widget's text setter bound to a string key in the translation table.
        # (ⓘ help buttons need no registration — they read their text live.)
        self._translatables: list[tuple] = []

        self._thread: QThread | None = None
        self._worker: Worker | None = None
        self._last_output_dir: Path | None = None
        self._stem_checks: dict[str, QCheckBox] = {}
        self._minus_checks: dict[str, QCheckBox] = {}
        # Every _labeled() container, so all form label columns can be sized to
        # one shared width → fields start at the same x across all sections.
        self._label_cols: list[QWidget] = []

        self._tr(self.setWindowTitle, "window_title")
        self._build_menu()
        self._build_ui()
        self._populate_models()
        self._rebuild_stem_widgets()
        self._update_drum_controls_enabled()
        self._on_input_mode_changed()  # set initial file/URL row visibility
        self._align_label_columns()    # unify label-column width now labels exist

    # ---- translation --------------------------------------------------------

    def _tr(self, setter, key: str) -> None:
        """Register a text setter + key, and apply it now in the active language.

        Every static piece of UI text goes through here so a single
        :meth:`_retranslate` pass can switch the whole window's language.
        """
        self._translatables.append((setter, key))
        setter(self._i18n.t(key))

    def _retranslate(self) -> None:
        """Re-apply every registered string in the currently active language."""
        for setter, key in self._translatables:
            setter(self._i18n.t(key))
        # Label widths change with the language, so re-equalize the columns.
        self._align_label_columns()

    _UNBOUNDED_W = 16_777_215  # Qt's QWIDGETSIZE_MAX — clears a fixed-width cap
    _LABEL_COL_PAD = 16        # gap after the longest label so its field isn't hugged

    def _align_label_columns(self) -> None:
        """Give every form label the same width so all fields start at one x.

        Each section is its own QFormLayout, so without this each form sizes its
        label column to its own longest label and the field columns drift apart.
        Widths are recomputed (not hard-coded) so KO and EN each align tightly, and
        padded so even the longest label (the checkbox rows) keeps a gap before its
        field instead of the checkboxes butting against the label text.
        """
        cols = getattr(self, "_label_cols", None)
        if not cols:
            return
        for c in cols:  # drop any prior fixed width before measuring natural size
            c.setMinimumWidth(0)
            c.setMaximumWidth(self._UNBOUNDED_W)
        width = max(c.sizeHint().width() for c in cols) + self._LABEL_COL_PAD
        for c in cols:
            c.setFixedWidth(width)

    def showEvent(self, event) -> None:  # noqa: N802 (Qt override)
        """Re-align columns once the window is shown.

        The first alignment runs in __init__ before the window is polished, so on
        styles that resolve fonts/metrics only at show time (e.g. native macOS)
        the label widths measured there are wrong. Recomputing here uses the real
        on-screen metrics.
        """
        super().showEvent(event)
        self._align_label_columns()

    def _set_language(self, lang: str) -> None:
        if self._i18n.set_lang(lang):
            self._i18n.save()
            self._retranslate()

    def _build_menu(self) -> None:
        self._settings_menu = settings_menu = self.menuBar().addMenu("")
        self._tr(settings_menu.setTitle, "menu_settings")
        lang_menu = settings_menu.addMenu("")
        self._tr(lang_menu.setTitle, "menu_language")

        group = QActionGroup(self)
        group.setExclusive(True)
        for code, endonym in LANGUAGES:
            action = lang_menu.addAction(endonym)  # endonym shown as-is
            action.setCheckable(True)
            action.setChecked(code == self._i18n.lang)
            action.triggered.connect(lambda _checked, c=code: self._set_language(c))
            group.addAction(action)

        # Open-source attribution (libraries + model weights) — its own entry
        # under Settings, opening a scrollable notice with clickable source links.
        settings_menu.addSeparator()
        self._licenses_action = settings_menu.addAction("")
        self._tr(self._licenses_action.setText, "menu_licenses")
        self._licenses_action.triggered.connect(self._show_licenses)

    def _build_licenses_dialog(self) -> QDialog:
        """The Settings → licenses notice as a modal dialog (not yet shown).

        Split out from :meth:`_show_licenses` so it can be built and inspected
        without the blocking ``exec()``. The component list is language-neutral;
        the headings come from the active language, so the dialog reflects it.
        """
        t = self._i18n.t
        dlg = QDialog(self)
        dlg.setWindowTitle(t("licenses_title"))
        dlg.resize(560, 560)
        layout = QVBoxLayout(dlg)

        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)  # source links open in the system browser
        browser.setHtml(
            render_licenses_html(
                intro=t("licenses_intro"),
                libs_header=t("licenses_libs_header"),
                models_header=t("licenses_models_header"),
                note=t("licenses_note"),
            )
        )
        layout.addWidget(browser)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText(t("dlg_close"))
        buttons.rejected.connect(dlg.reject)
        buttons.accepted.connect(dlg.accept)
        layout.addWidget(buttons)
        return dlg

    def _show_licenses(self) -> None:
        self._build_licenses_dialog().exec()

    @staticmethod
    def _left_form(parent: QWidget | None = None) -> QFormLayout:
        """A QFormLayout with LEFT-aligned labels (macOS defaults to right).

        Left alignment lines the labels up by their left edge; the field column
        still starts at one shared x (label-column width), so every row's input
        begins at the same position regardless of label length.
        """
        form = QFormLayout(parent) if parent is not None else QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        # A form set on a QWidget (e.g. the gated minus/drum bodies) otherwise
        # picks up the style's default layout margin, shifting its column right of
        # the sibling forms; zero it so every section's label column starts at one x.
        form.setContentsMargins(0, 0, 0, 0)
        # macOS style defaults to FieldsStayAtSizeHint, so bare fields (the URL /
        # output QLineEdits) keep their narrow sizeHint and clip long placeholders.
        # Grow every non-fixed field to fill the column so inputs align at the
        # right edge and nothing truncates (cross-platform-consistent).
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        return form

    def _help_button(self, builder) -> _HelpButton:
        """A click-to-reveal ``ⓘ`` button; ``builder()`` yields its help live.

        Fixed to the shared slot width so real ⓘ icons and blank spacers line up
        in one column (see :meth:`_labeled`).
        """
        btn = _HelpButton(builder)
        btn.setFixedWidth(self._info_slot_w)
        return btn

    def _labeled(self, label_key: str, help_builder=None) -> QWidget:
        """A label with a leading fixed-width ``ⓘ`` slot: ``[ⓘ|blank] label``.

        The slot holds the click-to-reveal ⓘ button when ``help_builder`` is
        given, else an equal-width blank spacer. That keeps every label's TEXT
        aligned in one column — whether or not the row has help — while the ⓘ
        icons form their own column to the left. Text (and help) track language.
        """
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(_LABEL_SLOT_GAP)
        if help_builder is not None:
            slot: QWidget = self._help_button(help_builder)
        else:
            slot = QWidget()
            slot.setFixedWidth(self._info_slot_w)
        row.addWidget(slot)
        label = QLabel()
        self._tr(label.setText, label_key)
        row.addWidget(label)
        self._label_cols.append(container)  # shared-width column (see _align_label_columns)
        return container

    def _check_row(self, form: QFormLayout, text_key: str, help_builder=None) -> QCheckBox:
        """Add a labelled checkbox as a form row: ``[ⓘ|blank] text   ☐``.

        The text lives in the label (shared label column, with its optional
        click-ⓘ) and the checkbox is the field — text-less — so its box lines up
        under the combos and the multi-checkbox rows instead of hugging the text.
        Returns the checkbox.
        """
        check = QCheckBox()  # no text: the label carries it so the box sits in the field column
        # Wrap in an HBox and pin the box to the row's vertical center; without the
        # explicit AlignVCenter the field sits ~2px high of the label (the label
        # column is taller because of the ⓘ button).
        field = QHBoxLayout()
        field.setContentsMargins(0, 0, 0, 0)
        field.addWidget(check, 0, Qt.AlignmentFlag.AlignVCenter)
        field.addStretch(1)
        form.addRow(self._labeled(text_key, help_builder), field)
        return check

    def _section_header(
        self, group_layout: QVBoxLayout, title_key: str, *, help_builder=None, gated=False
    ):
        """One consistent header for EVERY section, placed inside the group box.

        Layout: ``[ⓘ|blank] title [checkbox?] …`` — a reserved ⓘ slot (real icon
        when ``help_builder`` is given, else a blank spacer), a bold title, and
        (for a ``gated`` section) an enable checkbox directly to the title's
        right. Using this everywhere makes all headers share one font, one left
        position and one background — instead of some using the native QGroupBox
        frame title (smaller, on the border) and others an inline label. Returns
        the gating checkbox when ``gated``, else ``None``.

        A horizontal rule is added right below the header to separate it from
        the body content the caller adds next.
        """
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(4)
        if help_builder is not None:
            slot: QWidget = self._help_button(help_builder)
        else:
            slot = QWidget()
            slot.setFixedWidth(self._info_slot_w)
        header.addWidget(slot)
        title = QLabel()
        title.setStyleSheet("font-weight: bold;")
        self._tr(title.setText, title_key)
        header.addWidget(title)
        header.addStretch(1)  # push a gated toggle out to the right edge (title stays left)
        check = None
        if gated:
            check = _ToggleSwitch()  # clearer on/off affordance than a checkbox
            header.addWidget(check)
        group_layout.addLayout(header)

        rule = QFrame()
        rule.setFrameShape(QFrame.Shape.HLine)
        rule.setFrameShadow(QFrame.Shadow.Sunken)
        group_layout.addWidget(rule)
        return check

    def _model_help(self, general_key: str | None, models: dict) -> str:
        """Help text listing each model + its (language-split) description.

        Optionally prefixed by a general blurb (``general_key``). Used for the
        ``ⓘ`` next to a model selector so the per-model notes are one click away
        without opening the dropdown.
        """
        lines: list[str] = []
        if general_key:
            lines.append(self._i18n.t(general_key))
            lines.append("")
        for info in models.values():
            desc = self._i18n.pick(info.description) if info.description else ""
            # First-run download size — language-neutral, appended so each model's
            # weight footprint sits next to its description (the general blurb above
            # explains the download happens once).
            size = f" (≈{info.download_mb} MB)" if info.download_mb else ""
            head = f"• {info.display}: {desc}" if desc else f"• {info.display}"
            lines.append(head + size)
        return "\n".join(lines)

    # ---- UI construction ----------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setSpacing(10)  # a little air between the section cards
        # Give every section card its distinct background + border (see QSS). The
        # rule targets QGroupBox only, so child widgets stay transparent on top.
        central.setStyleSheet(_SECTION_QSS)
        # Shared width for the leading ⓘ slot on every label (real icon or blank
        # spacer), measured from a probe so label texts align in one column.
        self._info_slot_w = _HelpButton().sizeHint().width()
        # Left indent for body rows (checkboxes) so their content lines up under
        # the label-text column, past the ⓘ slot — not under the ⓘ icons.
        self._body_indent = self._info_slot_w + _LABEL_SLOT_GAP

        # --- 입출력 파일 / Input & output files -------------------------------
        io_group = QGroupBox()
        io_outer = QVBoxLayout(io_group)
        self._section_header(io_outer, "io_group")
        self._io_form = io_form = self._left_form()
        io_outer.addLayout(io_form)

        # Input source is file XOR URL: a pair of radios picks one mode and the
        # other mode's row is hidden, so only the active input is ever filled.
        self._file_radio = QRadioButton()
        self._url_radio = QRadioButton()
        self._tr(self._file_radio.setText, "file_radio")
        self._tr(self._url_radio.setText, "url_radio")
        self._url_radio.setChecked(True)  # YouTube link is the default input mode
        self._input_mode = QButtonGroup(self)
        self._input_mode.addButton(self._file_radio)
        self._input_mode.addButton(self._url_radio)
        self._file_radio.toggled.connect(self._on_input_mode_changed)
        mode_row = QHBoxLayout()
        mode_row.addWidget(self._file_radio)
        mode_row.addWidget(self._url_radio)
        mode_row.addStretch(1)
        io_form.addRow(self._labeled("input_mode"), mode_row)

        self._input_edit = QLineEdit()
        self._tr(self._input_edit.setPlaceholderText, "input_empty")
        self._input_edit.setReadOnly(True)
        choose_file = QPushButton()
        self._tr(choose_file.setText, "choose_file")
        choose_file.clicked.connect(self._choose_file)
        self._file_row = in_row = QHBoxLayout()
        in_row.addWidget(self._input_edit, 1)
        in_row.addWidget(choose_file)
        io_form.addRow(
            self._labeled(
                "input_file",
                lambda: (
                    f"{self._i18n.t('input_ph')}\n\n"
                    f"{self._i18n.t('input_formats')}: {_AUDIO_EXTS_LABEL}"
                ),
            ),
            in_row,
        )

        # YouTube / URL input. Shown only in URL mode; the worker downloads the
        # audio first, then runs the normal pipeline over the saved file. The
        # download/output-folder behaviour is explained in the label's tooltip.
        self._url_edit = QLineEdit()
        self._tr(self._url_edit.setPlaceholderText, "url_ph")
        io_form.addRow(
            self._labeled("url_label", lambda: self._i18n.t("url_hint")),
            self._url_edit,
        )

        # Optional cookies for the URL fetch: pick a logged-in browser to get past
        # YouTube's "sign in / not a bot" gate. Item data is the yt-dlp browser id
        # ("" = none); the browser names are proper nouns shown as-is. URL mode only.
        self._cookie_combo = _NoScrollComboBox()
        self._cookie_combo.addItem("", "")  # index 0 = "none"; text set + retranslated
        self._tr(lambda t: self._cookie_combo.setItemText(0, t), "cookie_none")
        for _browser in ("Chrome", "Safari", "Firefox", "Edge", "Brave",
                         "Chromium", "Opera", "Vivaldi", "Whale"):
            self._cookie_combo.addItem(_browser, _browser.lower())
        io_form.addRow(
            self._labeled("cookie_label", lambda: self._i18n.t("cookie_hint")),
            self._cookie_combo,
        )

        self._output_edit = QLineEdit()
        self._tr(self._output_edit.setPlaceholderText, "output_empty")
        choose_folder = QPushButton()
        self._tr(choose_folder.setText, "choose_folder")
        choose_folder.clicked.connect(self._choose_folder)
        out_row = QHBoxLayout()
        out_row.addWidget(self._output_edit, 1)
        out_row.addWidget(choose_folder)
        # The ⓘ help is mode-dependent (empty-output default differs by mode); the
        # builder reads the current mode at click time.
        io_form.addRow(
            self._labeled(
                "output_folder",
                lambda: self._i18n.t(
                    "out_ph_file" if self._file_radio.isChecked() else "out_ph_url"
                ),
            ),
            out_row,
        )

        self._fmt_combo = _NoScrollComboBox()
        self._fmt_combo.addItems(list(audio.SUPPORTED_FORMATS))
        io_form.addRow(self._labeled("output_format"), self._fmt_combo)
        root.addWidget(io_group)

        # --- 스템 모델 / Stem model -------------------------------------------
        stem_group = QGroupBox()
        stem_box = QVBoxLayout(stem_group)
        self._section_header(stem_box, "stem_group")
        stem_form = self._left_form()
        self._stem_combo = _NoScrollComboBox()
        self._stem_combo.currentIndexChanged.connect(self._on_stem_model_changed)
        stem_form.addRow(
            self._labeled(
                "stem_model",
                lambda: self._model_help("stem_model_desc", registry.STEM_MODELS),
            ),
            self._stem_combo,
        )
        # "저장할 스템": label + its checkboxes on ONE row — the checkboxes sit in
        # the field column to the right of the label, aligned with the model combo
        # above (no wrap to a separate line). The set is (re)built per model into
        # _stems_layout, whose trailing stretch keeps the boxes left-packed.
        self._stems_layout = QHBoxLayout()
        self._stems_layout.setContentsMargins(0, 0, 0, 0)
        stem_form.addRow(
            self._labeled("stems_to_keep", lambda: self._i18n.t("stems_to_keep_desc")),
            self._stems_layout,
        )
        stem_box.addLayout(stem_form)
        root.addWidget(stem_group)

        # --- 마이너스원 / Mix-minus -------------------------------------------
        # Gated section: the header checkbox (right side) turns it on; the body
        # is only enabled while it's checked. Unchecked → "no mix-minus output".
        self._minus_group = QGroupBox()
        minus_box = QVBoxLayout(self._minus_group)
        self._minus_check = self._section_header(
            minus_box,
            "minus_group",
            help_builder=lambda: f'{self._i18n.t("minus_desc")}\n\n{self._i18n.t("minus_tip")}',
            gated=True,
        )
        self._minus_body = QWidget()
        # "제외할 스템" label + its checkboxes on ONE row — same form-row style as
        # 저장할 스템 above (checkboxes in the field column, right of the label).
        # The section header already carries the ⓘ help, so the label has none.
        minus_form = self._left_form(self._minus_body)
        self._minus_layout = QHBoxLayout()
        self._minus_layout.setContentsMargins(0, 0, 0, 0)
        minus_form.addRow(self._labeled("minus_stems_label"), self._minus_layout)
        minus_box.addWidget(self._minus_body)
        self._minus_check.toggled.connect(self._minus_body.setEnabled)
        self._minus_body.setEnabled(False)  # matches the unchecked default
        root.addWidget(self._minus_group)

        # --- 드럼 분리 / Drum split -------------------------------------------
        # Gated section: drum model + keep-drums live in the body, enabled only
        # while the header checkbox is on; turning it on auto-checks keep-drums.
        self._drum_group = QGroupBox()
        drum_box = QVBoxLayout(self._drum_group)
        self._drum_check = self._section_header(
            drum_box,
            "drum_group",
            help_builder=lambda: self._i18n.t("drum_desc"),
            gated=True,
        )
        self._drum_check.toggled.connect(self._on_drum_split_toggled)
        self._drum_body = QWidget()
        drum_body_box = QVBoxLayout(self._drum_body)
        drum_body_box.setContentsMargins(0, 0, 0, 0)
        drum_form = self._left_form()
        self._drum_combo = _NoScrollComboBox()
        drum_form.addRow(
            self._labeled(
                "drum_model",
                lambda: self._model_help("drum_model_desc", registry.DRUM_MODELS),
            ),
            self._drum_combo,
        )
        # Keep-drums as a row in the SAME form as the drum model, so its checkbox
        # lines up with the drum-model combo (and every other field column).
        self._keep_drums_check = self._check_row(
            drum_form, "keep_drums", lambda: self._i18n.t("keep_drums_tip")
        )
        self._keep_drums_check.setChecked(True)
        drum_body_box.addLayout(drum_form)
        drum_box.addWidget(self._drum_body)
        self._drum_check.toggled.connect(self._drum_body.setEnabled)
        self._drum_body.setEnabled(False)  # matches the unchecked default
        root.addWidget(self._drum_group)

        # --- 기타 / Other -------------------------------------------------------
        other_group = QGroupBox()
        other_outer = QVBoxLayout(other_group)
        self._section_header(other_outer, "other_group")

        # Device as a form row so its label lines up with the other sections.
        other_form = self._left_form()
        self._device_combo = _NoScrollComboBox()
        self._device_combo.addItems(list(VALID_CHOICES))
        other_form.addRow(
            self._labeled("device", lambda: self._i18n.t("device_tip")),
            self._device_combo,
        )
        # Overwrite / verbose as form rows too, so their boxes align with the
        # device combo (and every other field column) instead of hugging the text.
        self._overwrite_check = self._check_row(
            other_form, "overwrite", lambda: self._i18n.t("overwrite_tip")
        )
        self._verbose_check = self._check_row(
            other_form, "verbose", lambda: self._i18n.t("verbose_tip")
        )
        other_outer.addLayout(other_form)
        root.addWidget(other_group)

        # Run + open-output buttons.
        action_row = QHBoxLayout()
        self._run_btn = QPushButton()
        self._tr(self._run_btn.setText, "run")
        self._run_btn.clicked.connect(self._on_run)
        self._open_btn = QPushButton()
        self._tr(self._open_btn.setText, "open_output")
        self._open_btn.setEnabled(False)
        self._open_btn.clicked.connect(self._open_output)
        action_row.addWidget(self._run_btn)
        action_row.addWidget(self._open_btn)
        root.addLayout(action_row)

        # Progress + log.
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        root.addWidget(self._progress)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMinimumHeight(120)
        root.addWidget(self._log, 1)

        # Wrap everything in a vertical scroll area so a short window (or one
        # taller than the screen) can still reach the progress bar + log at the
        # bottom. widgetResizable keeps the content at the viewport width, so it
        # only ever scrolls vertically.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Always show the vertical scrollbar so users can tell there's more
        # content below. AlwaysOn alone isn't enough on macOS (its native overlay
        # bar stays translucent until you scroll), so style it into a solid,
        # always-visible bar with QSS. The selector only touches the scrollbar.
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scroll.setStyleSheet(
            "QScrollBar:vertical { width: 14px; margin: 0px;"
            " background: palette(alternate-base); }"
            "QScrollBar::handle:vertical { background: palette(mid);"
            " min-height: 40px; border-radius: 5px; margin: 2px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical"
            " { background: transparent; }"
        )
        scroll.setWidget(central)
        self.setCentralWidget(scroll)
        self.setMinimumSize(520, 400)
        self.resize(700, 820)

    def _populate_models(self) -> None:
        # Items carry the model id as data; per-model descriptions live in the
        # click-ⓘ next to each selector, so the combos carry no hover tooltips.
        for info in registry.STEM_MODELS.values():
            self._stem_combo.addItem(info.display, info.id)
        idx = self._stem_combo.findData(registry.DEFAULT_STEM_MODEL)
        if idx >= 0:
            self._stem_combo.setCurrentIndex(idx)

        for info in registry.DRUM_MODELS.values():
            self._drum_combo.addItem(info.display, info.id)
        idx = self._drum_combo.findData(registry.DEFAULT_DRUM_MODEL)
        if idx >= 0:
            self._drum_combo.setCurrentIndex(idx)

    # ---- dynamic stem / minus widgets --------------------------------------

    def _current_stem_id(self) -> str:
        data = self._stem_combo.currentData()
        return data if data is not None else registry.DEFAULT_STEM_MODEL

    def _rebuild_stem_widgets(self) -> None:
        """Regenerate stem + mix-minus checkboxes for the selected stem model."""
        stems = registry.resolve_stem(self._current_stem_id()).output_stems

        for layout, store in (
            (self._stems_layout, self._stem_checks),
            (self._minus_layout, self._minus_checks),
        ):
            while layout.count():
                item = layout.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()
            store.clear()

        for name in stems:
            keep = QCheckBox(name)
            keep.setLayoutDirection(Qt.LayoutDirection.RightToLeft)  # box right of text
            keep.setChecked(True)  # keep all stems by default
            self._stems_layout.addWidget(keep, 0, Qt.AlignmentFlag.AlignVCenter)
            self._stem_checks[name] = keep

            minus = QCheckBox(name)
            minus.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
            minus.setChecked(False)  # remove nothing by default
            self._minus_layout.addWidget(minus, 0, Qt.AlignmentFlag.AlignVCenter)
            self._minus_checks[name] = minus

        self._stems_layout.addStretch(1)
        self._minus_layout.addStretch(1)

    def _on_stem_model_changed(self) -> None:
        self._rebuild_stem_widgets()
        self._update_drum_controls_enabled()

    def _model_has_drums(self) -> bool:
        return "drums" in registry.resolve_stem(self._current_stem_id()).output_stems

    def _update_drum_controls_enabled(self) -> None:
        """The drum-split group is only meaningful when the model emits 'drums'."""
        self._drum_group.setEnabled(self._model_has_drums())

    def _on_drum_split_toggled(self, checked: bool) -> None:
        # 드럼 분리를 켜면 드럼 스템 유지는 자동 on / drum split on → keep-drums auto-on.
        if checked:
            self._keep_drums_check.setChecked(True)

    # ---- file / folder selection -------------------------------------------

    def _choose_file(self) -> None:
        pattern = " ".join(f"*{ext}" for ext in _AUDIO_EXTS)
        t = self._i18n.t
        path, _ = QFileDialog.getOpenFileName(
            self,
            t("dlg_choose_audio"),
            "",
            f"{t('filter_audio')} ({pattern});;{t('filter_all')} (*)",
        )
        if path:
            self._set_input(path)

    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, self._i18n.t("dlg_choose_output")
        )
        if path:
            self._output_edit.setText(path)

    def _set_input(self, path: str) -> None:
        # A dropped/chosen file implies file mode; switch to it so the file is
        # unambiguously the active input.
        self._file_radio.setChecked(True)
        self._input_edit.setText(path)
        # Pre-fill the output folder from the input filename.
        self._output_edit.setText(str(default_output_dir(path)))

    def _on_input_mode_changed(self, *_) -> None:
        """Show only the active input's row and clear the inactive one."""
        file_mode = self._file_radio.isChecked()
        self._io_form.setRowVisible(self._file_row, file_mode)
        self._io_form.setRowVisible(self._url_edit, not file_mode)
        self._io_form.setRowVisible(self._cookie_combo, not file_mode)  # URL-only
        if file_mode:
            self._url_edit.clear()
        else:
            # Leaving file mode: drop the file and its file-derived output so the
            # URL default (title-based folder) applies.
            self._input_edit.clear()
            self._output_edit.clear()

    # ---- drag and drop ------------------------------------------------------

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt override
        mime = event.mimeData()
        if mime.hasUrls() and any(
            Path(u.toLocalFile()).suffix.lower() in _AUDIO_EXTS
            for u in mime.urls()
            if u.isLocalFile()
        ):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt override
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            path = url.toLocalFile()
            if Path(path).suffix.lower() in _AUDIO_EXTS:
                self._set_input(path)
                event.acceptProposedAction()
                return
        event.ignore()

    # ---- run ----------------------------------------------------------------

    def _collect_options(self) -> Options | None:
        # Input is file XOR URL, chosen by the radio; only the active field is read.
        url_mode = self._url_radio.isChecked()
        url_text = self._url_edit.text().strip() if url_mode else ""
        input_text = self._input_edit.text().strip() if not url_mode else ""
        if url_mode and not url_text:
            self._append_log(self._i18n.t("msg_need_url"))
            return None
        if not url_mode and not input_text:
            self._append_log(self._i18n.t("msg_need_file"))
            return None

        stems = [name for name, cb in self._stem_checks.items() if cb.isChecked()]
        if not stems:
            self._append_log(self._i18n.t("msg_need_stem"))
            return None
        # Mix-minus only applies while its section toggle is on.
        minus: list[str] = []
        if self._minus_check.isChecked():
            minus = [name for name, cb in self._minus_checks.items() if cb.isChecked()]

        output_text = self._output_edit.text().strip()

        # Input/output paths differ between a URL (downloaded by the worker) and a
        # local file; everything else is gathered identically above.
        cookies_from_browser: str | None = None
        if url_text:
            # URL takes precedence. input_path is filled by the worker after the
            # download; a blank output → title-based folder under the home dir.
            input_path: Path | None = None
            output_dir: Path | None = Path(output_text) if output_text else None
            source_url: str | None = url_text
            cookies_from_browser = self._cookie_combo.currentData() or None
        else:
            input_path = Path(input_text)
            output_dir = Path(output_text or str(default_output_dir(input_text)))
            source_url = None

        return build_options(
            input_path=input_path,
            output_dir=output_dir,
            source_url=source_url,
            cookies_from_browser=cookies_from_browser,
            stem_model=self._current_stem_id(),
            drum_model=self._drum_combo.currentData() or registry.DEFAULT_DRUM_MODEL,
            stems=stems,
            minus=minus,
            fmt=self._fmt_combo.currentText(),
            device_choice=self._device_combo.currentText(),
            drum_split=self._drum_check.isChecked() and self._model_has_drums(),
            keep_drums_stem=self._keep_drums_check.isChecked(),
            overwrite=self._overwrite_check.isChecked(),
            verbose=self._verbose_check.isChecked(),
        )

    def _on_run(self) -> None:
        if self._thread is not None:
            return  # already running
        opts = self._collect_options()
        if opts is None:
            return

        # For a URL the output folder is only known after the download resolves
        # the title; the worker reports it via the `resolved` signal below.
        self._last_output_dir = opts.output_dir
        self._run_btn.setEnabled(False)
        self._open_btn.setEnabled(False)
        self._progress.setValue(0)
        self._log.clear()

        self._thread = QThread(self)
        self._worker = Worker(opts)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.resolved.connect(self._on_resolved)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._thread.start()

    # ---- worker signal slots -----------------------------------------------

    def _on_progress(self, stage: str, fraction, msg: str) -> None:
        if fraction is not None:
            self._progress.setValue(int(fraction * 100))
        # Model-internal ticks arrive with an empty msg: bar only, no log spam.
        if msg:
            self._append_log(msg)

    def _on_resolved(self, output_dir: str) -> None:
        # URL inputs only: the worker downloaded the audio and now knows the
        # per-song output folder — record it so "open output folder" works.
        self._last_output_dir = Path(output_dir)
        self._append_log(f"{self._i18n.t('msg_output')}: {output_dir}")

    def _on_finished(self, rc: int) -> None:
        if rc == 0:
            self._progress.setValue(100)
            self._append_log(self._i18n.t("msg_done"))
            self._open_btn.setEnabled(self._last_output_dir is not None)
        else:
            self._append_log(f"{self._i18n.t('msg_exit_code')}: {rc}")
        self._teardown_thread()

    def _on_failed(self, message: str) -> None:
        self._append_log(f"{self._i18n.t('msg_error')}: {message}")
        self._teardown_thread()

    def _teardown_thread(self) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait()
            self._thread = None
        self._worker = None
        self._run_btn.setEnabled(True)

    # ---- misc helpers -------------------------------------------------------

    def _append_log(self, msg: str) -> None:
        self._log.appendPlainText(msg)

    def _open_output(self) -> None:
        if self._last_output_dir is not None:
            QDesktopServices.openUrl(
                QUrl.fromLocalFile(str(self._last_output_dir))
            )


def _selftest(app: QApplication, ffmpeg_path: str | None) -> int:
    """Headless packaging smoke test (no event loop, no model downloads).

    Used to verify a frozen (PyInstaller) bundle has every heavy dependency and
    vendored data file wired up — exercising the import + config-read paths that
    a real separation would hit, minus the network/weights. Triggered by
    ``BANDPREPARE_GUI_SELFTEST=1``.
    """
    import importlib

    app.processEvents()
    for mod in ("torch", "torchaudio", "demucs", "soundfile", "imageio_ffmpeg",
                "numpy", "yaml", "yt_dlp", "yt_dlp_ejs"):
        importlib.import_module(mod)
    # URL input (bandprepare/youtube.py): yt-dlp must import from the frozen
    # bundle and our detection helper must work without a display/network.
    from ..youtube import is_url

    assert is_url("https://youtu.be/dQw4w9WgXcQ") and not is_url("song.mp3")
    # Bundled drum backend must import and find its vendored YAML config.
    from ..separation import registry
    from ..separation.mdx23c import _load_config

    registry.format_table()
    _load_config()

    # BS-RoFormer (Phase 5a) and Mel-Band RoFormer (Phase 5b) are both bundled:
    # the vendored models must import and build_model() must instantiate them
    # WITHOUT falling into the missing-deps degrade path (ModelError).
    # Instantiation only — no weights, no network. Mel-Band additionally exercises
    # the vendored pure-NumPy mel filter bank (vendor/roformer/_mel.py), proving
    # librosa/numba/llvmlite are not needed.
    from ..vendor.roformer.bs_roformer import BSRoformer  # noqa: F401
    from ..vendor.roformer.mel_band_roformer import MelBandRoformer  # noqa: F401
    from ..separation.roformer import _load_config as _load_roformer_config
    from ..separation.roformer import build_model as _build_roformer

    _build_roformer("bs_roformer", _load_roformer_config("bs_roformer_4stem.yaml"))
    _build_roformer("mel_band_roformer", _load_roformer_config("mel_band_vocals_kj.yaml"))

    # SSL_CERT_FILE is set by configure_ssl_cert_file() in main() before this
    # runs; surfacing it proves the frozen bundle can verify TLS for downloads.
    ssl_cert = os.environ.get("SSL_CERT_FILE")
    # configure_multiprocessing() should have replaced tqdm's mp lock with a
    # plain threading lock (no mp_lock attr) so no duplicate process spawns.
    tqdm_lock = getattr(sys.modules.get("tqdm"), "tqdm", None)
    tqdm_lock = getattr(tqdm_lock, "_lock", None) if tqdm_lock else None
    mp_guard = "ok" if (tqdm_lock is not None and not hasattr(tqdm_lock, "mp_lock")) else "off"
    import yt_dlp

    # The bundled deno JS runtime must be wired onto PATH so yt-dlp can solve
    # YouTube's JS challenges (with yt-dlp-ejs). In a real bundle this resolves the
    # shipped binary; from source it may be a system deno or None.
    from .._jsruntime import prepare_deno_path

    deno = prepare_deno_path()

    print(
        f"SELFTEST OK ffmpeg={ffmpeg_path!r} "
        f"stems={len(registry.STEM_MODELS)} drums={len(registry.DRUM_MODELS)} "
        f"roformer_bs=ok roformer_mel=ok yt_dlp={yt_dlp.version.__version__} "
        f"yt_dlp_ejs=ok deno={deno!r} "
        f"ssl_cert={ssl_cert!r} mp_guard={mp_guard}"
    )
    return 0


def main() -> int:
    # Windowed Windows builds start with sys.stdout/stderr = None; tqdm (inside
    # demucs) would crash writing its progress bar. Must run before anything logs.
    configure_std_streams()
    # Frozen bundles ship their own OpenSSL with no usable CA path; point it at
    # the bundled certifi store so weight downloads don't fail TLS verification.
    configure_ssl_cert_file()
    # Stop tqdm's mp lock from spawning a duplicate (empty) GUI window.
    configure_multiprocessing()
    app = QApplication.instance() or QApplication(sys.argv)
    # Names give QSettings (the UI-language preference) a stable on-disk home.
    app.setOrganizationName("BandPrepare")
    app.setApplicationName("BandPrepare")
    # Window/taskbar icon (Linux/Windows; the macOS Dock uses the .app's .icns).
    # Rendered from assets/icon.svg by packaging/make_icons.py; ships next to
    # this module in both the wheel and the frozen bundle.
    icon_path = Path(__file__).with_name("icon.png")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    # Expose the bundled ffmpeg on PATH once, before any separation runs.
    ffmpeg_path = audio.prepare_ffmpeg_path()
    window = MainWindow()
    window.show()
    window.raise_()            # bring to front when launched from a terminal
    window.activateWindow()    # (macOS otherwise leaves it behind the shell)
    if os.environ.get("BANDPREPARE_GUI_SELFTEST"):
        return _selftest(app, ffmpeg_path)
    return app.exec()
