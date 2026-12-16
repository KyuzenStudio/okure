use gpui_kit::component::theme::{Theme, ThemeMode as GpuiThemeMode, ThemeRegistry};
use gpui_kit::{App, Hsla, Rgba, SharedString, hsla, px};
use okure_core::settings::{AppSettings, ThemeMode};
use okure_kernels::AnsiColor;

pub const OCHRE_DARK_NAME: &str = "Ochre Dark";
pub const OCHRE_LIGHT_NAME: &str = "Ochre Light";

/// Built-in Okure Ochre Dark & Ochre Light themes compatible with `gpui_component::theme::ThemeSet`.
///
/// Designed around neutral Zed / JetBrains DataSpell graphite and studio light surfaces with
/// crisp 1px hairline borders and restrained ochre accents.
pub const OCHRE_THEMES_JSON: &str = r##"{
  "name": "Okure Ochre",
  "author": "OchreML Contributors",
  "themes": [
    {
      "is_default": false,
      "name": "Ochre Light",
      "mode": "light",
      "font.size": 12.5,
      "mono_font.size": 12.0,
      "radius": 5,
      "radius.lg": 7,
      "shadow": false,
      "colors": {
        "accent.background": "#E9ECF2",
        "accent.foreground": "#18181C",
        "accordion.background": "#FFFFFF",
        "background": "#FFFFFF",
        "border": "#E1E1E6",
        "group_box.background": "#F3F3F5",
        "group_box.foreground": "#18181C",
        "caret": "#0078D4",
        "chart.1": "#0078D4",
        "chart.2": "#2EA043",
        "chart.3": "#D98F34",
        "chart.4": "#7C3AED",
        "chart.5": "#DC2626",
        "chart.bullish": "#16A34A",
        "chart.bearish": "#DC2626",
        "chart.grid": "#E1E1E699",
        "danger.background": "#D13438",
        "danger.foreground": "#FFFFFF",
        "description_list_label.background": "#F3F3F5",
        "description_list_label.foreground": "#18181C",
        "drag_border": "#0078D4",
        "drop_target.background": "#0078D424",
        "foreground": "#18181C",
        "info.background": "#0078D4",
        "info.foreground": "#FFFFFF",
        "input.border": "#D1D1D8",
        "link.foreground": "#0078D4",
        "link.active.foreground": "#005A9E",
        "link.hover.foreground": "#106EBE",
        "list.background": "#FFFFFF",
        "list.active.background": "#E5F1FB",
        "list.active.border": "#0078D4",
        "list.even.background": "#FAFAFC",
        "list.head.background": "#F3F3F5",
        "list.hover.background": "#EFEFF3",
        "list.highlight.foreground": "#0078D4",
        "muted.background": "#F3F3F5",
        "muted.foreground": "#61616E",
        "popover.background": "#FFFFFF",
        "popover.foreground": "#18181C",
        "primary.background": "#0078D4",
        "primary.active.background": "#005A9E",
        "primary.foreground": "#FFFFFF",
        "primary.hover.background": "#106EBE",
        "progress_bar.background": "#0078D4",
        "ring": "#0078D4",
        "scrollbar.background": "#FFFFFF00",
        "scrollbar.thumb.background": "#B4B6C2C8",
        "scrollbar.thumb.hover.background": "#8A8D9A",
        "secondary.background": "#EBEBEF",
        "secondary.active.background": "#E1E1E6",
        "secondary.foreground": "#18181C",
        "secondary.hover.background": "#E4E4E9",
        "selection.background": "#0078D433",
        "sidebar.background": "#F3F3F5",
        "sidebar.accent.background": "#E7E7EC",
        "sidebar.accent.foreground": "#18181C",
        "sidebar.border": "#E1E1E6",
        "sidebar.foreground": "#242429",
        "sidebar.primary.background": "#0078D4",
        "sidebar.primary.foreground": "#FFFFFF",
        "skeleton.background": "#F3F3F5",
        "slider.bar.background": "#0078D4",
        "slider.thumb.background": "#FFFFFF",
        "success.background": "#16A34A",
        "success.foreground": "#FFFFFF",
        "switch.background": "#D0D2DA",
        "tab.background": "#00000000",
        "tab.active.background": "#FFFFFF",
        "tab.active.foreground": "#18181C",
        "tab_bar.background": "#ECECEF",
        "tab_bar.segmented.background": "#ECECEF",
        "tab.foreground": "#61616E",
        "table.background": "#FFFFFF",
        "table.active.background": "#E5F1FB",
        "table.active.border": "#0078D4",
        "table.even.background": "#FAFAFC",
        "table.head.background": "#F3F3F5",
        "table.head.foreground": "#52525E",
        "table.hover.background": "#F0F0F5",
        "table.row.border": "#E1E1E6",
        "title_bar.background": "#ECECEF",
        "title_bar.border": "#E1E1E6",
        "status_bar.background": "#ECECEF",
        "status_bar.border": "#E1E1E6",
        "warning.background": "#D98F34",
        "warning.foreground": "#FFFFFF",
        "overlay": "#18181C1F",
        "window.border": "#E1E1E6",
        "base.red": "#DC2626",
        "base.red.light": "#EF4444",
        "base.green": "#16A34A",
        "base.green.light": "#22C55E",
        "base.blue": "#2563EB",
        "base.blue.light": "#3B82F6",
        "base.yellow": "#C97D1A",
        "base.yellow.light": "#E59830",
        "base.magenta": "#9333EA",
        "base.magenta.light": "#A855F7",
        "base.cyan": "#0891B2",
        "base.cyan.light": "#06B6D4"
      },
      "highlight": {
        "editor.foreground": "#1E1F22",
        "editor.background": "#FFFFFF",
        "editor.active_line.background": "#F6F7FA",
        "editor.line_number": "#9EA4B0",
        "editor.active_line_number": "#1E1F22",
        "editor.invisible": "#A8AEB866",
        "conflict": "#DC2626",
        "created": "#16A34A",
        "created.background": "#DCFCE7",
        "deleted": "#DC2626",
        "deleted.background": "#FEE2E2",
        "error.background": "#FEE2E2",
        "error.border": "#DC2626",
        "hidden": "#8C93A0",
        "hint": "#7C3AED",
        "hint.background": "#EDE9FE",
        "hint.border": "#7C3AED",
        "info.background": "#E0F2FE",
        "info.border": "#0284C7",
        "modified": "#B86E14",
        "modified.background": "#FEF3C7",
        "predictive": "#9EA4B0",
        "success.background": "#DCFCE7",
        "warning.background": "#FEF3C7",
        "warning.border": "#C97D1A",
        "syntax": {
          "attribute": { "color": "#0369A1" },
          "boolean": { "color": "#B86E14" },
          "comment": { "color": "#808694" },
          "comment.doc": { "color": "#808694" },
          "constant": { "color": "#B86E14" },
          "constructor": { "color": "#7C3AED" },
          "embedded": { "color": "#1E1F22" },
          "emphasis": { "font_style": "italic" },
          "emphasis.strong": { "font_weight": 700 },
          "function": { "color": "#1D4ED8" },
          "keyword": { "color": "#8B2FC9" },
          "link_text": { "color": "#0284C7", "font_style": "normal" },
          "link_uri": { "color": "#0369A1", "font_style": "italic" },
          "number": { "color": "#B86E14" },
          "string": { "color": "#15803D" },
          "string.escape": { "color": "#047857" },
          "string.regex": { "color": "#047857" },
          "string.special": { "color": "#15803D" },
          "string.special.symbol": { "color": "#15803D" },
          "tag": { "color": "#0369A1" },
          "text.literal": { "color": "#15803D" },
          "text.code.span": { "color": "#15803D" },
          "title": { "color": "#B86E14", "font_weight": 600 },
          "type": { "color": "#0F766E" },
          "property": { "color": "#334155" },
          "variable.special": { "color": "#B86E14" }
        }
      }
    },
    {
      "is_default": false,
      "name": "Ochre Dark",
      "mode": "dark",
      "font.size": 12.5,
      "mono_font.size": 12.0,
      "radius": 5,
      "radius.lg": 7,
      "shadow": false,
      "colors": {
        "accent.background": "#2E2E34",
        "accent.foreground": "#F0F0F4",
        "accordion.background": "#1A1A1D",
        "background": "#1A1A1D",
        "border": "#323237",
        "group_box.background": "#232326",
        "group_box.foreground": "#F0F0F4",
        "caret": "#2680EB",
        "chart.1": "#2680EB",
        "chart.2": "#2EA043",
        "chart.3": "#D98F34",
        "chart.4": "#A982DC",
        "chart.5": "#E05252",
        "chart.bullish": "#2EA043",
        "chart.bearish": "#E05252",
        "chart.grid": "#32323799",
        "danger.background": "#E05252",
        "danger.foreground": "#FFFFFF",
        "description_list_label.background": "#232326",
        "description_list_label.foreground": "#F0F0F4",
        "drag_border": "#2680EB",
        "drop_target.background": "#1473E626",
        "foreground": "#F0F0F4",
        "info.background": "#1473E6",
        "info.foreground": "#FFFFFF",
        "input.border": "#3B3B42",
        "link.foreground": "#4B9CF5",
        "link.active.foreground": "#2680EB",
        "link.hover.foreground": "#6DB1F8",
        "list.background": "#1A1A1D",
        "list.active.background": "#22344D",
        "list.active.border": "#2680EB",
        "list.even.background": "#202024",
        "list.head.background": "#25252A",
        "list.hover.background": "#2B2B31",
        "list.highlight.foreground": "#4B9CF5",
        "muted.background": "#26262B",
        "muted.foreground": "#9A9AA6",
        "popover.background": "#252529",
        "popover.foreground": "#F0F0F4",
        "primary.background": "#1473E6",
        "primary.active.background": "#0D66D0",
        "primary.foreground": "#FFFFFF",
        "primary.hover.background": "#2680EB",
        "progress_bar.background": "#1473E6",
        "ring": "#2680EB",
        "scrollbar.background": "#1A1A1D00",
        "scrollbar.thumb.background": "#4A4A54C8",
        "scrollbar.thumb.hover.background": "#646472",
        "secondary.background": "#2B2B31",
        "secondary.active.background": "#232328",
        "secondary.foreground": "#F0F0F4",
        "secondary.hover.background": "#34343B",
        "selection.background": "#1473E640",
        "sidebar.background": "#232326",
        "sidebar.accent.background": "#2D2D33",
        "sidebar.accent.foreground": "#F0F0F4",
        "sidebar.border": "#323237",
        "sidebar.foreground": "#DDDDE4",
        "sidebar.primary.background": "#1473E6",
        "sidebar.primary.foreground": "#FFFFFF",
        "skeleton.background": "#26262B",
        "slider.bar.background": "#1473E6",
        "slider.thumb.background": "#F0F0F4",
        "success.background": "#2EA043",
        "success.foreground": "#FFFFFF",
        "switch.background": "#3D3D46",
        "tab.background": "#00000000",
        "tab.active.background": "#1A1A1D",
        "tab.active.foreground": "#FFFFFF",
        "tab_bar.background": "#1E1E21",
        "tab_bar.segmented.background": "#1E1E21",
        "tab.foreground": "#9A9AA6",
        "table.background": "#1A1A1D",
        "table.active.background": "#22344D",
        "table.active.border": "#2680EB",
        "table.even.background": "#202024",
        "table.head.background": "#25252A",
        "table.head.foreground": "#A8A8B4",
        "table.hover.background": "#2B2B31",
        "table.row.border": "#323237",
        "title_bar.background": "#1E1E21",
        "title_bar.border": "#323237",
        "status_bar.background": "#1E1E21",
        "status_bar.border": "#323237",
        "warning.background": "#D98F34",
        "warning.foreground": "#141417",
        "overlay": "#0B0B0D00",
        "window.border": "#323237",
        "base.red": "#D96B6B",
        "base.red.light": "#E58E8E",
        "base.green": "#57B882",
        "base.green.light": "#78C99A",
        "base.blue": "#6B9EE8",
        "base.blue.light": "#8FB7F0",
        "base.yellow": "#D4943A",
        "base.yellow.light": "#E2AE63",
        "base.magenta": "#A982DC",
        "base.magenta.light": "#BEA0E6",
        "base.cyan": "#4AB4C4",
        "base.cyan.light": "#72C8D4"
      },
      "highlight": {
        "editor.foreground": "#DFE1E5",
        "editor.background": "#1E1F24",
        "editor.active_line.background": "#22242A",
        "editor.line_number": "#5E6472",
        "editor.active_line_number": "#D4943A",
        "editor.invisible": "#5E647266",
        "conflict": "#D96B6B",
        "created": "#57B882",
        "created.background": "#1A3326",
        "deleted": "#D96B6B",
        "deleted.background": "#361D1E",
        "error.background": "#361D1E",
        "error.border": "#C94A4A",
        "hidden": "#6C7280",
        "hint": "#A982DC",
        "hint.background": "#271F38",
        "hint.border": "#8866BC",
        "info.background": "#1A2E42",
        "info.border": "#4D8EC9",
        "modified": "#D4943A",
        "modified.background": "#332718",
        "predictive": "#5E6472",
        "success.background": "#1A3326",
        "warning.background": "#332718",
        "warning.border": "#C98A32",
        "syntax": {
          "attribute": { "color": "#7AC4CF" },
          "boolean": { "color": "#D4943A" },
          "comment": { "color": "#6E7582" },
          "comment.doc": { "color": "#6E7582" },
          "constant": { "color": "#E0A458" },
          "constructor": { "color": "#B392DF" },
          "embedded": { "color": "#DFE1E5" },
          "emphasis": { "font_style": "italic" },
          "emphasis.strong": { "font_weight": 700 },
          "function": { "color": "#7BA8EA" },
          "keyword": { "color": "#BA8CE2" },
          "link_text": { "color": "#6B9EE8", "font_style": "normal" },
          "link_uri": { "color": "#7AC4CF", "font_style": "italic" },
          "number": { "color": "#E0A458" },
          "string": { "color": "#7BC48B" },
          "string.escape": { "color": "#58B392" },
          "string.regex": { "color": "#58B392" },
          "string.special": { "color": "#7BC48B" },
          "string.special.symbol": { "color": "#7BC48B" },
          "tag": { "color": "#6B9EE8" },
          "text.literal": { "color": "#7BC48B" },
          "text.code.span": { "color": "#7BC48B" },
          "title": { "color": "#D4943A", "font_weight": 600 },
          "type": { "color": "#5ABFB6" },
          "property": { "color": "#BCC2CE" },
          "variable.special": { "color": "#D4943A" }
        }
      }
    }
  ]
}"##;

/// Converts Okure's persisted [`ThemeMode`] into `gpui_component`'s [`GpuiThemeMode`].
pub fn to_gpui_theme_mode(mode: ThemeMode) -> GpuiThemeMode {
    match mode {
        ThemeMode::OchreDark => GpuiThemeMode::Dark,
        ThemeMode::OchreLight => GpuiThemeMode::Light,
    }
}

const PREFERRED_UI_FONTS: &[&str] = &[
    "Adwaita Sans",
    "Cantarell",
    "Segoe UI",
    "Inter",
    "Noto Sans",
];
const PREFERRED_MONO_FONTS: &[&str] = &[
    "JetBrains Mono",
    "Cascadia Mono",
    "FiraCode Nerd Font Mono",
    "Liberation Mono",
    "DejaVu Sans Mono",
];

fn pick_installed_font(candidates: &[&str], installed: &[String]) -> Option<SharedString> {
    candidates
        .iter()
        .find(|candidate| installed.iter().any(|name| name == *candidate))
        .map(|name| SharedString::from(*name))
}

fn apply_native_desktop_overrides(ui_px: f32, mono_px: f32, cx: &mut App) {
    let installed = cx.text_system().all_font_names();
    let ui_font = pick_installed_font(PREFERRED_UI_FONTS, &installed);
    let mono_font = pick_installed_font(PREFERRED_MONO_FONTS, &installed);

    Theme::update(cx, |theme| {
        if let Some(ref f) = ui_font {
            theme.font_family = f.clone();
        }
        if let Some(ref mf) = mono_font {
            theme.mono_font_family = mf.clone();
        }
        theme.font_size = px(ui_px.clamp(11.0, 18.0));
        theme.mono_font_size = px(mono_px.clamp(11.0, 20.0));
        theme.radius = px(5.0);
        theme.radius_lg = px(7.0);
        theme.shadow = false;
        theme.focus_ring = false;
    });
}

/// Registers Ochre Dark & Ochre Light into `ThemeRegistry` and applies native desktop typography/density.
pub fn init_ochre_themes(settings: &AppSettings, cx: &mut App) {
    if let Err(err) = ThemeRegistry::global_mut(cx).load_themes_from_str(OCHRE_THEMES_JSON) {
        tracing::warn!("Failed to register Okure Ochre themes: {err}");
    }

    let light_cfg = ThemeRegistry::global(cx)
        .themes()
        .get(OCHRE_LIGHT_NAME)
        .cloned();
    let dark_cfg = ThemeRegistry::global(cx)
        .themes()
        .get(OCHRE_DARK_NAME)
        .cloned();

    Theme::update(cx, |theme| {
        if let Some(light) = light_cfg {
            theme.light_theme = light;
        }
        if let Some(dark) = dark_cfg {
            theme.dark_theme = dark;
        }
    });

    Theme::change(to_gpui_theme_mode(settings.theme), None, cx);
    apply_native_desktop_overrides(settings.ui_font_size, settings.editor_font_size, cx);
}

/// Switches between Ochre Dark and Ochre Light immediately while preserving native desktop density & fonts.
pub fn apply_theme_mode(mode: ThemeMode, cx: &mut App) {
    let (ui_px, mono_px) = {
        let t = Theme::global(cx);
        (f32::from(t.font_size), f32::from(t.mono_font_size))
    };
    Theme::change(to_gpui_theme_mode(mode), None, cx);
    apply_native_desktop_overrides(ui_px, mono_px, cx);
}

/// Semantic Okure surface and status colors derived from the active [`Theme`].
#[derive(Debug, Clone, Copy)]
pub struct OkurePalette {
    pub is_dark: bool,
    pub ochre_accent: Hsla,
    pub ochre_soft_bg: Hsla,
    pub surface_card: Hsla,
    pub surface_elevated: Hsla,
    pub badge_ok_fg: Hsla,
    pub badge_warn_bg: Hsla,
    pub badge_warn_fg: Hsla,
    pub badge_err_bg: Hsla,
    pub badge_err_fg: Hsla,
    pub badge_info_bg: Hsla,
    pub badge_info_fg: Hsla,
    pub git_modified: Hsla,
    pub git_added: Hsla,
    pub git_deleted: Hsla,
    pub git_untracked: Hsla,
}

impl OkurePalette {
    /// Builds balanced Zed/DataSpell Okure colors matching the current dark/light theme.
    pub fn from_theme(theme: &Theme) -> Self {
        if theme.is_dark() {
            Self {
                is_dark: true,
                ochre_accent: hsla(0.59, 0.84, 0.52, 1.0),
                ochre_soft_bg: hsla(0.59, 0.60, 0.22, 0.30),
                surface_card: hsla(0.67, 0.05, 0.135, 1.0),
                surface_elevated: hsla(0.67, 0.05, 0.16, 1.0),
                badge_ok_fg: hsla(0.39, 0.58, 0.50, 1.0),
                badge_warn_bg: hsla(0.10, 0.45, 0.19, 0.72),
                badge_warn_fg: hsla(0.10, 0.72, 0.62, 1.0),
                badge_err_bg: hsla(0.99, 0.48, 0.21, 0.78),
                badge_err_fg: hsla(0.99, 0.78, 0.68, 1.0),
                badge_info_bg: hsla(0.59, 0.50, 0.21, 0.74),
                badge_info_fg: hsla(0.59, 0.78, 0.68, 1.0),
                git_modified: hsla(0.10, 0.70, 0.58, 1.0),
                git_added: hsla(0.40, 0.56, 0.56, 1.0),
                git_deleted: hsla(0.99, 0.68, 0.62, 1.0),
                git_untracked: hsla(0.58, 0.62, 0.64, 1.0),
            }
        } else {
            Self {
                is_dark: false,
                ochre_accent: hsla(0.58, 0.90, 0.42, 1.0),
                ochre_soft_bg: hsla(0.58, 0.75, 0.92, 0.55),
                surface_card: hsla(0.67, 0.08, 0.96, 1.0),
                surface_elevated: hsla(0.67, 0.08, 0.935, 1.0),
                badge_ok_fg: hsla(0.40, 0.72, 0.29, 1.0),
                badge_warn_bg: hsla(0.10, 0.75, 0.91, 0.90),
                badge_warn_fg: hsla(0.09, 0.80, 0.35, 1.0),
                badge_err_bg: hsla(0.99, 0.74, 0.93, 0.92),
                badge_err_fg: hsla(0.99, 0.76, 0.42, 1.0),
                badge_info_bg: hsla(0.58, 0.68, 0.91, 0.90),
                badge_info_fg: hsla(0.58, 0.76, 0.36, 1.0),
                git_modified: hsla(0.09, 0.80, 0.38, 1.0),
                git_added: hsla(0.40, 0.72, 0.31, 1.0),
                git_deleted: hsla(0.99, 0.74, 0.43, 1.0),
                git_untracked: hsla(0.58, 0.72, 0.38, 1.0),
            }
        }
    }
}

/// Maps an ANSI terminal color parsed by `okure_kernels::parse_ansi` to a theme-aware [`Hsla`].
pub fn ansi_color_to_hsla(color: AnsiColor, is_dark: bool) -> Hsla {
    if is_dark {
        match color {
            AnsiColor::Black => hsla(0.62, 0.10, 0.36, 1.0),
            AnsiColor::Red => hsla(0.99, 0.70, 0.62, 1.0),
            AnsiColor::Green => hsla(0.40, 0.58, 0.58, 1.0),
            AnsiColor::Yellow => hsla(0.10, 0.72, 0.60, 1.0),
            AnsiColor::Blue => hsla(0.59, 0.72, 0.67, 1.0),
            AnsiColor::Magenta => hsla(0.77, 0.62, 0.69, 1.0),
            AnsiColor::Cyan => hsla(0.52, 0.64, 0.58, 1.0),
            AnsiColor::White => hsla(0.61, 0.10, 0.88, 1.0),
            AnsiColor::BrightBlack => hsla(0.62, 0.08, 0.52, 1.0),
            AnsiColor::BrightRed => hsla(0.99, 0.78, 0.70, 1.0),
            AnsiColor::BrightGreen => hsla(0.40, 0.66, 0.68, 1.0),
            AnsiColor::BrightYellow => hsla(0.11, 0.78, 0.68, 1.0),
            AnsiColor::BrightBlue => hsla(0.59, 0.78, 0.75, 1.0),
            AnsiColor::BrightMagenta => hsla(0.77, 0.70, 0.76, 1.0),
            AnsiColor::BrightCyan => hsla(0.52, 0.72, 0.68, 1.0),
            AnsiColor::BrightWhite => hsla(0.0, 0.0, 0.96, 1.0),
            AnsiColor::Indexed(idx) => indexed_ansi_to_hsla(idx),
            AnsiColor::Rgb(r, g, b) => rgb_u8_to_hsla(r, g, b),
        }
    } else {
        match color {
            AnsiColor::Black => hsla(0.62, 0.10, 0.22, 1.0),
            AnsiColor::Red => hsla(0.99, 0.74, 0.42, 1.0),
            AnsiColor::Green => hsla(0.40, 0.72, 0.30, 1.0),
            AnsiColor::Yellow => hsla(0.09, 0.82, 0.36, 1.0),
            AnsiColor::Blue => hsla(0.59, 0.78, 0.42, 1.0),
            AnsiColor::Magenta => hsla(0.77, 0.68, 0.44, 1.0),
            AnsiColor::Cyan => hsla(0.52, 0.74, 0.34, 1.0),
            AnsiColor::White => hsla(0.62, 0.08, 0.45, 1.0),
            AnsiColor::BrightBlack => hsla(0.62, 0.08, 0.36, 1.0),
            AnsiColor::BrightRed => hsla(0.99, 0.80, 0.46, 1.0),
            AnsiColor::BrightGreen => hsla(0.40, 0.78, 0.34, 1.0),
            AnsiColor::BrightYellow => hsla(0.10, 0.86, 0.40, 1.0),
            AnsiColor::BrightBlue => hsla(0.59, 0.84, 0.48, 1.0),
            AnsiColor::BrightMagenta => hsla(0.77, 0.76, 0.50, 1.0),
            AnsiColor::BrightCyan => hsla(0.52, 0.80, 0.38, 1.0),
            AnsiColor::BrightWhite => hsla(0.62, 0.10, 0.16, 1.0),
            AnsiColor::Indexed(idx) => indexed_ansi_to_hsla(idx),
            AnsiColor::Rgb(r, g, b) => rgb_u8_to_hsla(r, g, b),
        }
    }
}

fn rgb_u8_to_hsla(r: u8, g: u8, b: u8) -> Hsla {
    Hsla::from(Rgba {
        r: f32::from(r) / 255.0,
        g: f32::from(g) / 255.0,
        b: f32::from(b) / 255.0,
        a: 1.0,
    })
}

fn indexed_ansi_to_hsla(idx: u8) -> Hsla {
    if idx < 16 {
        let base = match idx {
            0 => (0, 0, 0),
            1 => (205, 49, 49),
            2 => (13, 188, 121),
            3 => (229, 229, 16),
            4 => (36, 114, 200),
            5 => (188, 63, 188),
            6 => (17, 168, 205),
            7 => (229, 229, 229),
            8 => (102, 102, 102),
            9 => (241, 76, 76),
            10 => (35, 209, 139),
            11 => (245, 245, 67),
            12 => (59, 142, 234),
            13 => (214, 112, 214),
            14 => (41, 184, 219),
            _ => (255, 255, 255),
        };
        return rgb_u8_to_hsla(base.0, base.1, base.2);
    }
    if idx < 232 {
        let n = idx - 16;
        let r = (n / 36) * 51;
        let g = ((n % 36) / 6) * 51;
        let b = (n % 6) * 51;
        return rgb_u8_to_hsla(r, g, b);
    }
    let gray = 8 + (idx - 232) * 10;
    rgb_u8_to_hsla(gray, gray, gray)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui_kit::component::theme::ThemeSet;

    #[test]
    fn ochre_themes_json_parses_both_modes() {
        let parsed: ThemeSet = serde_json::from_str(OCHRE_THEMES_JSON).unwrap();
        assert_eq!(parsed.themes.len(), 2);
        assert!(parsed.themes.iter().any(|t| t.name == OCHRE_LIGHT_NAME));
        assert!(parsed.themes.iter().any(|t| t.name == OCHRE_DARK_NAME));
    }

    #[test]
    fn ochre_themes_json_enforces_native_density_and_no_shadows() {
        let parsed: ThemeSet = serde_json::from_str(OCHRE_THEMES_JSON).unwrap();
        for theme in &parsed.themes {
            assert_eq!(theme.shadow, Some(false));
            assert!(theme.font_size.is_some_and(|s| s <= 13.0));
            assert!(theme.mono_font_size.is_some_and(|s| s <= 13.0));
        }
        let installed = vec!["DejaVu Sans".to_string(), "JetBrains Mono".to_string()];
        assert_eq!(
            pick_installed_font(PREFERRED_MONO_FONTS, &installed),
            Some(SharedString::from("JetBrains Mono"))
        );
        assert_eq!(pick_installed_font(PREFERRED_UI_FONTS, &installed), None);
    }

    #[test]
    fn ansi_palette_covers_all_colors_in_both_modes() {
        let colors = [
            AnsiColor::Black,
            AnsiColor::Red,
            AnsiColor::Green,
            AnsiColor::Yellow,
            AnsiColor::Blue,
            AnsiColor::Magenta,
            AnsiColor::Cyan,
            AnsiColor::White,
            AnsiColor::BrightBlack,
            AnsiColor::BrightRed,
            AnsiColor::BrightGreen,
            AnsiColor::BrightYellow,
            AnsiColor::BrightBlue,
            AnsiColor::BrightMagenta,
            AnsiColor::BrightCyan,
            AnsiColor::BrightWhite,
        ];
        for dark in [true, false] {
            for color in colors {
                let c = ansi_color_to_hsla(color, dark);
                assert!((0.0..=1.0).contains(&c.a));
            }
        }
    }
}
