use gpui_kit::component::theme::{Theme, ThemeMode as GpuiThemeMode, ThemeRegistry};
use gpui_kit::{App, Hsla, Rgba, SharedString, hsla, px};
use okure_core::settings::{AppSettings, ThemeMode};
use okure_kernels::AnsiColor;

pub const OCHRE_DARK_NAME: &str = "Ochre Dark";
pub const OCHRE_LIGHT_NAME: &str = "Ochre Light";

pub const DEFAULT_UI_ZOOM_PCT: u16 = 100;
pub const MIN_UI_ZOOM_PCT: u16 = 80;
pub const MAX_UI_ZOOM_PCT: u16 = 160;
pub const UI_ZOOM_STEP_PCT: u16 = 10;

/// Clamps a UI zoom percentage into the supported range (`80..=160`).
pub fn clamp_ui_zoom_pct(pct: u16) -> u16 {
    pct.clamp(MIN_UI_ZOOM_PCT, MAX_UI_ZOOM_PCT)
}

/// Steps a UI zoom percentage by `delta_steps` increments of [`UI_ZOOM_STEP_PCT`].
pub fn step_ui_zoom_pct(current: u16, delta_steps: i16) -> u16 {
    let next = i32::from(clamp_ui_zoom_pct(current))
        + i32::from(delta_steps) * i32::from(UI_ZOOM_STEP_PCT);
    clamp_ui_zoom_pct(next.clamp(i32::from(MIN_UI_ZOOM_PCT), i32::from(MAX_UI_ZOOM_PCT)) as u16)
}

/// Converts a UI zoom percentage into a scale factor (e.g. `110` -> `1.1`).
pub fn ui_zoom_factor(pct: u16) -> f32 {
    f32::from(clamp_ui_zoom_pct(pct)) / 100.0
}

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
        "accent.background": "#EAE3D7",
        "accent.foreground": "#201D18",
        "accordion.background": "#FBF9F5",
        "background": "#FBF9F5",
        "border": "#E4DDD0",
        "group_box.background": "#F3EFE7",
        "group_box.foreground": "#201D18",
        "caret": "#B86114",
        "chart.1": "#B86114",
        "chart.2": "#2D6A4F",
        "chart.3": "#2B5B84",
        "chart.4": "#7E3B6E",
        "chart.5": "#B83A3A",
        "chart.bullish": "#2D6A4F",
        "chart.bearish": "#B83A3A",
        "chart.grid": "#E4DDD099",
        "danger.background": "#B83A3A",
        "danger.foreground": "#FFFFFF",
        "description_list_label.background": "#F3EFE7",
        "description_list_label.foreground": "#201D18",
        "drag_border": "#B86114",
        "drop_target.background": "#B8611422",
        "foreground": "#201D18",
        "info.background": "#2B5B84",
        "info.foreground": "#FFFFFF",
        "input.border": "#D6CEC0",
        "link.foreground": "#A4540F",
        "link.active.foreground": "#87430B",
        "link.hover.foreground": "#B86114",
        "list.background": "#FBF9F5",
        "list.active.background": "#F1E6D6",
        "list.active.border": "#B86114",
        "list.even.background": "#F5F1E9",
        "list.head.background": "#F3EFE7",
        "list.hover.background": "#EAE3D7",
        "list.highlight.foreground": "#B86114",
        "muted.background": "#F3EFE7",
        "muted.foreground": "#746C60",
        "popover.background": "#FBF9F5",
        "popover.foreground": "#201D18",
        "primary.background": "#B86114",
        "primary.active.background": "#87430B",
        "primary.foreground": "#FFFFFF",
        "primary.hover.background": "#9E510E",
        "progress_bar.background": "#B86114",
        "ring": "#B86114",
        "scrollbar.background": "#FBF9F500",
        "scrollbar.thumb.background": "#C8BFAEBA",
        "scrollbar.thumb.hover.background": "#A39986",
        "secondary.background": "#EAE3D7",
        "secondary.active.background": "#E0D8C8",
        "secondary.foreground": "#201D18",
        "secondary.hover.background": "#E4DDD0",
        "selection.background": "#B8611426",
        "sidebar.background": "#F3EFE7",
        "sidebar.accent.background": "#EAE3D7",
        "sidebar.accent.foreground": "#201D18",
        "sidebar.border": "#E4DDD0",
        "sidebar.foreground": "#2B261F",
        "sidebar.primary.background": "#B86114",
        "sidebar.primary.foreground": "#FFFFFF",
        "skeleton.background": "#EFEAE0",
        "slider.bar.background": "#B86114",
        "slider.thumb.background": "#FBF9F5",
        "success.background": "#2D6A4F",
        "success.foreground": "#FFFFFF",
        "switch.background": "#D6CEC0",
        "tab.background": "#00000000",
        "tab.active.background": "#FBF9F5",
        "tab.active.foreground": "#201D18",
        "tab_bar.background": "#F3EFE7",
        "tab_bar.segmented.background": "#F3EFE7",
        "tab.foreground": "#746C60",
        "table.background": "#FBF9F5",
        "table.active.background": "#F1E6D6",
        "table.active.border": "#B86114",
        "table.even.background": "#F5F1E9",
        "table.head.background": "#F3EFE7",
        "table.head.foreground": "#746C60",
        "table.hover.background": "#EAE3D7",
        "table.row.border": "#E4DDD0",
        "title_bar.background": "#F3EFE7",
        "title_bar.border": "#E4DDD0",
        "status_bar.background": "#F3EFE7",
        "status_bar.border": "#E4DDD0",
        "warning.background": "#B86114",
        "warning.foreground": "#FFFFFF",
        "overlay": "#201D181F",
        "window.border": "#E4DDD0",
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
        "editor.foreground": "#201D18",
        "editor.background": "#FBF9F5",
        "editor.active_line.background": "#F5F1E9",
        "editor.line_number": "#A39B8F",
        "editor.active_line_number": "#B86114",
        "editor.invisible": "#A39B8F55",
        "conflict": "#B83A3A",
        "created": "#2D6A4F",
        "created.background": "#E5F0EA",
        "deleted": "#B83A3A",
        "deleted.background": "#F6E5E5",
        "error.background": "#F6E5E5",
        "error.border": "#B83A3A",
        "hidden": "#8C8478",
        "hint": "#7E3B6E",
        "hint.background": "#EFE6ED",
        "hint.border": "#7E3B6E",
        "info.background": "#E5EEF5",
        "info.border": "#2B5B84",
        "modified": "#B45309",
        "modified.background": "#F7ECE0",
        "predictive": "#A39B8F",
        "success.background": "#E5F0EA",
        "warning.background": "#F7ECE0",
        "warning.border": "#B45309",
        "syntax": {
          "attribute": { "color": "#2B5B84" },
          "boolean": { "color": "#B45309" },
          "comment": { "color": "#8C8478" },
          "comment.doc": { "color": "#8C8478" },
          "constant": { "color": "#B45309" },
          "constructor": { "color": "#7E3B6E" },
          "embedded": { "color": "#201D18" },
          "emphasis": { "font_style": "italic" },
          "emphasis.strong": { "font_weight": 700 },
          "function": { "color": "#2B5B84" },
          "keyword": { "color": "#7E3B6E" },
          "link_text": { "color": "#A4540F", "font_style": "normal" },
          "link_uri": { "color": "#2B5B84", "font_style": "italic" },
          "number": { "color": "#B45309" },
          "string": { "color": "#2D6A4F" },
          "string.escape": { "color": "#1E6B6B" },
          "string.regex": { "color": "#1E6B6B" },
          "string.special": { "color": "#2D6A4F" },
          "string.special.symbol": { "color": "#2D6A4F" },
          "tag": { "color": "#2B5B84" },
          "text.literal": { "color": "#2D6A4F" },
          "text.code.span": { "color": "#2D6A4F" },
          "title": { "color": "#B86114", "font_weight": 600 },
          "type": { "color": "#1E6B6B" },
          "property": { "color": "#453E35" },
          "variable.special": { "color": "#B45309" }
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
        "accent.background": "#292520",
        "accent.foreground": "#EFECE6",
        "accordion.background": "#161412",
        "background": "#161412",
        "border": "#2E2A25",
        "group_box.background": "#1C1916",
        "group_box.foreground": "#EFECE6",
        "caret": "#E59C43",
        "chart.1": "#D98A2B",
        "chart.2": "#84B587",
        "chart.3": "#7EB0D5",
        "chart.4": "#C98BB9",
        "chart.5": "#D96B6B",
        "chart.bullish": "#84B587",
        "chart.bearish": "#D96B6B",
        "chart.grid": "#2E2A2599",
        "danger.background": "#D96B6B",
        "danger.foreground": "#161412",
        "description_list_label.background": "#1C1916",
        "description_list_label.foreground": "#EFECE6",
        "drag_border": "#D98A2B",
        "drop_target.background": "#D98A2B26",
        "foreground": "#EFECE6",
        "info.background": "#7EB0D5",
        "info.foreground": "#161412",
        "input.border": "#3A352F",
        "link.foreground": "#E6A34E",
        "link.active.foreground": "#D98A2B",
        "link.hover.foreground": "#F0B76B",
        "list.background": "#161412",
        "list.active.background": "#2D241A",
        "list.active.border": "#D98A2B",
        "list.even.background": "#1E1B18",
        "list.head.background": "#1C1916",
        "list.hover.background": "#292520",
        "list.highlight.foreground": "#E6A34E",
        "muted.background": "#292520",
        "muted.foreground": "#968D82",
        "popover.background": "#211E1A",
        "popover.foreground": "#EFECE6",
        "primary.background": "#D98A2B",
        "primary.active.background": "#C2781F",
        "primary.foreground": "#161412",
        "primary.hover.background": "#E59C43",
        "progress_bar.background": "#D98A2B",
        "ring": "#D98A2B",
        "scrollbar.background": "#16141200",
        "scrollbar.thumb.background": "#4A433BC8",
        "scrollbar.thumb.hover.background": "#6B6257",
        "secondary.background": "#292520",
        "secondary.active.background": "#211E1A",
        "secondary.foreground": "#EFECE6",
        "secondary.hover.background": "#332E28",
        "selection.background": "#D98A2B36",
        "sidebar.background": "#1C1916",
        "sidebar.accent.background": "#292520",
        "sidebar.accent.foreground": "#EFECE6",
        "sidebar.border": "#2E2A25",
        "sidebar.foreground": "#E0DAD1",
        "sidebar.primary.background": "#D98A2B",
        "sidebar.primary.foreground": "#161412",
        "skeleton.background": "#24201C",
        "slider.bar.background": "#D98A2B",
        "slider.thumb.background": "#EFECE6",
        "success.background": "#5E9B6B",
        "success.foreground": "#161412",
        "switch.background": "#3D3730",
        "tab.background": "#00000000",
        "tab.active.background": "#161412",
        "tab.active.foreground": "#EFECE6",
        "tab_bar.background": "#1C1916",
        "tab_bar.segmented.background": "#1C1916",
        "tab.foreground": "#968D82",
        "table.background": "#161412",
        "table.active.background": "#2D241A",
        "table.active.border": "#D98A2B",
        "table.even.background": "#1E1B18",
        "table.head.background": "#1C1916",
        "table.head.foreground": "#968D82",
        "table.hover.background": "#292520",
        "table.row.border": "#2E2A25",
        "title_bar.background": "#1C1916",
        "title_bar.border": "#2E2A25",
        "status_bar.background": "#1C1916",
        "status_bar.border": "#2E2A25",
        "warning.background": "#D98A2B",
        "warning.foreground": "#161412",
        "overlay": "#0E0C0A00",
        "window.border": "#2E2A25",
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
        "editor.foreground": "#EFECE6",
        "editor.background": "#161412",
        "editor.active_line.background": "#1E1B18",
        "editor.line_number": "#6F685E",
        "editor.active_line_number": "#E59C43",
        "editor.invisible": "#6F685E55",
        "conflict": "#D96B6B",
        "created": "#84B587",
        "created.background": "#1E2E21",
        "deleted": "#D96B6B",
        "deleted.background": "#331D1C",
        "error.background": "#331D1C",
        "error.border": "#C95858",
        "hidden": "#7D766C",
        "hint": "#C98BB9",
        "hint.background": "#2C1F29",
        "hint.border": "#A86E99",
        "info.background": "#1C2933",
        "info.border": "#7EB0D5",
        "modified": "#E5A04B",
        "modified.background": "#2D241A",
        "predictive": "#6F685E",
        "success.background": "#1E2E21",
        "warning.background": "#2D241A",
        "warning.border": "#D98A2B",
        "syntax": {
          "attribute": { "color": "#7EB0D5" },
          "boolean": { "color": "#E5A04B" },
          "comment": { "color": "#7D766C" },
          "comment.doc": { "color": "#7D766C" },
          "constant": { "color": "#E5A04B" },
          "constructor": { "color": "#C98BB9" },
          "embedded": { "color": "#EFECE6" },
          "emphasis": { "font_style": "italic" },
          "emphasis.strong": { "font_weight": 700 },
          "function": { "color": "#7EB0D5" },
          "keyword": { "color": "#C98BB9" },
          "link_text": { "color": "#E6A34E", "font_style": "normal" },
          "link_uri": { "color": "#7EB0D5", "font_style": "italic" },
          "number": { "color": "#E5A04B" },
          "string": { "color": "#84B587" },
          "string.escape": { "color": "#73B3A8" },
          "string.regex": { "color": "#73B3A8" },
          "string.special": { "color": "#84B587" },
          "string.special.symbol": { "color": "#84B587" },
          "tag": { "color": "#7EB0D5" },
          "text.literal": { "color": "#84B587" },
          "text.code.span": { "color": "#84B587" },
          "title": { "color": "#E5A04B", "font_weight": 600 },
          "type": { "color": "#73B3A8" },
          "property": { "color": "#CFC8BD" },
          "variable.special": { "color": "#E5A04B" }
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
        theme.font_size = px(ui_px.clamp(10.0, 26.0));
        theme.mono_font_size = px(mono_px.clamp(10.0, 28.0));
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

/// Applies global UI zoom across GPUI's `rem` size and theme UI/editor font sizes.
pub fn apply_ui_zoom(
    zoom_pct: u16,
    base_ui_px: f32,
    base_mono_px: f32,
    window: &mut gpui_kit::Window,
    cx: &mut App,
) {
    let factor = ui_zoom_factor(zoom_pct);
    window.set_rem_size(px(16.0 * factor));
    Theme::update(cx, |theme| {
        theme.font_size = px((base_ui_px * factor).clamp(10.0, 26.0));
        theme.mono_font_size = px((base_mono_px * factor).clamp(10.0, 28.0));
    });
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
    /// Builds warm editorial Ochre colors matching the current dark/light theme.
    pub fn from_theme(theme: &Theme) -> Self {
        if theme.is_dark() {
            Self {
                is_dark: true,
                ochre_accent: hsla(0.09, 0.72, 0.54, 1.0),
                ochre_soft_bg: hsla(0.09, 0.55, 0.24, 0.28),
                surface_card: hsla(0.09, 0.08, 0.125, 1.0),
                surface_elevated: hsla(0.09, 0.09, 0.155, 1.0),
                badge_ok_fg: hsla(0.39, 0.52, 0.54, 1.0),
                badge_warn_bg: hsla(0.09, 0.45, 0.19, 0.72),
                badge_warn_fg: hsla(0.09, 0.72, 0.62, 1.0),
                badge_err_bg: hsla(0.00, 0.44, 0.21, 0.78),
                badge_err_fg: hsla(0.00, 0.72, 0.68, 1.0),
                badge_info_bg: hsla(0.57, 0.34, 0.21, 0.74),
                badge_info_fg: hsla(0.57, 0.54, 0.68, 1.0),
                git_modified: hsla(0.09, 0.70, 0.58, 1.0),
                git_added: hsla(0.39, 0.48, 0.56, 1.0),
                git_deleted: hsla(0.00, 0.64, 0.62, 1.0),
                git_untracked: hsla(0.57, 0.50, 0.64, 1.0),
            }
        } else {
            Self {
                is_dark: false,
                ochre_accent: hsla(0.08, 0.80, 0.40, 1.0),
                ochre_soft_bg: hsla(0.09, 0.65, 0.90, 0.55),
                surface_card: hsla(0.11, 0.30, 0.965, 1.0),
                surface_elevated: hsla(0.10, 0.25, 0.935, 1.0),
                badge_ok_fg: hsla(0.41, 0.42, 0.29, 1.0),
                badge_warn_bg: hsla(0.09, 0.68, 0.91, 0.90),
                badge_warn_fg: hsla(0.08, 0.82, 0.35, 1.0),
                badge_err_bg: hsla(0.00, 0.58, 0.93, 0.92),
                badge_err_fg: hsla(0.00, 0.56, 0.43, 1.0),
                badge_info_bg: hsla(0.57, 0.42, 0.91, 0.90),
                badge_info_fg: hsla(0.57, 0.52, 0.35, 1.0),
                git_modified: hsla(0.08, 0.82, 0.38, 1.0),
                git_added: hsla(0.41, 0.42, 0.30, 1.0),
                git_deleted: hsla(0.00, 0.56, 0.43, 1.0),
                git_untracked: hsla(0.57, 0.52, 0.36, 1.0),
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
    fn ui_zoom_helpers_clamp_and_step_within_bounds() {
        assert_eq!(clamp_ui_zoom_pct(50), MIN_UI_ZOOM_PCT);
        assert_eq!(clamp_ui_zoom_pct(100), 100);
        assert_eq!(clamp_ui_zoom_pct(250), MAX_UI_ZOOM_PCT);

        assert_eq!(step_ui_zoom_pct(100, 1), 110);
        assert_eq!(step_ui_zoom_pct(100, -1), 90);
        assert_eq!(step_ui_zoom_pct(160, 1), MAX_UI_ZOOM_PCT);
        assert_eq!(step_ui_zoom_pct(80, -1), MIN_UI_ZOOM_PCT);
        assert_eq!(step_ui_zoom_pct(100, 100), MAX_UI_ZOOM_PCT);
        assert_eq!(step_ui_zoom_pct(100, -100), MIN_UI_ZOOM_PCT);

        assert!((ui_zoom_factor(100) - 1.0).abs() < f32::EPSILON);
        assert!((ui_zoom_factor(120) - 1.2).abs() < 1e-6);
        assert!((ui_zoom_factor(50) - 0.8).abs() < 1e-6);
        assert!((ui_zoom_factor(200) - 1.6).abs() < 1e-6);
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
