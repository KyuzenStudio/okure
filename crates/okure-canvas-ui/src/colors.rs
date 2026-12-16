use gpui_kit::{Hsla, hsla};
use okure_canvas::{NodeCategory, NodeStatus, PortType};

/// Semantic canvas surface, grid, node, and text colors for dark and light themes.
///
/// Tuned to match Zed / JetBrains DataSpell neutral graphite surfaces with restrained
/// ochre selection highlights instead of saturated navy or neon chrome.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanvasPalette {
    pub is_dark: bool,
    pub canvas_bg: Hsla,
    pub grid_minor: Hsla,
    pub grid_major: Hsla,
    pub node_bg: Hsla,
    pub node_header_bg: Hsla,
    pub node_border: Hsla,
    pub node_selected_border: Hsla,
    pub node_shadow: Hsla,
    pub text_primary: Hsla,
    pub text_secondary: Hsla,
    pub port_ring_bg: Hsla,
    pub wire_invalid: Hsla,
    pub wire_valid_halo: Hsla,
    pub badge_critical_bg: Hsla,
    pub badge_warning_bg: Hsla,
    pub badge_ok_bg: Hsla,
}

impl CanvasPalette {
    /// Builds the ArtCraft Studio neutral obsidian / light surface palette for dark or light mode.
    pub const fn for_theme(is_dark: bool) -> Self {
        if is_dark {
            Self {
                is_dark: true,
                // Fluent / Spectrum matte deep canvas (#141416)
                canvas_bg: hsla(0.67, 0.04, 0.08, 1.0),
                grid_minor: hsla(0.67, 0.04, 0.25, 0.45),
                grid_major: hsla(0.67, 0.05, 0.38, 0.65),
                // Elevated Spectrum node surface (#252529) & header (#2D2D33)
                node_bg: hsla(0.67, 0.06, 0.155, 0.98),
                node_header_bg: hsla(0.67, 0.06, 0.19, 1.0),
                node_border: hsla(0.67, 0.06, 0.24, 1.0),
                // Fluent / Spectrum active blue selection border (#2680EB)
                node_selected_border: hsla(0.59, 0.84, 0.56, 1.0),
                node_shadow: hsla(0.0, 0.0, 0.0, 0.44),
                text_primary: hsla(0.67, 0.08, 0.94, 1.0),
                text_secondary: hsla(0.67, 0.06, 0.64, 1.0),
                port_ring_bg: hsla(0.67, 0.04, 0.08, 1.0),
                wire_invalid: hsla(0.99, 0.76, 0.60, 1.0),
                wire_valid_halo: hsla(0.59, 0.78, 0.56, 0.30),
                badge_critical_bg: hsla(0.99, 0.48, 0.21, 0.92),
                badge_warning_bg: hsla(0.10, 0.52, 0.21, 0.92),
                badge_ok_bg: hsla(0.40, 0.38, 0.19, 0.92),
            }
        } else {
            Self {
                is_dark: false,
                // Crisp Fluent studio light (#F3F3F5)
                canvas_bg: hsla(0.67, 0.08, 0.955, 1.0),
                grid_minor: hsla(0.67, 0.06, 0.78, 0.55),
                grid_major: hsla(0.67, 0.06, 0.64, 0.72),
                node_bg: hsla(0.0, 0.0, 1.0, 0.99),
                node_header_bg: hsla(0.67, 0.08, 0.965, 1.0),
                node_border: hsla(0.67, 0.07, 0.85, 1.0),
                node_selected_border: hsla(0.58, 0.90, 0.42, 1.0),
                node_shadow: hsla(0.67, 0.10, 0.12, 0.09),
                text_primary: hsla(0.67, 0.08, 0.11, 1.0),
                text_secondary: hsla(0.67, 0.07, 0.42, 1.0),
                port_ring_bg: hsla(0.0, 0.0, 1.0, 1.0),
                wire_invalid: hsla(0.99, 0.76, 0.44, 1.0),
                wire_valid_halo: hsla(0.58, 0.78, 0.46, 0.24),
                badge_critical_bg: hsla(0.99, 0.72, 0.94, 0.96),
                badge_warning_bg: hsla(0.10, 0.75, 0.92, 0.96),
                badge_ok_bg: hsla(0.40, 0.55, 0.91, 0.96),
            }
        }
    }
}

/// Crisp, balanced semantic [`Hsla`] color for each of the 8 [`PortType`] variants.
pub const fn port_color(port_type: PortType, is_dark: bool) -> Hsla {
    if is_dark {
        match port_type {
            PortType::Dataset => hsla(0.58, 0.68, 0.62, 1.0),
            PortType::Preprocessor => hsla(0.48, 0.58, 0.54, 1.0),
            PortType::Model => hsla(0.73, 0.64, 0.67, 1.0),
            PortType::Metrics => hsla(0.40, 0.56, 0.56, 1.0),
            PortType::TokenDataset => hsla(0.10, 0.72, 0.58, 1.0),
            PortType::LoRAAdapter => hsla(0.91, 0.64, 0.65, 1.0),
            PortType::RlEnv => hsla(0.04, 0.72, 0.60, 1.0),
            PortType::RlAgent => hsla(0.63, 0.68, 0.65, 1.0),
        }
    } else {
        match port_type {
            PortType::Dataset => hsla(0.58, 0.74, 0.39, 1.0),
            PortType::Preprocessor => hsla(0.48, 0.70, 0.32, 1.0),
            PortType::Model => hsla(0.73, 0.62, 0.45, 1.0),
            PortType::Metrics => hsla(0.40, 0.66, 0.32, 1.0),
            PortType::TokenDataset => hsla(0.09, 0.78, 0.38, 1.0),
            PortType::LoRAAdapter => hsla(0.91, 0.64, 0.43, 1.0),
            PortType::RlEnv => hsla(0.04, 0.76, 0.42, 1.0),
            PortType::RlAgent => hsla(0.63, 0.72, 0.43, 1.0),
        }
    }
}

/// High-contrast semantic foreground [`Hsla`] color for each [`NodeStatus`].
pub const fn status_color(status: NodeStatus, is_dark: bool) -> Hsla {
    if is_dark {
        match status {
            NodeStatus::Idle => hsla(0.62, 0.08, 0.62, 1.0),
            NodeStatus::Running => hsla(0.10, 0.76, 0.58, 1.0),
            NodeStatus::Done => hsla(0.40, 0.58, 0.56, 1.0),
            NodeStatus::Error => hsla(0.99, 0.74, 0.62, 1.0),
        }
    } else {
        match status {
            NodeStatus::Idle => hsla(0.62, 0.10, 0.44, 1.0),
            NodeStatus::Running => hsla(0.09, 0.80, 0.38, 1.0),
            NodeStatus::Done => hsla(0.40, 0.68, 0.31, 1.0),
            NodeStatus::Error => hsla(0.99, 0.74, 0.42, 1.0),
        }
    }
}

/// Subtle badge fill [`Hsla`] corresponding to a [`NodeStatus`].
pub const fn status_badge_bg(status: NodeStatus, is_dark: bool) -> Hsla {
    if is_dark {
        match status {
            NodeStatus::Idle => hsla(0.62, 0.08, 0.21, 0.92),
            NodeStatus::Running => hsla(0.10, 0.52, 0.20, 0.92),
            NodeStatus::Done => hsla(0.40, 0.40, 0.18, 0.92),
            NodeStatus::Error => hsla(0.99, 0.50, 0.20, 0.94),
        }
    } else {
        match status {
            NodeStatus::Idle => hsla(0.61, 0.10, 0.91, 0.96),
            NodeStatus::Running => hsla(0.10, 0.72, 0.91, 0.96),
            NodeStatus::Done => hsla(0.40, 0.56, 0.90, 0.96),
            NodeStatus::Error => hsla(0.99, 0.76, 0.92, 0.96),
        }
    }
}

/// Accent stripe color for each [`NodeCategory`].
pub const fn category_accent(category: NodeCategory, is_dark: bool) -> Hsla {
    if is_dark {
        match category {
            NodeCategory::ClassicalMl => hsla(0.58, 0.62, 0.58, 1.0),
            NodeCategory::LlmQlora => hsla(0.097, 0.64, 0.55, 1.0),
            NodeCategory::ReinforcementLearning => hsla(0.40, 0.54, 0.54, 1.0),
            NodeCategory::Io => hsla(0.48, 0.52, 0.52, 1.0),
        }
    } else {
        match category {
            NodeCategory::ClassicalMl => hsla(0.58, 0.70, 0.42, 1.0),
            NodeCategory::LlmQlora => hsla(0.09, 0.76, 0.40, 1.0),
            NodeCategory::ReinforcementLearning => hsla(0.40, 0.64, 0.34, 1.0),
            NodeCategory::Io => hsla(0.48, 0.66, 0.34, 1.0),
        }
    }
}

/// Computes WCAG relative luminance (`0.0..=1.0`) from an [`Hsla`] color.
pub fn relative_luminance(color: Hsla) -> f32 {
    let rgb = color.to_rgb();
    let linearize = |c: f32| -> f32 {
        if c <= 0.03928 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * linearize(rgb.r) + 0.7152 * linearize(rgb.g) + 0.0722 * linearize(rgb.b)
}

/// Computes WCAG contrast ratio (`1.0..=21.0`) between two [`Hsla`] colors.
pub fn contrast_ratio(a: Hsla, b: Hsla) -> f32 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}
