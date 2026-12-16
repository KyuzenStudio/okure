//! Pure-Rust ANSI SGR escape sequence parser for kernel stdout, stderr, and tracebacks.

use serde::{Deserialize, Serialize};

/// Standard, bright, 256-color indexed, or 24-bit RGB ANSI color.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnsiColor {
    Black,
    Red,
    Green,
    Yellow,
    Blue,
    Magenta,
    Cyan,
    White,
    BrightBlack,
    BrightRed,
    BrightGreen,
    BrightYellow,
    BrightBlue,
    BrightMagenta,
    BrightCyan,
    BrightWhite,
    Indexed(u8),
    Rgb(u8, u8, u8),
}

/// Active SGR text style attributes for an [`AnsiSpan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
pub struct AnsiStyle {
    pub fg: Option<AnsiColor>,
    pub bg: Option<AnsiColor>,
    pub bold: bool,
    pub dim: bool,
    pub italic: bool,
    pub underline: bool,
    pub strikethrough: bool,
    pub inverse: bool,
}

impl AnsiStyle {
    /// Returns `true` when no foreground/background color or text decoration is active.
    pub fn is_plain(&self) -> bool {
        self.fg.is_none()
            && self.bg.is_none()
            && !self.bold
            && !self.dim
            && !self.italic
            && !self.underline
            && !self.strikethrough
            && !self.inverse
    }

    /// Resets all style attributes back to default plain text.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Contiguous text segment sharing a single [`AnsiStyle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnsiSpan {
    pub text: String,
    pub style: AnsiStyle,
}

impl AnsiSpan {
    /// Creates a new styled text span.
    pub fn new(text: impl Into<String>, style: AnsiStyle) -> Self {
        Self {
            text: text.into(),
            style,
        }
    }
}

/// Parses an ANSI-encoded string into styled [`AnsiSpan`] segments.
///
/// SGR (`ESC [ ... m`) sequences update the active [`AnsiStyle`], while non-SGR CSI
/// and OSC sequences are stripped from the resulting text so terminal control noise
/// does not leak into rendered cell outputs.
pub fn parse_ansi(input: &str) -> Vec<AnsiSpan> {
    let mut spans: Vec<AnsiSpan> = Vec::new();
    let mut current_style = AnsiStyle::default();
    let mut current_text = String::new();

    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        if bytes[i] == 0x1b {
            if i + 1 < len {
                match bytes[i + 1] {
                    // CSI sequence: ESC [ <params> <intermediates> <final_byte>
                    b'[' => {
                        let start_params = i + 2;
                        let mut j = start_params;
                        while j < len && !(0x40..=0x7e).contains(&bytes[j]) {
                            j += 1;
                        }
                        if j < len {
                            let final_byte = bytes[j];
                            if final_byte == b'm' {
                                let params_str = &input[start_params..j];
                                let mut next_style = current_style;
                                apply_sgr_params(&mut next_style, params_str);
                                if next_style != current_style {
                                    flush_span(&mut spans, &mut current_text, current_style);
                                    current_style = next_style;
                                }
                            }
                            i = j + 1;
                            continue;
                        } else {
                            // Unterminated CSI sequence: drop trailing escape fragment.
                            break;
                        }
                    }
                    // OSC sequence: ESC ] ... (BEL or ST)
                    b']' => {
                        let mut j = i + 2;
                        while j < len {
                            if bytes[j] == 0x07 {
                                j += 1;
                                break;
                            }
                            if bytes[j] == 0x1b && j + 1 < len && bytes[j + 1] == b'\\' {
                                j += 2;
                                break;
                            }
                            j += 1;
                        }
                        i = j;
                        continue;
                    }
                    // Two-byte escape sequence (e.g. ESC c, ESC 7, ESC 8)
                    _ => {
                        i += 2;
                        continue;
                    }
                }
            } else {
                // Dangling ESC at end of string
                break;
            }
        }

        // Advance one UTF-8 character safely.
        if let Some(ch) = input[i..].chars().next() {
            current_text.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    flush_span(&mut spans, &mut current_text, current_style);
    spans
}

/// Removes all ANSI escape sequences (SGR, CSI, OSC) and returns plain text.
pub fn strip_ansi(input: &str) -> String {
    let spans = parse_ansi(input);
    let total_len: usize = spans.iter().map(|s| s.text.len()).sum();
    let mut out = String::with_capacity(total_len);
    for span in spans {
        out.push_str(&span.text);
    }
    out
}

fn flush_span(spans: &mut Vec<AnsiSpan>, buffer: &mut String, style: AnsiStyle) {
    if buffer.is_empty() {
        return;
    }
    let text = std::mem::take(buffer);
    if let Some(last) = spans.last_mut()
        && last.style == style
    {
        last.text.push_str(&text);
        return;
    }
    spans.push(AnsiSpan { text, style });
}

fn apply_sgr_params(style: &mut AnsiStyle, params_str: &str) {
    if params_str.is_empty() {
        style.reset();
        return;
    }

    // Flatten semicolon-separated tokens, supporting colon-separated extended colors (e.g. 38:2:r:g:b).
    let tokens: Vec<&str> = params_str.split(';').collect();
    let mut idx = 0;

    while idx < tokens.len() {
        let token = tokens[idx];
        if token.contains(':') {
            apply_colon_sgr_token(style, token);
            idx += 1;
            continue;
        }

        let code: u16 = if token.is_empty() {
            0
        } else {
            match token.parse::<u16>() {
                Ok(n) => n,
                Err(_) => {
                    idx += 1;
                    continue;
                }
            }
        };

        match code {
            0 => style.reset(),
            1 => style.bold = true,
            2 => style.dim = true,
            3 => style.italic = true,
            4 => style.underline = true,
            7 => style.inverse = true,
            9 => style.strikethrough = true,
            21 | 22 => {
                style.bold = false;
                style.dim = false;
            }
            23 => style.italic = false,
            24 => style.underline = false,
            27 => style.inverse = false,
            29 => style.strikethrough = false,
            30..=37 => style.fg = standard_color(code - 30, false),
            38 => {
                let (color, consumed) = parse_extended_color(&tokens[idx + 1..]);
                if let Some(c) = color {
                    style.fg = Some(c);
                }
                idx += consumed;
            }
            39 => style.fg = None,
            40..=47 => style.bg = standard_color(code - 40, false),
            48 => {
                let (color, consumed) = parse_extended_color(&tokens[idx + 1..]);
                if let Some(c) = color {
                    style.bg = Some(c);
                }
                idx += consumed;
            }
            49 => style.bg = None,
            90..=97 => style.fg = standard_color(code - 90, true),
            100..=107 => style.bg = standard_color(code - 100, true),
            _ => {}
        }

        idx += 1;
    }
}

fn apply_colon_sgr_token(style: &mut AnsiStyle, token: &str) {
    let parts: Vec<&str> = token.split(':').collect();
    if parts.len() < 3 {
        return;
    }
    let is_fg = match parts[0] {
        "38" => true,
        "48" => false,
        _ => return,
    };

    let color = match parts[1] {
        "5" => parts
            .get(2)
            .and_then(|s| s.parse::<u8>().ok())
            .map(AnsiColor::Indexed),
        "2" => {
            // ITU T.416 allows either `38:2:r:g:b` or `38:2:<colorspace>:r:g:b`.
            let offset = if parts.len() >= 6 { 3 } else { 2 };
            let r = parts.get(offset).and_then(|s| s.parse::<u8>().ok());
            let g = parts.get(offset + 1).and_then(|s| s.parse::<u8>().ok());
            let b = parts.get(offset + 2).and_then(|s| s.parse::<u8>().ok());
            match (r, g, b) {
                (Some(r), Some(g), Some(b)) => Some(AnsiColor::Rgb(r, g, b)),
                _ => None,
            }
        }
        _ => None,
    };

    if let Some(c) = color {
        if is_fg {
            style.fg = Some(c);
        } else {
            style.bg = Some(c);
        }
    }
}

fn parse_extended_color(rest: &[&str]) -> (Option<AnsiColor>, usize) {
    let Some(mode) = rest.first().and_then(|s| s.parse::<u16>().ok()) else {
        return (None, 0);
    };

    match mode {
        5 => {
            if let Some(idx) = rest.get(1).and_then(|s| s.parse::<u8>().ok()) {
                (Some(AnsiColor::Indexed(idx)), 2)
            } else {
                (None, 1)
            }
        }
        2 => {
            let r = rest.get(1).and_then(|s| s.parse::<u8>().ok());
            let g = rest.get(2).and_then(|s| s.parse::<u8>().ok());
            let b = rest.get(3).and_then(|s| s.parse::<u8>().ok());
            match (r, g, b) {
                (Some(r), Some(g), Some(b)) => (Some(AnsiColor::Rgb(r, g, b)), 4),
                _ => (None, 1),
            }
        }
        _ => (None, 0),
    }
}

fn standard_color(index: u16, bright: bool) -> Option<AnsiColor> {
    match (index, bright) {
        (0, false) => Some(AnsiColor::Black),
        (1, false) => Some(AnsiColor::Red),
        (2, false) => Some(AnsiColor::Green),
        (3, false) => Some(AnsiColor::Yellow),
        (4, false) => Some(AnsiColor::Blue),
        (5, false) => Some(AnsiColor::Magenta),
        (6, false) => Some(AnsiColor::Cyan),
        (7, false) => Some(AnsiColor::White),
        (0, true) => Some(AnsiColor::BrightBlack),
        (1, true) => Some(AnsiColor::BrightRed),
        (2, true) => Some(AnsiColor::BrightGreen),
        (3, true) => Some(AnsiColor::BrightYellow),
        (4, true) => Some(AnsiColor::BrightBlue),
        (5, true) => Some(AnsiColor::BrightMagenta),
        (6, true) => Some(AnsiColor::BrightCyan),
        (7, true) => Some(AnsiColor::BrightWhite),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_text_produces_single_plain_span() {
        let spans = parse_ansi("hello world");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].text, "hello world");
        assert!(spans[0].style.is_plain());
    }

    #[test]
    fn parses_standard_colors_and_attributes() {
        let input = "\x1b[1;31mError:\x1b[0m \x1b[4;92mok\x1b[24;39m!";
        let spans = parse_ansi(input);
        assert_eq!(spans.len(), 4);

        assert_eq!(spans[0].text, "Error:");
        assert!(spans[0].style.bold);
        assert_eq!(spans[0].style.fg, Some(AnsiColor::Red));

        assert_eq!(spans[1].text, " ");
        assert!(spans[1].style.is_plain());

        assert_eq!(spans[2].text, "ok");
        assert!(spans[2].style.underline);
        assert_eq!(spans[2].style.fg, Some(AnsiColor::BrightGreen));

        assert_eq!(spans[3].text, "!");
        assert!(!spans[3].style.underline);
        assert_eq!(spans[3].style.fg, None);
    }

    #[test]
    fn parses_256_and_truecolor_sequences() {
        let input = "\x1b[38;5;208;48;2;10;20;30morange\x1b[m\x1b[38:2:1:2:3mcolon";
        let spans = parse_ansi(input);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].text, "orange");
        assert_eq!(spans[0].style.fg, Some(AnsiColor::Indexed(208)));
        assert_eq!(spans[0].style.bg, Some(AnsiColor::Rgb(10, 20, 30)));
        assert_eq!(spans[1].text, "colon");
        assert_eq!(spans[1].style.fg, Some(AnsiColor::Rgb(1, 2, 3)));
    }

    #[test]
    fn strip_ansi_removes_sgr_csi_and_osc() {
        let input = "\x1b]0;Title\x07\x1b[31mZeroDivisionError\x1b[0m: \x1b[2Kdivision by zero";
        assert_eq!(strip_ansi(input), "ZeroDivisionError: division by zero");
    }

    #[test]
    fn handles_utf8_and_unterminated_escape() {
        let input = "\x1b[36malpha -> beta\x1b[0m \x1b[33";
        assert_eq!(strip_ansi(input), "alpha -> beta ");
        let spans = parse_ansi(input);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].text, "alpha -> beta");
        assert_eq!(spans[1].text, " ");
    }
}
