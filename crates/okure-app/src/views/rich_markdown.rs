use gpui_kit::component::text::TextView;
use gpui_kit::component::theme::Theme;
use gpui_kit::component::{Icon, IconName, h_flex, v_flex};
use gpui_kit::{
    AnyElement, FontWeight, Hsla, IntoElement, ParentElement, SharedString, StyleRefinement,
    Styled, div, prelude::FluentBuilder, px,
};

use crate::theme::OkurePalette;

const MAX_CALLOUT_DEPTH: usize = 2;

/// GitHub / Obsidian callout severity kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalloutKind {
    Note,
    Tip,
    Important,
    Warning,
    Caution,
}

impl CalloutKind {
    fn from_tag(tag: &str) -> Option<Self> {
        match tag.to_ascii_uppercase().as_str() {
            "NOTE" => Some(Self::Note),
            "TIP" => Some(Self::Tip),
            "IMPORTANT" => Some(Self::Important),
            "WARNING" => Some(Self::Warning),
            "CAUTION" => Some(Self::Caution),
            _ => None,
        }
    }

    fn default_title(self) -> &'static str {
        match self {
            Self::Note => "Note",
            Self::Tip => "Tip",
            Self::Important => "Important",
            Self::Warning => "Warning",
            Self::Caution => "Caution",
        }
    }

    fn icon(self) -> IconName {
        match self {
            Self::Note | Self::Important => IconName::Info,
            Self::Tip => IconName::CircleCheck,
            Self::Warning => IconName::TriangleAlert,
            Self::Caution => IconName::CircleX,
        }
    }

    fn colors(self, palette: &OkurePalette) -> (Hsla, Hsla) {
        match self {
            Self::Note => (palette.badge_info_fg, palette.badge_info_bg),
            Self::Tip => (palette.badge_ok_fg, palette.badge_ok_fg.opacity(0.12)),
            Self::Important => (palette.ochre_accent, palette.ochre_soft_bg),
            Self::Warning => (palette.badge_warn_fg, palette.badge_warn_bg),
            Self::Caution => (palette.badge_err_fg, palette.badge_err_bg),
        }
    }
}

/// Top-level rich Markdown blocks extracted before delegating prose to `TextView`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MarkdownBlock {
    Markdown(String),
    DisplayMath(String),
    Callout {
        kind: CalloutKind,
        title: String,
        body: String,
    },
    HorizontalRule,
}

/// Splits Markdown into prose, display math (`$$...$$` / `\[...\]`), callouts, and rules.
///
/// Fenced code blocks (` ``` ` / `~~~`) are preserved verbatim inside `Markdown` blocks.
pub fn parse_markdown_blocks(md: &str) -> Vec<MarkdownBlock> {
    let lines: Vec<&str> = md.lines().collect();
    let mut blocks = Vec::new();
    let mut md_buf: Vec<&str> = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i];

        if let Some((fch, flen)) = fence {
            md_buf.push(line);
            if is_closing_fence(line, fch, flen) {
                fence = None;
            }
            i += 1;
            continue;
        }

        if let Some((fch, flen)) = parse_opening_fence(line) {
            fence = Some((fch, flen));
            md_buf.push(line);
            i += 1;
            continue;
        }

        let trimmed = line.trim();

        // Single-line $$...$$
        if let Some(after_open) = trimmed.strip_prefix("$$")
            && let Some(expr) = after_open.strip_suffix("$$")
            && !after_open.is_empty()
            && after_open.len() >= 2
        {
            flush_md_buf(&mut md_buf, &mut blocks);
            blocks.push(MarkdownBlock::DisplayMath(expr.trim().to_string()));
            i += 1;
            continue;
        }

        // Multi-line $$ ... $$
        if let Some(after_open) = trimmed.strip_prefix("$$") {
            let mut math_lines = Vec::new();
            if !after_open.trim().is_empty() {
                math_lines.push(after_open.trim());
            }
            let mut j = i + 1;
            let mut closed = false;
            while j < lines.len() {
                let lt = lines[j].trim();
                if let Some(before_close) = lt.strip_suffix("$$") {
                    if !before_close.trim().is_empty() {
                        math_lines.push(before_close.trim());
                    }
                    closed = true;
                    j += 1;
                    break;
                }
                math_lines.push(lines[j].trim());
                j += 1;
            }
            if closed {
                flush_md_buf(&mut md_buf, &mut blocks);
                blocks.push(MarkdownBlock::DisplayMath(math_lines.join("\n")));
                i = j;
                continue;
            }
        }

        // Single-line \[...\]
        if let Some(after_open) = trimmed.strip_prefix("\\[")
            && let Some(expr) = after_open.strip_suffix("\\]")
        {
            flush_md_buf(&mut md_buf, &mut blocks);
            blocks.push(MarkdownBlock::DisplayMath(expr.trim().to_string()));
            i += 1;
            continue;
        }

        // Multi-line \[ ... \]
        if let Some(after_open) = trimmed.strip_prefix("\\[") {
            let mut math_lines = Vec::new();
            if !after_open.trim().is_empty() {
                math_lines.push(after_open.trim());
            }
            let mut j = i + 1;
            let mut closed = false;
            while j < lines.len() {
                let lt = lines[j].trim();
                if let Some(before_close) = lt.strip_suffix("\\]") {
                    if !before_close.trim().is_empty() {
                        math_lines.push(before_close.trim());
                    }
                    closed = true;
                    j += 1;
                    break;
                }
                math_lines.push(lines[j].trim());
                j += 1;
            }
            if closed {
                flush_md_buf(&mut md_buf, &mut blocks);
                blocks.push(MarkdownBlock::DisplayMath(math_lines.join("\n")));
                i = j;
                continue;
            }
        }

        // Callout: > [!KIND] optional title
        if let Some((kind, title)) = parse_callout_header(line) {
            flush_md_buf(&mut md_buf, &mut blocks);
            let mut body_lines = Vec::new();
            let mut j = i + 1;
            while j < lines.len() {
                if let Some(stripped) = strip_blockquote_prefix(lines[j]) {
                    body_lines.push(stripped);
                    j += 1;
                } else {
                    break;
                }
            }
            blocks.push(MarkdownBlock::Callout {
                kind,
                title,
                body: body_lines.join("\n").trim().to_string(),
            });
            i = j;
            continue;
        }

        // Horizontal rule
        if is_horizontal_rule(trimmed) {
            flush_md_buf(&mut md_buf, &mut blocks);
            blocks.push(MarkdownBlock::HorizontalRule);
            i += 1;
            continue;
        }

        md_buf.push(line);
        i += 1;
    }

    flush_md_buf(&mut md_buf, &mut blocks);
    blocks
}

fn flush_md_buf(buf: &mut Vec<&str>, blocks: &mut Vec<MarkdownBlock>) {
    while buf.first().is_some_and(|l| l.trim().is_empty()) {
        buf.remove(0);
    }
    while buf.last().is_some_and(|l| l.trim().is_empty()) {
        buf.pop();
    }
    if !buf.is_empty() {
        blocks.push(MarkdownBlock::Markdown(buf.join("\n")));
        buf.clear();
    }
}

fn parse_opening_fence(line: &str) -> Option<(char, usize)> {
    let trimmed_start = line.trim_start_matches(' ');
    if line.len().saturating_sub(trimmed_start.len()) > 3 {
        return None;
    }
    let ch = trimmed_start.chars().next()?;
    if ch != '`' && ch != '~' {
        return None;
    }
    let count = trimmed_start.chars().take_while(|c| *c == ch).count();
    if count >= 3 { Some((ch, count)) } else { None }
}

fn is_closing_fence(line: &str, ch: char, min_len: usize) -> bool {
    let trimmed = line.trim_start_matches(' ');
    if line.len().saturating_sub(trimmed.len()) > 3 {
        return false;
    }
    let count = trimmed.chars().take_while(|c| *c == ch).count();
    count >= min_len && trimmed[count * ch.len_utf8()..].trim().is_empty()
}

fn strip_blockquote_prefix(line: &str) -> Option<&str> {
    let trimmed_start = line.trim_start_matches(' ');
    if line.len().saturating_sub(trimmed_start.len()) > 3 {
        return None;
    }
    let rest = trimmed_start.strip_prefix('>')?;
    Some(rest.strip_prefix(' ').unwrap_or(rest))
}

fn parse_callout_header(line: &str) -> Option<(CalloutKind, String)> {
    let inner = strip_blockquote_prefix(line)?.trim();
    let after_open = inner.strip_prefix("[!")?;
    let end = after_open.find(']')?;
    let tag = &after_open[..end];
    let kind = CalloutKind::from_tag(tag)?;
    let custom = after_open[end + 1..].trim();
    let title = if custom.is_empty() {
        kind.default_title().to_string()
    } else {
        custom.to_string()
    };
    Some((kind, title))
}

fn is_horizontal_rule(trimmed: &str) -> bool {
    if trimmed.len() < 3 {
        return false;
    }
    let mut marker: Option<char> = None;
    let mut count = 0usize;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if !matches!(ch, '-' | '*' | '_') {
            return false;
        }
        if let Some(m) = marker {
            if m != ch {
                return false;
            }
        } else {
            marker = Some(ch);
        }
        count += 1;
    }
    count >= 3
}

/// Converts inline `$...$` and `\(...\)` LaTeX expressions to Unicode, skipping code.
pub fn preprocess_inline_math(md: &str) -> String {
    let mut out = String::with_capacity(md.len());
    let mut fence: Option<(char, usize)> = None;
    let lines: Vec<&str> = md.split('\n').collect();

    for (line_ix, line) in lines.iter().enumerate() {
        if line_ix > 0 {
            out.push('\n');
        }
        if let Some((fch, flen)) = fence {
            out.push_str(line);
            if is_closing_fence(line, fch, flen) {
                fence = None;
            }
            continue;
        }
        if let Some((fch, flen)) = parse_opening_fence(line) {
            fence = Some((fch, flen));
            out.push_str(line);
            continue;
        }
        preprocess_inline_line(line, &mut out);
    }

    out
}

fn preprocess_inline_line(line: &str, out: &mut String) {
    let bytes = line.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        // Inline code spans (`...`, ``...``, ...)
        if bytes[i] == b'`' {
            let start = i;
            while i < bytes.len() && bytes[i] == b'`' {
                i += 1;
            }
            let tick_len = i - start;
            if let Some(end_rel) = find_closing_ticks(&bytes[i..], tick_len) {
                let end = i + end_rel + tick_len;
                out.push_str(&line[start..end]);
                i = end;
                continue;
            }
            out.push_str(&line[start..i]);
            continue;
        }

        // Escaped dollar \$
        if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1] == b'$' {
            out.push_str("\\$");
            i += 2;
            continue;
        }

        // \( ... \) inline math
        if bytes[i] == b'\\'
            && i + 1 < bytes.len()
            && bytes[i + 1] == b'('
            && let Some(rel) = line[i + 2..].find("\\)")
        {
            let expr = &line[i + 2..i + 2 + rel];
            out.push_str(&format_inline_latex(expr));
            i = i + 2 + rel + 2;
            continue;
        }

        // $ ... $ inline math (skip $$, currency like $100)
        if bytes[i] == b'$' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'$' {
                out.push_str("$$");
                i += 2;
                continue;
            }
            let prev_is_digit = i > 0 && bytes[i - 1].is_ascii_digit();
            let next_is_space = i + 1 >= bytes.len() || bytes[i + 1].is_ascii_whitespace();
            if !prev_is_digit
                && !next_is_space
                && let Some(end) = find_inline_dollar_close(line, i + 1)
            {
                let expr = &line[i + 1..end];
                if !looks_like_currency(expr, line.as_bytes().get(end + 1).copied()) {
                    out.push_str(&format_inline_latex(expr));
                    i = end + 1;
                    continue;
                }
            }
            out.push('$');
            i += 1;
            continue;
        }

        let Some(ch) = line[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
}

fn find_closing_ticks(haystack: &[u8], tick_len: usize) -> Option<usize> {
    let mut i = 0;
    while i < haystack.len() {
        if haystack[i] == b'`' {
            let start = i;
            while i < haystack.len() && haystack[i] == b'`' {
                i += 1;
            }
            if i - start == tick_len {
                return Some(start);
            }
        } else {
            i += 1;
        }
    }
    None
}

fn find_inline_dollar_close(line: &str, start: usize) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == b'`' {
            return None;
        }
        if bytes[i] == b'$' {
            if i == start {
                return None;
            }
            if i + 1 < bytes.len() && bytes[i + 1] == b'$' {
                return None;
            }
            if bytes[i - 1].is_ascii_whitespace() {
                return None;
            }
            return Some(i);
        }
        i += 1;
    }
    None
}

fn looks_like_currency(expr: &str, next_byte: Option<u8>) -> bool {
    if next_byte.is_some_and(|b| b.is_ascii_digit()) {
        return true;
    }
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return true;
    }
    let starts_with_digit = trimmed.bytes().next().is_some_and(|b| b.is_ascii_digit());
    let has_math_marker = trimmed.contains('\\')
        || trimmed.contains('^')
        || trimmed.contains('_')
        || trimmed.contains('=')
        || trimmed.contains('+')
        || trimmed.contains('*')
        || trimmed.contains('/');
    starts_with_digit && !has_math_marker && trimmed.contains(' ')
}

/// Formats an inline LaTeX expression into compact readable Unicode text.
pub fn format_inline_latex(expr: &str) -> String {
    let nodes = parse_latex_math(expr);
    let mut out = String::new();
    for (idx, node) in nodes.iter().enumerate() {
        if idx > 0 && needs_space_between(&nodes[idx - 1], node) {
            out.push(' ');
        }
        format_math_node_unicode(node, &mut out);
    }
    out
}

fn needs_space_between(prev: &MathNode, cur: &MathNode) -> bool {
    matches!(prev, MathNode::Op(_)) || matches!(cur, MathNode::Op(_))
}

fn format_math_node_unicode(node: &MathNode, out: &mut String) {
    match node {
        MathNode::Text(s) | MathNode::Bold(s) | MathNode::Var(s) | MathNode::Op(s) => {
            out.push_str(s);
        }
        MathNode::BigOp { sym, sub, sup } => {
            out.push_str(sym);
            if let Some(sub) = sub {
                let mut s = String::new();
                for n in sub {
                    format_math_node_unicode(n, &mut s);
                }
                push_subscript_unicode(&s, out);
            }
            if let Some(sup) = sup {
                let mut s = String::new();
                for n in sup {
                    format_math_node_unicode(n, &mut s);
                }
                push_superscript_unicode(&s, out);
            }
        }
        MathNode::Frac(num, den) => {
            let mut n = String::new();
            for item in num {
                format_math_node_unicode(item, &mut n);
            }
            let mut d = String::new();
            for item in den {
                format_math_node_unicode(item, &mut d);
            }
            if n.chars().count() <= 2 && d.chars().count() <= 2 {
                out.push_str(&n);
                out.push('/');
                out.push_str(&d);
            } else {
                out.push('(');
                out.push_str(&n);
                out.push_str(")/(");
                out.push_str(&d);
                out.push(')');
            }
        }
        MathNode::Sqrt(idx, body) => {
            if let Some(idx) = idx {
                let mut i = String::new();
                for item in idx {
                    format_math_node_unicode(item, &mut i);
                }
                push_superscript_unicode(&i, out);
            }
            out.push('√');
            let mut b = String::new();
            for item in body {
                format_math_node_unicode(item, &mut b);
            }
            if b.chars().count() == 1 {
                out.push_str(&b);
            } else {
                out.push('(');
                out.push_str(&b);
                out.push(')');
            }
        }
        MathNode::Script { base, sub, sup } => {
            format_math_node_unicode(base, out);
            if let Some(sub) = sub {
                let mut s = String::new();
                for n in sub {
                    format_math_node_unicode(n, &mut s);
                }
                push_subscript_unicode(&s, out);
            }
            if let Some(sup) = sup {
                let mut s = String::new();
                for n in sup {
                    format_math_node_unicode(n, &mut s);
                }
                push_superscript_unicode(&s, out);
            }
        }
        MathNode::Delimited { open, inner, close } => {
            out.push_str(open);
            for item in inner {
                format_math_node_unicode(item, out);
            }
            out.push_str(close);
        }
        MathNode::Matrix { open, close, rows } => {
            out.push_str(open);
            for (r_ix, row) in rows.iter().enumerate() {
                if r_ix > 0 {
                    out.push_str("; ");
                }
                for (c_ix, cell) in row.iter().enumerate() {
                    if c_ix > 0 {
                        out.push_str(", ");
                    }
                    for item in cell {
                        format_math_node_unicode(item, out);
                    }
                }
            }
            out.push_str(close);
        }
        MathNode::Accent { kind, inner } => {
            let mut s = String::new();
            for item in inner {
                format_math_node_unicode(item, &mut s);
            }
            out.push_str(&s);
            out.push(match kind {
                AccentKind::Hat => '\u{0302}',
                AccentKind::Bar => '\u{0304}',
                AccentKind::Vec => '\u{20D7}',
                AccentKind::Tilde => '\u{0303}',
            });
        }
    }
}

fn push_superscript_unicode(src: &str, out: &mut String) {
    let converted: Option<String> = src.chars().map(to_superscript_char).collect();
    if let Some(s) = converted {
        out.push_str(&s);
    } else {
        out.push('^');
        if src.chars().count() == 1 {
            out.push_str(src);
        } else {
            out.push('(');
            out.push_str(src);
            out.push(')');
        }
    }
}

fn push_subscript_unicode(src: &str, out: &mut String) {
    let converted: Option<String> = src.chars().map(to_subscript_char).collect();
    if let Some(s) = converted {
        out.push_str(&s);
    } else {
        out.push('_');
        if src.chars().count() == 1 {
            out.push_str(src);
        } else {
            out.push('(');
            out.push_str(src);
            out.push(')');
        }
    }
}

fn to_superscript_char(ch: char) -> Option<char> {
    Some(match ch {
        '0' => '⁰',
        '1' => '¹',
        '2' => '²',
        '3' => '³',
        '4' => '⁴',
        '5' => '⁵',
        '6' => '⁶',
        '7' => '⁷',
        '8' => '⁸',
        '9' => '⁹',
        '+' => '⁺',
        '-' | '−' => '⁻',
        '=' => '⁼',
        '(' => '⁽',
        ')' => '⁾',
        'n' => 'ⁿ',
        'i' => 'ⁱ',
        'T' => 'ᵀ',
        _ => return None,
    })
}

fn to_subscript_char(ch: char) -> Option<char> {
    Some(match ch {
        '0' => '₀',
        '1' => '₁',
        '2' => '₂',
        '3' => '₃',
        '4' => '₄',
        '5' => '₅',
        '6' => '₆',
        '7' => '₇',
        '8' => '₈',
        '9' => '₉',
        '+' => '₊',
        '-' | '−' => '₋',
        '=' => '₌',
        '(' => '₍',
        ')' => '₎',
        'a' => 'ₐ',
        'e' => 'ₑ',
        'i' => 'ᵢ',
        'j' => 'ⱼ',
        'k' => 'ₖ',
        'm' => 'ₘ',
        'n' => 'ₙ',
        'o' => 'ₒ',
        'p' => 'ₚ',
        'r' => 'ᵣ',
        's' => 'ₛ',
        't' => 'ₜ',
        'u' => 'ᵤ',
        'v' => 'ᵥ',
        'x' => 'ₓ',
        _ => return None,
    })
}

/// Accent styles drawn above math nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccentKind {
    Hat,
    Bar,
    Vec,
    Tilde,
}

/// AST node for native 2D LaTeX rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MathNode {
    Text(String),
    Bold(String),
    Var(String),
    Op(String),
    BigOp {
        sym: String,
        sub: Option<Vec<MathNode>>,
        sup: Option<Vec<MathNode>>,
    },
    Frac(Vec<MathNode>, Vec<MathNode>),
    Sqrt(Option<Vec<MathNode>>, Vec<MathNode>),
    Script {
        base: Box<MathNode>,
        sub: Option<Vec<MathNode>>,
        sup: Option<Vec<MathNode>>,
    },
    Delimited {
        open: String,
        inner: Vec<MathNode>,
        close: String,
    },
    Matrix {
        open: String,
        close: String,
        rows: Vec<Vec<Vec<MathNode>>>,
    },
    Accent {
        kind: AccentKind,
        inner: Vec<MathNode>,
    },
}

/// Parses a subset of LaTeX math into a 2D [`MathNode`] AST.
pub fn parse_latex_math(src: &str) -> Vec<MathNode> {
    let mut parser = LatexParser { src, pos: 0 };
    parser.parse_seq(None)
}

struct LatexParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> LatexParser<'a> {
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn next_char(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.peek() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn starts_with(&self, s: &str) -> bool {
        self.rest().starts_with(s)
    }

    fn parse_seq(&mut self, stop_at: Option<&str>) -> Vec<MathNode> {
        let mut nodes: Vec<MathNode> = Vec::new();
        loop {
            self.skip_ws();
            if self.pos >= self.src.len() {
                break;
            }
            if let Some(stop) = stop_at
                && self.starts_with(stop)
            {
                break;
            }
            if self.starts_with("\\right") {
                break;
            }
            if self.starts_with("\\\\") || self.starts_with("&") {
                break;
            }
            if self.peek() == Some('}') {
                break;
            }

            let Some(mut node) = self.parse_atom() else {
                break;
            };

            // Attach trailing _sub / ^sup in either order.
            let mut sub: Option<Vec<MathNode>> = None;
            let mut sup: Option<Vec<MathNode>> = None;
            loop {
                self.skip_ws();
                if self.peek() == Some('_') && sub.is_none() {
                    self.next_char();
                    sub = Some(self.parse_script_arg());
                } else if self.peek() == Some('^') && sup.is_none() {
                    self.next_char();
                    sup = Some(self.parse_script_arg());
                } else {
                    break;
                }
            }

            if sub.is_some() || sup.is_some() {
                match &mut node {
                    MathNode::BigOp {
                        sub: op_sub,
                        sup: op_sup,
                        ..
                    } => {
                        *op_sub = sub;
                        *op_sup = sup;
                    }
                    _ => {
                        node = MathNode::Script {
                            base: Box::new(node),
                            sub,
                            sup,
                        };
                    }
                }
            }

            nodes.push(node);
        }
        nodes
    }

    fn parse_script_arg(&mut self) -> Vec<MathNode> {
        self.skip_ws();
        if self.peek() == Some('{') {
            self.parse_braced_nodes()
        } else if let Some(atom) = self.parse_atom() {
            vec![atom]
        } else {
            Vec::new()
        }
    }

    fn parse_braced_raw(&mut self) -> String {
        self.skip_ws();
        if self.peek() != Some('{') {
            return self.next_char().map(|c| c.to_string()).unwrap_or_default();
        }
        self.next_char(); // '{'
        let mut depth = 1usize;
        let mut out = String::new();
        while let Some(ch) = self.next_char() {
            match ch {
                '\\' => {
                    if let Some(next) = self.next_char() {
                        match next {
                            '_' | '{' | '}' | '%' | '$' | '&' | '#' => out.push(next),
                            ' ' | ',' | ';' | ':' => out.push(' '),
                            _ => {
                                out.push('\\');
                                out.push(next);
                            }
                        }
                    }
                }
                '{' => {
                    depth += 1;
                    out.push('{');
                }
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                    out.push('}');
                }
                _ => out.push(ch),
            }
        }
        out
    }

    fn parse_braced_nodes(&mut self) -> Vec<MathNode> {
        self.skip_ws();
        if self.peek() != Some('{') {
            return self.parse_atom().into_iter().collect();
        }
        self.next_char(); // '{'
        let inner = self.parse_seq(Some("}"));
        if self.peek() == Some('}') {
            self.next_char();
        }
        inner
    }

    fn parse_bracket_nodes(&mut self) -> Option<Vec<MathNode>> {
        self.skip_ws();
        if self.peek() != Some('[') {
            return None;
        }
        self.next_char(); // '['
        let inner = self.parse_seq(Some("]"));
        if self.peek() == Some(']') {
            self.next_char();
        }
        Some(inner)
    }

    fn parse_atom(&mut self) -> Option<MathNode> {
        self.skip_ws();
        let ch = self.peek()?;
        match ch {
            '{' => {
                let inner = self.parse_braced_nodes();
                Some(if inner.len() == 1 {
                    inner
                        .into_iter()
                        .next()
                        .unwrap_or(MathNode::Text(String::new()))
                } else {
                    MathNode::Delimited {
                        open: String::new(),
                        inner,
                        close: String::new(),
                    }
                })
            }
            '\\' => self.parse_command(),
            '0'..='9' => {
                let mut s = String::new();
                while let Some(c) = self.peek() {
                    if c.is_ascii_digit() || c == '.' {
                        s.push(c);
                        self.next_char();
                    } else {
                        break;
                    }
                }
                Some(MathNode::Text(s))
            }
            'a'..='z' | 'A'..='Z' => {
                self.next_char();
                Some(MathNode::Var(ch.to_string()))
            }
            '+' | '=' | '<' | '>' => {
                self.next_char();
                Some(MathNode::Op(ch.to_string()))
            }
            '-' => {
                self.next_char();
                Some(MathNode::Op("−".to_string()))
            }
            _ => {
                self.next_char();
                Some(MathNode::Text(ch.to_string()))
            }
        }
    }

    fn parse_command_name(&mut self) -> String {
        let mut name = String::new();
        while let Some(ch) = self.peek() {
            if ch.is_ascii_alphabetic() {
                name.push(ch);
                self.next_char();
            } else {
                break;
            }
        }
        name
    }

    fn parse_delim_token(&mut self) -> String {
        self.skip_ws();
        if self.peek() == Some('\\') {
            self.next_char();
            if let Some(ch) = self.peek()
                && !ch.is_ascii_alphabetic()
            {
                self.next_char();
                return match ch {
                    '|' => "‖".to_string(),
                    '{' => "{".to_string(),
                    '}' => "}".to_string(),
                    _ => ch.to_string(),
                };
            }
            let cmd = self.parse_command_name();
            return match cmd.as_str() {
                "langle" => "⟨".to_string(),
                "rangle" => "⟩".to_string(),
                "lfloor" => "⌊".to_string(),
                "rfloor" => "⌋".to_string(),
                "lceil" => "⌈".to_string(),
                "rceil" => "⌉".to_string(),
                "lbrace" => "{".to_string(),
                "rbrace" => "}".to_string(),
                "Vert" | "lVert" | "rVert" => "‖".to_string(),
                "vert" | "lvert" | "rvert" => "|".to_string(),
                _ => String::new(),
            };
        }
        match self.next_char() {
            Some('.') => String::new(),
            Some(c) => c.to_string(),
            None => String::new(),
        }
    }

    fn parse_command(&mut self) -> Option<MathNode> {
        self.next_char(); // '\\'
        let next = self.peek()?;
        if !next.is_ascii_alphabetic() {
            self.next_char();
            return Some(match next {
                '|' => MathNode::Text("‖".to_string()),
                '{' => MathNode::Text("{".to_string()),
                '}' => MathNode::Text("}".to_string()),
                '_' => MathNode::Text("_".to_string()),
                '%' => MathNode::Text("%".to_string()),
                '$' => MathNode::Text("$".to_string()),
                '&' => MathNode::Text("&".to_string()),
                ',' | ';' | ':' | ' ' | '!' => MathNode::Text(" ".to_string()),
                _ => MathNode::Text(next.to_string()),
            });
        }

        let cmd = self.parse_command_name();
        match cmd.as_str() {
            "frac" | "dfrac" | "tfrac" | "cfrac" => {
                let num = self.parse_braced_nodes();
                let den = self.parse_braced_nodes();
                Some(MathNode::Frac(num, den))
            }
            "sqrt" => {
                let idx = self.parse_bracket_nodes();
                let body = self.parse_braced_nodes();
                Some(MathNode::Sqrt(idx, body))
            }
            "text" | "mathrm" | "textrm" | "operatorname" | "mathsf" | "texttt" => {
                Some(MathNode::Text(self.parse_braced_raw()))
            }
            "mathbf" | "textbf" | "boldsymbol" | "bm" => {
                Some(MathNode::Bold(self.parse_braced_raw()))
            }
            "mathbb" => {
                let raw = self.parse_braced_raw();
                Some(MathNode::Text(map_mathbb(&raw)))
            }
            "mathcal" | "mathscr" => {
                let raw = self.parse_braced_raw();
                Some(MathNode::Var(raw))
            }
            "hat" | "widehat" => Some(MathNode::Accent {
                kind: AccentKind::Hat,
                inner: self.parse_braced_nodes(),
            }),
            "bar" | "overline" => Some(MathNode::Accent {
                kind: AccentKind::Bar,
                inner: self.parse_braced_nodes(),
            }),
            "vec" | "overrightarrow" => Some(MathNode::Accent {
                kind: AccentKind::Vec,
                inner: self.parse_braced_nodes(),
            }),
            "tilde" | "widetilde" => Some(MathNode::Accent {
                kind: AccentKind::Tilde,
                inner: self.parse_braced_nodes(),
            }),
            "left" => {
                let open = self.parse_delim_token();
                let inner = self.parse_seq(Some("\\right"));
                let close = if self.starts_with("\\right") {
                    self.pos += "\\right".len();
                    self.parse_delim_token()
                } else {
                    String::new()
                };
                Some(MathNode::Delimited { open, inner, close })
            }
            "begin" => self.parse_environment(),
            "sum" => Some(MathNode::BigOp {
                sym: "∑".to_string(),
                sub: None,
                sup: None,
            }),
            "prod" => Some(MathNode::BigOp {
                sym: "∏".to_string(),
                sub: None,
                sup: None,
            }),
            "coprod" => Some(MathNode::BigOp {
                sym: "∐".to_string(),
                sub: None,
                sup: None,
            }),
            "int" => Some(MathNode::BigOp {
                sym: "∫".to_string(),
                sub: None,
                sup: None,
            }),
            "iint" => Some(MathNode::BigOp {
                sym: "∬".to_string(),
                sub: None,
                sup: None,
            }),
            "oint" => Some(MathNode::BigOp {
                sym: "∮".to_string(),
                sub: None,
                sup: None,
            }),
            "lim" | "max" | "min" | "sup" | "inf" | "argmax" | "argmin" => Some(MathNode::BigOp {
                sym: cmd,
                sub: None,
                sup: None,
            }),
            "sin" | "cos" | "tan" | "log" | "ln" | "exp" | "softmax" | "relu" | "det" | "tr"
            | "dim" | "rank" | "norm" | "sign" | "diag" | "var" | "cov" | "Pr" => {
                Some(MathNode::Text(cmd))
            }
            "quad" => Some(MathNode::Text("  ".to_string())),
            "qquad" => Some(MathNode::Text("    ".to_string())),
            _ => {
                if let Some(op) = lookup_operator(&cmd) {
                    Some(MathNode::Op(op.to_string()))
                } else if let Some(sym) = lookup_greek_or_symbol(&cmd) {
                    Some(MathNode::Var(sym.to_string()))
                } else {
                    Some(MathNode::Text(cmd))
                }
            }
        }
    }

    fn parse_environment(&mut self) -> Option<MathNode> {
        let env = self.parse_braced_raw();
        let (open, close) = match env.as_str() {
            "bmatrix" => ("[", "]"),
            "pmatrix" => ("(", ")"),
            "vmatrix" => ("|", "|"),
            "Vmatrix" => ("‖", "‖"),
            "Bmatrix" => ("{", "}"),
            "cases" => ("{", ""),
            "matrix" | "aligned" | "align" | "align*" => ("", ""),
            _ => ("", ""),
        };
        let end_tag = format!("\\end{{{env}}}");
        let mut rows: Vec<Vec<Vec<MathNode>>> = Vec::new();

        loop {
            self.skip_ws();
            if self.pos >= self.src.len() {
                break;
            }
            if self.starts_with(&end_tag) {
                self.pos += end_tag.len();
                break;
            }
            let mut row: Vec<Vec<MathNode>> = Vec::new();
            loop {
                let cell = self.parse_seq(Some(&end_tag));
                row.push(cell);
                self.skip_ws();
                if self.starts_with("&") {
                    self.pos += 1;
                    continue;
                }
                break;
            }
            rows.push(row);
            self.skip_ws();
            if self.starts_with("\\\\") {
                self.pos += 2;
            } else if self.starts_with(&end_tag) {
                self.pos += end_tag.len();
                break;
            } else {
                break;
            }
        }

        Some(MathNode::Matrix {
            open: open.to_string(),
            close: close.to_string(),
            rows,
        })
    }
}

fn map_mathbb(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        out.push(match ch {
            'R' => 'ℝ',
            'N' => 'ℕ',
            'Z' => 'ℤ',
            'Q' => 'ℚ',
            'C' => 'ℂ',
            'P' => 'ℙ',
            'E' => '𝔼',
            'H' => 'ℍ',
            '1' => '𝟙',
            other => other,
        });
    }
    out
}

fn lookup_operator(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        "cdot" => "·",
        "times" => "×",
        "div" => "÷",
        "pm" => "±",
        "mp" => "∓",
        "odot" => "⊙",
        "oplus" => "⊕",
        "otimes" => "⊗",
        "leq" | "le" => "≤",
        "geq" | "ge" => "≥",
        "neq" | "ne" => "≠",
        "approx" => "≈",
        "equiv" => "≡",
        "sim" => "∼",
        "simeq" => "≃",
        "propto" => "∝",
        "to" | "rightarrow" => "→",
        "leftarrow" => "←",
        "leftrightarrow" => "↔",
        "Rightarrow" => "⇒",
        "Leftarrow" => "⇐",
        "Leftrightarrow" | "iff" => "⇔",
        "mapsto" => "↦",
        "in" => "∈",
        "notin" => "∉",
        "ni" => "∋",
        "subset" => "⊂",
        "subseteq" => "⊆",
        "supset" => "⊃",
        "supseteq" => "⊇",
        "cup" => "∪",
        "cap" => "∩",
        "setminus" => "∖",
        "land" | "wedge" => "∧",
        "lor" | "vee" => "∨",
        "mid" => "∣",
        "parallel" => "∥",
        "perp" => "⊥",
        _ => return None,
    })
}

fn lookup_greek_or_symbol(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" | "varepsilon" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" | "vartheta" => "θ",
        "iota" => "ι",
        "kappa" => "κ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "pi" | "varpi" => "π",
        "rho" | "varrho" => "ρ",
        "sigma" | "varsigma" => "σ",
        "tau" => "τ",
        "upsilon" => "υ",
        "phi" => "φ",
        "varphi" => "ϕ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",
        "Gamma" => "Γ",
        "Delta" => "Δ",
        "Theta" => "Θ",
        "Lambda" => "Λ",
        "Xi" => "Ξ",
        "Pi" => "Π",
        "Sigma" => "Σ",
        "Upsilon" => "Υ",
        "Phi" => "Φ",
        "Psi" => "Ψ",
        "Omega" => "Ω",
        "infty" => "∞",
        "nabla" => "∇",
        "partial" => "∂",
        "forall" => "∀",
        "exists" => "∃",
        "emptyset" | "varnothing" => "∅",
        "dots" | "ldots" => "…",
        "cdots" => "⋯",
        "vdots" => "⋮",
        "ddots" => "⋱",
        "top" => "⊤",
        "angle" => "∠",
        "degree" => "°",
        "ell" => "ℓ",
        "prime" => "′",
        _ => return None,
    })
}

/// Pre-parsed rich Markdown block with stable `SharedString` allocations and 2D math ASTs.
///
/// Retaining these across frames lets `TextView::markdown` hit its O(1) pointer-identity check
/// (`current.as_ptr() == text.as_ptr()`) and avoids re-running Markdown/LaTeX parsing on hover
/// or scroll frames.
#[derive(Debug, Clone)]
pub enum CachedMarkdownBlock {
    Markdown(SharedString),
    DisplayMath(Vec<Vec<MathNode>>),
    Callout {
        kind: CalloutKind,
        title: SharedString,
        body_blocks: Vec<CachedMarkdownBlock>,
    },
    HorizontalRule,
}

/// Cached rich Markdown document ready for fast per-frame or virtualized rendering.
#[derive(Debug, Clone, Default)]
pub struct ParsedRichMarkdown {
    pub blocks: Vec<CachedMarkdownBlock>,
}

/// Parses Markdown once into cached blocks with stable `SharedString` prose and 2D math ASTs.
pub fn parse_rich_markdown(md: &str) -> ParsedRichMarkdown {
    ParsedRichMarkdown {
        blocks: parse_cached_blocks_inner(md, 0, None),
    }
}

/// Parses Markdown into chunked cached blocks so long documents can be virtualized in `gpui::list`.
///
/// Long prose blocks are split at blank-line or heading boundaries (never inside fenced code
/// blocks or contiguous tables) into chunks of roughly `max_lines_per_chunk` lines.
pub fn parse_rich_markdown_chunked(md: &str, max_lines_per_chunk: usize) -> ParsedRichMarkdown {
    ParsedRichMarkdown {
        blocks: parse_cached_blocks_inner(md, 0, Some(max_lines_per_chunk.max(6))),
    }
}

fn parse_cached_blocks_inner(
    md: &str,
    depth: usize,
    max_lines_per_chunk: Option<usize>,
) -> Vec<CachedMarkdownBlock> {
    let raw_blocks = parse_markdown_blocks(md);
    let mut out = Vec::with_capacity(raw_blocks.len());
    for block in raw_blocks {
        match block {
            MarkdownBlock::Markdown(text) => {
                if let Some(limit) = max_lines_per_chunk {
                    for chunk in split_markdown_into_chunks(&text, limit) {
                        let processed = preprocess_inline_math(&chunk);
                        out.push(CachedMarkdownBlock::Markdown(processed.into()));
                    }
                } else {
                    let processed = preprocess_inline_math(&text);
                    out.push(CachedMarkdownBlock::Markdown(processed.into()));
                }
            }
            MarkdownBlock::DisplayMath(expr) => {
                out.push(CachedMarkdownBlock::DisplayMath(parse_display_math_lines(
                    &expr,
                )));
            }
            MarkdownBlock::Callout { kind, title, body } => {
                let body_blocks = if body.is_empty() {
                    Vec::new()
                } else if depth < MAX_CALLOUT_DEPTH {
                    parse_cached_blocks_inner(&body, depth + 1, None)
                } else {
                    vec![CachedMarkdownBlock::Markdown(
                        preprocess_inline_math(&body).into(),
                    )]
                };
                out.push(CachedMarkdownBlock::Callout {
                    kind,
                    title: title.into(),
                    body_blocks,
                });
            }
            MarkdownBlock::HorizontalRule => out.push(CachedMarkdownBlock::HorizontalRule),
        }
    }
    out
}

fn parse_display_math_lines(expr: &str) -> Vec<Vec<MathNode>> {
    let trimmed = expr.trim();
    let lines: Vec<&str> = if trimmed.contains("\\\\") && !trimmed.contains("\\begin{") {
        trimmed.split("\\\\").map(str::trim).collect()
    } else {
        vec![trimmed]
    };
    lines.into_iter().map(parse_latex_math).collect()
}

fn split_markdown_into_chunks(md: &str, max_lines: usize) -> Vec<String> {
    let lines: Vec<&str> = md.lines().collect();
    if lines.len() <= max_lines {
        return vec![md.to_string()];
    }

    let mut chunks = Vec::new();
    let mut cur: Vec<&str> = Vec::new();
    let mut fence: Option<(char, usize)> = None;

    for (ix, &line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        let in_fence_before = fence.is_some();

        if let Some((fch, flen)) = fence {
            cur.push(line);
            if is_closing_fence(line, fch, flen) {
                fence = None;
            }
            continue;
        }

        if let Some((fch, flen)) = parse_opening_fence(line) {
            if !cur.is_empty() && cur.len() >= max_lines / 2 {
                push_trimmed_chunk(&mut cur, &mut chunks);
            }
            fence = Some((fch, flen));
            cur.push(line);
            continue;
        }

        // Start a new chunk cleanly before headings when current chunk already has content.
        let is_heading = trimmed.starts_with('#')
            && trimmed
                .trim_start_matches('#')
                .starts_with(char::is_whitespace);
        if !in_fence_before && is_heading && !cur.is_empty() && cur.len() >= 4 {
            push_trimmed_chunk(&mut cur, &mut chunks);
        }

        cur.push(line);

        // Split on blank line once chunk reaches target size, avoiding splitting mid-table.
        let next_is_table = lines
            .get(ix + 1)
            .is_some_and(|next| next.trim_start().starts_with('|'));
        if trimmed.is_empty() && cur.len() >= max_lines && !next_is_table {
            push_trimmed_chunk(&mut cur, &mut chunks);
        }
    }

    push_trimmed_chunk(&mut cur, &mut chunks);
    if chunks.is_empty() {
        chunks.push(md.to_string());
    }
    chunks
}

fn push_trimmed_chunk(cur: &mut Vec<&str>, chunks: &mut Vec<String>) {
    while cur.first().is_some_and(|l| l.trim().is_empty()) {
        cur.remove(0);
    }
    while cur.last().is_some_and(|l| l.trim().is_empty()) {
        cur.pop();
    }
    if !cur.is_empty() {
        chunks.push(cur.join("\n"));
        cur.clear();
    }
}

fn rich_markdown_styles(
    theme: &Theme,
    palette: &OkurePalette,
) -> (StyleRefinement, StyleRefinement, StyleRefinement) {
    let inline_code_style = StyleRefinement::default()
        .bg(palette.surface_elevated)
        .border_1()
        .border_color(theme.border.opacity(0.6))
        .rounded(px(4.))
        .px(px(4.))
        .py(px(1.))
        .text_color(palette.ochre_accent);
    let blockquote_style = StyleRefinement::default()
        .border_l_2()
        .border_color(palette.ochre_accent.opacity(0.65))
        .bg(palette.surface_card)
        .rounded(px(4.))
        .pl(px(12.))
        .py(px(6.));
    let list_style = StyleRefinement::default().text_color(palette.ochre_accent);
    (inline_code_style, blockquote_style, list_style)
}

/// Renders a rich Markdown string with native 2D LaTeX display math, callouts, and inline math.
pub fn render_rich_markdown(
    id_prefix: (&'static str, usize),
    md: &str,
    theme: &Theme,
    palette: &OkurePalette,
) -> AnyElement {
    let parsed = parse_rich_markdown(md);
    render_parsed_rich_markdown(id_prefix, &parsed, theme, palette)
}

/// Renders a pre-parsed [`ParsedRichMarkdown`] without re-running block/math parsing.
pub fn render_parsed_rich_markdown(
    id_prefix: (&'static str, usize),
    parsed: &ParsedRichMarkdown,
    theme: &Theme,
    palette: &OkurePalette,
) -> AnyElement {
    let (inline_code_style, blockquote_style, list_style) = rich_markdown_styles(theme, palette);
    render_cached_blocks_list(
        id_prefix,
        &parsed.blocks,
        theme,
        palette,
        &inline_code_style,
        &blockquote_style,
        &list_style,
        0,
    )
}

/// Renders a single block from a [`ParsedRichMarkdown`], ideal for virtualized `gpui::list` items.
pub fn render_cached_markdown_block(
    id_prefix: (&'static str, usize),
    block_ix: usize,
    block: &CachedMarkdownBlock,
    theme: &Theme,
    palette: &OkurePalette,
) -> AnyElement {
    let (inline_code_style, blockquote_style, list_style) = rich_markdown_styles(theme, palette);
    render_cached_block_inner(
        id_prefix,
        block_ix,
        block,
        theme,
        palette,
        &inline_code_style,
        &blockquote_style,
        &list_style,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_cached_blocks_list(
    id_prefix: (&'static str, usize),
    blocks: &[CachedMarkdownBlock],
    theme: &Theme,
    palette: &OkurePalette,
    inline_code_style: &StyleRefinement,
    blockquote_style: &StyleRefinement,
    list_style: &StyleRefinement,
    depth: usize,
) -> AnyElement {
    v_flex()
        .w_full()
        .flex_none()
        .gap(px(8.))
        .children(blocks.iter().enumerate().map(|(block_ix, block)| {
            render_cached_block_inner(
                id_prefix,
                block_ix,
                block,
                theme,
                palette,
                inline_code_style,
                blockquote_style,
                list_style,
                depth,
            )
        }))
        .into_any_element()
}

#[allow(clippy::too_many_arguments)]
fn render_cached_block_inner(
    id_prefix: (&'static str, usize),
    block_ix: usize,
    block: &CachedMarkdownBlock,
    theme: &Theme,
    palette: &OkurePalette,
    inline_code_style: &StyleRefinement,
    blockquote_style: &StyleRefinement,
    list_style: &StyleRefinement,
    depth: usize,
) -> AnyElement {
    let view_id = (id_prefix.0, id_prefix.1 * 1024 + block_ix);
    match block {
        CachedMarkdownBlock::Markdown(processed) => TextView::markdown(view_id, processed.clone())
            .selectable(true)
            .inline_code_style(inline_code_style.clone())
            .blockquote_style(blockquote_style.clone())
            .list_style(list_style.clone())
            .into_any_element(),
        CachedMarkdownBlock::DisplayMath(lines) => {
            render_parsed_display_math(lines, theme, palette)
        }
        CachedMarkdownBlock::Callout {
            kind,
            title,
            body_blocks,
        } => {
            let (fg, bg) = kind.colors(palette);
            v_flex()
                .w_full()
                .flex_none()
                .my_1()
                .px_3()
                .py_2()
                .gap(px(6.))
                .rounded(px(6.))
                .bg(bg)
                .border_l_2()
                .border_color(fg)
                .overflow_hidden()
                .child(
                    h_flex()
                        .gap(px(6.))
                        .items_center()
                        .child(Icon::new(kind.icon()).size(px(14.)).text_color(fg))
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(fg)
                                .child(title.clone()),
                        ),
                )
                .when(!body_blocks.is_empty(), |card| {
                    card.child(render_cached_blocks_list(
                        ("nb-md-callout", id_prefix.1 * 64 + block_ix + depth * 17),
                        body_blocks,
                        theme,
                        palette,
                        inline_code_style,
                        blockquote_style,
                        list_style,
                        depth + 1,
                    ))
                })
                .into_any_element()
        }
        CachedMarkdownBlock::HorizontalRule => div()
            .w_full()
            .flex_none()
            .my_2()
            .h(px(1.))
            .bg(theme.border.opacity(0.65))
            .into_any_element(),
    }
}

/// Renders a standalone display LaTeX formula inside a Warm Editorial card.
pub fn render_display_math(expr: &str, theme: &Theme, palette: &OkurePalette) -> AnyElement {
    let lines = parse_display_math_lines(expr);
    render_parsed_display_math(&lines, theme, palette)
}

fn render_parsed_display_math(
    lines: &[Vec<MathNode>],
    theme: &Theme,
    palette: &OkurePalette,
) -> AnyElement {
    v_flex()
        .w_full()
        .flex_none()
        .my_1()
        .px_4()
        .py_3()
        .gap(px(6.))
        .rounded(px(6.))
        .bg(palette.surface_card)
        .border_l_2()
        .border_color(palette.ochre_accent.opacity(0.65))
        .overflow_hidden()
        .children(lines.iter().map(|nodes| {
            h_flex()
                .w_full()
                .justify_center()
                .items_center()
                .flex_wrap()
                .gap(px(1.))
                .child(render_math_seq(nodes, 1.0, theme, palette))
        }))
        .into_any_element()
}

fn render_math_seq(
    nodes: &[MathNode],
    scale: f32,
    theme: &Theme,
    palette: &OkurePalette,
) -> AnyElement {
    h_flex()
        .items_center()
        .gap(px(1.))
        .children(
            nodes
                .iter()
                .map(|node| render_math_node(node, scale, theme, palette)),
        )
        .into_any_element()
}

fn render_math_node(
    node: &MathNode,
    scale: f32,
    theme: &Theme,
    palette: &OkurePalette,
) -> AnyElement {
    let base_px = (15.0 * scale).max(9.0);
    let fg = theme.foreground;

    match node {
        MathNode::Text(s) => div()
            .text_size(px(base_px))
            .text_color(fg)
            .child(s.clone())
            .into_any_element(),
        MathNode::Bold(s) => div()
            .text_size(px(base_px))
            .font_weight(FontWeight::BOLD)
            .text_color(fg)
            .child(s.clone())
            .into_any_element(),
        MathNode::Var(s) => div()
            .text_size(px(base_px))
            .italic()
            .text_color(fg)
            .child(s.clone())
            .into_any_element(),
        MathNode::Op(s) => div()
            .px(px((3.5 * scale).max(1.5)))
            .text_size(px(base_px))
            .text_color(fg.opacity(0.92))
            .child(s.clone())
            .into_any_element(),
        MathNode::BigOp { sym, sub, sup } => {
            let sym_px = if sym.chars().count() == 1 {
                (base_px * 1.45).max(14.0)
            } else {
                base_px
            };
            let script_scale = (scale * 0.72).max(0.55);
            v_flex()
                .px(px(2.))
                .items_center()
                .justify_center()
                .when_some(sup.as_ref(), |col, sup_nodes| {
                    col.child(render_math_seq(sup_nodes, script_scale, theme, palette))
                })
                .child(
                    div()
                        .text_size(px(sym_px))
                        .line_height(px(sym_px * 1.05))
                        .text_color(palette.ochre_accent)
                        .child(sym.clone()),
                )
                .when_some(sub.as_ref(), |col, sub_nodes| {
                    col.child(render_math_seq(sub_nodes, script_scale, theme, palette))
                })
                .into_any_element()
        }
        MathNode::Frac(num, den) => {
            let inner_scale = (scale * 0.85).max(0.65);
            v_flex()
                .px(px(4.))
                .items_center()
                .justify_center()
                .gap(px(2.))
                .child(
                    div()
                        .px(px(2.))
                        .child(render_math_seq(num, inner_scale, theme, palette)),
                )
                .child(div().w_full().min_w(px(16.)).h(px(1.)).bg(fg.opacity(0.85)))
                .child(
                    div()
                        .px(px(2.))
                        .child(render_math_seq(den, inner_scale, theme, palette)),
                )
                .into_any_element()
        }
        MathNode::Sqrt(idx, body) => {
            let inner_scale = (scale * 0.92).max(0.65);
            h_flex()
                .items_end()
                .gap(px(0.))
                .when_some(idx.as_ref(), |row, idx_nodes| {
                    row.child(div().pb(px(base_px * 0.45)).child(render_math_seq(
                        idx_nodes,
                        scale * 0.65,
                        theme,
                        palette,
                    )))
                })
                .child(
                    div()
                        .text_size(px(base_px * 1.2))
                        .line_height(px(base_px * 1.2))
                        .text_color(fg)
                        .child("√"),
                )
                .child(
                    div()
                        .border_t_1()
                        .border_color(fg.opacity(0.85))
                        .pt(px(1.))
                        .px(px(2.))
                        .child(render_math_seq(body, inner_scale, theme, palette)),
                )
                .into_any_element()
        }
        MathNode::Script { base, sub, sup } => {
            let script_scale = (scale * 0.72).max(0.55);
            h_flex()
                .items_center()
                .child(render_math_node(base, scale, theme, palette))
                .child(
                    v_flex()
                        .justify_center()
                        .gap(px(0.))
                        .when_some(sup.as_ref(), |col, sup_nodes| {
                            col.child(div().pb(px(base_px * 0.15)).child(render_math_seq(
                                sup_nodes,
                                script_scale,
                                theme,
                                palette,
                            )))
                        })
                        .when_some(sub.as_ref(), |col, sub_nodes| {
                            col.child(div().pt(px(base_px * 0.25)).child(render_math_seq(
                                sub_nodes,
                                script_scale,
                                theme,
                                palette,
                            )))
                        }),
                )
                .into_any_element()
        }
        MathNode::Delimited { open, inner, close } => h_flex()
            .items_center()
            .when(!open.is_empty(), |row| {
                row.child(
                    div()
                        .text_size(px(base_px * 1.1))
                        .text_color(fg.opacity(0.9))
                        .child(open.clone()),
                )
            })
            .child(render_math_seq(inner, scale, theme, palette))
            .when(!close.is_empty(), |row| {
                row.child(
                    div()
                        .text_size(px(base_px * 1.1))
                        .text_color(fg.opacity(0.9))
                        .child(close.clone()),
                )
            })
            .into_any_element(),
        MathNode::Matrix { open, close, rows } => {
            let cell_scale = (scale * 0.88).max(0.65);
            let grid = v_flex()
                .gap(px(4.))
                .items_center()
                .children(rows.iter().map(|row| {
                    h_flex().gap(px(12.)).items_center().children(
                        row.iter()
                            .map(|cell| render_math_seq(cell, cell_scale, theme, palette)),
                    )
                }));
            h_flex()
                .items_center()
                .gap(px(4.))
                .when(!open.is_empty(), |row| {
                    if matches!(open.as_str(), "{" | "‖") {
                        row.child(
                            div()
                                .text_size(px(base_px * 1.25))
                                .text_color(fg.opacity(0.9))
                                .child(open.clone()),
                        )
                    } else {
                        row.child(
                            div()
                                .h_full()
                                .min_h(px(base_px * 1.6))
                                .border_l_2()
                                .border_color(fg.opacity(0.85))
                                .when(open == "[", |d| d.border_t_1().border_b_1().w(px(4.)))
                                .when(open == "(", |d| d.rounded_l(px(6.)).w(px(4.))),
                        )
                    }
                })
                .child(grid)
                .when(!close.is_empty(), |row| {
                    if matches!(close.as_str(), "}" | "‖") {
                        row.child(
                            div()
                                .text_size(px(base_px * 1.25))
                                .text_color(fg.opacity(0.9))
                                .child(close.clone()),
                        )
                    } else {
                        row.child(
                            div()
                                .h_full()
                                .min_h(px(base_px * 1.6))
                                .border_r_2()
                                .border_color(fg.opacity(0.85))
                                .when(close == "]", |d| d.border_t_1().border_b_1().w(px(4.)))
                                .when(close == ")", |d| d.rounded_r(px(6.)).w(px(4.))),
                        )
                    }
                })
                .into_any_element()
        }
        MathNode::Accent { kind, inner } => {
            let mark = match kind {
                AccentKind::Hat => "^",
                AccentKind::Bar => "‾",
                AccentKind::Vec => "→",
                AccentKind::Tilde => "˜",
            };
            v_flex()
                .items_center()
                .child(
                    div()
                        .text_size(px((base_px * 0.7).max(8.0)))
                        .line_height(px((base_px * 0.5).max(6.0)))
                        .text_color(fg.opacity(0.85))
                        .child(mark),
                )
                .child(render_math_seq(inner, scale, theme, palette))
                .into_any_element()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_markdown_blocks_extracts_display_math_callouts_and_ignores_code_fences() {
        let md = r#"Intro paragraph.

$$\text{cosine\_similarity}(a, b) = \frac{a \cdot b}{\|a\|_2 \|b\|_2}$$

```python
x = "$$not math$$"
# > [!NOTE] not a callout
---
```

> [!WARNING] Perhatian
> Nilai nol menghasilkan `NaN`.

---

\[
\sum_{i=1}^{n} x_i
\]
"#;

        let blocks = parse_markdown_blocks(md);
        assert_eq!(blocks.len(), 6);
        assert!(matches!(&blocks[0], MarkdownBlock::Markdown(t) if t == "Intro paragraph."));
        assert!(matches!(
            &blocks[1],
            MarkdownBlock::DisplayMath(expr) if expr.contains("\\frac{a \\cdot b}")
        ));
        assert!(matches!(
            &blocks[2],
            MarkdownBlock::Markdown(t) if t.contains("$$not math$$") && t.contains("[!NOTE]")
        ));
        assert_eq!(
            blocks[3],
            MarkdownBlock::Callout {
                kind: CalloutKind::Warning,
                title: "Perhatian".to_string(),
                body: "Nilai nol menghasilkan `NaN`.".to_string(),
            }
        );
        assert_eq!(blocks[4], MarkdownBlock::HorizontalRule);
        assert_eq!(
            blocks[5],
            MarkdownBlock::DisplayMath("\\sum_{i=1}^{n} x_i".to_string())
        );
    }

    #[test]
    fn parse_latex_math_parses_cosine_similarity_fraction_scripts_and_matrix() {
        let nodes = parse_latex_math(
            r"\text{cosine\_similarity}(a, b) = \frac{a \cdot b}{\|a\|_2 \|b\|_2}",
        );
        assert!(
            nodes
                .iter()
                .any(|n| matches!(n, MathNode::Text(s) if s == "cosine_similarity"))
        );
        assert!(
            nodes
                .iter()
                .any(|n| matches!(n, MathNode::Op(s) if s == "="))
        );
        let frac = nodes
            .iter()
            .find_map(|n| match n {
                MathNode::Frac(num, den) => Some((num, den)),
                _ => None,
            })
            .expect("should parse fraction");
        assert!(
            frac.0
                .iter()
                .any(|n| matches!(n, MathNode::Op(s) if s == "·"))
        );
        let scripts = frac
            .1
            .iter()
            .filter(|n| matches!(n, MathNode::Script { sub: Some(_), .. }))
            .count();
        assert_eq!(scripts, 2);

        let mat_nodes = parse_latex_math(r"\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}");
        assert_eq!(mat_nodes.len(), 1);
        match &mat_nodes[0] {
            MathNode::Matrix { open, close, rows } => {
                assert_eq!(open, "[");
                assert_eq!(close, "]");
                assert_eq!(rows.len(), 2);
                assert_eq!(rows[0].len(), 2);
                assert_eq!(rows[1].len(), 2);
            }
            other => panic!("expected matrix node, got {other:?}"),
        }
    }

    #[test]
    fn preprocess_inline_math_converts_symbols_and_skips_inline_code() {
        let input = "Vektor $v_2 \\in \\mathbb{R}^2$ harganya $100 dan kode `$x^2$` tetap utuh.";
        let output = preprocess_inline_math(input);
        assert!(output.contains("v₂"));
        assert!(output.contains('∈'));
        assert!(output.contains("ℝ²"));
        assert!(output.contains("$100"));
        assert!(output.contains("`$x^2$`"));
    }

    #[test]
    fn parse_rich_markdown_chunked_splits_long_prose_without_breaking_code_fences() {
        let mut md = String::from("# Intro\n\n");
        for i in 0..10 {
            md.push_str(&format!("Paragraph {i} line A.\nParagraph {i} line B.\n\n"));
        }
        md.push_str("```python\n");
        for i in 0..12 {
            md.push_str(&format!("x_{i} = {i}\n"));
        }
        md.push_str("```\n\n# Outro\n\nClosing notes.\n");

        let parsed = parse_rich_markdown_chunked(&md, 8);
        assert!(parsed.blocks.len() >= 3);
        let fence_blocks: Vec<&str> = parsed
            .blocks
            .iter()
            .filter_map(|b| match b {
                CachedMarkdownBlock::Markdown(s) if s.contains("```python") => Some(s.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(fence_blocks.len(), 1);
        assert!(fence_blocks[0].contains("x_0 = 0"));
        assert!(fence_blocks[0].contains("x_11 = 11"));
        assert!(fence_blocks[0].ends_with("```"));
    }
}
