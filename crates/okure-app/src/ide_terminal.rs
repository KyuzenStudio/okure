//! Interactive multi-tab terminal engine with PTY bridge on Unix and safe piped fallback.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use okure_core::{OkureError, OkureResult};
use okure_kernels::AnsiColor;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::{Notify, mpsc};

use crate::runtime::tokio_handle;

/// Maximum number of lines retained in a terminal tab's scrollback buffer.
pub const MAX_SCROLLBACK_LINES: usize = 2000;
/// Default terminal viewport rows.
pub const DEFAULT_TERM_ROWS: usize = 24;
/// Default terminal viewport columns.
pub const DEFAULT_TERM_COLS: usize = 120;

const READ_BUFFER_BYTES: usize = 4096;
const SHUTDOWN_GRACE: Duration = Duration::from_millis(200);
const DRAIN_TIMEOUT: Duration = Duration::from_millis(250);

/// Inline Python PTY bridge used on Unix when `python3` is available on `PATH`.
///
/// Forwarding through `pty.openpty()` keeps `isatty()` true so interactive shells,
/// Python REPLs, `y/n` prompts, persistent `cd`, Ctrl+C signal delivery, and ANSI
/// color output all work without any `unsafe` Rust code or native C dependencies.
#[cfg(unix)]
const PYTHON_PTY_BRIDGE: &str = r#"
import fcntl, os, pty, select, signal, struct, subprocess, sys, termios

shell = sys.argv[1]
master, slave = pty.openpty()

try:
    winsize = struct.pack("HHHH", 24, 120, 0, 0)
    fcntl.ioctl(slave, termios.TIOCSWINSZ, winsize)
except OSError:
    pass

def _setup_slave():
    os.setsid()
    try:
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    except OSError:
        pass

proc = subprocess.Popen(
    [shell],
    stdin=slave,
    stdout=slave,
    stderr=slave,
    preexec_fn=_setup_slave,
    close_fds=True,
)
os.close(slave)

def _handle_sigterm(_signum, _frame):
    sys.exit(143)

signal.signal(signal.SIGTERM, _handle_sigterm)

def _write_all(fd, data):
    view = memoryview(data)
    written = 0
    total = len(data)
    while written < total:
        try:
            n = os.write(fd, view[written:])
            if n <= 0:
                return False
            written += n
        except InterruptedError:
            continue
        except BlockingIOError:
            _, writable, _ = select.select([], [fd], [], 0.05)
            if not writable:
                continue
        except OSError:
            return False
    return True

def _terminate_child():
    if proc.poll() is None:
        for sig in (signal.SIGHUP, signal.SIGTERM):
            try:
                os.killpg(proc.pid, sig)
            except OSError:
                try:
                    proc.terminate()
                except OSError:
                    pass
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass

stdin_fd = 0
stdout_fd = 1
stdin_open = True
master_open = True
query_tail = b""

try:
    while master_open:
        read_fds = [master]
        if stdin_open:
            read_fds.append(stdin_fd)
        try:
            readable, _, _ = select.select(read_fds, [], [], 0.05)
        except InterruptedError:
            continue
        except (OSError, ValueError):
            break

        if stdin_open and stdin_fd in readable:
            try:
                chunk = os.read(stdin_fd, 4096)
            except InterruptedError:
                continue
            except OSError:
                stdin_open = False
                chunk = None
            if chunk == b"":
                stdin_open = False
                _terminate_child()
            elif chunk:
                if not _write_all(master, chunk):
                    master_open = False

        if master_open and master in readable:
            try:
                chunk = os.read(master, 4096)
            except InterruptedError:
                continue
            except OSError:
                master_open = False
                continue
            if not chunk:
                master_open = False
                break
            # Answer minimal VT capability/DSR/XTVERSION queries so shells like fish/zsh start instantly.
            probe = query_tail + chunk
            if b"\x1b[>0q" in probe or b"\x1b[>q" in probe:
                _write_all(master, b"\x1bP>|okure\x1b\\")
            if b"\x1b[0c" in probe or b"\x1b[c" in probe:
                _write_all(master, b"\x1b[?62;c")
            if b"\x1b[6n" in probe:
                _write_all(master, b"\x1b[1;1R")
            if b"\x1b[5n" in probe:
                _write_all(master, b"\x1b[0n")
            query_tail = probe[-5:]
            if not _write_all(stdout_fd, chunk):
                break

        if proc.poll() is not None and master not in readable:
            while True:
                try:
                    r, _, _ = select.select([master], [], [], 0.01)
                except (InterruptedError, OSError, ValueError):
                    break
                if not r:
                    break
                try:
                    chunk = os.read(master, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                if not _write_all(stdout_fd, chunk):
                    break
            break
finally:
    _terminate_child()
    try:
        os.close(master)
    except OSError:
        pass

code = proc.poll()
sys.exit(code if code is not None else 0)
"#;

/// Events emitted by a running [`InteractiveTerminalSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerminalStreamEvent {
    Output(String),
    Exited(i32),
    Error(String),
}

/// Persistent interactive shell session backed by Tokio pipes and, on Unix with
/// `python3` available, a zero-`unsafe` Python PTY bridge.
#[derive(Debug)]
pub struct InteractiveTerminalSession {
    input_tx: Mutex<Option<mpsc::UnboundedSender<Vec<u8>>>>,
    closed: Arc<AtomicBool>,
    kill_notify: Arc<Notify>,
    is_pty: bool,
}

impl InteractiveTerminalSession {
    /// Spawns a new interactive terminal session rooted at `cwd`.
    pub fn spawn(
        cwd: PathBuf,
    ) -> OkureResult<(Self, async_channel::Receiver<TerminalStreamEvent>)> {
        let handle = tokio_handle()?;
        let (mut cmd, is_pty) = build_shell_command(&cwd);

        let mut child = {
            let _guard = handle.enter();
            cmd.spawn().map_err(|err| {
                OkureError::Kernel(format!("Failed to spawn interactive terminal shell: {err}"))
            })?
        };

        let child_stdin = child.stdin.take();
        let child_stdout = child.stdout.take();
        let child_stderr = child.stderr.take();

        let (input_tx, mut input_rx) = mpsc::unbounded_channel::<Vec<u8>>();
        let (event_tx, event_rx) = async_channel::unbounded();
        let closed = Arc::new(AtomicBool::new(false));
        let closed_for_task = Arc::clone(&closed);
        let kill_notify = Arc::new(Notify::new());
        let kill_notify_for_task = Arc::clone(&kill_notify);

        handle.spawn(async move {
            let writer_task = tokio::spawn(async move {
                let Some(mut stdin) = child_stdin else {
                    return;
                };
                while let Some(bytes) = input_rx.recv().await {
                    if stdin.write_all(&bytes).await.is_err() {
                        break;
                    }
                    if stdin.flush().await.is_err() {
                        break;
                    }
                }
                drop(stdin);
            });

            let stdout_tx = event_tx.clone();
            let stdout_task = tokio::spawn(async move {
                if let Some(stdout) = child_stdout {
                    pump_stream(stdout, stdout_tx).await;
                }
            });

            let stderr_tx = event_tx.clone();
            let stderr_task = tokio::spawn(async move {
                if let Some(stderr) = child_stderr {
                    pump_stream(stderr, stderr_tx).await;
                }
            });

            let exit_status = tokio::select! {
                status = child.wait() => status,
                () = kill_notify_for_task.notified() => {
                    closed_for_task.store(true, Ordering::SeqCst);
                    // Wait briefly for stdin EOF to trigger clean shutdown before force-killing.
                    match tokio::time::timeout(SHUTDOWN_GRACE, child.wait()).await {
                        Ok(status) => status,
                        Err(_) => {
                            let _ = child.start_kill();
                            child.wait().await
                        }
                    }
                }
            };

            writer_task.abort();
            let _ = tokio::time::timeout(DRAIN_TIMEOUT, stdout_task).await;
            let _ = tokio::time::timeout(DRAIN_TIMEOUT, stderr_task).await;

            match exit_status {
                Ok(status) => {
                    let code = status.code().unwrap_or(-1);
                    let _ = event_tx.send(TerminalStreamEvent::Exited(code)).await;
                }
                Err(err) => {
                    let _ = event_tx
                        .send(TerminalStreamEvent::Error(format!(
                            "Terminal process wait failed: {err}"
                        )))
                        .await;
                }
            }
        });

        Ok((
            Self {
                input_tx: Mutex::new(Some(input_tx)),
                closed,
                kill_notify,
                is_pty,
            },
            event_rx,
        ))
    }

    /// Sends raw bytes directly to the session stdin.
    pub fn send_bytes(&self, data: &[u8]) -> Result<(), String> {
        if self.closed.load(Ordering::SeqCst) {
            return Err("Terminal session is closed".to_string());
        }
        let guard = self
            .input_tx
            .lock()
            .map_err(|_| "Terminal input channel lock poisoned".to_string())?;
        let Some(tx) = guard.as_ref() else {
            return Err("Terminal session is closed".to_string());
        };
        tx.send(data.to_vec())
            .map_err(|_| "Terminal session input pipe closed".to_string())
    }

    /// Sends raw UTF-8 text (commands, REPL input, prompt answers) to the session stdin.
    pub fn send_input(&self, data: &str) -> Result<(), String> {
        self.send_bytes(data.as_bytes())
    }

    /// Sends a Ctrl+C (`\x03`) interrupt byte to the session.
    pub fn send_interrupt(&self) -> Result<(), String> {
        self.send_input("\x03")
    }

    /// Closes stdin and terminates the underlying shell process cleanly.
    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.input_tx.lock() {
            let _ = guard.take();
        }
        self.kill_notify.notify_one();
    }

    /// Returns `true` when this session is bridged through a real pseudo-terminal.
    pub fn is_pty(&self) -> bool {
        self.is_pty
    }
}

impl Drop for InteractiveTerminalSession {
    fn drop(&mut self) {
        self.close();
    }
}

/// Sanitizes a raw terminal output chunk into display lines.
///
/// - Strips OSC title/clipboard sequences (`\x1b]...\x07` and `\x1b]...\x1b\\`).
/// - Strips non-SGR CSI cursor/mode noise while **preserving** SGR color/style
///   sequences (`\x1b[...m`) for rendering with `okure_kernels::parse_ansi`.
/// - Normalizes `\r\n`, `\n`, and standalone `\r` carriage-return overwrites.
pub fn sanitize_terminal_chunk(raw: &str) -> Vec<String> {
    if raw.is_empty() {
        return Vec::new();
    }

    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut pending_cr = false;
    let mut i = 0;

    while i < len {
        let b = bytes[i];
        match b {
            b'\r' => {
                if i + 1 < len && bytes[i + 1] == b'\n' {
                    if !current.is_empty() || !lines.is_empty() {
                        lines.push(std::mem::take(&mut current));
                    }
                    pending_cr = false;
                    i += 2;
                } else {
                    pending_cr = true;
                    i += 1;
                }
            }
            b'\n' => {
                if !current.is_empty() || !lines.is_empty() {
                    lines.push(std::mem::take(&mut current));
                }
                pending_cr = false;
                i += 1;
            }
            0x1b => {
                if i + 1 >= len {
                    break;
                }
                match bytes[i + 1] {
                    // CSI sequence: ESC [ <params/intermediates> <final_byte>
                    b'[' => {
                        let mut j = i + 2;
                        while j < len && !(0x40..=0x7e).contains(&bytes[j]) {
                            j += 1;
                        }
                        if j >= len {
                            // Drop unterminated CSI fragment at end of chunk.
                            break;
                        }
                        if bytes[j] == b'm' {
                            if pending_cr {
                                current.clear();
                                pending_cr = false;
                            }
                            current.push_str(&raw[i..=j]);
                        }
                        i = j + 1;
                    }
                    // OSC/DCS/PM/APC/SOS string sequences terminated by BEL or ST (ESC \).
                    b']' | b'P' | b'^' | b'_' | b'X' => {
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
                    }
                    // Character-set designation sequences such as ESC ( B
                    b'(' | b')' | b'*' | b'+' => {
                        i = (i + 3).min(len);
                    }
                    // Other two-byte escape sequences (e.g. ESC =, ESC >, ESC c)
                    _ => {
                        i += 2;
                    }
                }
            }
            // Drop ASCII control bytes except tab.
            c if c < 0x20 && c != b'\t' => {
                i += 1;
            }
            _ => {
                if pending_cr {
                    current.clear();
                    pending_cr = false;
                }
                if let Some(ch) = raw[i..].chars().next() {
                    current.push(ch);
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
        }
    }

    if !current.is_empty() {
        lines.push(current);
    }

    lines
}

/// Visual style of a single cell inside [`TerminalScreen`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TerminalCellStyle {
    pub fg: Option<AnsiColor>,
    pub bg: Option<AnsiColor>,
    pub bold: bool,
    pub dim: bool,
    pub italic: bool,
    pub underline: bool,
    pub inverse: bool,
}

/// A contiguous run of characters sharing the same [`TerminalCellStyle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalSpan {
    pub text: String,
    pub style: TerminalCellStyle,
}

/// A rendered row returned by [`TerminalScreen::render_rows`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalRenderRow {
    pub spans: Vec<TerminalSpan>,
    pub cursor_col: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TerminalCell {
    ch: char,
    style: TerminalCellStyle,
}

impl Default for TerminalCell {
    fn default() -> Self {
        Self {
            ch: ' ',
            style: TerminalCellStyle::default(),
        }
    }
}

#[derive(Debug, Clone)]
enum VtParseState {
    Ground,
    Escape,
    Csi(String),
    Osc(String, bool),
    Dcs(bool),
    Charset,
}

/// Pure-Rust 2D VT100/xterm-256color terminal screen emulator.
#[derive(Debug, Clone)]
pub struct TerminalScreen {
    rows: usize,
    cols: usize,
    scrollback: VecDeque<Vec<TerminalCell>>,
    grid: Vec<Vec<TerminalCell>>,
    alt_grid: Option<Vec<Vec<TerminalCell>>>,
    alt_cursor: (usize, usize),
    in_alt_screen: bool,
    cursor_row: usize,
    cursor_col: usize,
    saved_cursor: (usize, usize),
    scroll_top: usize,
    scroll_bottom: usize,
    current_style: TerminalCellStyle,
    pending_cwd: Option<PathBuf>,
    state: VtParseState,
}

impl Default for TerminalScreen {
    fn default() -> Self {
        Self::new(DEFAULT_TERM_ROWS, DEFAULT_TERM_COLS)
    }
}

impl TerminalScreen {
    /// Creates a blank terminal screen with the given grid dimensions.
    pub fn new(rows: usize, cols: usize) -> Self {
        let rows = rows.max(1);
        let cols = cols.max(1);
        Self {
            rows,
            cols,
            scrollback: VecDeque::new(),
            grid: vec![vec![TerminalCell::default(); cols]; rows],
            alt_grid: None,
            alt_cursor: (0, 0),
            in_alt_screen: false,
            cursor_row: 0,
            cursor_col: 0,
            saved_cursor: (0, 0),
            scroll_top: 0,
            scroll_bottom: rows - 1,
            current_style: TerminalCellStyle::default(),
            pending_cwd: None,
            state: VtParseState::Ground,
        }
    }

    fn blank_row(&self) -> Vec<TerminalCell> {
        vec![TerminalCell::default(); self.cols]
    }

    /// Feeds a raw UTF-8 PTY output chunk into the emulator state machine.
    pub fn feed(&mut self, chunk: &str) {
        for ch in chunk.chars() {
            let state = std::mem::replace(&mut self.state, VtParseState::Ground);
            match state {
                VtParseState::Ground => self.handle_ground(ch),
                VtParseState::Escape => self.handle_escape(ch),
                VtParseState::Csi(mut buf) => {
                    if ('\u{0040}'..='\u{007e}').contains(&ch) {
                        self.handle_csi(&buf, ch);
                    } else if ch == '\x1b' {
                        self.state = VtParseState::Escape;
                    } else {
                        if buf.len() < 128 {
                            buf.push(ch);
                        }
                        self.state = VtParseState::Csi(buf);
                    }
                }
                VtParseState::Osc(mut buf, saw_esc) => {
                    if ch == '\x07' || (saw_esc && ch == '\\') {
                        self.handle_osc(&buf);
                    } else if ch == '\x1b' {
                        self.state = VtParseState::Osc(buf, true);
                    } else {
                        if buf.len() < 2048 {
                            buf.push(ch);
                        }
                        self.state = VtParseState::Osc(buf, false);
                    }
                }
                VtParseState::Dcs(saw_esc) => {
                    if saw_esc && ch == '\\' {
                        // End of DCS string.
                    } else if ch == '\x1b' {
                        self.state = VtParseState::Dcs(true);
                    } else {
                        self.state = VtParseState::Dcs(false);
                    }
                }
                VtParseState::Charset => {
                    // Consume single charset designator byte and return to Ground.
                }
            }
        }
    }

    /// Appends a plain line (used for script runner / status lines).
    pub fn push_plain_line(&mut self, line: &str) {
        self.feed(line);
        self.feed("\r\n");
    }

    /// Takes the most recently reported working directory from an OSC 7 sequence, if any.
    pub fn take_cwd(&mut self) -> Option<PathBuf> {
        self.pending_cwd.take()
    }

    /// Clears both the visible grid and scrollback buffer and homes the cursor.
    pub fn clear(&mut self) {
        self.scrollback.clear();
        for row in &mut self.grid {
            row.fill(TerminalCell::default());
        }
        self.cursor_row = 0;
        self.cursor_col = 0;
        self.current_style = TerminalCellStyle::default();
        self.state = VtParseState::Ground;
    }

    /// Produces merged styled rows ready for GPUI rendering, including cursor column on the active row.
    pub fn render_rows(&self) -> Vec<TerminalRenderRow> {
        let mut out = Vec::new();
        if !self.in_alt_screen {
            for row in &self.scrollback {
                out.push(format_render_row(row, None));
            }
        }

        let end_row = if self.in_alt_screen {
            self.rows
        } else {
            let last_non_empty = self.grid.iter().rposition(|row| {
                row.iter()
                    .any(|c| c.ch != ' ' || c.style != TerminalCellStyle::default())
            });
            last_non_empty
                .map(|r| r.max(self.cursor_row))
                .unwrap_or(self.cursor_row)
                .saturating_add(1)
                .min(self.rows)
        };

        for (row_idx, row) in self.grid.iter().take(end_row).enumerate() {
            let cursor_col = (row_idx == self.cursor_row).then_some(self.cursor_col);
            out.push(format_render_row(row, cursor_col));
        }

        out
    }

    fn handle_ground(&mut self, ch: char) {
        match ch {
            '\x1b' => self.state = VtParseState::Escape,
            '\r' => self.cursor_col = 0,
            '\n' | '\x0b' | '\x0c' => self.line_feed(),
            '\x08' => self.cursor_col = self.cursor_col.saturating_sub(1),
            '\t' => {
                let next_stop = ((self.cursor_col / 8) + 1) * 8;
                self.cursor_col = next_stop.min(self.cols.saturating_sub(1));
            }
            c if c.is_control() => {}
            c => self.put_char(c),
        }
    }

    fn handle_escape(&mut self, ch: char) {
        match ch {
            '[' => self.state = VtParseState::Csi(String::new()),
            ']' => self.state = VtParseState::Osc(String::new(), false),
            'P' | '_' | '^' | 'X' => self.state = VtParseState::Dcs(false),
            '(' | ')' | '*' | '+' => self.state = VtParseState::Charset,
            '7' => self.saved_cursor = (self.cursor_row, self.cursor_col),
            '8' => {
                self.cursor_row = self.saved_cursor.0.min(self.rows - 1);
                self.cursor_col = self.saved_cursor.1.min(self.cols - 1);
            }
            'M' => self.reverse_index(),
            'c' => {
                let rows = self.rows;
                let cols = self.cols;
                *self = Self::new(rows, cols);
            }
            _ => {}
        }
    }

    fn handle_osc(&mut self, buf: &str) {
        if let Some(rest) = buf.strip_prefix("7;")
            && let Some(path) = parse_osc7_path(rest)
        {
            self.pending_cwd = Some(path);
        }
    }

    fn put_char(&mut self, ch: char) {
        if self.cursor_col >= self.cols {
            self.cursor_col = 0;
            self.line_feed();
        }
        if let Some(cell) = self
            .grid
            .get_mut(self.cursor_row)
            .and_then(|r| r.get_mut(self.cursor_col))
        {
            *cell = TerminalCell {
                ch,
                style: self.current_style,
            };
        }
        self.cursor_col = self.cursor_col.saturating_add(1);
    }

    fn line_feed(&mut self) {
        if self.cursor_row == self.scroll_bottom {
            self.scroll_up(1);
        } else if self.cursor_row + 1 < self.rows {
            self.cursor_row += 1;
        }
    }

    fn reverse_index(&mut self) {
        if self.cursor_row == self.scroll_top {
            self.scroll_down(1);
        } else {
            self.cursor_row = self.cursor_row.saturating_sub(1);
        }
    }

    fn scroll_up(&mut self, count: usize) {
        let top = self.scroll_top.min(self.rows - 1);
        let bottom = self.scroll_bottom.min(self.rows - 1);
        if top > bottom {
            return;
        }
        let region_len = bottom - top + 1;
        let steps = count.min(region_len);
        for _ in 0..steps {
            let removed = self.grid.remove(top);
            if !self.in_alt_screen && top == 0 {
                self.scrollback.push_back(removed);
                while self.scrollback.len() > MAX_SCROLLBACK_LINES {
                    self.scrollback.pop_front();
                }
            }
            self.grid.insert(bottom, self.blank_row());
        }
    }

    fn scroll_down(&mut self, count: usize) {
        let top = self.scroll_top.min(self.rows - 1);
        let bottom = self.scroll_bottom.min(self.rows - 1);
        if top > bottom {
            return;
        }
        let region_len = bottom - top + 1;
        let steps = count.min(region_len);
        for _ in 0..steps {
            self.grid.remove(bottom);
            self.grid.insert(top, self.blank_row());
        }
    }

    fn enter_alt_screen(&mut self) {
        if self.in_alt_screen {
            return;
        }
        self.alt_cursor = (self.cursor_row, self.cursor_col);
        let blank = vec![self.blank_row(); self.rows];
        self.alt_grid = Some(std::mem::replace(&mut self.grid, blank));
        self.in_alt_screen = true;
        self.cursor_row = 0;
        self.cursor_col = 0;
        self.scroll_top = 0;
        self.scroll_bottom = self.rows - 1;
    }

    fn leave_alt_screen(&mut self) {
        if !self.in_alt_screen {
            return;
        }
        if let Some(primary) = self.alt_grid.take() {
            self.grid = primary;
        }
        self.in_alt_screen = false;
        self.cursor_row = self.alt_cursor.0.min(self.rows - 1);
        self.cursor_col = self.alt_cursor.1.min(self.cols - 1);
        self.scroll_top = 0;
        self.scroll_bottom = self.rows - 1;
    }

    fn handle_csi(&mut self, raw_params: &str, final_byte: char) {
        if let Some(priv_params) = raw_params.strip_prefix('?') {
            let nums = parse_csi_numbers(priv_params);
            match final_byte {
                'h' => {
                    for n in nums {
                        if matches!(n, 1049 | 47 | 1047) {
                            self.enter_alt_screen();
                        }
                    }
                }
                'l' => {
                    for n in nums {
                        if matches!(n, 1049 | 47 | 1047) {
                            self.leave_alt_screen();
                        }
                    }
                }
                _ => {}
            }
            return;
        }
        if raw_params.starts_with('>') || raw_params.starts_with('<') || raw_params.starts_with('=')
        {
            return;
        }

        let params = parse_csi_numbers(raw_params);
        let p0 = params.first().copied().unwrap_or(0);
        let p0_nz = if p0 == 0 { 1 } else { p0 };
        let p1_nz = params.get(1).copied().filter(|&v| v > 0).unwrap_or(1);

        match final_byte {
            'A' => self.cursor_row = self.cursor_row.saturating_sub(p0_nz),
            'B' => self.cursor_row = self.cursor_row.saturating_add(p0_nz).min(self.rows - 1),
            'C' => self.cursor_col = self.cursor_col.saturating_add(p0_nz).min(self.cols - 1),
            'D' => self.cursor_col = self.cursor_col.saturating_sub(p0_nz),
            'E' => {
                self.cursor_row = self.cursor_row.saturating_add(p0_nz).min(self.rows - 1);
                self.cursor_col = 0;
            }
            'F' => {
                self.cursor_row = self.cursor_row.saturating_sub(p0_nz);
                self.cursor_col = 0;
            }
            'G' => self.cursor_col = p0_nz.saturating_sub(1).min(self.cols - 1),
            'd' => self.cursor_row = p0_nz.saturating_sub(1).min(self.rows - 1),
            'H' | 'f' => {
                self.cursor_row = p0_nz.saturating_sub(1).min(self.rows - 1);
                self.cursor_col = p1_nz.saturating_sub(1).min(self.cols - 1);
            }
            'J' => match p0 {
                0 => {
                    self.clear_line_right();
                    for r in (self.cursor_row + 1)..self.rows {
                        self.grid[r].fill(TerminalCell::default());
                    }
                }
                1 => {
                    self.clear_line_left();
                    for r in 0..self.cursor_row {
                        self.grid[r].fill(TerminalCell::default());
                    }
                }
                2 => {
                    for row in &mut self.grid {
                        row.fill(TerminalCell::default());
                    }
                }
                3 => {
                    self.scrollback.clear();
                    for row in &mut self.grid {
                        row.fill(TerminalCell::default());
                    }
                }
                _ => {}
            },
            'K' => match p0 {
                0 => self.clear_line_right(),
                1 => self.clear_line_left(),
                2 => {
                    if let Some(row) = self.grid.get_mut(self.cursor_row) {
                        row.fill(TerminalCell::default());
                    }
                }
                _ => {}
            },
            'P' => {
                if let Some(row) = self.grid.get_mut(self.cursor_row) {
                    let col = self.cursor_col.min(self.cols - 1);
                    let n = p0_nz.min(self.cols - col);
                    row.drain(col..col + n);
                    row.resize(self.cols, TerminalCell::default());
                }
            }
            '@' => {
                if let Some(row) = self.grid.get_mut(self.cursor_row) {
                    let col = self.cursor_col.min(self.cols - 1);
                    let n = p0_nz.min(self.cols - col);
                    for _ in 0..n {
                        row.insert(col, TerminalCell::default());
                    }
                    row.truncate(self.cols);
                }
            }
            'X' => {
                if let Some(row) = self.grid.get_mut(self.cursor_row) {
                    let start = self.cursor_col.min(self.cols);
                    let end = start.saturating_add(p0_nz).min(self.cols);
                    for cell in &mut row[start..end] {
                        *cell = TerminalCell::default();
                    }
                }
            }
            'L' => {
                if self.cursor_row >= self.scroll_top && self.cursor_row <= self.scroll_bottom {
                    let n = p0_nz.min(self.scroll_bottom - self.cursor_row + 1);
                    for _ in 0..n {
                        self.grid.remove(self.scroll_bottom);
                        self.grid.insert(self.cursor_row, self.blank_row());
                    }
                }
            }
            'M' => {
                if self.cursor_row >= self.scroll_top && self.cursor_row <= self.scroll_bottom {
                    let n = p0_nz.min(self.scroll_bottom - self.cursor_row + 1);
                    for _ in 0..n {
                        self.grid.remove(self.cursor_row);
                        self.grid.insert(self.scroll_bottom, self.blank_row());
                    }
                }
            }
            'S' => self.scroll_up(p0_nz),
            'T' => self.scroll_down(p0_nz),
            'r' => {
                let top = p0_nz.saturating_sub(1).min(self.rows - 1);
                let bottom = params
                    .get(1)
                    .copied()
                    .filter(|&v| v > 0)
                    .unwrap_or(self.rows)
                    .saturating_sub(1)
                    .min(self.rows - 1);
                if top < bottom {
                    self.scroll_top = top;
                    self.scroll_bottom = bottom;
                }
                self.cursor_row = 0;
                self.cursor_col = 0;
            }
            's' => self.saved_cursor = (self.cursor_row, self.cursor_col),
            'u' => {
                self.cursor_row = self.saved_cursor.0.min(self.rows - 1);
                self.cursor_col = self.saved_cursor.1.min(self.cols - 1);
            }
            'm' => self.apply_sgr(if params.is_empty() { &[0] } else { &params }),
            _ => {}
        }
    }

    fn clear_line_right(&mut self) {
        if let Some(row) = self.grid.get_mut(self.cursor_row) {
            let start = self.cursor_col.min(self.cols);
            for cell in &mut row[start..] {
                *cell = TerminalCell::default();
            }
        }
    }

    fn clear_line_left(&mut self) {
        if let Some(row) = self.grid.get_mut(self.cursor_row) {
            let end = self.cursor_col.saturating_add(1).min(self.cols);
            for cell in &mut row[..end] {
                *cell = TerminalCell::default();
            }
        }
    }

    fn apply_sgr(&mut self, codes: &[usize]) {
        let mut i = 0;
        while i < codes.len() {
            match codes[i] {
                0 => self.current_style = TerminalCellStyle::default(),
                1 => self.current_style.bold = true,
                2 => self.current_style.dim = true,
                3 => self.current_style.italic = true,
                4 => self.current_style.underline = true,
                7 => self.current_style.inverse = true,
                22 => {
                    self.current_style.bold = false;
                    self.current_style.dim = false;
                }
                23 => self.current_style.italic = false,
                24 => self.current_style.underline = false,
                27 => self.current_style.inverse = false,
                30 => self.current_style.fg = Some(AnsiColor::Black),
                31 => self.current_style.fg = Some(AnsiColor::Red),
                32 => self.current_style.fg = Some(AnsiColor::Green),
                33 => self.current_style.fg = Some(AnsiColor::Yellow),
                34 => self.current_style.fg = Some(AnsiColor::Blue),
                35 => self.current_style.fg = Some(AnsiColor::Magenta),
                36 => self.current_style.fg = Some(AnsiColor::Cyan),
                37 => self.current_style.fg = Some(AnsiColor::White),
                39 => self.current_style.fg = None,
                40 => self.current_style.bg = Some(AnsiColor::Black),
                41 => self.current_style.bg = Some(AnsiColor::Red),
                42 => self.current_style.bg = Some(AnsiColor::Green),
                43 => self.current_style.bg = Some(AnsiColor::Yellow),
                44 => self.current_style.bg = Some(AnsiColor::Blue),
                45 => self.current_style.bg = Some(AnsiColor::Magenta),
                46 => self.current_style.bg = Some(AnsiColor::Cyan),
                47 => self.current_style.bg = Some(AnsiColor::White),
                49 => self.current_style.bg = None,
                90 => self.current_style.fg = Some(AnsiColor::BrightBlack),
                91 => self.current_style.fg = Some(AnsiColor::BrightRed),
                92 => self.current_style.fg = Some(AnsiColor::BrightGreen),
                93 => self.current_style.fg = Some(AnsiColor::BrightYellow),
                94 => self.current_style.fg = Some(AnsiColor::BrightBlue),
                95 => self.current_style.fg = Some(AnsiColor::BrightMagenta),
                96 => self.current_style.fg = Some(AnsiColor::BrightCyan),
                97 => self.current_style.fg = Some(AnsiColor::BrightWhite),
                100 => self.current_style.bg = Some(AnsiColor::BrightBlack),
                101 => self.current_style.bg = Some(AnsiColor::BrightRed),
                102 => self.current_style.bg = Some(AnsiColor::BrightGreen),
                103 => self.current_style.bg = Some(AnsiColor::BrightYellow),
                104 => self.current_style.bg = Some(AnsiColor::BrightBlue),
                105 => self.current_style.bg = Some(AnsiColor::BrightMagenta),
                106 => self.current_style.bg = Some(AnsiColor::BrightCyan),
                107 => self.current_style.bg = Some(AnsiColor::BrightWhite),
                38 | 48 => {
                    let is_fg = codes[i] == 38;
                    if i + 2 < codes.len() && codes[i + 1] == 5 {
                        let color = AnsiColor::Indexed(codes[i + 2].min(255) as u8);
                        if is_fg {
                            self.current_style.fg = Some(color);
                        } else {
                            self.current_style.bg = Some(color);
                        }
                        i += 2;
                    } else if i + 4 < codes.len() && codes[i + 1] == 2 {
                        let color = AnsiColor::Rgb(
                            codes[i + 2].min(255) as u8,
                            codes[i + 3].min(255) as u8,
                            codes[i + 4].min(255) as u8,
                        );
                        if is_fg {
                            self.current_style.fg = Some(color);
                        } else {
                            self.current_style.bg = Some(color);
                        }
                        i += 4;
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
}

fn parse_csi_numbers(raw: &str) -> Vec<usize> {
    if raw.is_empty() {
        return Vec::new();
    }
    raw.split(';')
        .map(|part| part.trim().parse::<usize>().unwrap_or(0))
        .collect()
}

fn parse_osc7_path(uri: &str) -> Option<PathBuf> {
    let without_scheme = uri.strip_prefix("file://")?;
    let slash_idx = without_scheme.find('/')?;
    let raw_path = &without_scheme[slash_idx..];
    let decoded = percent_decode(raw_path);
    if decoded.is_empty() {
        return None;
    }
    Some(PathBuf::from(decoded))
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn format_render_row(row: &[TerminalCell], cursor_col: Option<usize>) -> TerminalRenderRow {
    let default_style = TerminalCellStyle::default();
    let last_content = row
        .iter()
        .rposition(|c| c.ch != ' ' || c.style != default_style);
    let mut len = last_content.map(|i| i + 1).unwrap_or(0);
    let clamped_cursor = cursor_col.map(|c| c.min(row.len().saturating_sub(1)));
    if let Some(c) = clamped_cursor {
        len = len.max(c + 1);
    }

    let mut spans: Vec<TerminalSpan> = Vec::new();
    for cell in row.iter().take(len) {
        if let Some(last) = spans.last_mut()
            && last.style == cell.style
        {
            last.text.push(cell.ch);
        } else {
            let mut text = String::new();
            text.push(cell.ch);
            spans.push(TerminalSpan {
                text,
                style: cell.style,
            });
        }
    }

    TerminalRenderRow {
        spans,
        cursor_col: clamped_cursor,
    }
}

/// Translates a GPUI keystroke into PTY input bytes, returning `None` for OS/Cmd shortcuts.
pub fn keystroke_to_pty_bytes(
    key: &str,
    key_char: Option<&str>,
    ctrl: bool,
    alt: bool,
    shift: bool,
    cmd: bool,
) -> Option<Vec<u8>> {
    if cmd {
        return None;
    }
    let lower = key.to_ascii_lowercase();
    if ctrl {
        if lower == "space" {
            return Some(vec![0x00]);
        }
        if lower.len() == 1 {
            let b = lower.as_bytes()[0];
            if b.is_ascii_lowercase() {
                return Some(vec![(b - b'a') + 1]);
            }
            return match b {
                b'[' => Some(vec![0x1b]),
                b'\\' => Some(vec![0x1c]),
                b']' => Some(vec![0x1d]),
                b'^' => Some(vec![0x1e]),
                b'_' => Some(vec![0x1f]),
                _ => None,
            };
        }
        return None;
    }

    match lower.as_str() {
        "enter" => Some(b"\r".to_vec()),
        "backspace" => Some(b"\x7f".to_vec()),
        "tab" => Some(if shift {
            b"\x1b[Z".to_vec()
        } else {
            b"\t".to_vec()
        }),
        "escape" => Some(b"\x1b".to_vec()),
        "space" => Some(if alt {
            b"\x1b ".to_vec()
        } else {
            b" ".to_vec()
        }),
        "up" => Some(b"\x1b[A".to_vec()),
        "down" => Some(b"\x1b[B".to_vec()),
        "right" => Some(b"\x1b[C".to_vec()),
        "left" => Some(b"\x1b[D".to_vec()),
        "home" => Some(b"\x1b[H".to_vec()),
        "end" => Some(b"\x1b[F".to_vec()),
        "pageup" => Some(b"\x1b[5~".to_vec()),
        "pagedown" => Some(b"\x1b[6~".to_vec()),
        "delete" => Some(b"\x1b[3~".to_vec()),
        _ => {
            let text = key_char
                .filter(|s| !s.is_empty())
                .or_else(|| (key.chars().count() == 1).then_some(key))?;
            let mut bytes = Vec::with_capacity(text.len() + usize::from(alt));
            if alt {
                bytes.push(0x1b);
            }
            bytes.extend_from_slice(text.as_bytes());
            Some(bytes)
        }
    }
}

/// UI state for a single tab in the multi-tab interactive terminal.
#[derive(Debug)]
pub struct TerminalTabState {
    pub id: usize,
    pub title: String,
    pub cwd: PathBuf,
    pub lines: Vec<String>,
    pub screen: TerminalScreen,
    pub session: Option<InteractiveTerminalSession>,
    pub running_label: String,
}

impl TerminalTabState {
    /// Creates a new empty terminal tab state.
    pub fn new(id: usize, title: impl Into<String>, cwd: PathBuf) -> Self {
        Self {
            id,
            title: title.into(),
            cwd,
            lines: Vec::new(),
            screen: TerminalScreen::default(),
            session: None,
            running_label: String::new(),
        }
    }

    /// Appends a single line, enforcing the [`MAX_SCROLLBACK_LINES`] cap.
    pub fn push_line(&mut self, line: String) {
        self.screen.push_plain_line(&line);
        self.lines.push(line);
        if self.lines.len() > MAX_SCROLLBACK_LINES {
            let overflow = self.lines.len() - MAX_SCROLLBACK_LINES;
            self.lines.drain(0..overflow);
        }
    }

    /// Feeds raw PTY output into the VT screen emulator (updating `cwd` on OSC 7) and appends sanitized lines.
    pub fn push_chunk(&mut self, raw: &str) {
        self.screen.feed(raw);
        if let Some(next_cwd) = self.screen.take_cwd()
            && next_cwd.is_dir()
        {
            self.cwd = next_cwd;
        }
        for line in sanitize_terminal_chunk(raw) {
            self.lines.push(line);
            if self.lines.len() > MAX_SCROLLBACK_LINES {
                let overflow = self.lines.len() - MAX_SCROLLBACK_LINES;
                self.lines.drain(0..overflow);
            }
        }
    }

    /// Clears all buffered scrollback lines and resets the terminal screen.
    pub fn clear(&mut self) {
        self.lines.clear();
        self.screen.clear();
    }
}

async fn pump_stream<R>(mut reader: R, tx: async_channel::Sender<TerminalStreamEvent>)
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut buf = [0u8; READ_BUFFER_BYTES];
    let mut pending = Vec::<u8>::new();

    loop {
        match reader.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                pending.extend_from_slice(&buf[..n]);
                let text = drain_valid_utf8(&mut pending);
                if !text.is_empty() && tx.send(TerminalStreamEvent::Output(text)).await.is_err() {
                    return;
                }
            }
            Err(err) => {
                let _ = tx
                    .send(TerminalStreamEvent::Error(format!(
                        "Terminal stream read error: {err}"
                    )))
                    .await;
                break;
            }
        }
    }

    if !pending.is_empty() {
        let trailing = String::from_utf8_lossy(&pending).into_owned();
        if !trailing.is_empty() {
            let _ = tx.send(TerminalStreamEvent::Output(trailing)).await;
        }
    }
}

fn drain_valid_utf8(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    let mut offset = 0;

    while offset < pending.len() {
        match std::str::from_utf8(&pending[offset..]) {
            Ok(valid) => {
                out.push_str(valid);
                offset = pending.len();
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0
                    && let Ok(prefix) = std::str::from_utf8(&pending[offset..offset + valid_len])
                {
                    out.push_str(prefix);
                }
                offset += valid_len;
                match err.error_len() {
                    Some(bad_len) => {
                        out.push(char::REPLACEMENT_CHARACTER);
                        offset += bad_len;
                    }
                    None => {
                        // Keep incomplete trailing UTF-8 sequence for the next read.
                        break;
                    }
                }
            }
        }
    }

    if offset > 0 {
        pending.drain(0..offset);
    }

    out
}

fn build_shell_command(cwd: &PathBuf) -> (Command, bool) {
    #[cfg(unix)]
    let (mut cmd, is_pty) = {
        let shell = resolve_unix_shell();
        if let Some(python) = find_executable_on_path("python3") {
            let mut c = Command::new(python);
            c.arg("-u").arg("-c").arg(PYTHON_PTY_BRIDGE).arg(shell);
            (c, true)
        } else {
            (Command::new(shell), false)
        }
    };

    #[cfg(windows)]
    let (mut cmd, is_pty) = { (Command::new("cmd.exe"), false) };

    #[cfg(not(any(unix, windows)))]
    let (mut cmd, is_pty) = { (Command::new("sh"), false) };

    cmd.current_dir(cwd)
        .env("TERM", "xterm-256color")
        .env("COLORTERM", "truecolor")
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    (cmd, is_pty)
}

#[cfg(unix)]
fn resolve_unix_shell() -> String {
    if let Ok(shell) = std::env::var("SHELL") {
        let trimmed = shell.trim();
        if !trimmed.is_empty() && PathBuf::from(trimmed).is_file() {
            return trimmed.to_string();
        }
    }
    "/bin/sh".to_string()
}

#[cfg(unix)]
fn find_executable_on_path(name: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;

    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if let Ok(meta) = std::fs::metadata(&candidate)
            && meta.is_file()
            && (meta.permissions().mode() & 0o111) != 0
        {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn sanitize_preserves_sgr_and_strips_osc_and_non_sgr_csi() {
        let raw = "\x1b]0;Okure Terminal\x07\x1bP+q696e646e\x1b\\\x1b[?2004h\x1b[1;32mOK\x1b[0m \x1b[2Kdone\x1b]52;c;abc\x1b\\!\r\n";
        let lines = sanitize_terminal_chunk(raw);
        assert_eq!(lines, vec!["\x1b[1;32mOK\x1b[0m done!"]);
        let spans = okure_kernels::parse_ansi(&lines[0]);
        assert_eq!(spans[0].text, "OK");
        assert!(spans[0].style.bold);
    }

    #[test]
    fn sanitize_normalizes_crlf_and_standalone_cr() {
        let raw = "first\r\nloading 10%\rloading 100%\r\nthird\r\n";
        assert_eq!(
            sanitize_terminal_chunk(raw),
            vec!["first", "loading 100%", "third"]
        );

        assert_eq!(sanitize_terminal_chunk("keep\r"), vec!["keep"]);
        assert_eq!(sanitize_terminal_chunk("a\n\nb"), vec!["a", "", "b"]);
        assert!(sanitize_terminal_chunk("").is_empty());
        assert!(sanitize_terminal_chunk("\r\n").is_empty());
    }

    #[test]
    fn sanitize_strips_unterminated_escape_sequences() {
        assert_eq!(sanitize_terminal_chunk("hello\x1b[31"), vec!["hello"]);
        assert_eq!(sanitize_terminal_chunk("hello\x1b"), vec!["hello"]);
        assert_eq!(sanitize_terminal_chunk("hello\x1b]0;title"), vec!["hello"]);
    }

    #[test]
    fn tab_state_caps_scrollback_at_2000_lines() {
        let mut tab = TerminalTabState::new(2, "Shell 2", PathBuf::from("."));
        for i in 0..2050 {
            tab.push_line(format!("line {i}"));
        }
        assert_eq!(tab.lines.len(), MAX_SCROLLBACK_LINES);
        assert_eq!(tab.lines.first().map(String::as_str), Some("line 50"));
        assert_eq!(tab.lines.last().map(String::as_str), Some("line 2049"));

        tab.push_chunk("extra1\r\nextra2\r\n");
        assert_eq!(tab.lines.len(), MAX_SCROLLBACK_LINES);
        assert_eq!(tab.lines.last().map(String::as_str), Some("extra2"));

        tab.clear();
        assert!(tab.lines.is_empty());
    }

    #[test]
    fn drain_valid_utf8_preserves_split_multibyte_char() {
        let mut pending = b"ok \xf0\x9f".to_vec();
        assert_eq!(drain_valid_utf8(&mut pending), "ok ");
        assert_eq!(pending, b"\xf0\x9f");

        pending.extend_from_slice(b"\x9a\x80!");
        assert_eq!(drain_valid_utf8(&mut pending), "\u{1f680}!");
        assert!(pending.is_empty());
    }

    #[test]
    fn live_session_echo_and_clean_close() {
        let cwd = std::env::temp_dir();
        let (session, rx) = InteractiveTerminalSession::spawn(cwd).unwrap();

        #[cfg(unix)]
        if find_executable_on_path("python3").is_some() {
            assert!(session.is_pty());
        }

        let echo_cmd = if cfg!(windows) {
            "echo okure_pty^_ok\r\n"
        } else {
            "echo okure_pty\"\"_ok\n"
        };
        session.send_input(echo_cmd).unwrap();

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut collected = String::new();
        while Instant::now() < deadline && !collected.contains("okure_pty_ok") {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let timeout = remaining.min(Duration::from_millis(200));
            match rx.recv_blocking_timeout_fallback(timeout) {
                Some(TerminalStreamEvent::Output(chunk)) => collected.push_str(&chunk),
                Some(TerminalStreamEvent::Exited(_)) => break,
                Some(TerminalStreamEvent::Error(err)) => {
                    panic!("Unexpected terminal stream error: {err}");
                }
                None => {}
            }
        }

        assert!(
            collected.contains("okure_pty_ok"),
            "Expected output to contain okure_pty_ok, got: {collected:?}"
        );

        session.close();
        assert!(session.send_input("echo after_close\n").is_err());

        let close_deadline = Instant::now() + Duration::from_secs(3);
        let mut saw_exit = false;
        while Instant::now() < close_deadline {
            match rx.recv_blocking_timeout_fallback(Duration::from_millis(100)) {
                Some(TerminalStreamEvent::Exited(_)) => {
                    saw_exit = true;
                    break;
                }
                Some(_) => continue,
                None => {
                    if rx.is_closed() {
                        saw_exit = true;
                        break;
                    }
                }
            }
        }
        assert!(saw_exit, "Expected terminal session to exit after close()");
    }

    #[test]
    fn terminal_screen_handles_fish_probes_colors_cursor_osc7_and_split_csi() {
        let mut screen = TerminalScreen::new(24, 80);
        // Split escape + alt-screen probe + OSC 7 cwd update + SGR 256/RGB + cursor move + erase
        screen.feed("\x1b[?1049h\x1bP+q696e646e\x1b\\\x1b[?1049l");
        screen.feed("\x1b]7;file://host/tmp/my%20proj\x07");
        assert_eq!(screen.take_cwd(), Some(PathBuf::from("/tmp/my proj")));

        screen.feed("Hello\x1b[");
        screen.feed("38;2;217;138;43m!\x1b[0m");
        screen.feed("\x1b[1D?\x1b[K");
        let rows = screen.render_rows();
        assert_eq!(rows.len(), 1);
        let text: String = rows[0].spans.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(text, "Hello? ");
        assert_eq!(rows[0].cursor_col, Some(6));

        // 256-color SGR & backspace
        screen.feed("\r\n\x1b[38;5;196mab\x08c\x1b[0m");
        let rows = screen.render_rows();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].spans[0].text, "ac");
        assert_eq!(rows[1].spans[0].style.fg, Some(AnsiColor::Indexed(196)));

        // ED 2 clears screen
        screen.feed("\x1b[2J\x1b[H");
        let rows = screen.render_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].cursor_col, Some(0));
    }

    #[test]
    fn keystroke_to_pty_bytes_maps_control_navigation_and_text() {
        assert_eq!(
            keystroke_to_pty_bytes("enter", None, false, false, false, false),
            Some(b"\r".to_vec())
        );
        assert_eq!(
            keystroke_to_pty_bytes("backspace", None, false, false, false, false),
            Some(b"\x7f".to_vec())
        );
        assert_eq!(
            keystroke_to_pty_bytes("tab", None, false, false, false, false),
            Some(b"\t".to_vec())
        );
        assert_eq!(
            keystroke_to_pty_bytes("tab", None, false, false, true, false),
            Some(b"\x1b[Z".to_vec())
        );
        assert_eq!(
            keystroke_to_pty_bytes("up", None, false, false, false, false),
            Some(b"\x1b[A".to_vec())
        );
        assert_eq!(
            keystroke_to_pty_bytes("c", None, true, false, false, false),
            Some(vec![0x03])
        );
        assert_eq!(
            keystroke_to_pty_bytes("d", None, true, false, false, false),
            Some(vec![0x04])
        );
        assert_eq!(
            keystroke_to_pty_bytes("l", None, true, false, false, false),
            Some(vec![0x0c])
        );
        assert_eq!(
            keystroke_to_pty_bytes("f", None, false, true, false, false),
            Some(b"\x1bf".to_vec())
        );
        assert_eq!(
            keystroke_to_pty_bytes("a", Some("é"), false, false, false, false),
            Some("é".as_bytes().to_vec())
        );
        assert_eq!(
            keystroke_to_pty_bytes("v", None, false, false, false, true),
            None
        );
    }

    trait RecvTimeoutExt<T> {
        fn recv_blocking_timeout_fallback(&self, timeout: Duration) -> Option<T>;
    }

    impl<T> RecvTimeoutExt<T> for async_channel::Receiver<T> {
        fn recv_blocking_timeout_fallback(&self, timeout: Duration) -> Option<T> {
            let start = Instant::now();
            loop {
                match self.try_recv() {
                    Ok(item) => return Some(item),
                    Err(async_channel::TryRecvError::Closed) => return None,
                    Err(async_channel::TryRecvError::Empty) => {
                        if start.elapsed() >= timeout {
                            return None;
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        }
    }
}
