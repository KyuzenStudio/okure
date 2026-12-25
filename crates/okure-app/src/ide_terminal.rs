//! Interactive multi-tab terminal engine with PTY bridge on Unix and safe piped fallback.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use okure_core::{OkureError, OkureResult};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::{Notify, mpsc};

use crate::runtime::tokio_handle;

/// Maximum number of lines retained in a terminal tab's scrollback buffer.
pub const MAX_SCROLLBACK_LINES: usize = 2000;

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
    winsize = struct.pack("HHHH", 40, 120, 0, 0)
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
            # Answer minimal VT capability/DSR queries so shells like fish/zsh start instantly.
            probe = query_tail + chunk
            if b"\x1b[0c" in probe or b"\x1b[c" in probe:
                _write_all(master, b"\x1b[?62;c")
            if b"\x1b[6n" in probe:
                _write_all(master, b"\x1b[1;1R")
            if b"\x1b[5n" in probe:
                _write_all(master, b"\x1b[0n")
            query_tail = probe[-3:]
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

    /// Sends raw UTF-8 text (commands, REPL input, prompt answers) to the session stdin.
    pub fn send_input(&self, data: &str) -> Result<(), String> {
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
        tx.send(data.as_bytes().to_vec())
            .map_err(|_| "Terminal session input pipe closed".to_string())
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

/// UI state for a single tab in the multi-tab interactive terminal.
#[derive(Debug)]
pub struct TerminalTabState {
    pub id: usize,
    pub title: String,
    pub cwd: PathBuf,
    pub lines: Vec<String>,
    pub history: Vec<String>,
    pub history_index: Option<usize>,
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
            history: Vec::new(),
            history_index: None,
            session: None,
            running_label: String::new(),
        }
    }

    /// Appends a single line, enforcing the [`MAX_SCROLLBACK_LINES`] cap.
    pub fn push_line(&mut self, line: String) {
        self.lines.push(line);
        if self.lines.len() > MAX_SCROLLBACK_LINES {
            let overflow = self.lines.len() - MAX_SCROLLBACK_LINES;
            self.lines.drain(0..overflow);
        }
    }

    /// Sanitizes a raw output chunk and appends all resulting lines.
    pub fn push_chunk(&mut self, raw: &str) {
        for line in sanitize_terminal_chunk(raw) {
            self.push_line(line);
        }
    }

    /// Records a command in history, skipping blank entries and consecutive duplicates.
    pub fn push_history(&mut self, cmd: String) {
        let trimmed = cmd.trim();
        if trimmed.is_empty() {
            self.history_index = None;
            return;
        }
        if self.history.last().map(String::as_str) != Some(trimmed) {
            self.history.push(trimmed.to_string());
        }
        self.history_index = None;
    }

    /// Steps backward toward older commands in history.
    pub fn history_up(&mut self) -> Option<&str> {
        if self.history.is_empty() {
            return None;
        }
        let next_idx = match self.history_index {
            None => self.history.len() - 1,
            Some(0) => 0,
            Some(idx) => idx - 1,
        };
        self.history_index = Some(next_idx);
        self.history.get(next_idx).map(String::as_str)
    }

    /// Steps forward toward newer commands in history, returning `None` past the latest entry.
    pub fn history_down(&mut self) -> Option<&str> {
        let current = self.history_index?;
        if current + 1 < self.history.len() {
            let next_idx = current + 1;
            self.history_index = Some(next_idx);
            self.history.get(next_idx).map(String::as_str)
        } else {
            self.history_index = None;
            None
        }
    }

    /// Clears all buffered scrollback lines.
    pub fn clear(&mut self) {
        self.lines.clear();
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
    fn tab_state_history_navigation_and_dedup() {
        let mut tab = TerminalTabState::new(1, "Shell 1", PathBuf::from("."));

        assert_eq!(tab.history_up(), None);
        assert_eq!(tab.history_down(), None);

        tab.push_history("   ".to_string());
        tab.push_history("ls -la".to_string());
        tab.push_history("ls -la".to_string());
        tab.push_history("  pwd  ".to_string());
        tab.push_history("echo hi".to_string());
        assert_eq!(tab.history, vec!["ls -la", "pwd", "echo hi"]);
        assert_eq!(tab.history_index, None);

        assert_eq!(tab.history_up(), Some("echo hi"));
        assert_eq!(tab.history_up(), Some("pwd"));
        assert_eq!(tab.history_up(), Some("ls -la"));
        assert_eq!(tab.history_up(), Some("ls -la"));
        assert_eq!(tab.history_down(), Some("pwd"));
        assert_eq!(tab.history_down(), Some("echo hi"));
        assert_eq!(tab.history_down(), None);
        assert_eq!(tab.history_index, None);

        tab.history_up();
        tab.push_history("ls -la".to_string());
        assert_eq!(tab.history_index, None);
        assert_eq!(tab.history.len(), 4);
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

        session.send_input("echo okure_pty\"\"_ok\n").unwrap();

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
