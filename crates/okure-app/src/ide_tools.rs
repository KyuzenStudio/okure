//! IDE developer tools: Script Runner, Persistent Terminal Session, and Git Source Control engine.

use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use okure_core::OkureResult;
use tokio::io::{AsyncBufReadExt, BufReader};

use crate::runtime::spawn_tokio_channel;

const MAX_UNTRACKED_DIFF_BYTES: u64 = 512 * 1024;
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(50);

// ---------------------------------------------------------------------------
// 1. Script Runner
// ---------------------------------------------------------------------------

/// Resolved command line used to execute a workspace script file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptRunCommand {
    pub program: String,
    pub args: Vec<String>,
    pub display: String,
}

/// Events streamed from a running child process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcessStreamEvent {
    Stdout(String),
    Stderr(String),
    Exited(i32),
    Failed(String),
}

/// Returns `true` if `path` has a file extension supported by the script runner.
pub fn is_runnable_script(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(OsStr::to_str) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "py" | "rs" | "sh" | "bash" | "js" | "mjs" | "ts"
    )
}

/// Resolves the executable, arguments, and display string needed to run `path`.
pub fn resolve_script_command(
    path: &Path,
    workspace_root: &Path,
    preferred_python: Option<&Path>,
) -> Option<ScriptRunCommand> {
    let ext = path
        .extension()
        .and_then(OsStr::to_str)?
        .to_ascii_lowercase();
    let path_str = path.to_string_lossy().into_owned();

    match ext.as_str() {
        "py" => {
            let python = resolve_python_interpreter(workspace_root, preferred_python);
            let args = vec![path_str];
            let display = format_command_display(&python, &args);
            Some(ScriptRunCommand {
                program: python,
                args,
                display,
            })
        }
        "rs" => Some(resolve_rust_command(path, workspace_root)),
        "bash" => {
            let program = "bash".to_string();
            let args = vec![path_str];
            let display = format_command_display(&program, &args);
            Some(ScriptRunCommand {
                program,
                args,
                display,
            })
        }
        "sh" => {
            let program = "sh".to_string();
            let args = vec![path_str];
            let display = format_command_display(&program, &args);
            Some(ScriptRunCommand {
                program,
                args,
                display,
            })
        }
        "js" | "mjs" => {
            let program = "node".to_string();
            let args = vec![path_str];
            let display = format_command_display(&program, &args);
            Some(ScriptRunCommand {
                program,
                args,
                display,
            })
        }
        "ts" => {
            let program = if executable_on_path("bun") {
                "bun".to_string()
            } else {
                "node".to_string()
            };
            let args = vec![path_str];
            let display = format_command_display(&program, &args);
            Some(ScriptRunCommand {
                program,
                args,
                display,
            })
        }
        _ => None,
    }
}

fn resolve_python_interpreter(workspace_root: &Path, preferred_python: Option<&Path>) -> String {
    if let Some(preferred) = preferred_python
        && preferred.exists()
    {
        return preferred.to_string_lossy().into_owned();
    }

    #[cfg(windows)]
    let candidates = [
        workspace_root
            .join(".venv")
            .join("Scripts")
            .join("python.exe"),
        workspace_root.join(".venv").join("bin").join("python"),
        workspace_root
            .join("venv")
            .join("Scripts")
            .join("python.exe"),
        workspace_root.join("venv").join("bin").join("python"),
    ];
    #[cfg(not(windows))]
    let candidates = [
        workspace_root.join(".venv").join("bin").join("python"),
        workspace_root
            .join(".venv")
            .join("Scripts")
            .join("python.exe"),
        workspace_root.join("venv").join("bin").join("python"),
        workspace_root
            .join("venv")
            .join("Scripts")
            .join("python.exe"),
    ];

    for candidate in candidates {
        if candidate.is_file() {
            return candidate.to_string_lossy().into_owned();
        }
    }

    if cfg!(windows) {
        "python".to_string()
    } else {
        "python3".to_string()
    }
}

fn resolve_rust_command(path: &Path, workspace_root: &Path) -> ScriptRunCommand {
    let abs_path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        workspace_root.join(path)
    };

    if let Some(manifest_dir) = find_cargo_manifest_dir(&abs_path, workspace_root) {
        let mut args = vec!["run".to_string()];

        if !paths_refer_to_same(&manifest_dir, workspace_root) {
            args.push("--manifest-path".to_string());
            args.push(
                manifest_dir
                    .join("Cargo.toml")
                    .to_string_lossy()
                    .into_owned(),
            );
        }

        if let Some(bin_name) = cargo_bin_name(&abs_path, &manifest_dir) {
            args.push("--bin".to_string());
            args.push(bin_name);
        }

        let program = "cargo".to_string();
        let display = format_command_display(&program, &args);
        return ScriptRunCommand {
            program,
            args,
            display,
        };
    }

    let stem = path.file_stem().and_then(OsStr::to_str).unwrap_or("script");
    let sanitized_stem: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let path_str = path.to_string_lossy().into_owned();

    #[cfg(windows)]
    {
        let out_bin = std::env::temp_dir().join(format!("okure_run_{sanitized_stem}.exe"));
        let out_str = out_bin.to_string_lossy().into_owned();
        let cmd_str = format!("rustc \"{path_str}\" -o \"{out_str}\" && \"{out_str}\"");
        ScriptRunCommand {
            program: "cmd".to_string(),
            args: vec!["/C".to_string(), cmd_str.clone()],
            display: cmd_str,
        }
    }
    #[cfg(not(windows))]
    {
        let out_bin = std::env::temp_dir().join(format!("okure_run_{sanitized_stem}"));
        let out_str = out_bin.to_string_lossy().into_owned();
        let script = "rustc \"$1\" -o \"$2\" && { \"$2\"; status=$?; rm -f \"$2\"; exit $status; }";
        let display = format!(
            "rustc {} -o {} && {}",
            quote_display_arg(&path_str),
            quote_display_arg(&out_str),
            quote_display_arg(&out_str)
        );
        ScriptRunCommand {
            program: "sh".to_string(),
            args: vec![
                "-c".to_string(),
                script.to_string(),
                "okure-run".to_string(),
                path_str,
                out_str,
            ],
            display,
        }
    }
}

fn find_cargo_manifest_dir(path: &Path, workspace_root: &Path) -> Option<PathBuf> {
    let root_canon = std::fs::canonicalize(workspace_root).ok();
    let path_canon = std::fs::canonicalize(path).ok();
    let search_path = path_canon.as_deref().unwrap_or(path);
    let search_root = root_canon.as_deref().unwrap_or(workspace_root);

    let mut current = search_path.parent()?;
    while current.starts_with(search_root) {
        if current.join("Cargo.toml").is_file() {
            return Some(current.to_path_buf());
        }
        if current == search_root {
            break;
        }
        current = current.parent()?;
    }
    None
}

fn cargo_bin_name(path: &Path, manifest_dir: &Path) -> Option<String> {
    let path_canon = std::fs::canonicalize(path).ok();
    let manifest_canon = std::fs::canonicalize(manifest_dir).ok();
    let p = path_canon.as_deref().unwrap_or(path);
    let m = manifest_canon.as_deref().unwrap_or(manifest_dir);

    let rel = p.strip_prefix(m).ok()?;
    let components: Vec<&OsStr> = rel.components().map(Component::as_os_str).collect();
    if components.len() == 3
        && components[0] == OsStr::new("src")
        && components[1] == OsStr::new("bin")
    {
        let file_path = Path::new(components[2]);
        let ext = file_path.extension()?.to_str()?;
        if ext.eq_ignore_ascii_case("rs") {
            return file_path.file_stem()?.to_str().map(str::to_string);
        }
    }
    None
}

fn paths_refer_to_same(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn executable_on_path(name: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return true;
        }
        #[cfg(windows)]
        {
            for ext in ["exe", "cmd", "bat"] {
                if dir.join(format!("{name}.{ext}")).is_file() {
                    return true;
                }
            }
        }
    }
    false
}

fn quote_display_arg(arg: &str) -> String {
    if arg.is_empty() || arg.chars().any(char::is_whitespace) {
        format!("\"{arg}\"")
    } else {
        arg.to_string()
    }
}

fn format_command_display(program: &str, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(quote_display_arg(program));
    for arg in args {
        parts.push(quote_display_arg(arg));
    }
    parts.join(" ")
}

/// Spawns `program` with `args` inside `cwd` on the shared Tokio runtime, streaming stdout/stderr
/// lines over an `async_channel::Receiver` and polling `cancel` periodically to terminate early.
pub fn spawn_streaming_command(
    program: String,
    args: Vec<String>,
    cwd: PathBuf,
    cancel: Arc<AtomicBool>,
) -> OkureResult<async_channel::Receiver<ProcessStreamEvent>> {
    spawn_tokio_channel(move |tx| async move {
        if cancel.load(Ordering::Acquire) {
            let _ = tx
                .send(ProcessStreamEvent::Failed("Command cancelled".to_string()))
                .await;
            return;
        }

        let mut command = tokio::process::Command::new(&program);
        command
            .args(&args)
            .current_dir(&cwd)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(err) => {
                let _ = tx
                    .send(ProcessStreamEvent::Failed(format!(
                        "Failed to start `{program}`: {err}"
                    )))
                    .await;
                return;
            }
        };

        let stdout_task = child.stdout.take().map(|stdout| {
            let tx_out = tx.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if tx_out.send(ProcessStreamEvent::Stdout(line)).await.is_err() {
                        break;
                    }
                }
            })
        });

        let stderr_task = child.stderr.take().map(|stderr| {
            let tx_err = tx.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if tx_err.send(ProcessStreamEvent::Stderr(line)).await.is_err() {
                        break;
                    }
                }
            })
        });

        let mut interval = tokio::time::interval(CANCEL_POLL_INTERVAL);
        let outcome = loop {
            tokio::select! {
                status = child.wait() => {
                    break Some(status);
                }
                _ = interval.tick() => {
                    if cancel.load(Ordering::Acquire) {
                        let _ = child.kill().await;
                        let _ = child.wait().await;
                        break None;
                    }
                }
            }
        };

        if let Some(status_result) = outcome {
            if let Some(handle) = stdout_task {
                let _ = tokio::time::timeout(Duration::from_millis(500), handle).await;
            }
            if let Some(handle) = stderr_task {
                let _ = tokio::time::timeout(Duration::from_millis(500), handle).await;
            }

            match status_result {
                Ok(status) => {
                    let code = status.code().unwrap_or(-1);
                    let _ = tx.send(ProcessStreamEvent::Exited(code)).await;
                }
                Err(err) => {
                    let _ = tx
                        .send(ProcessStreamEvent::Failed(format!(
                            "Process wait failed: {err}"
                        )))
                        .await;
                }
            }
        } else {
            if let Some(handle) = stdout_task {
                handle.abort();
            }
            if let Some(handle) = stderr_task {
                handle.abort();
            }
            let _ = tx
                .send(ProcessStreamEvent::Failed("Command cancelled".to_string()))
                .await;
        }
    })
}

// ---------------------------------------------------------------------------
// 2. Persistent Workspace Terminal
// ---------------------------------------------------------------------------

/// Tracks working directory and command history across shell invocations.
#[derive(Debug, Clone)]
pub struct TerminalSessionState {
    cwd: PathBuf,
    prev_cwd: Option<PathBuf>,
    history: Vec<String>,
    history_index: Option<usize>,
}

impl TerminalSessionState {
    /// Creates a new terminal session rooted at `workspace_root`.
    pub fn new(workspace_root: PathBuf) -> Self {
        Self {
            cwd: workspace_root,
            prev_cwd: None,
            history: Vec::new(),
            history_index: None,
        }
    }

    /// Sets the current working directory and records the previous one in `prev_cwd`.
    pub fn set_cwd(&mut self, cwd: PathBuf) {
        if self.cwd != cwd {
            let previous = std::mem::replace(&mut self.cwd, cwd);
            self.prev_cwd = Some(previous);
        }
    }

    /// Returns the current working directory.
    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    /// Appends a command to history, ignoring blank entries and consecutive duplicates.
    pub fn push_history(&mut self, cmd: String) {
        if cmd.trim().is_empty() {
            return;
        }
        if self.history.last().is_some_and(|last| last == &cmd) {
            self.history_index = None;
            return;
        }
        self.history.push(cmd);
        self.history_index = None;
    }

    /// Steps backward in command history and returns the selected command, if any.
    pub fn history_up(&mut self) -> Option<&str> {
        if self.history.is_empty() {
            return None;
        }
        let next = match self.history_index {
            None => self.history.len().saturating_sub(1),
            Some(0) => 0,
            Some(idx) => idx.saturating_sub(1),
        };
        self.history_index = Some(next);
        self.history.get(next).map(String::as_str)
    }

    /// Steps forward in command history, returning `None` once past the newest entry.
    pub fn history_down(&mut self) -> Option<&str> {
        let idx = self.history_index?;
        let next = idx.saturating_add(1);
        if next < self.history.len() {
            self.history_index = Some(next);
            self.history.get(next).map(String::as_str)
        } else {
            self.history_index = None;
            None
        }
    }

    /// Intercepts standalone `cd` commands (`cd`, `cd ~`, `cd -`, `cd <path>`) and updates `cwd`.
    ///
    /// Returns `None` for non-`cd` commands and compound shell commands (e.g. `cd foo && ls`).
    pub fn try_handle_cd(&mut self, cmd: &str) -> Option<Result<PathBuf, String>> {
        let trimmed = cmd.trim();
        let rest = if trimmed == "cd" {
            ""
        } else {
            let after = trimmed.strip_prefix("cd")?;
            let mut chars = after.chars();
            let first = chars.next()?;
            if !first.is_whitespace() {
                return None;
            }
            after.trim()
        };

        if contains_unquoted_shell_operator(rest) {
            return None;
        }

        let tokens = match parse_shell_tokens(rest) {
            Ok(tokens) => tokens,
            Err(err) => return Some(Err(err)),
        };

        if tokens.len() > 1 {
            return Some(Err("cd: too many arguments".to_string()));
        }

        let target = match tokens.first().map(String::as_str) {
            None | Some("~") => match user_home_dir() {
                Some(home) => home,
                None => return Some(Err("cd: home directory is not set".to_string())),
            },
            Some("-") => match self.prev_cwd.clone() {
                Some(prev) => prev,
                None => return Some(Err("cd: OLDPWD not set".to_string())),
            },
            Some(arg) => {
                if let Some(sub) = arg.strip_prefix("~/").or_else(|| arg.strip_prefix("~\\")) {
                    match user_home_dir() {
                        Some(home) => home.join(sub),
                        None => return Some(Err("cd: home directory is not set".to_string())),
                    }
                } else {
                    let candidate = Path::new(arg);
                    if candidate.is_absolute() {
                        candidate.to_path_buf()
                    } else {
                        self.cwd.join(candidate)
                    }
                }
            }
        };

        if !target.exists() {
            return Some(Err(format!("cd: {}: No such directory", target.display())));
        }
        if !target.is_dir() {
            return Some(Err(format!("cd: {}: Not a directory", target.display())));
        }

        let resolved = std::fs::canonicalize(&target).unwrap_or(target);
        self.set_cwd(resolved.clone());
        Some(Ok(resolved))
    }
}

fn contains_unquoted_shell_operator(input: &str) -> bool {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    for ch in input.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if !in_single && ch == '\\' {
            escaped = true;
            continue;
        }
        if !in_double && ch == '\'' {
            in_single = !in_single;
            continue;
        }
        if !in_single && ch == '"' {
            in_double = !in_double;
            continue;
        }
        if !in_single && !in_double && matches!(ch, ';' | '&' | '|' | '>' | '<') {
            return true;
        }
    }
    false
}

fn parse_shell_tokens(input: &str) -> Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    for ch in input.chars() {
        if escaped {
            current.push(ch);
            in_token = true;
            escaped = false;
            continue;
        }
        if !in_single && ch == '\\' {
            escaped = true;
            in_token = true;
            continue;
        }
        if !in_double && ch == '\'' {
            in_single = !in_single;
            in_token = true;
            continue;
        }
        if !in_single && ch == '"' {
            in_double = !in_double;
            in_token = true;
            continue;
        }
        if !in_single && !in_double && ch.is_whitespace() {
            if in_token {
                tokens.push(std::mem::take(&mut current));
                in_token = false;
            }
            continue;
        }
        current.push(ch);
        in_token = true;
    }

    if escaped {
        return Err("cd: trailing backslash escape".to_string());
    }
    if in_single || in_double {
        return Err("cd: unclosed quote".to_string());
    }
    if in_token {
        tokens.push(current);
    }
    Ok(tokens)
}

fn user_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    let var = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
    #[cfg(not(windows))]
    let var = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"));

    var.filter(|s| !s.is_empty()).map(PathBuf::from)
}

/// Spawns a shell command inside `cwd` (`sh -c` on Unix, `cmd /C` on Windows).
pub fn spawn_shell_command(
    cmd: String,
    cwd: PathBuf,
    cancel: Arc<AtomicBool>,
) -> OkureResult<async_channel::Receiver<ProcessStreamEvent>> {
    #[cfg(windows)]
    {
        spawn_streaming_command("cmd".to_string(), vec!["/C".to_string(), cmd], cwd, cancel)
    }
    #[cfg(not(windows))]
    {
        spawn_streaming_command("sh".to_string(), vec!["-c".to_string(), cmd], cwd, cancel)
    }
}

// ---------------------------------------------------------------------------
// 3. Git Source Control Engine
// ---------------------------------------------------------------------------

/// A single changed entry reported by `git status --porcelain=v1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitChangeEntry {
    pub relative_path: String,
    pub staged: Option<char>,
    pub unstaged: Option<char>,
}

/// Snapshot of a workspace repository's branch and pending changes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GitRepoSnapshot {
    pub is_repo: bool,
    pub branch: String,
    pub changes: Vec<GitChangeEntry>,
}

fn git_command(root: &Path) -> std::process::Command {
    let mut cmd = std::process::Command::new("git");
    cmd.current_dir(root).env("GIT_TERMINAL_PROMPT", "0");
    cmd
}

fn tokio_git_command(root: &Path) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new("git");
    cmd.current_dir(root).env("GIT_TERMINAL_PROMPT", "0");
    cmd
}

/// Synchronously captures the repository branch and porcelain status snapshot for `root`.
pub fn git_status_snapshot(root: &Path) -> GitRepoSnapshot {
    let status_out = match git_command(root)
        .args(["status", "--porcelain=v1", "-uall"])
        .output()
    {
        Ok(out) if out.status.success() => out,
        _ => return GitRepoSnapshot::default(),
    };

    let branch = match git_command(root)
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .output()
    {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).trim().to_string(),
        _ => match git_command(root)
            .args(["symbolic-ref", "--short", "HEAD"])
            .output()
        {
            Ok(out) if out.status.success() => {
                String::from_utf8_lossy(&out.stdout).trim().to_string()
            }
            _ => "HEAD".to_string(),
        },
    };

    let stdout = String::from_utf8_lossy(&status_out.stdout);
    let changes = parse_porcelain_changes(&stdout);
    GitRepoSnapshot {
        is_repo: true,
        branch,
        changes,
    }
}

/// Asynchronously captures the Git status snapshot on the shared Tokio runtime.
pub fn git_status_snapshot_channel(
    root: PathBuf,
) -> OkureResult<async_channel::Receiver<GitRepoSnapshot>> {
    spawn_tokio_channel(move |tx| async move {
        let status_out = match tokio_git_command(&root)
            .args(["status", "--porcelain=v1", "-uall"])
            .output()
            .await
        {
            Ok(out) if out.status.success() => out,
            _ => {
                let _ = tx.send(GitRepoSnapshot::default()).await;
                return;
            }
        };

        let branch = match tokio_git_command(&root)
            .args(["rev-parse", "--abbrev-ref", "HEAD"])
            .output()
            .await
        {
            Ok(out) if out.status.success() => {
                String::from_utf8_lossy(&out.stdout).trim().to_string()
            }
            _ => match tokio_git_command(&root)
                .args(["symbolic-ref", "--short", "HEAD"])
                .output()
                .await
            {
                Ok(out) if out.status.success() => {
                    String::from_utf8_lossy(&out.stdout).trim().to_string()
                }
                _ => "HEAD".to_string(),
            },
        };

        let stdout = String::from_utf8_lossy(&status_out.stdout);
        let snapshot = GitRepoSnapshot {
            is_repo: true,
            branch,
            changes: parse_porcelain_changes(&stdout),
        };
        let _ = tx.send(snapshot).await;
    })
}

fn parse_porcelain_changes(porcelain: &str) -> Vec<GitChangeEntry> {
    let mut entries = Vec::new();
    for raw_line in porcelain.lines() {
        let line = raw_line.trim_end_matches('\r');
        let mut chars = line.chars();
        let Some(x) = chars.next() else { continue };
        let Some(y) = chars.next() else { continue };
        let Some(sep) = chars.next() else { continue };
        if sep != ' ' {
            continue;
        }
        let raw_path = chars.as_str();
        if raw_path.is_empty() {
            continue;
        }

        let path_part = if matches!(x, 'R' | 'C')
            && let Some((_, dest)) = raw_path.split_once(" -> ")
        {
            dest
        } else {
            raw_path
        };

        let relative_path = unquote_git_path(path_part);
        let (staged, unstaged) = if x == '?' && y == '?' {
            (None, Some('?'))
        } else {
            ((x != ' ').then_some(x), (y != ' ').then_some(y))
        };

        entries.push(GitChangeEntry {
            relative_path,
            staged,
            unstaged,
        });
    }
    entries
}

fn unquote_git_path(raw: &str) -> String {
    let Some(inner) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return raw.to_string();
    };
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn is_untracked_file(root: &Path, relative_path: &str) -> bool {
    let Ok(out) = git_command(root)
        .args(["status", "--porcelain=v1", "--", relative_path])
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    String::from_utf8_lossy(&out.stdout).starts_with("?? ")
}

fn resolve_confined_path(root: &Path, relative_path: &str) -> Result<PathBuf, String> {
    if relative_path.is_empty() {
        return Err("Path cannot be empty".to_string());
    }
    let rel = Path::new(relative_path);
    if rel.is_absolute() {
        return Err("Path must be relative to the repository root".to_string());
    }
    for comp in rel.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(format!("Path escapes repository root: {relative_path}"));
        }
    }

    let root_canon = std::fs::canonicalize(root)
        .map_err(|err| format!("Failed to resolve repository root: {err}"))?;
    let candidate = root_canon.join(rel);

    // If the path already exists, canonicalize it to ensure symlinks cannot escape `root`.
    if let Ok(existing_canon) = std::fs::canonicalize(&candidate) {
        if !existing_canon.starts_with(&root_canon) || existing_canon == root_canon {
            return Err(format!("Path escapes repository root: {relative_path}"));
        }
        return Ok(existing_canon);
    }

    Ok(candidate)
}

/// Returns the unified diff for `relative_path` (or a `+` line preview for untracked files).
pub fn git_diff_file(root: &Path, relative_path: &str, staged: bool) -> String {
    if relative_path.is_empty() {
        return String::new();
    }

    if !staged && is_untracked_file(root, relative_path) {
        return format_untracked_diff(root, relative_path);
    }

    let mut cmd = git_command(root);
    cmd.arg("diff");
    if staged {
        cmd.arg("--cached");
    }
    cmd.arg("--").arg(relative_path);

    match cmd.output() {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).into_owned(),
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            if stderr.is_empty() {
                String::from_utf8_lossy(&out.stdout).into_owned()
            } else {
                stderr
            }
        }
        Err(err) => format!("Failed to run git diff: {err}"),
    }
}

fn format_untracked_diff(root: &Path, relative_path: &str) -> String {
    let full_path = match resolve_confined_path(root, relative_path) {
        Ok(p) => p,
        Err(err) => return err,
    };

    let metadata = match std::fs::metadata(&full_path) {
        Ok(meta) => meta,
        Err(err) => return format!("Failed to read untracked file `{relative_path}`: {err}"),
    };
    if metadata.is_dir() {
        return format!("Untracked directory: {relative_path}");
    }
    if metadata.len() > MAX_UNTRACKED_DIFF_BYTES {
        return format!(
            "diff --git a/{relative_path} b/{relative_path}\nnew file mode 100644\n(Untracked file exceeds preview limit: {} bytes)",
            metadata.len()
        );
    }

    let bytes = match std::fs::read(&full_path) {
        Ok(bytes) => bytes,
        Err(err) => return format!("Failed to read untracked file `{relative_path}`: {err}"),
    };
    if bytes.contains(&0) {
        return format!(
            "diff --git a/{relative_path} b/{relative_path}\nnew file mode 100644\nBinary file not shown"
        );
    }

    let content = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = content.lines().collect();
    let mut out = String::new();
    out.push_str(&format!("diff --git a/{relative_path} b/{relative_path}\n"));
    out.push_str("new file mode 100644\n");
    out.push_str("--- /dev/null\n");
    out.push_str(&format!("+++ b/{relative_path}\n"));
    if !lines.is_empty() {
        out.push_str(&format!("@@ -0,0 +1,{} @@\n", lines.len()));
        for line in lines {
            out.push('+');
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn format_git_failure(action: &str, out: &std::process::Output) -> String {
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let detail = if !stderr.is_empty() { stderr } else { stdout };
    if detail.is_empty() {
        format!(
            "{action} failed with exit code {}",
            out.status.code().unwrap_or(-1)
        )
    } else {
        detail
    }
}

/// Stages `relative_path` using `git add -- <path>`.
pub fn git_stage_file(root: &Path, relative_path: &str) -> Result<(), String> {
    if relative_path.is_empty() {
        return Err("Path cannot be empty".to_string());
    }
    let out = git_command(root)
        .args(["add", "--", relative_path])
        .output()
        .map_err(|err| format!("Failed to run git add: {err}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format_git_failure("git add", &out))
    }
}

/// Unstages `relative_path` using `git restore --staged`, falling back to `git reset HEAD`
/// (and `git rm --cached` for unborn HEAD repositories).
pub fn git_unstage_file(root: &Path, relative_path: &str) -> Result<(), String> {
    if relative_path.is_empty() {
        return Err("Path cannot be empty".to_string());
    }

    let restore = git_command(root)
        .args(["restore", "--staged", "--", relative_path])
        .output()
        .map_err(|err| format!("Failed to run git restore: {err}"))?;
    if restore.status.success() {
        return Ok(());
    }

    let reset = git_command(root)
        .args(["reset", "HEAD", "--", relative_path])
        .output()
        .map_err(|err| format!("Failed to run git reset: {err}"))?;
    if reset.status.success() {
        return Ok(());
    }

    let rm_cached = git_command(root)
        .args(["rm", "--cached", "--", relative_path])
        .output()
        .map_err(|err| format!("Failed to run git rm --cached: {err}"))?;
    if rm_cached.status.success() {
        return Ok(());
    }

    Err(format_git_failure("git restore --staged", &restore))
}

/// Discards working-tree changes for `relative_path` (removes untracked files safely inside `root`).
pub fn git_discard_file(root: &Path, relative_path: &str) -> Result<(), String> {
    if is_untracked_file(root, relative_path) {
        let target = resolve_confined_path(root, relative_path)?;
        if !target.exists() {
            return Ok(());
        }
        if target.is_dir() {
            std::fs::remove_dir_all(&target)
                .map_err(|err| format!("Failed to remove untracked directory: {err}"))?;
        } else {
            std::fs::remove_file(&target)
                .map_err(|err| format!("Failed to remove untracked file: {err}"))?;
        }
        return Ok(());
    }

    if relative_path.is_empty() {
        return Err("Path cannot be empty".to_string());
    }
    let out = git_command(root)
        .args(["checkout", "--", relative_path])
        .output()
        .map_err(|err| format!("Failed to run git checkout: {err}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format_git_failure("git checkout", &out))
    }
}

/// Commits staged changes with a non-empty `message`.
pub fn git_commit(root: &Path, message: &str) -> Result<String, String> {
    let trimmed = message.trim();
    if trimmed.is_empty() {
        return Err("Commit message cannot be empty".to_string());
    }

    let out = git_command(root)
        .args(["commit", "-m", trimmed])
        .output()
        .map_err(|err| format!("Failed to run git commit: {err}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        Err(format_git_failure("git commit", &out))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::AtomicU64;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("okure_ide_tools_{label}_{pid}_{id}"));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn run_git(root: &Path, args: &[&str]) {
        let out = std::process::Command::new("git")
            .current_dir(root)
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn is_runnable_script_filters_supported_extensions() {
        for name in [
            "train.py",
            "MAIN.PY",
            "main.rs",
            "run.sh",
            "setup.bash",
            "index.js",
            "mod.mjs",
            "app.ts",
        ] {
            assert!(
                is_runnable_script(Path::new(name)),
                "expected {name} runnable"
            );
        }
        for name in [
            "README.md",
            "data.parquet",
            "config.toml",
            "noext",
            "notes.txt",
        ] {
            assert!(
                !is_runnable_script(Path::new(name)),
                "expected {name} not runnable"
            );
        }
    }

    #[test]
    fn resolve_script_command_python_precedence() {
        let dir = TempDir::new("py_precedence");
        let script = dir.path.join("train.py");
        fs::write(&script, "print('hi')\n").unwrap();

        // Fallback when neither preferred nor venv exists.
        let fallback = resolve_script_command(&script, &dir.path, None).unwrap();
        let expected_fallback = if cfg!(windows) { "python" } else { "python3" };
        assert_eq!(fallback.program, expected_fallback);
        assert_eq!(fallback.args, vec![script.to_string_lossy().into_owned()]);

        // Workspace venv beats fallback.
        let venv_py = if cfg!(windows) {
            dir.path.join(".venv").join("Scripts").join("python.exe")
        } else {
            dir.path.join(".venv").join("bin").join("python")
        };
        fs::create_dir_all(venv_py.parent().unwrap()).unwrap();
        fs::write(&venv_py, "").unwrap();

        let from_venv = resolve_script_command(&script, &dir.path, None).unwrap();
        assert_eq!(from_venv.program, venv_py.to_string_lossy().into_owned());

        // Non-existent preferred python falls back to venv.
        let missing = dir.path.join("does_not_exist_python");
        let missing_pref = resolve_script_command(&script, &dir.path, Some(&missing)).unwrap();
        assert_eq!(missing_pref.program, venv_py.to_string_lossy().into_owned());

        // Existing preferred python beats venv.
        let preferred = dir.path.join("custom_python");
        fs::write(&preferred, "").unwrap();
        let from_pref = resolve_script_command(&script, &dir.path, Some(&preferred)).unwrap();
        assert_eq!(from_pref.program, preferred.to_string_lossy().into_owned());
    }

    #[test]
    fn resolve_script_command_rust_cargo_and_standalone() {
        let cargo_dir = TempDir::new("rust_cargo");
        fs::write(
            cargo_dir.path.join("Cargo.toml"),
            "[package]\nname = \"demo\"\n",
        )
        .unwrap();
        let bin_dir = cargo_dir.path.join("src").join("bin");
        fs::create_dir_all(&bin_dir).unwrap();
        let bin_rs = bin_dir.join("worker.rs");
        fs::write(&bin_rs, "fn main() {}\n").unwrap();

        let bin_cmd = resolve_script_command(&bin_rs, &cargo_dir.path, None).unwrap();
        assert_eq!(bin_cmd.program, "cargo");
        assert_eq!(bin_cmd.args, vec!["run", "--bin", "worker"]);
        assert_eq!(bin_cmd.display, "cargo run --bin worker");

        let main_rs = cargo_dir.path.join("src").join("main.rs");
        fs::write(&main_rs, "fn main() {}\n").unwrap();
        let main_cmd = resolve_script_command(&main_rs, &cargo_dir.path, None).unwrap();
        assert_eq!(main_cmd.program, "cargo");
        assert_eq!(main_cmd.args, vec!["run"]);

        let standalone_dir = TempDir::new("rust_standalone");
        let standalone_rs = standalone_dir.path.join("hello.rs");
        fs::write(&standalone_rs, "fn main() {}\n").unwrap();
        let standalone_cmd =
            resolve_script_command(&standalone_rs, &standalone_dir.path, None).unwrap();
        assert!(standalone_cmd.display.contains("rustc"));
        assert!(
            standalone_cmd
                .args
                .iter()
                .any(|arg| arg.contains("hello.rs"))
        );
    }

    #[test]
    fn resolve_script_command_shell_and_js() {
        let dir = TempDir::new("sh_js");
        let sh = dir.path.join("build.sh");
        let bash = dir.path.join("deploy.bash");
        let js = dir.path.join("index.js");
        let mjs = dir.path.join("mod.mjs");
        let txt = dir.path.join("notes.txt");

        assert_eq!(
            resolve_script_command(&sh, &dir.path, None)
                .unwrap()
                .program,
            "sh"
        );
        assert_eq!(
            resolve_script_command(&bash, &dir.path, None)
                .unwrap()
                .program,
            "bash"
        );
        assert_eq!(
            resolve_script_command(&js, &dir.path, None)
                .unwrap()
                .program,
            "node"
        );
        assert_eq!(
            resolve_script_command(&mjs, &dir.path, None)
                .unwrap()
                .program,
            "node"
        );
        assert!(resolve_script_command(&txt, &dir.path, None).is_none());
    }

    #[test]
    fn terminal_session_history_and_cd() {
        let root = TempDir::new("term_state");
        let sub = root.path.join("sub dir");
        fs::create_dir_all(&sub).unwrap();
        let root_canon = fs::canonicalize(&root.path).unwrap();
        let sub_canon = fs::canonicalize(&sub).unwrap();

        let mut state = TerminalSessionState::new(root_canon.clone());
        assert_eq!(state.cwd(), root_canon.as_path());

        // History ignores blank and consecutive duplicates.
        state.push_history("   ".to_string());
        state.push_history("echo 1".to_string());
        state.push_history("echo 1".to_string());
        state.push_history("echo 2".to_string());
        state.push_history("echo 1".to_string());

        assert_eq!(state.history_up(), Some("echo 1"));
        assert_eq!(state.history_up(), Some("echo 2"));
        assert_eq!(state.history_up(), Some("echo 1"));
        assert_eq!(state.history_up(), Some("echo 1"));
        assert_eq!(state.history_down(), Some("echo 2"));
        assert_eq!(state.history_down(), Some("echo 1"));
        assert_eq!(state.history_down(), None);

        // Non-cd and compound commands return None.
        assert!(state.try_handle_cd("ls -la").is_none());
        assert!(state.try_handle_cd("cdrom").is_none());
        assert!(state.try_handle_cd("cd \"sub dir\" && ls").is_none());

        // cd - before any change errors.
        assert!(state.try_handle_cd("cd -").unwrap().is_err());

        // Quoted relative cd succeeds.
        let entered = state.try_handle_cd("cd \"sub dir\"").unwrap().unwrap();
        assert_eq!(entered, sub_canon);
        assert_eq!(state.cwd(), sub_canon.as_path());

        // Invalid directory errors without changing cwd.
        assert!(
            state
                .try_handle_cd("cd nonexistent_folder")
                .unwrap()
                .is_err()
        );
        assert_eq!(state.cwd(), sub_canon.as_path());

        // cd - returns to previous cwd.
        let back = state.try_handle_cd("cd -").unwrap().unwrap();
        assert_eq!(back, root_canon);
        assert_eq!(state.cwd(), root_canon.as_path());
    }

    #[test]
    fn spawn_shell_command_streams_stdout_and_cancels() {
        let dir = TempDir::new("spawn_stream");
        let cancel = Arc::new(AtomicBool::new(false));
        let rx = spawn_shell_command(
            "echo okure_line_1; echo okure_line_2".to_string(),
            dir.path.clone(),
            cancel,
        )
        .unwrap();

        let mut stdout = Vec::new();
        let mut exit_code = None;
        while let Ok(event) = rx.recv_blocking() {
            match event {
                ProcessStreamEvent::Stdout(line) => stdout.push(line.trim().to_string()),
                ProcessStreamEvent::Exited(code) => exit_code = Some(code),
                ProcessStreamEvent::Stderr(_) => {}
                ProcessStreamEvent::Failed(err) => panic!("unexpected failure: {err}"),
            }
        }
        assert_eq!(stdout, vec!["okure_line_1", "okure_line_2"]);
        assert_eq!(exit_code, Some(0));

        // Test cancellation kills a long-running command quickly.
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let rx_cancel = spawn_shell_command(
            "echo started; sleep 10; echo finished".to_string(),
            dir.path.clone(),
            Arc::clone(&cancel_flag),
        )
        .unwrap();

        let mut saw_failure = false;
        let mut saw_finished = false;
        let start = std::time::Instant::now();
        while let Ok(event) = rx_cancel.recv_blocking() {
            match event {
                ProcessStreamEvent::Stdout(line) if line.trim() == "started" => {
                    cancel_flag.store(true, Ordering::Release);
                }
                ProcessStreamEvent::Stdout(line) if line.trim() == "finished" => {
                    saw_finished = true;
                }
                ProcessStreamEvent::Failed(_) => saw_failure = true,
                _ => {}
            }
        }
        assert!(saw_failure, "expected Failed event on cancel");
        assert!(!saw_finished, "cancelled command should not finish");
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn git_end_to_end_lifecycle() {
        let non_repo = TempDir::new("git_non_repo");
        assert!(!git_status_snapshot(&non_repo.path).is_repo);

        let repo = TempDir::new("git_repo");
        run_git(&repo.path, &["init"]);
        run_git(&repo.path, &["config", "user.email", "test@example.com"]);
        run_git(&repo.path, &["config", "user.name", "Test User"]);

        // Empty commit message rejected.
        assert!(git_commit(&repo.path, "   ").is_err());

        // Create untracked file and inspect status + diff preview.
        let file_path = repo.path.join("hello.txt");
        fs::write(&file_path, "line one\nline two\n").unwrap();

        let snap = git_status_snapshot(&repo.path);
        assert!(snap.is_repo);
        assert!(!snap.branch.is_empty());
        assert_eq!(
            snap.changes,
            vec![GitChangeEntry {
                relative_path: "hello.txt".to_string(),
                staged: None,
                unstaged: Some('?'),
            }]
        );

        let async_snap = git_status_snapshot_channel(repo.path.clone())
            .unwrap()
            .recv_blocking()
            .unwrap();
        assert_eq!(async_snap, snap);

        let untracked_diff = git_diff_file(&repo.path, "hello.txt", false);
        assert!(untracked_diff.contains("new file mode 100644"));
        assert!(untracked_diff.contains("+line one"));
        assert!(untracked_diff.contains("+line two"));

        // Stage, verify staged status & diff, then unstage (unborn HEAD path).
        git_stage_file(&repo.path, "hello.txt").unwrap();
        let staged_snap = git_status_snapshot(&repo.path);
        assert_eq!(staged_snap.changes[0].staged, Some('A'));
        let staged_diff = git_diff_file(&repo.path, "hello.txt", true);
        assert!(staged_diff.contains("+line one"));

        git_unstage_file(&repo.path, "hello.txt").unwrap();
        let unstaged_snap = git_status_snapshot(&repo.path);
        assert_eq!(unstaged_snap.changes[0].unstaged, Some('?'));

        // Stage and commit.
        git_stage_file(&repo.path, "hello.txt").unwrap();
        let commit_out = git_commit(&repo.path, "initial commit").unwrap();
        assert!(commit_out.contains("initial commit"));
        assert!(git_status_snapshot(&repo.path).changes.is_empty());

        // Modify tracked file, diff, stage, unstage (normal HEAD path), discard.
        fs::write(&file_path, "line one\nline modified\n").unwrap();
        let tracked_diff = git_diff_file(&repo.path, "hello.txt", false);
        assert!(tracked_diff.contains("-line two"));
        assert!(tracked_diff.contains("+line modified"));

        git_stage_file(&repo.path, "hello.txt").unwrap();
        assert_eq!(git_status_snapshot(&repo.path).changes[0].staged, Some('M'));
        git_unstage_file(&repo.path, "hello.txt").unwrap();
        assert_eq!(
            git_status_snapshot(&repo.path).changes[0].unstaged,
            Some('M')
        );

        git_discard_file(&repo.path, "hello.txt").unwrap();
        assert_eq!(
            fs::read_to_string(&file_path).unwrap(),
            "line one\nline two\n"
        );
        assert!(git_status_snapshot(&repo.path).changes.is_empty());

        // Discard untracked file removes it safely.
        let temp_file = repo.path.join("scratch.txt");
        fs::write(&temp_file, "temp").unwrap();
        git_discard_file(&repo.path, "scratch.txt").unwrap();
        assert!(!temp_file.exists());
        assert!(git_discard_file(&repo.path, "../escape.txt").is_err());
    }
}
