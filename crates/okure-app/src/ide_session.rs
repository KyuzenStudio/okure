//! Workspace session persistence and debounced OS file watcher using `notify`.

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use serde::{Deserialize, Serialize};

const IGNORED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
];

const DEBOUNCE_WINDOW: Duration = Duration::from_millis(200);
const MAX_DEBOUNCE_WAIT: Duration = Duration::from_secs(1);

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn default_ui_zoom_pct() -> u16 {
    100
}

/// Persisted layout and open-tab state for a workspace session.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkspaceSessionState {
    pub workspace_root: PathBuf,
    pub left_tabs: Vec<PathBuf>,
    pub left_active: usize,
    pub right_tabs: Vec<PathBuf>,
    pub right_active: usize,
    pub split_visible: bool,
    pub sidebar_visible: bool,
    pub inspector_visible: bool,
    pub drawer_open: bool,
    pub auto_save: bool,
    #[serde(default = "default_ui_zoom_pct")]
    pub ui_zoom_pct: u16,
}

impl Default for WorkspaceSessionState {
    fn default() -> Self {
        Self {
            workspace_root: PathBuf::new(),
            left_tabs: Vec::new(),
            left_active: 0,
            right_tabs: Vec::new(),
            right_active: 0,
            split_visible: false,
            sidebar_visible: false,
            inspector_visible: false,
            drawer_open: false,
            auto_save: false,
            ui_zoom_pct: default_ui_zoom_pct(),
        }
    }
}

/// Returns the default platform path for persisting the workspace session JSON.
pub fn default_session_path() -> PathBuf {
    if let Some(xdg) = non_empty_env("XDG_CONFIG_HOME") {
        return PathBuf::from(xdg).join("okure").join("session.json");
    }
    if let Some(home) = non_empty_env("HOME") {
        return PathBuf::from(home)
            .join(".config")
            .join("okure")
            .join("session.json");
    }
    if let Some(appdata) = non_empty_env("APPDATA") {
        return PathBuf::from(appdata).join("okure").join("session.json");
    }
    std::env::temp_dir().join("okure-session.json")
}

fn non_empty_env(name: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(name).filter(|v| !v.is_empty())
}

/// Atomically writes `state` as pretty JSON to `path` via a temp sibling file and rename.
pub fn save_session_to(path: &Path, state: &WorkspaceSessionState) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|err| {
            format!(
                "Failed to create session directory {}: {err}",
                parent.display()
            )
        })?;
    }

    let payload = serde_json::to_vec_pretty(state)
        .map_err(|err| format!("Failed to serialize workspace session: {err}"))?;

    let tmp_path = temp_sibling_path(path);
    let write_result = (|| -> Result<(), std::io::Error> {
        use std::io::Write;
        let mut file = std::fs::File::create(&tmp_path)?;
        file.write_all(&payload)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "Failed to write temporary session file {}: {err}",
            tmp_path.display()
        ));
    }

    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "Failed to replace session file {}: {err}",
            path.display()
        ));
    }

    Ok(())
}

fn temp_sibling_path(path: &Path) -> PathBuf {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("session.json");
    let tmp_name = format!(".{file_name}.{pid}.{seq}.tmp");
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

/// Loads a workspace session from `path`, returning `None` if missing or invalid.
pub fn load_session_from(path: &Path) -> Option<WorkspaceSessionState> {
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Saves `state` to [`default_session_path`].
pub fn save_session(state: &WorkspaceSessionState) -> Result<(), String> {
    save_session_to(&default_session_path(), state)
}

/// Loads a workspace session from [`default_session_path`].
pub fn load_session() -> Option<WorkspaceSessionState> {
    load_session_from(&default_session_path())
}

/// Returns `true` if `path` (relative to `root`) lies inside a noisy ignored directory.
pub fn should_ignore_watched_path(path: &Path, root: &Path) -> bool {
    let relative = path.strip_prefix(root).unwrap_or(path);
    relative.components().any(|component| match component {
        Component::Normal(name) => name.to_str().is_some_and(|s| IGNORED_DIRS.contains(&s)),
        _ => false,
    })
}

fn is_ignored_for_roots(path: &Path, root: &Path, canonical_root: Option<&Path>) -> bool {
    if let Ok(rel) = path.strip_prefix(root) {
        return should_ignore_watched_path(rel, Path::new(""));
    }
    if let Some(canon) = canonical_root
        && let Ok(rel) = path.strip_prefix(canon)
    {
        return should_ignore_watched_path(rel, Path::new(""));
    }
    should_ignore_watched_path(path, root)
}

/// Recursive OS file watcher that filters ignored directories and debounces bursts into batches.
pub struct WorkspaceFileWatcher {
    watcher: Option<RecommendedWatcher>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl WorkspaceFileWatcher {
    /// Starts watching `root` recursively and returns the watcher guard and debounced batch channel.
    pub fn watch(root: PathBuf) -> Result<(Self, async_channel::Receiver<Vec<PathBuf>>), String> {
        let (raw_tx, raw_rx) = mpsc::channel::<Vec<PathBuf>>();
        let (out_tx, out_rx) = async_channel::unbounded::<Vec<PathBuf>>();

        let filter_root = root.clone();
        let canonical_root = std::fs::canonicalize(&root).ok();

        let mut watcher = notify::recommended_watcher(move |res: Result<Event, notify::Error>| {
            let Ok(event) = res else {
                return;
            };
            if matches!(event.kind, EventKind::Access(_)) {
                return;
            }
            let filtered: Vec<PathBuf> = event
                .paths
                .into_iter()
                .filter(|p| !is_ignored_for_roots(p, &filter_root, canonical_root.as_deref()))
                .collect();
            if !filtered.is_empty() {
                let _ = raw_tx.send(filtered);
            }
        })
        .map_err(|err| format!("Failed to initialize file watcher: {err}"))?;

        watcher
            .watch(&root, RecursiveMode::Recursive)
            .map_err(|err| format!("Failed to watch workspace {}: {err}", root.display()))?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let worker = thread::Builder::new()
            .name("okure-file-watcher".to_string())
            .spawn(move || run_debounce_loop(raw_rx, out_tx, stop_flag))
            .map_err(|err| format!("Failed to spawn file watcher thread: {err}"))?;

        Ok((
            Self {
                watcher: Some(watcher),
                stop,
                worker: Some(worker),
            },
            out_rx,
        ))
    }
}

impl Drop for WorkspaceFileWatcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        // Drop the notify watcher first so raw_tx disconnects and wakes the debounce loop immediately.
        self.watcher.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn run_debounce_loop(
    raw_rx: mpsc::Receiver<Vec<PathBuf>>,
    out_tx: async_channel::Sender<Vec<PathBuf>>,
    stop: Arc<AtomicBool>,
) {
    let mut pending = BTreeSet::<PathBuf>::new();
    let mut first_event_at: Option<Instant> = None;
    let mut deadline: Option<Instant> = None;

    loop {
        if stop.load(Ordering::Acquire) {
            break;
        }

        if pending.is_empty() {
            match raw_rx.recv_timeout(DEBOUNCE_WINDOW) {
                Ok(paths) => {
                    let now = Instant::now();
                    pending.extend(paths);
                    first_event_at = Some(now);
                    deadline = Some(now + DEBOUNCE_WINDOW);
                }
                Err(RecvTimeoutError::Timeout) => {
                    if out_tx.is_closed() {
                        break;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
            continue;
        }

        let Some(target) = deadline else {
            continue;
        };
        let now = Instant::now();
        let remaining = target.saturating_duration_since(now);
        if remaining.is_zero() {
            let batch: Vec<PathBuf> = std::mem::take(&mut pending).into_iter().collect();
            first_event_at = None;
            deadline = None;
            if out_tx.send_blocking(batch).is_err() {
                break;
            }
            continue;
        }

        match raw_rx.recv_timeout(remaining) {
            Ok(paths) => {
                let event_time = Instant::now();
                pending.extend(paths);
                let max_deadline = first_event_at
                    .map(|start| start + MAX_DEBOUNCE_WAIT)
                    .unwrap_or(event_time + DEBOUNCE_WINDOW);
                deadline = Some((event_time + DEBOUNCE_WINDOW).min(max_deadline));
            }
            Err(RecvTimeoutError::Timeout) => {
                // Next iteration sees remaining == 0 and flushes.
            }
            Err(RecvTimeoutError::Disconnected) => {
                if !stop.load(Ordering::Acquire) && !pending.is_empty() {
                    let batch: Vec<PathBuf> = std::mem::take(&mut pending).into_iter().collect();
                    let _ = out_tx.send_blocking(batch);
                }
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("okure-{prefix}-{}-{seq}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn session_save_and_load_round_trip() {
        let dir = TempDir::new("session-rt");
        let path = dir.path.join("nested").join("config").join("session.json");

        let state = WorkspaceSessionState {
            workspace_root: PathBuf::from("/workspace/demo"),
            left_tabs: vec![PathBuf::from("src/main.rs"), PathBuf::from("README.md")],
            left_active: 1,
            right_tabs: vec![PathBuf::from("notes.md")],
            right_active: 0,
            split_visible: true,
            sidebar_visible: false,
            inspector_visible: true,
            drawer_open: true,
            auto_save: true,
            ui_zoom_pct: 120,
        };

        save_session_to(&path, &state).unwrap();
        assert!(path.exists());

        let loaded = load_session_from(&path).unwrap();
        assert_eq!(loaded, state);

        // Overwriting atomically should preserve valid JSON and leave no temp siblings.
        let mut updated = state;
        updated.left_active = 0;
        updated.auto_save = false;
        save_session_to(&path, &updated).unwrap();
        assert_eq!(load_session_from(&path).unwrap(), updated);

        let entries: Vec<_> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert_eq!(entries.len(), 1);
    }

    #[test]
    fn load_session_returns_none_for_missing_or_corrupt_file() {
        let dir = TempDir::new("session-invalid");
        let missing = dir.path.join("missing.json");
        assert!(load_session_from(&missing).is_none());

        let corrupt = dir.path.join("corrupt.json");
        std::fs::write(&corrupt, "{ not valid json").unwrap();
        assert!(load_session_from(&corrupt).is_none());
    }

    #[test]
    fn load_session_defaults_ui_zoom_pct_for_legacy_json() {
        let dir = TempDir::new("session-legacy-zoom");
        let path = dir.path.join("session.json");
        let legacy = r#"{
  "workspace_root": "/workspace/demo",
  "left_tabs": [],
  "left_active": 0,
  "right_tabs": [],
  "right_active": 0,
  "split_visible": false,
  "sidebar_visible": false,
  "inspector_visible": false,
  "drawer_open": false,
  "auto_save": false
}"#;
        std::fs::write(&path, legacy).unwrap();
        let loaded = load_session_from(&path).unwrap();
        assert_eq!(loaded.ui_zoom_pct, 100);
    }

    #[test]
    fn should_ignore_watched_path_filters_noisy_dirs_only() {
        let root = Path::new("/repo/target/my-app");

        // Regular source files (even when an ancestor above root is named "target") are kept.
        assert!(!should_ignore_watched_path(&root.join("src/main.rs"), root));
        assert!(!should_ignore_watched_path(
            &root.join("crates/app/src/lib.rs"),
            root
        ));
        assert!(!should_ignore_watched_path(&root.join("gitignore"), root));

        for ignored in IGNORED_DIRS {
            assert!(
                should_ignore_watched_path(&root.join(ignored), root),
                "expected {ignored} dir itself to be ignored"
            );
            assert!(
                should_ignore_watched_path(&root.join(ignored).join("nested/file.txt"), root),
                "expected file under {ignored} to be ignored"
            );
            assert!(
                should_ignore_watched_path(
                    &root.join("packages/sub").join(ignored).join("artifact"),
                    root
                ),
                "expected nested {ignored} dir to be ignored"
            );
        }
    }

    #[test]
    fn watcher_detects_new_file_and_ignores_git_and_target() {
        let dir = TempDir::new("watcher-live");
        let git_dir = dir.path.join(".git");
        let target_dir = dir.path.join("target");
        std::fs::create_dir_all(&git_dir).unwrap();
        std::fs::create_dir_all(&target_dir).unwrap();

        let (_watcher, rx) = WorkspaceFileWatcher::watch(dir.path.clone()).unwrap();

        // Give the OS backend a brief moment to settle watches.
        thread::sleep(Duration::from_millis(100));

        let ignored_git_file = git_dir.join("ignored.txt");
        let ignored_target_file = target_dir.join("ignored.rlib");
        std::fs::write(&ignored_git_file, "git internal").unwrap();
        std::fs::write(&ignored_target_file, "build artifact").unwrap();

        let visible_file = dir.path.join("hello.rs");
        std::fs::write(&visible_file, "fn main() {}\n").unwrap();

        let mut seen = Vec::new();
        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_deadline {
            match rx.try_recv() {
                Ok(batch) => {
                    seen.extend(batch);
                    if seen.iter().any(|p| p.ends_with("hello.rs")) {
                        break;
                    }
                }
                Err(async_channel::TryRecvError::Empty) => {
                    thread::sleep(Duration::from_millis(25));
                }
                Err(async_channel::TryRecvError::Closed) => break,
            }
        }

        // Briefly drain any trailing debounced events to confirm ignored files never arrive.
        let drain_deadline = Instant::now() + Duration::from_millis(350);
        while Instant::now() < drain_deadline {
            match rx.try_recv() {
                Ok(extra) => seen.extend(extra),
                Err(async_channel::TryRecvError::Empty) => {
                    thread::sleep(Duration::from_millis(25));
                }
                Err(async_channel::TryRecvError::Closed) => break,
            }
        }

        assert!(
            seen.iter().any(|p| p.ends_with("hello.rs")),
            "expected hello.rs in watched events, got: {seen:?}"
        );
        assert!(
            !seen
                .iter()
                .any(|p| should_ignore_watched_path(p, &dir.path)),
            "expected ignored paths to be filtered out, got: {seen:?}"
        );
    }
}
