//! Cross-platform auto-discovery of local Jupyter kernelspecs, Python virtual environments
//! (`venv`, `.venv`, `uv`, `conda`), R (`IRkernel`/`ark`), Julia (`IJulia`), and Rust (`evcxr_jupyter`).

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use jupyter_protocol::JupyterKernelspec;
use okure_core::kernel::{InterruptMode, KernelLanguage, KernelSpecInfo, KernelTransport};
use serde_json::{Map, Value};

/// A Python virtual environment detected inside a project/workspace directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalPythonEnv {
    pub env_dir: PathBuf,
    pub python_exe: PathBuf,
    pub kind: String,
    pub label: String,
    pub has_ipykernel: bool,
}

/// Configurable search directories for local kernel discovery.
///
/// Using custom search directories keeps discovery pure and deterministic in unit tests.
#[derive(Debug, Clone, Default)]
pub struct DiscoveryOptions {
    /// Jupyter data directories containing `kernels/<name>/kernel.json`.
    pub jupyter_data_dirs: Vec<PathBuf>,
    /// Project / workspace directories scanned for local `.venv`, `venv`, `.env`, `env`.
    pub project_dirs: Vec<PathBuf>,
    /// Conda root directories (scanned for root env and `<root>/envs/*`).
    pub conda_roots: Vec<PathBuf>,
    /// `uv` Python/venv root directories.
    pub uv_roots: Vec<PathBuf>,
    /// Executable search directories (analogous to `PATH`) for `ark`, `R`, `julia`, `evcxr_jupyter`.
    pub path_dirs: Vec<PathBuf>,
    /// R library directories checked for `IRkernel`.
    pub r_lib_dirs: Vec<PathBuf>,
    /// Julia depot directories checked for `packages/IJulia/*/src/kernel.jl`.
    pub julia_depot_dirs: Vec<PathBuf>,
}

impl DiscoveryOptions {
    /// Builds cross-platform default discovery options from environment variables and standard paths.
    pub fn system_default(workspace_dir: Option<PathBuf>) -> Self {
        let mut project_dirs = Vec::new();
        if let Some(ws) = workspace_dir {
            project_dirs.push(ws);
        } else if let Ok(cwd) = env::current_dir() {
            project_dirs.push(cwd);
        }
        if let Ok(active_venv) = env::var("VIRTUAL_ENV") {
            let p = PathBuf::from(active_venv);
            if !project_dirs.contains(&p) {
                project_dirs.push(p);
            }
        }

        let mut path_dirs = env::var_os("PATH")
            .map(|p| env::split_paths(&p).collect::<Vec<_>>())
            .unwrap_or_default();
        if let Some(home) = home_directory() {
            let cargo_bin = home.join(".cargo").join("bin");
            if !path_dirs.contains(&cargo_bin) {
                path_dirs.push(cargo_bin);
            }
        }

        Self {
            jupyter_data_dirs: default_jupyter_data_dirs(),
            project_dirs,
            conda_roots: default_conda_roots(),
            uv_roots: default_uv_roots(),
            path_dirs,
            r_lib_dirs: default_r_lib_dirs(),
            julia_depot_dirs: default_julia_depot_dirs(),
        }
    }
}

/// Splits a `JUPYTER_PATH` environment variable value into individual directories using
/// the platform path separator (`:` on Unix, `;` on Windows).
pub fn parse_jupyter_path_env(value: &str) -> Vec<PathBuf> {
    env::split_paths(value)
        .filter(|p| !p.as_os_str().is_empty())
        .collect()
}

/// Returns cross-platform Jupyter data directories in priority order:
/// `JUPYTER_PATH`, active virtualenv/conda `share/jupyter`, `jupyter_zmq_client::dirs`,
/// and standard Linux/macOS/Windows user & system directories.
pub fn default_jupyter_data_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();

    if let Ok(jupyter_path) = env::var("JUPYTER_PATH") {
        dirs.extend(parse_jupyter_path_env(&jupyter_path));
    }

    for env_var in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Ok(prefix) = env::var(env_var) {
            let base = PathBuf::from(prefix);
            dirs.push(base.join("share").join("jupyter"));
        }
    }

    // Include directories reported by jupyter-zmq-client.
    dirs.extend(jupyter_zmq_client::dirs::data_dirs());

    // Explicit platform-standard fallback directories (Linux, macOS, Windows).
    if let Some(home) = home_directory() {
        #[cfg(target_os = "macos")]
        dirs.push(home.join("Library").join("Jupyter"));

        #[cfg(not(target_os = "windows"))]
        dirs.push(home.join(".local").join("share").join("jupyter"));
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = env::var("APPDATA") {
            dirs.push(PathBuf::from(appdata).join("jupyter"));
        }
        if let Ok(program_data) = env::var("PROGRAMDATA") {
            dirs.push(PathBuf::from(program_data).join("jupyter"));
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        dirs.push(PathBuf::from("/usr/local/share/jupyter"));
        dirs.push(PathBuf::from("/usr/share/jupyter"));
    }

    dedup_paths(dirs)
}

/// Discovers all local kernels using system defaults plus an optional workspace root.
pub fn discover_local_kernels(workspace_dir: Option<&Path>) -> Vec<KernelSpecInfo> {
    let options = DiscoveryOptions::system_default(workspace_dir.map(Path::to_path_buf));
    discover_kernels_with_options(&options)
}

/// Async discovery that also queries `jupyter --paths --json` (when available)
/// and runs filesystem discovery on a blocking thread pool.
pub async fn discover_local_kernels_async(workspace_dir: Option<PathBuf>) -> Vec<KernelSpecInfo> {
    let extra_jupyter_dirs = jupyter_zmq_client::dirs::data_dirs_with_jupyter_paths().await;
    tokio::task::spawn_blocking(move || {
        let mut options = DiscoveryOptions::system_default(workspace_dir);
        options.jupyter_data_dirs.extend(extra_jupyter_dirs);
        options.jupyter_data_dirs = dedup_paths(options.jupyter_data_dirs);
        discover_kernels_with_options(&options)
    })
    .await
    .unwrap_or_default()
}

/// Pure, testable discovery entry point accepting explicit [`DiscoveryOptions`].
pub fn discover_kernels_with_options(options: &DiscoveryOptions) -> Vec<KernelSpecInfo> {
    let mut specs = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut seen_executables: HashSet<PathBuf> = HashSet::new();

    // 1. Python virtual environments (`venv`, `.venv`, `uv`, `conda`) with `ipykernel` first
    // so workspace-local `.venv` interpreters take precedence over global kernelspecs.
    for spec in discover_python_venvs(
        &options.project_dirs,
        &options.conda_roots,
        &options.uv_roots,
    ) {
        if let Some(exe) = primary_executable(&spec)
            && !seen_executables.insert(exe)
        {
            continue;
        }
        if seen_ids.insert(spec.id.clone()) {
            specs.push(spec);
        }
    }

    // 2. Standard Jupyter kernelspecs (`<dir>/kernels/<name>/kernel.json`).
    for spec in discover_kernelspecs_in_dirs(&options.jupyter_data_dirs) {
        if let Some(exe) = primary_executable(&spec)
            && !seen_executables.insert(exe)
        {
            continue;
        }
        if seen_ids.insert(spec.id.clone()) {
            specs.push(spec);
        }
    }

    // 3. Polyglot runtimes: R (ark / IRkernel), Julia (IJulia), Rust (evcxr_jupyter).
    for spec in discover_polyglot_runtimes(
        &options.path_dirs,
        &options.r_lib_dirs,
        &options.julia_depot_dirs,
    ) {
        if let Some(exe) = primary_executable(&spec)
            && !seen_executables.insert(exe)
        {
            continue;
        }
        if seen_ids.insert(spec.id.clone()) {
            specs.push(spec);
        }
    }

    specs.sort_by(|a, b| {
        locality_sort_rank(a, &options.project_dirs)
            .cmp(&locality_sort_rank(b, &options.project_dirs))
            .then_with(|| language_sort_rank(a.language).cmp(&language_sort_rank(b.language)))
            .then_with(|| {
                a.display_name
                    .to_lowercase()
                    .cmp(&b.display_name.to_lowercase())
            })
            .then_with(|| a.id.cmp(&b.id))
    });

    specs
}

/// Scans `data_dirs` for Jupyter kernelspecs at `<dir>/kernels/<name>/kernel.json`
/// (or `<dir>/<name>/kernel.json` if `<dir>` is already a `kernels` directory).
pub fn discover_kernelspecs_in_dirs(data_dirs: &[PathBuf]) -> Vec<KernelSpecInfo> {
    let mut results = Vec::new();
    let mut seen_names: HashSet<String> = HashSet::new();

    for dir in data_dirs {
        let kernels_root = if dir.file_name().is_some_and(|n| n == "kernels") {
            dir.clone()
        } else {
            dir.join("kernels")
        };

        let Ok(entries) = fs::read_dir(&kernels_root) else {
            continue;
        };

        let mut subdirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        subdirs.sort();

        for kernel_dir in subdirs {
            let Some(kernel_name) = kernel_dir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let kernel_json = kernel_dir.join("kernel.json");
            if !kernel_json.is_file() {
                continue;
            }
            if !seen_names.insert(kernel_name.to_string()) {
                continue;
            }
            if let Some(info) = parse_kernelspec_file(kernel_name, &kernel_dir, &kernel_json) {
                results.push(info);
            }
        }
    }

    results
}

/// Parses a single `kernel.json` file into a [`KernelSpecInfo`].
pub fn parse_kernelspec_file(
    kernel_name: &str,
    resource_dir: &Path,
    kernel_json_path: &Path,
) -> Option<KernelSpecInfo> {
    let raw = fs::read_to_string(kernel_json_path).ok()?;
    let spec: JupyterKernelspec = serde_json::from_str(&raw).ok()?;
    if spec.argv.is_empty() {
        return None;
    }

    let mut language = KernelLanguage::from_spec_str(&spec.language);
    if language == KernelLanguage::Unknown {
        language = infer_language_from_hints(kernel_name, &spec.argv);
    }

    let interrupt_mode = match spec.interrupt_mode.as_deref() {
        Some(mode) if mode.eq_ignore_ascii_case("signal") => InterruptMode::Signal,
        _ => InterruptMode::Message,
    };

    let mut env_map = Map::new();
    if let Some(env_vars) = spec.env {
        for (k, v) in env_vars {
            env_map.insert(k, Value::String(v));
        }
    }

    let environment_hint = infer_environment_hint(resource_dir, &spec.argv);

    Some(KernelSpecInfo {
        id: format!("kernelspec:{kernel_name}"),
        name: kernel_name.to_string(),
        display_name: spec.display_name,
        language,
        transport: KernelTransport::LocalZmq,
        argv: spec.argv,
        env: env_map,
        interrupt_mode,
        resource_dir: Some(resource_dir.to_path_buf()),
        environment_hint,
    })
}

/// Discovers all Python virtual environments inside `project_dirs`
/// (`<project>/.venv`, `venv`, `.env`, `env`, or `<project>` itself if it is a venv),
/// including environments that do not yet have `ipykernel` installed.
pub fn discover_workspace_python_envs(project_dirs: &[PathBuf]) -> Vec<LocalPythonEnv> {
    let mut candidate_envs = Vec::new();
    for project_dir in project_dirs {
        candidate_envs.push(project_dir.clone());
        for subdir in [".venv", "venv", ".env", "env"] {
            let p = project_dir.join(subdir);
            if p.is_dir() {
                candidate_envs.push(p);
            }
        }
    }

    let mut seen_env_roots: HashSet<PathBuf> = HashSet::new();
    let mut envs = Vec::new();

    for env_dir in candidate_envs {
        let canonical = fs::canonicalize(&env_dir).unwrap_or_else(|_| env_dir.clone());
        if !seen_env_roots.insert(canonical) {
            continue;
        }

        let Some(python_exe) = find_python_executable(&env_dir) else {
            continue;
        };

        let kind = detect_python_env_kind(&env_dir).to_string();
        let label = env_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("python")
            .to_string();
        let has_ipykernel = env_has_ipykernel(&env_dir);

        envs.push(LocalPythonEnv {
            env_dir,
            python_exe,
            kind,
            label,
            has_ipykernel,
        });
    }

    envs
}

/// Discovers Python virtual environments (`venv`, `.venv`, `uv`, `conda`) that have `ipykernel` installed.
pub fn discover_python_venvs(
    project_dirs: &[PathBuf],
    conda_roots: &[PathBuf],
    uv_roots: &[PathBuf],
) -> Vec<KernelSpecInfo> {
    let mut candidate_envs: Vec<(PathBuf, Option<&'static str>)> = Vec::new();

    for project_dir in project_dirs {
        // The directory itself might already be a venv (e.g. $VIRTUAL_ENV).
        candidate_envs.push((project_dir.clone(), None));
        for subdir in [".venv", "venv", ".env", "env"] {
            let p = project_dir.join(subdir);
            if p.is_dir() {
                candidate_envs.push((p, None));
            }
        }
    }

    for conda_root in conda_roots {
        if conda_root.is_dir() {
            candidate_envs.push((conda_root.clone(), Some("conda")));
            let envs_dir = conda_root.join("envs");
            if let Ok(entries) = fs::read_dir(&envs_dir) {
                let mut env_paths: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                env_paths.sort();
                for env_path in env_paths {
                    candidate_envs.push((env_path, Some("conda")));
                }
            }
        }
    }

    for uv_root in uv_roots {
        if uv_root.is_dir() {
            candidate_envs.push((uv_root.clone(), Some("uv")));
            if let Ok(entries) = fs::read_dir(uv_root) {
                let mut env_paths: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                env_paths.sort();
                for env_path in env_paths {
                    candidate_envs.push((env_path, Some("uv")));
                }
            }
        }
    }

    let mut seen_env_roots: HashSet<PathBuf> = HashSet::new();
    let mut results = Vec::new();

    for (env_dir, forced_kind) in candidate_envs {
        let canonical = fs::canonicalize(&env_dir).unwrap_or_else(|_| env_dir.clone());
        if !seen_env_roots.insert(canonical) {
            continue;
        }

        let Some(python_exe) = find_python_executable(&env_dir) else {
            continue;
        };

        if !env_has_ipykernel(&env_dir) {
            continue;
        }

        let kind = forced_kind.unwrap_or_else(|| detect_python_env_kind(&env_dir));
        let env_label = env_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("python");

        let display_name = format!("Python 3 ({kind}: {env_label})");
        let name = format!("python3-{env_label}");
        let environment_hint = Some(format!("{kind}: {env_label}"));
        let id = format!("python:{kind}:{}", sanitize_id(&env_dir.to_string_lossy()));
        let mut env = Map::new();
        env.insert(
            "VIRTUAL_ENV".to_string(),
            Value::String(env_dir.to_string_lossy().into_owned()),
        );

        results.push(KernelSpecInfo {
            id,
            name,
            display_name,
            language: KernelLanguage::Python,
            transport: KernelTransport::LocalZmq,
            argv: vec![
                python_exe.to_string_lossy().into_owned(),
                "-m".to_string(),
                "ipykernel_launcher".to_string(),
                "-f".to_string(),
                "{connection_file}".to_string(),
            ],
            env,
            interrupt_mode: InterruptMode::Message,
            resource_dir: Some(env_dir),
            environment_hint,
        });
    }

    results
}

/// Discovers polyglot runtimes installed outside standard Jupyter kernelspec directories:
/// - R: `ark` (Positron R Jupyter kernel) or `R` / `Rscript` with `IRkernel`
/// - Julia: `julia` with `IJulia` package in Julia depot
/// - Rust: `evcxr_jupyter`
pub fn discover_polyglot_runtimes(
    path_dirs: &[PathBuf],
    r_lib_dirs: &[PathBuf],
    julia_depot_dirs: &[PathBuf],
) -> Vec<KernelSpecInfo> {
    let mut results = Vec::new();

    // R: ark (preferred modern R kernel)
    if let Some(ark_exe) = find_binary_in_dirs(path_dirs, &["ark", "ark.exe"]) {
        results.push(KernelSpecInfo {
            id: "runtime:r:ark".to_string(),
            name: "ark".to_string(),
            display_name: "R (Ark)".to_string(),
            language: KernelLanguage::R,
            transport: KernelTransport::LocalZmq,
            argv: vec![
                ark_exe.to_string_lossy().into_owned(),
                "--connection_file".to_string(),
                "{connection_file}".to_string(),
            ],
            env: Map::new(),
            interrupt_mode: InterruptMode::Message,
            resource_dir: ark_exe.parent().map(Path::to_path_buf),
            environment_hint: Some("ark".to_string()),
        });
    }

    // R: IRkernel via R binary when IRkernel package is present in R library dirs
    if let Some(r_exe) = find_binary_in_dirs(path_dirs, &["R", "R.exe"])
        && has_r_package(r_lib_dirs, "IRkernel")
    {
        results.push(KernelSpecInfo {
            id: "runtime:r:irkernel".to_string(),
            name: "ir".to_string(),
            display_name: "R (IRkernel)".to_string(),
            language: KernelLanguage::R,
            transport: KernelTransport::LocalZmq,
            argv: vec![
                r_exe.to_string_lossy().into_owned(),
                "--slave".to_string(),
                "-e".to_string(),
                "IRkernel::main()".to_string(),
                "--args".to_string(),
                "{connection_file}".to_string(),
            ],
            env: Map::new(),
            interrupt_mode: InterruptMode::Signal,
            resource_dir: r_exe.parent().map(Path::to_path_buf),
            environment_hint: Some("IRkernel".to_string()),
        });
    }

    // Julia: IJulia
    if let Some(julia_exe) = find_binary_in_dirs(path_dirs, &["julia", "julia.exe"])
        && let Some(kernel_jl) = find_ijulia_kernel_jl(julia_depot_dirs)
    {
        results.push(KernelSpecInfo {
            id: "runtime:julia:ijulia".to_string(),
            name: "julia".to_string(),
            display_name: "Julia (IJulia)".to_string(),
            language: KernelLanguage::Julia,
            transport: KernelTransport::LocalZmq,
            argv: vec![
                julia_exe.to_string_lossy().into_owned(),
                "-i".to_string(),
                "--color=yes".to_string(),
                "--project=@.".to_string(),
                kernel_jl.to_string_lossy().into_owned(),
                "{connection_file}".to_string(),
            ],
            env: Map::new(),
            interrupt_mode: InterruptMode::Signal,
            resource_dir: kernel_jl.parent().map(Path::to_path_buf),
            environment_hint: Some("IJulia".to_string()),
        });
    }

    // Rust: evcxr_jupyter
    if let Some(evcxr_exe) = find_binary_in_dirs(path_dirs, &["evcxr_jupyter", "evcxr_jupyter.exe"])
    {
        results.push(KernelSpecInfo {
            id: "runtime:rust:evcxr".to_string(),
            name: "rust".to_string(),
            display_name: "Rust (evcxr)".to_string(),
            language: KernelLanguage::Rust,
            transport: KernelTransport::LocalZmq,
            argv: vec![
                evcxr_exe.to_string_lossy().into_owned(),
                "--control_file".to_string(),
                "{connection_file}".to_string(),
            ],
            env: Map::new(),
            interrupt_mode: InterruptMode::Message,
            resource_dir: evcxr_exe.parent().map(Path::to_path_buf),
            environment_hint: Some("evcxr_jupyter".to_string()),
        });
    }

    results
}

/// Checks whether a Python environment directory has `ipykernel` installed.
pub fn env_has_ipykernel(env_dir: &Path) -> bool {
    let has_in_site_packages = |site_packages: &Path| {
        site_packages.join("ipykernel").is_dir()
            || site_packages.join("ipykernel_launcher.py").is_file()
    };

    // Windows layout: <env>/Lib/site-packages/ipykernel
    if has_in_site_packages(&env_dir.join("Lib").join("site-packages")) {
        return true;
    }

    // Unix layout: <env>/lib/python3.x/site-packages/ipykernel or lib64/...
    for lib_dir_name in ["lib", "lib64"] {
        let lib_dir = env_dir.join(lib_dir_name);
        if let Ok(entries) = fs::read_dir(&lib_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                if name.to_string_lossy().starts_with("python")
                    && has_in_site_packages(&entry.path().join("site-packages"))
                {
                    return true;
                }
            }
        }
    }

    // Also accept envs that ship a Jupyter kernelspec under <env>/share/jupyter/kernels/.
    let kernels_dir = env_dir.join("share").join("jupyter").join("kernels");
    if let Ok(entries) = fs::read_dir(&kernels_dir) {
        for entry in entries.flatten() {
            if entry.path().join("kernel.json").is_file() {
                return true;
            }
        }
    }

    false
}

fn find_python_executable(env_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        env_dir.join("bin").join("python3"),
        env_dir.join("bin").join("python"),
        env_dir.join("Scripts").join("python.exe"),
        env_dir.join("python.exe"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn detect_python_env_kind(env_dir: &Path) -> &'static str {
    if env_dir.join("conda-meta").is_dir() {
        return "conda";
    }
    let pyvenv = env_dir.join("pyvenv.cfg");
    if let Ok(contents) = fs::read_to_string(&pyvenv)
        && contents
            .lines()
            .any(|line| line.trim_start().starts_with("uv =") || line.contains("uv "))
    {
        return "uv";
    }
    "venv"
}

fn find_binary_in_dirs(dirs: &[PathBuf], names: &[&str]) -> Option<PathBuf> {
    for dir in dirs {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn has_r_package(r_lib_dirs: &[PathBuf], package_name: &str) -> bool {
    r_lib_dirs.iter().any(|dir| dir.join(package_name).is_dir())
}

fn find_ijulia_kernel_jl(julia_depot_dirs: &[PathBuf]) -> Option<PathBuf> {
    for depot in julia_depot_dirs {
        let ijulia_dir = depot.join("packages").join("IJulia");
        let Ok(entries) = fs::read_dir(&ijulia_dir) else {
            continue;
        };
        let mut slugs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        slugs.sort();
        for slug in slugs {
            let kernel_jl = slug.join("src").join("kernel.jl");
            if kernel_jl.is_file() {
                return Some(kernel_jl);
            }
        }
    }
    None
}

fn infer_language_from_hints(kernel_name: &str, argv: &[String]) -> KernelLanguage {
    let lower_name = kernel_name.to_ascii_lowercase();
    if lower_name.starts_with("python") || lower_name.contains("ipykernel") {
        return KernelLanguage::Python;
    }
    if lower_name == "ir" || lower_name == "ark" || lower_name.starts_with("irkernel") {
        return KernelLanguage::R;
    }
    if lower_name.starts_with("julia") || lower_name.contains("ijulia") {
        return KernelLanguage::Julia;
    }
    if lower_name.starts_with("rust") || lower_name.contains("evcxr") {
        return KernelLanguage::Rust;
    }

    if let Some(first) = argv.first() {
        let lower_exe = first.to_ascii_lowercase();
        if lower_exe.contains("python") {
            return KernelLanguage::Python;
        }
        if lower_exe.contains("evcxr") {
            return KernelLanguage::Rust;
        }
        if lower_exe.contains("julia") {
            return KernelLanguage::Julia;
        }
        if lower_exe.ends_with("/r") || lower_exe.ends_with("\\r.exe") || lower_exe.contains("ark")
        {
            return KernelLanguage::R;
        }
    }

    KernelLanguage::Unknown
}

fn infer_environment_hint(resource_dir: &Path, argv: &[String]) -> Option<String> {
    let joined = argv.join(" ");
    if joined.contains("conda") || joined.contains("mamba") {
        return Some("conda".to_string());
    }
    if joined.contains(".venv") || joined.contains("/venv/") || joined.contains("\\venv\\") {
        return Some("venv".to_string());
    }
    resource_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .map(ToString::to_string)
}

fn primary_executable(spec: &KernelSpecInfo) -> Option<PathBuf> {
    let first = spec.argv.first()?;
    Some(normalize_exe_path(Path::new(first)))
}

/// Normalizes an executable path by canonicalizing only its parent directory so `.venv/bin/python3`
/// symlinks to the base Python interpreter are NOT collapsed into `/usr/bin/python3`.
fn normalize_exe_path(path: &Path) -> PathBuf {
    match (path.parent(), path.file_name()) {
        (Some(parent), Some(file_name)) if !parent.as_os_str().is_empty() => {
            let norm_parent = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
            norm_parent.join(file_name)
        }
        _ => path.to_path_buf(),
    }
}

fn is_path_in_project_dirs(path: &Path, project_dirs: &[PathBuf]) -> bool {
    let norm_path = if path.is_dir() {
        fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    } else {
        normalize_exe_path(path)
    };
    project_dirs.iter().any(|project_dir| {
        let canonical_dir = fs::canonicalize(project_dir).unwrap_or_else(|_| project_dir.clone());
        path.starts_with(project_dir)
            || norm_path.starts_with(project_dir)
            || path.starts_with(&canonical_dir)
            || norm_path.starts_with(&canonical_dir)
    })
}

fn locality_sort_rank(spec: &KernelSpecInfo, project_dirs: &[PathBuf]) -> u8 {
    let in_project = spec
        .resource_dir
        .as_deref()
        .is_some_and(|dir| is_path_in_project_dirs(dir, project_dirs))
        || spec
            .argv
            .first()
            .is_some_and(|exe| is_path_in_project_dirs(Path::new(exe), project_dirs));

    if in_project {
        0
    } else if spec.id.starts_with("python:") {
        1
    } else {
        2
    }
}

fn language_sort_rank(lang: KernelLanguage) -> u8 {
    match lang {
        KernelLanguage::Python => 0,
        KernelLanguage::R => 1,
        KernelLanguage::Julia => 2,
        KernelLanguage::Rust => 3,
        KernelLanguage::Unknown => 4,
    }
}

fn sanitize_id(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn dedup_paths(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        if seen.insert(p.clone()) {
            out.push(p);
        }
    }
    out
}

fn home_directory() -> Option<PathBuf> {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn default_conda_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(prefix) = env::var("CONDA_PREFIX") {
        roots.push(PathBuf::from(prefix));
    }
    if let Ok(conda_exe) = env::var("CONDA_EXE") {
        let p = PathBuf::from(conda_exe);
        if let Some(root) = p.parent().and_then(Path::parent) {
            roots.push(root.to_path_buf());
        }
    }
    if let Some(home) = home_directory() {
        for name in [
            "miniconda3",
            "anaconda3",
            "miniforge3",
            "mambaforge",
            ".conda",
        ] {
            let dir = home.join(name);
            if dir.is_dir() {
                roots.push(dir);
            }
        }
    }
    dedup_paths(roots)
}

fn default_uv_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(home) = home_directory() {
        let uv_python = home.join(".local").join("share").join("uv").join("python");
        if uv_python.is_dir() {
            roots.push(uv_python);
        }
    }
    #[cfg(target_os = "windows")]
    if let Ok(appdata) = env::var("APPDATA") {
        let uv_python = PathBuf::from(appdata).join("uv").join("python");
        if uv_python.is_dir() {
            roots.push(uv_python);
        }
    }
    dedup_paths(roots)
}

fn default_r_lib_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for var in ["R_LIBS_USER", "R_LIBS", "R_LIBS_SITE"] {
        if let Ok(val) = env::var(var) {
            dirs.extend(env::split_paths(&val));
        }
    }
    if let Some(home) = home_directory() {
        let r_home = home.join("R");
        if let Ok(entries) = fs::read_dir(&r_home) {
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    dirs.push(entry.path());
                }
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        dirs.push(PathBuf::from("/usr/local/lib/R/site-library"));
        dirs.push(PathBuf::from("/usr/lib/R/site-library"));
        dirs.push(PathBuf::from("/usr/lib/R/library"));
    }
    dedup_paths(dirs)
}

fn default_julia_depot_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(depot) = env::var("JULIA_DEPOT_PATH") {
        dirs.extend(env::split_paths(&depot));
    }
    if let Some(home) = home_directory() {
        dirs.push(home.join(".julia"));
    }
    dedup_paths(dirs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!("okure_kernels_disc_{tag}_{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn discovers_kernelspecs_from_custom_dirs_with_priority() {
        let root = temp_test_dir("specs");
        let high = root.join("high");
        let low = root.join("low");

        let py_high = high.join("kernels").join("python3");
        fs::create_dir_all(&py_high).unwrap();
        fs::write(
            py_high.join("kernel.json"),
            r#"{"argv":["/opt/py/bin/python","-m","ipykernel_launcher","-f","{connection_file}"],"display_name":"Python 3 (High)","language":"python","interrupt_mode":"message","env":{"PYTHONUNBUFFERED":"1"}}"#,
        )
        .unwrap();

        let py_low = low.join("kernels").join("python3");
        fs::create_dir_all(&py_low).unwrap();
        fs::write(
            py_low.join("kernel.json"),
            r#"{"argv":["/usr/bin/python3","-m","ipykernel_launcher","-f","{connection_file}"],"display_name":"Python 3 (Low)","language":"python"}"#,
        )
        .unwrap();

        let r_low = low.join("kernels").join("ir");
        fs::create_dir_all(&r_low).unwrap();
        fs::write(
            r_low.join("kernel.json"),
            r#"{"argv":["R","--slave","-e","IRkernel::main()","--args","{connection_file}"],"display_name":"R 4.4","language":"R","interrupt_mode":"signal"}"#,
        )
        .unwrap();

        let specs = discover_kernelspecs_in_dirs(&[high, low]);
        assert_eq!(specs.len(), 2);

        let py = specs.iter().find(|s| s.name == "python3").unwrap();
        assert_eq!(py.display_name, "Python 3 (High)");
        assert_eq!(py.language, KernelLanguage::Python);
        assert_eq!(py.interrupt_mode, InterruptMode::Message);
        assert_eq!(
            py.env.get("PYTHONUNBUFFERED").and_then(Value::as_str),
            Some("1")
        );

        let r = specs.iter().find(|s| s.name == "ir").unwrap();
        assert_eq!(r.language, KernelLanguage::R);
        assert_eq!(r.interrupt_mode, InterruptMode::Signal);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn discovers_uv_venv_and_conda_python_environments_with_ipykernel() {
        let root = temp_test_dir("venvs");

        // Project .venv managed by uv with ipykernel
        let project = root.join("my_project");
        let uv_venv = project.join(".venv");
        fs::create_dir_all(uv_venv.join("bin")).unwrap();
        fs::write(uv_venv.join("bin").join("python3"), "#!/bin/sh\n").unwrap();
        fs::write(uv_venv.join("pyvenv.cfg"), "uv = 0.6.12\n").unwrap();
        fs::create_dir_all(
            uv_venv
                .join("lib")
                .join("python3.12")
                .join("site-packages")
                .join("ipykernel"),
        )
        .unwrap();

        // Project venv WITHOUT ipykernel (should be skipped)
        let bare_venv = project.join("venv");
        fs::create_dir_all(bare_venv.join("bin")).unwrap();
        fs::write(bare_venv.join("bin").join("python3"), "#!/bin/sh\n").unwrap();

        // Conda env with ipykernel (Windows-style Lib/site-packages also supported)
        let conda_root = root.join("miniconda3");
        let ml_env = conda_root.join("envs").join("ml");
        fs::create_dir_all(ml_env.join("conda-meta")).unwrap();
        fs::create_dir_all(ml_env.join("Scripts")).unwrap();
        fs::write(ml_env.join("Scripts").join("python.exe"), "").unwrap();
        fs::create_dir_all(ml_env.join("Lib").join("site-packages").join("ipykernel")).unwrap();

        let found = discover_python_venvs(&[project], &[conda_root], &[]);
        assert_eq!(found.len(), 2);

        let uv_spec = found
            .iter()
            .find(|s| s.environment_hint.as_deref() == Some("uv: .venv"))
            .unwrap();
        assert_eq!(uv_spec.language, KernelLanguage::Python);
        assert!(uv_spec.argv.iter().any(|a| a == "ipykernel_launcher"));

        let conda_spec = found
            .iter()
            .find(|s| s.environment_hint.as_deref() == Some("conda: ml"))
            .unwrap();
        assert_eq!(conda_spec.display_name, "Python 3 (conda: ml)");

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn discovers_polyglot_runtimes_r_julia_and_rust() {
        let root = temp_test_dir("polyglot");
        let bin_dir = root.join("bin");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::write(bin_dir.join("ark"), "").unwrap();
        fs::write(bin_dir.join("R"), "").unwrap();
        fs::write(bin_dir.join("julia"), "").unwrap();
        fs::write(bin_dir.join("evcxr_jupyter"), "").unwrap();

        let r_lib = root.join("r_lib");
        fs::create_dir_all(r_lib.join("IRkernel")).unwrap();

        let julia_depot = root.join("julia_depot");
        let kernel_jl_dir = julia_depot
            .join("packages")
            .join("IJulia")
            .join("AbCdE")
            .join("src");
        fs::create_dir_all(&kernel_jl_dir).unwrap();
        fs::write(kernel_jl_dir.join("kernel.jl"), "# mock ijulia").unwrap();

        let opts = DiscoveryOptions {
            path_dirs: vec![bin_dir],
            r_lib_dirs: vec![r_lib],
            julia_depot_dirs: vec![julia_depot],
            ..Default::default()
        };

        let specs = discover_kernels_with_options(&opts);
        assert_eq!(specs.len(), 4);
        assert!(specs.iter().any(|s| s.id == "runtime:r:ark"));
        assert!(specs.iter().any(|s| s.id == "runtime:r:irkernel"));
        assert!(specs.iter().any(|s| s.id == "runtime:julia:ijulia"));
        assert!(specs.iter().any(|s| s.id == "runtime:rust:evcxr"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn parses_jupyter_path_env_list() {
        let joined = env::join_paths(["/tmp/j1", "/tmp/j2"]).unwrap();
        let parsed = parse_jupyter_path_env(&joined.to_string_lossy());
        assert_eq!(
            parsed,
            vec![PathBuf::from("/tmp/j1"), PathBuf::from("/tmp/j2")]
        );
    }

    #[test]
    fn workspace_venv_symlinked_to_base_python_is_kept_and_sorts_first() {
        let root = temp_test_dir("symlink_venv");

        // Simulated base Python binary and global Jupyter kernelspec pointing to it.
        let base_bin_dir = root.join("base_python").join("bin");
        fs::create_dir_all(&base_bin_dir).unwrap();
        let base_python = base_bin_dir.join("python3");
        fs::write(&base_python, "#!/bin/sh\n").unwrap();

        let jupyter_dir = root.join("jupyter_data");
        let global_kernel_dir = jupyter_dir.join("kernels").join("python3");
        fs::create_dir_all(&global_kernel_dir).unwrap();
        fs::write(
            global_kernel_dir.join("kernel.json"),
            format!(
                r#"{{"argv":["{}","-m","ipykernel_launcher","-f","{{connection_file}}"],"display_name":"Python 3 (ipykernel)","language":"python"}}"#,
                base_python.to_string_lossy().replace('\\', "\\\\")
            ),
        )
        .unwrap();

        // Workspace .venv whose python3 symlinks to the exact same base Python.
        let workspace = root.join("workspace");
        let venv = workspace.join(".venv");
        fs::create_dir_all(venv.join("bin")).unwrap();
        let venv_python = venv.join("bin").join("python3");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&base_python, &venv_python).unwrap();
        #[cfg(not(unix))]
        fs::copy(&base_python, &venv_python).unwrap();

        fs::write(venv.join("pyvenv.cfg"), "uv = 0.6.12\n").unwrap();
        fs::create_dir_all(
            venv.join("lib")
                .join("python3.12")
                .join("site-packages")
                .join("ipykernel"),
        )
        .unwrap();

        let opts = DiscoveryOptions {
            jupyter_data_dirs: vec![jupyter_dir],
            project_dirs: vec![workspace],
            ..Default::default()
        };

        let specs = discover_kernels_with_options(&opts);
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].environment_hint.as_deref(), Some("uv: .venv"));
        assert_eq!(specs[1].display_name, "Python 3 (ipykernel)");
        assert!(specs[0].env.contains_key("VIRTUAL_ENV"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn discovers_workspace_python_envs_including_missing_ipykernel() {
        let root = temp_test_dir("ws_envs");
        let workspace = root.join("project");

        // uv .venv WITHOUT ipykernel
        let uv_venv = workspace.join(".venv");
        fs::create_dir_all(uv_venv.join("bin")).unwrap();
        fs::write(uv_venv.join("bin").join("python3"), "#!/bin/sh\n").unwrap();
        fs::write(uv_venv.join("pyvenv.cfg"), "uv = 0.7.0\n").unwrap();

        // standard venv WITH ipykernel
        let std_venv = workspace.join("venv");
        fs::create_dir_all(std_venv.join("bin")).unwrap();
        fs::write(std_venv.join("bin").join("python3"), "#!/bin/sh\n").unwrap();
        fs::create_dir_all(
            std_venv
                .join("lib")
                .join("python3.11")
                .join("site-packages")
                .join("ipykernel"),
        )
        .unwrap();

        let envs = discover_workspace_python_envs(&[workspace]);
        assert_eq!(envs.len(), 2);

        let uv = envs.iter().find(|e| e.label == ".venv").unwrap();
        assert_eq!(uv.kind, "uv");
        assert!(!uv.has_ipykernel);

        let std_env = envs.iter().find(|e| e.label == "venv").unwrap();
        assert_eq!(std_env.kind, "venv");
        assert!(std_env.has_ipykernel);

        let _ = fs::remove_dir_all(root);
    }
}
