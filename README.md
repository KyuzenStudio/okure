# Okure `(^v^)`

**Native Polyglot Data Science & AI IDE powered by Rust, GPUI, and OchreML.**

Okure combines a GPU-accelerated desktop notebook IDE (zero Electron, zero WebView), a polyglot Jupyter kernel engine (Python, R, Julia, Rust), overnight cloud compute orchestration (Kaggle, Google Colab, SSH/Remote Jupyter), a virtualized CSV/Parquet data explorer, a native `.dit`/`.gguf`/`.safetensors` model inspector, and a 120 FPS visual ML/LLM/RL DAG canvas that runs directly on pure-Rust [`ochreml`](https://ochreml.takataka.tech) and exports deterministic `.ipynb` notebooks in one click.

---

## Vision & Workspace Architecture

Okure is designed around four core principles:

1. **Native Speed, Zero Bloat**: Rendered at 120 FPS via GPUI (`gpui-kit` over Vulkan on Linux and DirectX 11 on Windows) with pure-Rust ZeroMQ/WebSocket/TLS stacks (no libzmq C, no OpenSSL C, no Chromium).
2. **Polyglot First**: Edit standard `.ipynb` v4 notebooks or `# %%` / `// %%` percent-scripts across Python, R, Julia, and Rust with unified streaming outputs and a live Variable Explorer.
3. **Visual DAG to Production Code**: Build Classical ML, QLoRA LLM fine-tuning, and Reinforcement Learning pipelines visually, inspect pre-flight RAM/VRAM estimates, run natively in pure Rust with `ochreml`, or export clean deterministic notebooks for local execution, Kaggle Overnight, Google Colab, or Rust `evcxr`.
4. **Strict Safety**: `#![forbid(unsafe_code)]` across every Okure crate, workspace-denied `.unwrap()` / `.expect()` in non-test code, and atomic local persistence.

### 7-Crate Workspace Diagram

```text
                       +-------------------------------------------+
                       |                 okure-app                 |
                       |   GPUI Shell, Notebook Editor, Explorer,  |
                       |   Compute Drawer, Model Inspector, Studio |
                       +-----+--------+--------+--------+----+-----+
                             |        |        |        |    |
            +----------------+        |        |        |    +----------------+
            v                         v        v        v                     v
  +-------------------+   +---------------+ +------+ +--------------+ +-----------------+
  |  okure-canvas-ui  |   | okure-kernels | |okure-| |  okure-data  | |  okure-compute  |
  | 120 FPS GPUI DAG  |   | Pure-Rust ZMQ | |canvas| | Virtual CSV/ | | Kaggle Overnight|
  | Bezier Wires,     |   | & WS Kernels, | | 21   | | Parquet,     | | Colab OAuth,    |
  | Drag/Zoom/Pan,    |   | Discovery,    | | Nodes| | .dit/.gguf/  | | SSH Tunnels &   |
  | Live Pre-Flight   |   | Var Explorer, | | Exec | | .safetensors | | Remote Jupyter  |
  +---------+---------+   | ANSI Parser   | | Code | | Inspector &  | +--------+--------+
            |             +-------+-------+ | gen  | | LLM Streamer |          |
            |                     |         +--+---+ +------+-------+          |
            |                     |            |            |                  |
            +---------------------+------------+------------+------------------+
                                               |
                                               v
                                  +-------------------------+
                                  |       okure-core        |
                                  | Zero-GPUI Contracts:    |
                                  | NotebookDoc, CanvasGraph|
                                  | KernelSession, Table,   |
                                  | Compute, Settings/Store |
                                  +-------------------------+
```

| Crate | Responsibility |
| :--- | :--- |
| `okure-core` | Zero-GPUI domain contracts: `.ipynb` v4 & `# %%`/`// %%` parser, typed `.ochre.json` DAG model with Kahn topological sort + cycle rejection, `KernelSession`, `BatchComputeProvider`, `TableSource`, `AppSettings`, and atomic `LocalStore`. |
| `okure-kernels` | Pure-Rust local ZeroMQ (`jupyter-zmq-client`) and remote WebSocket (`jupyter-websocket-client`) sessions, cross-platform kernel auto-discovery, 4-language Variable Explorer probes/parsers, and ANSI SGR output rendering. |
| `okure-compute` | Overnight batch and remote GPU compute providers: Kaggle REST push/poll/auto-checkpoint/zip-pull/chaining, Google Colab OAuth 2.0 PKCE loopback & runtime assignment, and OpenSSH tunnel management. |
| `okure-canvas` | 21-node catalog across Classical ML, LLM/QLoRA, and RL; static `PreflightEstimator` (shapes, params, RAM/VRAM); pure-Rust `NativeCanvasExecutor` running directly on `ochreml`; deterministic `.ipynb` / `evcxr` codegen. |
| `okure-data` | Sparse-indexed virtualized CSV & row-group-pruned Parquet `TableSource` engines, unified `.dit`/`.gguf`/`.safetensors` `inspect_model`, streaming `LocalLlmSession` with hot LoRA `.dit` toggling, and `sysinfo` hardware telemetry. |
| `okure-canvas-ui` | 120 FPS GPUI node-graph viewport (`CanvasView`) with pan/zoom, cubic Bezier wires colored by `PortType`, interactive node cards, live status/preview badges, and Pre-Flight memory readout. |
| `okure-app` | Desktop application shell integrating the Notebook Editor, Visual Canvas, Data Explorer, Model Inspector, LLM Playground, Compute Manager, Hardware Telemetry bar, and Settings. |

---

## Build & Install Prerequisites

### Toolchain
- **Rust**: `1.98+` (Rust Edition `2024`) via [rustup](https://rustup.rs/).

### Linux (Vulkan on Wayland / X11)

Okure uses GPUI with Vulkan rendering on Linux. Install Vulkan loader, Wayland/X11 development headers, fontconfig, and libxkbcommon:

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y \
  build-essential pkg-config \
  libvulkan-dev vulkan-tools \
  libwayland-dev libxkbcommon-dev libxkbcommon-x11-dev \
  libxcb1-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev \
  libfontconfig1-dev libfreetype6-dev

# Fedora
sudo dnf install -y \
  gcc pkg-config vulkan-loader-devel \
  wayland-devel libxkbcommon-devel libxkbcommon-x11-devel \
  libxcb-devel fontconfig-devel freetype-devel

# Arch Linux
sudo pacman -S --needed \
  base-devel pkgconf vulkan-icd-loader \
  wayland libxkbcommon libxkbcommon-x11 libxcb fontconfig freetype2
```

### Windows (DirectX 11)

Okure renders natively through DirectX 11 on Windows (no Vulkan SDK required for the UI):

1. Install **Visual Studio Build Tools 2022** with the **"Desktop development with C++"** workload and the **Windows 10/11 SDK**.
2. Install Rust via `rustup-init.exe` (`x86_64-pc-windows-msvc`).
3. Ensure `ssh.exe` (Windows OpenSSH Client optional feature) is on `PATH` if using SSH tunnel presets.

### Building & Running

```bash
# Clone and run Okure in release mode
cargo run --release -p okure-app

# Optional: enable WGPU GPU compute backend for ochreml (in addition to dynamic CUDA)
cargo run --release -p okure-app --features wgpu

# Run workspace checks & full test suite
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

---

## Cloud Compute & Kernel Setup Guides

### 1. Kaggle Overnight Compute (`~/.kaggle/kaggle.json`)

Okure supports pushing `.ipynb` notebooks (including Canvas-exported pipelines) directly to Kaggle Kernels with automatic checkpoint helpers, live log/status polling, safe zip artifact downloads, and multi-session checkpoint chaining.

1. Sign in to [kaggle.com](https://www.kaggle.com), open **Settings -> API**, and click **Create New Token** to download `kaggle.json`.
2. Place the file at:
   - **Linux**: `~/.kaggle/kaggle.json` with `chmod 600 ~/.kaggle/kaggle.json`
   - **Windows**: `%USERPROFILE%\.kaggle\kaggle.json`
   ```json
   {
     "username": "your_kaggle_username",
     "key": "your_kaggle_api_key"
   }
   ```
3. (Optional) Override the credentials file path or set default privacy/internet/polling options inside Okure **Settings -> Kaggle**.
4. In the Visual Canvas or Compute Drawer, click **Run Overnight on Kaggle** to export with `!pip install -q ochreml` and `okure_checkpoint_path(...)` wired automatically to `/kaggle/working/okure_checkpoints`.

### 2. Google Colab OAuth Loopback (`client_id`)

Okure integrates with Google Colab runtimes using OAuth 2.0 Authorization Code Flow with PKCE over a local loopback callback (`127.0.0.1:<redirect_port>`, compatible with `googlecolab/colab-vscode`):

1. Open Okure **Settings -> Google Colab**.
2. Enter your OAuth **Client ID** (and optional Client Secret if your OAuth client type requires one).
3. Keep the default loopback port `8765` (or configure any unused local port registered as `http://127.0.0.1:<port>`).
4. Click **Sign in to Google Colab**: Okure opens the browser authorization URL, captures the loopback callback automatically, exchanges the PKCE verifier for tokens, and allows one-click GPU/TPU runtime assignment (`T4`, `A100`, `L4`, `TPU`) with automatic keep-alive heartbeats and `X-Colab-Runtime-Proxy-Token` WebSocket kernel attachment.

### 3. Remote Jupyter & SSH Tunnels

Connect to lab workstations, campus clusters, RunPod, or Vast.ai GPUs over SSH port forwarding:

1. Start Jupyter on the remote host (e.g., `jupyter lab --no-browser --port=8888 --ServerApp.token=<token>`).
2. In Okure **Compute -> SSH Profiles**, select a preset (**Generic SSH**, **RunPod**, or **Vast.ai**) or enter:
   - **Host**, **SSH Port**, **Username**, and optional **Identity File** (`~/.ssh/id_ed25519`)
   - **Remote Jupyter Port** (default `8888`) and **Local Forward Port** (e.g., `18888`)
   - **Jupyter Token**
3. Okure spawns a managed `ssh -N -L <local>:127.0.0.1:<remote>` tunnel and attaches `RemoteWsKernelSession` directly to `http://127.0.0.1:<local>`.

### 4. Polyglot Local Kernels (Python, R, Julia, Rust)

Okure automatically discovers Jupyter kernelspecs in standard `JUPYTER_PATH` / OS data directories as well as project `.venv`/`venv`, `uv`, `conda`, `ark`/`IRkernel`, `IJulia`, and `evcxr_jupyter` installations.

| Language | Recommended Install | Verification |
| :--- | :--- | :--- |
| **Python** (`ipykernel` / `uv`) | `uv venv && uv pip install ipykernel ochreml` (or `pip install ipykernel ochreml`) | `python -m ipykernel --version` |
| **R** (`IRkernel` or `ark`) | `R -e "install.packages('IRkernel'); IRkernel::installspec()"` (or install Positron `ark` on `PATH`) | `jupyter kernelspec list` |
| **Julia** (`IJulia`) | `julia -e 'using Pkg; Pkg.add("IJulia"); IJulia.installkernel("Julia")'` | `jupyter kernelspec list` |
| **Rust** (`evcxr_jupyter`) | `cargo install --locked evcxr_jupyter && evcxr_jupyter --install` | `evcxr_jupyter --version` |

---

## Visual Canvas -> Native `ochreml` -> 1-Click `.ipynb` Workflow `(*>=w<=*)`

Okure's Visual Canvas lets you design typed DAG pipelines (`.ochre.json`) across three ML families with zero glue code:

1. **Classical ML**: `CsvParquetLoader` -> `ColumnSelect` -> `TrainTestSplit` -> `StandardScaler` / `PCA` -> `Ridge` / `LogisticRegression` / `RandomForest` / `HistGradientBoosting` -> `MetricsEval` + `SaveDit`.
2. **LLM & QLoRA**: `PretrainedModelLoader` (GGUF / SafeTensors / `.dit` / synthetic) -> `QuantizeNode` (`NF4` / `Q4_K` / `BF16`) -> `AttachLoRANode` + `TokenDatasetNode` -> `TrainLoRANode` (`AdamW8bit` / `Muon` + activation checkpointing) -> `SaveAdapterNode` (TAG 102 `.dit`) + `PromptEvalNode`.
3. **Reinforcement Learning**: `RlEnvNode` (`CartPole` / `Pendulum` / `GridWorld`) -> `RlAgentNode` (`PPO` / `DQN` / `SAC`) -> `RlTrainEvalNode` -> `SaveDit`.

### Typical Loop
1. **Load a Starter or Drag Nodes**: Start from `classical_ml_starter()`, `qlora_finetune_starter()`, or `rl_cartpole_starter()`, or drag nodes from the palette. Wires enforce strict `PortType` matching and reject cycles immediately.
2. **Check Pre-Flight Estimates**: Before executing a single kernel, `PreflightEstimator` propagates tensor/table shapes, counts total vs. trainable parameters (showing frozen base weights vs. LoRA adapters), and warns when Peak RAM or VRAM exceeds configured budgets.
3. **Run Native (Zero Python)**: Click **Run Native** to execute the entire graph in pure Rust on `ochreml`, streaming per-node `Idle`/`Running`/`Done`/`Error` badges, elapsed milliseconds, inline table snapshots, confusion matrices, loss/reward curves, and generated text previews.
4. **Inspect Artifacts**: Click any saved `.dit`, `.gguf`, or `.safetensors` artifact to open it in the Native Model Inspector or load a `CausalLM` + LoRA adapter into the Local LLM Playground.
5. **1-Click `.ipynb` Export**: Export any canvas deterministically to:
   - **Python Local** (`.ipynb` v4 with Overview + Pre-Flight summary, deduplicated sorted imports, and 1 clean cell per topological stage)
   - **Python Kaggle Overnight** (includes `!pip install -q ochreml` and `/kaggle/working/okure_checkpoints` helpers)
   - **Python Google Colab** (includes `!pip install -q ochreml` and `/content/okure_checkpoints` helpers)
   - **Rust `evcxr`** (includes `:dep ochreml = "1.0.0"` and idiomatic Rust cells)

---

## Keyboard Shortcuts

| Context | Shortcut | Action |
| :--- | :--- | :--- |
| **Global** | `Ctrl+S` / `Cmd+S` | Save active notebook (`.ipynb` / `# %%`) or canvas (`.ochre.json`) |
| **Global** | `Ctrl+O` / `Cmd+O` | Open file or workspace directory |
| **Global** | `Ctrl+1` .. `Ctrl+5` | Switch primary panels (Notebook, Visual Canvas, Data Explorer, Model Studio, Compute) |
| **Global** | `Ctrl+,` / `Cmd+,` | Open Settings (Theme, Kaggle, Colab, SSH, Device) |
| **Notebook** | `Shift+Enter` | Execute active cell and advance to next cell |
| **Notebook** | `Ctrl+Enter` / `Cmd+Enter` | Execute active cell in place |
| **Notebook** | `Alt+Enter` | Execute active cell and insert new code cell below |
| **Notebook** | `Ctrl+Shift+A` / `Ctrl+Shift+B` | Insert new cell above / below |
| **Notebook** | `Ctrl+I` (twice) | Interrupt active kernel execution |
| **Visual Canvas** | `Mouse Wheel` | Zoom canvas smoothly around cursor (`25%` - `250%`) |
| **Visual Canvas** | `Middle Drag` / `Space+Drag` | Pan canvas viewport |
| **Visual Canvas** | `F` | Fit entire DAG into viewport |
| **Visual Canvas** | `Delete` / `Backspace` | Remove selected node or wire |
| **Visual Canvas** | `Ctrl+R` / `Cmd+R` | Run canvas natively on pure-Rust `ochreml` |

---

## License

Dual-licensed under **MIT** or **Apache-2.0**.
