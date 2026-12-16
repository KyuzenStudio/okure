use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sysinfo::{
    CpuRefreshKind, Gpus, MemoryRefreshKind, Pid, ProcessRefreshKind, ProcessesToUpdate,
    RefreshKind, System, get_current_pid,
};

const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

/// Point-in-time hardware utilization snapshot for the Okure status bar & telemetry monitor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub cpu_usage_pct: f32,
    pub ram_used_mb: f64,
    pub ram_total_mb: f64,
    pub process_rss_mb: f64,
    pub gpu_name: Option<String>,
    pub gpu_vram_used_mb: Option<f64>,
    pub gpu_vram_total_mb: Option<f64>,
    pub timestamp_ms: u64,
}

/// Low-overhead local CPU, RAM, process RSS, and GPU VRAM telemetry probe backed by `sysinfo`.
pub struct HardwareTelemetryProbe {
    system: Option<System>,
    gpus: Option<Gpus>,
    pid: Option<Pid>,
}

impl Default for HardwareTelemetryProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl HardwareTelemetryProbe {
    /// Initializes a telemetry probe for the current host and process.
    pub fn new() -> Self {
        let refresh_kind = RefreshKind::nothing()
            .with_cpu(CpuRefreshKind::nothing().with_usage())
            .with_memory(MemoryRefreshKind::everything());

        let system = System::new_with_specifics(refresh_kind).ok();
        let gpus = Gpus::new_with_refreshed_list().ok();
        let pid = get_current_pid().ok();

        Self { system, gpus, pid }
    }

    /// Captures a fresh [`TelemetrySnapshot`] with current CPU, RAM, process RSS, and GPU stats.
    pub fn sample(&mut self) -> TelemetrySnapshot {
        let mut cpu_usage_pct = 0.0f32;
        let mut ram_used_mb = 0.0f64;
        let mut ram_total_mb = 0.0f64;
        let mut process_rss_mb = 0.0f64;

        if let Some(ref mut sys) = self.system {
            sys.refresh_cpu_usage();
            sys.refresh_memory();
            cpu_usage_pct = sys.global_cpu_usage().clamp(0.0, 100.0);
            ram_used_mb = (sys.used_memory() as f64) / BYTES_PER_MIB;
            ram_total_mb = (sys.total_memory() as f64) / BYTES_PER_MIB;

            if let Some(pid) = self.pid {
                sys.refresh_processes_specifics(
                    ProcessesToUpdate::Some(&[pid]),
                    true,
                    ProcessRefreshKind::nothing().with_memory(),
                );
                if let Some(proc_info) = sys.process(pid) {
                    process_rss_mb = (proc_info.memory() as f64) / BYTES_PER_MIB;
                }
            }
        }

        let (gpu_name, gpu_vram_used_mb, gpu_vram_total_mb) = self.sample_primary_gpu();

        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0);

        TelemetrySnapshot {
            cpu_usage_pct,
            ram_used_mb,
            ram_total_mb,
            process_rss_mb,
            gpu_name,
            gpu_vram_used_mb,
            gpu_vram_total_mb,
            timestamp_ms,
        }
    }

    fn sample_primary_gpu(&mut self) -> (Option<String>, Option<f64>, Option<f64>) {
        let Some(ref mut gpus) = self.gpus else {
            return (None, None, None);
        };
        gpus.refresh(true);

        // Prefer a discrete/memory-reporting GPU when multiple adapters exist.
        let selected = gpus
            .iter()
            .find(|g| g.total_memory().is_some())
            .or_else(|| gpus.first());

        let Some(gpu) = selected else {
            return (None, None, None);
        };

        let name = match (gpu.vendor(), gpu.model()) {
            (Some(v), Some(m)) if !m.to_ascii_lowercase().contains(&v.to_ascii_lowercase()) => {
                Some(format!("{v} {m}"))
            }
            (_, Some(m)) => Some(m.to_owned()),
            (Some(v), None) => Some(v.to_owned()),
            (None, None) => None,
        };

        let vram_used_mb = gpu.used_memory().map(|b| (b as f64) / BYTES_PER_MIB);
        let vram_total_mb = gpu.total_memory().map(|b| (b as f64) / BYTES_PER_MIB);
        (name, vram_used_mb, vram_total_mb)
    }
}
