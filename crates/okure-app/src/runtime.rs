use std::future::Future;
use std::sync::OnceLock;

use okure_core::{OkureError, OkureResult};
use tokio::runtime::{Builder, Handle, Runtime};

static TOKIO_RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();

/// Initializes and returns a handle to the single shared Tokio multi-thread runtime.
///
/// GPUI uses its own `smol`-based executor (`cx.spawn`), so all Tokio-dependent work
/// (`reqwest`, `jupyter-zmq-client`, `jupyter-websocket-client`, background compute polling)
/// must be spawned through this handle and bridged back to GPUI via `async-channel`.
pub fn tokio_handle() -> OkureResult<Handle> {
    let entry = TOKIO_RUNTIME.get_or_init(|| {
        Builder::new_multi_thread()
            .worker_threads(4)
            .thread_name("okure-tokio")
            .enable_all()
            .build()
            .map_err(|err| err.to_string())
    });

    match entry {
        Ok(rt) => Ok(rt.handle().clone()),
        Err(msg) => Err(OkureError::Kernel(format!(
            "Failed to initialize shared Tokio runtime: {msg}"
        ))),
    }
}

/// Spawns a Tokio async producer that streams events into a runtime-agnostic `async_channel::Receiver`
/// safe to `.recv().await` inside GPUI `cx.spawn(...)`.
pub fn spawn_tokio_channel<T, F, Fut>(producer: F) -> OkureResult<async_channel::Receiver<T>>
where
    T: Send + 'static,
    F: FnOnce(async_channel::Sender<T>) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    let handle = tokio_handle()?;
    let (tx, rx) = async_channel::unbounded();
    handle.spawn(async move {
        producer(tx).await;
    });
    Ok(rx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_delivers_events_across_tokio_and_async_channel() {
        let rx = spawn_tokio_channel(|tx| async move {
            let _ = tx.send(42_u32).await;
        })
        .unwrap();

        let received = rx.recv_blocking().unwrap();
        assert_eq!(received, 42);
    }
}
