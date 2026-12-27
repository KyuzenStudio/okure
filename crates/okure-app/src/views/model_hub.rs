use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::scroll::ScrollableElement;
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{ActiveTheme, IconName, Sizable, h_flex, v_flex};
use gpui_kit::{
    AppContext, Context, Entity, EventEmitter, FontWeight, IntoElement, ParentElement, Render,
    Styled, Subscription, Window, div, prelude::FluentBuilder, px,
};
use okure_data::{
    GenerationConfig, LlmLoadOptions, LlmStreamEvent, LocalLlmSession, ModelDetails,
    ModelInspection, inspect_model,
};

use crate::runtime::spawn_tokio_channel;
use crate::state::format_bytes;
use crate::theme::OkurePalette;

/// Events emitted by [`ModelHubView`] to `OkureShell`.
#[derive(Debug, Clone)]
pub enum ModelHubViewEvent {
    StatusMessage(String),
}

#[derive(Debug, Clone)]
struct ChatTurn {
    role: &'static str,
    text: String,
}

enum LlmLoadResult {
    Loaded {
        session: Arc<tokio::sync::Mutex<LocalLlmSession>>,
        uses_bpe: bool,
    },
    Error(String),
}

/// Model Inspector (`.dit` / `.gguf` / `.safetensors`) & Local LLM Chat Playground view.
pub struct ModelHubView {
    model_path: PathBuf,
    inspection: Option<ModelInspection>,
    inspect_error: Option<String>,
    llm_session: Option<Arc<tokio::sync::Mutex<LocalLlmSession>>>,
    llm_loading: bool,
    llm_status: String,
    uses_bpe: bool,
    lora_path_input: Entity<InputState>,
    lora_enabled: bool,
    lora_params: usize,
    lora_panel_open: bool,
    prompt_input: Entity<InputState>,
    chat_turns: Vec<ChatTurn>,
    generating: bool,
    cancel_flag: Option<Arc<AtomicBool>>,
    ttft_ms: Option<f64>,
    tokens_per_sec: Option<f64>,
    total_tokens: Option<usize>,
    _sub: Subscription,
}

impl EventEmitter<ModelHubViewEvent> for ModelHubView {}

impl ModelHubView {
    /// Creates a [`ModelHubView`] inspecting `model_path` via Tokio `spawn_blocking`.
    pub fn new(model_path: PathBuf, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let lora_path_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("LoRA adapter .dit path..."));
        let prompt_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Ask the local model..."));
        let sub = cx.subscribe_in(&prompt_input, window, |this, _, event, window, cx| {
            if matches!(event, InputEvent::PressEnter { .. }) {
                this.send_prompt(window, cx);
            }
        });

        let mut view = Self {
            model_path: model_path.clone(),
            inspection: None,
            inspect_error: None,
            llm_session: None,
            llm_loading: false,
            llm_status: "Model not loaded into chat session yet".to_string(),
            uses_bpe: false,
            lora_path_input,
            lora_enabled: false,
            lora_params: 0,
            lora_panel_open: false,
            prompt_input,
            chat_turns: Vec::new(),
            generating: false,
            cancel_flag: None,
            ttft_ms: None,
            tokens_per_sec: None,
            total_tokens: None,
            _sub: sub,
        };
        view.run_inspection(model_path, window, cx);
        view
    }

    fn run_inspection(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        if let Ok(rx) = spawn_tokio_channel(move |tx| async move {
            let res = tokio::task::spawn_blocking(move || {
                inspect_model(&path).map_err(|e| e.to_string())
            })
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r);
            let _ = tx.send(res).await;
        }) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |view, cx| {
                        match res {
                            Ok(info) => {
                                view.inspection = Some(info);
                                view.inspect_error = None;
                            }
                            Err(err) => {
                                view.inspect_error = Some(err);
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
    }

    fn load_into_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.llm_loading {
            return;
        }
        self.llm_loading = true;
        self.llm_status = "Loading model weights...".to_string();
        let path = self.model_path.clone();

        if let Ok(rx) = spawn_tokio_channel(move |tx| async move {
            let res = tokio::task::spawn_blocking(move || {
                LocalLlmSession::load(&path, LlmLoadOptions::default())
            })
            .await;
            let msg = match res {
                Ok(Ok(session)) => {
                    let uses_bpe = session.uses_bpe_tokenizer();
                    LlmLoadResult::Loaded {
                        session: Arc::new(tokio::sync::Mutex::new(session)),
                        uses_bpe,
                    }
                }
                Ok(Err(err)) => LlmLoadResult::Error(err.to_string()),
                Err(err) => LlmLoadResult::Error(err.to_string()),
            };
            let _ = tx.send(msg).await;
        }) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(msg) = rx.recv().await {
                    let _ = entity.update(cx, |view, cx| {
                        view.llm_loading = false;
                        match msg {
                            LlmLoadResult::Loaded { session, uses_bpe } => {
                                view.llm_session = Some(session);
                                view.uses_bpe = uses_bpe;
                                view.llm_status = if uses_bpe {
                                    "Session active (BPE tokenizer)".to_string()
                                } else {
                                    "Session active (byte-level fallback tokenizer)".to_string()
                                };
                                cx.emit(ModelHubViewEvent::StatusMessage(view.llm_status.clone()));
                            }
                            LlmLoadResult::Error(err) => {
                                view.llm_status = format!("Load error: {err}");
                                cx.emit(ModelHubViewEvent::StatusMessage(err));
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
        cx.notify();
    }

    fn attach_lora(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(session_arc) = self.llm_session.clone() else {
            self.llm_status = "Load base LLM session before attaching LoRA".to_string();
            cx.notify();
            return;
        };
        let raw_path = self.lora_path_input.read(cx).value().to_string();
        let trimmed = raw_path.trim().to_string();
        if trimmed.is_empty() {
            self.llm_status = "Enter a .dit LoRA adapter path".to_string();
            cx.notify();
            return;
        }
        let lora_path = PathBuf::from(trimmed);
        if let Ok(rx) = spawn_tokio_channel(move |tx| async move {
            let mut guard = session_arc.lock().await;
            let res = guard
                .attach_lora_from_dit(&lora_path)
                .map(|()| guard.lora_num_parameters())
                .map_err(|e| e.to_string());
            let _ = tx.send(res).await;
        }) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |view, cx| {
                        match res {
                            Ok(params) => {
                                view.lora_enabled = true;
                                view.lora_params = params;
                                view.llm_status = format!("LoRA attached ({params} params)");
                            }
                            Err(err) => {
                                view.llm_status = format!("LoRA attach failed: {err}");
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
    }

    fn toggle_lora(&mut self, enabled: bool, window: &mut Window, cx: &mut Context<Self>) {
        let Some(session_arc) = self.llm_session.clone() else {
            return;
        };
        if let Ok(rx) = spawn_tokio_channel(move |tx| async move {
            let mut guard = session_arc.lock().await;
            let res = guard
                .set_lora_enabled(enabled)
                .map(|active| (active, guard.lora_num_parameters()))
                .map_err(|e| e.to_string());
            let _ = tx.send(res).await;
        }) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |view, cx| {
                        match res {
                            Ok((active, params)) => {
                                view.lora_enabled = active;
                                view.lora_params = params;
                                view.llm_status = if active {
                                    format!("LoRA enabled ({params} params)")
                                } else {
                                    "LoRA disabled (base weights)".to_string()
                                };
                            }
                            Err(err) => {
                                view.llm_status = format!("LoRA toggle error: {err}");
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
    }

    fn send_prompt(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.generating {
            return;
        }
        let Some(session_arc) = self.llm_session.clone() else {
            self.llm_status = "Load model into Local LLM Session first".to_string();
            cx.notify();
            return;
        };
        let prompt = self.prompt_input.read(cx).value().to_string();
        if prompt.trim().is_empty() {
            return;
        }

        self.prompt_input
            .update(cx, |s, cx| s.set_value("", window, cx));
        self.chat_turns.push(ChatTurn {
            role: "user",
            text: prompt.clone(),
        });
        self.chat_turns.push(ChatTurn {
            role: "assistant",
            text: String::new(),
        });
        let assistant_idx = self.chat_turns.len() - 1;
        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel_flag = Some(cancel.clone());
        self.generating = true;

        if let Ok(rx) = spawn_tokio_channel(move |tx| async move {
            let mut rx_stream = {
                let guard = session_arc.lock().await;
                guard.generate_stream(prompt, GenerationConfig::default(), cancel)
            };
            while let Some(evt) = rx_stream.recv().await {
                let done = matches!(evt, LlmStreamEvent::Done | LlmStreamEvent::Error(_));
                if tx.send(evt).await.is_err() || done {
                    break;
                }
            }
        }) {
            cx.spawn_in(window, async move |entity, cx| {
                while let Ok(evt) = rx.recv().await {
                    let mut finished = false;
                    let _ = entity.update(cx, |view, cx| {
                        match evt {
                            LlmStreamEvent::Token(tok) => {
                                if let Some(turn) = view.chat_turns.get_mut(assistant_idx) {
                                    turn.text.push_str(&tok);
                                }
                            }
                            LlmStreamEvent::Stats {
                                ttft_ms,
                                tokens_per_sec,
                                total_tokens,
                            } => {
                                view.ttft_ms = Some(ttft_ms);
                                view.tokens_per_sec = Some(tokens_per_sec);
                                view.total_tokens = Some(total_tokens);
                            }
                            LlmStreamEvent::Done => {
                                finished = true;
                                view.generating = false;
                                view.cancel_flag = None;
                            }
                            LlmStreamEvent::Error(err) => {
                                finished = true;
                                view.generating = false;
                                view.cancel_flag = None;
                                view.llm_status = format!("Generation error: {err}");
                            }
                        }
                        cx.notify();
                    });
                    if finished {
                        break;
                    }
                }
            })
            .detach();
        }
        cx.notify();
    }

    fn stop_generation(&mut self, cx: &mut Context<Self>) {
        if let Some(ref flag) = self.cancel_flag {
            flag.store(true, Ordering::Relaxed);
        }
        self.generating = false;
        cx.notify();
    }
}

impl Render for ModelHubView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let palette = OkurePalette::from_theme(&theme);

        h_flex()
            .size_full()
            .bg(theme.background)
            .child(
                // Left: Model Inspection Details
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .p_4()
                    .gap_3()
                    .overflow_y_scrollbar()
                    .child(
                        h_flex()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .child(
                                v_flex()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(theme.foreground)
                                            .child(
                                                self.model_path
                                                    .file_name()
                                                    .map(|s| s.to_string_lossy().into_owned())
                                                    .unwrap_or_else(|| "Model".to_string()),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child(self.model_path.display().to_string()),
                                    ),
                            )
                            .child(
                                Button::new("model-load-chat")
                                    .xsmall()
                                    .outline()
                                    .icon(IconName::Bot)
                                    .loading(self.llm_loading)
                                    .label("Load into LLM Playground")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.load_into_chat(window, cx);
                                    })),
                            ),
                    )
                    .when_some(self.inspect_error.clone(), |col, err| {
                        col.child(
                            div()
                                .p_3()
                                .rounded(px(6.))
                                .bg(palette.badge_err_bg)
                                .text_xs()
                                .text_color(palette.badge_err_fg)
                                .child(err),
                        )
                    })
                    .when_some(self.inspection.clone(), |col, info| {
                        col.child(render_model_details(&info, &theme, &palette))
                    }),
            )
            .child({
                let is_loaded = self.llm_session.is_some();
                let show_lora = self.lora_panel_open || self.lora_params > 0;
                // Right: Minimalist Local LLM Playground
                v_flex()
                    .w(px(360.))
                    .flex_none()
                    .h_full()
                    .border_l_1()
                    .border_color(theme.border)
                    .bg(theme.sidebar)
                    .px_3()
                    .py_2()
                    .gap_2()
                    .child(
                        h_flex()
                            .w_full()
                            .h(px(28.))
                            .justify_between()
                            .items_center()
                            .child(
                                h_flex()
                                    .gap(px(6.))
                                    .items_center()
                                    .min_w_0()
                                    .child(div().w(px(6.)).h(px(6.)).rounded(px(3.)).bg(
                                        if is_loaded {
                                            palette.badge_ok_fg
                                        } else {
                                            theme.muted_foreground.opacity(0.5)
                                        },
                                    ))
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme.foreground)
                                            .child("Playground"),
                                    )
                                    .when_some(self.tokens_per_sec, |row, tps| {
                                        row.child(
                                            div()
                                                .font_family(theme.mono_font_family.clone())
                                                .text_size(px(10.5))
                                                .text_color(palette.badge_ok_fg)
                                                .child(format!(
                                                    "{tps:.1} tok/s · {:.0}ms",
                                                    self.ttft_ms.unwrap_or(0.0)
                                                )),
                                        )
                                    }),
                            )
                            .child(
                                Button::new("lora-panel-toggle")
                                    .xsmall()
                                    .ghost()
                                    .label(if self.lora_params > 0 {
                                        "LoRA · on"
                                    } else {
                                        "LoRA"
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.lora_panel_open = !this.lora_panel_open;
                                        cx.notify();
                                    })),
                            ),
                    )
                    .when(show_lora, |col| {
                        col.child(
                            v_flex()
                                .w_full()
                                .p_2()
                                .gap_2()
                                .rounded(px(6.))
                                .bg(theme.background)
                                .child(
                                    h_flex()
                                        .w_full()
                                        .gap_1()
                                        .items_center()
                                        .child(
                                            div()
                                                .flex_1()
                                                .min_w_0()
                                                .child(Input::new(&self.lora_path_input).xsmall()),
                                        )
                                        .child(
                                            Button::new("lora-attach")
                                                .xsmall()
                                                .ghost()
                                                .label("Attach")
                                                .on_click(cx.listener(|this, _, window, cx| {
                                                    this.attach_lora(window, cx);
                                                })),
                                        ),
                                )
                                .child(
                                    h_flex()
                                        .w_full()
                                        .justify_between()
                                        .items_center()
                                        .child(
                                            Switch::new("lora-toggle")
                                                .small()
                                                .checked(self.lora_enabled)
                                                .label("Enable LoRA")
                                                .on_change(cx.listener(
                                                    |this, checked, window, cx| {
                                                        this.toggle_lora(*checked, window, cx);
                                                    },
                                                )),
                                        )
                                        .when(self.lora_params > 0, |r| {
                                            r.child(
                                                div()
                                                    .font_family(theme.mono_font_family.clone())
                                                    .text_size(px(10.5))
                                                    .text_color(theme.muted_foreground)
                                                    .child(format!("{} params", self.lora_params)),
                                            )
                                        }),
                                ),
                        )
                    })
                    .child(
                        // Borderless chat transcript
                        v_flex()
                            .flex_1()
                            .min_h_0()
                            .w_full()
                            .py_2()
                            .gap_3()
                            .overflow_y_scrollbar()
                            .when(self.chat_turns.is_empty(), |col| {
                                col.justify_center().items_center().child(
                                    v_flex()
                                        .items_center()
                                        .gap_2()
                                        .px_4()
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(theme.muted_foreground)
                                                .child(if self.llm_loading {
                                                    "Loading model weights…".to_string()
                                                } else if is_loaded {
                                                    "Ready. Send a prompt below.".to_string()
                                                } else {
                                                    self.llm_status.clone()
                                                }),
                                        )
                                        .when(!is_loaded && !self.llm_loading, |box_el| {
                                            box_el.child(
                                                Button::new("playground-load-model")
                                                    .xsmall()
                                                    .outline()
                                                    .label("Load into Chat")
                                                    .on_click(cx.listener(
                                                        |this, _, window, cx| {
                                                            this.load_into_chat(window, cx);
                                                        },
                                                    )),
                                            )
                                        }),
                                )
                            })
                            .children(self.chat_turns.iter().map(|turn| {
                                let is_user = turn.role == "user";
                                v_flex()
                                    .w_full()
                                    .px_2()
                                    .py(px(4.))
                                    .gap(px(2.))
                                    .rounded(px(6.))
                                    .when(is_user, |card| card.bg(theme.sidebar_accent))
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(if is_user {
                                                palette.ochre_accent
                                            } else {
                                                theme.muted_foreground
                                            })
                                            .child(if is_user { "You" } else { "OchreLM" }),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.foreground)
                                            .child(turn.text.clone()),
                                    )
                            })),
                    )
                    .child(
                        h_flex()
                            .w_full()
                            .gap_1()
                            .items_center()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .child(Input::new(&self.prompt_input).xsmall()),
                            )
                            .child(if self.generating {
                                Button::new("llm-stop")
                                    .xsmall()
                                    .danger()
                                    .label("Stop")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.stop_generation(cx);
                                    }))
                            } else {
                                Button::new("llm-send")
                                    .xsmall()
                                    .outline()
                                    .label("Send")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.send_prompt(window, cx);
                                    }))
                            }),
                    )
            })
    }
}

fn render_model_details(
    info: &ModelInspection,
    theme: &gpui_kit::component::theme::Theme,
    palette: &OkurePalette,
) -> gpui_kit::AnyElement {
    let header_card = h_flex()
        .w_full()
        .p_2()
        .gap_4()
        .rounded(px(3.))
        .border_1()
        .border_color(theme.border)
        .bg(palette.surface_card)
        .child(metric_pill(
            "Format",
            format!("{:?}", info.format),
            theme,
            palette,
        ))
        .child(metric_pill(
            "File Size",
            format_bytes(info.file_size_bytes),
            theme,
            palette,
        ));

    match &info.details {
        ModelDetails::Dit(dit) => v_flex()
            .w_full()
            .gap_3()
            .child(
                header_card
                    .child(metric_pill("Model", dit.model_name.clone(), theme, palette))
                    .child(metric_pill(
                        "Parameters",
                        dit.param_count.to_string(),
                        theme,
                        palette,
                    )),
            )
            .when(!dit.top_features.is_empty(), |col| {
                let max_w = dit
                    .top_features
                    .iter()
                    .map(|f| f.weight.abs())
                    .fold(0.0_f64, f64::max)
                    .max(1e-9);
                col.child(
                    v_flex()
                        .w_full()
                        .p_2()
                        .gap_2()
                        .rounded(px(3.))
                        .border_1()
                        .border_color(theme.border)
                        .bg(palette.surface_card)
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .text_color(theme.foreground)
                                .child("Top Feature Weights / Importances"),
                        )
                        .children(dit.top_features.iter().map(|fw| {
                            let pct = ((fw.weight.abs() / max_w) * 100.0).clamp(2.0, 100.0) as f32;
                            h_flex()
                                .w_full()
                                .gap_2()
                                .items_center()
                                .child(
                                    div()
                                        .w(px(140.))
                                        .text_xs()
                                        .text_color(theme.foreground)
                                        .truncate()
                                        .child(fw.name.clone()),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .h(px(8.))
                                        .rounded(px(4.))
                                        .bg(palette.surface_elevated)
                                        .child(
                                            div()
                                                .w(gpui_kit::relative(pct / 100.0))
                                                .h_full()
                                                .rounded(px(4.))
                                                .bg(palette.ochre_accent),
                                        ),
                                )
                                .child(
                                    div()
                                        .w(px(72.))
                                        .font_family(theme.mono_font_family.clone())
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .child(format!("{:.4}", fw.weight)),
                                )
                        })),
                )
            })
            .into_any_element(),
        ModelDetails::Gguf(gguf) => v_flex()
            .w_full()
            .gap_3()
            .child(
                header_card
                    .child(metric_pill(
                        "Arch",
                        gguf.architecture
                            .clone()
                            .unwrap_or_else(|| format!("GGUF v{}", gguf.version)),
                        theme,
                        palette,
                    ))
                    .child(metric_pill(
                        "Tensors",
                        gguf.tensor_count.to_string(),
                        theme,
                        palette,
                    ))
                    .child(metric_pill(
                        "Est. RAM",
                        format_bytes(gguf.estimated_memory_bytes),
                        theme,
                        palette,
                    )),
            )
            .child(render_quant_breakdown(
                &gguf.quantization_breakdown,
                theme,
                palette,
            ))
            .child(render_tensor_table(&gguf.tensors, theme, palette))
            .into_any_element(),
        ModelDetails::SafeTensors(st) => v_flex()
            .w_full()
            .gap_3()
            .child(
                header_card
                    .child(metric_pill(
                        "Shards",
                        st.shard_count.to_string(),
                        theme,
                        palette,
                    ))
                    .child(metric_pill(
                        "Tensors",
                        st.tensor_count.to_string(),
                        theme,
                        palette,
                    ))
                    .child(metric_pill(
                        "Footprint",
                        format_bytes(st.byte_footprint),
                        theme,
                        palette,
                    )),
            )
            .child(render_tensor_table(&st.tensors, theme, palette))
            .into_any_element(),
    }
}

fn metric_pill(
    label: &str,
    value: String,
    theme: &gpui_kit::component::theme::Theme,
    _palette: &OkurePalette,
) -> gpui_kit::AnyElement {
    v_flex()
        .gap(px(2.))
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(label.to_string()),
        )
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.foreground)
                .child(value),
        )
        .into_any_element()
}

fn render_quant_breakdown(
    breakdown: &[okure_data::QuantBreakdown],
    theme: &gpui_kit::component::theme::Theme,
    palette: &OkurePalette,
) -> gpui_kit::AnyElement {
    v_flex()
        .w_full()
        .p_2()
        .gap_2()
        .rounded(px(3.))
        .border_1()
        .border_color(theme.border)
        .bg(palette.surface_card)
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::BOLD)
                .text_color(theme.foreground)
                .child("Quantization Breakdown"),
        )
        .children(breakdown.iter().map(|q| {
            h_flex()
                .w_full()
                .justify_between()
                .text_xs()
                .child(
                    div()
                        .text_color(palette.ochre_accent)
                        .child(q.dtype.clone()),
                )
                .child(
                    div()
                        .font_family(theme.mono_font_family.clone())
                        .text_color(theme.muted_foreground)
                        .child(format!(
                            "{} tensors | {} params | {}",
                            q.tensor_count,
                            q.param_count,
                            format_bytes(q.byte_size)
                        )),
                )
        }))
        .into_any_element()
}

fn render_tensor_table(
    tensors: &[okure_data::TensorSummary],
    theme: &gpui_kit::component::theme::Theme,
    palette: &OkurePalette,
) -> gpui_kit::AnyElement {
    v_flex()
        .w_full()
        .p_2()
        .gap_1()
        .rounded(px(3.))
        .border_1()
        .border_color(theme.border)
        .bg(palette.surface_card)
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::BOLD)
                .text_color(theme.foreground)
                .child(format!("Tensors (showing up to 40 of {})", tensors.len())),
        )
        .children(tensors.iter().take(40).map(|t| {
            h_flex()
                .w_full()
                .justify_between()
                .text_xs()
                .py(px(2.))
                .border_b_1()
                .border_color(theme.table_row_border)
                .child(
                    div()
                        .flex_1()
                        .font_family(theme.mono_font_family.clone())
                        .text_color(theme.foreground)
                        .truncate()
                        .child(t.name.clone()),
                )
                .child(
                    div()
                        .w(px(120.))
                        .font_family(theme.mono_font_family.clone())
                        .text_color(theme.muted_foreground)
                        .child(format!("{:?}", t.shape)),
                )
                .child(
                    div()
                        .w(px(110.))
                        .font_family(theme.mono_font_family.clone())
                        .text_color(palette.ochre_accent)
                        .child(format!("{} | {}", t.dtype, format_bytes(t.size_bytes))),
                )
        }))
        .into_any_element()
}
