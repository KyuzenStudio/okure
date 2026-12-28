use std::path::PathBuf;

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputState};
use gpui_kit::component::scroll::ScrollableElement;
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{ActiveTheme, IconName, Sizable, h_flex, v_flex};
use gpui_kit::{
    AppContext, Context, Entity, EventEmitter, FontWeight, IntoElement, ParentElement, Render,
    Styled, Window, div, prelude::FluentBuilder, px,
};
use okure_compute::SshPresets;
use okure_core::settings::{AppSettings, SshProfile, ThemeMode};

use crate::state::{start_colab_oauth_channel, test_kaggle_credentials_channel};
use crate::theme::{OkurePalette, apply_theme_mode};

/// Events emitted by [`SettingsView`] to `OkureShell`.
#[derive(Debug, Clone)]
pub enum SettingsViewEvent {
    SettingsSaved(Box<AppSettings>),
    ThemeToggled(ThemeMode),
    ColabAuthenticated { access_token: String },
}

/// Settings view for Theme, Kaggle `kaggle.json`, Google Colab OAuth, and SSH GPU profiles.
pub struct SettingsView {
    settings: AppSettings,
    kaggle_path_input: Entity<InputState>,
    kaggle_user_input: Entity<InputState>,
    colab_client_id_input: Entity<InputState>,
    colab_port_input: Entity<InputState>,
    ssh_name_input: Entity<InputState>,
    ssh_host_input: Entity<InputState>,
    ssh_user_input: Entity<InputState>,
    ssh_port_input: Entity<InputState>,
    kaggle_test_status: Option<String>,
    colab_auth_status: Option<String>,
    save_status: Option<String>,
}

impl EventEmitter<SettingsViewEvent> for SettingsView {}

impl SettingsView {
    /// Creates a [`SettingsView`] populated from `settings`.
    pub fn new(settings: AppSettings, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let kaggle_path = settings
            .kaggle
            .credentials_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let kaggle_user = settings.kaggle.default_username.clone().unwrap_or_default();
        let colab_id = settings.colab.client_id.clone();
        let colab_port = settings.colab.redirect_port.to_string();

        let kaggle_path_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("~/.kaggle/kaggle.json")
                .default_value(kaggle_path)
        });
        let kaggle_user_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Default Kaggle username")
                .default_value(kaggle_user)
        });
        let colab_client_id_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Google OAuth 2.0 Client ID")
                .default_value(colab_id)
        });
        let colab_port_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("8765")
                .default_value(colab_port)
        });
        let ssh_name_input = cx.new(|cx| InputState::new(window, cx).placeholder("Lab A100"));
        let ssh_host_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("gpu01.campus.edu"));
        let ssh_user_input = cx.new(|cx| InputState::new(window, cx).placeholder("root"));
        let ssh_port_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("22")
                .default_value("22")
        });

        Self {
            settings,
            kaggle_path_input,
            kaggle_user_input,
            colab_client_id_input,
            colab_port_input,
            ssh_name_input,
            ssh_host_input,
            ssh_user_input,
            ssh_port_input,
            kaggle_test_status: None,
            colab_auth_status: None,
            save_status: None,
        }
    }

    fn snapshot_settings(&self, cx: &gpui_kit::App) -> AppSettings {
        let mut s = self.settings.clone();
        let k_path = self.kaggle_path_input.read(cx).value().to_string();
        s.kaggle.credentials_path = if k_path.trim().is_empty() {
            None
        } else {
            Some(PathBuf::from(k_path.trim()))
        };
        let k_user = self.kaggle_user_input.read(cx).value().to_string();
        s.kaggle.default_username = if k_user.trim().is_empty() {
            None
        } else {
            Some(k_user.trim().to_string())
        };
        s.colab.client_id = self
            .colab_client_id_input
            .read(cx)
            .value()
            .trim()
            .to_string();
        if let Ok(port) = self.colab_port_input.read(cx).value().trim().parse::<u16>() {
            s.colab.redirect_port = port;
        }
        s
    }

    fn save_all(&mut self, cx: &mut Context<Self>) {
        let updated = self.snapshot_settings(cx);
        self.settings = updated.clone();
        self.save_status = Some("Settings saved".to_string());
        cx.emit(SettingsViewEvent::SettingsSaved(Box::new(updated)));
        cx.notify();
    }

    fn toggle_theme(&mut self, dark: bool, cx: &mut Context<Self>) {
        let mode = if dark {
            ThemeMode::OchreDark
        } else {
            ThemeMode::OchreLight
        };
        self.settings.theme = mode;
        apply_theme_mode(mode, cx);
        cx.emit(SettingsViewEvent::ThemeToggled(mode));
        cx.notify();
    }

    fn test_kaggle(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let snapshot = self.snapshot_settings(cx);
        self.kaggle_test_status = Some("Checking Kaggle credentials...".to_string());
        if let Ok(rx) = test_kaggle_credentials_channel(snapshot) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |view, cx| {
                        view.kaggle_test_status = Some(match res {
                            Ok(msg) => msg,
                            Err(err) => format!("Error: {err}"),
                        });
                        cx.notify();
                    });
                }
            })
            .detach();
        }
        cx.notify();
    }

    fn start_colab_oauth(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let snapshot = self.snapshot_settings(cx);
        self.colab_auth_status = Some("Starting loopback OAuth listener...".to_string());
        if let Ok(rx) = start_colab_oauth_channel(snapshot) {
            cx.spawn_in(window, async move |entity, cx| {
                while let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |view, cx| match res {
                        Ok(update) => {
                            if !update.auth_url.is_empty() {
                                view.colab_auth_status =
                                    Some(format!("Open in browser: {}", update.auth_url));
                            } else if !update.access_token.is_empty() {
                                view.colab_auth_status =
                                    Some("Colab OAuth authenticated!".to_string());
                                cx.emit(SettingsViewEvent::ColabAuthenticated {
                                    access_token: update.access_token,
                                });
                            }
                            cx.notify();
                        }
                        Err(err) => {
                            view.colab_auth_status = Some(format!("Colab OAuth error: {err}"));
                            cx.notify();
                        }
                    });
                }
            })
            .detach();
        }
        cx.notify();
    }

    fn add_ssh_profile(&mut self, preset: &str, cx: &mut Context<Self>) {
        let name = self.ssh_name_input.read(cx).value().trim().to_string();
        let host = self.ssh_host_input.read(cx).value().trim().to_string();
        let user = self.ssh_user_input.read(cx).value().trim().to_string();
        let port = self
            .ssh_port_input
            .read(cx)
            .value()
            .trim()
            .parse::<u16>()
            .unwrap_or(22);

        let profile: SshProfile = match preset {
            "runpod" => SshPresets::runpod(
                if name.is_empty() { "RunPod GPU" } else { &name },
                if host.is_empty() {
                    "pod.runpod.io"
                } else {
                    &host
                },
                port,
                None,
            ),
            "vast" => SshPresets::vast_ai(
                if name.is_empty() {
                    "Vast.ai GPU"
                } else {
                    &name
                },
                if host.is_empty() {
                    "ssh.vast.ai"
                } else {
                    &host
                },
                port,
                None,
            ),
            _ => SshPresets::campus_office(
                if name.is_empty() { "Campus GPU" } else { &name },
                if host.is_empty() {
                    "gpu01.campus.edu"
                } else {
                    &host
                },
                if user.is_empty() { "researcher" } else { &user },
                None,
            ),
        };
        self.settings.ssh_profiles.push(profile);
        let updated = self.snapshot_settings(cx);
        self.settings = updated.clone();
        cx.emit(SettingsViewEvent::SettingsSaved(Box::new(updated)));
        cx.notify();
    }

    fn remove_ssh_profile(&mut self, idx: usize, cx: &mut Context<Self>) {
        if idx < self.settings.ssh_profiles.len() {
            self.settings.ssh_profiles.remove(idx);
            let updated = self.snapshot_settings(cx);
            self.settings = updated.clone();
            cx.emit(SettingsViewEvent::SettingsSaved(Box::new(updated)));
            cx.notify();
        }
    }
}

impl Render for SettingsView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let palette = OkurePalette::from_theme(&theme);
        let is_dark = self.settings.theme == ThemeMode::OchreDark;

        div()
            .size_full()
            .bg(theme.background)
            .overflow_y_scrollbar()
            .child(
                h_flex().w_full().justify_center().px_6().py_8().child(
                    v_flex()
                        .w_full()
                        .max_w(px(640.))
                        .gap_7()
                        .child(
                            // Quiet editorial page header
                            h_flex()
                                .w_full()
                                .pb_4()
                                .justify_between()
                                .items_end()
                                .border_b_1()
                                .border_color(theme.border.opacity(0.45))
                                .child(
                                    v_flex()
                                        .gap(px(2.))
                                        .child(
                                            div()
                                                .text_lg()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(theme.foreground)
                                                .child("Settings"),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(theme.muted_foreground)
                                                .child(
                                                    "Appearance, cloud compute, and SSH profiles",
                                                ),
                                        ),
                                )
                                .child(
                                    h_flex()
                                        .gap_2()
                                        .items_center()
                                        .when_some(self.save_status.clone(), |r, msg| {
                                            r.child(
                                                div()
                                                    .text_xs()
                                                    .text_color(palette.badge_ok_fg)
                                                    .child(msg),
                                            )
                                        })
                                        .child(
                                            Button::new("settings-save")
                                                .small()
                                                .outline()
                                                .icon(IconName::Check)
                                                .label("Save")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.save_all(cx);
                                                })),
                                        ),
                                ),
                        )
                        .child(
                            // Appearance
                            section_block("Appearance", &theme).child(
                                h_flex()
                                    .w_full()
                                    .justify_between()
                                    .items_center()
                                    .child(
                                        v_flex()
                                            .gap(px(2.))
                                            .child(
                                                div()
                                                    .text_sm()
                                                    .text_color(theme.foreground)
                                                    .child("Dark mode"),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(theme.muted_foreground)
                                                    .child(if is_dark {
                                                        "Ochre Dark"
                                                    } else {
                                                        "Ochre Light"
                                                    }),
                                            ),
                                    )
                                    .child(
                                        Switch::new("settings-theme-switch")
                                            .checked(is_dark)
                                            .on_change(cx.listener(|this, checked, _, cx| {
                                                this.toggle_theme(*checked, cx);
                                            })),
                                    ),
                            ),
                        )
                        .child(
                            // Kaggle
                            section_block("Kaggle", &theme)
                                .child(setting_row(
                                    "Credentials",
                                    Input::new(&self.kaggle_path_input).small(),
                                    &theme,
                                ))
                                .child(
                                    h_flex()
                                        .w_full()
                                        .gap_3()
                                        .items_center()
                                        .child(
                                            div()
                                                .w(px(110.))
                                                .flex_none()
                                                .text_xs()
                                                .text_color(theme.muted_foreground)
                                                .child("Username"),
                                        )
                                        .child(
                                            div()
                                                .flex_1()
                                                .min_w_0()
                                                .child(Input::new(&self.kaggle_user_input).small()),
                                        )
                                        .child(
                                            Button::new("settings-test-kaggle")
                                                .small()
                                                .ghost()
                                                .label("Test")
                                                .on_click(cx.listener(|this, _, window, cx| {
                                                    this.test_kaggle(window, cx);
                                                })),
                                        ),
                                )
                                .when_some(self.kaggle_test_status.clone(), |c, status| {
                                    c.child(
                                        div()
                                            .pl(px(122.))
                                            .text_xs()
                                            .text_color(palette.ochre_accent)
                                            .child(status),
                                    )
                                }),
                        )
                        .child(
                            // Google Colab
                            section_block("Google Colab", &theme)
                                .child(setting_row(
                                    "Client ID",
                                    Input::new(&self.colab_client_id_input).small(),
                                    &theme,
                                ))
                                .child(
                                    h_flex()
                                        .w_full()
                                        .gap_3()
                                        .items_center()
                                        .child(
                                            div()
                                                .w(px(110.))
                                                .flex_none()
                                                .text_xs()
                                                .text_color(theme.muted_foreground)
                                                .child("Loopback port"),
                                        )
                                        .child(
                                            div()
                                                .w(px(108.))
                                                .child(Input::new(&self.colab_port_input).small()),
                                        )
                                        .child(
                                            Button::new("settings-colab-auth")
                                                .small()
                                                .ghost()
                                                .label("Connect OAuth")
                                                .on_click(cx.listener(|this, _, window, cx| {
                                                    this.start_colab_oauth(window, cx);
                                                })),
                                        ),
                                )
                                .when_some(self.colab_auth_status.clone(), |c, status| {
                                    c.child(
                                        div()
                                            .pl(px(122.))
                                            .text_xs()
                                            .text_color(palette.badge_info_fg)
                                            .child(status),
                                    )
                                }),
                        )
                        .child(
                            // SSH GPU Profiles
                            section_block("SSH profiles", &theme)
                                .child(
                                    v_flex()
                                        .w_full()
                                        .gap_2()
                                        .child(
                                            h_flex()
                                                .w_full()
                                                .gap_2()
                                                .items_center()
                                                .child(labeled_field(
                                                    "Name",
                                                    Input::new(&self.ssh_name_input).small(),
                                                    &theme,
                                                ))
                                                .child(labeled_field(
                                                    "Host",
                                                    Input::new(&self.ssh_host_input).small(),
                                                    &theme,
                                                )),
                                        )
                                        .child(
                                            h_flex()
                                                .w_full()
                                                .gap_2()
                                                .items_end()
                                                .child(labeled_field(
                                                    "User",
                                                    Input::new(&self.ssh_user_input).small(),
                                                    &theme,
                                                ))
                                                .child(
                                                    v_flex()
                                                        .w(px(88.))
                                                        .flex_none()
                                                        .gap(px(4.))
                                                        .child(
                                                            div()
                                                                .text_size(px(11.))
                                                                .text_color(theme.muted_foreground)
                                                                .child("Port"),
                                                        )
                                                        .child(
                                                            Input::new(&self.ssh_port_input)
                                                                .small(),
                                                        ),
                                                ),
                                        ),
                                )
                                .child(
                                    h_flex()
                                        .gap_1()
                                        .pt_1()
                                        .child(
                                            Button::new("ssh-add-campus")
                                                .small()
                                                .outline()
                                                .icon(IconName::Plus)
                                                .label("Campus")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.add_ssh_profile("campus", cx);
                                                })),
                                        )
                                        .child(
                                            Button::new("ssh-add-runpod")
                                                .small()
                                                .ghost()
                                                .icon(IconName::Plus)
                                                .label("RunPod")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.add_ssh_profile("runpod", cx);
                                                })),
                                        )
                                        .child(
                                            Button::new("ssh-add-vast")
                                                .small()
                                                .ghost()
                                                .icon(IconName::Plus)
                                                .label("Vast.ai")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.add_ssh_profile("vast", cx);
                                                })),
                                        ),
                                )
                                .when(!self.settings.ssh_profiles.is_empty(), |col| {
                                    col.child(v_flex().w_full().pt_2().children(
                                        self.settings.ssh_profiles.iter().enumerate().map(
                                            |(idx, p)| {
                                                h_flex()
                                                    .w_full()
                                                    .py_2()
                                                    .justify_between()
                                                    .items_center()
                                                    .border_t_1()
                                                    .border_color(theme.border.opacity(0.35))
                                                    .child(
                                                        h_flex()
                                                            .gap_2()
                                                            .items_baseline()
                                                            .min_w_0()
                                                            .child(
                                                                div()
                                                                    .text_xs()
                                                                    .font_weight(FontWeight::MEDIUM)
                                                                    .text_color(theme.foreground)
                                                                    .truncate()
                                                                    .child(p.name.clone()),
                                                            )
                                                            .child(
                                                                div()
                                                                    .font_family(
                                                                        theme
                                                                            .mono_font_family
                                                                            .clone(),
                                                                    )
                                                                    .text_size(px(11.))
                                                                    .text_color(
                                                                        theme.muted_foreground,
                                                                    )
                                                                    .truncate()
                                                                    .child(format!(
                                                                        "{}@{}:{}",
                                                                        p.username,
                                                                        p.host,
                                                                        p.ssh_port
                                                                    )),
                                                            ),
                                                    )
                                                    .child(
                                                        Button::new(("ssh-del", idx))
                                                            .xsmall()
                                                            .ghost()
                                                            .icon(IconName::Delete)
                                                            .on_click(cx.listener(
                                                                move |this, _, _, cx| {
                                                                    this.remove_ssh_profile(
                                                                        idx, cx,
                                                                    );
                                                                },
                                                            )),
                                                    )
                                            },
                                        ),
                                    ))
                                }),
                        ),
                ),
            )
    }
}

fn section_block(title: &str, theme: &gpui_kit::component::theme::Theme) -> gpui_kit::Div {
    v_flex()
        .w_full()
        .pb_6()
        .gap_3()
        .border_b_1()
        .border_color(theme.border.opacity(0.35))
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.foreground.opacity(0.85))
                .child(title.to_string()),
        )
}

fn setting_row(
    label: &str,
    control: impl IntoElement,
    theme: &gpui_kit::component::theme::Theme,
) -> gpui_kit::Div {
    h_flex()
        .w_full()
        .gap_3()
        .items_center()
        .child(
            div()
                .w(px(110.))
                .flex_none()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(label.to_string()),
        )
        .child(div().flex_1().min_w_0().child(control))
}

fn labeled_field(
    label: &str,
    control: impl IntoElement,
    theme: &gpui_kit::component::theme::Theme,
) -> gpui_kit::Div {
    v_flex()
        .flex_1()
        .min_w_0()
        .gap(px(4.))
        .child(
            div()
                .text_size(px(11.))
                .text_color(theme.muted_foreground)
                .child(label.to_string()),
        )
        .child(control)
}
