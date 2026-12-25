use std::time::Instant;

use gpui_kit::{
    AnyElement, App, Bounds, DispatchPhase, Element, ElementId, GlobalElementId, Hitbox,
    HitboxBehavior, InspectorElementId, IntoElement, LayoutId, Pixels, ScrollDelta, ScrollEvent,
    Window,
};

/// Exponential decay time constant (seconds) for smooth mouse-wheel scrolling.
/// ~32 ms feels crisp and responsive while eliminating discrete wheel jumps.
const SMOOTH_TAU_SECS: f64 = 0.032;

/// Snap threshold (pixels) below which the remaining scroll finishes immediately.
const STOP_EPSILON_PX: f64 = 1.0;

/// Clamped frame delta bounds (seconds) so tab switches never cause huge jumps.
const MIN_DT_SECS: f64 = 0.001;
const MAX_DT_SECS: f64 = 0.05;

/// Upper bound on queued scroll distance (pixels) to prevent runaway inertia.
const MAX_REMAINING_PX: f64 = 3200.0;

/// Exponential-decay smooth scroll interpolator for discrete wheel events.
///
/// Touchpad / precision pixel streams (`ScrollDelta::Pixels`) should bypass this
/// animator and call [`Self::cancel`] so native momentum is preserved without lag.
#[derive(Debug, Default)]
pub struct SmoothScrollAnimator {
    remaining_x: f64,
    remaining_y: f64,
    last_tick: Option<Instant>,
    scheduled: bool,
}

impl SmoothScrollAnimator {
    /// Creates an idle animator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Queues a discrete pixel delta for smooth interpolation.
    ///
    /// Reversing direction immediately cancels leftover inertia on that axis.
    pub fn push_delta(&mut self, dx: f64, dy: f64, now: Instant) {
        if dx.abs() > f64::EPSILON {
            if self.remaining_x * dx < 0.0 {
                self.remaining_x = dx.clamp(-MAX_REMAINING_PX, MAX_REMAINING_PX);
            } else {
                self.remaining_x =
                    (self.remaining_x + dx).clamp(-MAX_REMAINING_PX, MAX_REMAINING_PX);
            }
        }
        if dy.abs() > f64::EPSILON {
            if self.remaining_y * dy < 0.0 {
                self.remaining_y = dy.clamp(-MAX_REMAINING_PX, MAX_REMAINING_PX);
            } else {
                self.remaining_y =
                    (self.remaining_y + dy).clamp(-MAX_REMAINING_PX, MAX_REMAINING_PX);
            }
        }
        if self.has_remaining() && self.last_tick.is_none() {
            self.last_tick = Some(now);
        }
    }

    /// Advances one frame at `now` and returns the `(dx, dy)` pixel step to apply.
    pub fn step(&mut self, now: Instant) -> (f64, f64) {
        if !self.has_remaining() {
            self.last_tick = None;
            return (0.0, 0.0);
        }

        let dt = self.last_tick.map_or(1.0 / 60.0, |prev| {
            now.saturating_duration_since(prev)
                .as_secs_f64()
                .clamp(MIN_DT_SECS, MAX_DT_SECS)
        });
        self.last_tick = Some(now);

        let alpha = if dt >= 0.04 {
            1.0
        } else {
            let base = 1.0 - (-dt / SMOOTH_TAU_SECS).exp();
            if dt > 0.025 {
                (base * 2.0).min(1.0)
            } else {
                base
            }
        };
        let step_x = advance_axis(&mut self.remaining_x, alpha);
        let step_y = advance_axis(&mut self.remaining_y, alpha);

        if !self.has_remaining() {
            self.last_tick = None;
        }

        (step_x, step_y)
    }

    /// Clears leftover vertical scroll (e.g. when clamped at top or bottom).
    pub fn clear_y(&mut self) {
        self.remaining_y = 0.0;
        if !self.has_remaining() {
            self.last_tick = None;
        }
    }

    /// Cancels all queued scroll animation immediately.
    pub fn cancel(&mut self) {
        self.remaining_x = 0.0;
        self.remaining_y = 0.0;
        self.last_tick = None;
    }

    /// Returns `true` if there is still scroll distance left to animate.
    pub fn has_remaining(&self) -> bool {
        self.remaining_x.abs() > 0.0 || self.remaining_y.abs() > 0.0
    }

    /// Marks the next-frame callback as scheduled; returns `false` if already scheduled.
    pub fn mark_scheduled(&mut self) -> bool {
        if self.scheduled {
            false
        } else {
            self.scheduled = true;
            true
        }
    }

    /// Clears the scheduled flag when the next-frame callback runs.
    pub fn clear_scheduled(&mut self) {
        self.scheduled = false;
    }
}

fn advance_axis(remaining: &mut f64, alpha: f64) -> f64 {
    if remaining.abs() <= STOP_EPSILON_PX {
        let step = *remaining;
        *remaining = 0.0;
        step
    } else {
        let step = *remaining * alpha;
        *remaining -= step;
        step
    }
}

/// Extracts discrete mouse-wheel pixel deltas from a [`ScrollEvent`].
///
/// Returns `None` for precision pixel streams (`ScrollDelta::Pixels`) so native
/// trackpad scrolling passes through directly without double-smoothing.
pub fn discrete_wheel_pixel_delta(event: &ScrollEvent, line_height: Pixels) -> Option<(f64, f64)> {
    match event.delta {
        ScrollDelta::Lines(_) => {
            let delta = event.delta.pixel_delta(line_height);
            let dx = f64::from(f32::from(delta.x));
            let dy = f64::from(f32::from(delta.y));
            if dx.abs() > f64::EPSILON || dy.abs() > f64::EPSILON {
                Some((dx, dy))
            } else {
                None
            }
        }
        ScrollDelta::Pixels(_) => None,
    }
}

type ScrollCaptureCallback = Box<dyn Fn(&ScrollEvent, &mut Window, &mut App)>;

/// Transparent GPUI wrapper that intercepts [`ScrollEvent`] during `DispatchPhase::Capture`
/// without affecting child layout, hover, click, or text-selection hitboxes.
pub struct SmoothScrollCapture {
    child: AnyElement,
    on_scroll: Option<ScrollCaptureCallback>,
}

impl SmoothScrollCapture {
    /// Wraps `child` with a capture-phase scroll listener.
    pub fn new(
        child: impl IntoElement,
        on_scroll: impl Fn(&ScrollEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        Self {
            child: child.into_any_element(),
            on_scroll: Some(Box::new(on_scroll)),
        }
    }
}

impl Element for SmoothScrollCapture {
    type RequestLayoutState = ();
    type PrepaintState = Hitbox;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        (self.child.request_layout(window, cx), ())
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) -> Hitbox {
        let hitbox = window.insert_hitbox(bounds, HitboxBehavior::Normal);
        self.child.prepaint(window, cx);
        hitbox
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        _: &mut (),
        hitbox: &mut Hitbox,
        window: &mut Window,
        cx: &mut App,
    ) {
        if let Some(on_scroll) = self.on_scroll.take() {
            let hitbox = hitbox.clone();
            window.on_mouse_event(move |event: &ScrollEvent, phase, window, cx| {
                if phase == DispatchPhase::Capture && hitbox.should_handle_scroll(window) {
                    on_scroll(event, window, cx);
                }
            });
        }
        self.child.paint(window, cx);
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::SmoothScrollAnimator;

    #[test]
    fn smooth_scroll_converges_to_exact_target_distance() {
        let mut anim = SmoothScrollAnimator::new();
        let t0 = Instant::now();
        anim.push_delta(0.0, -120.0, t0);
        assert!(anim.has_remaining());

        let mut total_y = 0.0;
        let mut now = t0;
        for _ in 0..80 {
            if !anim.has_remaining() {
                break;
            }
            now += Duration::from_millis(16);
            let (dx, dy) = anim.step(now);
            assert_eq!(dx, 0.0);
            assert!(dy <= 0.0);
            total_y += dy;
        }

        assert!(
            !anim.has_remaining(),
            "animator should settle in <80 frames"
        );
        assert!(
            (total_y - (-120.0)).abs() < 1e-6,
            "total scrolled distance should match input delta, got {total_y}"
        );
    }

    #[test]
    fn smooth_scroll_reversing_direction_cancels_previous_inertia() {
        let mut anim = SmoothScrollAnimator::new();
        let t0 = Instant::now();
        anim.push_delta(0.0, -200.0, t0);
        let (_, first_step) = anim.step(t0 + Duration::from_millis(16));
        assert!(first_step < 0.0);

        anim.push_delta(0.0, 60.0, t0 + Duration::from_millis(32));
        let (_, reverse_step) = anim.step(t0 + Duration::from_millis(48));
        assert!(reverse_step > 0.0);
    }

    #[test]
    fn smooth_scroll_cancel_and_clear_stop_immediately() {
        let mut anim = SmoothScrollAnimator::new();
        let t0 = Instant::now();
        anim.push_delta(0.0, -80.0, t0);
        anim.clear_y();
        assert!(!anim.has_remaining());

        anim.push_delta(30.0, -50.0, t0);
        anim.cancel();
        assert!(!anim.has_remaining());
        assert_eq!(anim.step(t0 + Duration::from_millis(16)), (0.0, 0.0));
    }
}
