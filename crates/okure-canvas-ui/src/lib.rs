#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

//! 120 FPS GPUI infinite pan/zoom Bezier node canvas for Okure.

pub mod canvas_view;
pub mod colors;
pub mod state;

pub use canvas_view::{CanvasView, CanvasViewEvent};
pub use colors::{
    CanvasPalette, category_accent, contrast_ratio, port_color, relative_luminance,
    status_badge_bg, status_color,
};
pub use okure_canvas::{
    CanvasExecEvent, CanvasGraph, CodegenTarget, Edge, EdgeId, NodeCategory, NodeId, NodePreview,
    NodeSpec, NodeStatus, NodeTemplate, PortDirection, PortSpec, PortType, PreflightReport,
};
pub use state::{
    CanvasViewportState, DEFAULT_NODE_WIDTH, EXPAND_ROW_HEIGHT, GRID_SPACING_WORLD,
    MAX_COLLAPSED_PARAMS, MAX_ZOOM, MIN_INLINE_PARAM_ZOOM, MIN_ZOOM, NODE_BOTTOM_PADDING,
    NODE_HEADER_HEIGHT, NODE_PREVIEW_HEIGHT, PARAM_ROW_HEIGHT, PARAM_SECTION_GAP,
    PARAM_VALUE_SPLIT, PORT_DRAW_RADIUS_WORLD, PORT_HIT_RADIUS_WORLD, PORT_ROW_HEIGHT, ParamHit,
    ParamWidgetAction, PendingWire, PortHit, WorldRect, bezier_control_points,
    expand_toggle_rect_world, find_port_anchor_world, format_param_value, input_port_anchor_world,
    is_path_param_key, node_bounds_world, node_bounds_world_expanded,
    node_bounds_world_with_footer, node_header_run_rect_world, node_size_world,
    node_size_world_expanded, node_size_world_with_footer, ordered_node_param_keys,
    output_port_anchor_world, param_enum_choices, param_row_rect_world, param_section_top_world,
    param_value_rect_world, parse_inline_param_value, pretty_param_label,
    preview_section_top_world, snap_world_pos, step_numeric_value, visible_param_keys,
};

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use okure_canvas::{NodeCatalog, classical_ml_starter};

    use super::*;

    const ALL_PORT_TYPES: [PortType; 8] = [
        PortType::Dataset,
        PortType::Preprocessor,
        PortType::Model,
        PortType::Metrics,
        PortType::TokenDataset,
        PortType::LoRAAdapter,
        PortType::RlEnv,
        PortType::RlAgent,
    ];

    const ALL_STATUSES: [NodeStatus; 4] = [
        NodeStatus::Idle,
        NodeStatus::Running,
        NodeStatus::Done,
        NodeStatus::Error,
    ];

    #[test]
    fn colors_cover_all_port_types_with_distinct_high_contrast() {
        for is_dark in [true, false] {
            let palette = CanvasPalette::for_theme(is_dark);
            let mut unique_colors = HashSet::new();

            for port_type in ALL_PORT_TYPES {
                let c = port_color(port_type, is_dark);
                assert!(unique_colors.insert(c), "duplicate color for {port_type:?}");
                let ratio = contrast_ratio(c, palette.canvas_bg);
                assert!(
                    ratio >= 3.5,
                    "low contrast ({ratio:.2}) for {port_type:?} (dark={is_dark})"
                );
            }
            assert_eq!(unique_colors.len(), ALL_PORT_TYPES.len());
        }
    }

    #[test]
    fn colors_cover_all_statuses_and_text_with_contrast() {
        for is_dark in [true, false] {
            let palette = CanvasPalette::for_theme(is_dark);
            let mut unique_status = HashSet::new();
            for status in ALL_STATUSES {
                let fg = status_color(status, is_dark);
                let bg = status_badge_bg(status, is_dark);
                assert!(unique_status.insert(fg));
                let ratio = contrast_ratio(fg, bg);
                assert!(
                    ratio >= 3.0,
                    "status badge contrast too low ({ratio:.2}) for {status:?} (dark={is_dark})"
                );
            }
            assert_eq!(unique_status.len(), ALL_STATUSES.len());

            let text_ratio = contrast_ratio(palette.text_primary, palette.node_bg);
            assert!(
                text_ratio >= 7.0,
                "primary text contrast too low ({text_ratio:.2}) for dark={is_dark}"
            );
        }
    }

    #[test]
    fn viewport_coordinate_transforms_roundtrip() {
        let mut vp = CanvasViewportState::new();
        vp.pan = [142.5, -38.25];
        vp.set_zoom(1.75);

        let world = [312.0, -84.0];
        let screen = vp.world_to_screen(world);
        let back = vp.screen_to_world(screen);
        assert!((back[0] - world[0]).abs() < 1e-4);
        assert!((back[1] - world[1]).abs() < 1e-4);
    }

    #[test]
    fn viewport_zoom_clamping_and_zoom_at_point_stability() {
        let mut vp = CanvasViewportState::new();
        vp.set_zoom(0.05);
        assert!((vp.zoom - MIN_ZOOM).abs() < f32::EPSILON);
        vp.set_zoom(10.0);
        assert!((vp.zoom - MAX_ZOOM).abs() < f32::EPSILON);

        vp.set_zoom(1.0);
        vp.pan = [120.0, 80.0];
        let anchor_screen = [480.0, 260.0];
        let world_before = vp.screen_to_world(anchor_screen);

        vp.zoom_at_point(anchor_screen, 1.45);
        let world_after_in = vp.screen_to_world(anchor_screen);
        assert!((world_after_in[0] - world_before[0]).abs() < 1e-3);
        assert!((world_after_in[1] - world_before[1]).abs() < 1e-3);

        vp.zoom_at_point(anchor_screen, 0.55);
        let world_after_out = vp.screen_to_world(anchor_screen);
        assert!((world_after_out[0] - world_before[0]).abs() < 1e-3);
        assert!((world_after_out[1] - world_before[1]).abs() < 1e-3);

        // Verify zoom_at_point also clamps cleanly at upper and lower bounds.
        vp.zoom_at_point(anchor_screen, 100.0);
        assert!((vp.zoom - MAX_ZOOM).abs() < f32::EPSILON);
        vp.zoom_at_point(anchor_screen, 0.001);
        assert!((vp.zoom - MIN_ZOOM).abs() < f32::EPSILON);
    }

    #[test]
    fn port_anchor_and_node_hit_testing() {
        let catalog = NodeCatalog::builtin();
        let mut graph = CanvasGraph::new("Hit Test");
        let n1 = graph
            .add_node(
                catalog
                    .instantiate("CsvParquetLoader", [100.0, 200.0])
                    .unwrap(),
            )
            .unwrap();
        let n2 = graph
            .add_node(
                catalog
                    .instantiate("StandardScaler", [400.0, 200.0])
                    .unwrap(),
            )
            .unwrap();

        let mut vp = CanvasViewportState::new();
        vp.pan = [50.0, 30.0];
        vp.set_zoom(1.25);

        let n1_spec = graph.node(n1).unwrap();
        let n1_bounds = node_bounds_world(n1_spec);
        let center_screen = vp.world_to_screen(n1_bounds.center());
        assert_eq!(vp.hit_test_node(&graph, center_screen), Some(n1));

        let out_anchor = output_port_anchor_world(n1_spec, 0).unwrap();
        let out_screen = vp.world_to_screen(out_anchor);
        let hit = vp
            .hit_test_port(&graph, [out_screen[0] + 2.0, out_screen[1] - 2.0])
            .unwrap();
        assert_eq!(hit.node_id, n1);
        assert_eq!(hit.port_id, "data");
        assert_eq!(hit.direction, PortDirection::Output);
        assert_eq!(hit.port_type, PortType::Dataset);

        let n2_spec = graph.node(n2).unwrap();
        let in_anchor = input_port_anchor_world(n2_spec, 0).unwrap();
        let in_screen = vp.world_to_screen(in_anchor);
        let in_hit = vp.hit_test_port(&graph, in_screen).unwrap();
        assert_eq!(in_hit.node_id, n2);
        assert_eq!(in_hit.direction, PortDirection::Input);
    }

    #[test]
    fn pending_wire_validates_types_cycles_and_commits() {
        let catalog = NodeCatalog::builtin();
        let mut graph = CanvasGraph::new("Wire Validation");
        let loader = graph
            .add_node(catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap())
            .unwrap();
        let scaler = graph
            .add_node(catalog.instantiate("StandardScaler", [280.0, 0.0]).unwrap())
            .unwrap();
        let ridge = graph
            .add_node(catalog.instantiate("Ridge", [560.0, 0.0]).unwrap())
            .unwrap();

        let vp = CanvasViewportState {
            pan: [0.0, 0.0],
            zoom: 1.0,
        };

        // Valid Dataset -> Dataset connection
        let start = output_port_anchor_world(graph.node(loader).unwrap(), 0).unwrap();
        let mut wire = PendingWire::new(loader, "data", PortType::Dataset, start);
        let scaler_in = input_port_anchor_world(graph.node(scaler).unwrap(), 0).unwrap();
        wire.update_cursor(&graph, &vp, scaler_in);
        assert!(wire.is_compatible);
        assert!(wire.commit(&mut graph).is_ok());

        // Incompatible Preprocessor -> Dataset connection must be rejected
        let prep_start = output_port_anchor_world(graph.node(scaler).unwrap(), 2).unwrap();
        let mut bad_wire =
            PendingWire::new(scaler, "preprocessor", PortType::Preprocessor, prep_start);
        let ridge_in = input_port_anchor_world(graph.node(ridge).unwrap(), 0).unwrap();
        bad_wire.update_cursor(&graph, &vp, ridge_in);
        assert!(!bad_wire.is_compatible);
        assert!(bad_wire.commit(&mut graph).is_err());

        // Self-loop must be rejected
        assert!(!PendingWire::can_connect(
            &graph, scaler, "data", scaler, "data"
        ));

        // Cycle must be rejected: connect scaler -> ridge, then try creating a cycle
        graph.connect(scaler, "data", ridge, "data").unwrap();
        assert!(!PendingWire::can_connect(
            &graph, ridge, "model", scaler, "data"
        ));
    }

    #[test]
    fn fit_to_graph_centers_and_fits_nodes_within_viewport() {
        let graph = classical_ml_starter();
        let mut vp = CanvasViewportState::new();
        let viewport_size = [1200.0, 720.0];
        let padding = 48.0;
        vp.fit_to_graph(&graph, viewport_size, padding);

        assert!(vp.zoom >= MIN_ZOOM && vp.zoom <= MAX_ZOOM);

        for node in &graph.nodes {
            let rect = node_bounds_world(node);
            let tl = vp.world_to_screen([rect.x, rect.y]);
            let br = vp.world_to_screen([rect.right(), rect.bottom()]);
            assert!(tl[0] >= padding - 1.0, "left edge clipped: {}", tl[0]);
            assert!(tl[1] >= padding - 1.0, "top edge clipped: {}", tl[1]);
            assert!(
                br[0] <= viewport_size[0] - padding + 1.0,
                "right edge clipped: {}",
                br[0]
            );
            assert!(
                br[1] <= viewport_size[1] - padding + 1.0,
                "bottom edge clipped: {}",
                br[1]
            );
        }

        // Empty graph resets cleanly
        let empty = CanvasGraph::new("Empty");
        vp.fit_to_graph(&empty, viewport_size, padding);
        assert_eq!(vp, CanvasViewportState::new());
    }

    #[test]
    fn hit_test_edge_marquee_and_snap_helpers_work() {
        let catalog = NodeCatalog::builtin();
        let mut graph = CanvasGraph::new("Interaction Test");
        let n1 = graph
            .add_node(catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap())
            .unwrap();
        let n2 = graph
            .add_node(catalog.instantiate("StandardScaler", [320.0, 0.0]).unwrap())
            .unwrap();
        let edge_id = graph.connect(n1, "data", n2, "data").unwrap();

        let vp = CanvasViewportState::new();
        let start = output_port_anchor_world(graph.node(n1).unwrap(), 0).unwrap();
        let end = input_port_anchor_world(graph.node(n2).unwrap(), 0).unwrap();
        let mid_world = [(start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5];
        let mid_screen = vp.world_to_screen(mid_world);

        assert_eq!(vp.hit_test_edge(&graph, mid_screen, 8.0), Some(edge_id));
        assert_eq!(
            vp.hit_test_edge(&graph, [mid_screen[0], mid_screen[1] + 80.0], 8.0),
            None
        );

        let tl = vp.world_to_screen([-10.0, -10.0]);
        let br1 = vp.world_to_screen([260.0, 200.0]);
        let br_both = vp.world_to_screen([400.0, 200.0]);
        let boxed = vp.nodes_in_screen_rect(&graph, [tl[0], tl[1], br1[0], br1[1]]);
        assert_eq!(boxed, vec![n1]);
        let both = vp.nodes_in_screen_rect(&graph, [tl[0], tl[1], br_both[0], br_both[1]]);
        assert_eq!(both.len(), 2);

        assert_eq!(snap_world_pos([31.2, -49.8], 20.0), [40.0, -40.0]);
    }

    #[test]
    fn inline_param_hit_testing_stepping_and_parsing_work() {
        let catalog = NodeCatalog::builtin();
        let mut graph = CanvasGraph::new("Inline Params");
        let split_id = graph
            .add_node(catalog.instantiate("TrainTestSplit", [0.0, 0.0]).unwrap())
            .unwrap();
        let loader_id = graph
            .add_node(
                catalog
                    .instantiate("CsvParquetLoader", [340.0, 0.0])
                    .unwrap(),
            )
            .unwrap();

        let vp = CanvasViewportState::new();
        let expanded = HashSet::new();

        // TrainTestSplit has 4 params: test_size (num), shuffle (bool), stratify (bool), random_state (num)
        let split_node = graph.node(split_id).unwrap();
        let (vis, hidden) = visible_param_keys(split_node, false);
        assert_eq!(vis.len(), 4);
        assert_eq!(hidden, 0);
        assert_eq!(vis[0], "test_size");

        // Hit-test minus, center (edit), and plus on test_size row
        let val_rect = param_value_rect_world(split_node, 0);
        let minus_pt = vp.world_to_screen([val_rect.x + 4.0, val_rect.center()[1]]);
        let center_pt = vp.world_to_screen(val_rect.center());
        let plus_pt = vp.world_to_screen([val_rect.right() - 4.0, val_rect.center()[1]]);
        assert_eq!(
            vp.hit_test_param(&graph, &expanded, minus_pt)
                .map(|h| h.action),
            Some(ParamWidgetAction::StepMinus)
        );
        assert_eq!(
            vp.hit_test_param(&graph, &expanded, center_pt)
                .map(|h| h.action),
            Some(ParamWidgetAction::EditText)
        );
        assert_eq!(
            vp.hit_test_param(&graph, &expanded, plus_pt)
                .map(|h| h.action),
            Some(ParamWidgetAction::StepPlus)
        );

        // CsvParquetLoader has 8 params -> collapsed shows 4 + expand toggle
        let loader_node = graph.node(loader_id).unwrap();
        let (loader_vis, loader_hidden) = visible_param_keys(loader_node, false);
        assert_eq!(loader_vis.len(), MAX_COLLAPSED_PARAMS);
        assert_eq!(loader_hidden, 4);
        let toggle_rect = expand_toggle_rect_world(loader_node, false).unwrap();
        let toggle_pt = vp.world_to_screen(toggle_rect.center());
        assert_eq!(
            vp.hit_test_param(&graph, &expanded, toggle_pt)
                .map(|h| h.action),
            Some(ParamWidgetAction::ToggleExpand)
        );

        // Path browse button on CsvParquetLoader's first param ("path")
        let path_rect = param_value_rect_world(loader_node, 0);
        let browse_pt = vp.world_to_screen([path_rect.right() - 4.0, path_rect.center()[1]]);
        assert_eq!(
            vp.hit_test_param(&graph, &expanded, browse_pt)
                .map(|h| h.action),
            Some(ParamWidgetAction::BrowsePath { is_save: false })
        );

        // Stepping & type-preserving parsing
        assert_eq!(
            step_numeric_value(&serde_json::json!(0.2), 1),
            serde_json::json!(0.25)
        );
        assert_eq!(
            step_numeric_value(&serde_json::json!(42), -1),
            serde_json::json!(37)
        );
        assert_eq!(
            parse_inline_param_value("0.35", &serde_json::json!(0.2)),
            serde_json::json!(0.35)
        );
        assert_eq!(
            parse_inline_param_value("[64, 32]", &serde_json::json!([32, 16])),
            serde_json::json!([64, 32])
        );
        assert_eq!(
            parse_inline_param_value("data/train.csv", &serde_json::json!("synthetic")),
            serde_json::json!("data/train.csv")
        );
    }
}
