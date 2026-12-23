//! # Chat scrolling and scrollbar hit-testing
//!
//! The transcript is drawn from a vertical offset in rows. Keeping the scroll
//! math in one small module means it can be tested in isolation and the rest
//! of the TUI does not need to reason about row arithmetic.
//!
//! Two input paths feed this module:
//!
//! - Keyboard: `PageUp`/`PageDown` scroll by a full viewport; the mouse wheel
//!   scrolls by a smaller `CHAT_SCROLL_STEP`.
//! - Mouse: clicking or dragging the scrollbar maps the pointer row to a
//!   proportional offset in the wrapped content.
//!
//! ## References
//!
//! - Ratatui `Paragraph::scroll`: <https://docs.rs/ratatui/latest/ratatui/widgets/struct.Paragraph.html>
//! - Ratatui `Scrollbar`/`ScrollbarState`: <https://docs.rs/ratatui/latest/ratatui/widgets/struct.Scrollbar.html>

use super::ScrollMode;
use super::app::App;
use crate::constants::tui::{BLOCK_LOAD_CHUNK, CHAT_SCROLL_STEP};
use ratatui::layout::Rect;

/// Width of the transcript text in a chat area `area_width` cells wide: the
/// scrollbar column and the gap before it are left out.
pub(super) fn chat_text_width(area_width: u16) -> usize {
    (area_width as usize).saturating_sub(2).max(1)
}

/// Number of text rows in the chat area.
pub(super) fn chat_visible_height(area: Rect) -> usize {
    area.height as usize
}

impl App {
    /// Scroll the chat by `delta` wrapped rows.
    ///
    /// Scrolling always switches to [`ScrollMode::Manual`], starting from
    /// the row the view shows, and never goes past the bottom. When the user
    /// scrolls up past the top of the blocks in memory, older blocks are
    /// loaded from the session file and the offset resets to the top of them.
    /// Scrolling down past the bottom loads newer blocks the same way.
    pub(super) fn scroll_chat(&mut self, delta: i32) {
        self.sync_transcript_scroll();
        self.leave_follow_mode();

        if self.reaches_unloaded_history(delta) {
            // Rows loaded above renumber transcript rows the selection names.
            if self.selection_pane == super::selection::SelectionPane::Transcript {
                self.selection = None;
            }
            self.transcript.load_older(BLOCK_LOAD_CHUNK);
            self.chat_scroll_offset = 0;
            return;
        }

        let next = (self.chat_scroll_offset as i64 + i64::from(delta)).max(0) as usize;
        self.chat_scroll_offset = next.min(self.max_chat_scroll());
        self.load_newer_at_bottom(delta);
    }

    /// Switch to [`ScrollMode::Manual`]. In follow mode the view shows the
    /// bottom row, so manual scrolling starts from there.
    fn leave_follow_mode(&mut self) {
        if self.scroll_mode == ScrollMode::Follow {
            self.chat_scroll_offset = self.max_chat_scroll();
        }

        self.scroll_mode = ScrollMode::Manual;
    }

    /// Whether scrolling by `delta` passes the top while older blocks wait on disk.
    fn reaches_unloaded_history(&self, delta: i32) -> bool {
        scrolls_past_top(self.chat_scroll_offset, delta) && self.transcript.has_older()
    }

    /// Load newer blocks when a scroll down reached the bottom while newer
    /// blocks wait on disk.
    fn load_newer_at_bottom(&mut self, delta: i32) {
        let is_at_bottom = self.chat_scroll_offset >= self.max_chat_scroll();

        if matches!(
            (delta > 0, is_at_bottom, self.transcript.has_newer()),
            (true, true, true)
        ) {
            self.transcript.load_newer(BLOCK_LOAD_CHUNK);
            self.sync_transcript_scroll();
        }
    }

    /// The largest scroll offset: the transcript height minus the rows on
    /// screen. Without a measured chat area the whole height counts.
    pub(super) fn max_chat_scroll(&mut self) -> usize {
        let area = self.last_chat_area.unwrap_or_default();
        let total_rows = self.transcript.layout(chat_text_width(area.width));

        total_rows.saturating_sub(chat_visible_height(area))
    }

    /// Scroll by one full viewport page (`PageUp`/`PageDown`).
    ///
    /// The page height is the height of the chat area. If the area has not
    /// been measured yet, fall back to the wheel step.
    pub(super) fn scroll_chat_page(&mut self, direction: i32) {
        let visible_height = self
            .last_chat_area
            .map(|area| chat_visible_height(area).max(1))
            .unwrap_or(CHAT_SCROLL_STEP);
        let delta = (visible_height as i32).saturating_mul(direction);

        self.scroll_chat(delta);
    }

    /// Handle clicks/drags on the chat scrollbar.
    ///
    /// # Returns
    ///
    /// `true` when the event landed on the scrollbar and was consumed.
    pub(super) fn handle_scrollbar_click(&mut self, column: u16, row: u16) -> bool {
        let clicked_area = self
            .last_chat_area
            .filter(|area| is_on_scrollbar(*area, column, row));

        let Some(area) = clicked_area else {
            return false;
        };

        self.scroll_to_track_row(area, (row - area.y) as usize);

        true
    }

    /// Jump to the offset that `track_row` (counted from the top of the
    /// scrollbar track) stands for, in proportion to the wrapped content.
    fn scroll_to_track_row(&mut self, area: Rect, track_row: usize) {
        let visible_height = chat_visible_height(area).max(1);
        let content_height = self.transcript.layout(chat_text_width(area.width));
        let max_scroll = content_height.saturating_sub(visible_height);

        let track_height = visible_height.saturating_sub(1).max(1) as f64;
        let ratio = track_row as f64 / track_height;
        let offset = ((max_scroll as f64 * ratio).round() as usize).min(max_scroll);

        self.scroll_mode = scroll_mode_at(offset, max_scroll);
        self.chat_scroll_offset = offset;
    }
}

/// Whether moving from `offset` by `delta` rows scrolls up to or past the top.
fn scrolls_past_top(offset: usize, delta: i32) -> bool {
    delta < 0 && offset as i32 + delta <= 0
}

/// Whether the cell at `column`, `row` lies on the scrollbar track of `area`.
fn is_on_scrollbar(area: Rect, column: u16, row: u16) -> bool {
    column == area.x + area.width.saturating_sub(1) && is_inside_track(area, row)
}

/// Whether `row` lies inside `area`.
pub(super) fn is_inside_track(area: Rect, row: u16) -> bool {
    row >= area.y && row < area.y + area.height
}

/// Follow new output when the offset is at the bottom, otherwise stay put.
fn scroll_mode_at(offset: usize, max_scroll: usize) -> ScrollMode {
    if offset >= max_scroll {
        return ScrollMode::Follow;
    }

    ScrollMode::Manual
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::sync::{Arc, Mutex};

    fn test_app() -> App {
        let cli = crate::cli::Cli::parse_from(["openbatrangs"]);
        App::new(&cli, Arc::new(Mutex::new(None)))
    }

    /// An app scrolled by hand to the top of `count` notices, one row each.
    fn app_with_notices(count: usize) -> App {
        let mut app = test_app();

        for index in 0..count {
            app.notice(format!("line {index}"));
        }

        app.scroll_mode = ScrollMode::Manual;
        app
    }

    /// An app with 200 notices in an 80 by 40 chat area, following the output.
    fn app_following_200_notices() -> App {
        let mut app = app_with_notices(200);
        app.last_chat_area = Some(Rect::new(0, 0, 80, 40));
        app.scroll_mode = ScrollMode::Follow;

        app
    }

    #[test]
    fn the_first_scroll_up_moves_from_the_bottom_not_from_the_top() {
        let mut app = app_following_200_notices();
        let bottom = app.max_chat_scroll();

        app.scroll_chat(-3);

        assert!(bottom > 3);
        assert_eq!(app.chat_scroll_offset, bottom - 3);
        assert_eq!(app.scroll_mode, ScrollMode::Manual);
    }

    #[test]
    fn scrolling_down_stops_at_the_bottom() {
        let mut app = app_following_200_notices();
        let bottom = app.max_chat_scroll();

        app.scroll_chat(-50);
        for _step in 0..200 {
            app.scroll_chat(5);
        }

        assert_eq!(app.chat_scroll_offset, bottom);

        app.scroll_chat(-5);

        assert_eq!(app.chat_scroll_offset, bottom - 5);
    }

    #[test]
    fn scroll_chat_negative_delta_does_not_go_below_zero() {
        let mut app = test_app();
        app.chat_scroll_offset = 0;
        app.scroll_chat(-5);
        assert_eq!(app.chat_scroll_offset, 0);
        assert_eq!(app.scroll_mode, ScrollMode::Manual);
    }

    #[test]
    fn scroll_chat_positive_delta_increases_offset() {
        let mut app = app_with_notices(50);
        app.chat_scroll_offset = 0;
        app.scroll_chat(10);
        assert_eq!(app.chat_scroll_offset, 10);
    }

    #[test]
    fn scroll_chat_always_sets_manual_mode() {
        let mut app = test_app();
        app.scroll_mode = ScrollMode::Follow;
        app.scroll_chat(5);
        assert_eq!(app.scroll_mode, ScrollMode::Manual);
    }

    #[test]
    fn scroll_chat_page_without_measured_area_uses_step() {
        let mut app = app_with_notices(50);
        app.last_chat_area = None;
        app.scroll_chat_page(1);
        // Without measured area, falls back to CHAT_SCROLL_STEP
        assert_eq!(app.chat_scroll_offset, CHAT_SCROLL_STEP);
    }

    #[test]
    fn scroll_chat_page_with_measured_area() {
        let mut app = app_with_notices(50);
        app.last_chat_area = Some(Rect::new(0, 0, 80, 20));
        app.scroll_chat_page(1);
        // The page is the whole area: the chat has no border rows.
        assert_eq!(app.chat_scroll_offset, 20);
    }

    #[test]
    fn scroll_chat_page_up_goes_negative_but_clamped_to_zero() {
        let mut app = test_app();
        app.chat_scroll_offset = 0;
        app.last_chat_area = Some(Rect::new(0, 0, 80, 20));
        app.scroll_chat_page(-1);
        assert_eq!(app.chat_scroll_offset, 0);
    }

    #[test]
    fn handle_scrollbar_click_without_area_returns_false() {
        let mut app = test_app();
        app.last_chat_area = None;
        assert!(!app.handle_scrollbar_click(79, 10));
    }

    #[test]
    fn handle_scrollbar_click_outside_scrollbar_column_returns_false() {
        let mut app = test_app();
        app.last_chat_area = Some(Rect::new(0, 0, 80, 20));
        // Click in the middle of the content, not on the scrollbar
        assert!(!app.handle_scrollbar_click(40, 10));
    }

    #[test]
    fn handle_scrollbar_click_above_the_area_returns_false() {
        let mut app = test_app();
        app.last_chat_area = Some(Rect::new(0, 3, 80, 20));
        let scrollbar_col = 80 - 1;
        // Row 2 is the row above the area, which starts at row 3.
        assert!(!app.handle_scrollbar_click(scrollbar_col, 2));
    }

    #[test]
    fn handle_scrollbar_click_below_the_area_returns_false() {
        let mut app = test_app();
        app.last_chat_area = Some(Rect::new(0, 0, 80, 20));
        let scrollbar_col = 80 - 1;
        // Row 20 is the first row below an area of rows 0 to 19.
        assert!(!app.handle_scrollbar_click(scrollbar_col, 20));
    }

    #[test]
    fn handle_scrollbar_click_inside_track_returns_true() {
        let mut app = test_app();
        // Fill the log with enough content so max_scroll > 0
        for i in 0..50 {
            app.notice(format!("line {i}"));
        }
        app.last_chat_area = Some(Rect::new(0, 0, 80, 20));
        let scrollbar_col = 80 - 1;
        assert!(app.handle_scrollbar_click(scrollbar_col, 10));
        assert_eq!(app.scroll_mode, ScrollMode::Manual);
    }

    #[test]
    fn handle_scrollbar_click_at_bottom_of_track_switches_to_follow() {
        let mut app = test_app();
        // Need content taller than viewport for Follow to kick in
        for i in 0..100 {
            app.notice(format!("line {i}"));
        }
        app.last_chat_area = Some(Rect::new(0, 0, 80, 20));
        let scrollbar_col = 80 - 1;
        // Click at the last row of the track
        assert!(app.handle_scrollbar_click(scrollbar_col, 19));
        // At the bottom of the scrollbar, should be Follow mode
        assert_eq!(app.scroll_mode, ScrollMode::Follow);
    }

    #[test]
    fn scrolling_up_past_the_top_loads_older_lines_from_disk() {
        let mut app = test_app();
        app.transcript = crate::tui::transcript::Transcript::new(2);
        for index in 0..5 {
            app.notice(format!("line {index}"));
        }
        app.scroll_mode = ScrollMode::Manual;
        app.chat_scroll_offset = 3;

        app.scroll_chat(-3);

        assert_eq!(app.chat_scroll_offset, 0);
        assert!(app.transcript.text().starts_with("line 0"));
        assert!(app.transcript.has_newer());

        app.last_chat_area = Some(Rect::new(0, 0, 40, 3));
        app.scroll_chat(5);

        assert!(app.transcript.text().starts_with("line 3"));
        assert!(!app.transcript.has_newer());
    }

    #[test]
    fn handle_scrollbar_click_with_offset_area() {
        let mut app = test_app();
        for i in 0..50 {
            app.notice(format!("line {i}"));
        }
        // Area offset from (0,0) to (5,3)
        app.last_chat_area = Some(Rect::new(5, 3, 75, 17));
        let scrollbar_col = 5 + 75 - 1;
        // Row 10 is within the track: rows 3 to 19
        assert!(app.handle_scrollbar_click(scrollbar_col, 10));
    }
}
