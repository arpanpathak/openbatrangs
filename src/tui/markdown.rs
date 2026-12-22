//! # Markdown to terminal rows
//!
//! Answers, reasoning and tool output are Markdown. [`markdown_lines`] parses
//! the text with pulldown-cmark and draws it as styled rows that fit a given
//! width: headings, bold, italics, strikethrough, inline code, bullet and
//! numbered lists (nested too), block quotes, links (text underlined, the URL
//! dimmed after it), horizontal rules, tables, maths, and fenced code
//! highlighted by syntect.
//!
//! Every row is already wrapped, so the number of rows is the height on
//! screen. With `highlight` off, code is left plain; the rows hold the same
//! text and wrap the same way, which makes a cheap height measurement.
//!
//! Maths arrives as LaTeX and is rewritten into Unicode by [`super::math`].
//! Tables are laid out to the available width: columns keep their natural
//! width while the table fits, shrink once it does not, and wrap their cells
//! inside the column instead of being cut mid-border.
//!
//! ## References
//!
//! - CommonMark: <https://spec.commonmark.org/0.31.2/>
//! - pulldown-cmark: <https://docs.rs/pulldown-cmark/>

use super::chat::code_lines;
use super::math::render as render_math;
use super::text::{spans_text, spans_width, wrap_spans, wrap_spans_words};
use crate::terminal_text::strip_ansi;
use pulldown_cmark::{Alignment, CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

/// Draw `text` as Markdown rows at most `width` cells wide.
pub(super) fn markdown_lines(text: &str, width: usize, highlight: bool) -> Vec<Line<'static>> {
    // Escape codes go before parsing, so that none is split across events
    // and every row is wrapped at its drawn width.
    let text = strip_ansi(text);

    let options = Options::ENABLE_TABLES
        | Options::ENABLE_STRIKETHROUGH
        | Options::ENABLE_TASKLISTS
        | Options::ENABLE_MATH
        | Options::ENABLE_FOOTNOTES;
    let mut writer = MarkdownWriter::new(width, highlight);

    for event in Parser::new_ext(&text, options) {
        writer.event(event);
    }

    writer.finish()
}

/// One level of an open list.
struct ListLevel {
    /// Number of the next item; `None` for a bullet list.
    next_number: Option<u64>,
    /// Width of this level's item marker, so wrapped rows line up.
    marker_width: usize,
}

/// A fenced or indented code block being collected.
#[derive(Default)]
struct CodeBuffer {
    /// Language hint after the opening fence.
    lang: String,
    /// The code so far.
    text: String,
}

/// A table being collected: rows of cells of styled spans.
#[derive(Default)]
struct TableBuffer {
    /// Finished rows; the first is the header.
    rows: Vec<Vec<Vec<Span<'static>>>>,
    /// Cells of the row being read.
    row: Vec<Vec<Span<'static>>>,
    /// Alignment of each column, from the header separator row.
    alignments: Vec<Alignment>,
}

/// A link being read.
#[derive(Default)]
struct OpenLink {
    /// Where the link points.
    url: String,
    /// Number of spans on the current line before the link text began.
    first_span: usize,
}

/// Turns pulldown-cmark events into wrapped, styled rows.
struct MarkdownWriter {
    /// Width of a row, in cells.
    width: usize,
    /// Whether code is highlighted.
    highlight: bool,
    /// Finished rows.
    rows: Vec<Line<'static>>,
    /// Spans of the line being written.
    spans: Vec<Span<'static>>,
    /// Inline styles in effect, innermost last.
    styles: Vec<Style>,
    /// Number of open block quotes.
    quote_depth: usize,
    /// Open lists, outermost first.
    lists: Vec<ListLevel>,
    /// Marker for the first row of the current list item, until it is written.
    item_marker: Option<String>,
    /// The code block being collected.
    code: Option<CodeBuffer>,
    /// The table being collected; empty outside a table.
    table: TableBuffer,
    /// Open links, innermost last.
    links: Vec<OpenLink>,
}

impl MarkdownWriter {
    /// A writer with no rows yet.
    fn new(width: usize, highlight: bool) -> Self {
        Self {
            width: width.max(1),
            highlight,
            rows: Vec::new(),
            spans: Vec::new(),
            styles: Vec::new(),
            quote_depth: 0,
            lists: Vec::new(),
            item_marker: None,
            code: None,
            table: TableBuffer::default(),
            links: Vec::new(),
        }
    }

    /// Handle one parser event.
    fn event(&mut self, event: Event<'_>) {
        match event {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Text(text) | Event::Html(text) | Event::InlineHtml(text) => self.text(&text),
            Event::InlineMath(math) => self.inline_math(&math),
            Event::DisplayMath(math) => self.display_math(&math),
            Event::Code(code) => self.inline_code(&code),
            Event::FootnoteReference(name) => self.text(&format!("[{name}]")),
            Event::SoftBreak | Event::HardBreak => self.flush_line(),
            Event::Rule => self.rule(),
            Event::TaskListMarker(checked) => self.task_marker(checked),
        }
    }

    /// Handle the start of a block or an inline style.
    fn start(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Heading { level, .. } => self.styles.push(heading_style(level)),
            Tag::BlockQuote(_kind) => self.start_quote(),
            Tag::CodeBlock(kind) => self.start_code(kind),
            Tag::List(first_number) => self.start_list(first_number),
            Tag::Item => self.start_item(),
            Tag::Emphasis => self
                .styles
                .push(Style::new().add_modifier(Modifier::ITALIC)),
            Tag::Strong => self.styles.push(Style::new().add_modifier(Modifier::BOLD)),
            Tag::Strikethrough => self
                .styles
                .push(Style::new().add_modifier(Modifier::CROSSED_OUT)),
            Tag::Link { dest_url, .. } => self.start_link(dest_url.to_string()),
            Tag::Table(alignments) => self.start_table(alignments),
            Tag::TableHead | Tag::TableRow => self.start_row(),
            // Paragraphs, images, footnotes, HTML and other containers need no
            // setup: their text arrives as text events.
            _other => {}
        }
    }

    /// Handle the end of a block or an inline style.
    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph => self.end_block(),
            TagEnd::Heading(_level) => self.end_heading(),
            TagEnd::BlockQuote(_kind) => self.end_quote(),
            TagEnd::CodeBlock => self.end_code(),
            TagEnd::List(_ordered) => self.end_list(),
            TagEnd::Item => self.flush_line(),
            TagEnd::Emphasis | TagEnd::Strong | TagEnd::Strikethrough => self.end_style(),
            TagEnd::Link => self.end_link(),
            TagEnd::Table => self.end_table(),
            TagEnd::TableHead | TagEnd::TableRow => self.end_row(),
            TagEnd::TableCell => self.end_cell(),
            // Other containers end without extra rows.
            _other => {}
        }
    }

    /// The combined inline style in effect.
    fn style(&self) -> Style {
        self.styles
            .iter()
            .fold(Style::default(), |combined, style| combined.patch(*style))
    }

    /// Add text: into the open code block, else as styled spans, one line per
    /// newline.
    fn text(&mut self, text: &str) {
        if let Some(code) = &mut self.code {
            code.text.push_str(text);
            return;
        }

        self.styled_text(text);
    }

    /// Add text in the current style; a newline ends the line.
    fn styled_text(&mut self, text: &str) {
        let style = self.style();
        let text = text.replace('\t', "    ");

        for (index, piece) in text.split('\n').enumerate() {
            self.break_line_before(index);
            self.spans.push(Span::styled(piece.to_string(), style));
        }
    }

    /// End the line before every piece of a text but the first.
    fn break_line_before(&mut self, piece_index: usize) {
        if piece_index > 0 {
            self.flush_line();
        }
    }

    /// Add inline code.
    fn inline_code(&mut self, code: &str) {
        let style = self.style().patch(Style::new().fg(Color::Yellow));

        self.spans.push(Span::styled(code.to_string(), style));
    }

    /// Add inline maths: LaTeX becomes Unicode, toned apart from the prose.
    fn inline_math(&mut self, source: &str) {
        let style = self.style().patch(math_style());

        self.spans.push(Span::styled(render_math(source), style));
    }

    /// Write display maths as its own centred block, blank rows around it.
    fn display_math(&mut self, source: &str) {
        self.flush_line();
        self.blank_row();

        for row in render_math(source).split('\n') {
            self.push_centred(row);
        }

        self.blank_row();
    }

    /// Add one centred row, wrapped to the room beside the prefix.
    fn push_centred(&mut self, text: &str) {
        let prefix = self.line_prefix(false);
        let room = self.width.saturating_sub(spans_width(&prefix));

        for row in wrap_spans(vec![Span::styled(text.to_string(), math_style())], room) {
            let padding = room.saturating_sub(spans_width(&row)) / 2;

            self.rows.push(Line::from(
                [prefix.clone(), vec![Span::raw(" ".repeat(padding))], row].concat(),
            ));
        }
    }

    /// Add a task-list checkbox.
    fn task_marker(&mut self, checked: bool) {
        let marker = TASK_MARKERS[usize::from(checked)];

        self.spans.push(Span::raw(marker));
    }

    /// A horizontal rule across the whole width.
    fn rule(&mut self) {
        self.flush_line();

        let rule = "─".repeat(self.width);
        self.rows.push(Line::from(Span::styled(
            rule,
            Style::new().fg(Color::DarkGray),
        )));
        self.blank_row();
    }

    /// End a paragraph: write its last line and leave a blank row.
    fn end_block(&mut self) {
        self.flush_line();
        self.blank_row();
    }

    /// End a heading: drop its style and leave a blank row.
    fn end_heading(&mut self) {
        self.flush_line();
        self.styles.pop();
        self.blank_row();
    }

    /// Drop the innermost inline style.
    fn end_style(&mut self) {
        self.styles.pop();
    }

    /// Open a block quote.
    fn start_quote(&mut self) {
        self.flush_line();
        self.quote_depth += 1;
    }

    /// Close a block quote.
    fn end_quote(&mut self) {
        self.flush_line();
        self.quote_depth = self.quote_depth.saturating_sub(1);
        self.blank_row();
    }

    /// Start collecting a code block.
    fn start_code(&mut self, kind: CodeBlockKind<'_>) {
        self.flush_line();

        self.code = Some(CodeBuffer {
            lang: code_language(&kind),
            text: String::new(),
        });
    }

    /// Write the collected code block, indented by two cells.
    fn end_code(&mut self) {
        let code = self.code.take().unwrap_or_default();

        for line in code_lines(&code.text, &code.lang, self.highlight) {
            let prefix = self.line_prefix(false);
            self.push_wrapped(prefix.clone(), prefix, indented(line));
        }

        self.blank_row();
    }

    /// Open a list.
    fn start_list(&mut self, first_number: Option<u64>) {
        self.flush_line();

        self.lists.push(ListLevel {
            next_number: first_number,
            marker_width: 2,
        });
    }

    /// Close a list; the outermost list leaves a blank row.
    fn end_list(&mut self) {
        self.flush_line();
        self.lists.pop();

        if self.lists.is_empty() {
            self.blank_row();
        }
    }

    /// Start a list item: its first row gets a bullet or a number.
    fn start_item(&mut self) {
        self.flush_line();

        self.item_marker = self.lists.last_mut().map(item_marker);
    }

    /// Open a link: its text is underlined.
    fn start_link(&mut self, url: String) {
        self.styles
            .push(Style::new().add_modifier(Modifier::UNDERLINED));
        self.links.push(OpenLink {
            url,
            first_span: self.spans.len(),
        });
    }

    /// Close a link: the URL follows its text, dimmed, unless the text is
    /// the URL itself.
    fn end_link(&mut self) {
        self.styles.pop();

        let link = self.links.pop().unwrap_or_default();
        self.add_link_url(link);
    }

    /// Add the URL after the link text, unless the text is the URL itself.
    fn add_link_url(&mut self, link: OpenLink) {
        let link_text = self.spans.get(link.first_span..).map(spans_text);
        if link_text.as_deref() == Some(link.url.as_str()) {
            return;
        }

        let url_style = Style::new().fg(Color::DarkGray);
        self.spans
            .push(Span::styled(format!(" ({})", link.url), url_style));
    }

    /// Start collecting a table with the alignments of its columns.
    fn start_table(&mut self, alignments: Vec<Alignment>) {
        self.flush_line();
        self.table = TableBuffer {
            alignments,
            ..TableBuffer::default()
        };
    }

    /// Start a table row.
    fn start_row(&mut self) {
        self.table.row.clear();
    }

    /// Move the spans written since the cell began into the row.
    fn end_cell(&mut self) {
        let cell = std::mem::take(&mut self.spans);

        self.table.row.push(cell);
    }

    /// Finish a table row.
    fn end_row(&mut self) {
        let row = std::mem::take(&mut self.table.row);

        self.table.rows.push(row);
    }

    /// Write the collected table, laid out to the available width.
    fn end_table(&mut self) {
        let table = std::mem::take(&mut self.table);
        let columns = table.rows.iter().map(Vec::len).max().unwrap_or(0);

        // A table always has a header row; this only guards malformed input.
        if columns == 0 {
            return;
        }

        let prefix = self.line_prefix(false);
        let available = self.width.saturating_sub(spans_width(&prefix));
        let budget = available.saturating_sub(TABLE_FRAME + TABLE_COLUMN_FRAME * columns);

        if budget < TABLE_MIN_COLUMN * columns {
            // Too little room per column for a readable grid, so give each
            // row its fields on their own lines instead.
            self.push_stacked_table(&table);
            self.blank_row();
            return;
        }

        let widths = fit_widths(&column_widths(&table.rows, columns), budget);

        for spans in table_rows(&table, &widths) {
            self.rows.push(Line::from([prefix.clone(), spans].concat()));
        }

        self.blank_row();
    }

    /// Write a table too narrow for a grid as one `Header: value` line per
    /// field, with the header row naming the fields.
    fn push_stacked_table(&mut self, table: &TableBuffer) {
        let headers = table.rows.first().cloned().unwrap_or_default();

        for (index, row) in table.rows.iter().enumerate().skip(1) {
            if index > 1 {
                self.blank_row();
            }

            for (column, cell) in row.iter().enumerate() {
                let label = headers
                    .get(column)
                    .map(|header| spans_text(header))
                    .filter(|label| !label.is_empty())
                    .unwrap_or_else(|| format!("Column {}", column + 1));
                let mut spans = vec![Span::styled(
                    format!("{label}: "),
                    Style::new().fg(Color::Cyan),
                )];

                spans.extend(cell.iter().cloned());

                let first_prefix = self.line_prefix(true);
                let rest_prefix = self.line_prefix(false);
                self.push_wrapped_words(first_prefix, rest_prefix, spans);
            }
        }
    }

    /// Write the current line, wrapped, with the quote and list prefixes.
    fn flush_line(&mut self) {
        if self.spans.is_empty() {
            return;
        }

        let spans = std::mem::take(&mut self.spans);
        let first_prefix = self.line_prefix(true);
        let rest_prefix = self.line_prefix(false);

        self.push_wrapped_words(first_prefix, rest_prefix, spans);
    }

    /// The prefix of a row: quote bars, list indentation, and the item
    /// marker when `is_first_row` of an item.
    fn line_prefix(&mut self, is_first_row: bool) -> Vec<Span<'static>> {
        let quote = Span::styled(
            "│ ".repeat(self.quote_depth),
            Style::new().fg(Color::DarkGray),
        );
        let outer_indent: usize = self
            .lists
            .iter()
            .rev()
            .skip(1)
            .map(|level| level.marker_width)
            .sum();
        let marker = self.marker_for_row(is_first_row);

        vec![
            quote,
            Span::raw(" ".repeat(outer_indent)),
            Span::styled(marker, Style::new().fg(Color::Cyan)),
        ]
    }

    /// The item marker for the first row of an item, spaces of the same
    /// width for any other row inside a list.
    fn marker_for_row(&mut self, is_first_row: bool) -> String {
        let marker = self.item_marker.take().filter(|_marker| is_first_row);
        let current_width = self.lists.last().map_or(0, |level| level.marker_width);

        marker.unwrap_or_else(|| " ".repeat(current_width))
    }

    /// Wrap `spans` to the room left after the prefix and add the rows.
    fn push_wrapped(
        &mut self,
        first_prefix: Vec<Span<'static>>,
        rest_prefix: Vec<Span<'static>>,
        spans: Vec<Span<'static>>,
    ) {
        self.push_wrapped_with(first_prefix, rest_prefix, spans, wrap_spans);
    }

    /// Like [`Self::push_wrapped`], but breaking between words where it can.
    fn push_wrapped_words(
        &mut self,
        first_prefix: Vec<Span<'static>>,
        rest_prefix: Vec<Span<'static>>,
        spans: Vec<Span<'static>>,
    ) {
        self.push_wrapped_with(first_prefix, rest_prefix, spans, wrap_spans_words);
    }

    /// Add `spans` wrapped by `wrap`, with a prefix for the first and the
    /// remaining rows.
    fn push_wrapped_with(
        &mut self,
        first_prefix: Vec<Span<'static>>,
        rest_prefix: Vec<Span<'static>>,
        spans: Vec<Span<'static>>,
        wrap: fn(Vec<Span<'static>>, usize) -> Vec<Vec<Span<'static>>>,
    ) {
        let room = self.width.saturating_sub(spans_width(&rest_prefix));

        for (index, row) in wrap(spans, room).into_iter().enumerate() {
            let prefix = row_prefix(index, &first_prefix, &rest_prefix);
            self.rows.push(Line::from([prefix, row].concat()));
        }
    }

    /// Add a blank row, unless there are no rows yet or the last is blank.
    fn blank_row(&mut self) {
        let last_is_blank = self.rows.last().is_none_or(|row| row.width() == 0);

        if !last_is_blank {
            self.rows.push(Line::default());
        }
    }

    /// Every row, without trailing blank rows.
    fn finish(mut self) -> Vec<Line<'static>> {
        self.flush_line();

        while self.rows.last().is_some_and(|row| row.width() == 0) {
            self.rows.pop();
        }

        self.rows
    }
}

/// Checkbox text for an open task (`false`) and a done task (`true`).
const TASK_MARKERS: [&str; 2] = ["[ ] ", "[x] "];

/// The prefix for row `index` of a wrapped line.
fn row_prefix(
    index: usize,
    first_prefix: &[Span<'static>],
    rest_prefix: &[Span<'static>],
) -> Vec<Span<'static>> {
    match index {
        0 => first_prefix.to_vec(),
        _ => rest_prefix.to_vec(),
    }
}

/// A code line indented by two cells.
fn indented(line: Vec<Span<'static>>) -> Vec<Span<'static>> {
    [vec![Span::raw("  ")], line].concat()
}

/// The style of a heading: the top levels stand out the most.
fn heading_style(level: HeadingLevel) -> Style {
    let bold = Style::new().add_modifier(Modifier::BOLD);

    match level {
        HeadingLevel::H1 => bold.fg(Color::Magenta).add_modifier(Modifier::UNDERLINED),
        HeadingLevel::H2 => bold.fg(Color::Cyan),
        HeadingLevel::H3 | HeadingLevel::H4 | HeadingLevel::H5 | HeadingLevel::H6 => bold,
    }
}

/// The language hint of a code block; none for an indented block.
fn code_language(kind: &CodeBlockKind<'_>) -> String {
    match kind {
        CodeBlockKind::Fenced(lang) => lang.split_whitespace().next().unwrap_or("").to_string(),
        CodeBlockKind::Indented => String::new(),
    }
}

/// The marker of the next item at `level`: a bullet, or the next number.
/// The level remembers the marker's width, so wrapped rows line up.
fn item_marker(level: &mut ListLevel) -> String {
    let marker = match level.next_number {
        Some(number) => format!("{number}. "),
        None => "• ".to_string(),
    };

    level.next_number = level.next_number.map(|number| number + 1);
    level.marker_width = marker.chars().count();

    marker
}

/// The width of each table column: its widest cell, never below one cell.
fn column_widths(rows: &[Vec<Vec<Span<'static>>>], columns: usize) -> Vec<usize> {
    (0..columns)
        .map(|column| column_width(rows, column))
        .collect()
}

/// The width of the widest cell in `column`.
fn column_width(rows: &[Vec<Vec<Span<'static>>>], column: usize) -> usize {
    rows.iter()
        .filter_map(|row| row.get(column))
        .map(|cell| spans_width(cell))
        .max()
        .unwrap_or(0)
        .max(1)
}

/// `natural` widths cut down to `budget` cells, taking a cell at a time from
/// whichever column is widest, so the columns stay in proportion and none
/// drops below one cell.
fn fit_widths(natural: &[usize], budget: usize) -> Vec<usize> {
    let mut widths = natural.to_vec();
    let mut total: usize = widths.iter().sum();

    while total > budget {
        let widest = widths
            .iter()
            .enumerate()
            .filter(|(_column, width)| **width > 1)
            .max_by_key(|(column, width)| (**width, std::cmp::Reverse(*column)))
            .map(|(column, _width)| column);

        let Some(column) = widest else { break };

        widths[column] -= 1;
        total -= 1;
    }

    widths
}

/// The table as lines: a top border, each row (wrapped inside its columns),
/// the rule under the header, and a bottom border.
fn table_rows(table: &TableBuffer, widths: &[usize]) -> Vec<Vec<Span<'static>>> {
    let mut lines = vec![border(widths, '┌', '┬', '┐')];

    for (index, row) in table.rows.iter().enumerate() {
        lines.extend(row_lines(row, widths, &table.alignments));
        lines.extend(header_rule(index, widths));
    }

    lines.push(border(widths, '└', '┴', '┘'));
    lines
}

/// One table row: as many lines as its tallest wrapped cell, each padded and
/// aligned, with a border bar between the columns.
fn row_lines(
    row: &[Vec<Span<'static>>],
    widths: &[usize],
    alignments: &[Alignment],
) -> Vec<Vec<Span<'static>>> {
    let cells: Vec<Vec<Vec<Span<'static>>>> = widths
        .iter()
        .enumerate()
        .map(|(column, width)| {
            let cell = row.get(column).cloned().unwrap_or_default();

            wrap_spans_words(cell, *width)
        })
        .collect();
    let height = cells.iter().map(Vec::len).max().unwrap_or(1);
    let bar = Span::styled("│", Style::new().fg(Color::DarkGray));
    let empty: Vec<Span<'static>> = Vec::new();

    (0..height)
        .map(|line| {
            let mut spans = vec![bar.clone()];

            for (column, width) in widths.iter().enumerate() {
                let segment = cells[column].get(line).unwrap_or(&empty);

                spans.push(Span::raw(" "));
                spans.extend(aligned(segment, *width, alignment(alignments, column)));
                spans.push(Span::raw(" "));
                spans.push(bar.clone());
            }

            spans
        })
        .collect()
}

/// `segment` padded to `width`, aligned as the column header asked.
fn aligned(segment: &[Span<'static>], width: usize, alignment: Alignment) -> Vec<Span<'static>> {
    let slack = width.saturating_sub(spans_width(segment));
    let (left, right) = match alignment {
        Alignment::Right => (slack, 0),
        Alignment::Center => (slack / 2, slack - slack / 2),
        Alignment::None | Alignment::Left => (0, slack),
    };

    let mut spans = Vec::new();

    if left > 0 {
        spans.push(Span::raw(" ".repeat(left)));
    }

    spans.extend_from_slice(segment);

    if right > 0 {
        spans.push(Span::raw(" ".repeat(right)));
    }

    spans
}

/// The alignment of `column`, defaulting to left for a table that gave none.
fn alignment(alignments: &[Alignment], column: usize) -> Alignment {
    alignments.get(column).copied().unwrap_or(Alignment::None)
}

/// The rule under the header row; nothing under the other rows.
fn header_rule(row_index: usize, widths: &[usize]) -> Option<Vec<Span<'static>>> {
    (row_index == 0).then(|| border(widths, '├', '┼', '┤'))
}

/// A horizontal table border with the given corner and joint characters.
fn border(widths: &[usize], left: char, joint: char, right: char) -> Vec<Span<'static>> {
    let segments: Vec<String> = widths.iter().map(|width| "─".repeat(width + 2)).collect();
    let line = format!("{left}{}{right}", segments.join(&joint.to_string()));

    vec![Span::styled(line, Style::new().fg(Color::DarkGray))]
}

/// The style of maths: a tint of its own, and no italics, because some
/// terminals draw italic as reverse video.
fn math_style() -> Style {
    Style::new().fg(Color::LightCyan)
}

/// Cells a table row spends before its first column, and after its last.
const TABLE_FRAME: usize = 1;

/// Cells each column spends besides its content: two spaces and one bar.
const TABLE_COLUMN_FRAME: usize = 3;

/// Narrowest column worth drawing as a grid; below it a table is written as
/// one `Header: value` line per field instead.
const TABLE_MIN_COLUMN: usize = 8;

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;

    /// The text of every row.
    fn texts(lines: &[Line<'static>]) -> Vec<String> {
        lines.iter().map(|line| spans_text(&line.spans)).collect()
    }

    /// The style of the first span whose text contains `needle`.
    fn style_of(lines: &[Line<'static>], needle: &str) -> Option<Style> {
        lines
            .iter()
            .flat_map(|line| line.spans.iter())
            .find(|span| span.content.contains(needle))
            .map(|span| span.style)
    }

    #[test]
    fn headings_and_inline_styles_are_styled() -> anyhow::Result<()> {
        let lines = markdown_lines(
            "# Title\n\n## Part\n\n### Small\n\n**bold** *italic* ~~gone~~ `code`",
            40,
            true,
        );

        assert_eq!(texts(&lines)[0], "Title");
        assert_eq!(texts(&lines)[1], "");
        let title = style_of(&lines, "Title").context("title")?;
        assert_eq!(title.fg, Some(Color::Magenta));
        assert_eq!(
            style_of(&lines, "Part").context("part")?.fg,
            Some(Color::Cyan)
        );
        assert!(
            style_of(&lines, "Small")
                .context("small")?
                .add_modifier
                .contains(Modifier::BOLD)
        );
        assert!(
            style_of(&lines, "bold")
                .context("bold")?
                .add_modifier
                .contains(Modifier::BOLD)
        );
        assert!(
            style_of(&lines, "italic")
                .context("it")?
                .add_modifier
                .contains(Modifier::ITALIC)
        );
        assert!(
            style_of(&lines, "gone")
                .context("gone")?
                .add_modifier
                .contains(Modifier::CROSSED_OUT)
        );
        assert_eq!(
            style_of(&lines, "code").context("code")?.fg,
            Some(Color::Yellow)
        );

        Ok(())
    }

    #[test]
    fn nested_lists_are_indented_and_numbered() {
        let lines = markdown_lines(
            "1. one\n2. two\n   - inner\n   - [x] done\n\n- last",
            40,
            true,
        );

        assert_eq!(
            texts(&lines),
            [
                "1. one",
                "2. two",
                "   • inner",
                "   • [x] done",
                "",
                "• last"
            ]
        );
    }

    #[test]
    fn wrapped_list_rows_line_up_under_the_text() {
        let lines = markdown_lines("- abcdefgh", 6, true);

        assert_eq!(texts(&lines), ["• abcd", "  efgh"]);
    }

    #[test]
    fn quotes_rules_links_and_breaks() {
        let text = "> quoted\n> more\n\n---\n\n[docs](https://a.b) and <https://c.d>\n\n<b>raw</b>\n\nx[^1]\n\n[^1]: note";
        let lines = markdown_lines(text, 40, true);
        let rows = texts(&lines);

        assert_eq!(rows[0], "│ quoted");
        assert_eq!(rows[1], "│ more");
        assert_eq!(rows[3], "─".repeat(40));
        assert!(
            rows.iter()
                .any(|row| row == "docs (https://a.b) and https://c.d")
        );
        assert!(rows.iter().any(|row| row.contains("<b>raw</b>")));
        assert!(rows.iter().any(|row| row.contains("x[1]")));
        assert!(
            style_of(&lines, "docs")
                .is_some_and(|style| style.add_modifier.contains(Modifier::UNDERLINED))
        );
    }

    #[test]
    fn fenced_code_is_highlighted_and_indented() {
        let lines = markdown_lines("```rust\nfn main() {}\n```\n\n    indented", 40, true);
        let rows = texts(&lines);

        assert_eq!(rows[0], "  fn main() {}");
        assert!(lines[0].spans.len() > 3, "the code line is highlighted");
        assert_eq!(rows[2], "  indented");
    }

    #[test]
    fn plain_and_highlighted_rows_hold_the_same_text() {
        let text = "Intro\n\n```python\ndef f(x):\n\treturn x * 2  # a long comment here\n```";

        let highlighted = markdown_lines(text, 16, true);
        let plain = markdown_lines(text, 16, false);

        assert_eq!(texts(&highlighted), texts(&plain));
    }

    #[test]
    fn inline_math_becomes_unicode_without_its_delimiters() -> anyhow::Result<()> {
        let lines = markdown_lines(
            "Wilson: $\\hat{p} \\pm 1.96\\sqrt{\\hat{p}(1-\\hat{p})/n}$ and $x^2 + y_i$.",
            60,
            true,
        );

        assert_eq!(
            texts(&lines),
            ["Wilson: p\u{0302} ± 1.96√(p\u{0302}(1-p\u{0302})/n) and x² + yᵢ."]
        );
        assert_eq!(
            style_of(&lines, "p\u{0302}").context("maths")?.fg,
            Some(Color::LightCyan)
        );

        Ok(())
    }

    #[test]
    fn display_math_is_centred_between_blank_rows() {
        let lines = markdown_lines("before\n\n$$\\frac{a}{b}$$\n\nafter", 21, true);

        assert_eq!(
            texts(&lines),
            ["before", "", "         a/b", "", "after"],
            "a/b centred in 21 cells"
        );
    }

    #[test]
    fn math_wraps_to_the_width_and_keeps_its_style() {
        let lines = markdown_lines("$a + b + c + d + e$", 6, true);

        assert!(lines.iter().all(|line| line.width() <= 6));
        assert_eq!(texts(&lines).concat().replace(' ', ""), "a+b+c+d+e");
        assert!(
            lines
                .iter()
                .flat_map(|line| line.spans.iter())
                .filter(|span| !span.content.is_empty())
                .all(|span| span.style.fg == Some(Color::LightCyan))
        );
    }

    #[test]
    fn tables_get_borders_and_padded_cells() {
        let lines = markdown_lines("| a | bb |\n|---|---|\n| ccc | d |", 40, true);

        assert_eq!(
            texts(&lines),
            [
                "┌─────┬────┐",
                "│ a   │ bb │",
                "├─────┼────┤",
                "│ ccc │ d  │",
                "└─────┴────┘",
            ]
        );
    }

    #[test]
    fn a_table_wider_than_the_row_fits_and_keeps_its_frame() {
        let table =
            "| Characteristic | Requirement ID |\n|---|---|\n| Functional suitability | REQ-001 |";

        for width in [24, 32, 40, 80, 120] {
            let lines = markdown_lines(table, width, true);
            let rows = texts(&lines);
            let grid_width = rows[0].chars().count();

            assert!(rows[0].starts_with('┌'), "width {width} is a grid");
            assert!(
                lines.iter().all(|line| line.width() <= width),
                "no row is wider than {width}"
            );
            assert!(lines.iter().all(|line| line.width() == grid_width));
            assert!(rows[0].ends_with('┐'));
            assert!(rows[rows.len() - 1].ends_with('┘'));
            assert!(rows.iter().any(|row| row.starts_with('│')));
            assert!(
                rows.iter()
                    .filter(|row| row.starts_with('│'))
                    .all(|row| row.ends_with('│') && row.matches('│').count() == 3)
            );
        }

        // With room to spare the cells keep their words whole.
        let rows = texts(&markdown_lines(table, 80, true));

        assert!(
            rows.iter()
                .any(|row| row.contains("Functional suitability"))
        );
        assert!(rows.iter().any(|row| row.contains("REQ-001")));
    }

    #[test]
    fn a_table_too_narrow_for_any_grid_never_draws_a_border() {
        let table =
            "| Characteristic | Requirement ID |\n|---|---|\n| Functional suitability | REQ-001 |";
        let rows = texts(&markdown_lines(table, 20, true));

        assert!(rows.iter().all(|row| row.chars().count() <= 20));
        assert!(rows.iter().all(|row| !row.contains('│')));
        assert!(rows.iter().any(|row| row.starts_with("Characteristic:")));
        assert!(rows.iter().any(|row| row.starts_with("Requirement ID:")));
    }

    #[test]
    fn a_cell_word_wider_than_its_column_keeps_every_character() {
        let table = "| id | note |\n|---|---|\n| REQ-001-ALPHA-LONG-IDENTIFIER | ok |";
        let lines = markdown_lines(table, 32, true);

        let cells: String = texts(&lines)
            .iter()
            .filter_map(|row| row.split('│').nth(1))
            .flat_map(|cell| cell.chars())
            .filter(|ch| !ch.is_whitespace())
            .collect();

        assert!(lines.iter().all(|line| line.width() <= 32));
        assert_eq!(cells, "idREQ-001-ALPHA-LONG-IDENTIFIER");
    }

    #[test]
    fn column_alignment_is_honoured() {
        let table = "| left | centre | right |\n|:--|:-:|--:|\n| a | b | 1 |";

        let rows = texts(&markdown_lines(table, 40, true));

        assert_eq!(rows[1], "│ left │ centre │ right │");
        assert_eq!(rows[3], "│ a    │   b    │     1 │");
    }

    #[test]
    fn a_table_too_narrow_for_a_grid_lists_its_fields() {
        let table = "| Kind | Check |\n|---|---|\n| Unit | Test |\n| Trip | Review |";

        assert_eq!(
            texts(&markdown_lines(table, 18, true)),
            [
                "Kind: Unit",
                "Check: Test",
                "",
                "Kind: Trip",
                "Check: Review"
            ]
        );
    }

    #[test]
    fn a_stacked_field_without_a_header_gets_a_column_label() {
        let table = "| Kind | |\n|---|---|\n| Unit | Test |";

        assert_eq!(
            texts(&markdown_lines(table, 18, true)),
            ["Kind: Unit", "Column 2: Test"]
        );
    }

    #[test]
    fn an_html_block_keeps_its_lines() {
        let lines = markdown_lines("<div>\nhi\n</div>", 40, true);

        assert_eq!(texts(&lines)[..3], ["<div>", "hi", "</div>"]);
    }

    #[test]
    fn soft_breaks_keep_lines_and_empty_text_has_no_rows() {
        let lines = markdown_lines("one\ntwo", 40, true);

        assert_eq!(texts(&lines), ["one", "two"]);
        assert!(markdown_lines("", 40, true).is_empty());
        assert!(markdown_lines("$x$", 40, true).len() == 1);
    }
}
