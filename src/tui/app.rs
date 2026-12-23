//! TUI application state and event handling.

use super::block::BlockContent;
use super::choice::ChoiceState;
use super::provider::ProviderForm;
use super::scroll::{chat_text_width, chat_visible_height, is_inside_track};
use super::selection::{
    ClipboardProgram, Selection, SelectionPane, TextPoint, pipe_text, selected_text,
};
use super::settings::SettingsRow;
use super::stats::{RemoteServer, StatsTable};
use super::transcript::{Focus, RowHit, Transcript};
use super::worker::{forward_job_events, send_event};
use super::{
    ScrollMode, UiEvent, WorkerHistory, extract_path_from_line, open_in_vim, run_agent_worker,
    wrap_text_to_lines,
};
use crate::agent::{AgentEvent, ContextUse, Question, SeenFiles, TextKind, describe_call};
use crate::cli::{
    AgentMode, AgentRunConfig, Cli, ModelPrefs, search_key, searxng_url, user_config_path,
};
use crate::constants::cli::DEFAULT_OLLAMA_URL;
use crate::constants::models::BYTES_PER_GIGABYTE;
use crate::constants::tui::{
    BYTES_PER_KIBIBYTE, CHARS_PER_TOKEN, CHAT_SCROLL_STEP, EDGE_SCROLL_RAMP_TICKS,
    MAX_EDGE_SCROLL_ROWS, MAX_TRANSCRIPT_BLOCKS, SPINNER, STREAM_GAP, TOKEN_RATE_MIN_ELAPSED,
    VIM_TERMINALS,
};
use crate::ollama::{ChatMessage, OllamaClient, OllamaModel, Role};
use crate::perf::{PerfMonitor, ServerPoller, ServerStatsFeed, SystemStats, server_host};
use crossterm::event::{
    KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use ratatui::layout::{Position, Rect};
use ratatui::text::Line;
use serde_json::Value;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

/// Picker popup state: a list of rows, one of them highlighted.
pub(super) struct PickerState {
    /// The rows shown, one per choice.
    pub(super) rows: Vec<String>,
    /// Index of the currently highlighted row.
    pub(super) selected: usize,
    /// What the rows are, and what choosing one does.
    pub(super) purpose: PickerPurpose,
}

/// What a picker chooses.
pub(super) enum PickerPurpose {
    /// A model; each row is a model tag.
    Model,
    /// A provider, or a step of adding one; one choice per row.
    Provider(Vec<ProviderChoice>),
}

/// A row of the provider picker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ProviderChoice {
    /// A provider in the config file, by name.
    Named(String),
    /// Add a provider: ask what kind first.
    Add,
    /// The local Ollama, without writing the config file.
    LocalOllama,
    /// Add the built-in provider with this name; only a key is asked for.
    BuiltIn(&'static str),
    /// Add a server of your own: a name, a URL and a key are asked for.
    Own,
}

impl PickerState {
    /// Highlight the row above the current one.
    fn select_previous(&mut self) {
        self.selected = self.selected.saturating_sub(1);
    }

    /// Highlight the row below the current one, stopping at the last.
    fn select_next(&mut self) {
        self.selected = (self.selected + 1).min(self.rows.len().saturating_sub(1));
    }
}

/// What a confirmation dialog asks about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConfirmationKind {
    /// A file write or shell command the agent wants to run.
    Tool,
    /// Installing a newer openbatrangs release.
    Update,
}

/// Pending confirmation dialog state.
pub(super) struct PendingConfirmation {
    /// Human-readable prompt shown to the user, e.g. `write file 'a.txt'?`.
    pub(super) prompt: String,
    /// Channel to send the user's yes/no answer back to the worker.
    pub(super) response: tokio::sync::oneshot::Sender<bool>,
    /// What the dialog asks about; a refused tool is noted in the chat, a
    /// refused update is not.
    pub(super) kind: ConfirmationKind,
}

/// Mutually exclusive modal overlays.
///
/// Using an enum instead of two independent `Option` fields prevents the picker
/// and the confirmation dialog from being open simultaneously — a state that
/// caused subtle key-dispatch bugs where confirmation keys leaked into the
/// picker or vice versa.
pub(super) enum ActiveModal {
    /// The model picker is open.
    Picker(PickerState),
    /// A tool-confirmation prompt is displayed.
    Confirm(PendingConfirmation),
    /// The settings dialog is open on this row.
    Settings(SettingsRow),
    /// A question from the model with answers to choose from.
    Choice(ChoiceState),
}

/// Where a key press goes, decided by the open modal.
enum KeyTarget {
    /// A key release; terminals with the kitty protocol report one per key.
    Ignored,
    /// The tool-confirmation dialog.
    Confirmation,
    /// The model picker.
    Picker,
    /// The settings dialog.
    Settings,
    /// The dialog of a question with answers to choose from.
    Choice,
    /// The input line.
    Input,
    /// The transcript, focused with Tab.
    Transcript,
}

/// What a background job does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum JobKind {
    /// An agent, plan or chat task the user typed.
    Task,
    /// A `/pull` or `/setup` run.
    Command,
}

/// The background job that runs now.
pub(super) struct RunningJob {
    /// The job's number; only its events reach the transcript.
    pub(super) id: u64,
    /// What the job does.
    pub(super) kind: JobKind,
    /// The spawned job, aborted on Ctrl+C.
    pub(super) handle: JoinHandle<()>,
}

/// Which pane receives keys when no dialog is open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FocusArea {
    /// The input box: keys edit the message.
    Input,
    /// The transcript: arrows move between blocks, Enter folds.
    Transcript,
}

/// What a key press does while the transcript has the focus.
#[derive(Debug, PartialEq)]
enum TranscriptKey {
    /// Cancel the running task (Ctrl+C).
    Cancel,
    /// Focus the part above.
    Up,
    /// Focus the part below.
    Down,
    /// Fold or unfold the focused part (Enter or Space).
    Toggle,
    /// Give the focus back to the input box (Tab or Esc).
    Leave,
    /// Scroll the chat up one page.
    PageUp,
    /// Scroll the chat down one page.
    PageDown,
    /// Do nothing.
    Ignore,
}

/// What a key press does in the input line.
#[derive(Debug, PartialEq)]
enum InputAction {
    /// Cancel the running task and clear the input (Ctrl+C).
    Cancel,
    /// Insert a newline (Ctrl+J, or Enter with Shift, Ctrl or Alt).
    Newline,
    /// Insert a typed character.
    Insert(char),
    /// Delete the character before the cursor.
    Backspace,
    /// Delete the character at the cursor.
    Delete,
    /// Move the cursor one character left.
    Left,
    /// Move the cursor one character right.
    Right,
    /// Move the cursor to the start of the input.
    Home,
    /// Move the cursor to the end of the input.
    End,
    /// Move the cursor to the start of the word before it.
    WordLeft,
    /// Move the cursor to the end of the word after it.
    WordRight,
    /// Delete everything before the cursor.
    DeleteToStart,
    /// Delete everything from the cursor to the end.
    DeleteToEnd,
    /// Delete the word before the cursor.
    DeleteWordBefore,
    /// Previous suggestion or older history entry.
    Up,
    /// Next suggestion or newer history entry.
    Down,
    /// Scroll the chat up one page.
    PageUp,
    /// Scroll the chat down one page.
    PageDown,
    /// Accept the highlighted suggestion, or focus the transcript when
    /// there is none (Tab).
    Complete,
    /// Clear any active transcript selection without touching composed input (Esc).
    ClearSelection,
    /// Submit the input as a task or slash command.
    Submit,
    /// Do nothing. Esc lands here on purpose: it must neither quit the TUI
    /// nor destroy text the user is composing.
    Nothing,
}

/// What a key press does while the tool-confirmation dialog is open.
#[derive(Debug, PartialEq)]
enum ConfirmationKey {
    /// Cancel the whole task (Ctrl+C).
    CancelTask,
    /// Answer the prompt: `true` runs the tool, `false` aborts it.
    Answer(bool),
    /// Leave the dialog open.
    Ignore,
}

/// What a key press does while the model picker is open.
#[derive(Debug, PartialEq)]
enum PickerKey {
    /// Highlight the model above.
    Up,
    /// Highlight the model below.
    Down,
    /// Switch to the highlighted model and close the picker.
    Choose,
    /// Close the picker without changing the model.
    Close,
    /// Leave the picker as it is.
    Ignore,
}

/// Central TUI application state.
///
/// Owns every piece of mutable state the event loop and renderer need: the
/// chat log, input editing buffer, running agent handle, performance monitor,
/// and modal overlays. Keeping all state in one struct lets the event loop
/// borrow it mutably without interior-refcell gymnastics.
///
/// ## References
///
/// - Elm Architecture for UI state: <https://guide.elm-lang.org/architecture/>
pub(super) struct App {
    /// Transcript blocks: a bounded window in memory, the rest on disk.
    pub(super) transcript: Transcript,
    /// Answer text streamed during the current task, saved to the chat
    /// history when the task ends in chat mode.
    pub(super) reply: String,
    /// Which pane receives keys when no dialog is open.
    pub(super) focus_area: FocusArea,
    /// Current text in the input box being composed by the user.
    pub(super) input: String,
    /// Byte offset of the text cursor within `input`.
    pub(super) cursor: usize,
    /// Previously submitted input lines for Up/Down history navigation.
    pub(super) history: Vec<String>,
    /// Index into `history` during navigation, or `None` when not navigating.
    pub(super) history_idx: Option<usize>,
    /// Index of the currently highlighted suggestion in the autocomplete list.
    pub(super) selected: usize,
    /// Whether an agent task or background operation is currently running.
    pub(super) is_running: bool,
    /// Short status label shown in the status bar (e.g. "ready", "running").
    pub(super) status: String,
    /// Description of the current agent action (e.g. "write file 'a.txt'").
    pub(super) last_action: String,
    /// Whether the chat viewport auto-follows new output or preserves scroll.
    pub(super) scroll_mode: ScrollMode,
    /// Vertical scroll offset in wrapped visual rows when in manual scroll mode.
    pub(super) chat_scroll_offset: usize,
    /// Monotonically increasing counter used to cycle through spinner frames.
    pub(super) spinner_frame: u64,
    /// FIFO queue of user tasks waiting to run after the current task
    /// finishes, each with the conversation snapshot to resume from, if any.
    pub(super) task_queue: VecDeque<(String, Option<Vec<Value>>)>,
    /// Conversation history for chat-mode (no tools) interactions.
    pub(super) chat_history: Vec<ChatMessage>,
    /// The currently active modal overlay (picker or confirmation).
    /// Using `Option<ActiveModal>` ensures the two modals cannot overlap.
    pub(super) modal: Option<ActiveModal>,
    /// When `true`, the main event loop exits and the TUI shuts down.
    pub(super) should_quit: bool,
    /// Ollama model tag currently selected, or `None` for auto-selection.
    pub(super) model: Option<String>,
    /// URL of the Ollama server this app is connected to.
    pub(super) server_url: String,
    /// The config file that holds the providers.
    pub(super) config_path: PathBuf,
    /// The provider in use, or `None` when a flag names the server or no
    /// provider is chosen; `/settings` changes are saved to its table.
    pub(super) provider: Option<String>,
    /// The client of a newly chosen provider, until the event loop takes it
    /// and uses it for every later task and command.
    pub(super) switched_client: Option<OllamaClient>,
    /// The step of adding a provider that the next input line answers.
    pub(super) provider_form: Option<ProviderForm>,
    /// Pre-formatted model metadata line (size, params, quant, context).
    pub(super) model_info: Option<String>,
    /// The user's original task prompt, displayed in the banner area.
    pub(super) current_prompt: Option<String>,
    /// Agent task retained when Ctrl+C is followed by corrective steering.
    pub(super) interrupted_task: Option<String>,
    /// Last conversation snapshot from the native agent loop, kept so an
    /// interrupted run resumes with its context instead of starting over.
    pub(super) agent_conversation: Option<Vec<Value>>,
    /// The version of each file the session's agent runs have read or
    /// written, shared with every run so a file read in an earlier task
    /// stays known while it is unchanged on disk.
    pub(super) seen_files: SeenFiles,

    /// Runtime configuration for the agent loop (mode, limits, safety flags).
    pub(super) run_config: AgentRunConfig,
    /// Minimum context window (tokens) the user requires for model selection.
    pub(super) min_context: u64,
    /// When `true`, the app will never auto-pull a model from the registry.
    pub(super) is_auto_pull_disabled: bool,
    /// Whether the live performance panel (GPU/CPU/RAM) is visible.
    pub(super) show_perf: bool,
    /// Whether crossterm mouse capture is active (wheel + scrollbar vs. native select).
    pub(super) mouse_capture: bool,
    /// System performance sampler that reads CPU, RAM, and GPU metrics.
    pub(super) perf: PerfMonitor,
    /// Most recently sampled system and GPU statistics.
    pub(super) system_stats: SystemStats,
    /// The task that polls the model server for its stats, or `None` when
    /// the server runs on this machine. Replacing it stops the old task.
    pub(super) server_poller: Option<ServerPoller>,
    /// Stats published by a model server on another host, or `None` when the
    /// server runs on this machine.
    pub(super) server_feed: Option<ServerStatsFeed>,
    /// Number of characters received in the current streaming response.
    pub(super) stream_chars: u64,
    /// Timestamp of the first chunk in the current streaming response.
    pub(super) stream_started_at: Option<Instant>,
    /// When the current step started waiting for the server's first token;
    /// cleared as soon as any streamed chunk or tool event arrives.
    pub(super) step_waiting_since: Option<Instant>,
    /// Estimated tokens per second based on streaming character rate.
    pub(super) tokens_per_sec: f64,
    /// How full the context window was at the last agent step, or `None`
    /// before the first.
    pub(super) context: Option<ContextUse>,
    /// The background job (agent task, pull or setup) that runs now.
    pub(super) current_task: Option<RunningJob>,
    /// How many jobs this session has started; the newest job's number.
    pub(super) jobs_started: u64,
    /// Last measured chat area rectangle, used for scrollbar and click math.
    pub(super) last_chat_area: Option<Rect>,
    /// Last measured input box rectangle, borders included, used for mouse
    /// text selection inside the input box.
    pub(super) last_input_area: Option<Rect>,
    /// Vertical scroll offset of the input box on the last draw.
    pub(super) input_scroll: u16,
    /// Where the settings dialog was last drawn, borders included, used to
    /// find the row under a click.
    pub(super) last_settings_area: Option<Rect>,
    /// Where the left button went down in the transcript or input box, until
    /// it is released. A press on the scrollbar is not recorded.
    pub(super) press: Option<Press>,
    /// Which pane owns `selection`.
    pub(super) selection_pane: SelectionPane,
    /// Text selected by a left-button drag in `selection_pane`. It stays
    /// highlighted after the release, until the next press.
    pub(super) selection: Option<Selection>,
    /// Direction to scroll while a drag holds the pointer on the top (-1) or
    /// bottom (1) row of the chat, and the cell it holds.
    pub(super) drag_edge: Option<(i32, Position)>,
    /// Ticks the drag has held the pointer on that edge; the edge scroll
    /// speeds up the longer it is held.
    pub(super) drag_edge_ticks: u32,
    /// Program that puts copied text on the desktop clipboard, if any.
    pub(super) desktop_clipboard: Option<ClipboardProgram>,
    /// Text to put on the clipboard before the next frame is drawn.
    pub(super) clipboard: Option<String>,
    /// Characters accumulated in the current rate-measurement window.
    pub(super) rate_window_chars: u64,
    /// Start time of the current rate-measurement window.
    pub(super) rate_window_start: Option<Instant>,
    /// When the last chunk arrived; a longer gap than [`STREAM_GAP`] starts a
    /// new rate window, so time spent running tools is not counted as streaming.
    pub(super) last_chunk_at: Option<Instant>,
    /// Terminal emulators tried, in order, when a clicked file opens in vim.
    pub(super) editor_terminals: &'static [&'static str],
    /// An update question that waits until no other dialog is open.
    pub(super) waiting_update: Option<PendingConfirmation>,
}

impl App {
    /// Create a new `App` with default state from CLI arguments.
    ///
    /// # Parameters
    ///
    /// - `cli`: parsed command-line arguments providing initial model, server URL, etc.
    /// - `tegrastats`: shared buffer for the background `tegrastats` reader thread.
    ///
    /// # Returns
    ///
    /// A fully initialized `App` ready for the event loop.
    pub(super) fn new(cli: &Cli, tegrastats: Arc<Mutex<Option<String>>>) -> Self {
        Self {
            transcript: Transcript::new(MAX_TRANSCRIPT_BLOCKS),
            reply: String::new(),
            focus_area: FocusArea::Input,
            input: String::new(),
            cursor: 0,
            history: Vec::new(),
            history_idx: None,
            selected: 0,
            is_running: false,
            status: "ready".to_string(),
            last_action: String::new(),
            scroll_mode: ScrollMode::Manual,
            chat_scroll_offset: 0,
            spinner_frame: 0,
            task_queue: VecDeque::new(),
            chat_history: Vec::new(),
            modal: None,
            should_quit: false,
            model: cli.model.clone(),
            server_url: DEFAULT_OLLAMA_URL.to_string(),
            config_path: user_config_path(),
            provider: cli.provider.clone(),
            switched_client: None,
            provider_form: None,
            model_info: None,
            current_prompt: None,
            interrupted_task: None,
            agent_conversation: None,
            seen_files: SeenFiles::default(),
            run_config: AgentRunConfig {
                cwd: cli.cwd.clone(),
                max_steps: cli.max_steps,
                temperature: cli.temperature,
                think: !cli.is_thinking_disabled,
                is_read_only: cli.is_read_only,
                should_confirm: true,
                use_sandbox: !cli.is_sandbox_disabled,
                mode: AgentMode::Agent,
                show_thinking: true,
                max_ctx: cli.max_ctx,
                searxng_url: searxng_url(cli),
                search_key: search_key(cli),
            },
            min_context: cli.min_context as u64,
            is_auto_pull_disabled: cli.is_auto_pull_disabled,
            show_perf: true,
            // Mouse capture is ON by default so wheel scrolling and the
            // scrollbar work out of the box. Use /mouse off for native
            // selection/copy without Shift.
            mouse_capture: true,
            perf: PerfMonitor::new(tegrastats),
            system_stats: SystemStats::default(),
            server_poller: None,
            server_feed: None,
            stream_chars: 0,
            stream_started_at: None,
            step_waiting_since: None,
            tokens_per_sec: 0.0,
            context: None,
            current_task: None,
            jobs_started: 0,
            last_chat_area: None,
            last_input_area: None,
            input_scroll: 0,
            last_settings_area: None,
            press: None,
            selection_pane: SelectionPane::Transcript,
            selection: None,
            drag_edge: None,
            drag_edge_ticks: 0,
            desktop_clipboard: None,
            clipboard: None,
            rate_window_chars: 0,
            rate_window_start: None,
            last_chunk_at: None,
            editor_terminals: VIM_TERMINALS,
            waiting_update: None,
        }
    }

    /// Add one chat turn. The context budget decides how much of the
    /// history each request carries.
    pub(super) fn remember_chat(&mut self, message: ChatMessage) {
        self.chat_history.push(message);
    }

    /// True when a tool-confirmation dialog is displayed.
    pub(super) fn is_confirming(&self) -> bool {
        matches!(self.modal, Some(ActiveModal::Confirm(_)))
    }

    /// True when the model picker popup is displayed.
    pub(super) fn is_showing_picker(&self) -> bool {
        matches!(self.modal, Some(ActiveModal::Picker(_)))
    }

    /// Close any active modal overlay without taking any action.
    pub(super) fn close_modal(&mut self) {
        self.modal = None;
    }

    /// Borrow the active picker state, if the model picker is open.
    pub(super) fn picker(&self) -> Option<&PickerState> {
        match &self.modal {
            Some(ActiveModal::Picker(picker)) => Some(picker),
            _ => None,
        }
    }

    /// Mutably borrow the active picker state, if the model picker is open.
    pub(super) fn picker_mut(&mut self) -> Option<&mut PickerState> {
        match &mut self.modal {
            Some(ActiveModal::Picker(picker)) => Some(picker),
            _ => None,
        }
    }

    /// Take the pending confirmation out of the modal, closing it.
    pub(super) fn take_confirmation(&mut self) -> Option<PendingConfirmation> {
        match self.modal.take() {
            Some(ActiveModal::Confirm(pending)) => Some(pending),
            other => {
                self.modal = other;
                None
            }
        }
    }

    /// Open the model picker, replacing any active modal.
    pub(super) fn open_picker(&mut self, models: Vec<String>) {
        self.open_picker_for(models, PickerPurpose::Model);
    }

    /// Open a picker on `rows` for `purpose`, replacing any active modal.
    pub(super) fn open_picker_for(&mut self, rows: Vec<String>, purpose: PickerPurpose) {
        self.modal = Some(ActiveModal::Picker(PickerState {
            rows,
            selected: 0,
            purpose,
        }));
    }

    /// Open a confirmation dialog, replacing any active modal.
    pub(super) fn open_confirmation(
        &mut self,
        prompt: String,
        response: tokio::sync::oneshot::Sender<bool>,
    ) {
        self.modal = Some(ActiveModal::Confirm(PendingConfirmation {
            prompt,
            response,
            kind: ConfirmationKind::Tool,
        }));
    }

    /// Show an update question now, or after the open dialog closes.
    fn on_update_available(
        &mut self,
        prompt: String,
        response: tokio::sync::oneshot::Sender<bool>,
    ) {
        self.waiting_update = Some(PendingConfirmation {
            prompt,
            response,
            kind: ConfirmationKind::Update,
        });

        self.open_waiting_update();
    }

    /// Open the waiting update question when no other dialog is open.
    pub(super) fn open_waiting_update(&mut self) {
        if self.modal.is_some() {
            return;
        }

        self.modal = self.waiting_update.take().map(ActiveModal::Confirm);
    }

    /// The panel's model line: the model, the mode, the generation speed and
    /// the server, such as `model: qwen2.5-coder:7b · size: 4.7 GB · mode:
    /// agent · speed:  42.0 tok/s · server: http://localhost:11434`. The server
    /// comes last, so a narrow screen cuts its address, not the speed.
    pub(super) fn model_info_line(&self) -> String {
        let mode = mode_name(self.run_config.mode);
        let model = self
            .model_info
            .clone()
            .unwrap_or_else(|| format!("model: {}", self.model.as_deref().unwrap_or("auto")));

        format!(
            "{model} · mode: {mode} · speed: {:>5.1} tok/s · server: {}",
            self.tokens_per_sec, self.server_url
        )
    }

    /// Re-query the server for the current model's metadata and update
    /// `model_info`. With no model chosen, an OpenAI-compatible server's
    /// first listed model becomes the model, as it is the one model
    /// selection would run; Ollama's choice waits for the first task.
    ///
    /// # Parameters
    ///
    /// - `client`: client used to fetch the installed or served models.
    pub(super) async fn refresh_model_info(&mut self, client: &OllamaClient) {
        let tags = client.tags().await.unwrap_or_default();

        self.apply_model_info(client.is_openai(), &tags);
    }

    /// Apply a fetched model list to the current client state.
    fn apply_model_info(&mut self, is_openai: bool, tags: &[OllamaModel]) {
        let first_served = tags
            .first()
            .filter(|_model| is_openai)
            .map(|model| model.name.clone());

        self.model = self.model.take().or(first_served);

        let selected = self.model.as_deref();

        if let Some(model) = tags
            .iter()
            .find(|model| Some(model.name.as_str()) == selected)
        {
            self.model_info = Some(model_summary(model));
        }
    }

    /// Apply a background model list when it belongs to the current server.
    fn on_models_loaded(&mut self, server_url: String, is_openai: bool, models: Vec<OllamaModel>) {
        if self.server_url == server_url {
            self.apply_model_info(is_openai, &models);
        }
    }

    /// Show one notice line in the transcript.
    pub(super) fn notice(&mut self, line: String) {
        self.transcript.push_notice(vec![line]);
    }

    /// Show several notice lines in the transcript, as one block.
    pub(super) fn notice_lines(&mut self, lines: Vec<String>) {
        self.transcript.push_notice(lines);
    }

    /// Return the current spinner glyph based on the animation frame counter.
    ///
    /// # Returns
    ///
    /// A static string slice containing the spinner character for the current frame.
    pub(super) fn spinner(&self) -> &'static str {
        SPINNER
            .get((self.spinner_frame as usize) % SPINNER.len())
            .copied()
            .unwrap_or("")
    }

    /// Spawn a background agent task and reset streaming metrics.
    ///
    /// # Parameters
    ///
    /// - `task`: the user's task description to send to the agent.
    /// - `resume`: prior conversation to continue, when the task is a
    ///   correction of an interrupted run.
    /// - `client`: Ollama client for the background worker.
    /// - `tx`: channel for the worker to send UI events back to the event loop.
    pub(super) fn start_task(
        &mut self,
        task: String,
        resume: Option<Vec<Value>>,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        self.is_running = true;
        self.status = "running".to_string();
        self.last_action.clear();
        self.scroll_mode = ScrollMode::Follow;
        self.reset_stream_metrics();
        self.reply.clear();
        self.remember_chat_turn(Role::User, task.clone());

        let resume = resume.or_else(|| self.carried_conversation());
        let prior = WorkerHistory {
            chat: self.chat_history.clone(),
            resume,
            seen_files: self.seen_files.clone(),
        };
        let prefs = ModelPrefs {
            model: self.model.clone(),
            is_auto_pull_disabled: self.is_auto_pull_disabled,
            min_context: self.min_context,
        };
        let job_tx = self.job_sender(tx);
        let worker = run_agent_worker(
            client.clone(),
            self.run_config.clone(),
            self.model.clone(),
            prefs,
            task,
            prior,
            job_tx.clone(),
        );

        let handle = tokio::spawn(async move {
            let result = worker.await;
            send_done(&job_tx, result);
        });

        self.track_job(JobKind::Task, handle);
    }

    /// Number a new job and return the channel it sends its events on. The
    /// events reach the event loop tagged with the job's number.
    pub(super) fn job_sender(
        &mut self,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) -> mpsc::UnboundedSender<UiEvent> {
        self.jobs_started += 1;

        let (job_tx, job_rx) = mpsc::unbounded_channel();
        tokio::spawn(forward_job_events(self.jobs_started, job_rx, tx.clone()));

        job_tx
    }

    /// Keep `handle` as the running job, numbered by the last [`Self::job_sender`].
    pub(super) fn track_job(&mut self, kind: JobKind, handle: JoinHandle<()>) {
        self.current_task = Some(RunningJob {
            id: self.jobs_started,
            kind,
            handle,
        });
    }

    /// Zero the token-rate counters before a new task streams its reply.
    fn reset_stream_metrics(&mut self) {
        self.stream_chars = 0;
        self.stream_started_at = None;
        self.step_waiting_since = Some(Instant::now());
        self.tokens_per_sec = 0.0;
        self.rate_window_chars = 0;
        self.rate_window_start = None;
        self.last_chunk_at = None;
    }

    /// Add a turn to the session's history, in every mode, so a later task
    /// or a change of mode or model keeps the conversation.
    fn remember_chat_turn(&mut self, role: Role, content: String) {
        self.remember_chat(ChatMessage { role, content });
    }

    /// Process a UI event from a background worker (log, chunk, done, pull, confirm).
    ///
    /// # Parameters
    ///
    /// - `event`: the incoming event to handle.
    /// - `client`: Ollama client, used to start queued tasks after completion.
    /// - `tx`: channel for spawning follow-up tasks.
    pub(super) fn handle_event(
        &mut self,
        event: UiEvent,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        match event {
            UiEvent::Log(line) => self.on_log(line),
            UiEvent::Agent(agent_event) => self.on_agent_event(agent_event),
            UiEvent::History(messages) => self.agent_conversation = Some(messages),
            UiEvent::Done(result) => self.on_done(result, client, tx),
            UiEvent::PullDone { name, result } => self.on_pull_done(&name, result, client, tx),
            UiEvent::SetupDone(result) => self.on_setup_done(result, client, tx),
            UiEvent::ModelsLoaded {
                server_url,
                is_openai,
                models,
            } => self.on_models_loaded(server_url, is_openai, models),
            UiEvent::ConfirmRequest { prompt, response } => {
                self.on_confirm_request(prompt, response)
            }
            UiEvent::UpdateAvailable { prompt, response } => {
                self.on_update_available(prompt, response)
            }
            UiEvent::Job { job_id, event } => self.on_job_event(job_id, *event, client, tx),
        }
    }

    /// Handle an event of job `job_id`, unless that job is no longer the
    /// running one: a cancelled job's late events must not reach the
    /// transcript or end the job that runs now.
    fn on_job_event(
        &mut self,
        job_id: u64,
        event: UiEvent,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        if self.running_job_id() != Some(job_id) {
            return;
        }

        self.handle_event(event, client, tx);
    }

    /// The number of the running job, if one runs.
    fn running_job_id(&self) -> Option<u64> {
        self.current_task.as_ref().map(|job| job.id)
    }

    /// Show a worker status line.
    fn on_log(&mut self, line: String) {
        if !line.is_empty() {
            self.notice(line);
        }
    }

    /// Show an agent event in the transcript, and track what it means for
    /// the status bar, the token rate and the chat history.
    fn on_agent_event(&mut self, event: AgentEvent) {
        match &event {
            AgentEvent::Text {
                kind: TextKind::Answer,
                text,
            } => {
                self.step_waiting_since = None;
                self.on_answer_text(text);
            }
            AgentEvent::Text { text, .. } => {
                self.step_waiting_since = None;
                self.measure_text(text);
            }
            AgentEvent::ToolCallProgress {
                name,
                bytes,
                delta_chars,
            } => {
                self.step_waiting_since = None;
                if *delta_chars > 0 {
                    self.measure_chars(*delta_chars as u64);
                }
                self.last_action = format_drafting_action(name, *bytes);
            }
            AgentEvent::ToolCall {
                name, arguments, ..
            } => {
                self.step_waiting_since = None;
                self.last_action = describe_call(name, arguments);
            }
            AgentEvent::AskUser { question } => {
                self.step_waiting_since = None;
                self.on_question(question);
            }
            AgentEvent::StepLimitReached { max_steps } => {
                self.step_waiting_since = None;
                self.on_step_limit(*max_steps);
            }
            AgentEvent::Finished { answer, .. } => {
                self.step_waiting_since = None;
                self.reply = answer.clone();
            }
            AgentEvent::Context(context) => self.context = Some(*context),
            AgentEvent::StepStarted { .. } => {
                self.last_action.clear();
                self.step_waiting_since = Some(Instant::now());
            }
            AgentEvent::TextEnded(_) | AgentEvent::ToolResult { .. } | AgentEvent::Notice(_) => {}
        }

        self.transcript.apply(event);
    }

    /// Count streamed answer text and keep it for the chat history.
    fn on_answer_text(&mut self, text: &str) {
        self.measure_text(text);
        self.reply.push_str(text);
    }

    /// Treat the user's next message as the answer to `question`: it
    /// continues the run, the same way a correction after Ctrl+C does.
    fn on_question(&mut self, question: &Question) {
        let prompt = self.current_prompt.clone().unwrap_or_default();

        self.interrupted_task = Some(format!("{prompt}\n\nYou asked the user: {}", question.text));
        self.open_choice(question);
    }

    /// Keep a run that used every step without an answer, the same way an
    /// interrupted run is kept: the next message continues it with its whole
    /// conversation. The chat history records how the run ended, so later
    /// runs know about it too.
    fn on_step_limit(&mut self, max_steps: usize) {
        self.interrupted_task = self.current_prompt.clone();
        self.reply = format!("The run stopped after {max_steps} steps without a final answer.");
    }

    /// Update the token rate for streamed `text`.
    fn measure_text(&mut self, text: &str) {
        self.measure_chars(text.chars().count() as u64);
    }

    /// Update the token rate for `chunk_chars` streamed characters.
    fn measure_chars(&mut self, chunk_chars: u64) {
        let now = Instant::now();

        self.stream_started_at = self.stream_started_at.or(Some(now));
        self.stream_chars += chunk_chars;

        let window_start = self.rate_window_start_at(now);
        self.rate_window_chars += chunk_chars;
        self.update_token_rate(now, window_start);
    }

    /// Start of the rate-measurement window that a chunk arriving at `now`
    /// belongs to. A first chunk, or one after a pause longer than
    /// [`STREAM_GAP`], opens a new window.
    fn rate_window_start_at(&mut self, now: Instant) -> Instant {
        let resumed = self
            .last_chunk_at
            .is_some_and(|last| now.duration_since(last) > STREAM_GAP);
        self.last_chunk_at = Some(now);

        match (resumed, self.rate_window_start) {
            (false, Some(window_start)) => window_start,
            (true, _) | (false, None) => self.open_rate_window(now),
        }
    }

    /// Open a new rate-measurement window at `now`.
    fn open_rate_window(&mut self, now: Instant) -> Instant {
        self.rate_window_start = Some(now);
        self.rate_window_chars = 0;

        now
    }

    /// Recompute tokens per second once the window is long enough to measure.
    fn update_token_rate(&mut self, now: Instant, window_start: Instant) {
        let elapsed = now.duration_since(window_start).as_secs_f64();

        if elapsed < TOKEN_RATE_MIN_ELAPSED {
            return;
        }

        self.tokens_per_sec = (self.rate_window_chars as f64 / CHARS_PER_TOKEN) / elapsed;
        self.open_rate_window(now);
    }

    /// Finish an agent task: save the reply, log the result, and start the
    /// next queued task.
    fn on_done(
        &mut self,
        result: Result<(), String>,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        self.keep_failed_run(&result);
        self.current_task = None;
        self.transcript.finish_running_step();

        self.save_assistant_reply();
        self.log_task_result(result);

        self.is_running = false;
        self.last_action.clear();
        self.step_waiting_since = None;
        self.start_next_queued_task(client, tx);
    }

    /// Keep an agent run that ended with an error the same way as an
    /// interrupted run, so the next message continues it with its whole
    /// conversation, and record the error in the chat history. It runs
    /// before the job is cleared, while the job still says it was a task.
    fn keep_failed_run(&mut self, result: &Result<(), String>) {
        let Err(error) = result else {
            return;
        };

        self.remember_interrupted_task();

        let note = format!("The run stopped with an error: {error}");
        self.reply = format!("{}\n\n{note}", self.reply).trim_start().to_string();
    }

    /// The previous agent run's conversation, which a new agent task
    /// continues so the model keeps the files it read and the commands it
    /// ran. The context budget drops its oldest turns when it no longer
    /// fits. Chat mode sends the session's messages instead and leaves the
    /// conversation stored.
    fn carried_conversation(&mut self) -> Option<Vec<Value>> {
        if self.run_config.mode == AgentMode::Chat {
            return None;
        }

        self.agent_conversation.take()
    }

    /// Keep the reply in the session's history: the streamed chat reply, or
    /// the agent's final answer.
    fn save_assistant_reply(&mut self) {
        let reply = std::mem::take(&mut self.reply);

        if reply.is_empty() {
            return;
        }

        self.remember_chat_turn(Role::Assistant, reply);
    }

    /// Log how an agent task ended.
    fn log_task_result(&mut self, result: Result<(), String>) {
        match result {
            Ok(()) => self.notice_lines(vec![String::new(), "✅ Agent finished.".to_string()]),
            Err(error) => self.notice(format!("⚠️ {error}")),
        }
    }

    /// Start the oldest queued task, or go idle when the queue is empty.
    fn start_next_queued_task(
        &mut self,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        let Some((next, resume)) = self.task_queue.pop_front() else {
            self.is_running = false;
            self.status = "ready".to_string();
            return;
        };

        self.notice("▶️  Starting next queued task.".to_string());
        self.start_task(next, resume, client, tx);
    }

    /// Finish a `/pull` and tell the user how to use the model.
    fn on_pull_done(
        &mut self,
        name: &str,
        result: Result<(), String>,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        let lines = match result {
            Ok(()) => vec![
                String::new(),
                format!("✅ Model ready: {name}"),
                format!("Now select it with /model {name}"),
            ],
            Err(error) => vec![format!("❌ Failed to pull model '{name}': {error}")],
        };

        self.notice_lines(lines);
        self.finish_background_job(client, tx);
    }

    /// Finish a `/setup` and log its result.
    fn on_setup_done(
        &mut self,
        result: Result<(), String>,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        let lines = match result {
            Ok(()) => vec![String::new(), "✅ Setup finished.".to_string()],
            Err(error) => vec![format!("⚠️ Setup failed: {error}")],
        };

        self.notice_lines(lines);
        self.finish_background_job(client, tx);
    }

    /// Mark a background pull or setup as finished, then start the next
    /// queued task, or go idle when none waits.
    fn finish_background_job(
        &mut self,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        self.current_task = None;
        self.last_action.clear();

        self.start_next_queued_task(client, tx);
    }

    /// Show the worker's yes/no question in the confirmation dialog.
    fn on_confirm_request(&mut self, prompt: String, response: tokio::sync::oneshot::Sender<bool>) {
        self.open_confirmation(prompt, response);
        self.status = "confirm".to_string();
    }

    /// Dispatch a keyboard event to the appropriate handler.
    ///
    /// Confirmation and picker modals intercept keys before the main input
    /// handler.
    ///
    /// # Parameters
    ///
    /// - `key`: the crossterm key event to handle.
    /// - `client`: Ollama client for submitting tasks.
    /// - `tx`: channel for background task communication.
    ///
    /// # Returns
    ///
    /// `true` if the TUI should exit, `false` otherwise.
    pub(super) async fn handle_key(
        &mut self,
        key: KeyEvent,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) -> bool {
        match self.key_target(&key) {
            KeyTarget::Ignored => {}
            KeyTarget::Confirmation => self.handle_confirmation_key(key, client, tx),
            KeyTarget::Picker => self.handle_picker_key(key, client, tx).await,
            KeyTarget::Settings => self.handle_settings_key(key),
            KeyTarget::Choice => self.handle_choice_key(key, client, tx).await,
            KeyTarget::Input => self.handle_input_key(key, client, tx).await,
            KeyTarget::Transcript => self.handle_transcript_key(key, client, tx),
        }

        self.should_quit
    }

    /// Where `key` goes: nowhere for a release, else the open modal, or the
    /// focused pane.
    ///
    /// `setup_terminal` pushes `REPORT_EVENT_TYPES`, so terminals that speak
    /// the kitty keyboard protocol deliver a Press *and* a Release event for
    /// every keystroke (plus Repeat while a key is held). Acting on all three
    /// types inserts each character twice, so only press-like events are
    /// dispatched. Terminals without the protocol always report Press.
    fn key_target(&self, key: &KeyEvent) -> KeyTarget {
        let is_press = matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat);

        match (is_press, &self.modal, self.focus_area) {
            (false, _, _) => KeyTarget::Ignored,
            (true, Some(ActiveModal::Confirm(_)), _) => KeyTarget::Confirmation,
            (true, Some(ActiveModal::Picker(_)), _) => KeyTarget::Picker,
            (true, Some(ActiveModal::Settings(_)), _) => KeyTarget::Settings,
            (true, Some(ActiveModal::Choice(_)), _) => KeyTarget::Choice,
            (true, None, FocusArea::Input) => KeyTarget::Input,
            (true, None, FocusArea::Transcript) => KeyTarget::Transcript,
        }
    }

    /// Edit the input line, scroll, or submit, depending on the key.
    async fn handle_input_key(
        &mut self,
        key: KeyEvent,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        match input_action(&key) {
            InputAction::Cancel => {
                self.clear_input_selection();
                self.cancel_and_clear_input(client, tx);
            }
            InputAction::Newline => {
                self.clear_input_selection();
                self.insert_newline();
            }
            InputAction::Insert(character) => {
                self.clear_input_selection();
                self.insert_char(character);
            }
            InputAction::Backspace => {
                self.clear_input_selection();
                self.backspace();
            }
            InputAction::Delete => {
                self.clear_input_selection();
                self.delete();
            }
            InputAction::Left => self.move_left(),
            InputAction::Right => self.move_right(),
            InputAction::Home => self.move_home(),
            InputAction::End => self.move_end(),
            InputAction::WordLeft => self.move_word_left(),
            InputAction::WordRight => self.move_word_right(),
            InputAction::DeleteToStart => {
                self.clear_input_selection();
                self.delete_to_start();
            }
            InputAction::DeleteToEnd => {
                self.clear_input_selection();
                self.delete_to_end();
            }
            InputAction::DeleteWordBefore => {
                self.clear_input_selection();
                self.delete_word_before();
            }
            InputAction::Up => {
                self.clear_input_selection();
                self.move_up();
            }
            InputAction::Down => {
                self.clear_input_selection();
                self.move_down();
            }
            InputAction::PageUp => self.scroll_chat_page(-1),
            InputAction::PageDown => self.scroll_chat_page(1),
            InputAction::Complete => {
                self.clear_input_selection();
                self.complete_or_focus_transcript();
            }
            InputAction::ClearSelection => self.selection = None,
            InputAction::Submit => {
                self.clear_input_selection();
                self.submit_or_continue(client, tx).await;
            }
            InputAction::Nothing => {}
        }
    }

    /// Tab in the input line: accept the highlighted suggestion, or move the
    /// focus to the transcript when no suggestion is shown.
    fn complete_or_focus_transcript(&mut self) {
        if self.suggestions().is_empty() {
            return self.focus_transcript();
        }

        self.accept_suggestion();
    }

    /// Give the transcript the keys, focusing its last part when nothing in
    /// it has the focus yet.
    fn focus_transcript(&mut self) {
        self.focus_area = FocusArea::Transcript;

        self.move_transcript_focus(0);
    }

    /// Move the focus between transcript parts, or fold, depending on the key.
    fn handle_transcript_key(
        &mut self,
        key: KeyEvent,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        match transcript_key(&key) {
            TranscriptKey::Cancel => self.cancel_and_clear_input(client, tx),
            TranscriptKey::Up => self.move_transcript_focus(-1),
            TranscriptKey::Down => self.move_transcript_focus(1),
            TranscriptKey::Toggle => self.toggle_focused_part(),
            TranscriptKey::Leave => {
                self.focus_area = FocusArea::Input;
                self.selection = None;
            }
            TranscriptKey::PageUp => self.scroll_chat_page(-1),
            TranscriptKey::PageDown => self.scroll_chat_page(1),
            TranscriptKey::Ignore => {}
        }
    }

    /// Move the transcript focus `step` parts and scroll it into view.
    fn move_transcript_focus(&mut self, step: isize) {
        self.transcript.move_focus(step);

        self.scroll_to_focus();
    }

    /// Fold or unfold the focused transcript part.
    fn toggle_focused_part(&mut self) {
        self.transcript.toggle_focused();

        self.scroll_to_focus();
    }

    /// Scroll so the focused transcript part is on screen.
    fn scroll_to_focus(&mut self) {
        let Some(area) = self.last_chat_area else {
            return;
        };

        let rows = self.transcript.focus_rows(chat_text_width(area.width));
        self.scroll_to_rows(area, rows);
    }

    /// Scroll the least amount that puts `rows` (first, after last) on screen.
    fn scroll_to_rows(&mut self, area: Rect, rows: Option<(usize, usize)>) {
        let Some((first_row, end_row)) = rows else {
            return;
        };

        let total_rows = self.transcript.total_rows();
        let current = self.chat_scroll_for(area, total_rows);
        let lowest_start = end_row.saturating_sub(chat_visible_height(area));

        self.chat_scroll_offset = current.max(lowest_start).min(first_row);
        self.scroll_mode = ScrollMode::Manual;
    }

    /// Ctrl+C in the input line: cancel any running or queued work, then
    /// clear the input so half-typed text does not sit in the box.
    fn cancel_and_clear_input(
        &mut self,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        if self.has_work() {
            self.cancel_task(client, tx);
        }

        self.input.clear();
        self.cursor = 0;
        self.provider_form = None;
    }

    /// Whether a task is running or waiting in the queue.
    fn has_work(&self) -> bool {
        self.is_running || !self.task_queue.is_empty()
    }

    /// Abort the running task and resolve any pending confirmation.
    ///
    /// If tasks are queued behind the cancelled one, the next task starts
    /// immediately so the queue is not stranded.
    ///
    /// # Parameters
    ///
    /// - `client`: Ollama client for starting the next queued task.
    /// - `tx`: channel for the next queued task's events.
    pub(super) fn cancel_task(
        &mut self,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        self.remember_interrupted_task();
        self.abort_current_task();
        self.reject_pending_confirmation();
        self.forget_unanswered_question();

        self.last_action.clear();
        self.scroll_mode = ScrollMode::Follow;
        self.transcript.finish_running_step();
        self.notice("⛔ Cancelled.".to_string());

        // Keep the queue moving: cancelling the active task should not strand
        // tasks the user already queued behind it.
        self.start_next_queued_task(client, tx);
    }

    /// Stop the background task, if one is running.
    fn abort_current_task(&mut self) {
        if let Some(job) = self.current_task.take() {
            job.handle.abort();
        }
    }

    /// Answer "no" to an open confirmation dialog and close it.
    fn reject_pending_confirmation(&mut self) {
        if let Some(pending) = self.take_confirmation() {
            send_answer(pending, false);
        }
    }

    /// Keep the prompt of a cancelled agent run, so the next message is
    /// treated as a correction of it.
    fn remember_interrupted_task(&mut self) {
        if self.is_running_agent() {
            self.interrupted_task = self.current_prompt.clone();
        }
    }

    /// Whether an agent or plan task is running (chat mode has no tools to
    /// resume, and a pull or setup has no task).
    fn is_running_agent(&self) -> bool {
        self.is_running_task() && self.run_config.mode != AgentMode::Chat
    }

    /// Whether the running job is a task the user typed.
    fn is_running_task(&self) -> bool {
        self.current_task
            .as_ref()
            .is_some_and(|job| job.kind == JobKind::Task)
    }

    /// Drop a chat question whose answer was cancelled, so the history does
    /// not end with an unanswered turn.
    fn forget_unanswered_question(&mut self) {
        if self.is_awaiting_chat_reply() {
            self.chat_history.pop();
        }
    }

    /// Whether the chat history ends with a user turn in chat mode.
    fn is_awaiting_chat_reply(&self) -> bool {
        let ends_with_question = self
            .chat_history
            .last()
            .is_some_and(|message| message.role == Role::User);

        self.run_config.mode == AgentMode::Chat && ends_with_question
    }

    /// Handle a mouse event: scroll, scrollbar drag, or click-to-open file.
    ///
    /// Mouse events are ignored while a confirmation dialog is open to prevent
    /// accidental interactions with the chat behind the modal. While the
    /// settings dialog is open, they go to the dialog instead of the chat.
    ///
    /// # Parameters
    ///
    /// - `event`: the crossterm mouse event to process.
    pub(super) fn handle_mouse(&mut self, event: MouseEvent) {
        match self.modal {
            Some(ActiveModal::Confirm(_)) => {}
            Some(ActiveModal::Settings(_)) => self.handle_settings_mouse(event),
            _ => self.apply_mouse_event(event),
        }
    }

    /// Scroll on the wheel, drag the scrollbar, select text, or act on a
    /// clicked row.
    fn apply_mouse_event(&mut self, event: MouseEvent) {
        let cell = Position::new(event.column, event.row);

        match event.kind {
            MouseEventKind::ScrollUp => self.scroll_chat(-(CHAT_SCROLL_STEP as i32)),
            MouseEventKind::ScrollDown => self.scroll_chat(CHAT_SCROLL_STEP as i32),
            MouseEventKind::Down(MouseButton::Left) => self.press_at(cell),
            MouseEventKind::Drag(MouseButton::Left) => self.drag_to(cell),
            MouseEventKind::Up(MouseButton::Left) => self.release(),
            _ => {}
        }
    }

    /// Clear an active selection when it belongs to the input box.
    fn clear_input_selection(&mut self) {
        if self.selection_pane == SelectionPane::Input {
            self.selection = None;
        }
    }

    /// Inner text rectangle of the input box (excluding its 1-cell border).
    fn input_inner_area(&self) -> Option<Rect> {
        let area = self.last_input_area?;
        let inner = Rect::new(
            area.x + 1,
            area.y + 1,
            area.width.saturating_sub(2),
            area.height.saturating_sub(2),
        );

        (inner.width > 0 && inner.height > 0).then_some(inner)
    }

    /// Wrapped input-box point under screen `cell`, clamped to the inner area.
    fn input_text_point(&self, cell: Position) -> TextPoint {
        let inner = self.input_inner_area().unwrap_or_default();
        let row_on_screen = cell
            .y
            .saturating_sub(inner.y)
            .min(inner.height.saturating_sub(1));
        let column = cell
            .x
            .saturating_sub(inner.x)
            .min(inner.width.saturating_sub(1));

        TextPoint {
            row: self.input_scroll as usize + row_on_screen as usize,
            column,
        }
    }

    /// A left press clears the selection, then jumps on the scrollbar or
    /// starts a click or a selection in either the input box or the transcript.
    fn press_at(&mut self, cell: Position) {
        self.selection = None;
        self.press = None;

        if self.handle_scrollbar_click(cell.x, cell.y) {
            return;
        }

        if self
            .input_inner_area()
            .is_some_and(|inner| inner.contains(cell))
        {
            self.focus_area = FocusArea::Input;
            self.selection_pane = SelectionPane::Input;
            self.press = Some(Press {
                pane: SelectionPane::Input,
                cell,
                point: self.input_text_point(cell),
            });
            return;
        }

        let in_chat = self.last_chat_area.is_none_or(|area| area.contains(cell));
        if !in_chat {
            return;
        }

        self.selection_pane = SelectionPane::Transcript;
        self.press = Some(Press {
            pane: SelectionPane::Transcript,
            cell,
            point: self.text_point(cell),
        });
    }

    /// A left drag selects text from the press, or moves the scrollbar when
    /// the press was on it. Holding the pointer on the top or bottom row of
    /// the chat scrolls it, see [`Self::scroll_at_drag_edge`].
    fn drag_to(&mut self, cell: Position) {
        let Some(press) = self.press else {
            self.handle_scrollbar_click(cell.x, cell.y);
            return;
        };

        // Ignore stationary drags: while output streams in Follow mode, new
        // rows shift `text_point(cell)` under an unmoving pointer, which
        // would turn a normal click-to-expand into a full-block selection.
        if cell == press.cell && self.selection.is_none() {
            return;
        }

        if press.pane == SelectionPane::Input {
            let cursor = self.input_text_point(cell);
            self.selection = (cursor != press.point).then_some(Selection {
                anchor: press.point,
                cursor,
            });
            return;
        }

        let area = self.last_chat_area.unwrap_or_default();
        let held_direction = self.drag_edge.map(|(direction, _cell)| direction);
        let direction = edge_direction(area, cell);

        if direction != held_direction {
            self.drag_edge_ticks = 0;
        }

        self.drag_edge = direction.map(|direction| (direction, cell));
        self.select_to(press.point, cell);
    }

    /// Scroll while a drag holds the pointer on the top or bottom row of the
    /// chat, and extend the selection to the rows that scrolled in. Called
    /// on every tick: one row per tick at first, faster the longer the
    /// pointer stays on the edge.
    pub(super) fn scroll_at_drag_edge(&mut self) {
        let (Some((direction, cell)), Some(press)) = (self.drag_edge, self.press) else {
            return;
        };

        let rows = (1 + self.drag_edge_ticks / EDGE_SCROLL_RAMP_TICKS).min(MAX_EDGE_SCROLL_ROWS);
        self.drag_edge_ticks += 1;

        self.scroll_chat(direction * rows as i32);
        self.select_to(press.point, cell);
    }

    /// Select the text from `anchor` to the transcript point under `cell`.
    fn select_to(&mut self, anchor: TextPoint, cell: Position) {
        let cursor = self.text_point(cell);

        self.selection = (cursor != anchor).then_some(Selection { anchor, cursor });
    }

    /// The transcript point under screen `cell`. A cell above or below the
    /// chat counts as its top or bottom row.
    fn text_point(&mut self, cell: Position) -> TextPoint {
        let area = self.last_chat_area.unwrap_or_default();
        let top = self.chat_top_row(area);
        let row_on_screen = cell
            .y
            .saturating_sub(area.y)
            .min(area.height.saturating_sub(1));

        TextPoint {
            row: top + row_on_screen as usize,
            column: cell.x.saturating_sub(area.x),
        }
    }

    /// The transcript row drawn on the first row of `area`.
    pub(super) fn chat_top_row(&mut self, area: Rect) -> usize {
        let content_height = self.transcript.layout(chat_text_width(area.width));

        self.chat_scroll_for(area, content_height)
    }

    /// Releasing the left button copies the selection, or acts on the row
    /// of a press that did not move.
    fn release(&mut self) {
        self.drag_edge = None;
        self.drag_edge_ticks = 0;

        let Some(press) = self.press.take() else {
            return;
        };

        match (self.selection, press.pane) {
            (Some(selection), _) => self.copy_selection(selection),
            (None, SelectionPane::Transcript) => self.click_transcript(press.cell.y),
            (None, SelectionPane::Input) => {}
        }
    }

    /// Queue the text of `selection` for the terminal's clipboard, also put
    /// it on the desktop clipboard and in tmux's buffer when they are there,
    /// and say how much was copied. The highlight stays until the next press.
    fn copy_selection(&mut self, selection: Selection) {
        let text = match self.selection_pane {
            SelectionPane::Transcript => self.selection_text(selection),
            SelectionPane::Input => self.input_selection_text(selection),
        };
        let count = text.chars().count();
        let is_on_desktop = self
            .desktop_clipboard
            .as_ref()
            .is_some_and(|clipboard| pipe_text(&clipboard.program, clipboard.args, &text));
        let is_in_tmux = std::env::var_os("TMUX").is_some() && pipe_text("tmux", TMUX, &text);

        self.status = copy_status(count, is_on_desktop, is_in_tmux);
        self.clipboard = Some(text);
    }

    /// The text of `selection`, read from the wrapped input box contents.
    fn input_selection_text(&self, selection: Selection) -> String {
        let width = self
            .input_inner_area()
            .map_or(1, |inner| inner.width)
            .max(1);
        let first = selection.anchor.min(selection.cursor).row;
        let last = selection.anchor.max(selection.cursor).row;
        let lines: Vec<Line<'static>> = wrap_text_to_lines(&self.shown_input(), width as usize)
            .into_iter()
            .skip(first)
            .take(last - first + 1)
            .map(Line::from)
            .collect();

        selected_text(lines, first, width, selection)
    }

    /// The text of `selection`, read from the transcript, so rows that are
    /// scrolled off screen are included.
    fn selection_text(&mut self, selection: Selection) -> String {
        let width = chat_text_width(self.last_chat_area.unwrap_or_default().width);
        let first = selection.anchor.min(selection.cursor).row;
        let last = selection.anchor.max(selection.cursor).row;
        let lines = self
            .transcript
            .visible_lines(width, first, last - first + 1, false);

        selected_text(lines, first, width as u16, selection)
    }

    /// Fold or unfold the block part at terminal row `row`; a row that does
    /// not fold opens the file path it names, if any.
    pub(super) fn click_transcript(&mut self, row: u16) {
        if let Some(hit) = self.transcript_row_at(row) {
            self.act_on_row(hit);
        }
    }

    /// Focus the clicked part and fold it, or open the file it names.
    fn act_on_row(&mut self, hit: RowHit) {
        self.selection = None;
        self.transcript.set_focus(Focus {
            block: hit.block,
            part: hit.part,
        });

        if !self.transcript.toggle(hit.block, hit.part) {
            self.open_path_in(&hit.text);
        }
    }

    /// Open the file path named in `line` in an external editor.
    fn open_path_in(&mut self, line: &str) {
        let Some(path) = extract_path_from_line(line, &self.run_config.cwd) else {
            return;
        };

        self.notice(format!("📂 Opening {} in vim...", path.display()));
        open_in_vim(&path, self.editor_terminals);
    }

    /// What lies under terminal row `row`, or `None` for a border, a row
    /// below the text, or before the first draw.
    fn transcript_row_at(&mut self, row: u16) -> Option<RowHit> {
        let area = self.last_chat_area?;
        let text_row = is_inside_track(area, row).then(|| (row - area.y) as usize)?;
        let width = chat_text_width(area.width);

        let total_rows = self.transcript.layout(width);
        let scroll = self.chat_scroll_for(area, total_rows);

        self.transcript.row_at(width, scroll + text_row)
    }

    /// The first visible row of a chat `content_height` rows tall in `area`.
    pub(super) fn chat_scroll_for(&self, area: Rect, content_height: usize) -> usize {
        let max_scroll = content_height.saturating_sub(chat_visible_height(area));

        match self.scroll_mode {
            ScrollMode::Follow => max_scroll,
            ScrollMode::Manual => self.chat_scroll_offset.min(max_scroll),
        }
    }

    /// Apply what the transcript did to the rows above the view: rows that
    /// left memory shift the offset and the selection up, and a jump back to
    /// the newest blocks follows the output again.
    pub(super) fn sync_transcript_scroll(&mut self) {
        let dropped_rows = self.transcript.take_dropped_rows();
        self.chat_scroll_offset = self.chat_scroll_offset.saturating_sub(dropped_rows);
        if self.selection_pane == SelectionPane::Transcript {
            self.selection = self
                .selection
                .map(|selection| selection.moved_up(dropped_rows));
        }

        if self.transcript.take_reattached() {
            self.scroll_mode = ScrollMode::Follow;
        }
    }

    /// Resolve a pending tool confirmation from a single keypress.
    ///
    /// `y`/`Y` confirms, `n`/`N`/`Esc`/`Enter` abort the tool, and unrelated
    /// keys are ignored so the modal stays open. Ctrl+C cancels the whole task.
    fn handle_confirmation_key(
        &mut self,
        key: KeyEvent,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        match confirmation_key(&key) {
            ConfirmationKey::CancelTask => self.cancel_task(client, tx),
            ConfirmationKey::Answer(answer) => self.answer_confirmation(answer),
            ConfirmationKey::Ignore => {}
        }
    }

    /// Send `answer` to the waiting worker and close the dialog.
    fn answer_confirmation(&mut self, answer: bool) {
        let Some(pending) = self.take_confirmation() else {
            return;
        };

        self.log_refusal(pending.kind, answer);
        send_answer(pending, answer);
    }

    /// Note in the chat that the user refused a tool. A refused update
    /// shows nothing.
    fn log_refusal(&mut self, kind: ConfirmationKind, answer: bool) {
        if (kind, answer) == (ConfirmationKind::Tool, false) {
            self.notice("⛔ Tool aborted by user.".to_string());
        }
    }

    /// Handle keyboard navigation within the model picker popup.
    ///
    /// Up/Down arrows move the selection, Enter confirms, Esc/Ctrl+C closes
    /// the picker without changing the model.
    ///
    /// # Parameters
    ///
    /// - `key`: the key event to process.
    /// - `client`: Ollama client for refreshing model info after selection.
    async fn handle_picker_key(
        &mut self,
        key: KeyEvent,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        match picker_key(&key) {
            PickerKey::Up => self.update_picker(PickerState::select_previous),
            PickerKey::Down => self.update_picker(PickerState::select_next),
            PickerKey::Choose => self.choose_highlighted(client, tx).await,
            PickerKey::Close => self.close_modal(),
            PickerKey::Ignore => {}
        }
    }

    /// Apply `change` to the picker, if it is open.
    fn update_picker(&mut self, change: fn(&mut PickerState)) {
        if let Some(picker) = self.picker_mut() {
            change(picker);
        }
    }

    /// Close the picker and act on the row it highlighted: switch to that
    /// model, or choose that provider.
    async fn choose_highlighted(
        &mut self,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        let picker = match self.modal.take() {
            Some(ActiveModal::Picker(picker)) => picker,
            other => {
                self.modal = other;
                return;
            }
        };
        let selected = picker.selected;

        match picker.purpose {
            PickerPurpose::Model => self.activate_row(client, &picker.rows, selected).await,
            PickerPurpose::Provider(choices) => self.choose_provider(choices, selected, tx),
        }
    }

    /// Switch to the model in row `selected` of `rows`, if there is one.
    async fn activate_row(&mut self, client: &OllamaClient, rows: &[String], selected: usize) {
        if let Some(name) = rows.get(selected) {
            self.activate_model(client, name).await;
        }
    }

    /// Enter after a backslash replaces the backslash with a newline, for
    /// terminals that send Shift+Enter as a plain Enter, such as Terminal.app
    /// and tmux. Any other Enter submits the input.
    async fn submit_or_continue(
        &mut self,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        let is_continued = self
            .input
            .get(..self.cursor)
            .is_some_and(|before| before.ends_with('\\'));

        if !is_continued {
            return self.submit_input(client, tx).await;
        }

        self.backspace();
        self.insert_newline();
    }

    /// Submit the current input line as a task or slash command.
    ///
    /// Slash commands are dispatched to `run_slash_command`; regular text
    /// starts a new agent task (or queues it if one is already running).
    ///
    /// # Parameters
    ///
    /// - `client`: Ollama client for network-dependent commands and tasks.
    /// - `tx`: channel for background task events.
    pub(super) async fn submit_input(
        &mut self,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        let submitted = self.take_input();

        if let Some(step) = self.provider_form.take() {
            self.answer_provider_form(step, submitted, tx);
            return;
        }

        let Some((task, resume)) = self.task_for_submission(submitted) else {
            return;
        };

        self.history.push(task.clone());
        self.scroll_mode = ScrollMode::Follow;
        self.run_submitted(task, resume, client, tx).await;
    }

    /// Take the trimmed input and reset the input line, history position,
    /// and suggestion highlight.
    fn take_input(&mut self) -> String {
        let submitted = self.input.trim().to_string();

        self.input.clear();
        self.cursor = 0;
        self.history_idx = None;
        self.selected = 0;

        submitted
    }

    /// The task to run for `submitted` text, with the conversation to resume.
    ///
    /// After Ctrl+C on an agent run, the next message corrects that run:
    /// it resumes the stored conversation as the next user turn, or without
    /// a stored conversation it is merged into the original prompt. A slash
    /// command leaves the interrupted run waiting for the next message.
    ///
    /// # Returns
    ///
    /// `None` when there is nothing to run (empty input, nothing interrupted).
    fn task_for_submission(&mut self, submitted: String) -> Option<(String, Option<Vec<Value>>)> {
        let Some(interrupted) = self.interrupted_task.take() else {
            return (!submitted.is_empty()).then_some((submitted, None));
        };

        Some(self.task_after_interrupt(interrupted, submitted))
    }

    /// The task for text submitted after an interrupt. A slash command runs
    /// as is and keeps the interrupted task waiting; other text corrects it.
    fn task_after_interrupt(
        &mut self,
        interrupted: String,
        submitted: String,
    ) -> (String, Option<Vec<Value>>) {
        if submitted.starts_with('/') {
            self.interrupted_task = Some(interrupted);
            return (submitted, None);
        }

        self.correct_interrupted_task(&interrupted, submitted)
    }

    /// Resume the interrupted conversation with `correction` as the next user
    /// turn, or merge the correction into the original prompt when no
    /// conversation was stored.
    fn correct_interrupted_task(
        &mut self,
        interrupted: &str,
        correction: String,
    ) -> (String, Option<Vec<Value>>) {
        match self.agent_conversation.take() {
            Some(conversation) => (correction, Some(conversation)),
            None => (corrected_task_prompt(interrupted, &correction), None),
        }
    }

    /// Run a slash command, or log the task and start or queue it.
    async fn run_submitted(
        &mut self,
        task: String,
        resume: Option<Vec<Value>>,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        if task.starts_with('/') {
            self.run_logged_slash_command(client, &task, tx).await;
            return;
        }

        self.current_prompt = Some(task.clone());
        self.transcript.push(BlockContent::User(task.clone()));
        self.start_or_queue(task, resume, client, tx);
    }

    /// Run a slash command and log its error in the chat.
    ///
    /// Slash commands can hit the network (models, doctor, pull, ...), and a
    /// failure must not tear down the whole TUI.
    async fn run_logged_slash_command(
        &mut self,
        client: &OllamaClient,
        command: &str,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        if let Err(error) = self.run_slash_command(client, command, tx).await {
            self.notice(format!("⚠️ {error:#}"));
        }
    }

    /// Start `task` now, or queue it while another task runs.
    fn start_or_queue(
        &mut self,
        task: String,
        resume: Option<Vec<Value>>,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        if self.is_running {
            self.task_queue.push_back((task, resume));
            self.notice("⏳ Queued — will run after the current task.".to_string());
            return;
        }

        self.start_task(task, resume, client, tx);
    }

    /// The panel's stats table: the model server's row when it runs on
    /// another host, then this machine's.
    pub(super) fn stats_table(&self) -> StatsTable {
        let latest = self.server_feed.as_ref().map(ServerStatsFeed::latest);
        let fallback_name =
            server_host(&self.server_url).unwrap_or_else(|| self.server_url.clone());
        let remote = latest.as_ref().map(|stats| RemoteServer {
            fallback_name: &fallback_name,
            stats: stats.as_ref(),
        });

        StatsTable::new(remote, &self.system_stats)
    }

    /// Poll the server `client` talks to for the panel's stats, in place of
    /// the server polled before. A server on this machine is not polled.
    pub(super) fn watch_server(&mut self, client: &OllamaClient) {
        self.server_poller = ServerPoller::start_for_remote(client);
        self.server_feed = self.server_poller.as_ref().map(ServerPoller::feed);
    }

    /// Tell the server stats poller whether the perf panel is on screen, so
    /// it asks the server only while someone can see the answer.
    pub(super) fn set_perf_on_screen(&self, on_screen: bool) {
        if let Some(feed) = &self.server_feed {
            feed.set_panel_visible(on_screen);
        }
    }
}

/// The lowercase name of an agent mode, as the header shows it.
fn mode_name(mode: AgentMode) -> &'static str {
    match mode {
        AgentMode::Agent => "agent",
        AgentMode::Plan => "plan",
        AgentMode::Chat => "chat",
    }
}

/// Which modifier keys a key press was made with, as far as the input line
/// cares.
#[derive(Clone, Copy)]
enum Chord {
    /// No modifier, Shift, or Ctrl+Alt. Windows sends AltGr characters such
    /// as `@` and `€` as Ctrl+Alt, so those are typed as plain characters.
    Plain,
    /// Ctrl without Alt.
    Control,
    /// Alt without Ctrl.
    Alt,
}

/// The [`Chord`] of a key press with `modifiers`.
fn chord(modifiers: KeyModifiers) -> Chord {
    let is_control = modifiers.contains(KeyModifiers::CONTROL);
    let is_alt = modifiers.contains(KeyModifiers::ALT);

    match (is_control, is_alt) {
        (true, false) => Chord::Control,
        (false, true) => Chord::Alt,
        (true, true) | (false, false) => Chord::Plain,
    }
}

/// What a key press does in the input line. Ctrl+letter keys edit the line
/// like a shell does, and the ones without a meaning do nothing.
fn input_action(key: &KeyEvent) -> InputAction {
    match (key.code, chord(key.modifiers)) {
        (KeyCode::Char('c'), Chord::Control) => InputAction::Cancel,
        (KeyCode::Char('j'), Chord::Control) => InputAction::Newline,
        (KeyCode::Char('a'), Chord::Control) => InputAction::Home,
        (KeyCode::Char('e'), Chord::Control) => InputAction::End,
        (KeyCode::Char('u'), Chord::Control) => InputAction::DeleteToStart,
        (KeyCode::Char('k'), Chord::Control) => InputAction::DeleteToEnd,
        (KeyCode::Char('w'), Chord::Control) => InputAction::DeleteWordBefore,
        (KeyCode::Char(_), Chord::Control) => InputAction::Nothing,
        (KeyCode::Char('\r'), _) => InputAction::Nothing,
        (KeyCode::Char(character), _) => InputAction::Insert(character),
        (KeyCode::Left, Chord::Alt) => InputAction::WordLeft,
        (KeyCode::Right, Chord::Alt) => InputAction::WordRight,
        (KeyCode::Backspace, _) => InputAction::Backspace,
        (KeyCode::Delete, _) => InputAction::Delete,
        (KeyCode::Left, _) => InputAction::Left,
        (KeyCode::Right, _) => InputAction::Right,
        (KeyCode::Home, _) => InputAction::Home,
        (KeyCode::End, _) => InputAction::End,
        (KeyCode::Up, _) => InputAction::Up,
        (KeyCode::Down, _) => InputAction::Down,
        (KeyCode::PageUp, _) => InputAction::PageUp,
        (KeyCode::PageDown, _) => InputAction::PageDown,
        (KeyCode::Tab, _) => InputAction::Complete,
        (KeyCode::Esc, _) => InputAction::ClearSelection,
        (KeyCode::Enter, _) => enter_action(key.modifiers),
        _ => InputAction::Nothing,
    }
}

/// Enter with Shift, Ctrl or Alt inserts a newline; plain Enter submits.
fn enter_action(modifiers: KeyModifiers) -> InputAction {
    let newline_modifiers = KeyModifiers::SHIFT | KeyModifiers::CONTROL | KeyModifiers::ALT;

    match modifiers.intersects(newline_modifiers) {
        true => InputAction::Newline,
        false => InputAction::Submit,
    }
}

/// What a key press does while the transcript has the focus.
fn transcript_key(key: &KeyEvent) -> TranscriptKey {
    let is_control = key.modifiers.contains(KeyModifiers::CONTROL);

    match (key.code, is_control) {
        (KeyCode::Char('c'), true) => TranscriptKey::Cancel,
        (KeyCode::Up, _) => TranscriptKey::Up,
        (KeyCode::Down, _) => TranscriptKey::Down,
        (KeyCode::Enter | KeyCode::Char(' '), _) => TranscriptKey::Toggle,
        (KeyCode::Tab | KeyCode::BackTab | KeyCode::Esc, _) => TranscriptKey::Leave,
        (KeyCode::PageUp, _) => TranscriptKey::PageUp,
        (KeyCode::PageDown, _) => TranscriptKey::PageDown,
        _ => TranscriptKey::Ignore,
    }
}

/// What a key press does while the confirmation dialog is open.
fn confirmation_key(key: &KeyEvent) -> ConfirmationKey {
    let is_control = key.modifiers.contains(KeyModifiers::CONTROL);

    match (key.code, is_control) {
        (KeyCode::Char('c'), true) => ConfirmationKey::CancelTask,
        (KeyCode::Char('y' | 'Y'), _) => ConfirmationKey::Answer(true),
        (KeyCode::Char('n' | 'N') | KeyCode::Esc | KeyCode::Enter, _) => {
            ConfirmationKey::Answer(false)
        }
        _ => ConfirmationKey::Ignore,
    }
}

/// What a key press does while the model picker is open.
fn picker_key(key: &KeyEvent) -> PickerKey {
    let is_control = key.modifiers.contains(KeyModifiers::CONTROL);

    match (key.code, is_control) {
        (KeyCode::Up, _) => PickerKey::Up,
        (KeyCode::Down, _) => PickerKey::Down,
        (KeyCode::Enter, _) => PickerKey::Choose,
        (KeyCode::Esc, _) | (KeyCode::Char('c'), true) => PickerKey::Close,
        _ => PickerKey::Ignore,
    }
}

/// Send a yes/no answer to the worker waiting on a confirmation.
///
/// A worker that was cancelled no longer listens, and then the answer is not needed.
fn send_answer(pending: PendingConfirmation, answer: bool) {
    pending.response.send(answer).ok();
}

/// Status line shown while a tool call's arguments are streaming from the
/// model: `drafting write_file (4.2 KB)` for file-writing tools, `calling
/// read_file` for everything else. Pure ASCII avoids wide-emoji cursor drift
/// in browser `tmux` terminals.
fn format_drafting_action(name: &str, bytes: usize) -> String {
    let label = if name.is_empty() { "tool call" } else { name };

    if !matches!(label, "write_file" | "append_file" | "edit_file") {
        return format!("calling {label}");
    }

    if bytes < BYTES_PER_KIBIBYTE {
        return format!("drafting {label} ({bytes} B)");
    }

    let kib = bytes as f64 / BYTES_PER_KIBIBYTE as f64;
    format!("drafting {label} ({kib:.1} KB)")
}

/// Report a finished agent task to the event loop.
fn send_done(tx: &mpsc::UnboundedSender<UiEvent>, result: anyhow::Result<()>) {
    send_event(
        tx,
        UiEvent::Done(result.map_err(|error| format!("{error:#}"))),
    );
}

/// The prompt for a correction of an interrupted task when no conversation
/// was stored: the correction must carry the original task text with it.
fn corrected_task_prompt(previous: &str, correction: &str) -> String {
    format!(
        "Continue the interrupted task below. Preserve its original goal and existing workspace changes; treat the new user message as corrective steering. Inspect the workspace before acting; do not restart from scratch or repeat rejected work.\n\nOriginal task: {previous}\n\nUser correction / next instruction: {correction}"
    )
}

/// The status line after copying `count` characters, which name the tmux
/// buffer when the text went there too.
fn copy_status(count: usize, is_on_desktop: bool, is_in_tmux: bool) -> String {
    match (is_on_desktop, is_in_tmux) {
        (true, _) => format!("copied {count} characters to the clipboard"),
        (false, true) => format!("copied {count} characters, also to the tmux buffer"),
        (false, false) => format!("copied {count} characters"),
    }
}

/// Arguments that make tmux keep its standard input as a paste buffer and
/// pass it to the outer terminal's clipboard.
const TMUX: &[&str] = &["load-buffer", "-w", "-"];

/// Where the left button went down in the transcript or input box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Press {
    /// Which pane received the left-button press.
    pub(super) pane: SelectionPane,
    /// Screen cell of the press.
    pub(super) cell: Position,
    /// Text point under that cell when it was pressed.
    pub(super) point: TextPoint,
}

/// The direction to scroll for a drag at `cell`: up on the top row of the
/// chat `area` or above it, down on its bottom row or below it.
fn edge_direction(area: Rect, cell: Position) -> Option<i32> {
    match (cell.y <= area.y, cell.y + 1 >= area.bottom()) {
        (true, _) => Some(-1),
        (false, true) => Some(1),
        (false, false) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::block::Part;
    use super::*;
    use anyhow::Context;
    use crossterm::event;

    use clap::Parser;

    #[test]
    fn a_shifted_symbol_is_inserted_as_typed() {
        let less_than = KeyEvent::new(KeyCode::Char('<'), KeyModifiers::NONE);
        let question = KeyEvent::new(KeyCode::Char('?'), KeyModifiers::SHIFT);

        assert_eq!(input_action(&less_than), InputAction::Insert('<'));
        assert_eq!(input_action(&question), InputAction::Insert('?'));
    }

    #[test]
    fn keyboard_flags_report_typed_characters() {
        use crate::constants::tui::KEYBOARD_FLAGS;
        use crossterm::event::KeyboardEnhancementFlags;

        assert!(KEYBOARD_FLAGS.contains(KeyboardEnhancementFlags::REPORT_ALTERNATE_KEYS));
        assert!(
            !KEYBOARD_FLAGS.contains(KeyboardEnhancementFlags::REPORT_ALL_KEYS_AS_ESCAPE_CODES)
        );
    }

    #[test]
    fn follow_up_after_ctrl_c_keeps_original_task_and_adds_correction() -> anyhow::Result<()> {
        let mut app = test_app();
        app.interrupted_task = Some("write a stable softmax kernel".to_string());

        let submission = app.task_for_submission("use CUDA Oxide, not CUDA C++".to_string());

        let (prompt, resume) = submission.context("a correction must produce a task")?;
        assert!(app.interrupted_task.is_none());
        assert!(prompt.contains("write a stable softmax kernel"));
        assert!(prompt.contains("use CUDA Oxide, not CUDA C++"));
        assert!(prompt.contains("Inspect the workspace"));
        assert_eq!(resume, None);

        Ok(())
    }

    #[test]
    fn slash_command_does_not_consume_interrupted_task() {
        let mut app = test_app();
        app.interrupted_task = Some("original task".to_string());

        let submission = app.task_for_submission("/help".to_string());

        assert_eq!(submission, Some(("/help".to_string(), None)));
        assert_eq!(app.interrupted_task.as_deref(), Some("original task"));
    }

    #[test]
    fn unicode_paste_does_not_panic() {
        let cli = Cli::parse_from(["openbatrangs"]);
        let mut app = App::new(&cli, Arc::new(Mutex::new(None)));
        let text = "NVIDIA — 3% → 😀\n| table |\n```rust\nfn main() {}\n```";
        for ch in text.chars() {
            app.insert_char(ch);
        }
        assert_eq!(app.input, text);
        assert!(app.cursor <= app.input.len());
        app.move_left();
        app.move_right();
        app.backspace();
        app.delete();
    }

    #[test]
    fn paste_multiline_crlf_unicode_keeps_cursor_valid() {
        let cli = Cli::parse_from(["openbatrangs"]);
        let mut app = App::new(&cli, Arc::new(Mutex::new(None)));
        let text = "line1 😀\r\nline2 🦇\r\n```rust\r\nfn main() {}\r\n```";
        app.insert_text(text);
        assert!(app.input.is_char_boundary(app.cursor));
        assert!(app.cursor <= app.input.len());
        app.move_left();
        app.move_right();
        app.backspace();
        app.delete();

        let backend = ratatui::backend::TestBackend::new(80, 24);
        let mut terminal = ratatui::Terminal::new(backend).expect("test backend");
        terminal
            .draw(|frame| super::super::ui::ui(frame, &mut app))
            .expect("draw with pasted multiline input should not panic");
    }

    fn test_app() -> App {
        let cli = Cli::parse_from(["openbatrangs"]);
        App::new(&cli, Arc::new(Mutex::new(None)))
    }

    /// An answer-text event carrying `text`.
    fn answer(text: &str) -> AgentEvent {
        AgentEvent::Text {
            kind: TextKind::Answer,
            text: text.to_string(),
        }
    }

    /// Terminals with the kitty keyboard protocol send Press and Release for
    /// one keystroke; only the Press may reach the input line.
    #[tokio::test]
    async fn release_events_do_not_double_type() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();

        let mut press = event::KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE);
        press.kind = event::KeyEventKind::Press;
        let mut release = press;
        release.kind = event::KeyEventKind::Release;

        app.handle_key(press, &client, &tx).await;
        app.handle_key(release, &client, &tx).await;

        assert_eq!(
            app.input, "a",
            "a single keystroke must insert one character"
        );
    }

    #[test]
    fn the_copy_status_names_where_the_text_went() {
        assert_eq!(copy_status(12, false, false), "copied 12 characters");
        assert_eq!(
            copy_status(12, false, true),
            "copied 12 characters, also to the tmux buffer"
        );
        assert_eq!(
            copy_status(12, true, true),
            "copied 12 characters to the clipboard"
        );
    }

    /// Typing `/settings` and pressing keys reaches the settings dialog the
    /// way a user reaches it.
    #[tokio::test]
    async fn typed_settings_opens_the_dialog_and_keys_change_it() -> anyhow::Result<()> {
        let client = crate::ollama::OllamaClient::new("http://127.0.0.1:9")?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.model = Some("gemma-4-26b".to_string());
        let thinking_before = app.run_config.think;
        let keys = "/settings".chars().map(KeyCode::Char).chain([
            KeyCode::Enter,
            KeyCode::Left,
            KeyCode::Down,
            KeyCode::Right,
        ]);

        for code in keys {
            app.handle_key(event::KeyEvent::new(code, KeyModifiers::NONE), &client, &tx)
                .await;
        }

        assert!(matches!(app.modal, Some(ActiveModal::Settings(_))));
        assert_eq!(app.run_config.temperature, Some(0.9));
        assert_eq!(app.run_config.think, !thinking_before);
        Ok(())
    }

    /// Keys reach an open choice dialog before the input line.
    #[tokio::test]
    async fn keys_reach_an_open_choice_dialog() -> anyhow::Result<()> {
        let client = crate::ollama::OllamaClient::new("http://127.0.0.1:9")?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.open_choice(&Question {
            text: "Which?".to_string(),
            options: vec!["a".to_string(), "b".to_string()],
            is_multiple: false,
        });

        app.handle_key(
            event::KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE),
            &client,
            &tx,
        )
        .await;

        assert!(app.modal.is_none());
        assert!(app.input.is_empty());
        Ok(())
    }

    /// A held key repeats; the repeats are real input and must still land.
    #[tokio::test]
    async fn repeat_events_still_reach_the_input_line() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();

        let mut key = event::KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE);
        key.kind = event::KeyEventKind::Repeat;
        app.handle_key(key, &client, &tx).await;

        assert_eq!(app.input, "a");
    }

    #[test]
    fn suggestions_return_slash_commands() {
        let mut app = test_app();
        app.input = "/h".to_string();
        let suggestions = app.suggestions();
        assert!(!suggestions.is_empty());
        assert!(
            suggestions
                .iter()
                .all(|suggestion| suggestion.starts_with("/h"))
        );
    }

    #[test]
    fn mode_suggestions_are_filtered() {
        let mut app = test_app();
        app.input = "/mode p".to_string();
        assert_eq!(app.suggestions(), vec!["/mode plan"]);
        app.input = "/mode ".to_string();
        assert_eq!(
            app.suggestions(),
            vec!["/mode agent", "/mode plan", "/mode chat"]
        );
    }

    #[test]
    fn scroll_chat_never_goes_below_zero() {
        let mut app = test_app();
        app.notice("line\n".repeat(50));
        app.scroll_chat(-100);
        assert_eq!(app.chat_scroll_offset, 0);
        app.scroll_chat(10);
        assert_eq!(app.chat_scroll_offset, 10);
    }

    #[test]
    fn scroll_chat_keeps_large_offsets_in_usize_space() {
        let mut app = test_app();
        // Offsets larger than u16::MAX are possible with very long wrapped
        // output; they must never be truncated to a small u16 value.
        app.notice("line\n".repeat(u16::MAX as usize + 200));
        app.scroll_mode = ScrollMode::Manual;
        app.chat_scroll_offset = u16::MAX as usize + 100;
        app.scroll_chat(1);
        assert_eq!(app.chat_scroll_offset, u16::MAX as usize + 101);
        app.scroll_chat(-1);
        assert_eq!(app.chat_scroll_offset, u16::MAX as usize + 100);
    }

    #[test]
    fn tui_defaults_to_agent_mode_with_mouse_capture() {
        let app = test_app();
        assert_eq!(app.run_config.mode, AgentMode::Agent);
        assert!(
            app.mouse_capture,
            "mouse wheel/scrollbar should be on by default"
        );
    }

    #[test]
    fn scroll_chat_page_scrolls_by_viewport_height() {
        let mut app = test_app();
        app.last_chat_area = Some(Rect {
            x: 0,
            y: 0,
            width: 40,
            height: 22,
        });
        for index in 0..200 {
            app.notice(format!("line {index}"));
        }
        app.scroll_mode = ScrollMode::Manual;
        app.chat_scroll_offset = 100;
        app.scroll_chat_page(-1);
        assert_eq!(app.chat_scroll_offset, 78);
        app.scroll_chat_page(1);
        assert_eq!(app.chat_scroll_offset, 100);
    }

    #[test]
    fn scrollbar_click_jumps_to_scroll_position() {
        let mut app = test_app();
        for i in 0..100 {
            app.notice(format!("line {i}"));
        }
        let area = Rect {
            x: 0,
            y: 0,
            width: 40,
            height: 20,
        };
        app.last_chat_area = Some(area);
        let consumed = app.handle_scrollbar_click(area.width - 1, area.y + area.height - 1);
        assert!(consumed);
        assert!(app.chat_scroll_offset > 0);
    }

    #[test]
    fn scrollbar_click_outside_scrollbar_is_not_consumed() {
        let mut app = test_app();
        let area = Rect {
            x: 0,
            y: 0,
            width: 40,
            height: 20,
        };
        app.last_chat_area = Some(area);
        assert!(!app.handle_scrollbar_click(area.width - 5, area.y + 5));
    }

    #[test]
    fn long_streamed_output_stays_whole_in_one_block() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let parts = ["A".repeat(30_000), "B".repeat(30_000), "C".repeat(30_000)];

        for part in &parts {
            app.handle_event(UiEvent::Agent(answer(part)), &client, &tx);
        }

        assert_eq!(app.transcript.text(), parts.concat());
        assert_eq!(app.transcript.blocks_in_memory(), 1);
        assert_eq!(app.reply, parts.concat());

        Ok(())
    }

    #[test]
    fn done_event_appends_assistant_to_chat_history() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.run_config.mode = AgentMode::Chat;
        app.chat_history.push(ChatMessage {
            role: crate::ollama::Role::User,
            content: "hello".to_string(),
        });
        app.handle_event(UiEvent::Agent(answer("world")), &client, &tx);
        app.handle_event(UiEvent::Done(Ok(())), &client, &tx);
        assert_eq!(app.chat_history.len(), 2);
        assert_eq!(app.chat_history[1].role, crate::ollama::Role::Assistant);
        assert_eq!(app.chat_history[1].content, "world");
    }

    #[test]
    fn an_agent_run_keeps_its_final_answer_in_the_history() -> anyhow::Result<()> {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434")?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.run_config.mode = AgentMode::Agent;
        app.remember_chat_turn(crate::ollama::Role::User, "rename the parser".to_string());

        app.handle_event(UiEvent::Agent(answer("Let me look. ")), &client, &tx);
        let finished = AgentEvent::Finished {
            answer: "Renamed it to reader.".to_string(),
            answer_was_streamed: false,
            changed_files: Vec::new(),
        };
        app.handle_event(UiEvent::Agent(finished), &client, &tx);
        app.handle_event(UiEvent::Done(Ok(())), &client, &tx);

        let turns: Vec<&str> = app
            .chat_history
            .iter()
            .map(|turn| turn.content.as_str())
            .collect();
        assert_eq!(turns, ["rename the parser", "Renamed it to reader."]);

        Ok(())
    }

    #[test]
    fn a_run_that_reaches_the_step_limit_is_continued_by_the_next_message() -> anyhow::Result<()> {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434")?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let conversation = vec![serde_json::json!({"role": "user", "content": "build the app"})];
        app.current_prompt = Some("build the app".to_string());
        app.remember_chat_turn(crate::ollama::Role::User, "build the app".to_string());

        app.handle_event(UiEvent::History(conversation.clone()), &client, &tx);
        let limit = AgentEvent::StepLimitReached { max_steps: 40 };
        app.handle_event(UiEvent::Agent(limit), &client, &tx);
        app.handle_event(UiEvent::Done(Ok(())), &client, &tx);

        assert!(app.transcript.text().contains("Reached max steps (40)"));
        let last_turn = app.chat_history.last().map(|turn| turn.content.as_str());
        assert_eq!(
            last_turn,
            Some("The run stopped after 40 steps without a final answer.")
        );

        let next = app.task_for_submission("what happened?".to_string());
        assert_eq!(
            next,
            Some(("what happened?".to_string(), Some(conversation)))
        );

        Ok(())
    }

    #[test]
    fn a_new_agent_task_continues_the_previous_conversation() {
        let mut app = test_app();
        let conversation = vec![serde_json::json!({"role": "user", "content": "first task"})];

        app.run_config.mode = AgentMode::Chat;
        app.agent_conversation = Some(conversation);
        assert_eq!(app.carried_conversation(), None);
        assert!(app.agent_conversation.is_some());

        app.run_config.mode = AgentMode::Agent;
        let carried = app.carried_conversation();
        assert_eq!(carried.map(|messages| messages.len()), Some(1));
        assert!(app.agent_conversation.is_none());
    }

    #[test]
    fn a_long_chat_history_keeps_every_turn() {
        let mut app = test_app();
        let turn = |index: usize| ChatMessage {
            role: crate::ollama::Role::User,
            content: format!("turn {index}"),
        };

        (0..60).for_each(|index| app.remember_chat(turn(index)));

        assert_eq!(app.chat_history.len(), 60);
        assert_eq!(
            app.chat_history.first().map(|m| m.content.as_str()),
            Some("turn 0")
        );
    }

    #[test]
    fn clear_chat_resets_history_and_prompt() {
        let mut app = test_app();
        app.current_prompt = Some("task".to_string());
        app.chat_history.push(ChatMessage {
            role: crate::ollama::Role::User,
            content: "task".to_string(),
        });
        app.scroll_mode = ScrollMode::Manual;
        app.chat_scroll_offset = 42;
        app.clear_chat();
        assert!(app.chat_history.is_empty());
        assert!(app.current_prompt.is_none());
        assert!(app.transcript.is_empty());
        assert_eq!(app.scroll_mode, ScrollMode::Follow);
        assert_eq!(app.chat_scroll_offset, 0);
    }

    #[test]
    fn cancel_task_removes_pending_chat_user_message() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.run_config.mode = AgentMode::Chat;
        app.chat_history.push(ChatMessage {
            role: crate::ollama::Role::User,
            content: "question".to_string(),
        });
        app.cancel_task(&client, &tx);
        assert!(app.chat_history.is_empty());
        assert!(app.transcript.text().contains("Cancelled"));
    }

    #[test]
    fn confirm_request_sets_pending_confirmation() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let (response_tx, _response_rx) = tokio::sync::oneshot::channel();
        app.handle_event(
            UiEvent::ConfirmRequest {
                prompt: "write file 'a.txt'?".to_string(),
                response: response_tx,
            },
            &client,
            &tx,
        );
        assert!(app.is_confirming());
        assert_eq!(app.status, "confirm");
    }

    #[test]
    fn confirmation_key_yes_sends_true() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let (response_tx, mut response_rx) = tokio::sync::oneshot::channel();
        app.open_confirmation("write file 'a.txt'?".to_string(), response_tx);
        app.handle_confirmation_key(
            event::KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE),
            &client,
            &tx,
        );
        assert!(!app.is_confirming());
        assert!(response_rx.try_recv() == Ok(true));
    }

    #[test]
    fn confirmation_key_no_sends_false() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let (response_tx, mut response_rx) = tokio::sync::oneshot::channel();
        app.open_confirmation("run command: rm -rf /?".to_string(), response_tx);
        app.handle_confirmation_key(
            event::KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE),
            &client,
            &tx,
        );
        assert!(!app.is_confirming());
        assert!(response_rx.try_recv() == Ok(false));
        assert!(app.transcript.text().contains("aborted"));
    }

    #[test]
    fn confirmation_key_esc_aborts() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let (response_tx, mut response_rx) = tokio::sync::oneshot::channel();
        app.open_confirmation("run command: make?".to_string(), response_tx);
        app.handle_confirmation_key(
            event::KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE),
            &client,
            &tx,
        );
        assert!(response_rx.try_recv() == Ok(false));
    }

    #[test]
    fn confirmation_key_ignores_unrelated_keys() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let (response_tx, mut response_rx) = tokio::sync::oneshot::channel();
        app.open_confirmation("write file 'a.txt'?".to_string(), response_tx);
        app.handle_confirmation_key(
            event::KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE),
            &client,
            &tx,
        );
        assert!(app.is_confirming());
        assert!(response_rx.try_recv().is_err());
    }

    #[test]
    fn cancel_task_resolves_pending_confirmation_with_false() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let (response_tx, mut response_rx) = tokio::sync::oneshot::channel();
        app.open_confirmation("write file 'a.txt'?".to_string(), response_tx);
        app.cancel_task(&client, &tx);
        assert!(!app.is_confirming());
        assert!(response_rx.try_recv() == Ok(false));
    }

    #[tokio::test]
    async fn cancel_task_starts_next_queued_task() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.is_running = true;
        app.task_queue.push_back(("next task".to_string(), None));
        app.cancel_task(&client, &tx);
        assert!(app.task_queue.is_empty());
        assert!(app.is_running, "queued task should start immediately");
        assert!(app.current_task.is_some());
        assert!(app.transcript.text().contains("Starting next queued task"));
    }

    #[test]
    fn history_snapshot_is_stored_and_kept_after_done() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let snapshot = vec![serde_json::json!({"role": "user", "content": "task"})];

        app.handle_event(UiEvent::History(snapshot.clone()), &client, &tx);
        assert_eq!(app.agent_conversation.as_ref(), Some(&snapshot));

        app.handle_event(UiEvent::Done(Ok(())), &client, &tx);
        assert_eq!(app.agent_conversation, Some(snapshot));
    }

    #[tokio::test]
    async fn a_correction_after_interrupt_carries_the_conversation() -> anyhow::Result<()> {
        let client = crate::ollama::OllamaClient::new("http://127.0.0.1:1")?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.is_running = true;
        app.interrupted_task = Some("write a softmax kernel".to_string());
        app.current_prompt = Some("write a softmax kernel".to_string());
        app.agent_conversation = Some(vec![serde_json::json!({"role": "user", "content": "task"})]);
        app.input = "use cuda oxide instead".to_string();
        app.submit_input(&client, &tx).await;

        let (queued, resume) = app
            .task_queue
            .pop_front()
            .context("expected the correction to queue behind the running task")?;
        assert_eq!(queued, "use cuda oxide instead");
        assert!(
            resume.is_some(),
            "the interrupted conversation must ride with the correction"
        );
        assert_eq!(app.agent_conversation, None);

        Ok(())
    }

    #[tokio::test]
    async fn a_correction_without_a_snapshot_falls_back_to_the_merged_prompt() -> anyhow::Result<()>
    {
        let client = crate::ollama::OllamaClient::new("http://127.0.0.1:1")?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.is_running = true;
        app.interrupted_task = Some("write a softmax kernel".to_string());
        app.current_prompt = Some("write a softmax kernel".to_string());
        app.input = "use cuda oxide instead".to_string();
        app.submit_input(&client, &tx).await;

        let (queued, resume) = app
            .task_queue
            .pop_front()
            .context("expected the correction to queue behind the running task")?;
        assert!(queued.contains("Original task: write a softmax kernel"));
        assert!(queued.contains("use cuda oxide instead"));
        assert_eq!(resume, None);

        Ok(())
    }

    #[test]
    fn confirmation_ctrl_c_cancels_task_and_resolves_false() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.is_running = true;
        let (response_tx, mut response_rx) = tokio::sync::oneshot::channel();
        app.open_confirmation("write file 'a.txt'?".to_string(), response_tx);
        let key = event::KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        app.handle_confirmation_key(key, &client, &tx);
        assert!(!app.is_confirming());
        assert!(response_rx.try_recv() == Ok(false));
        assert!(!app.is_running);
        assert!(app.transcript.text().contains("Cancelled"));
    }

    #[tokio::test]
    async fn ctrl_c_at_idle_clears_input_without_cancel_log() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.input = "hello".to_string();
        app.cursor = 5;
        let key = event::KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        let result = app.handle_key(key, &client, &tx).await;
        assert!(!result);
        assert!(app.input.is_empty());
        assert_eq!(app.cursor, 0);
        assert!(
            !app.transcript.text().contains("Cancelled"),
            "idle Ctrl+C must not log a fake cancel"
        );
    }

    #[tokio::test]
    async fn esc_preserves_input_and_never_quits() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.input = "hello".to_string();
        app.cursor = 5;
        let key = event::KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE);
        let result = app.handle_key(key, &client, &tx).await;
        assert!(!result, "Esc must not quit the TUI");
        assert_eq!(app.input, "hello", "Esc must not clear composed input");
        assert_eq!(app.cursor, 5);
        assert!(!app.should_quit);

        // Esc on an already-empty input is also a no-op quit-wise.
        let key = event::KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE);
        let result = app.handle_key(key, &client, &tx).await;
        assert!(!result, "Esc on empty input must not quit the TUI");
        assert!(!app.should_quit);
    }

    #[tokio::test]
    async fn picker_ctrl_c_closes_picker() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let mut app = test_app();
        app.open_picker(vec!["qwen2.5-coder:7b".to_string()]);
        let key = event::KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        app.handle_picker_key(key, &client, &tx).await;
        assert!(!app.is_showing_picker());
        assert!(
            app.model.is_none(),
            "closing picker must not change the model"
        );
    }

    #[test]
    fn accept_suggestion_clamps_out_of_range_selection() {
        let mut app = test_app();
        app.input = "/mode ".to_string();
        app.selected = 99;
        app.accept_suggestion();
        assert_eq!(app.input, "/mode chat");
    }

    #[test]
    fn pull_done_event_marks_ready_and_logs_success() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.is_running = true;
        app.handle_event(
            UiEvent::PullDone {
                name: "samantha-mistral:7b".to_string(),
                result: Ok(()),
            },
            &client,
            &tx,
        );
        assert!(!app.is_running);
        assert_eq!(app.status, "ready");
        assert!(app.transcript.text().contains("Model ready"));
    }

    #[test]
    fn pull_done_event_logs_failure_without_crashing() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.is_running = true;
        app.handle_event(
            UiEvent::PullDone {
                name: "bad-model".to_string(),
                result: Err("registry not found".to_string()),
            },
            &client,
            &tx,
        );
        assert!(!app.is_running);
        assert_eq!(app.status, "ready");
        assert!(
            app.transcript
                .text()
                .contains("Failed to pull model 'bad-model'")
        );
    }

    #[test]
    fn setup_done_event_marks_ready_and_logs_success() {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434").unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.is_running = true;
        app.handle_event(UiEvent::SetupDone(Ok(())), &client, &tx);
        assert!(!app.is_running);
        assert_eq!(app.status, "ready");
        assert!(app.transcript.text().contains("Setup finished"));
    }

    #[tokio::test]
    async fn slash_command_network_error_is_logged_not_fatal() -> anyhow::Result<()> {
        // Point at a port that refuses connections so the command fails fast.
        let client = crate::ollama::OllamaClient::new("http://127.0.0.1:1")?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.input = "/model missing-model".to_string();
        app.submit_input(&client, &tx).await;
        assert!(
            app.transcript.text().contains('⚠'),
            "expected an error logged to chat"
        );

        Ok(())
    }

    /// A client for a port that refuses connections, so network calls fail fast.
    fn refused_client() -> anyhow::Result<OllamaClient> {
        OllamaClient::new("http://127.0.0.1:1")
    }

    /// A key press with no modifiers.
    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    /// A left click, press and release, at `column`, `row`.
    fn click(app: &mut App, column: u16, row: u16) {
        app.handle_mouse(mouse(MouseEventKind::Down(MouseButton::Left), column, row));
        app.handle_mouse(mouse(MouseEventKind::Up(MouseButton::Left), column, row));
    }

    /// A key press with Ctrl held.
    fn ctrl(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::CONTROL)
    }

    /// Feed each key to the app in order.
    async fn type_keys(
        app: &mut App,
        keys: &[KeyEvent],
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        for key in keys {
            app.handle_key(*key, client, tx).await;
        }
    }

    /// A mouse event of `kind` at `column`, `row`.
    fn mouse(kind: MouseEventKind, column: u16, row: u16) -> MouseEvent {
        MouseEvent {
            kind,
            column,
            row,
            modifiers: KeyModifiers::NONE,
        }
    }

    #[test]
    fn input_keys_map_to_their_actions() {
        let shift_enter = KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT);

        assert_eq!(input_action(&ctrl(KeyCode::Char('c'))), InputAction::Cancel);
        assert_eq!(
            input_action(&ctrl(KeyCode::Char('j'))),
            InputAction::Newline
        );
        assert_eq!(input_action(&ctrl(KeyCode::Char('a'))), InputAction::Home);
        assert_eq!(input_action(&ctrl(KeyCode::Char('e'))), InputAction::End);
        assert_eq!(
            input_action(&ctrl(KeyCode::Char('u'))),
            InputAction::DeleteToStart
        );
        assert_eq!(
            input_action(&ctrl(KeyCode::Char('k'))),
            InputAction::DeleteToEnd
        );
        assert_eq!(
            input_action(&ctrl(KeyCode::Char('w'))),
            InputAction::DeleteWordBefore
        );
        assert_eq!(
            input_action(&ctrl(KeyCode::Char('x'))),
            InputAction::Nothing
        );
        assert_eq!(
            input_action(&press(KeyCode::Char('\r'))),
            InputAction::Nothing
        );
        assert_eq!(input_action(&press(KeyCode::Enter)), InputAction::Submit);
        assert_eq!(input_action(&shift_enter), InputAction::Newline);
        assert_eq!(input_action(&press(KeyCode::F(1))), InputAction::Nothing);
    }

    #[test]
    fn alt_arrows_move_by_word_and_ctrl_alt_types_its_character() {
        let alt_left = KeyEvent::new(KeyCode::Left, KeyModifiers::ALT);
        let alt_right = KeyEvent::new(KeyCode::Right, KeyModifiers::ALT);
        let alt_gr_at = KeyEvent::new(
            KeyCode::Char('@'),
            KeyModifiers::CONTROL | KeyModifiers::ALT,
        );

        assert_eq!(input_action(&alt_left), InputAction::WordLeft);
        assert_eq!(input_action(&alt_right), InputAction::WordRight);
        assert_eq!(input_action(&alt_gr_at), InputAction::Insert('@'));
    }

    #[tokio::test]
    async fn line_editing_keys_reach_the_input_line() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.insert_text("fix the tests");

        let keys = [
            ctrl(KeyCode::Char('w')),
            KeyEvent::new(KeyCode::Left, KeyModifiers::ALT),
            KeyEvent::new(KeyCode::Right, KeyModifiers::ALT),
            ctrl(KeyCode::Char('a')),
            ctrl(KeyCode::Char('k')),
            ctrl(KeyCode::Char('e')),
            ctrl(KeyCode::Char('u')),
        ];
        type_keys(&mut app, &keys, &client, &tx).await;

        assert!(app.input.is_empty());

        Ok(())
    }

    #[tokio::test]
    async fn editing_keys_change_the_input_line() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();

        let keys = [
            press(KeyCode::Char('a')),
            press(KeyCode::Char('b')),
            press(KeyCode::Left),
            press(KeyCode::Backspace),
            press(KeyCode::Right),
            press(KeyCode::Home),
            press(KeyCode::Delete),
            press(KeyCode::End),
            ctrl(KeyCode::Char('j')),
            press(KeyCode::Char('c')),
        ];
        type_keys(&mut app, &keys, &client, &tx).await;

        assert_eq!(app.input, "\nc");

        Ok(())
    }

    #[tokio::test]
    async fn navigation_keys_scroll_complete_and_recall_history() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.history = vec!["earlier task".to_string()];
        app.notice("line\n".repeat(50));
        app.scroll_mode = ScrollMode::Manual;

        type_keys(&mut app, &[press(KeyCode::Up)], &client, &tx).await;
        assert_eq!(app.input, "earlier task");

        type_keys(&mut app, &[press(KeyCode::Down)], &client, &tx).await;
        assert!(app.input.is_empty());

        type_keys(&mut app, &[press(KeyCode::PageDown)], &client, &tx).await;
        assert_eq!(app.chat_scroll_offset, CHAT_SCROLL_STEP);

        type_keys(&mut app, &[press(KeyCode::PageUp)], &client, &tx).await;
        assert_eq!(app.chat_scroll_offset, 0);

        app.insert_text("/mod");
        type_keys(&mut app, &[press(KeyCode::Tab)], &client, &tx).await;
        assert_eq!(app.input, "/models");

        Ok(())
    }

    #[tokio::test]
    async fn enter_submits_a_slash_command_and_quit_ends_the_app() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();

        app.insert_text("/help");
        let after_help = app.handle_key(press(KeyCode::Enter), &client, &tx).await;

        assert!(!after_help);
        assert!(app.transcript.text().contains("Commands"));

        app.insert_text("/quit");
        let after_quit = app.handle_key(press(KeyCode::Enter), &client, &tx).await;

        assert!(after_quit);

        Ok(())
    }

    #[tokio::test]
    async fn enter_after_a_backslash_starts_a_new_line() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();

        app.insert_text("first line\\");
        app.handle_key(press(KeyCode::Enter), &client, &tx).await;
        app.insert_text("second line");

        assert_eq!(app.input, "first line\nsecond line");
        assert!(app.history.is_empty(), "nothing was submitted");

        app.handle_key(press(KeyCode::Enter), &client, &tx).await;

        assert!(app.input.is_empty());
        assert_eq!(app.history.len(), 1);

        Ok(())
    }

    #[tokio::test]
    async fn empty_input_submits_nothing() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();

        app.handle_key(press(KeyCode::Enter), &client, &tx).await;

        assert!(app.history.is_empty());
        assert!(app.transcript.is_empty());

        Ok(())
    }

    #[tokio::test]
    async fn a_task_runs_in_the_background_and_reports_done() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut app = test_app();

        app.insert_text("write a kernel");
        app.handle_key(press(KeyCode::Enter), &client, &tx).await;

        assert!(app.is_running);
        assert_eq!(app.current_prompt.as_deref(), Some("write a kernel"));

        // The refused connection fails model selection before any log line.
        let event = rx.recv().await.context("the worker must report back")?;

        assert!(matches!(job_inner(&event), UiEvent::Done(Err(_))));

        Ok(())
    }

    /// An app running a job of `kind` that never ends, numbered 1.
    fn app_running_job(kind: JobKind, tx: &mpsc::UnboundedSender<UiEvent>) -> App {
        let mut app = test_app();
        app.job_sender(tx);

        app.is_running = true;
        app.track_job(kind, tokio::spawn(std::future::pending::<()>()));

        app
    }

    #[tokio::test]
    async fn a_run_that_stops_with_an_error_is_continued_by_the_next_message() -> anyhow::Result<()>
    {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434")?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = app_running_job(JobKind::Task, &tx);
        let conversation = vec![serde_json::json!({"role": "user", "content": "fix the parser"})];
        app.current_prompt = Some("fix the parser".to_string());

        app.handle_event(UiEvent::History(conversation.clone()), &client, &tx);
        let error = "stopped: the model repeated the same tool call 5 times".to_string();
        app.handle_event(UiEvent::Done(Err(error)), &client, &tx);

        let last_turn = app.chat_history.last().map(|turn| turn.content.as_str());
        assert_eq!(
            last_turn,
            Some(
                "The run stopped with an error: stopped: the model repeated the same tool call 5 times"
            )
        );

        let next = app.task_for_submission("what happened?".to_string());
        assert_eq!(
            next,
            Some(("what happened?".to_string(), Some(conversation)))
        );

        Ok(())
    }

    #[tokio::test]
    async fn a_failed_chat_reply_keeps_its_partial_text_and_the_error() -> anyhow::Result<()> {
        let client = crate::ollama::OllamaClient::new("http://localhost:11434")?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = app_running_job(JobKind::Task, &tx);
        app.run_config.mode = AgentMode::Chat;
        app.reply = "Here is the start".to_string();

        app.handle_event(UiEvent::Done(Err("stream error".to_string())), &client, &tx);

        let last_turn = app.chat_history.last().map(|turn| turn.content.as_str());
        assert_eq!(
            last_turn,
            Some("Here is the start\n\nThe run stopped with an error: stream error")
        );
        assert!(app.interrupted_task.is_none());

        Ok(())
    }

    /// Wrap `event` as an event of job `job_id`.
    fn job_event(job_id: u64, event: UiEvent) -> UiEvent {
        let event = Box::new(event);

        UiEvent::Job { job_id, event }
    }

    #[tokio::test]
    async fn a_cancelled_task_cannot_write_to_the_transcript_or_end_the_next_task()
    -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = app_running_job(JobKind::Task, &tx);
        app.task_queue.push_back(("next task".to_string(), None));

        app.cancel_task(&client, &tx);
        app.handle_event(
            job_event(1, UiEvent::Agent(answer("late chunk"))),
            &client,
            &tx,
        );
        app.handle_event(job_event(1, UiEvent::Done(Ok(()))), &client, &tx);

        assert!(!app.transcript.text().contains("late chunk"));
        assert!(app.is_running);
        assert_eq!(app.running_job_id(), Some(2));

        Ok(())
    }

    #[tokio::test]
    async fn events_of_the_running_job_reach_the_transcript() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let job_tx = app.job_sender(&tx);
        app.track_job(JobKind::Task, tokio::spawn(std::future::pending::<()>()));

        job_tx.send(UiEvent::Agent(answer("fresh chunk")))?;
        let event = rx.recv().await.ok_or(anyhow::anyhow!("no event"))?;
        app.handle_event(event, &client, &tx);

        assert!(app.transcript.text().contains("fresh chunk"));

        Ok(())
    }

    #[tokio::test]
    async fn a_task_queued_during_a_pull_starts_when_the_pull_ends() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = app_running_job(JobKind::Command, &tx);
        app.task_queue.push_back(("queued task".to_string(), None));
        let pull_done = UiEvent::PullDone {
            name: "llama3.2:3b".to_string(),
            result: Ok(()),
        };

        app.handle_event(job_event(1, pull_done), &client, &tx);

        assert!(app.task_queue.is_empty());
        assert!(app.is_running);
        assert!(app.transcript.text().contains("Starting next queued task"));

        Ok(())
    }

    #[tokio::test]
    async fn ctrl_c_during_a_pull_does_not_bring_back_an_old_prompt() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = app_running_job(JobKind::Command, &tx);
        app.current_prompt = Some("an old finished task".to_string());

        app.cancel_task(&client, &tx);

        assert!(app.interrupted_task.is_none());
        assert!(!app.is_running);

        Ok(())
    }

    #[tokio::test]
    async fn ctrl_c_while_running_cancels_and_aborts_the_task() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.is_running = true;
        app.current_prompt = Some("long task".to_string());
        app.track_job(JobKind::Task, tokio::spawn(std::future::pending::<()>()));
        app.input = "half typed".to_string();

        app.handle_key(ctrl(KeyCode::Char('c')), &client, &tx).await;

        assert!(app.current_task.is_none());
        assert!(!app.is_running);
        assert!(app.input.is_empty());
        assert_eq!(app.interrupted_task.as_deref(), Some("long task"));

        Ok(())
    }

    #[tokio::test]
    async fn keys_reach_the_open_confirmation_dialog() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let (response_tx, mut response_rx) = tokio::sync::oneshot::channel();
        app.open_confirmation("write file 'a.txt'?".to_string(), response_tx);

        app.handle_key(press(KeyCode::Char('Y')), &client, &tx)
            .await;

        assert_eq!(response_rx.try_recv(), Ok(true));
        assert!(app.input.is_empty());

        Ok(())
    }

    #[test]
    fn an_answer_without_a_dialog_is_ignored() {
        let mut app = test_app();

        app.answer_confirmation(false);

        assert!(app.transcript.is_empty());
    }

    #[tokio::test]
    async fn choosing_without_a_picker_keeps_the_open_dialog() -> anyhow::Result<()> {
        let client = refused_client()?;
        let mut app = test_app();
        app.open_settings();

        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        app.choose_highlighted(&client, &tx).await;

        assert!(matches!(app.modal, Some(ActiveModal::Settings(_))));
        assert!(app.model.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn the_picker_moves_chooses_and_closes() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.open_picker(vec!["first".to_string(), "second".to_string()]);

        let keys = [
            press(KeyCode::Down),
            press(KeyCode::Down),
            press(KeyCode::Up),
            press(KeyCode::Down),
            press(KeyCode::Char('x')),
        ];
        type_keys(&mut app, &keys, &client, &tx).await;

        assert_eq!(app.picker().map(|picker| picker.selected), Some(1));

        type_keys(&mut app, &[press(KeyCode::Enter)], &client, &tx).await;

        assert!(!app.is_showing_picker());
        assert_eq!(app.model.as_deref(), Some("second"));

        app.open_picker(Vec::new());
        type_keys(&mut app, &[press(KeyCode::Enter)], &client, &tx).await;

        assert!(!app.is_showing_picker());

        app.open_picker(vec!["first".to_string()]);
        type_keys(&mut app, &[press(KeyCode::Esc)], &client, &tx).await;

        assert!(!app.is_showing_picker());
        assert_eq!(app.model.as_deref(), Some("second"));

        Ok(())
    }

    #[test]
    fn picker_changes_need_an_open_picker() {
        let mut app = test_app();

        app.update_picker(PickerState::select_next);

        assert!(app.picker().is_none());
    }

    #[tokio::test]
    async fn refresh_model_info_reads_the_selected_model() -> anyhow::Result<()> {
        let base_url = crate::test_support::spawn_mock_server(|_path| {
            crate::test_support::MockResponse::json(
                "200 OK",
                r#"{"models":[{"name":"other","size":1},{"name":"chosen","size":0}]}"#,
            )
        })
        .await;
        let client = OllamaClient::new(&base_url)?;
        let mut app = test_app();
        app.model = Some("chosen".to_string());
        app.server_url = "http://thor:11434".to_string();

        app.refresh_model_info(&client).await;

        assert_eq!(
            app.model_info_line(),
            "model: chosen · mode: agent · speed:   0.0 tok/s · server: http://thor:11434"
        );

        Ok(())
    }

    #[tokio::test]
    async fn an_openai_server_names_its_first_model_when_none_is_chosen() -> anyhow::Result<()> {
        let base_url = crate::test_support::spawn_mock_server(|_path| {
            crate::test_support::MockResponse::json(
                "200 OK",
                r#"{"data":[{"id":"Gemma-4-26B-A4B-NVFP4"},{"id":"qwen"}]}"#,
            )
        })
        .await;
        let served = OllamaClient::openai(&format!("{base_url}/v1"), None, true)?;
        let ollama = OllamaClient::new(&base_url)?;
        let mut app = test_app();
        let mut ollama_app = test_app();

        app.refresh_model_info(&served).await;
        ollama_app.refresh_model_info(&ollama).await;

        assert_eq!(app.model.as_deref(), Some("Gemma-4-26B-A4B-NVFP4"));
        assert_eq!(app.temperature_in_use(), Some(1.0), "Gemma's model card");
        assert_eq!(
            ollama_app.model, None,
            "Ollama picks its model on the first task"
        );

        Ok(())
    }

    #[test]
    fn the_app_keeps_the_latest_context_report() {
        let mut app = test_app();
        let context = ContextUse {
            used: 1_200,
            compact_at: 7_000,
            window: 8_192,
        };

        app.on_agent_event(AgentEvent::Context(context));

        assert_eq!(app.context, Some(context));
        assert!(
            app.transcript.is_empty(),
            "the report is not shown as a line"
        );
    }

    #[test]
    fn the_header_line_names_the_mode() {
        let mut app = test_app();

        app.run_config.mode = AgentMode::Plan;
        assert!(app.model_info_line().contains("mode: plan"));

        app.run_config.mode = AgentMode::Chat;
        assert!(app.model_info_line().contains("mode: chat"));
    }

    #[test]
    fn a_tool_call_becomes_the_current_action() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let call = AgentEvent::ToolCall {
            id: "c1".to_string(),
            name: "write_file".to_string(),
            arguments: r#"{"path":"a.txt","content":"x"}"#.to_string(),
        };

        app.handle_event(UiEvent::Log("pulling".to_string()), &client, &tx);
        app.handle_event(UiEvent::Log(String::new()), &client, &tx);
        app.handle_event(UiEvent::Agent(call), &client, &tx);

        assert_eq!(app.last_action, "write_file → a.txt");
        assert_eq!(app.transcript.text(), "pulling");

        Ok(())
    }

    #[test]
    fn chunks_measure_the_token_rate_per_window() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        let now = Instant::now();
        let one_second_ago = now
            .checked_sub(std::time::Duration::from_secs(1))
            .context("the clock must be past one second")?;

        app.rate_window_start = Some(one_second_ago);
        app.last_chunk_at = Some(now);
        app.handle_event(UiEvent::Agent(answer(&"a".repeat(400))), &client, &tx);

        assert!(app.tokens_per_sec > 0.0);
        assert_eq!(app.rate_window_chars, 0);

        let pause_start = now
            .checked_sub(STREAM_GAP * 2)
            .context("the clock must be past the stream gap")?;
        app.last_chunk_at = Some(pause_start);
        let reasoning = AgentEvent::Text {
            kind: TextKind::Reasoning,
            text: "abcd".to_string(),
        };
        app.handle_event(UiEvent::Agent(reasoning), &client, &tx);

        assert_eq!(app.rate_window_chars, 4);

        Ok(())
    }

    #[test]
    fn failed_tasks_and_setups_are_logged() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();

        app.handle_event(
            UiEvent::Done(Err("model crashed".to_string())),
            &client,
            &tx,
        );
        app.handle_event(
            UiEvent::SetupDone(Err("no network".to_string())),
            &client,
            &tx,
        );

        assert!(app.transcript.text().contains("⚠️ model crashed"));
        assert!(
            app.transcript
                .text()
                .contains("⚠️ Setup failed: no network")
        );

        Ok(())
    }

    #[tokio::test]
    async fn a_task_submitted_while_running_is_queued() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = test_app();
        app.is_running = true;

        app.insert_text("second task");
        app.handle_key(press(KeyCode::Enter), &client, &tx).await;

        assert_eq!(app.task_queue.len(), 1);
        assert!(app.transcript.text().contains("Queued"));

        Ok(())
    }

    #[test]
    fn the_mouse_scrolls_drags_and_is_ignored_behind_a_dialog() {
        let mut app = test_app();
        for index in 0..100 {
            app.notice(format!("line {index}"));
        }
        app.last_chat_area = Some(Rect::new(0, 0, 40, 20));

        app.handle_mouse(mouse(MouseEventKind::ScrollDown, 5, 5));
        assert_eq!(app.chat_scroll_offset, CHAT_SCROLL_STEP);

        app.handle_mouse(mouse(MouseEventKind::ScrollUp, 5, 5));
        assert_eq!(app.chat_scroll_offset, 0);

        app.handle_mouse(mouse(MouseEventKind::Drag(MouseButton::Left), 39, 19));
        assert_eq!(app.scroll_mode, ScrollMode::Follow);

        app.handle_mouse(mouse(MouseEventKind::Down(MouseButton::Left), 39, 0));
        assert_eq!(app.chat_scroll_offset, 0);

        app.handle_mouse(mouse(MouseEventKind::Moved, 5, 5));
        assert_eq!(app.chat_scroll_offset, 0);

        let (response_tx, _response_rx) = tokio::sync::oneshot::channel();
        app.open_confirmation("write?".to_string(), response_tx);
        app.handle_mouse(mouse(MouseEventKind::ScrollDown, 5, 5));
        assert_eq!(app.chat_scroll_offset, 0);
    }

    #[test]
    fn a_drag_in_the_text_selects_and_the_release_copies() -> anyhow::Result<()> {
        let directory = crate::test_support::unique_temp_dir("openbatrangs-fake-xclip");
        let received = directory.join("received.txt");
        let fake_xclip = directory.join("xclip");
        std::fs::write(
            &fake_xclip,
            format!("#!/bin/sh\ncat > '{}'\n", received.display()),
        )?;
        std::fs::set_permissions(
            &fake_xclip,
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )?;

        let mut app = test_app();
        app.notice("some text".to_string());
        app.last_chat_area = Some(Rect::new(0, 0, 40, 20));
        app.desktop_clipboard = Some(ClipboardProgram {
            program: fake_xclip.to_string_lossy().into_owned(),
            args: &[],
        });
        let row = app
            .transcript
            .visible_lines(38, 0, 20, false)
            .iter()
            .position(|line| line.to_string().contains("some text"))
            .context("the notice is on screen")?;
        let column = app.transcript.visible_lines(38, row, 1, false)[0]
            .to_string()
            .find("some text")
            .context("the notice's column")? as u16;

        app.handle_mouse(mouse(
            MouseEventKind::Down(MouseButton::Left),
            column,
            row as u16,
        ));
        app.handle_mouse(mouse(
            MouseEventKind::Drag(MouseButton::Left),
            column + 8,
            row as u16,
        ));
        app.handle_mouse(mouse(
            MouseEventKind::Up(MouseButton::Left),
            column + 8,
            row as u16,
        ));

        assert_eq!(app.clipboard.as_deref(), Some("some text"));
        assert_eq!(app.status, "copied 9 characters to the clipboard");
        assert_eq!(std::fs::read_to_string(&received)?, "some text");
        assert!(
            app.selection.is_some(),
            "the highlight stays after the copy"
        );

        click(&mut app, column, row as u16);
        assert_eq!(app.selection, None, "the next press clears it");

        std::fs::remove_dir_all(directory)?;
        Ok(())
    }

    #[test]
    fn a_selection_keeps_its_text_while_the_chat_scrolls() {
        let mut app = test_app();
        for index in 0..100 {
            app.notice(format!("line {index}"));
        }
        app.last_chat_area = Some(Rect::new(0, 0, 40, 20));
        app.scroll_chat(-1_000);

        app.handle_mouse(mouse(MouseEventKind::Down(MouseButton::Left), 0, 1));
        app.handle_mouse(mouse(MouseEventKind::Drag(MouseButton::Left), 9, 1));
        let selected = app.selection;

        app.handle_mouse(mouse(MouseEventKind::ScrollDown, 5, 5));

        assert_eq!(
            app.selection, selected,
            "the selection names transcript rows"
        );
    }

    #[test]
    fn a_drag_held_on_the_bottom_row_scrolls_and_extends_the_selection() {
        let mut app = test_app();
        for index in 0..100 {
            app.notice(format!("line {index}"));
        }
        app.last_chat_area = Some(Rect::new(0, 0, 40, 20));
        app.scroll_chat(-1_000);

        app.scroll_at_drag_edge();
        assert_eq!(app.chat_scroll_offset, 0, "no drag, no scroll");

        app.handle_mouse(mouse(MouseEventKind::Down(MouseButton::Left), 0, 1));
        app.handle_mouse(mouse(MouseEventKind::Drag(MouseButton::Left), 9, 25));
        let before = app.selection.map(|selection| selection.cursor.row);

        app.scroll_at_drag_edge();
        app.scroll_at_drag_edge();

        assert_eq!(app.chat_scroll_offset, 2);
        assert_eq!(
            app.selection.map(|selection| selection.cursor.row),
            before.map(|row| row + 2)
        );

        app.handle_mouse(mouse(MouseEventKind::Drag(MouseButton::Left), 9, 0));
        assert_eq!(app.drag_edge, Some((-1, Position::new(9, 0))));

        app.handle_mouse(mouse(MouseEventKind::Drag(MouseButton::Left), 9, 10));
        assert_eq!(app.drag_edge, None);

        app.handle_mouse(mouse(MouseEventKind::Up(MouseButton::Left), 9, 10));
        app.scroll_at_drag_edge();
        assert_eq!(app.chat_scroll_offset, 2, "the release stops the scrolling");
    }

    #[test]
    fn the_edge_scroll_speeds_up_while_the_drag_stays_on_the_edge() {
        let mut app = test_app();
        for index in 0..2_000 {
            app.notice(format!("line {index}"));
        }
        app.last_chat_area = Some(Rect::new(0, 0, 40, 20));
        app.scroll_chat(-100_000);
        app.handle_mouse(mouse(MouseEventKind::Down(MouseButton::Left), 0, 1));
        app.handle_mouse(mouse(MouseEventKind::Drag(MouseButton::Left), 9, 25));

        let mut steps = Vec::new();
        for _tick in 0..9 {
            let before = app.chat_scroll_offset;
            app.scroll_at_drag_edge();
            steps.push(app.chat_scroll_offset.abs_diff(before));
        }
        app.drag_edge_ticks = 1_000;
        let before = app.chat_scroll_offset;
        app.scroll_at_drag_edge();

        assert_eq!(steps, [1, 1, 1, 1, 2, 2, 2, 2, 3]);
        assert_eq!(
            app.chat_scroll_offset.abs_diff(before),
            MAX_EDGE_SCROLL_ROWS as usize
        );

        app.handle_mouse(mouse(MouseEventKind::Drag(MouseButton::Left), 9, 10));
        app.handle_mouse(mouse(MouseEventKind::Drag(MouseButton::Left), 9, 25));
        let before = app.chat_scroll_offset;
        app.scroll_at_drag_edge();

        assert_eq!(
            app.chat_scroll_offset.abs_diff(before),
            1,
            "leaving the edge starts slow again"
        );
    }

    #[test]
    fn a_drag_that_starts_on_the_scrollbar_selects_nothing() {
        let mut app = test_app();
        for index in 0..100 {
            app.notice(format!("line {index}"));
        }
        app.last_chat_area = Some(Rect::new(0, 0, 40, 20));

        app.handle_mouse(mouse(MouseEventKind::Down(MouseButton::Left), 39, 0));
        app.handle_mouse(mouse(MouseEventKind::Drag(MouseButton::Left), 39, 10));
        app.handle_mouse(mouse(MouseEventKind::Up(MouseButton::Left), 39, 10));

        assert_eq!(app.selection, None);
        assert_eq!(app.clipboard, None);
        assert_eq!(app.scroll_mode, ScrollMode::Manual);
    }

    #[test]
    fn clicking_a_line_with_a_file_path_opens_it() -> anyhow::Result<()> {
        let workspace = crate::test_support::unique_temp_dir("openbatrangs-tui-click");
        std::fs::write(workspace.join("notes.txt"), "notes")?;

        let mut app = test_app();
        app.run_config.cwd = workspace.clone();
        app.editor_terminals = &["true"];
        app.notice("no path here".to_string());
        app.notice("wrote notes.txt".to_string());
        app.last_chat_area = Some(Rect::new(0, 0, 40, 10));
        app.scroll_mode = ScrollMode::Follow;

        click(&mut app, 5, 0);
        assert!(!app.transcript.text().contains("Opening"));

        click(&mut app, 5, 1);
        assert!(app.transcript.text().contains("📂 Opening"));

        app.scroll_mode = ScrollMode::Manual;
        app.chat_scroll_offset = 1;
        click(&mut app, 5, 10);
        click(&mut app, 5, 7);

        std::fs::remove_dir_all(workspace)?;

        Ok(())
    }

    #[test]
    fn a_click_before_the_first_draw_does_nothing() {
        let mut app = test_app();

        app.click_transcript(5);

        assert!(app.transcript.is_empty());
    }

    /// An app whose transcript holds a running step with reasoning and one
    /// tool call, then a notice, drawn in a short chat area.
    fn app_with_a_step() -> App {
        let mut app = test_app();
        app.transcript.apply(AgentEvent::StepStarted {
            step: 1,
            max_steps: Some(3),
            model: "m".to_string(),
            loop_kind: crate::agent::LoopKind::Native,
        });
        app.transcript.apply(AgentEvent::Text {
            kind: TextKind::Reasoning,
            text: "**Look around**\nfirst the files".to_string(),
        });
        app.transcript.apply(AgentEvent::ToolCall {
            id: "c1".to_string(),
            name: "list_files".to_string(),
            arguments: "{}".to_string(),
        });
        app.notice("after the step".to_string());
        app.last_chat_area = Some(Rect::new(0, 0, 60, 5));

        app
    }

    #[tokio::test]
    async fn tab_switches_panes_and_arrow_keys_fold_steps() -> anyhow::Result<()> {
        let client = refused_client()?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = app_with_a_step();

        app.input = "/mo".to_string();
        app.cursor = 3;
        app.handle_key(press(KeyCode::Tab), &client, &tx).await;
        assert_eq!(app.focus_area, FocusArea::Input);
        assert_ne!(app.input, "/mo");

        app.input.clear();
        app.cursor = 0;
        app.handle_key(press(KeyCode::Tab), &client, &tx).await;
        assert_eq!(app.focus_area, FocusArea::Transcript);
        assert_eq!(
            app.transcript.focus(),
            Some(Focus {
                block: 1,
                part: Part::Header
            })
        );

        let rows_before = app.transcript.layout(57);
        type_keys(
            &mut app,
            &[press(KeyCode::Up), press(KeyCode::Enter)],
            &client,
            &tx,
        )
        .await;
        assert_eq!(
            app.transcript.focus(),
            Some(Focus {
                block: 0,
                part: Part::Tool(0)
            })
        );
        assert!(
            app.transcript.layout(57) > rows_before,
            "the tool line opened"
        );
        assert_eq!(app.scroll_mode, ScrollMode::Manual);

        let keys = [
            press(KeyCode::Up),
            press(KeyCode::Char(' ')),
            press(KeyCode::Down),
        ];
        type_keys(&mut app, &keys, &client, &tx).await;
        assert_eq!(
            app.transcript.focus(),
            Some(Focus {
                block: 0,
                part: Part::Tool(0)
            })
        );

        let bottom = app.max_chat_scroll();
        app.chat_scroll_offset = bottom;
        let keys = [
            press(KeyCode::PageUp),
            press(KeyCode::PageDown),
            press(KeyCode::Char('x')),
        ];
        type_keys(&mut app, &keys, &client, &tx).await;
        assert_eq!(app.chat_scroll_offset, bottom);
        assert!(
            app.input.is_empty(),
            "letters do not reach the input from the transcript"
        );

        app.input = "draft".to_string();
        app.handle_key(ctrl(KeyCode::Char('c')), &client, &tx).await;
        assert!(app.input.is_empty());

        app.handle_key(press(KeyCode::Esc), &client, &tx).await;
        assert_eq!(app.focus_area, FocusArea::Input);

        Ok(())
    }

    #[test]
    fn a_click_folds_the_step_under_the_pointer() {
        let mut app = app_with_a_step();
        app.scroll_mode = ScrollMode::Manual;
        app.chat_scroll_offset = 0;
        let rows_open = app.transcript.layout(57);

        click(&mut app, 5, 0);

        assert!(app.transcript.layout(57) < rows_open);
        assert_eq!(
            app.transcript.focus(),
            Some(Focus {
                block: 0,
                part: Part::Header
            })
        );

        app.last_chat_area = None;
        app.move_transcript_focus(1);
        assert_eq!(
            app.transcript.focus(),
            Some(Focus {
                block: 1,
                part: Part::Header
            })
        );
    }

    #[test]
    fn tab_into_an_empty_transcript_focuses_nothing() {
        let mut app = test_app();
        app.last_chat_area = Some(Rect::new(0, 0, 60, 5));
        app.scroll_mode = ScrollMode::Follow;

        app.focus_transcript();

        assert_eq!(app.focus_area, FocusArea::Transcript);
        assert_eq!(app.transcript.focus(), None);
        assert_eq!(app.scroll_mode, ScrollMode::Follow);
    }

    #[test]
    fn a_jump_back_to_the_newest_blocks_follows_the_output() {
        let mut app = test_app();
        app.transcript = Transcript::new(2);
        for index in 0..6 {
            app.notice(format!("line {index}"));
        }
        app.transcript.load_older(4);
        app.scroll_mode = ScrollMode::Manual;

        app.notice("newest".to_string());
        app.sync_transcript_scroll();

        assert_eq!(app.scroll_mode, ScrollMode::Follow);
        assert!(app.transcript.text().ends_with("newest"));
    }

    /// The first chat reply of [`asking_server`]: one `ask_user` call.
    const ASK_STREAM: &str = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"q1\",",
        "\"type\":\"function\",\"function\":{\"name\":\"ask_user\",",
        "\"arguments\":\"{\\\"question\\\":\\\"Which file?\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n",
    );

    /// The later chat replies of [`asking_server`]: a plain answer.
    const ANSWER_STREAM: &str =
        "data: {\"choices\":[{\"delta\":{\"content\":\"Fixed main.rs\"}}]}\n\ndata: [DONE]\n\n";

    /// A mock OpenAI server whose model first asks which file to fix, then
    /// answers.
    async fn asking_server() -> anyhow::Result<OllamaClient> {
        let chats = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let models = r#"{"data":[{"id":"served","max_model_len":8192}]}"#;

        let base_url = crate::test_support::spawn_mock_server(move |path| {
            match path.ends_with("/chat/completions") {
                true => chat_reply(&chats),
                false => crate::test_support::MockResponse::json("200 OK", models),
            }
        })
        .await;

        OllamaClient::openai(&format!("{base_url}/v1"), None, true)
    }

    /// The question for the first chat request, the answer after it.
    fn chat_reply(chats: &std::sync::atomic::AtomicUsize) -> crate::test_support::MockResponse {
        let replies = [ASK_STREAM, ANSWER_STREAM];
        let index = chats
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            .min(1);

        crate::test_support::MockResponse::json("200 OK", replies[index])
    }

    /// Handle worker events until the task reports done; returns the last
    /// conversation snapshot the run sent.
    async fn run_until_done(
        app: &mut App,
        rx: &mut mpsc::UnboundedReceiver<UiEvent>,
        client: &OllamaClient,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) -> anyhow::Result<Vec<Value>> {
        let mut snapshot = Vec::new();
        let mut is_done = false;

        while !is_done {
            let event = rx.recv().await.context("the worker must report back")?;
            is_done = matches!(job_inner(&event), UiEvent::Done(_));
            snapshot = history_of(job_inner(&event)).unwrap_or(snapshot);

            app.handle_event(event, client, tx);
        }

        Ok(snapshot)
    }

    /// The event a job event carries, or the event itself.
    fn job_inner(event: &UiEvent) -> &UiEvent {
        match event {
            UiEvent::Job { event, .. } => event,
            _other => event,
        }
    }

    #[test]
    fn job_inner_passes_an_untagged_event_through() {
        let event = UiEvent::Log("plain".to_string());

        assert!(matches!(job_inner(&event), UiEvent::Log(_)));
    }

    /// The conversation a history event carries.
    fn history_of(event: &UiEvent) -> Option<Vec<Value>> {
        match event {
            UiEvent::History(messages) => Some(messages.clone()),
            _other => None,
        }
    }

    #[tokio::test]
    async fn the_next_message_answers_the_question_and_continues_the_run() -> anyhow::Result<()> {
        let client = asking_server().await?;
        let (tx, mut rx) = mpsc::unbounded_channel();
        let workspace = crate::test_support::unique_temp_dir("openbatrangs-tui-ask");
        let mut app = test_app();
        app.run_config.cwd = workspace.clone();

        app.insert_text("fix the bug");
        app.handle_key(press(KeyCode::Enter), &client, &tx).await;
        run_until_done(&mut app, &mut rx, &client, &tx).await?;

        assert!(app.transcript.text().contains("Which file?"));
        assert!(
            app.interrupted_task
                .as_deref()
                .is_some_and(|task| task.contains("Which file?"))
        );
        assert!(app.agent_conversation.is_some());

        app.insert_text("src/main.rs");
        app.handle_key(press(KeyCode::Enter), &client, &tx).await;
        let history = run_until_done(&mut app, &mut rx, &client, &tx).await?;

        let contents: Vec<String> = history.iter().map(|message| message.to_string()).collect();
        assert!(contents.iter().any(|message| message.contains("ask_user")));
        assert!(
            contents
                .iter()
                .any(|message| message.contains("question is shown to the user"))
        );
        assert!(
            contents
                .iter()
                .any(|message| message.contains("\"content\":\"src/main.rs\""))
        );
        assert!(app.transcript.text().contains("Fixed main.rs"));
        assert!(app.interrupted_task.is_none());
        assert!(app.agent_conversation.is_some());

        std::fs::remove_dir_all(workspace)?;
        Ok(())
    }

    #[test]
    fn the_stats_table_holds_this_machines_figures() {
        let mut app = test_app();
        app.system_stats = SystemStats {
            gpu_name: Some("Thor".to_string()),
            gpu_util_percent: Some(42.0),
            cpu_cores: 14,
            ..SystemStats::default()
        };

        let table = app.stats_table();

        assert_eq!(table.rows.len(), 1, "no server row without a remote server");
        assert_eq!(table.rows[0].name, "local");
        assert_eq!(table.rows[0].figures[..2], ["Thor", "42%"]);
    }

    #[test]
    fn a_server_address_without_a_host_names_the_server_by_its_address() {
        let mut app = test_app();
        let feed = ServerStatsFeed::default();
        feed.store(crate::perf::ServerStats::from_bodies(
            None,
            Some("llamacpp:requests_processing 1\n"),
            None,
        ));
        app.server_url = "thor-without-scheme".to_string();
        app.server_feed = Some(feed);

        let table = app.stats_table();

        assert_eq!(table.notes[0].name, "thor-without-scheme");
        assert_eq!(table.notes[0].text, "running   1");
    }

    #[test]
    fn a_question_with_options_opens_the_dialog_and_keeps_the_task() {
        let mut app = test_app();
        app.current_prompt = Some("add logging".to_string());

        app.on_agent_event(AgentEvent::AskUser {
            question: Question {
                text: "Which crate?".to_string(),
                options: vec!["log".to_string(), "tracing".to_string()],
                is_multiple: false,
            },
        });

        assert!(matches!(app.modal, Some(ActiveModal::Choice(_))));
        assert_eq!(
            app.interrupted_task.as_deref(),
            Some("add logging\n\nYou asked the user: Which crate?")
        );
    }
}

/// The panel's model line: the name, then each detail the server reported.
///
/// Ollama reports a size, parameter count, quantization and context length. An
/// OpenAI-compatible server often reports none of them, so a missing detail is
/// left out of the line in place of a placeholder.
fn model_summary(model: &OllamaModel) -> String {
    let details = model.details.clone().unwrap_or_default();
    let size =
        (model.size > 0).then(|| format!("size: {:.1} GB", model.size as f64 / BYTES_PER_GIGABYTE));
    let context = details
        .context_length
        .filter(|length| *length > 0)
        .map(|length| format!("context: {length}"));

    let reported = [
        size,
        details
            .parameter_size
            .map(|parameters| format!("parameters: {parameters}")),
        details
            .quantization_level
            .map(|quantization| format!("quantization: {quantization}")),
        context,
    ];
    let name = format!("model: {}", model.name);

    std::iter::once(name)
        .chain(reported.into_iter().flatten())
        .collect::<Vec<_>>()
        .join(" · ")
}

#[cfg(test)]
mod model_summary_tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn a_model_with_every_detail_lists_them_all() -> anyhow::Result<()> {
        let model: OllamaModel = serde_json::from_value(serde_json::json!({
            "name": "qwen2.5-coder:7b",
            "size": 4_700_000_000_u64,
            "details": {
                "parameter_size": "7.6B",
                "quantization_level": "Q4_K_M",
                "context_length": 32_768
            }
        }))?;

        let summary = model_summary(&model);

        assert!(summary.starts_with("model: qwen2.5-coder:7b · "));
        assert!(summary.ends_with(" · parameters: 7.6B · quantization: Q4_K_M · context: 32768"));

        Ok(())
    }

    #[test]
    fn a_model_without_details_shows_only_its_name() -> anyhow::Result<()> {
        let model: OllamaModel =
            serde_json::from_value(serde_json::json!({ "name": "Gemma-4-26B-A4B-NVFP4" }))?;

        assert_eq!(model_summary(&model), "model: Gemma-4-26B-A4B-NVFP4");

        Ok(())
    }

    #[test]
    fn stationary_drag_during_streaming_does_not_create_selection() {
        let mut app = App::new(
            &Cli::parse_from(["openbatrangs"]),
            Arc::new(Mutex::new(None)),
        );
        app.last_chat_area = Some(Rect::new(0, 0, 60, 10));
        for index in 0..20 {
            app.notice(format!("line {index}"));
        }

        let cell = Position::new(5, 3);
        app.press_at(cell);
        for index in 20..35 {
            app.notice(format!("line {index}"));
        }
        app.drag_to(cell);

        assert_eq!(
            app.selection, None,
            "auto-scroll under an unmoving pointer must not select text"
        );
    }

    #[tokio::test]
    async fn esc_clears_active_selection_without_losing_input() -> anyhow::Result<()> {
        let client = OllamaClient::new("http://127.0.0.1:9")?;
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = App::new(
            &Cli::parse_from(["openbatrangs"]),
            Arc::new(Mutex::new(None)),
        );
        app.input = "keep me".to_string();
        app.cursor = 7;
        app.selection = Some(Selection {
            anchor: TextPoint { row: 1, column: 0 },
            cursor: TextPoint { row: 5, column: 4 },
        });

        app.handle_key(
            KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE),
            &client,
            &tx,
        )
        .await;

        assert_eq!(app.selection, None);
        assert_eq!(app.input, "keep me");
        Ok(())
    }

    #[test]
    fn tool_call_progress_updates_action_and_stream_chars() {
        let mut app = App::new(
            &Cli::parse_from(["openbatrangs"]),
            Arc::new(Mutex::new(None)),
        );

        app.on_agent_event(AgentEvent::ToolCallProgress {
            name: "write_file".to_string(),
            bytes: 2_560,
            delta_chars: 120,
        });

        assert_eq!(app.last_action, "drafting write_file (2.5 KB)");
        assert_eq!(app.stream_chars, 120);

        app.on_agent_event(AgentEvent::ToolCallProgress {
            name: "read_file".to_string(),
            bytes: 80,
            delta_chars: 4,
        });

        assert_eq!(app.last_action, "calling read_file");
    }

    #[test]
    fn dragging_in_input_box_selects_and_copies_input_text() {
        let mut app = App::new(
            &Cli::parse_from(["openbatrangs"]),
            Arc::new(Mutex::new(None)),
        );
        app.last_chat_area = Some(Rect::new(0, 0, 60, 15));
        app.last_input_area = Some(Rect::new(0, 16, 60, 5));
        app.notice("transcript bottom line".to_string());
        app.input = "hello ironwooda world".to_string();
        app.cursor = app.input.len();

        let event = |kind, column, row| MouseEvent {
            kind,
            column,
            row,
            modifiers: KeyModifiers::NONE,
        };
        // Inner input starts at (x=1, y=17); "ironwooda" is columns 6..=14.
        app.handle_mouse(event(MouseEventKind::Down(MouseButton::Left), 7, 17));
        app.handle_mouse(event(MouseEventKind::Drag(MouseButton::Left), 15, 17));
        app.handle_mouse(event(MouseEventKind::Up(MouseButton::Left), 15, 17));

        assert_eq!(app.selection_pane, SelectionPane::Input);
        assert_eq!(app.clipboard.as_deref(), Some("ironwooda"));
        assert!(app.selection.is_some());
    }

    #[test]
    fn clicking_outside_chat_and_input_does_not_select_transcript() {
        let mut app = App::new(
            &Cli::parse_from(["openbatrangs"]),
            Arc::new(Mutex::new(None)),
        );
        app.last_chat_area = Some(Rect::new(0, 0, 60, 15));
        app.last_input_area = Some(Rect::new(0, 17, 60, 5));
        app.notice("bottom chat line".to_string());

        let event = |kind, column, row| MouseEvent {
            kind,
            column,
            row,
            modifiers: KeyModifiers::NONE,
        };
        // Row 15 is the status bar between chat and input.
        app.handle_mouse(event(MouseEventKind::Down(MouseButton::Left), 2, 15));
        app.handle_mouse(event(MouseEventKind::Drag(MouseButton::Left), 12, 15));
        app.handle_mouse(event(MouseEventKind::Up(MouseButton::Left), 12, 15));

        assert_eq!(app.selection, None);
        assert_eq!(app.clipboard, None);
    }
}
