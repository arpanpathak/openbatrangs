//! Runtime configuration types shared by the one-shot CLI and the TUI.

use super::args::Cli;
use crate::constants::cli::{DEFAULT_SEARXNG_URL, THOR_KEY_FILE, THOR_OPENAI_URL};
use std::path::PathBuf;

/// Agent execution mode selected in the TUI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AgentMode {
    /// Full agentic loop with tools.
    Agent,
    /// Planning-only: read-only, no writes or shell commands.
    Plan,
    /// Plain chat: no tools, just conversation and code.
    Chat,
}

/// Preferences used for automatic model selection.
#[derive(Clone)]
pub(crate) struct ModelPrefs {
    /// Explicit model tag; `None` means auto-select.
    pub(crate) model: Option<String>,
    /// If `true`, never auto-pull a model.
    pub(crate) is_auto_pull_disabled: bool,
    /// Minimum acceptable context window.
    pub(crate) min_context: u64,
}

/// Runtime settings shared by the one-shot agent and the TUI worker.
#[derive(Clone)]
pub(crate) struct AgentRunConfig {
    /// Workspace directory for the agent.
    pub(crate) cwd: PathBuf,
    /// Maximum agent iterations, or `None` for no limit.
    pub(crate) max_steps: Option<usize>,
    /// Sampling temperature set by the user, or `None` for the model card's.
    pub(crate) temperature: Option<f64>,
    /// Whether thinking models reason before they answer (OpenAI-compatible
    /// servers only). `--no-think` turns it off; `/settings` changes it.
    pub(crate) think: bool,
    /// Disable file writes and shell commands.
    pub(crate) is_read_only: bool,
    /// Ask before mutating actions.
    pub(crate) should_confirm: bool,
    /// Run shell commands in the operating-system sandbox.
    pub(crate) use_sandbox: bool,
    /// Agent vs planning vs chat mode.
    pub(crate) mode: AgentMode,
    /// Stream the model's internal reasoning in agent mode.
    pub(crate) show_thinking: bool,
    /// Upper limit on the context window; `None` uses the model's own length.
    pub(crate) max_ctx: Option<u64>,
    /// Base URL of the SearXNG instance the web tools search.
    pub(crate) searxng_url: String,
    /// Bearer key sent with each search, for a search behind the Thor's agent.
    pub(crate) search_key: Option<String>,
}

/// Build model-selection preferences from parsed CLI arguments.
pub(crate) fn model_prefs_from_cli(cli: &Cli) -> ModelPrefs {
    ModelPrefs {
        model: cli.model.clone(),
        is_auto_pull_disabled: cli.is_auto_pull_disabled,
        min_context: cli.min_context as u64,
    }
}

/// Build the shared agent runtime configuration from parsed CLI arguments.
pub(crate) fn agent_run_config(cli: &Cli) -> AgentRunConfig {
    AgentRunConfig {
        cwd: cli.cwd.clone(),
        max_steps: cli.max_steps,
        temperature: cli.temperature,
        think: !cli.is_thinking_disabled,
        is_read_only: cli.is_read_only,
        should_confirm: cli.should_confirm,
        use_sandbox: !cli.is_sandbox_disabled,
        mode: AgentMode::Agent,
        show_thinking: true,
        max_ctx: cli.max_ctx,
        searxng_url: searxng_url(cli),
        search_key: search_key(cli),
    }
}

/// The SearXNG endpoint: `--searxng-url` / `OPENBATRANGS_SEARXNG_URL` first,
/// `search_engine_url` from `config.toml` second, and the Thor Tailscale
/// default (`DEFAULT_SEARXNG_URL`) last.
pub(crate) fn searxng_url(cli: &Cli) -> String {
    cli.searxng_url
        .as_deref()
        .unwrap_or(DEFAULT_SEARXNG_URL)
        .trim_end_matches('/')
        .to_string()
}

/// The key a search sends: `--api-key-file` when searching through Thor, else
/// the matching provider's `api_key` from `config.toml`, else the Thor key
/// file under `$HOME` when searching through Thor.
pub(crate) fn search_key(cli: &Cli) -> Option<String> {
    if searches_through_thor(cli)
        && let Some(key_file) = &cli.api_key_file
    {
        return read_trimmed_key(key_file);
    }

    if let Some(config_key) = cli
        .config_search_key
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty())
    {
        return Some(config_key.to_string());
    }

    if !searches_through_thor(cli) {
        return None;
    }

    thor_key(cli, home_directory())
}

/// Whether web searches go to the Thor's agent: either by default fallback or
/// by explicit configuration pointing to `THOR_OPENAI_URL`.
fn searches_through_thor(cli: &Cli) -> bool {
    searxng_url(cli) == THOR_OPENAI_URL
}

/// The Thor's access key, without surrounding whitespace, or `None` when the
/// key file cannot be read.
fn thor_key(cli: &Cli, home: Option<PathBuf>) -> Option<String> {
    let key_file = thor_key_file(cli, home)?;

    read_trimmed_key(&key_file)
}

/// Read a key file and trim surrounding whitespace, or `None` when unreadable.
fn read_trimmed_key(path: &std::path::Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|key| key.trim().to_string())
        .filter(|key| !key.is_empty())
}

/// The file holding the Thor's access key: `--api-key-file`, else
/// `THOR_KEY_FILE` under `home`.
pub(crate) fn thor_key_file(cli: &Cli, home: Option<PathBuf>) -> Option<PathBuf> {
    let home_key_file = home.map(|home| home.join(THOR_KEY_FILE));

    cli.api_key_file.clone().or(home_key_file)
}

/// The user's home directory from `$HOME`.
pub(crate) fn home_directory() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

/// Whether a flag names the model server: `--openai-url`, `--ollama-url` or
/// `--thor`. A named server takes precedence over every provider.
pub(crate) fn names_server(cli: &Cli) -> bool {
    cli.openai_url.is_some() || cli.ollama_url.is_some() || cli.thor
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn sample_cli() -> Cli {
        Cli::parse_from([
            "openbatrangs",
            "--model",
            "qwen2.5-coder:3b",
            "--max-steps",
            "4",
            "--read-only",
            "--confirm",
            "--no-auto-pull",
            "--min-context",
            "4096",
        ])
    }

    #[test]
    fn model_prefs_reflect_cli_options() {
        let prefs = model_prefs_from_cli(&sample_cli());

        assert_eq!(prefs.model.as_deref(), Some("qwen2.5-coder:3b"));
        assert!(prefs.is_auto_pull_disabled);
        assert_eq!(prefs.min_context, 4_096);
    }

    #[test]
    fn agent_run_config_uses_agent_mode_and_thinking() {
        let config = agent_run_config(&sample_cli());

        assert_eq!(config.mode, AgentMode::Agent);
        assert!(config.show_thinking);
        assert!(config.is_read_only);
        assert!(config.should_confirm);
        assert_eq!(config.max_steps, Some(4));
        assert_eq!(config.max_ctx, None);
    }

    #[test]
    fn agent_mode_variants_are_distinct() {
        assert_ne!(AgentMode::Agent, AgentMode::Plan);
        assert_ne!(AgentMode::Plan, AgentMode::Chat);
        assert_ne!(AgentMode::Chat, AgentMode::Agent);
    }

    #[test]
    fn model_prefs_default_when_model_omitted() {
        let cli = Cli::parse_from(["openbatrangs"]);
        let prefs = model_prefs_from_cli(&cli);

        assert!(prefs.model.is_none());
        assert!(!prefs.is_auto_pull_disabled);
        assert_eq!(prefs.min_context, 8_192);
    }

    #[test]
    fn searxng_url_defaults_to_thor_and_trims_the_trailing_slash() {
        let cli = Cli::parse_from(["openbatrangs"]);

        assert_eq!(agent_run_config(&cli).searxng_url, THOR_OPENAI_URL);

        let flagged = Cli::parse_from(["openbatrangs", "--searxng-url", "http://thor:8080/"]);

        assert_eq!(agent_run_config(&flagged).searxng_url, "http://thor:8080");
        assert_eq!(agent_run_config(&flagged).search_key, None);
    }

    #[test]
    fn thor_searches_through_the_agent() {
        let cli = Cli::parse_from(["openbatrangs", "--thor"]);

        assert_eq!(agent_run_config(&cli).searxng_url, THOR_OPENAI_URL);

        let named = Cli::parse_from([
            "openbatrangs",
            "--thor",
            "--searxng-url",
            "http://other:8888",
        ]);

        assert_eq!(agent_run_config(&named).searxng_url, "http://other:8888");
        assert_eq!(agent_run_config(&named).search_key, None);
    }

    #[test]
    fn search_sends_matching_provider_key_or_key_file() -> anyhow::Result<()> {
        let mut from_config = Cli::parse_from(["openbatrangs"]);
        from_config.config_search_key = Some("config-secret".to_string());

        assert_eq!(search_key(&from_config), Some("config-secret".to_string()));

        let directory = crate::test_support::unique_temp_dir("openbatrangs-search-key");
        let key_file = directory.join("api-key");
        std::fs::write(&key_file, "  secret\n")?;

        let key_arg = key_file.display().to_string();
        let mut flagged = Cli::parse_from(["openbatrangs", "--thor", "--api-key-file", &key_arg]);
        flagged.config_search_key = Some("config-secret".to_string());

        assert_eq!(search_key(&flagged), Some("secret".to_string()));
        Ok(())
    }

    #[test]
    fn thor_key_is_missing_without_a_key_file_or_home() {
        let cli = Cli::parse_from(["openbatrangs", "--thor"]);

        assert_eq!(thor_key(&cli, None), None);
    }
}
