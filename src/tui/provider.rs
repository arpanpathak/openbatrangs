//! # Choosing and adding providers
//!
//! The provider picker lists the providers in the config file, then
//! "Add a provider…", and "Local Ollama" when the file holds none. It opens
//! at launch when no flag names the server and no provider is chosen, and
//! with `/provider`. It is the model picker with other rows.
//!
//! Adding a provider asks for its kind in the same picker: a built-in
//! provider, or a server of your own. A server of your own then needs a
//! name and a URL, typed on the input line. Last comes the API key, which
//! the input line shows as dots. The new table is written to the config
//! file, and the provider is used at once.

use super::UiEvent;
use super::app::{App, PickerPurpose, ProviderChoice};
use super::worker::refresh_models_in_background;
use crate::cli::{Cli, ConfigFile, add_provider, names_server, save_settings};
use crate::constants::cli::{BUILT_IN_PROVIDERS, DEFAULT_OLLAMA_URL, DEFAULT_SEARXNG_URL};
use crate::ollama::OllamaClient;
use std::borrow::Cow;
use tokio::sync::mpsc;

/// The step of adding a provider that the next input line answers.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum ProviderForm {
    /// The name of a server of your own.
    Name,
    /// The URL of the server called `name`.
    Url {
        /// The name typed in the step before.
        name: String,
    },
    /// The API key of the provider `name`.
    Key {
        /// Provider name.
        name: String,
        /// Server address; `None` for a built-in provider.
        url: Option<String>,
    },
}

impl App {
    /// At launch, open the provider picker unless a flag names the server
    /// or a provider is already chosen.
    pub(super) fn offer_providers(&mut self, cli: &Cli) {
        if self.provider.is_some() || names_server(cli) {
            return;
        }

        self.open_provider_picker();
    }

    /// Open the provider picker on the providers in the config file, or
    /// show why the file cannot be read.
    pub(super) fn open_provider_picker(&mut self) {
        match ConfigFile::load(&self.config_path) {
            Ok(config) => self.open_provider_rows(config),
            Err(error) => self.notice(format!("⚠️ {error:#}")),
        }
    }

    /// Open the picker with a row per provider in `config`, then the row
    /// that adds one, and the local Ollama when `config` holds none.
    fn open_provider_rows(&mut self, config: ConfigFile) {
        let width = config.providers.keys().map(String::len).max().unwrap_or(0);
        let has_providers = !config.providers.is_empty();
        let mut rows = Vec::new();
        let mut choices = Vec::new();

        for (name, provider) in config.providers {
            rows.push(format!("{name:width$}  {}", provider.url));
            choices.push(ProviderChoice::Named(name));
        }

        rows.push("Add a provider…".to_string());
        choices.push(ProviderChoice::Add);

        if !has_providers {
            rows.push(format!("Local Ollama ({DEFAULT_OLLAMA_URL})"));
            choices.push(ProviderChoice::LocalOllama);
        }

        self.open_picker_for(rows, PickerPurpose::Provider(choices));
    }

    /// Open the picker of what to add: each built-in provider, then a
    /// server of your own.
    fn open_provider_kinds(&mut self) {
        let mut rows = Vec::new();
        let mut choices = Vec::new();

        for provider in BUILT_IN_PROVIDERS {
            rows.push(provider.label.to_string());
            choices.push(ProviderChoice::BuiltIn(provider.name));
        }

        rows.push("Your own server".to_string());
        choices.push(ProviderChoice::Own);

        self.open_picker_for(rows, PickerPurpose::Provider(choices));
    }

    /// Act on the row `selected` of the provider picker with `choices`.
    pub(super) fn choose_provider(
        &mut self,
        choices: Vec<ProviderChoice>,
        selected: usize,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        let Some(choice) = choices.into_iter().nth(selected) else {
            return;
        };

        match choice {
            ProviderChoice::Named(name) => {
                let outcome = self.switch_provider(&name, tx);
                self.report(outcome);
            }
            ProviderChoice::Add => self.open_provider_kinds(),
            ProviderChoice::LocalOllama => {
                let outcome = self.use_local_ollama(tx);
                self.report(outcome);
            }
            ProviderChoice::BuiltIn(name) => self.ask_provider_form(ProviderForm::Key {
                name: name.to_string(),
                url: None,
            }),
            ProviderChoice::Own => self.ask_provider_form(ProviderForm::Name),
        }
    }

    /// Show the question of `step`; the next input line answers it.
    fn ask_provider_form(&mut self, step: ProviderForm) {
        let question = match &step {
            ProviderForm::Name => "Name for the server, then Enter (Ctrl+C cancels):".to_string(),
            ProviderForm::Url { name } => {
                format!("URL of {name}, such as http://192.168.1.20:8000/v1:")
            }
            ProviderForm::Key { name, .. } => {
                format!("API key for {name}, shown as dots (Enter for none):")
            }
        };

        self.notice(question);
        self.provider_form = Some(step);
    }

    /// Take `answer` as the reply to `step`: ask the next question, or after
    /// the key, add the provider and use it.
    pub(super) fn answer_provider_form(
        &mut self,
        step: ProviderForm,
        answer: String,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) {
        match step {
            ProviderForm::Name => self.ask_provider_form(ProviderForm::Url { name: answer }),
            ProviderForm::Url { name } => self.ask_provider_form(ProviderForm::Key {
                name,
                url: (!answer.is_empty()).then_some(answer),
            }),
            ProviderForm::Key { name, url } => {
                let outcome = self.add_and_switch(&name, url.as_deref(), &answer, tx);
                self.report(outcome);
            }
        }
    }

    /// Write the provider `name` into the config file, then use it. An empty
    /// `key` writes no key.
    fn add_and_switch(
        &mut self,
        name: &str,
        url: Option<&str>,
        key: &str,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) -> anyhow::Result<()> {
        let key = (!key.is_empty()).then_some(key);
        add_provider(&self.config_path, name, url, key)?;

        self.notice(format!("✅ Added {name} to {}", self.config_path.display()));

        self.switch_provider(name, tx)
    }

    /// Show the error of a failed provider action in the transcript.
    fn report(&mut self, outcome: anyhow::Result<()>) {
        if let Err(error) = outcome {
            self.notice(format!("⚠️ {error:#}"));
        }
    }

    /// Use the provider `name` from the config file for every later task and
    /// command, with its key and its thinking and temperature settings. The
    /// model is chosen again for the new server.
    pub(super) fn switch_provider(
        &mut self,
        name: &str,
        tx: &mpsc::UnboundedSender<UiEvent>,
    ) -> anyhow::Result<()> {
        let mut config = ConfigFile::load(&self.config_path)?;
        let file_search_url = config.search_engine_url.take();
        let provider_keys: Vec<(String, String)> = config
            .providers
            .values()
            .filter_map(|provider| {
                provider
                    .api_key
                    .as_ref()
                    .map(|key| (provider.url.trim_end_matches('/').to_string(), key.clone()))
            })
            .collect();
        let mut provider = config.into_provider(name)?;
        let think = provider.think.unwrap_or(true);
        let key = provider.api_key.take();
        let search_url = provider
            .search_engine_url
            .take()
            .or(file_search_url)
            .unwrap_or_else(|| DEFAULT_SEARXNG_URL.to_string());
        let trimmed_search_url = search_url.trim().trim_end_matches('/').to_string();
        let client = provider.client(key, think)?;

        self.run_config.think = think;
        self.run_config.temperature = provider.temperature;
        self.run_config.search_key = provider_keys
            .iter()
            .find_map(|(url, api_key)| (url == &trimmed_search_url).then(|| api_key.clone()));
        self.run_config.searxng_url = trimmed_search_url;

        self.provider = Some(name.to_string());
        self.notice(format!("✅ Provider {name} ({})", client.base_url));
        self.use_client(client, tx);

        Ok(())
    }

    /// Use the local Ollama for every later task and command, without
    /// writing the config file.
    fn use_local_ollama(&mut self, tx: &mpsc::UnboundedSender<UiEvent>) -> anyhow::Result<()> {
        let client = OllamaClient::new(DEFAULT_OLLAMA_URL)?;

        self.provider = None;
        self.notice(format!("✅ Local Ollama ({DEFAULT_OLLAMA_URL})"));
        self.use_client(client, tx);

        Ok(())
    }

    /// Make `client` the client of later tasks and commands, and choose the
    /// model again from its server without blocking the UI.
    fn use_client(&mut self, client: OllamaClient, tx: &mpsc::UnboundedSender<UiEvent>) {
        self.model = None;
        self.model_info = None;
        self.server_url = client.base_url.clone();
        self.watch_server(&client);
        refresh_models_in_background(client.clone(), tx.clone());
        self.switched_client = Some(client);
    }

    /// Save the thinking and temperature settings to the table of the
    /// provider in use, so they hold after a restart. Without a provider
    /// they last for the session only.
    pub(super) fn save_provider_settings(&mut self) {
        let Some(name) = &self.provider else {
            return;
        };

        let outcome = save_settings(
            &self.config_path,
            name,
            self.run_config.think,
            self.run_config.temperature,
        );

        self.report(outcome);
    }

    /// The input line as drawn: dots in place of an API key being typed.
    pub(super) fn shown_input(&self) -> Cow<'_, str> {
        let is_secret = matches!(self.provider_form, Some(ProviderForm::Key { .. }));

        match is_secret {
            true => Cow::Owned("•".repeat(self.input.chars().count())),
            false => Cow::Borrowed(&self.input),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{config_file_with, served_model_server};
    use clap::Parser;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use std::sync::{Arc, Mutex};
    use tokio::sync::mpsc;

    /// An app whose config file holds `text`.
    fn app_with_config(text: &str) -> anyhow::Result<App> {
        let cli = Cli::parse_from(["openbatrangs"]);
        let mut app = App::new(&cli, Arc::new(Mutex::new(None)));
        app.config_path = config_file_with(text)?;

        Ok(app)
    }

    /// Press each key in `codes`, with `modifiers` held.
    async fn press_with(
        app: &mut App,
        codes: &[KeyCode],
        modifiers: KeyModifiers,
    ) -> anyhow::Result<()> {
        let client = OllamaClient::new("http://127.0.0.1:1")?;
        let (tx, _rx) = mpsc::unbounded_channel();

        for code in codes {
            app.handle_key(KeyEvent::new(*code, modifiers), &client, &tx)
                .await;
        }

        Ok(())
    }

    /// Press each key in `codes`.
    async fn press(app: &mut App, codes: &[KeyCode]) -> anyhow::Result<()> {
        press_with(app, codes, KeyModifiers::NONE).await
    }

    /// Type `text` without pressing Enter.
    async fn type_text(app: &mut App, text: &str) -> anyhow::Result<()> {
        let codes: Vec<KeyCode> = text.chars().map(KeyCode::Char).collect();

        press(app, &codes).await
    }

    /// The rows of the open picker; empty when none is open.
    fn rows(app: &App) -> Vec<String> {
        app.picker()
            .map(|picker| picker.rows.clone())
            .unwrap_or_default()
    }

    #[test]
    fn launch_offers_the_picker_unless_a_server_or_provider_is_named() -> anyhow::Result<()> {
        let mut plain = app_with_config("")?;
        let mut chosen = app_with_config("")?;
        chosen.provider = Some("box".to_string());
        let mut flagged = app_with_config("")?;
        let flag = Cli::parse_from(["openbatrangs", "--ollama-url", "http://box:11434"]);

        plain.offer_providers(&Cli::parse_from(["openbatrangs"]));
        chosen.offer_providers(&Cli::parse_from(["openbatrangs"]));
        flagged.offer_providers(&flag);

        assert_eq!(
            rows(&plain),
            vec![
                "Add a provider…".to_string(),
                format!("Local Ollama ({DEFAULT_OLLAMA_URL})")
            ]
        );
        assert!(!chosen.is_showing_picker());
        assert!(!flagged.is_showing_picker());
        Ok(())
    }

    #[test]
    fn the_picker_lists_the_providers_then_the_add_row() -> anyhow::Result<()> {
        let mut app = app_with_config(
            "[deepseek]\napi_key = \"k\"\n[home-gpu]\nurl = \"http://192.168.1.20:8000/v1\"\n",
        )?;

        app.open_provider_picker();

        assert_eq!(
            rows(&app),
            vec![
                "deepseek  https://api.deepseek.com/v1",
                "home-gpu  http://192.168.1.20:8000/v1",
                "Add a provider…",
            ]
        );
        Ok(())
    }

    #[test]
    fn an_unreadable_config_file_is_shown_instead_of_the_picker() -> anyhow::Result<()> {
        let mut app = app_with_config("[deepseek\n")?;

        app.open_provider_picker();

        assert!(!app.is_showing_picker());
        assert!(app.transcript.text().contains("is not a valid config file"));
        Ok(())
    }

    #[tokio::test]
    async fn a_server_of_your_own_is_added_and_used() -> anyhow::Result<()> {
        let server_url = served_model_server().await;
        let mut app = app_with_config("# my servers\nsearch_engine_url = \"http://search\"\n")?;
        app.open_provider_picker();

        press(&mut app, &[KeyCode::Enter]).await?;
        let kinds = rows(&app);
        press(
            &mut app,
            &[KeyCode::Down, KeyCode::Down, KeyCode::Down, KeyCode::Enter],
        )
        .await?;
        type_text(&mut app, "home-gpu").await?;
        press(&mut app, &[KeyCode::Enter]).await?;
        type_text(&mut app, &server_url).await?;
        press(&mut app, &[KeyCode::Enter]).await?;
        type_text(&mut app, "secret").await?;
        let shown = app.shown_input().to_string();
        press(&mut app, &[KeyCode::Enter]).await?;

        let text = std::fs::read_to_string(&app.config_path)?;
        assert_eq!(
            kinds,
            vec!["Anthropic", "DeepSeek", "OpenAI", "Your own server"]
        );
        assert_eq!(shown, "••••••");
        assert!(text.starts_with("# my servers\nsearch_engine_url"));
        assert!(text.contains(&format!(
            "[home-gpu]\nurl = \"{server_url}\"\napi_key = \"secret\""
        )));
        assert_eq!(app.provider.as_deref(), Some("home-gpu"));
        assert_eq!(
            app.switched_client.map(|client| client.base_url),
            Some(server_url)
        );
        assert!(!app.transcript.text().contains("secret"));
        assert!(app.history.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn a_built_in_provider_asks_only_for_the_key() -> anyhow::Result<()> {
        // The table sets a local URL, so the test never calls the real API.
        let server_url = served_model_server().await;
        let mut app = app_with_config(&format!("[anthropic]\nurl = \"{server_url}\"\n"))?;
        app.open_provider_picker();

        press(&mut app, &[KeyCode::Down, KeyCode::Enter, KeyCode::Enter]).await?;
        type_text(&mut app, "sk-ant").await?;
        press(&mut app, &[KeyCode::Enter]).await?;

        let config = ConfigFile::load(&app.config_path)?;
        assert_eq!(
            config.providers["anthropic"].api_key.as_deref(),
            Some("sk-ant")
        );
        assert_eq!(config.providers["anthropic"].url, server_url);
        assert_eq!(app.provider.as_deref(), Some("anthropic"));
        assert!(app.switched_client.is_some());
        Ok(())
    }

    #[tokio::test]
    async fn switching_to_a_server_on_another_host_polls_its_stats() -> anyhow::Result<()> {
        // `.invalid` never resolves, so the switch fails to list models at once.
        let mut app = app_with_config("[thor]\nurl = \"http://thor.invalid:8000/v1\"\n")?;

        let (tx, _rx) = mpsc::unbounded_channel();
        app.switch_provider("thor", &tx)?;

        assert!(app.server_feed.is_some());
        assert!(app.server_poller.is_some());
        Ok(())
    }

    #[tokio::test]
    async fn switching_to_a_server_on_this_machine_stops_polling() -> anyhow::Result<()> {
        let server_url = served_model_server().await;
        let mut app = app_with_config(&format!("[home]\nurl = \"{server_url}\"\n"))?;
        app.server_feed = Some(crate::perf::ServerStatsFeed::default());

        let (tx, _rx) = mpsc::unbounded_channel();
        app.switch_provider("home", &tx)?;

        assert!(app.server_feed.is_none());
        assert!(app.server_poller.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn ctrl_c_cancels_adding_a_provider() -> anyhow::Result<()> {
        let mut app = app_with_config("")?;
        app.open_provider_picker();
        press(
            &mut app,
            &[
                KeyCode::Enter,
                KeyCode::Down,
                KeyCode::Down,
                KeyCode::Down,
                KeyCode::Enter,
            ],
        )
        .await?;
        let asked = app.provider_form.is_some();

        press_with(&mut app, &[KeyCode::Char('c')], KeyModifiers::CONTROL).await?;

        assert!(asked);
        assert_eq!(app.provider_form, None);
        Ok(())
    }

    #[tokio::test]
    async fn a_server_without_a_url_is_not_added() -> anyhow::Result<()> {
        let mut app = app_with_config("")?;

        let url_step = ProviderForm::Url {
            name: "home-gpu".to_string(),
        };

        let (tx, _rx) = mpsc::unbounded_channel();
        app.answer_provider_form(url_step, String::new(), &tx);
        let key_step = app.provider_form.take();
        app.answer_provider_form(ProviderForm::Name, "home-gpu".to_string(), &tx);
        app.answer_provider_form(
            ProviderForm::Key {
                name: "home-gpu".to_string(),
                url: None,
            },
            String::new(),
            &tx,
        );

        assert_eq!(
            key_step,
            Some(ProviderForm::Key {
                name: "home-gpu".to_string(),
                url: None
            })
        );

        assert!(
            app.transcript
                .text()
                .contains("provider `home-gpu` needs a URL")
        );
        assert_eq!(std::fs::read_to_string(&app.config_path)?, "");
        assert_eq!(app.provider, None);
        Ok(())
    }

    #[tokio::test]
    async fn choosing_a_provider_uses_its_settings() -> anyhow::Result<()> {
        let server_url = served_model_server().await;
        let mut app = app_with_config(&format!(
            "[box]\nurl = \"{server_url}\"\nthink = false\ntemperature = 0.5\n"
        ))?;
        app.open_provider_picker();

        press(&mut app, &[KeyCode::Enter]).await?;

        assert_eq!(app.provider.as_deref(), Some("box"));
        assert!(!app.run_config.think);
        assert_eq!(app.run_config.temperature, Some(0.5));
        assert_eq!(app.server_url, server_url);
        assert!(app.transcript.text().contains("Provider box"));
        Ok(())
    }

    #[tokio::test]
    async fn a_provider_removed_meanwhile_is_reported() -> anyhow::Result<()> {
        let mut app = app_with_config("[box]\nurl = \"http://box/v1\"\n")?;
        app.open_provider_picker();
        std::fs::write(&app.config_path, "")?;

        press(&mut app, &[KeyCode::Enter]).await?;

        assert!(app.transcript.text().contains("no provider named `box`"));
        assert_eq!(app.provider, None);
        Ok(())
    }

    #[tokio::test]
    async fn the_local_ollama_is_one_enter_away_and_writes_nothing() -> anyhow::Result<()> {
        let mut app = app_with_config("")?;
        app.provider = Some("old".to_string());
        app.open_provider_picker();

        press(&mut app, &[KeyCode::Down, KeyCode::Enter]).await?;

        assert_eq!(app.provider, None);
        assert_eq!(
            app.switched_client.map(|client| client.base_url),
            Some(DEFAULT_OLLAMA_URL.to_string())
        );
        assert_eq!(std::fs::read_to_string(&app.config_path)?, "");
        Ok(())
    }

    #[tokio::test]
    async fn a_row_past_the_choices_does_nothing() -> anyhow::Result<()> {
        let mut app = app_with_config("")?;

        let (tx, _rx) = mpsc::unbounded_channel();
        app.choose_provider(Vec::new(), 0, &tx);

        assert!(app.transcript.is_empty());
        assert!(app.modal.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn closing_settings_saves_them_to_the_provider() -> anyhow::Result<()> {
        let mut app = app_with_config("[box] # mine\nurl = \"http://box/v1\"\n")?;
        app.provider = Some("box".to_string());
        app.run_config.temperature = Some(0.6);
        app.open_settings();

        press(&mut app, &[KeyCode::Down, KeyCode::Right, KeyCode::Esc]).await?;

        let text = std::fs::read_to_string(&app.config_path)?;
        assert!(text.contains("[box] # mine"));
        assert!(text.contains("think = false"));
        assert!(text.contains("temperature = 0.6"));
        Ok(())
    }

    #[tokio::test]
    async fn without_a_provider_settings_last_for_the_session() -> anyhow::Result<()> {
        let mut app = app_with_config("[box]\nurl = \"http://box/v1\"\n")?;
        let mut orphan = app_with_config("")?;
        orphan.provider = Some("box".to_string());
        app.open_settings();
        orphan.open_settings();

        press(&mut app, &[KeyCode::Esc]).await?;
        press(&mut orphan, &[KeyCode::Esc]).await?;

        assert_eq!(
            std::fs::read_to_string(&app.config_path)?,
            "[box]\nurl = \"http://box/v1\"\n"
        );
        assert!(orphan.transcript.text().contains("no provider named `box`"));
        Ok(())
    }

    #[tokio::test]
    async fn the_provider_command_opens_the_picker_or_switches() -> anyhow::Result<()> {
        let server_url = served_model_server().await;
        let mut app = app_with_config(&format!("[box]\nurl = \"{server_url}\"\n"))?;
        let client = OllamaClient::new("http://127.0.0.1:1")?;
        let (tx, _rx) = mpsc::unbounded_channel();

        app.run_slash_command(&client, "/provider", &tx).await?;
        let opened = app.is_showing_picker();
        app.close_modal();
        app.run_slash_command(&client, "/provider box", &tx).await?;
        let unknown = app.run_slash_command(&client, "/provider nope", &tx).await;

        assert!(opened);
        assert_eq!(app.provider.as_deref(), Some("box"));
        assert!(format!("{:?}", unknown.err()).contains("no provider named `nope`"));
        Ok(())
    }

    #[test]
    fn help_and_completion_name_the_provider_command() {
        assert!(crate::constants::tui::COMMANDS.contains(&"provider"));
        assert!(
            crate::constants::tui::HELP_LINES
                .iter()
                .any(|line| line.contains("/provider [name]"))
        );
    }

    #[tokio::test]
    async fn switching_providers_updates_and_resets_search_engine_url_and_key() -> anyhow::Result<()>
    {
        let server_url = served_model_server().await;
        let mut app = app_with_config(&format!(
            "[thor]\nurl = \"{DEFAULT_SEARXNG_URL}\"\napi_key = \"thor-secret\"\n\
             [custom]\nurl = \"{server_url}\"\napi_key = \"custom-secret\"\n\
             search_engine_url = \"{server_url}/\"\n\
             [plain]\nurl = \"{server_url}\"\n"
        ))?;

        let (tx, _rx) = mpsc::unbounded_channel();
        app.switch_provider("custom", &tx)?;
        assert_eq!(app.run_config.searxng_url, server_url);
        assert_eq!(app.run_config.search_key.as_deref(), Some("custom-secret"));

        app.switch_provider("plain", &tx)?;
        assert_eq!(app.run_config.searxng_url, DEFAULT_SEARXNG_URL);
        assert_eq!(app.run_config.search_key.as_deref(), Some("thor-secret"));
        Ok(())
    }
    #[tokio::test]
    async fn background_model_refresh_updates_the_selected_model() -> anyhow::Result<()> {
        let server_url = served_model_server().await;
        let client = OllamaClient::openai(&server_url, None, true)?;
        let mut app = app_with_config(&format!("[box]\nurl = \"{server_url}\"\n"))?;
        app.server_url = server_url;
        let (tx, mut rx) = mpsc::unbounded_channel();

        refresh_models_in_background(client.clone(), tx.clone());
        let event = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await?
            .ok_or_else(|| anyhow::anyhow!("background refresh ended"))?;
        app.handle_event(event, &client, &tx);

        assert_eq!(app.model.as_deref(), Some("served"));
        Ok(())
    }

    #[tokio::test]
    async fn background_model_refresh_ignores_an_old_server() -> anyhow::Result<()> {
        let server_url = served_model_server().await;
        let client = OllamaClient::openai(&server_url, None, true)?;
        let mut app = app_with_config("[box]\nurl = \"http://other/v1\"\n")?;
        app.server_url = "http://other/v1".to_string();
        let (tx, _rx) = mpsc::unbounded_channel();
        let models = client.tags().await?;

        app.handle_event(
            UiEvent::ModelsLoaded {
                server_url,
                is_openai: true,
                models,
            },
            &client,
            &tx,
        );

        assert_eq!(app.model, None);
        Ok(())
    }
    #[tokio::test]
    async fn switching_to_a_silent_server_does_not_block_the_ui() -> anyhow::Result<()> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        tokio::spawn(async move {
            let _accepted = listener.accept().await;
            std::future::pending::<()>().await;
        });
        let mut app = app_with_config(&format!("[silent]\nurl = \"http://{address}/v1\"\n"))?;
        let (tx, _rx) = mpsc::unbounded_channel();

        let started = std::time::Instant::now();
        app.switch_provider("silent", &tx)?;

        assert!(started.elapsed() < std::time::Duration::from_millis(200));
        assert!(app.switched_client.is_some());
        Ok(())
    }
}
