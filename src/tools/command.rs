//! # Shell command execution for the agent
//!
//! The agent's `run_command` tool executes shell commands inside the workspace
//! and captures combined output. Commands run through `bash -lc` with a
//! timeout so a hung process cannot freeze the agent loop.
//!
//! Each command runs in the operating-system sandbox from
//! [`super::sandbox`], which lets it write only inside the workspace. `$HOME`
//! and common tool caches are also redirected under `<workspace>/.agent/`, so
//! builds and installs find a writable home inside the sandbox.
//!
//! ## References
//!
//! - Shell injection / command injection: <https://owasp.org/www-community/attacks/Command_Injection>
//! - Tokio process + timeout: <https://docs.rs/tokio/latest/tokio/time/fn.timeout.html>
//! - Unix environment variables: <https://pubs.opengroup.org/onlinepubs/9699919799/basedefs/V1_chap08.html>

use super::sandbox::{Sandbox, wrapped_command};
use crate::constants::tools::{
    COMMAND_OUTPUT_GRACE_MILLISECONDS, EXIT_CODE_PREFIX, MAX_TOOL_OUTPUT,
    MIN_COMMAND_TIMEOUT_SECONDS,
};
use anyhow::{Context, Result, anyhow};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Child;
use tokio::task::JoinHandle;

/// A pipe being read to its end on its own task.
type PipeReader = JoinHandle<std::io::Result<Vec<u8>>>;

/// A started shell, the id of its process group, and the tasks reading its
/// stdout and stderr.
struct RunningShell {
    /// The `bash` process, leader of its own process group.
    shell: Child,
    /// The process group id, which equals the shell's process id.
    process_group: u32,
    /// Reads the shell's stdout.
    stdout: PipeReader,
    /// Reads the shell's stderr.
    stderr: PipeReader,
}

/// Run a shell command in the workspace and capture combined output.
///
/// The command is confined to the workspace for convenience: `$HOME` and common
/// tool caches are redirected under `root/.agent/` so builds and installs do not
/// pollute the real user home directory.
///
/// The shell runs in its own process group. The call returns when the shell
/// exits, even if a background job (`server &`) still holds the output pipes
/// open, and then stops the whole group, so neither a timeout nor a
/// background job leaves processes running.
///
/// # Arguments
/// - `root`: working directory for the command.
/// - `command`: shell command line.
/// - `timeout_secs`: maximum allowed runtime.
/// - `sandbox`: the operating-system sandbox that limits the command's writes
///   to `root`, or [`Sandbox::Off`].
///
/// # Returns
/// Captured stdout/stderr plus exit status, truncated to `MAX_TOOL_OUTPUT`.
pub(crate) async fn run_command(
    root: &Path,
    command: &str,
    timeout_secs: u64,
    sandbox: Sandbox,
) -> Result<String> {
    let timeout = Duration::from_secs(timeout_secs.max(MIN_COMMAND_TIMEOUT_SECONDS));
    create_sandbox_dirs(root);

    let mut running = start_shell(root, command, sandbox)?;
    let waited = tokio::time::timeout(timeout, running.shell.wait()).await;

    // Whether the shell exited or timed out, this ends its background jobs
    // and grandchildren and closes the pipes they hold.
    stop_process_group(running.process_group).await;

    let stdout = collect_output(running.stdout).await;
    let stderr = collect_output(running.stderr).await;
    let Ok(status) = waited else {
        let message = format!("command timed out after {timeout_secs}s");
        if stdout.is_empty() && stderr.is_empty() {
            return Err(anyhow!(message));
        }
        return Err(anyhow!(command_report(
            &stdout,
            &stderr,
            &format!("\n{message}")
        )));
    };

    let exit_code = status
        .context("failed to wait for shell")?
        .code()
        .map(|code| code.to_string())
        .unwrap_or_else(|| "signal".to_string());
    let footer = format!("\n{EXIT_CODE_PREFIX}{exit_code}]\n");
    Ok(command_report(&stdout, &stderr, &footer))
}

/// Spawn the sandboxed shell for `command` and start reading its pipes.
fn start_shell(root: &Path, command: &str, sandbox: Sandbox) -> Result<RunningShell> {
    let mut shell = sandboxed_shell(root, command, sandbox)
        .spawn()
        .context("failed to spawn shell")?;

    let pipes = shell.stdout.take().zip(shell.stderr.take());
    let (process_group, (stdout, stderr)) = shell
        .id()
        .zip(pipes)
        .context("the shell has no process id or output pipes")?;

    Ok(RunningShell {
        shell,
        process_group,
        stdout: read_in_background(stdout),
        stderr: read_in_background(stderr),
    })
}

/// A `bash -lc` process for `command` inside `sandbox`, run in `root` with
/// the sandbox environment, as the leader of a new process group.
fn sandboxed_shell(root: &Path, command: &str, sandbox: Sandbox) -> tokio::process::Command {
    let (program, arguments) = wrapped_command(sandbox, root, command);
    let mut shell = tokio::process::Command::new(program);

    shell
        .args(arguments)
        .current_dir(root)
        // A command that reads input, such as git asking for a username, gets
        // end-of-file at once. With the TUI's stdin, it would wait for keys
        // that the TUI keeps for itself, and the agent would freeze.
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // git fails with an error in place of asking for a username or password.
        .env("GIT_TERMINAL_PROMPT", "0")
        // The shell and everything it starts share one group, which
        // `stop_process_group` ends with a single signal.
        .process_group(0)
        // If the agent drops the call before it finishes, the shell at least
        // does not outlive it.
        .kill_on_drop(true)
        .envs(agent_sandbox_env(root))
        .envs(host_tool_env());

    shell
}

/// Read `pipe` to its end on a separate task, so a command with a lot of
/// output never blocks on a full pipe while the shell is still running.
fn read_in_background(mut pipe: impl AsyncRead + Unpin + Send + 'static) -> PipeReader {
    tokio::spawn(async move {
        let mut bytes = Vec::new();

        pipe.read_to_end(&mut bytes).await.map(|_byte_count| bytes)
    })
}

/// What `reader` read, once its pipe closes or the grace period ends.
///
/// A pipe still open after the grace period, or one that failed, gives no
/// output instead of holding up the call.
async fn collect_output(reader: PipeReader) -> Vec<u8> {
    let grace = Duration::from_millis(COMMAND_OUTPUT_GRACE_MILLISECONDS);

    tokio::time::timeout(grace, reader)
        .await
        .ok()
        .and_then(|joined| joined.ok())
        .and_then(|read| read.ok())
        .unwrap_or_default()
}

/// Send `SIGKILL` to every process in `process_group`.
///
/// It runs `kill` rather than calling `killpg`, which needs `unsafe` or a
/// new crate. A group that has already ended makes `kill` fail, which is the
/// outcome wanted, so its status is not checked.
async fn stop_process_group(process_group: u32) {
    let group_target = format!("-{process_group}");

    tokio::process::Command::new("kill")
        .args(["-s", "KILL", "--", &group_target])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await
        .ok();
}

/// The text handed back to the model: stdout, then stderr under a
/// `[stderr]` heading when there is any, then the exit status or timeout.
fn command_report(stdout: &[u8], stderr: &[u8], footer: &str) -> String {
    let mut report = String::from_utf8_lossy(stdout).to_string();
    report.push_str(&stderr_section(stderr));

    let content_limit = MAX_TOOL_OUTPUT - footer.len();
    let chars = report.chars().count();
    if chars <= content_limit {
        report.push_str(footer);
        return report;
    }

    // Reserve room for a marker at least as wide as the actual omitted count.
    let marker_limit = format!("\n... (truncated, {chars} chars omitted)\n").len();
    let keep = content_limit - marker_limit;
    let tail = keep / 2;
    let head_end = report
        .char_indices()
        .nth(keep - tail)
        .map_or(report.len(), |(idx, _)| idx);
    let tail_start = report
        .char_indices()
        .nth_back(tail - 1)
        .map_or(0, |(idx, _)| idx);

    format!(
        "{}\n... (truncated, {} chars omitted)\n{}{footer}",
        &report[..head_end],
        chars - keep,
        &report[tail_start..],
    )
}

/// The `[stderr]` section of a command report; empty when the command wrote
/// nothing to stderr.
fn stderr_section(stderr: &[u8]) -> String {
    if stderr.is_empty() {
        return String::new();
    }

    format!("\n[stderr]\n{}", String::from_utf8_lossy(stderr))
}

/// The `PATH` and `RUSTUP_HOME` overrides that keep the user's installed
/// toolchains visible inside the sandbox.
///
/// `$HOME` points into the workspace, so a login shell would no longer find
/// `~/.cargo/bin`, and rustup would look for toolchains under the sandbox. The
/// model then tries to install Rust again (1.6 GB per workspace). This puts
/// the real `~/.cargo/bin` and `~/.local/bin` first on `PATH` and points
/// `RUSTUP_HOME` at the real `~/.rustup`, so installed tools just work while
/// caches and new installs still land in the sandbox. Without `$HOME` there is
/// nothing to add.
fn host_tool_env() -> Vec<(&'static str, OsString)> {
    std::env::var_os("HOME")
        .map(|home| tool_env_for_home(Path::new(&home)))
        .unwrap_or_default()
}

/// The `PATH` and `RUSTUP_HOME` overrides for the real home directory `home`.
fn tool_env_for_home(home: &Path) -> Vec<(&'static str, OsString)> {
    let path = host_path(home).map(|path| ("PATH", path));
    let rustup = rustup_home(home).map(|rustup| ("RUSTUP_HOME", rustup));

    path.into_iter().chain(rustup).collect()
}

/// The current `PATH` with `home`'s `.cargo/bin` and `.local/bin` in front,
/// for those of them that exist; `None` when the result cannot be joined.
fn host_path(home: &Path) -> Option<OsString> {
    let mut paths: Vec<PathBuf> = [".cargo/bin", ".local/bin"]
        .iter()
        .map(|dir| home.join(dir))
        .filter(|dir| dir.is_dir())
        .collect();

    let current = std::env::var_os("PATH");
    paths.extend(current.iter().flat_map(std::env::split_paths));

    std::env::join_paths(paths).ok()
}

/// `home/.rustup` when that directory exists.
fn rustup_home(home: &Path) -> Option<OsString> {
    let rustup = home.join(".rustup");

    rustup.is_dir().then(|| rustup.into_os_string())
}

/// Create every sandbox directory before a command runs.
///
/// Commands that `cd $HOME`, write to `$XDG_CONFIG_HOME`, or use caches expect
/// the target directories to exist. Creating them eagerly avoids spurious
/// failures for otherwise valid agent commands.
fn create_sandbox_dirs(root: &Path) {
    for (_variable, directory) in agent_sandbox_env(root) {
        // A directory that cannot be created fails only the commands that
        // use it, and their output shows the error to the model.
        std::fs::create_dir_all(&directory).ok();
    }
    link_host_ssh_dir(root);
}

/// Expose the real user's `~/.ssh` directory inside `<workspace>/.agent/home`
/// via a symlink so `ls ~/.ssh` and `ssh -i ~/.ssh/...` resolve keys cleanly
/// inside `run_command`. Under macOS Seatbelt and Linux Bubblewrap, writes
/// through the symlink to the real `~/.ssh` remain denied because the OS
/// sandbox enforces canonical target paths.
#[cfg(unix)]
fn link_host_ssh_dir(root: &Path) {
    let Some(host_home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return;
    };
    let host_ssh = host_home.join(".ssh");
    if !host_ssh.is_dir() {
        return;
    }

    let Some((_, sandbox_home)) = agent_sandbox_env(root)
        .into_iter()
        .find(|(variable, _)| *variable == "HOME")
    else {
        return;
    };
    let sandbox_ssh = sandbox_home.join(".ssh");
    if host_ssh == sandbox_ssh || std::fs::symlink_metadata(&sandbox_ssh).is_ok() {
        return;
    }

    std::os::unix::fs::symlink(host_ssh, sandbox_ssh).ok();
}

#[cfg(not(unix))]
fn link_host_ssh_dir(_root: &Path) {}

/// Environment overrides that keep agent commands inside the workspace.
///
/// The paths are absolute: with a relative workspace such as `.`, a command
/// that changes directory (`cd dsa && cargo test`) would otherwise point
/// `TMPDIR` at a folder that does not exist, and rustdoc fails with
/// "failed to create temporary directory".
fn agent_sandbox_env(root: &Path) -> Vec<(&'static str, PathBuf)> {
    let agent_dir = std::path::absolute(root)
        .unwrap_or_else(|_| root.to_path_buf())
        .join(".agent");

    vec![
        ("HOME", agent_dir.join("home")),
        ("XDG_CACHE_HOME", agent_dir.join("cache")),
        ("XDG_CONFIG_HOME", agent_dir.join("config")),
        ("XDG_DATA_HOME", agent_dir.join("data")),
        ("TMPDIR", agent_dir.join("tmp")),
        ("CARGO_HOME", agent_dir.join("cargo")),
        ("PIP_CACHE_DIR", agent_dir.join("cache/pip")),
        ("NPM_CONFIG_CACHE", agent_dir.join("cache/npm")),
        ("UV_CACHE_DIR", agent_dir.join("cache/uv")),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::sandbox::available_sandbox;
    use std::fs;

    /// A new empty directory to use as the workspace of one test.
    fn temp_dir() -> PathBuf {
        crate::test_support::unique_temp_dir("openbatrangs-command-test")
    }

    #[tokio::test]
    async fn captures_stdout_and_exit_code() -> Result<()> {
        let root = temp_dir();

        let output = run_command(&root, "echo hello", 5, available_sandbox()).await?;

        assert!(output.contains("hello"));
        assert!(output.contains("[exit code 0]"));
        assert!(!output.contains("[stderr]"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    async fn check_long_output_exit_status(code: i32) -> Result<()> {
        let root = temp_dir();
        let command =
            format!("printf 'start'; printf 'é%.0s' {{1..50000}}; printf 'end'; exit {code}");
        let output = run_command(&root, &command, 5, available_sandbox()).await?;
        fs::remove_dir_all(root)?;

        let marker = format!("[exit code {code}]");
        assert_eq!(output.lines().last(), Some(marker.as_str()));
        assert!(output.starts_with("starté"));
        assert!(output.ends_with(&format!("éend\n{marker}\n")));
        assert_eq!(output.matches("... (truncated,").count(), 1);
        assert!(output.chars().count() <= crate::constants::tools::MAX_TOOL_OUTPUT);
        Ok(())
    }

    #[tokio::test]
    async fn long_output_keeps_the_success_status() -> Result<()> {
        check_long_output_exit_status(0).await
    }

    #[tokio::test]
    async fn long_output_keeps_the_failure_status() -> Result<()> {
        check_long_output_exit_status(1).await
    }

    #[tokio::test]
    async fn captures_stderr() -> Result<()> {
        let root = temp_dir();

        let output = run_command(&root, "echo oops >&2", 5, available_sandbox()).await?;

        assert!(output.contains("[stderr]"));
        assert!(output.contains("oops"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn input_reads_get_end_of_file() -> Result<()> {
        let root = temp_dir();

        let output = run_command(
            &root,
            "read -r line; echo read-exit:$?",
            5,
            available_sandbox(),
        )
        .await?;

        assert!(output.contains("read-exit:1"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn git_never_prompts() -> Result<()> {
        let root = temp_dir();

        let output = run_command(
            &root,
            "echo prompt:$GIT_TERMINAL_PROMPT",
            5,
            available_sandbox(),
        )
        .await?;

        assert!(output.contains("prompt:0"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn reports_nonzero_exit_code() -> Result<()> {
        let root = temp_dir();

        let output = run_command(&root, "exit 3", 5, available_sandbox()).await?;

        assert!(output.contains("[exit code 3]"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn reports_a_shell_killed_by_a_signal() -> Result<()> {
        let root = temp_dir();

        // Without a sandbox, bash itself is the process that gets the signal.
        // bubblewrap reports the same death as exit code 137 instead.
        let output = run_command(&root, "kill -KILL $$", 5, Sandbox::Off).await?;

        assert!(output.contains("[exit code signal]"), "{output}");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn reports_timeout() -> Result<()> {
        let root = temp_dir();

        let error = run_command(&root, "sleep 5", 1, available_sandbox())
            .await
            .err()
            .context("a command longer than its timeout should fail")?;

        assert!(format!("{error:#}").contains("timed out"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn timeout_keeps_output_within_the_report_limit() -> Result<()> {
        let root = temp_dir();
        let command = "echo building; printf 'é%.0s' {1..50000}; echo linking >&2; sleep 5";
        let error = run_command(&root, command, 1, available_sandbox())
            .await
            .err()
            .context("the command should time out")?;
        fs::remove_dir_all(root)?;

        let report = error.to_string();
        assert!(report.contains("building"));
        assert!(report.contains("[stderr]\nlinking"));
        assert!(report.contains("command timed out after 1s"));
        assert!(report.chars().count() <= crate::constants::tools::MAX_TOOL_OUTPUT);
        Ok(())
    }

    #[tokio::test]
    async fn timeout_kills_child_process() -> Result<()> {
        let root = temp_dir();

        // If the timed-out shell is not killed, it will eventually `touch done`
        // after the sleep finishes, proving the child leaked.
        let finished = run_command(&root, "sleep 2 && touch done", 1, available_sandbox()).await;
        tokio::time::sleep(Duration::from_millis(2_500)).await;

        assert!(finished.is_err());
        assert!(
            !root.join("done").exists(),
            "timed-out command must not keep running after the timeout"
        );

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn timeout_stops_the_whole_process_group() -> Result<()> {
        let root = temp_dir();

        // The inner `sh` is a grandchild of the agent. Killing only `bash`
        // leaves it running, and it touches `done` after the sleep.
        let finished = run_command(
            &root,
            "sh -c 'sleep 2; touch done'; true",
            1,
            available_sandbox(),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(2_500)).await;

        assert!(finished.is_err());
        assert!(
            !root.join("done").exists(),
            "a grandchild outlived the timeout"
        );

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_background_job_does_not_hold_the_command_open() -> Result<()> {
        let root = temp_dir();

        let output = run_command(&root, "sleep 30 & echo started", 3, available_sandbox()).await?;

        assert!(output.contains("started"), "{output}");
        assert!(output.contains("[exit code 0]"), "{output}");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_background_job_ends_with_its_command() -> Result<()> {
        let root = temp_dir();

        run_command(
            &root,
            "(sleep 2; touch late) & echo started",
            5,
            available_sandbox(),
        )
        .await?;
        tokio::time::sleep(Duration::from_millis(2_500)).await;

        assert!(
            !root.join("late").exists(),
            "a background job outlived its command"
        );

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn runs_in_workspace_directory() -> Result<()> {
        let root = temp_dir();

        let output = run_command(&root, "pwd", 5, available_sandbox()).await?;

        assert!(output.contains(root.to_string_lossy().as_ref()));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn redirects_home_and_caches_into_workspace() -> Result<()> {
        let root = temp_dir();

        let output = run_command(
            &root,
            "echo $HOME $XDG_CACHE_HOME $CARGO_HOME $TMPDIR",
            5,
            available_sandbox(),
        )
        .await?;

        let missing: Vec<PathBuf> = ["home", "cache", "cargo", "tmp"]
            .iter()
            .map(|directory| root.join(".agent").join(directory))
            .filter(|expected| !output.contains(expected.to_string_lossy().as_ref()))
            .collect();

        assert!(missing.is_empty(), "{missing:?} not in {output}");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn the_host_rustup_home_reaches_the_sandbox() -> Result<()> {
        let root = temp_dir();
        let rustup = host_tool_env()
            .into_iter()
            .find(|(variable, _value)| *variable == "RUSTUP_HOME")
            .map(|(_variable, value)| value.to_string_lossy().into_owned())
            .unwrap_or_default();

        let output = run_command(
            &root,
            "echo \"rustup=$RUSTUP_HOME\"",
            5,
            available_sandbox(),
        )
        .await?;

        assert!(output.contains(&format!("rustup={rustup}\n")), "{output}");

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn installed_tools_come_first_on_the_path() -> Result<()> {
        let home = temp_dir();
        fs::create_dir_all(home.join(".cargo/bin"))?;
        fs::create_dir_all(home.join(".local/bin"))?;
        fs::create_dir_all(home.join(".rustup"))?;

        let env = tool_env_for_home(&home);
        let path = env.iter().find(|(variable, _value)| *variable == "PATH");
        let first_dirs: Vec<PathBuf> = path
            .map(|(_variable, value)| std::env::split_paths(value).take(2).collect())
            .unwrap_or_default();

        assert_eq!(
            first_dirs,
            [home.join(".cargo/bin"), home.join(".local/bin")]
        );
        assert!(env.contains(&("RUSTUP_HOME", home.join(".rustup").into_os_string())));

        fs::remove_dir_all(home)?;
        Ok(())
    }

    #[test]
    fn a_home_without_toolchains_adds_no_rustup_home() -> Result<()> {
        let home = temp_dir();

        let env = tool_env_for_home(&home);

        assert!(
            env.iter()
                .all(|(variable, _value)| *variable != "RUSTUP_HOME")
        );

        fs::remove_dir_all(home)?;
        Ok(())
    }

    #[tokio::test]
    async fn cache_dirs_are_created_inside_workspace() -> Result<()> {
        let root = temp_dir();

        let output = run_command(
            &root,
            "mkdir -p $HOME/.test && echo ok",
            5,
            available_sandbox(),
        )
        .await?;

        assert!(output.contains("ok"));
        assert!(root.join(".agent/home/.test").is_dir());

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[tokio::test]
    async fn sandbox_dirs_exist_before_command_runs() -> Result<()> {
        let root = temp_dir();

        run_command(&root, "true", 5, available_sandbox()).await?;

        let missing: Vec<PathBuf> = ["home", "cache", "config", "data", "tmp", "cargo"]
            .iter()
            .map(|name| root.join(".agent").join(name))
            .filter(|directory| !directory.is_dir())
            .collect();

        assert!(
            missing.is_empty(),
            "{missing:?} should exist before the command runs"
        );

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn an_empty_root_keeps_the_sandbox_relative() {
        let env = agent_sandbox_env(Path::new(""));

        assert!(env.contains(&("HOME", PathBuf::from(".agent/home"))));
    }

    #[test]
    fn sandbox_paths_are_absolute_for_a_relative_root() {
        let env = agent_sandbox_env(&PathBuf::from("."));

        assert!(env.iter().all(|(_variable, path)| path.is_absolute()));
    }

    #[tokio::test]
    async fn a_sandboxed_command_cannot_write_outside_the_workspace() -> Result<()> {
        // The temporary folders are writable inside the sandbox, so the
        // workspace's parent must be a folder outside them, here under the
        // crate's own `target` folder.
        let sandbox = available_sandbox();
        let parent = std::env::current_dir()?
            .join("target")
            .join(format!("sandbox-test-{}", std::process::id()));
        let root = parent.join("project");
        fs::create_dir_all(&root)?;

        let output = run_command(&root, "touch inside; touch ../outside", 5, sandbox).await?;

        assert!(root.join("inside").exists(), "{output}");
        assert_eq!(parent.join("outside").exists(), !sandbox.is_active());

        fs::remove_dir_all(parent)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_command_without_a_sandbox_runs_in_plain_bash() -> Result<()> {
        let root = temp_dir();

        let output = run_command(&root, "echo plain", 5, Sandbox::Off).await?;

        assert!(output.contains("plain"));

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sandbox_exposes_host_ssh_read_only_for_run_command() -> Result<()> {
        let Some(host_home) = std::env::var_os("HOME").map(PathBuf::from) else {
            return Ok(());
        };
        if !host_home.join(".ssh").is_dir() {
            return Ok(());
        }

        let sandbox = available_sandbox();
        let root = temp_dir();
        let output = run_command(
            &root,
            "test -d ~/.ssh && echo SSH_VISIBLE; touch ~/.ssh/.ob_sandbox_write_probe 2>&1 && echo WRITE_OK || echo WRITE_BLOCKED",
            5,
            sandbox,
        )
        .await?;

        assert!(output.contains("SSH_VISIBLE"), "{output}");
        if sandbox.is_active() {
            assert!(output.contains("WRITE_BLOCKED"), "{output}");
            assert!(!host_home.join(".ssh/.ob_sandbox_write_probe").exists());
        } else {
            fs::remove_file(host_home.join(".ssh/.ob_sandbox_write_probe")).ok();
        }

        fs::remove_dir_all(root)?;
        Ok(())
    }
}
