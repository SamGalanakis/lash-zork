//! Game session: drives a `dfrotz` Z-machine interpreter inside the
//! `zork-harness-game` Docker container over stdin/stdout.
//!
//! This is a direct port of zork-bench's `session.py` (the game I/O is shared;
//! only the agent *harness* is replaced by lash). We talk to `docker run -i`
//! via piped stdio and read until dfrotz is waiting at its `>` prompt.

use std::collections::HashMap;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

const DOCKER_IMAGE: &str = "zork-harness-game";

/// Raised when the underlying game process becomes unusable (EOF / died).
#[derive(Debug)]
pub struct GameOver(pub String);

impl std::fmt::Display for GameOver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "game session ended: {}", self.0)
    }
}
impl std::error::Error for GameOver {}

/// Map of game key -> Z-machine file inside the container (subset; full set is
/// in the image). Mirrors zork-bench's `GAMES`.
fn game_file(game: &str) -> Option<&'static str> {
    let games: HashMap<&str, &str> = [
        ("zork1", "zork1-r88-s840726.z3"),
        ("zork2", "zork2-r48-s840904.z3"),
        ("zork3", "zork3-r17-s840727.z3"),
        ("minizork", "minizork-r34-s871124.z3"),
        ("enchanter", "enchanter-r29-s860820.z3"),
        ("sorcerer", "sorcerer-r15-s851108.z3"),
        ("planetfall", "planetfall-r37-s851003.z3"),
        ("hitchhiker", "hitchhiker-r60-s861002.z3"),
    ]
    .into_iter()
    .collect();
    games.get(game).copied()
}

pub struct ZorkSession {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl ZorkSession {
    /// Spawn the container and return the session plus the game's opening text.
    pub async fn start(game: &str) -> Result<(Self, String)> {
        let file = game_file(game)
            .ok_or_else(|| anyhow!("unknown game '{game}' (supported: zork1, zork2, zork3, ...)"))?;
        ensure_image().await?;
        let game_path = format!("/home/frotz/DATA/{file}");
        // `-w 200` widens the screen to avoid line-wrap artifacts; pagination
        // is handled in read_until_prompt by auto-advancing `***MORE***`.
        let mut child = Command::new("docker")
            .args(["run", "--rm", "-i", DOCKER_IMAGE, "-w", "200", &game_path])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("spawning docker run for the game container")?;
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let mut session = Self {
            child,
            stdin,
            stdout,
        };
        // Docker cold start can be slow; allow a generous first read.
        let opening = session.read_until_prompt(Duration::from_secs(40)).await?;
        Ok((session, opening))
    }

    /// Send a command and return the cleaned game response.
    pub async fn send_command(&mut self, command: &str) -> Result<String> {
        self.stdin
            .write_all(format!("{command}\n").as_bytes())
            .await
            .map_err(|e| anyhow!(GameOver(format!("write failed: {e}"))))?;
        self.stdin
            .flush()
            .await
            .map_err(|e| anyhow!(GameOver(format!("flush failed: {e}"))))?;
        let response = self.read_until_prompt(Duration::from_secs(20)).await?;
        // Strip the echoed command dfrotz reflects back on the first line.
        let cleaned = strip_echo(&response, command);
        Ok(if cleaned.trim().is_empty() {
            "[No response from game]".to_string()
        } else {
            cleaned
        })
    }

    /// Silently send `score` and parse the current score.
    pub async fn get_score(&mut self) -> Option<i64> {
        let raw = self.send_command("score").await.ok()?;
        let lower = raw.to_lowercase();
        parse_score(&lower)
    }

    pub async fn close(mut self) {
        let _ = self.child.start_kill();
    }

    async fn read_until_prompt(&mut self, timeout: Duration) -> Result<String> {
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut pages = 0;
        loop {
            match tokio::time::timeout(timeout, self.stdout.read(&mut chunk)).await {
                Ok(Ok(0)) => {
                    return Err(anyhow!(GameOver("process ended (EOF)".to_string())));
                }
                Ok(Ok(n)) => {
                    buf.extend_from_slice(&chunk[..n]);
                    let s = String::from_utf8_lossy(&buf);
                    let tail = s.trim_end();
                    if tail.ends_with('>') {
                        break;
                    }
                    // dfrotz pager: long output pauses at `***MORE***` waiting
                    // for a keypress. Auto-advance so we reach the `>` prompt.
                    if pages < 500 && is_more_prompt(tail) {
                        pages += 1;
                        let _ = self.stdin.write_all(b" ").await;
                        let _ = self.stdin.flush().await;
                    }
                }
                Ok(Err(e)) => return Err(anyhow!(GameOver(format!("read error: {e}")))),
                // Quiet for `timeout` with data already buffered: assume the
                // game is waiting (covers prompts we didn't recognise). With no
                // data at all, treat as a stall.
                Err(_) => {
                    if buf.is_empty() {
                        return Err(anyhow!(GameOver("timed out waiting for output".into())));
                    }
                    break;
                }
            }
        }
        Ok(clean_output(&String::from_utf8_lossy(&buf)))
    }
}

// dfrotz pager markers (output is paused waiting for a keypress).
fn is_more_prompt(tail: &str) -> bool {
    let l = tail.to_lowercase();
    l.ends_with("***more***")
        || l.ends_with("[more]")
        || l.ends_with("[hit any key to continue.]")
        || l.ends_with("[press a key to continue.]")
}

fn strip_echo(response: &str, command: &str) -> String {
    // Over a piped stdin (no pty) dfrotz does not echo the command, so this is
    // normally a no-op. Only strip a first line that is *exactly* the command —
    // matching on `contains` would wrongly eat lines like "Your score is ..."
    // when the command is "score".
    let mut lines = response.split('\n');
    if let Some(first) = lines.clone().next()
        && first.trim().eq_ignore_ascii_case(command.trim())
    {
        let _ = lines.next();
        return lines.collect::<Vec<_>>().join("\n").trim().to_string();
    }
    response.trim().to_string()
}

fn clean_output(raw: &str) -> String {
    let ansi = regex::Regex::new(r"\x1b\[[^a-zA-Z]*[a-zA-Z]").expect("valid ansi regex");
    let no_ansi = ansi.replace_all(raw, "");
    let more = regex::Regex::new(r"(?i)\*\*\*more\*\*\*|\[more\]").expect("valid more regex");
    more.replace_all(&no_ansi, "")
        .trim_end_matches(['>', ' ', '\n', '\r'])
        .trim()
        .to_string()
}

fn parse_score(lower: &str) -> Option<i64> {
    let re1 = regex::Regex::new(r"your score is (\d+)").unwrap();
    if let Some(c) = re1.captures(lower) {
        return c.get(1)?.as_str().parse().ok();
    }
    let re2 = regex::Regex::new(r"score[:\s]+(\d+)").unwrap();
    if let Some(c) = re2.captures(lower) {
        return c.get(1)?.as_str().parse().ok();
    }
    None
}

/// True only if the game has *truly* ended. Death is NOT terminal in Zork —
/// the player is resurrected ("you probably deserve another chance"), so we
/// keep playing. We stop only at victory or the final RESTART/RESTORE/QUIT menu
/// (resurrections exhausted / the game asking to restart).
pub fn is_game_over(output: &str) -> bool {
    let l = output.to_lowercase();
    l.contains("restart, restore")
        || l.contains("would you like to restart")
        || l.contains("you have won")
        || l.contains("you scored a grand total")
}

/// A (recoverable) death occurred this turn — for metrics only.
pub fn is_death(output: &str) -> bool {
    output.to_lowercase().contains("you have died")
}

async fn ensure_image() -> Result<()> {
    let info = Command::new("docker").arg("info").output().await;
    if info.map(|o| !o.status.success()).unwrap_or(true) {
        return Err(anyhow!(
            "Docker daemon is not reachable. Start Docker before running lash-zork."
        ));
    }
    let exists = Command::new("docker")
        .args(["images", "-q", DOCKER_IMAGE])
        .output()
        .await
        .context("checking for game image")?;
    if String::from_utf8_lossy(&exists.stdout).trim().is_empty() {
        eprintln!("[lash-zork] building game image '{DOCKER_IMAGE}' (first run only)...");
        let build = Command::new("docker")
            .args(["build", "-t", DOCKER_IMAGE, "."])
            .status()
            .await
            .context("building game image")?;
        if !build.success() {
            return Err(anyhow!("docker build failed for '{DOCKER_IMAGE}'"));
        }
    }
    Ok(())
}
