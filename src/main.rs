//! lash-zork: run the zork-bench reasoning eval on the lash agentic substrate.
//!
//! Same game container and the same six tools as zork-bench; the *harness* is
//! lash driving the RLM protocol (the model writes lashlang that calls the
//! tools and `submit("<command>")` to issue one game command per turn).

mod game;
mod logger;
mod prompt;
mod rooms;
mod tools;

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};
use clap::Parser;
use lash::modes::RlmTurnBuilderExt;
use lash::provider::{ProviderHandle, ProviderOptions, ProviderThinkingPolicy};
use lash::tracing::{JsonlTraceSink, TraceLevel};
use lash::{LashCore, ModelSpec, TurnInput};
use lash_provider_openai::{OPENROUTER_BASE_URL, OpenAiCompatibleProvider};
use serde_json::{Map, Value, json};

use crate::game::ZorkSession;
use crate::logger::SessionLogger;
use crate::tools::{MapMode, ToolState, ZorkConfig, ZorkPlugin};

const TREASURES_JSON: &str = include_str!("../assets/zork1_treasures.json");

#[derive(Parser, Debug)]
#[command(about = "Run zork-bench on the lash substrate (RLM protocol).")]
struct Args {
    /// Game key (zork1, zork2, zork3, ...).
    #[arg(long, default_value = "zork1")]
    game: String,
    /// Map knowledge: none | explore | full.
    #[arg(long, default_value = "explore")]
    map_mode: String,
    /// Raw mode: register NO tools; the model uses the persistent lashlang REPL
    /// (globals) as its only memory. map-mode is ignored when set.
    #[arg(long, default_value_t = false)]
    raw: bool,
    /// Maximum game turns before stopping.
    #[arg(long, default_value_t = 50)]
    max_turns: usize,
    /// OpenRouter model id (overrides OPENROUTER_MODEL).
    #[arg(long)]
    model: Option<String>,
    /// Reasoning variant: low | medium | high.
    #[arg(long)]
    model_variant: Option<String>,
    /// Working dir for lash session state + artifacts.
    #[arg(long, default_value = ".lash-zork")]
    data_dir: String,
    /// Dir for session logs (default: <data_dir>/sessions).
    #[arg(long)]
    session_dir: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    dotenvy::dotenv().ok();
    let args = Args::parse();
    let map_mode = MapMode::parse(&args.map_mode)?;

    let api_key = std::env::var("OPENROUTER_API_KEY")
        .context("OPENROUTER_API_KEY is required (set it in .env)")?;
    let model = args
        .model
        .clone()
        .or_else(|| std::env::var("OPENROUTER_MODEL").ok())
        .unwrap_or_else(|| "anthropic/claude-sonnet-4.6".to_string());
    let model_variant = args
        .model_variant
        .clone()
        .or_else(|| std::env::var("OPENROUTER_MODEL_VARIANT").ok())
        .unwrap_or_else(|| "high".to_string());

    let data_dir = PathBuf::from(&args.data_dir);
    std::fs::create_dir_all(&data_dir)?;
    let session_dir = args
        .session_dir
        .clone()
        .map(PathBuf::from)
        .unwrap_or_else(|| data_dir.join("sessions"));
    std::fs::create_dir_all(&session_dir)?;

    let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%SZ").to_string();
    let mode_label = if args.raw { "raw" } else { map_mode.as_str() };
    let session_id = format!("zork-{}-{}-{stamp}", args.game, mode_label);
    // Full runtime trace + lashlang execution log (gitignored, under session_dir).
    let trace_path = session_dir.join(format!("trace_{stamp}.jsonl"));
    let lashlang_path = session_dir.join(format!("lashlang_{stamp}.jsonl"));

    // ---- lash core (RLM) -------------------------------------------------
    let provider = ProviderHandle::new(
        OpenAiCompatibleProvider::new(api_key, OPENROUTER_BASE_URL)
            .with_options(ProviderOptions {
                thinking: ProviderThinkingPolicy { expose: true },
                ..ProviderOptions::default()
            })
            .into_components(),
    );
    let store_factory = Arc::new(lash_turso_store::TursoSessionStoreFactory::new(
        data_dir.join("lash-sessions"),
    ));
    let artifact_store = Arc::new(
        lash_turso_store::Store::open(&data_dir.join("artifacts.db"))
            .await
            .map_err(|e| anyhow::anyhow!("opening artifact store: {e}"))?,
    ) as Arc<dyn lash::persistence::LashlangArtifactStore>;
    let model_spec = ModelSpec::from_token_limits(model.clone(), Some(model_variant.clone()), 200_000, None, None)
        .map_err(|e| anyhow::anyhow!("invalid model metadata: {e}"))?;

    let core = LashCore::rlm()
        .provider(provider)
        .model(model_spec)
        .store_factory(store_factory)
        .attachment_store(Arc::new(lash::persistence::FileAttachmentStore::new(
            data_dir.join("attachments"),
        )))
        .lashlang_artifact_store(artifact_store)
        .effect_host(Arc::new(lash::durability::InlineEffectHost::default()))
        .trace_sink(Some(Arc::new(JsonlTraceSink::new(trace_path.clone()))))
        .trace_level(TraceLevel::Extended)
        .lashlang_execution_jsonl_path(Some(lashlang_path.clone()))
        .build()
        .map_err(|e| anyhow::anyhow!("building lash core: {e}"))?;

    // ---- shared tool state + session ------------------------------------
    // In raw mode there are no map tools, so don't preload the full map.
    let effective_map_mode = if args.raw { MapMode::None } else { map_mode };
    let state = Arc::new(Mutex::new(ToolState::new(effective_map_mode)));
    let session = core
        .session(&session_id)
        .plugin::<ZorkPlugin>(ZorkConfig {
            state: Arc::clone(&state),
            map_mode: effective_map_mode,
            raw: args.raw,
        })
        .open()
        .await
        .map_err(|e| anyhow::anyhow!("opening session: {e}"))?;

    // ---- game ------------------------------------------------------------
    eprintln!(
        "[lash-zork] game={} mode={} model={} ({}) max_turns={}",
        args.game,
        if args.raw { "raw (no tools)" } else { map_mode.as_str() },
        model,
        model_variant,
        args.max_turns
    );
    let (mut gameplay, opening) = ZorkSession::start(&args.game).await?;
    let mut log = SessionLogger::create(&session_dir, &stamp)?;
    eprintln!("[lash-zork] logging to {}", log.jsonl_path.display());
    eprintln!("[lash-zork] trace: {}", trace_path.display());
    eprintln!("[lash-zork] lashlang: {}", lashlang_path.display());

    // Unique-rooms-discovered tracker (the comparable "Rooms" metric).
    // Seed the tracker's current room from the opening for turn-1 transition
    // disambiguation, but do NOT count it: zork-bench only counts rooms detected
    // on actual turns, so the opening title banner is never a counted room.
    let mut tracker = rooms::RoomTracker::new();
    let mut visited: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let _ = tracker.detect_room(&opening, None);

    // ---- harness loop ----------------------------------------------------
    let mut next_input = format!("Game start:\n{opening}");
    let mut usage_total = Map::new();
    let mut found: Vec<String> = Vec::new();
    let mut deposited: Vec<String> = Vec::new();
    let mut last_score: Option<i64> = None;
    let mut max_score: Option<i64> = None;
    let mut termination = "max_turns".to_string();
    let mut turns_run = 0usize;
    let mut deaths = 0usize;
    let mut first_death_turn: Option<usize> = None;

    for turn in 1..=args.max_turns {
        turns_run = turn;
        let output = match session
            .turn(TurnInput::text(next_input.clone()))
            .require_submit_schema(json!({ "type": "string" }))?
            .run()
            .await
        {
            Ok(o) => o,
            Err(e) => {
                termination = format!("turn_error: {e}");
                eprintln!("[lash-zork] turn {turn} error: {e}");
                break;
            }
        };

        let command = output
            .submitted_value()
            .and_then(Value::as_str)
            .map(str::to_string);
        let Some(command) = command else {
            termination = "no_submit".to_string();
            eprintln!("[lash-zork] turn {turn}: model did not submit a command; stopping");
            break;
        };

        add_usage(&mut usage_total, &serde_json::to_value(&output.result.usage)?);
        let tool_calls = serde_json::to_value(&output.result.tool_calls).unwrap_or(json!([]));
        let activities = serde_json::to_value(&output.activities).unwrap_or(json!([]));

        // Send the command to the game.
        let game_output = match gameplay.send_command(&command).await {
            Ok(out) => out,
            Err(e) => {
                log_turn(&mut log, turn, &command, "", &tool_calls, &activities, last_score)?;
                termination = format!("game_session_error: {e}");
                eprintln!("[lash-zork] turn {turn}: {e}");
                break;
            }
        };
        track_treasures(&command, &game_output, &mut found, &mut deposited);
        if let Some(r) = tracker.detect_room(&game_output, Some(&command)) {
            visited.insert(r);
        }
        if game::is_death(&game_output) {
            deaths += 1;
            first_death_turn.get_or_insert(turn);
        }

        let over = game::is_game_over(&game_output);
        last_score = gameplay.get_score().await.or(last_score);
        if let Some(s) = last_score {
            max_score = Some(max_score.map_or(s, |m| m.max(s)));
        }

        eprintln!(
            "[lash-zork] turn {turn:>3} | > {command:<28} | rooms={} score={} (max {}) treasures={}",
            visited.len(),
            last_score.map(|s| s.to_string()).unwrap_or_else(|| "?".into()),
            max_score.map(|s| s.to_string()).unwrap_or_else(|| "?".into()),
            deposited.len()
        );
        log_turn(&mut log, turn, &command, &game_output, &tool_calls, &activities, last_score)?;

        if over {
            termination = "game_over".to_string();
            break;
        }
        next_input = game_output;
    }

    // ---- summary ---------------------------------------------------------
    let rooms_recorded = state.lock().unwrap().recorded.len();
    let summary = json!({
        "game": args.game,
        "mode": if args.raw { "raw" } else { map_mode.as_str() },
        "raw": args.raw,
        "model": model,
        "model_variant": model_variant,
        "session_id": session_id,
        "turns_run": turns_run,
        "termination": termination,
        "max_score": max_score,
        "final_score": last_score,
        "deaths": deaths,
        "turns_to_first_death": first_death_turn,
        "rooms_discovered": visited.len(),
        "rooms_visited": visited.iter().collect::<Vec<_>>(),
        "rooms_recorded": rooms_recorded,
        "treasures_found": found,
        "treasures_deposited": deposited,
        "usage_total": Value::Object(usage_total),
    });
    log.log_summary(&summary)?;
    println!("\n{}", serde_json::to_string_pretty(&summary)?);

    gameplay.close().await;
    let _ = session.close().await;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn log_turn(
    log: &mut SessionLogger,
    turn: usize,
    command: &str,
    game_output: &str,
    tool_calls: &Value,
    activities: &Value,
    score: Option<i64>,
) -> Result<()> {
    log.log_turn(&json!({
        "turn": turn,
        "command": command,
        "game_output": game_output,
        "tool_calls": tool_calls,
        "activities": activities,
        "score": score,
    }))
}

/// Sum integer fields of per-turn token usage into a running total.
fn add_usage(total: &mut Map<String, Value>, usage: &Value) {
    if let Some(obj) = usage.as_object() {
        for (k, v) in obj {
            if let Some(n) = v.as_i64() {
                let entry = total.entry(k.clone()).or_insert(json!(0));
                let cur = entry.as_i64().unwrap_or(0);
                *entry = json!(cur + n);
            }
        }
    }
}

/// Detect treasure pickups/deposits from a command + game response. Faithful
/// port of zork-bench's treasures.py: strip the take verb, match the longest
/// treasure synonym as a *whole word* in the noun phrase, and require the game
/// to confirm with "Taken." / "Done.".
fn track_treasures(command: &str, output: &str, found: &mut Vec<String>, deposited: &mut Vec<String>) {
    let synonyms = treasure_synonyms();
    if let Some(id) = match_take(command, output, &synonyms)
        && !found.contains(&id)
    {
        found.push(id);
    }
    if let Some(id) = match_deposit(command, output, &synonyms)
        && !deposited.contains(&id)
    {
        deposited.push(id);
    }
}

fn match_take(command: &str, output: &str, synonyms: &[(String, String)]) -> Option<String> {
    let lc = command.trim().to_lowercase();
    let noun = ["take ", "get ", "grab ", "pick up "]
        .iter()
        .find_map(|verb| lc.strip_prefix(verb))?;
    let id = match_synonym(noun, synonyms)?;
    taken_re().is_match(output).then_some(id)
}

fn match_deposit(command: &str, output: &str, synonyms: &[(String, String)]) -> Option<String> {
    let caps = deposit_re().captures(command.trim())?;
    let noun = caps.get(1)?.as_str().to_lowercase();
    let id = match_synonym(&noun, synonyms)?;
    done_re().is_match(output).then_some(id)
}

/// Longest synonym (synonyms come pre-sorted longest-first) that appears as a
/// whole word in the noun phrase. Mirrors `_match_synonym` with `\bsyn\b`.
fn match_synonym(noun: &str, synonyms: &[(String, String)]) -> Option<String> {
    let noun = noun.to_lowercase();
    synonyms
        .iter()
        .find(|(syn, _)| contains_word(&noun, syn))
        .map(|(_, id)| id.clone())
}

/// `\bneedle\b`-style whole-word containment (word chars = alphanumeric + `_`).
fn contains_word(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut from = 0;
    while let Some(pos) = haystack[from..].find(needle) {
        let i = from + pos;
        let before_ok = i == 0 || !haystack[..i].chars().next_back().is_some_and(is_word);
        let after = i + needle.len();
        let after_ok = after >= haystack.len() || !haystack[after..].chars().next().is_some_and(is_word);
        if before_ok && after_ok {
            return true;
        }
        from = i + 1;
        if from >= haystack.len() {
            break;
        }
    }
    false
}

fn taken_re() -> &'static regex::Regex {
    static R: OnceLock<regex::Regex> = OnceLock::new();
    R.get_or_init(|| regex::Regex::new(r"\bTaken\.").unwrap())
}

fn done_re() -> &'static regex::Regex {
    static R: OnceLock<regex::Regex> = OnceLock::new();
    R.get_or_init(|| regex::Regex::new(r"\bDone\.").unwrap())
}

fn deposit_re() -> &'static regex::Regex {
    static R: OnceLock<regex::Regex> = OnceLock::new();
    R.get_or_init(|| {
        regex::Regex::new(
            r"(?i)^(?:put|drop|place|insert)\s+(.+?)\s+in(?:to)?\s+(?:the\s+)?trophy\s+case\b",
        )
        .unwrap()
    })
}

/// (synonym, treasure_id) pairs, longest synonym first.
fn treasure_synonyms() -> Vec<(String, String)> {
    let table: Vec<Value> = serde_json::from_str(TREASURES_JSON).expect("valid treasures json");
    let mut pairs: Vec<(String, String)> = Vec::new();
    for t in &table {
        let id = t.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
        if let Some(syns) = t.get("synonyms").and_then(Value::as_array) {
            for s in syns {
                if let Some(s) = s.as_str() {
                    pairs.push((s.to_lowercase(), id.clone()));
                }
            }
        }
    }
    pairs.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
    pairs
}
