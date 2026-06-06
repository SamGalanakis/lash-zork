//! Per-session logging: a machine-readable JSONL stream plus a human-readable
//! transcript, mirroring zork-bench's two-file output.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::{Value, json};

pub struct SessionLogger {
    jsonl: File,
    txt: File,
    pub jsonl_path: PathBuf,
}

impl SessionLogger {
    pub fn create(dir: &Path, stamp: &str) -> Result<Self> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let jsonl_path = dir.join(format!("session_{stamp}.jsonl"));
        let txt_path = dir.join(format!("session_{stamp}.txt"));
        let jsonl = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&jsonl_path)?;
        let txt = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&txt_path)?;
        Ok(Self {
            jsonl,
            txt,
            jsonl_path,
        })
    }

    pub fn log_turn(&mut self, record: &Value) -> Result<()> {
        writeln!(self.jsonl, "{record}")?;
        self.jsonl.flush()?;
        self.write_txt_turn(record)?;
        Ok(())
    }

    pub fn log_summary(&mut self, summary: &Value) -> Result<()> {
        writeln!(self.jsonl, "{}", json!({ "summary": summary }))?;
        self.jsonl.flush()?;
        writeln!(self.txt, "\n===== SESSION SUMMARY =====")?;
        writeln!(self.txt, "{}", serde_json::to_string_pretty(summary)?)?;
        self.txt.flush()?;
        Ok(())
    }

    fn write_txt_turn(&mut self, r: &Value) -> Result<()> {
        let turn = r.get("turn").and_then(Value::as_i64).unwrap_or(-1);
        writeln!(self.txt, "\n----- TURN {turn} -----")?;
        if let Some(reasoning) = r.get("reasoning").and_then(Value::as_str)
            && !reasoning.trim().is_empty()
        {
            writeln!(self.txt, "[thinking]\n{reasoning}")?;
        }
        if let Some(code) = r.get("code").and_then(Value::as_str)
            && !code.trim().is_empty()
        {
            writeln!(self.txt, "[lashlang]\n{code}")?;
        }
        if let Some(tools) = r.get("tool_calls").and_then(Value::as_array) {
            for t in tools {
                let name = t.get("name").and_then(Value::as_str).unwrap_or("?");
                writeln!(self.txt, "[tool] {name} {}", t.get("args").cloned().unwrap_or(json!({})))?;
            }
        }
        if let Some(cmd) = r.get("command").and_then(Value::as_str) {
            writeln!(self.txt, "[command] {cmd}")?;
        }
        if let Some(out) = r.get("game_output").and_then(Value::as_str) {
            writeln!(self.txt, "[game]\n{out}")?;
        }
        self.txt.flush()?;
        Ok(())
    }
}
