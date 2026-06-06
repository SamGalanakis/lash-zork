//! Room detection from game output — a faithful port of zork-bench's
//! `RoomTracker` (agent.py). This is what produces the comparable "Rooms"
//! (unique rooms discovered) metric, independent of the map tools, so it works
//! in every map-mode (including `none`, where there are no map tools).

use std::collections::{HashMap, HashSet};

const NON_ROOM_PATTERNS: &str = include_str!("../assets/non_room_patterns.json");
const AMBIGUOUS_BY_DESCRIPTION: &str = include_str!("../assets/ambiguous_by_description.json");
const AMBIGUOUS_BY_TRANSITION: &str = include_str!("../assets/ambiguous_by_transition.json");
const DIRECTIONS: &str = include_str!("../assets/directions.json");
const SHORT_DIRECTIONS: &str = include_str!("../assets/short_directions.json");

pub struct RoomTracker {
    current_room: Option<String>,
    patterns: Vec<String>,
    by_description: HashMap<String, Vec<(String, String)>>,
    by_transition: HashMap<(String, String, String), String>,
    directions: HashSet<String>,
    short_directions: HashMap<String, String>,
}

impl RoomTracker {
    pub fn new() -> Self {
        let patterns: Vec<String> = serde_json::from_str(NON_ROOM_PATTERNS).unwrap();
        let by_description_raw: HashMap<String, Vec<Vec<String>>> =
            serde_json::from_str(AMBIGUOUS_BY_DESCRIPTION).unwrap();
        let by_description = by_description_raw
            .into_iter()
            .map(|(k, v)| {
                (
                    k,
                    v.into_iter()
                        .map(|pair| (pair[0].clone(), pair[1].clone()))
                        .collect(),
                )
            })
            .collect();
        let by_transition_raw: Vec<Vec<String>> =
            serde_json::from_str(AMBIGUOUS_BY_TRANSITION).unwrap();
        let by_transition = by_transition_raw
            .into_iter()
            .map(|e| ((e[0].clone(), e[1].clone(), e[2].clone()), e[3].clone()))
            .collect();
        let directions: HashSet<String> = serde_json::from_str(DIRECTIONS).unwrap();
        let short_directions: HashMap<String, String> =
            serde_json::from_str(SHORT_DIRECTIONS).unwrap();
        Self {
            current_room: None,
            patterns,
            by_description,
            by_transition,
            directions,
            short_directions,
        }
    }

    /// Detect the (disambiguated) current room, updating internal state.
    pub fn detect_room(&mut self, game_output: &str, last_command: Option<&str>) -> Option<String> {
        let raw = self.detect_raw_room_name(game_output)?;
        let direction = last_command.and_then(|c| self.extract_direction(c));

        if let (Some(dir), Some(current)) = (&direction, &self.current_room) {
            let key = (current.clone(), dir.clone(), raw.clone());
            if let Some(resolved) = self.by_transition.get(&key) {
                let resolved = resolved.clone();
                self.current_room = Some(resolved.clone());
                return Some(resolved);
            }
        }

        if let Some(options) = self.by_description.get(&raw) {
            let lower = game_output.to_lowercase();
            for (substr, name) in options {
                if lower.contains(substr.as_str()) {
                    self.current_room = Some(name.clone());
                    return Some(name.clone());
                }
            }
        }

        self.current_room = Some(raw.clone());
        Some(raw)
    }

    fn extract_direction(&self, command: &str) -> Option<String> {
        let lc = command.to_lowercase();
        let parts: Vec<String> = lc.split_whitespace().map(str::to_string).collect();
        if parts.len() >= 2 && matches!(parts[0].as_str(), "go" | "walk" | "run" | "move") {
            let word = &parts[1];
            return Some(if self.directions.contains(word) {
                word.clone()
            } else {
                self.short_directions.get(word).cloned().unwrap_or_else(|| word.clone())
            });
        }
        if parts.len() == 1 {
            let word = &parts[0];
            if let Some(full) = self.short_directions.get(word) {
                return Some(full.clone());
            }
            if self.directions.contains(word) {
                return Some(word.clone());
            }
        }
        None
    }

    fn detect_raw_room_name(&self, game_output: &str) -> Option<String> {
        let lines: Vec<&str> = game_output.split('\n').collect();
        for line in lines.iter().take(8) {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if self.looks_like_room_name(line) {
                return Some(line.to_string());
            }
        }
        // Second pass: a room name after a death/teleport marker.
        let mut found_death = false;
        for line in &lines {
            let stripped = line.trim();
            let lower = stripped.to_lowercase();
            if lower.contains("you have died") || lower.contains("another chance") {
                found_death = true;
                continue;
            }
            if found_death && !stripped.is_empty() && self.looks_like_room_name(stripped) {
                return Some(stripped.to_string());
            }
        }
        None
    }

    fn looks_like_room_name(&self, line: &str) -> bool {
        if line.is_empty() || line.len() > 50 {
            return false;
        }
        if line.ends_with(['.', '!', '?', ':']) {
            return false;
        }
        if line.starts_with(['[', '(', '>', '*']) {
            return false;
        }
        let lower = line.to_lowercase();
        if self.patterns.iter().any(|p| lower.starts_with(p.as_str())) {
            return false;
        }
        // First character must not be lowercase (room names are capitalised).
        if line.chars().next().is_some_and(|c| c.is_lowercase()) {
            return false;
        }
        true
    }
}
