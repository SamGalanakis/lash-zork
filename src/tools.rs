//! The six zork-bench tools, exposed to the model as lash RLM host operations.
//!
//! Tool *logic* is a faithful port of zork-bench's `tools.py::ToolRegistry`.
//! The difference is the surface: instead of native LLM tool-calls, these are
//! registered as lash tools and invoked from lashlang as
//! `await map.record_room({ ... })?` etc.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use lash::{
    PluginBinding,
    plugins::{PluginError, PluginFactory, PluginRegistrar, PluginSessionContext, SessionPlugin},
    prompt::PromptContribution,
    tools::{
        StaticToolExecute, StaticToolProvider, ToolAgentSurface, ToolCall, ToolDefinition,
        ToolResult,
    },
};
use serde_json::{Value, json};

use crate::prompt::{raw_instructions, system_instructions};

const MAP_JSON: &str = include_str!("../assets/zork1_map.json");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapMode {
    None,
    Explore,
    Full,
}

impl MapMode {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s {
            "none" => Ok(Self::None),
            "explore" => Ok(Self::Explore),
            "full" => Ok(Self::Full),
            other => Err(anyhow::anyhow!(
                "invalid map-mode '{other}' (expected none|explore|full)"
            )),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Explore => "explore",
            Self::Full => "full",
        }
    }
    fn has_map_tools(self) -> bool {
        !matches!(self, Self::None)
    }
}

#[derive(Default, Clone)]
pub struct RoomEntry {
    pub exits: BTreeMap<String, String>,
    pub items: Vec<String>,
}

/// Mutable agent state shared between the tools (writers) and the harness
/// (reads metrics at the end). Mirrors `ToolRegistry`.
#[derive(Default)]
pub struct ToolState {
    pub rooms: BTreeMap<String, RoomEntry>,
    pub inventory: Vec<String>,
    pub notes: Vec<String>,
    /// Rooms the model explicitly recorded (the headline exploration metric).
    pub recorded: BTreeSet<String>,
}

impl ToolState {
    pub fn new(map_mode: MapMode) -> Self {
        let mut state = Self::default();
        if map_mode == MapMode::Full {
            state.preload_full_map();
        }
        state
    }

    fn preload_full_map(&mut self) {
        let map: BTreeMap<String, Value> =
            serde_json::from_str(MAP_JSON).expect("bundled zork1_map.json is valid");
        for (name, data) in map {
            let exits = data
                .get("exits")
                .and_then(Value::as_object)
                .map(|m| {
                    m.iter()
                        .filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_string())))
                        .collect()
                })
                .unwrap_or_default();
            let items = data
                .get("items")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                .unwrap_or_default();
            self.rooms.insert(name, RoomEntry { exits, items });
        }
    }

    fn record_room(&mut self, room: &str, exits: BTreeMap<String, String>, items: Vec<String>) -> Value {
        self.recorded.insert(room.to_string());
        let entry = self.rooms.entry(room.to_string()).or_default();
        entry.exits.extend(exits);
        for item in items {
            if !entry.items.contains(&item) {
                entry.items.push(item);
            }
        }
        json!({ "recorded": room, "exits": entry.exits, "items": entry.items })
    }

    fn look_up_room(&self, room: &str) -> Value {
        match self.rooms.get(room) {
            None => json!(format!("Room not recorded yet: '{room}'")),
            Some(r) => json!({ "room": room, "exits": r.exits, "items": r.items }),
        }
    }

    fn list_known_rooms(&self) -> Value {
        let summary: BTreeMap<String, Value> = self
            .rooms
            .iter()
            .map(|(name, data)| {
                (
                    name.clone(),
                    json!({
                        "exits": data.exits.keys().collect::<Vec<_>>(),
                        "destinations": data.exits.values().collect::<Vec<_>>(),
                    }),
                )
            })
            .collect();
        json!({ "known_rooms": summary, "count": self.rooms.len() })
    }

    fn find_path(&self, from: &str, to: &str) -> Value {
        if !self.rooms.contains_key(from) {
            return json!(format!("Starting room not recorded yet: '{from}'"));
        }
        if !self.rooms.contains_key(to) {
            return json!(format!("Destination room not recorded yet: '{to}'"));
        }
        if from == to {
            return json!({ "path": [], "steps": 0 });
        }
        let mut queue: VecDeque<(String, Vec<(String, String)>)> = VecDeque::new();
        queue.push_back((from.to_string(), Vec::new()));
        let mut visited: BTreeSet<String> = BTreeSet::from([from.to_string()]);
        while let Some((current, path)) = queue.pop_front() {
            let Some(room) = self.rooms.get(&current) else {
                continue;
            };
            for (direction, dest) in &room.exits {
                if dest == to {
                    let mut complete = path.clone();
                    complete.push((direction.clone(), dest.clone()));
                    let steps: Vec<Value> = complete
                        .iter()
                        .map(|(d, r)| json!({ "direction": d, "room": r }))
                        .collect();
                    return json!({ "path": steps, "steps": complete.len() });
                }
                if !visited.contains(dest) && self.rooms.contains_key(dest) {
                    visited.insert(dest.clone());
                    let mut next = path.clone();
                    next.push((direction.clone(), dest.clone()));
                    queue.push_back((dest.clone(), next));
                }
            }
        }
        json!(format!("No known path from '{from}' to '{to}' using recorded exits."))
    }

    fn update_inventory(&mut self, action: &str, item: &str) -> Value {
        match action {
            "add" if !self.inventory.iter().any(|i| i == item) => {
                self.inventory.push(item.to_string());
            }
            "remove" => self.inventory.retain(|i| i != item),
            _ => {}
        }
        json!(self.inventory)
    }

    fn add_note(&mut self, note: &str) -> Value {
        self.notes.push(note.to_string());
        json!(format!("Note recorded. Total notes: {}", self.notes.len()))
    }
}

// ---------------------------------------------------------------------------
// Plugin wiring
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct ZorkPlugin;

#[derive(Clone)]
pub struct ZorkConfig {
    pub state: Arc<Mutex<ToolState>>,
    pub map_mode: MapMode,
    /// Raw mode: register no tools; the model uses the persistent REPL as memory.
    pub raw: bool,
}

impl PluginBinding for ZorkPlugin {
    const ID: &'static str = "zork";
    type SessionConfig = ZorkConfig;
    type Input = ();

    fn factory(config: &Self::SessionConfig) -> Arc<dyn PluginFactory> {
        Arc::new(ZorkFactory {
            cfg: config.clone(),
        })
    }
}

struct ZorkFactory {
    cfg: ZorkConfig,
}

impl PluginFactory for ZorkFactory {
    fn id(&self) -> &'static str {
        ZorkPlugin::ID
    }
    fn build(&self, _ctx: &PluginSessionContext) -> Result<Arc<dyn SessionPlugin>, PluginError> {
        Ok(Arc::new(ZorkSessionPlugin {
            cfg: self.cfg.clone(),
        }))
    }
}

struct ZorkSessionPlugin {
    cfg: ZorkConfig,
}

impl SessionPlugin for ZorkSessionPlugin {
    fn id(&self) -> &'static str {
        ZorkPlugin::ID
    }

    fn register(&self, reg: &mut PluginRegistrar) -> Result<(), PluginError> {
        let instructions = if self.cfg.raw {
            raw_instructions()
        } else {
            system_instructions(self.cfg.map_mode)
        };
        reg.prompt().contribute(Arc::new(move |_ctx| {
            let instructions = instructions.clone();
            Box::pin(async move {
                Ok(vec![PromptContribution::environment(
                    "Zork Harness",
                    instructions,
                )])
            })
        }));
        // Raw mode registers no tools: the REPL globals are the agent's memory.
        if !self.cfg.raw {
            reg.tools().provider(Arc::new(StaticToolProvider::new(
                tool_definitions(self.cfg.map_mode),
                ZorkTools {
                    state: Arc::clone(&self.cfg.state),
                },
            )))?;
        }
        Ok(())
    }
}

struct ZorkTools {
    state: Arc<Mutex<ToolState>>,
}

#[async_trait]
impl StaticToolExecute for ZorkTools {
    async fn execute(&self, call: ToolCall<'_>) -> ToolResult {
        let args = &call.args;
        let mut state = match self.state.lock() {
            Ok(s) => s,
            Err(_) => return ToolResult::err_fmt("tool state lock poisoned"),
        };
        let result = match call.name {
            "record_room" => {
                let Some(room) = args.get("room_name").and_then(Value::as_str) else {
                    return ToolResult::err_fmt("record_room requires string room_name");
                };
                let exits = args
                    .get("exits")
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.iter()
                            .filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_string())))
                            .collect()
                    })
                    .unwrap_or_default();
                let items = args
                    .get("items")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                    .unwrap_or_default();
                state.record_room(room, exits, items)
            }
            "look_up_room" => {
                let Some(room) = args.get("room_name").and_then(Value::as_str) else {
                    return ToolResult::err_fmt("look_up_room requires string room_name");
                };
                state.look_up_room(room)
            }
            "list_known_rooms" => state.list_known_rooms(),
            "find_path" => {
                let from = args.get("from_room").and_then(Value::as_str).unwrap_or("");
                let to = args.get("to_room").and_then(Value::as_str).unwrap_or("");
                state.find_path(from, to)
            }
            "update_inventory" => {
                let action = args.get("action").and_then(Value::as_str).unwrap_or("");
                let item = args.get("item").and_then(Value::as_str).unwrap_or("");
                state.update_inventory(action, item)
            }
            "add_note" => {
                let note = args.get("note").and_then(Value::as_str).unwrap_or("");
                state.add_note(note)
            }
            other => return ToolResult::err_fmt(format!("unknown tool '{other}'")),
        };
        ToolResult::ok(result)
    }
}

fn tool_definitions(map_mode: MapMode) -> Vec<ToolDefinition> {
    let mut defs = Vec::new();
    if map_mode.has_map_tools() {
        defs.push(
            ToolDefinition::raw(
                "tool:record_room",
                "record_room",
                "Record a room you just visited: its name, visible exits, and notable items. \
                 Exits is a map of direction -> destination room name (omit unknown destinations). \
                 Revisiting merges with existing data.",
                json!({
                    "type": "object",
                    "properties": {
                        "room_name": {"type": "string"},
                        "exits": {"type": "object", "additionalProperties": {"type": "string"}},
                        "items": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["room_name", "exits", "items"]
                }),
                json!({"type": "object"}),
            )
            .with_agent_surface(ToolAgentSurface::new(["map"], "record_room")),
        );
        defs.push(
            ToolDefinition::raw(
                "tool:look_up_room",
                "look_up_room",
                "Look up the exits and items you previously recorded for a room.",
                json!({
                    "type": "object",
                    "properties": {"room_name": {"type": "string"}},
                    "required": ["room_name"]
                }),
                json!({"type": "object"}),
            )
            .with_agent_surface(ToolAgentSurface::new(["map"], "look_up_room")),
        );
        defs.push(
            ToolDefinition::raw(
                "tool:list_known_rooms",
                "list_known_rooms",
                "List every room you have recorded so far with its known exits.",
                json!({"type": "object", "properties": {}, "additionalProperties": false}),
                json!({"type": "object"}),
            )
            .with_agent_surface(ToolAgentSurface::new(["map"], "list_known_rooms")),
        );
        defs.push(
            ToolDefinition::raw(
                "tool:find_path",
                "find_path",
                "Find a route between two recorded rooms (BFS over your self-built map).",
                json!({
                    "type": "object",
                    "properties": {"from_room": {"type": "string"}, "to_room": {"type": "string"}},
                    "required": ["from_room", "to_room"]
                }),
                json!({"type": "object"}),
            )
            .with_agent_surface(ToolAgentSurface::new(["map"], "find_path")),
        );
    }
    defs.push(
        ToolDefinition::raw(
            "tool:update_inventory",
            "update_inventory",
            "Track an item you picked up (action 'add') or dropped (action 'remove'). Returns the full inventory.",
            json!({
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["add", "remove"]},
                    "item": {"type": "string"}
                },
                "required": ["action", "item"]
            }),
            json!({"type": "array"}),
        )
        .with_agent_surface(ToolAgentSurface::new(["inventory"], "update")),
    );
    defs.push(
        ToolDefinition::raw(
            "tool:add_note",
            "add_note",
            "Append a free-form note to your scratchpad (puzzle clues, reminders).",
            json!({
                "type": "object",
                "properties": {"note": {"type": "string"}},
                "required": ["note"]
            }),
            json!({"type": "string"}),
        )
        .with_agent_surface(ToolAgentSurface::new(["notes"], "add")),
    );
    defs
}
