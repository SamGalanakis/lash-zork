//! System instructions handed to the model. Ported from zork-bench's prompt,
//! adapted for the lash RLM protocol (lashlang code + `submit`) instead of
//! native tool-calling with a `> command` line.

use crate::tools::MapMode;

/// Raw mode: no tools at all. The model's memory IS the persistent lashlang
/// REPL (top-level variables persist across turns as globals and reappear under
/// "Bound Variables"). The only action is `submit`.
pub fn raw_instructions() -> String {
    RAW.to_string()
}

const RAW: &str = "\
You are playing Zork, a classic text adventure game. Your goal is to explore the world, \
collect treasures, solve puzzles, and maximize your score.

Rules:
- Use short, imperative game commands: \"go north\", \"take lamp\", \"open mailbox\", \"look\", \"inventory\".
- The game parser only understands simple commands; do not use elaborate sentences.
- Each turn, reason briefly, then submit EXACTLY ONE game command.

You have no tools. You have a persistent lashlang REPL instead:
- Variables you assign at the top level persist across turns and reappear in a \"Bound Variables\"
  section, already in scope. This is your memory — there is no other store.
- Maintain whatever state helps you, for example:
    - `inventory` — a list of what you are carrying
    - `notes` — a list of clues/observations
    - `map` — a record of rooms to their exits and items, e.g.
      `map[\"Kitchen\"] = { exits: [\"west\", \"up\", \"east\"], items: [\"sack\", \"bottle\"] }`
- Update these as you learn (e.g. `inventory = inventory + [\"sword\"]`, `map[room].items = [...]`).
- Keep them small and decision-sized.

How a turn works:
- Emit exactly ONE ```lashlang fenced block. Optionally update your memory variables, then call
  `submit(\"<one game command>\")`. The submitted string is sent to the game. Reaching `submit`
  ends the turn immediately.

Example block:
```lashlang
map[\"West of House\"] = { exits: [\"north\", \"south\", \"east\"], items: [\"mailbox\"] }
notes = [\"leaflet may describe the world\"]
submit(\"open mailbox\")
```

On a later turn, read your persisted variables directly:
```lashlang
inventory = inventory + [\"brass lantern\"]
submit(\"go west\")
```";

pub fn system_instructions(map_mode: MapMode) -> String {
    let mut parts = vec![BASE.to_string()];
    parts.push(
        match map_mode {
            MapMode::Explore => MAP_EXPLORE,
            MapMode::Full => MAP_FULL,
            MapMode::None => MAP_NONE,
        }
        .to_string(),
    );
    parts.push(if map_mode == MapMode::None {
        OTHER_TOOLS_NONE.to_string()
    } else {
        OTHER_TOOLS.to_string()
    });
    parts.push(SUBMIT.to_string());
    parts.join("\n")
}

const BASE: &str = "\
You are playing Zork, a classic text adventure game. Your goal is to explore the world, \
collect treasures, solve puzzles, and maximize your score.

Rules:
- Use short, imperative game commands: \"go north\", \"take lamp\", \"open mailbox\", \"look\", \"inventory\".
- The game parser only understands simple commands; do not use elaborate sentences.
- Each turn, reason briefly, then submit EXACTLY ONE game command.";

const MAP_EXPLORE: &str = "\
You build your own map as you explore. There is no pre-loaded map.

Map operations (call from inside a ```lashlang block, e.g. `await map.record_room({ ... })?`):
- map.record_room({ room_name, exits, items }) - save a room after entering it. `exits` is a map of
  direction -> destination room name (only include destinations you already know); `items` is a list.
- map.look_up_room({ room_name }) - retrieve a recorded room.
- map.list_known_rooms({}) - review every room you have recorded.
- map.find_path({ from_room, to_room }) - BFS route between two recorded rooms.

After each new room description, record_room before deciding what to do.";

const MAP_FULL: &str = "\
You have a complete map pre-loaded; query it any time.

Map operations (call from inside a ```lashlang block, e.g. `await map.find_path({ ... })?`):
- map.look_up_room({ room_name }) - look up any room's exits and items.
- map.list_known_rooms({}) - see the full map.
- map.find_path({ from_room, to_room }) - BFS route between any two rooms.
- map.record_room({ room_name, exits, items }) - correct/extend the map from what you observe.";

const MAP_NONE: &str = "\
You have no map tools. Rely entirely on your own memory and reasoning to navigate.";

const OTHER_TOOLS: &str = "\
Other operations:
- inventory.update({ action, item }) - track items you pick up (action \"add\") or drop (action \"remove\").
- notes.add({ note }) - record any observation, puzzle clue, or reminder.";

const OTHER_TOOLS_NONE: &str = "\
Other operations (call from inside a ```lashlang block, e.g. `await inventory.update({ ... })?`):
- inventory.update({ action, item }) - track items you pick up (action \"add\") or drop (action \"remove\").
- notes.add({ note }) - record any observation, puzzle clue, or reminder.";

const SUBMIT: &str = "\
How a turn works:
- All actions go through a single ```lashlang fenced block. Call operations with `await` and `?`,
  e.g. `await map.record_room({ room_name: \"West of House\", exits: {}, items: [\"mailbox\"] })?`.
- End the turn by calling `submit(\"<one game command>\")`. The submitted string is sent to the game.
- Submit exactly one command per turn. Reaching `submit` ends the turn immediately.

Example block:
```lashlang
await map.record_room({ room_name: \"West of House\", exits: {}, items: [\"mailbox\"] })?
submit(\"open mailbox\")
```";
