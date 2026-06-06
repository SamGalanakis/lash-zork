# lash-zork

Runs the [zork-bench](https://github.com/mnky9800n/zork-bench) reasoning eval on
the [lash](https://github.com/SamGalanakis/lash) agentic substrate.

Same game container, same six tools as zork-bench. The **harness is different**:
instead of zork-bench's Python agent loop with native tool-calls, lash drives
the **RLM protocol** — the model writes a `lashlang` block that calls the tools
and ends the turn with `submit("<game command>")`.

```
model (OpenRouter, any model)
  └─ writes lashlang:
       await map.record_room({ room_name, exits, items })?
       submit("open mailbox")          ← the game command
  │
  ▼
lash runtime (RLM protocol, tools, session state, durability via Turso)
  │
  ▼
docker (dfrotz + Infocom game files)   ← shared with zork-bench
```

## Tools (same as zork-bench)

| lashlang call | purpose |
|---|---|
| `map.record_room({room_name, exits, items})` | record a visited room (merges on revisit) |
| `map.look_up_room({room_name})` | retrieve a recorded room |
| `map.list_known_rooms({})` | list recorded rooms |
| `map.find_path({from_room, to_room})` | BFS over the self-built map |
| `inventory.update({action, item})` | track inventory |
| `notes.add({note})` | scratchpad |

Map tools are gated by `--map-mode`: `none` (no map tools), `explore` (build your
own, default), `full` (pre-loaded Zork I map).

## Setup

Requires Docker and a Rust toolchain (edition 2024 / rustc ≥ 1.85).

```bash
# OpenRouter key (already placed in .env)
# OPENROUTER_API_KEY=sk-or-...

# The game image is built automatically on first run from ./Dockerfile.
```

## Run

```bash
cargo run --release --                                   # zork1, explore, claude-sonnet-4.6
cargo run --release -- --map-mode none --max-turns 100
cargo run --release -- --model openai/gpt-5.1 --model-variant medium
cargo run --release -- --game zork1 --map-mode full --max-turns 500
```

### Flags

| flag | default | meaning |
|---|---|---|
| `--game` | `zork1` | game key (zork1/zork2/zork3/...) |
| `--map-mode` | `explore` | `none` \| `explore` \| `full` |
| `--max-turns` | `50` | stop after N game turns |
| `--model` | `anthropic/claude-sonnet-4.6` | OpenRouter model id (or `OPENROUTER_MODEL`) |
| `--model-variant` | `high` | reasoning effort: low/medium/high |
| `--data-dir` | `.lash-zork` | lash session state + artifacts |
| `--session-dir` | `<data-dir>/sessions` | per-run logs |

## Output

Each run writes `session_<stamp>.jsonl` (one record per turn + a final summary
with score, rooms recorded, treasures found/deposited, token usage) and a
`session_<stamp>.txt` transcript. A summary is also printed to stdout.

## Layout

```
src/main.rs    CLI + lash RLM wiring + turn loop + metrics
src/tools.rs   ToolState + 6 tools as RLM agent-surface ops (ported from tools.py)
src/game.rs    docker dfrotz I/O (ported from session.py)
src/prompt.rs  system instructions (RLM/lashlang flavored)
src/logger.rs  jsonl + txt session logs
assets/        zork1_map.json, zork1_treasures.json (generated from zork-bench)
Dockerfile     game container (copied from zork-bench)
```
