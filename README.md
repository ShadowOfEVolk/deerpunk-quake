<div align="center">

<img src="docs/e1m1.jpg" width="720" alt="The opening court of e1m1 rendered by deerpunk-quake">

# deerpunk-quake

**Native Quake on the deerpunk engine: the original QuakeC simulation, BSP worlds
and id1 data, drawn by a modern GPU pipeline.**

</div>

deerpunk-quake plays classic Quake as two game libraries on the
[deerpunk](https://github.com/ShadowOfEVolk/deerpunk) engine: an authoritative
`quake-server` that runs the original QuakeC code from `progs.dat`, and a
`quake-client` that renders the world. A small launcher validates your data,
builds both cdylibs, and starts the engine against them.

This project ships no game data and downloads none — you bring your own copy of
the classic game.

## Status

The Deerpunk inspector's `serverentities` collection shows live Quake edicts,
including invisible triggers. Inspect an entity for its slot, class, transform,
velocity and health. The server stores each edict's VM fields on the same
Flecs entity in a server-only component sized from `progs.dat`. Strings use
map-local handles. Expand `QuakeFields` in the server inspector to see the
fields declared by the loaded game, including vectors, strings, entity slots
and function names. These are read-only views.

Visible entities use Deerpunk's `NetworkEntity` replication and interpolated
transforms. Each input step enters deerpunk's timed `UserCmd` queue. The server
runs QuakeC once per command; the client replays the engine's unacknowledged
commands from the matching Quake player state (eye, velocity and ground flag).
`cl_cmdrate` limits packet frequency, not local movement. HUD updates, sounds
and effects still use game-specific messages. No full world snapshot is sent
by the game libraries.

Early, but end-to-end: the launcher, engine and game libraries boot a real id1
install and the stock QuakeC runs unmodified. Expect rough edges, missing
polish, and the occasional crash — this is a work-in-progress, not a release.

- 🧠 **The real QuakeC VM** — `progs.dat` executes on an authoritative server
  simulation; the VM stays alive across level changes, so inter-mission state
  transfers.
- 🗺️ **Native id1 data** — PAK archives and loose files, BSP29 maps, PAL/PCX
  textures, MDL models, SPR sprites, WAV sounds.
- 🩸 **Quake-identical feel** — stock movement model and physics, mouse look,
  ten weapon impulses, jump and run, HUD overlay and effects.
- 🎥 **Layered view** — pause menu on Esc, and a free-fly spectator camera via
  `cl_spectator 1`.

## Requirements

- A **Rust nightly** toolchain — `rust-toolchain.toml` pins it, and rustup
  installs it on the first build. The sibling deerpunk engine builds on
  **stable**.
- **CMake** and a **C/C++ compiler** on `PATH`: deerpunk compiles SDL2, RmlUi,
  FreeType and Lua from source.
- A copy of **classic Quake** (Steam, GOG, or the original CD) for its `Id1`
  directory.

## Quick start

Clone both repositories as siblings — the launcher expects the engine at
`../deerpunk`, and the engine's third-party comes in via submodules:

```sh
git clone git@github.com:ShadowOfEVolk/deerpunk-quake.git
git clone --recurse-submodules git@github.com:ShadowOfEVolk/deerpunk.git
cd deerpunk-quake
```

Point the launcher at your Quake data, either into the project gamedir or
externally (see below), then build and run:

```sh
cp -r "<your Quake>/Id1" gamedir/id1     # one option: local gamedir data
cargo run                                # first build compiles the engine's C/C++; allow minutes
```

The launcher fails loudly — `data dir ... not found` or `map start missing` —
when it cannot see the parts of your `id1` it needs.

## Running

```sh
cargo run                        # gamedir/id1, map "start"
cargo run -- +map e1m1           # any map from your data
cargo run -- ~/Games/Quake/Id1   # external install, default map
cargo run -- ~/Games/Quake/Id1 +map e1m2
```

A path ending in `Id1` is used as-is; a parent directory containing `id1/`
selects the nested one.

<div align="center">

<img src="docs/start.jpg" width="49%" alt="The start map">
<img src="docs/e1m2.jpg" width="49%" alt="The opening hall of e1m2">

</div>

### Command line

```
deerpunk-quake [data-dir] [-- <engine-args>]
```

- `data-dir` — path to Quake data: the `Id1` directory itself, or a parent
  directory holding `id1/`. Defaults to `gamedir/id1`.
- `--` — everything after is passed to the deerpunk engine; a leading `+` or
  `-` argument ends the launcher's own parsing.
- Use `changelevel e1m2` in the console to carry your inventory forward.
  At the level results screen, press fire or jump after the short delay.
- `+map <name>` — starting map (default `start`). Engine flags that pass
  through include `-nosound` and `--headless`.
- The launcher checks the data directory exists and `maps/<map>.bsp` is
  readable, builds the `quake-server`/`quake-client` cdylibs (release outside
  debug builds), then runs deerpunk with them and `QUAKE_ID1`/`QUAKE_MAP`
  exported for the game libraries.

## Controls

| Input        | Action          |
| ------------ | --------------- |
| WASD         | move            |
| Mouse        | look            |
| Left mouse   | attack          |
| Space        | jump            |
| Shift        | run             |
| `1`–`9`, `0` | select weapon   |
| Mouse wheel  | cycle weapons   |
| Esc          | pause menu      |

With `cl_spectator 1` the view becomes a free-fly camera: **E**/**Q** move
up/down, Shift flies fast, and the wheel nudges altitude. Quake console
commands (`+forward`, `+jump`, …) and cvars such as `skill` keep their stock
meaning.

## Tests

`cargo test` runs the workspace tests — launcher argument parsing,
the PAK/BSP/PCX/WAV/MDL/SPR parsers, prediction, and the QuakeC host and
builtins. None of them need game data.

## Repository layout

```text
src/main.rs      launcher — command line, id1 validation, gamelib build, engine exec
crates/common    id1 VFS (PAK + loose files), BSP29, gameplay protocol, prediction
crates/server    quake-server — QuakeC VM, authoritative simulation, physics, AI
crates/client    quake-client — input, camera, map/model/sprite rendering, HUD, audio
gamedir          engine gamedir — configs and shaders; gitignored id1/ holds your data
```

The engine itself is the separate [deerpunk][deerpunk] project. `gamedir/id1`
and every `.pak` file are gitignored: they are game data, not this project's
code.

## License

Original source, including the Rust QuakeC v6 interpreter and the client
prediction controller, is [MPL-2.0](LICENSES/MPL-2.0.txt). The movement and
collision code used by the client and server is distributed under
[GPL-2.0-or-later](LICENSES/GPL-2.0-or-later.txt). See [LICENSE](LICENSE) for
the exact file boundaries and combined distribution requirements. The game
libraries as a whole are **not MPL-only**. Game data and screenshots are not
covered by the source licenses; supply your own `id1`.

[deerpunk]: https://github.com/ShadowOfEVolk/deerpunk