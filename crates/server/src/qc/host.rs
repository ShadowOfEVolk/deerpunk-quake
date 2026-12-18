//! Host context for the QuakeC VM: raw global words, entity field storage and
//! builtin dispatch.
//!
//! The host owns **every global word** the `progs.dat` declares (initialized
//! from the program's globals lump), so the engine reads/writes `trace_*`,
//! `v_forward`/`v_right`/`v_up`, `frametime`, `changemap`, `msg_entity`,
//! `time`, `skill`, `parm1..parm16`, ... by name, plus the entity field
//! storage. Slot `0` is the world (entity `None`, engine id `0`), slot `1` is
//! the preset player (handle/id `1`); spawned entities get the lowest free
//! slot and their id equals the handle value.

use std::{
    collections::{HashMap, HashSet},
    num::NonZeroU64,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use glam::Vec3;

use quake_common::{
    bsp::Map,
    game::{Effect, Sound},
};

use deerpunk_engine_sdk::EngineApi;

use super::{
    args::BuiltinArgs,
    fields::Fields,
    program::Program,
    types::{EntityRef, FieldDef, FieldRef, FunctionIndex, QcString, Value, VmScalarType, VmType},
    words::Pool,
};

const PI: f32 = std::f32::consts::PI;

/// Process-wide edict generation counter: two Hosts (map loads) in the same
/// process must never stamp the same generation, world slot included.
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

fn next_generation() -> u64 {
    NEXT_GENERATION.fetch_add(1, Ordering::Relaxed)
}

/// NetQuake point events: svc_tempentity, type, then three WriteCoord calls.
/// Unlike QuakeWorld, a gunshot has no count byte.
#[derive(Default)]
pub(crate) enum TeStream {
    #[default]
    Idle,
    Type,
    Point(Effect, usize),
}

impl TeStream {
    pub(crate) fn byte(&mut self, byte: u8) {
        if byte == 23 {
            *self = Self::Type;
        } else if matches!(self, Self::Type) {
            let (kind, count) = match byte {
                0 | 1 | 7 | 8 => (3, 12), // spikes
                2 => (4, 20),             // gunshot
                3 | 4 | 10 => (0, 48),    // explosion / lava splash
                11 => (2, 48),            // teleport
                _ => {
                    *self = Self::Idle;
                    return;
                }
            };
            *self = Self::Point(
                Effect {
                    kind,
                    count,
                    ..Effect::default()
                },
                0,
            );
        } else {
            *self = Self::Idle;
        }
    }

    pub(crate) fn coord(&mut self, v: f32) -> Option<Effect> {
        let Self::Point(effect, n) = self else {
            *self = Self::Idle;
            return None;
        };
        effect.origin[*n] = v;
        *n += 1;
        if *n < 3 {
            return None;
        }
        let result = std::mem::take(effect);
        *self = Self::Idle;
        Some(result)
    }
}

fn handle(slot: usize) -> EntityRef {
    NonZeroU64::new(slot as u64)
}

fn string_arg(host: &Host, args: &BuiltinArgs, index: usize) -> String {
    args.string_bytes(&host.words, index)
        .ok()
        .flatten()
        .map(String::from_utf8_lossy)
        .map(|c| c.into_owned())
        .unwrap_or_default()
}

fn format_float(v: f32) -> String {
    let s = format!("{v}");
    s.strip_suffix(".0").map(str::to_owned).unwrap_or(s)
}

/// Quake's `stof`: parse a leading float, returning 0 on failure.
fn parse_float(bytes: &[u8]) -> f32 {
    let s = String::from_utf8_lossy(bytes).trim_start().to_owned();
    let end = s
        .find(|c: char| !matches!(c, '0'..='9' | '.' | '+' | '-' | 'e' | 'E'))
        .unwrap_or(s.len());
    s[..end].parse().unwrap_or(0.0)
}

/// The host side of the QuakeC runtime.
///
/// Owns the raw global words the interpreter executes against and the entity
/// field storage.
///
/// Engine-facing API (see the shared contract):
/// - fields: [`Host::f`], [`Host::v`], [`Host::s`], [`Host::ent`], [`Host::val`],
///   [`Host::set`], [`Host::spawn`], [`Host::remove`], [`Host::alive`], [`Host::len`]
/// - globals: [`Host::global`], [`Host::put`], [`Host::float_global`]
/// - resources written by builtins: [`Host::push_model`], [`Host::push_sound`],
///   [`Host::push_effect`], [`Host::set_message`], [`Host::change_map`],
///   [`Host::set_style`], [`Host::skill`]
pub struct Host {
    /// The loaded BSP for the current map (set by the simulation on start).
    pub(crate) map: Option<Map>,
    /// precache_model table: index 0 is always empty, model ids are 1-based.
    pub(crate) models: Vec<String>,
    /// Precache/played sounds, in registration order.
    pub(crate) sounds: Vec<Sound>,
    /// Precache/played effects, in registration order.
    pub(crate) effects: Vec<Effect>,
    /// Last centerprint/center message from QC.
    pub(crate) message: String,
    pub(super) message_until: f32,
    /// Pending level change requested by QC (`changelevel` support).
    pub(crate) changelevel: String,
    /// Mirror of the `time` global, kept by the simulation each tick.
    pub(crate) time: f32,
    /// Mirror of the `skill` global, set by the simulation on map start.
    pub(crate) skill: f32,
    /// Light styles set by QC (`LightStyle` builtin): style number -> string.
    pub(crate) styles: HashMap<usize, String>,
    /// Entity field name -> field offset (base for vectors/arrays).
    pub(crate) fields: HashMap<String, u16>,

    /// Every raw global word, initialized from the program's globals lump.
    pub(super) globals: Vec<u32>,
    /// Entity storage: one component per live slot. Slot `0` is the world
    /// (always alive), slot `1` the player. Engine id == slot == handle value.
    pub(super) edicts: Fields,
    /// String interning pool backing the words stored in `edicts` and the
    /// string globals.
    pub(super) words: Pool,
    /// Incarnation stamped at allocation, parallel to the entity slots: `None`
    /// while the slot is free. Drawn from [`NEXT_GENERATION`], strictly
    /// increasing across reuse and across Host recreation in one process.
    incarnations: Vec<Option<u64>>,
    /// Host global root addresses by def name (`put`/`global` by name).
    global_names: HashMap<String, u16>,
    /// Root addresses of vector globals (whole-value reads/writes go here).
    vector_roots: HashSet<u16>,
    /// Declared scalar type per scalar address (vector components `Float`).
    scalar_types: HashMap<u16, VmScalarType>,
    /// Field offsets used by [`Host::state`], when the progs declare them.
    state_fields: Option<(u16, u16, u16)>,
    rng: u64,
    /// Inline `Write*` temp-entity recogniser (gunshot muzzle flash).
    pub(crate) te: TeStream,
}

impl Host {
    /// Builds the host against the parsed `progs.dat`: every global word the
    /// program declares (initialized from its globals lump) becomes host
    /// state, so `put`/`global` can reach any name (`trace_*`, `v_forward`,
    /// ...).
    pub fn with_api(program: &Program, api: Option<&'static EngineApi>) -> anyhow::Result<Self> {
        // The engine hard-depends on these; foreign progs that lack them must
        // not run.
        for name in ["self", "other", "world", "time"] {
            program
                .global_defs
                .iter()
                .find(|def| def.name == QcString::new(name))
                .ok_or_else(|| anyhow::format_err!("progs.dat has no global `{name}`"))?;
        }
        for i in 1..=16usize {
            let name = format!("parm{i}");
            program
                .global_defs
                .iter()
                .find(|def| def.name == QcString::new(name.as_str()))
                .ok_or_else(|| anyhow::format_err!("progs.dat has no global `{name}`"))?;
        }

        let mut host = Self::build(
            &program.global_defs,
            &program.field_defs,
            &program.globals,
            program.width,
            program.strings.clone(),
            api,
        )?;
        // Engine-set values, independent of the progs initial contents.
        host.reset_engine_globals();
        Ok(host)
    }

    /// Constructs the storage from the progs' defs. `initial` holds the raw
    /// global words from the `progs.dat` lump.
    fn build(
        global_defs: &[FieldDef],
        field_defs: &[FieldDef],
        initial: &[u32],
        width: usize,
        strings: Arc<[u8]>,
        api: Option<&'static EngineApi>,
    ) -> anyhow::Result<Self> {
        let mut global_names = HashMap::new();
        let mut vector_roots = HashSet::new();
        let mut scalar_types = HashMap::new();
        let mut top_word = 0usize;

        // QuakeC also lists function locals here. Skipping those offsets
        // (everything past `end_sys_globals`) hides the arguments the
        // interpreter writes into its own call frames.
        let system_end = global_defs
            .iter()
            .find(|d| d.name == QcString::new("end_sys_globals"))
            .map(|d| d.offset);
        for def in global_defs {
            let name = def
                .name
                .to_string_lossy()
                .map(|c| c.into_owned())
                .unwrap_or_default();
            if name.is_empty() {
                continue;
            }
            if system_end.is_some_and(|end| def.offset >= end)
                && !matches!(
                    name.as_str(),
                    "skill" | "intermission_running" | "nextmap" | "changemap"
                )
            {
                continue;
            }
            // Vector defs cover three words; Void/unknown defs are untyped
            // words and behave as floats.
            let scalar = match def.type_ {
                VmType::Vector => VmScalarType::Float,
                VmType::Scalar(scalar) => match scalar {
                    VmScalarType::Void => VmScalarType::Float,
                    scalar => scalar,
                },
            };
            global_names.entry(name).or_insert(def.offset);
            let span = if def.type_ == VmType::Vector { 3 } else { 1 };
            if def.type_ == VmType::Vector {
                vector_roots.insert(def.offset);
            }
            for i in 0..span {
                let addr = def.offset + i as u16;
                scalar_types.entry(addr).or_insert(scalar);
                top_word = top_word.max(addr as usize + 1);
            }
        }

        let mut fields = HashMap::new();
        for def in field_defs {
            let name = def
                .name
                .to_string_lossy()
                .map(|c| c.into_owned())
                .unwrap_or_default();
            if !name.is_empty() {
                fields.entry(name).or_insert(def.offset);
            }
        }
        let state_fields = ["nextthink", "frame", "think"]
            .into_iter()
            .all(|n| fields.contains_key(n))
            .then(|| (fields["nextthink"], fields["frame"], fields["think"]));

        // Raw global words: the program's initialized lump, extended with
        // zero words for any address the defs name beyond it.
        let mut globals = initial.to_vec();
        globals.resize(globals.len().max(top_word), 0);

        // Slot 0 = world, slot 1 = player; they hold the first incarnations.
        let incarnations = vec![Some(next_generation()), Some(next_generation())];

        let mut host = Self {
            map: None,
            models: vec![String::new()],
            sounds: Vec::new(),
            effects: Vec::new(),
            message: String::new(),
            message_until: 0.0,
            changelevel: String::new(),
            time: 0.0,
            skill: 0.0,
            styles: HashMap::new(),
            fields,
            globals,
            global_names,
            vector_roots,
            scalar_types,
            edicts: Fields::new(api, width, field_defs)?,
            words: Pool::new(field_defs, width, strings),
            incarnations,
            state_fields,
            rng: 0x9E3779B97F4A7C15,
            te: TeStream::default(),
        };
        // World (0) and player (1) hold the first incarnations.
        host.edicts.allocate(0);
        host.edicts.allocate(1);
        Ok(host)
    }

    /// Sets the engine-owned globals to their initial single-player values.
    fn reset_engine_globals(&mut self) {
        let put = |host: &mut Host, name: &str, value: Value| {
            if let Some(&root) = host.global_names.get(name) {
                host.set_global_at(root, value);
            }
        };
        put(self, "self", Value::Entity(NonZeroU64::new(1)));
        put(self, "other", Value::Entity(None));
        put(self, "world", Value::Entity(None));
        put(self, "time", Value::Float(0.0));
        for i in 1..=16usize {
            put(self, &format!("parm{i}"), Value::Float(0.0));
        }
    }

    /// Float value of a host-owned global by def name (e.g. `parm2`).
    pub(super) fn float_global(&self, name: &str) -> anyhow::Result<f32> {
        let root = self
            .global_names
            .get(name)
            .copied()
            .ok_or_else(|| anyhow::format_err!("`{name}` is not a host global"))?;
        match self.global_value(root) {
            Value::Float(f) => Ok(f),
            value => anyhow::bail!("`{name}` is not a float: {value:?}"),
        }
    }

    // -- entity field API (engine-facing) ------------------------------------

    /// Float field `key` of entity `id` (0 for world), zero when missing.
    pub(super) fn f(&self, id: usize, key: &str) -> f32 {
        match self.val(id, key) {
            Value::Float(x) => x,
            _ => 0.0,
        }
    }

    /// Vector field `key` of entity `id`, zero when missing. Vector fields
    /// occupy three consecutive field offsets starting at `fields[key]`.
    pub(super) fn v(&self, id: usize, key: &str) -> Vec3 {
        let Some(&base) = self.fields.get(key) else {
            return Vec3::ZERO;
        };
        let comp = |i: usize| match self.read_word(id, base as usize + i) {
            Value::Float(x) => x,
            _ => 0.0,
        };
        Vec3::new(comp(0), comp(1), comp(2))
    }

    /// String field `key` of entity `id`, empty when missing.
    pub(super) fn s(&self, id: usize, key: &str) -> String {
        match self.val(id, key) {
            Value::String(q) => q
                .to_string_lossy()
                .map(|c| c.into_owned())
                .unwrap_or_default(),
            _ => String::new(),
        }
    }

    /// Entity field `key` of entity `id` as an engine id (world = 0).
    pub(super) fn ent(&self, id: usize, key: &str) -> usize {
        match self.val(id, key) {
            Value::Entity(e) => e.map(|h| h.get() as usize).unwrap_or(0),
            _ => 0,
        }
    }

    /// Unset fields have their declared type's zero value.
    pub(super) fn val(&self, id: usize, key: &str) -> Value {
        let Some(&base) = self.fields.get(key) else {
            return Value::Void;
        };
        self.read_word(id, base as usize)
    }

    /// Stores `value` in field `key` of entity `id` (no-op for removed
    /// entities and unknown fields).
    pub(super) fn set(&mut self, id: usize, key: &str, value: Value) {
        let Some(&base) = self.fields.get(key) else {
            debug_assert!(false, "unknown entity field `{key}`");
            return;
        };
        self.store_word(id, base, value);
    }

    // -- resource API (engine/builtin-facing) --------------------------------

    /// Registers a precached model; returns its model index (models[0] is empty).
    pub(super) fn push_model(&mut self, model: &str) -> anyhow::Result<usize> {
        self.models.push(model.to_owned());
        Ok(self.models.len() - 1)
    }

    /// Records a sound (precache or per-frame sound effect).
    pub(super) fn push_sound(&mut self, sound: Sound) -> anyhow::Result<()> {
        self.sounds.push(sound);
        Ok(())
    }

    /// Records an effect for the client frame.
    pub(super) fn push_effect(&mut self, effect: Effect) -> anyhow::Result<()> {
        self.effects.push(effect);
        Ok(())
    }

    /// Sets the centerprint message shown to the player.
    pub(super) fn set_message(&mut self, message: String) -> anyhow::Result<()> {
        self.message = message;
        self.message_until = self.time + 2.0;
        Ok(())
    }

    /// Requests a level change, picked up by the simulation after the frame.
    pub(super) fn change_map(&mut self, map: String) -> anyhow::Result<()> {
        self.changelevel = map;
        Ok(())
    }

    /// Sets a light style (style number -> style string).
    pub(super) fn set_style(&mut self, index: usize, style: String) -> anyhow::Result<()> {
        self.styles.insert(index, style);
        Ok(())
    }

    /// The current skill (1-3; 0 for "No skill" mode).
    pub(super) fn skill(&self) -> f32 {
        self.skill
    }

    // -- entity lifecycle ----------------------------------------------------

    /// Allocates an entity and returns its engine id (handle value). Errors
    /// past 65535 live slots: OP_ADDRESS stores the slot in 16 bits.
    pub(super) fn spawn(&mut self) -> anyhow::Result<usize> {
        // The world at 0 is permanent; start the search at the player slot.
        let slot = match (1..self.incarnations.len()).find(|&s| self.incarnations[s].is_none()) {
            Some(slot) => slot,
            None => {
                self.incarnations.push(None);
                self.incarnations.len() - 1
            }
        };
        anyhow::ensure!(slot <= 65535, "too many live edicts (slot {slot} > 65535)");
        self.allocate(slot);
        Ok(slot)
    }

    /// Frees an entity (the world is never freed). Unknown ids are ignored.
    pub(super) fn remove(&mut self, id: usize) {
        if id == 0 || id >= self.incarnations.len() {
            return;
        }
        self.edicts.remove(id);
        self.incarnations[id] = None;
    }

    /// Incarnation of the edict allocated in slot `id` (`None` when the slot
    /// is free or unknown). Strictly increases across removal and reuse, so a
    /// stale engine id can be detected by comparing incarnations.
    pub(super) fn incarnation(&self, id: usize) -> Option<u64> {
        self.incarnations.get(id).copied().flatten()
    }

    /// String field `key` of entity `id`, resolved through the pool;
    /// `""` for a free slot or missing field.
    pub(super) fn string_field(&self, id: usize, key: &str) -> &str {
        let Some(&base) = self.fields.get(key) else {
            return "";
        };
        self.words.string(self.edicts.read(id, base as usize))
    }

    pub(super) fn classname(&self, id: usize) -> &str {
        self.string_field(id, "classname")
    }

    /// Resolves a `(slot, generation)` handle to the storage slot of the live
    /// incarnation it names; `None` for a freed or reused slot.
    pub(super) fn resolve_edict(&self, slot: u32, generation: u64) -> Option<usize> {
        let slot = slot as usize;
        (self.incarnations.get(slot).copied().flatten() == Some(generation)).then_some(slot)
    }

    /// Allocates a fresh edict in `slot` and stamps the next generation.
    fn allocate(&mut self, slot: usize) {
        self.edicts.allocate(slot);
        self.incarnations[slot] = Some(next_generation());
    }

    /// Whether `id` refers to a live entity (world 0 is always alive).
    pub(super) fn alive(&self, id: usize) -> bool {
        matches!(self.incarnations.get(id), Some(Some(_)))
    }

    /// Total entity slots including the world (id 0). Iterate `1..host.len()`
    /// to visit every non-world entity.
    pub(super) fn len(&self) -> usize {
        self.incarnations.len()
    }

    // -- globals (engine-facing) ---------------------------------------------

    /// Value of a progs global by name (`Value::Void` when the progs has none).
    pub(super) fn global(&self, key: &str) -> Value {
        self.global_names
            .get(key)
            .map(|&root| self.global_value(root))
            .unwrap_or(Value::Void)
    }

    /// Writes a progs global by name (whole vectors span the three addresses).
    /// Unknown names are logged and ignored.
    pub(super) fn put(&mut self, key: &str, value: Value) {
        match self.global_names.get(key) {
            Some(&root) => self.set_global_at(root, value),
            None => log::warn!("put: no progs global `{key}`"),
        }
    }

    // -- VM entry points -----------------------------------------------------

    /// Dispatches builtin `number` with `argc` args read from the raw globals.
    pub(super) fn builtin(&mut self, number: u32, argc: usize) -> anyhow::Result<Value> {
        let args = BuiltinArgs::new(&self.globals[4..], argc)?;
        match number {
            6 => anyhow::bail!("break"),
            7 => {
                // 32-bit LCG output: deterministic per run, no dependencies.
                self.rng = self
                    .rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let bits = (self.rng >> 33) as u32;
                Ok(Value::Float((bits >> 8) as f32 / (1u32 << 24) as f32))
            }
            9 => Ok(Value::Vector(args.vector(0)?.normalize_or_zero())),
            10 => anyhow::bail!("Host_Error: {}", string_arg(self, &args, 0)),
            11 => anyhow::bail!("Object_Error: {}", string_arg(self, &args, 0)),
            12 => Ok(Value::Float(args.vector(0)?.length())),
            13 => {
                let v = args.vector(0)?;
                let yaw = v.y.atan2(v.x) * 180.0 / PI;
                Ok(Value::Float(if yaw < 0.0 { yaw + 360.0 } else { yaw }))
            }
            14 => Ok(Value::Entity(handle(self.spawn()?))),
            15 => {
                let slot = self.slot(args.entity(0)?)?;
                if slot == 0 {
                    anyhow::bail!("remove(world)");
                }
                self.remove(slot);
                Ok(Value::Void)
            }
            23 => {
                log::info!("[qc bprint] {}", string_arg(self, &args, 0));
                Ok(Value::Void)
            }
            24 => {
                log::info!(
                    "[qc sprint -> ent {}] {}",
                    args.entity(0)?.map(|e| e.get()).unwrap_or(0),
                    string_arg(self, &args, 1)
                );
                Ok(Value::Void)
            }
            25 => {
                log::debug!("[qc dprint] {}", string_arg(self, &args, 0));
                Ok(Value::Void)
            }
            31 => {
                log::debug!("[qc eprint] {}", string_arg(self, &args, 0));
                Ok(Value::Void)
            }
            26 => Ok(Value::String(QcString::new(&format_float(args.float(0)?)))),
            27 => {
                let v = args.vector(0)?;
                Ok(Value::String(QcString::new(&format!(
                    "'{} {} {}'",
                    format_float(v.x),
                    format_float(v.y),
                    format_float(v.z)
                ))))
            }
            36 => Ok(Value::Float(args.float(0)?.floor() + 0.5)),
            37 => Ok(Value::Float(args.float(0)?.floor())),
            38 => Ok(Value::Float(args.float(0)?.ceil())),
            43 => Ok(Value::Float(args.float(0)?.abs())),
            47 => {
                let start = self.slot(args.entity(0)?)?;
                let next =
                    (start + 1..self.incarnations.len()).find(|&s| self.incarnations[s].is_some());
                Ok(Value::Entity(next.map(handle).unwrap_or_default()))
            }
            81 => Ok(Value::Float(parse_float(
                string_arg(self, &args, 0).as_bytes(),
            ))),
            // Everything else lives in builtins.rs (precache, traceline, sound, ...).
            n => super::builtins::call(self, n, args),
        }
    }

    /// Vanilla OP_STATE: self.nextthink = time + 0.1; self.frame = frame;
    /// self.think = think_fn.
    pub(super) fn state(&mut self, frame: f32, think_fn: Value) -> anyhow::Result<()> {
        let Some((nextthink, frame_f, think)) = self.state_fields else {
            anyhow::bail!("OP_STATE: progs has no nextthink/frame/think fields");
        };
        let self_addr = self
            .global_names
            .get("self")
            .copied()
            .ok_or_else(|| anyhow::format_err!("OP_STATE: no `self` global"))?;
        let slot = match self.global_value(self_addr) {
            Value::Entity(Some(h)) => h.get() as usize,
            _ => anyhow::bail!("OP_STATE: `self` is not an entity"),
        };
        let time_addr = self
            .global_names
            .get("time")
            .copied()
            .ok_or_else(|| anyhow::format_err!("OP_STATE: no `time` global"))?;
        let time = match self.global_value(time_addr) {
            Value::Float(t) => t,
            _ => 0.0,
        };
        anyhow::ensure!(self.alive(slot), "OP_STATE: self is not alive");
        self.store_word(slot, nextthink, Value::Float(time + 0.1));
        self.store_word(slot, frame_f, Value::Float(frame));
        self.store_word(slot, think, think_fn);
        Ok(())
    }

    // -- internals -----------------------------------------------------------

    /// Decodes the word at `index` of slot `id`; `Value::Void` for a free slot
    /// or an out-of-range index.
    fn read_word(&self, slot: usize, index: usize) -> Value {
        if !self.alive(slot) {
            return Value::Void;
        }
        self.words.decode(index, self.edicts.read(slot, index))
    }

    /// Stores `value` at word `base` of slot `slot`; vectors spread over three
    /// scalar words. Words past the declared width are dropped, free slots
    /// ignore writes.
    fn store_word(&mut self, slot: usize, base: u16, value: Value) {
        match value {
            Value::Vector(v) => {
                for (i, c) in v.to_array().into_iter().enumerate() {
                    let w = self.words.encode(Value::Float(c));
                    self.edicts.write(slot, base as usize + i, w);
                }
            }
            value => {
                let w = self.words.encode(value);
                self.edicts.write(slot, base as usize, w);
            }
        }
    }

    /// Resolves an entity handle to a storage slot; the world (`None`) is slot
    /// 0, live entities keep their slot, anything else is an error.
    fn slot(&self, ent: EntityRef) -> anyhow::Result<usize> {
        match ent {
            None => Ok(0),
            Some(h) => {
                let slot = h.get() as usize;
                if slot < self.incarnations.len() && self.incarnations[slot].is_some() {
                    Ok(slot)
                } else {
                    Err(anyhow::format_err!("invalid or removed entity"))
                }
            }
        }
    }

    /// Decodes a raw global word according to the declared scalar type.
    fn decode_global_word(&self, raw: u32, ty: VmScalarType) -> Value {
        match ty {
            VmScalarType::Entity => Value::Entity(NonZeroU64::new(raw as u64)),
            VmScalarType::String => Value::String(self.words.string_value(raw)),
            VmScalarType::Function => Value::Function(FunctionIndex(raw as i32)),
            VmScalarType::FieldRef => Value::Field(FieldRef { offset: raw as u16 }),
            // Float and untyped Void words hold IEEE bits.
            _ => Value::Float(f32::from_bits(raw)),
        }
    }

    /// Encodes a scalar `value` into a raw global word. Strings intern through
    /// the pool; anything else keeps its bits.
    fn encode_global_word(&mut self, value: Value) -> anyhow::Result<u32> {
        Ok(match value {
            Value::Float(f) => f.to_bits(),
            Value::Entity(e) => e.map(|h| h.get() as u32).unwrap_or(0),
            Value::String(s) => self.words.encode(Value::String(s)).0,
            Value::Function(i) => i.0 as u32,
            Value::Field(f) => f.offset as u32,
            Value::Void => 0,
            Value::Vector(_) => anyhow::bail!("vector value in a scalar global word"),
        })
    }

    /// Value of the (scalar or whole vector) global rooted at `addr`.
    fn global_value(&self, addr: u16) -> Value {
        if self.vector_roots.contains(&addr) {
            let comp = |i: u16| {
                f32::from_bits(self.globals.get((addr + i) as usize).copied().unwrap_or(0))
            };
            Value::Vector(Vec3::new(comp(0), comp(1), comp(2)))
        } else {
            match self.scalar_types.get(&addr) {
                Some(&ty) => self
                    .decode_global_word(self.globals.get(addr as usize).copied().unwrap_or(0), ty),
                None => Value::Void,
            }
        }
    }

    /// Stores `value` in the global rooted at `addr`, keeping vectors whole.
    fn set_global_at(&mut self, addr: u16, value: Value) {
        match value {
            Value::Vector(v) if self.vector_roots.contains(&addr) => {
                for (i, c) in v.to_array().into_iter().enumerate() {
                    self.store_global_word(addr + i as u16, c.to_bits());
                }
            }
            value => match self.encode_global_word(value) {
                Ok(raw) => self.store_global_word(addr, raw),
                Err(e) => log::warn!("put: {e}"),
            },
        }
    }

    /// Raw write of one global word, growing the storage if needed.
    fn store_global_word(&mut self, addr: u16, raw: u32) {
        let index = addr as usize;
        if self.globals.len() <= index {
            self.globals.resize(index + 1, 0);
        }
        self.globals[index] = raw;
    }
}

#[cfg(test)]
pub(super) fn test_host() -> Host {
    let f = |name: &str, offset: u16, ty: VmType| FieldDef {
        type_: ty,
        offset,
        name: QcString::new(name),
    };
    let fields = vec![
        f("health", 0, VmType::Scalar(VmScalarType::Float)),
        f("origin", 1, VmType::Vector),
        f("classname", 4, VmType::Scalar(VmScalarType::String)),
        f("target", 5, VmType::Scalar(VmScalarType::Entity)),
        f("think", 6, VmType::Scalar(VmScalarType::Function)),
        f("nextthink", 7, VmType::Scalar(VmScalarType::Float)),
        f("frame", 8, VmType::Scalar(VmScalarType::Float)),
        f("stats", 9, VmType::Scalar(VmScalarType::Float)),
    ];
    let mut globals = vec![
        f("self", 0, VmType::Scalar(VmScalarType::Entity)),
        f("time", 1, VmType::Scalar(VmScalarType::Float)),
        f("skill", 2, VmType::Scalar(VmScalarType::Float)),
        f("trace_fraction", 3, VmType::Scalar(VmScalarType::Float)),
        f("trace_endpos", 4, VmType::Vector),
        f("trace_ent", 7, VmType::Scalar(VmScalarType::Entity)),
        f("changemap", 8, VmType::Scalar(VmScalarType::String)),
        f("v_forward", 9, VmType::Vector),
        f("frametime", 12, VmType::Scalar(VmScalarType::Float)),
        f("msg_entity", 13, VmType::Scalar(VmScalarType::Entity)),
        f("end_sys_globals", 14, VmType::Scalar(VmScalarType::Void)),
    ];
    // Room for interpreter call frames (args land at words 4+): 48 words.
    globals.push(f("", 47, VmType::Scalar(VmScalarType::Void)));
    let mut host =
        Host::build(&globals, &fields, &[0; 48], 10, Arc::from(vec![]), None).expect("build");
    host.reset_engine_globals();
    host
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incarnation_tracks_reuse() {
        let mut host = test_host();
        // World and player slots are allocated first, with distinct
        // process-wide generations (exact values depend on prior tests).
        let world_gen = host.incarnation(0).unwrap();
        assert_ne!(host.incarnation(1), Some(world_gen));
        assert_eq!(host.incarnation(2), None);
        assert!(host.resolve_edict(0, world_gen).is_some());

        let a = host.spawn().unwrap();
        let inc_a = host.incarnation(a).unwrap();
        host.set(a, "classname", Value::String(QcString::new("monster")));
        assert_eq!(host.classname(a), "monster");

        host.remove(a);
        assert_eq!(host.incarnation(a), None, "freed slot has no incarnation");
        assert_eq!(host.classname(a), "", "freed slot has no classname");

        // The lowest free slot is reused; its incarnation must not repeat.
        let b = host.spawn().unwrap();
        assert_eq!(b, a, "lowest free slot reused");
        assert!(
            host.incarnation(b).unwrap() > inc_a,
            "incarnation increases on reuse"
        );
        assert_eq!(
            host.classname(b),
            "",
            "reused slot starts with a fresh blob"
        );
    }

    #[test]
    fn stale_handles_rejected_on_reuse() {
        let mut host = test_host();
        let id = host.spawn().unwrap();
        let gen = host.incarnation(id).unwrap();
        assert_eq!(host.resolve_edict(id as u32, gen), Some(id));

        host.remove(id);
        assert_eq!(host.resolve_edict(id as u32, gen), None);

        // Slot is reused with a strictly larger generation: the old handle
        // stays stale, only the new one resolves.
        let again = host.spawn().unwrap();
        assert_eq!(again, id, "lowest free slot reused");
        let new_gen = host.incarnation(again).unwrap();
        assert!(new_gen > gen);
        assert_eq!(host.resolve_edict(id as u32, gen), None);
        assert_eq!(host.resolve_edict(id as u32, new_gen), Some(id));
    }

    #[test]
    fn generations_never_repeat_across_hosts() {
        let host_a = test_host();
        let mut host_b = test_host();
        // World-slot generations must differ across Host recreation, and the
        // counter keeps climbing for every later allocation.
        let a_world = host_a.incarnation(0).unwrap();
        let b_world = host_b.incarnation(0).unwrap();
        assert_ne!(a_world, b_world);
        let spawned = host_b.spawn().unwrap();
        assert!(host_b.incarnation(spawned).unwrap() > b_world);
    }

    #[test]
    fn entity_api_world_player_and_lifecycle() {
        let mut host = test_host();
        assert_eq!(host.len(), 2, "world + player slots");
        assert!(host.alive(0), "world always alive");
        assert!(host.alive(1), "player alive");
        assert!(!host.alive(2));

        // Player field writes and typed reads.
        host.set(1, "health", Value::Float(100.0));
        assert_eq!(host.f(1, "health"), 100.0);
        host.set(1, "origin", Value::Vector(Vec3::new(1.0, 2.0, 3.0)));
        assert_eq!(host.v(1, "origin"), Vec3::new(1.0, 2.0, 3.0));
        host.set(1, "classname", Value::String(QcString::new("player")));
        assert_eq!(host.s(1, "classname"), "player");
        host.set(1, "target", Value::Entity(NonZeroU64::new(7)));
        assert_eq!(host.ent(1, "target"), 7);
        host.set(1, "think", Value::Function(FunctionIndex(3)));
        assert!(matches!(host.val(1, "think"), Value::Function(i) if i == FunctionIndex(3)));

        // World reads are zero, writes land in world storage.
        assert_eq!(host.f(0, "health"), 0.0);
        host.set(0, "health", Value::Float(5.0));
        assert_eq!(host.f(0, "health"), 5.0);

        // Spawn takes the lowest free slot, then remove frees it.
        assert_eq!(host.spawn().unwrap(), 2);
        assert!(host.alive(2));
        assert_eq!(host.len(), 3);
        host.set(2, "health", Value::Float(50.0));
        assert_eq!(host.f(2, "health"), 50.0);
        host.remove(2);
        assert!(!host.alive(2));
        assert_eq!(host.f(2, "health"), 0.0);
        assert_eq!(host.spawn().unwrap(), 2, "slot reused");

        // World can't be removed, unknown ids are ignored.
        host.remove(0);
        assert!(host.alive(0));
        host.remove(99);
    }

    #[test]
    fn array_field_grows_beyond_declared_fields() {
        let mut host = test_host();
        host.set(1, "stats", Value::Float(10.0));
        assert_eq!(host.f(1, "stats"), 10.0);
        assert_eq!(host.f(0, "stats"), 0.0, "other entities untouched");
    }

    #[test]
    fn global_put_roundtrip_all_types() {
        let mut host = test_host();
        host.put("trace_fraction", Value::Float(0.5));
        assert_eq!(host.global("trace_fraction"), Value::Float(0.5));

        // Vector globals land whole and read back component-consistent.
        host.put("trace_endpos", Value::Vector(Vec3::new(10.0, 20.0, 30.0)));
        assert_eq!(
            host.global("trace_endpos"),
            Value::Vector(Vec3::new(10.0, 20.0, 30.0))
        );
        host.put("v_forward", Value::Vector(Vec3::new(1.0, 0.0, 0.0)));
        assert_eq!(
            host.global("v_forward"),
            Value::Vector(Vec3::new(1.0, 0.0, 0.0))
        );

        // String / entity globals that builtins write (msg_entity, v_*).
        host.put("changemap", Value::String(QcString::new("e1m2")));
        assert_eq!(
            host.global("changemap"),
            Value::String(QcString::new("e1m2"))
        );
        host.put("trace_ent", Value::Entity(NonZeroU64::new(1)));
        assert_eq!(host.global("trace_ent"), Value::Entity(NonZeroU64::new(1)));
        host.put("msg_entity", Value::Entity(None));
        assert_eq!(host.global("msg_entity"), Value::Entity(None));

        // float_global used by the runtime on connect.
        host.put("frametime", Value::Float(0.1));
        assert_eq!(host.float_global("frametime").unwrap(), 0.1);
        assert!(host.float_global("nope").is_err());

        // Engine globals got engine defaults, not progs lump values.
        assert_eq!(host.global("self"), Value::Entity(NonZeroU64::new(1)));
        host.put("time", Value::Float(42.0));
        assert_eq!(host.global("time"), Value::Float(42.0));
        host.put("skill", Value::Float(2.0));
        assert_eq!(host.float_global("skill").unwrap(), 2.0);

        // Unknown name is a logged no-op, not a panic.
        host.put("definitely_not_a_global", Value::Float(1.0));
    }

    #[test]
    fn state_sets_think_frame_nextthink_on_self() {
        let mut host = test_host();
        host.put("time", Value::Float(10.0));
        // self is the player (id 1) after reset_engine_globals.
        host.state(3.0, Value::Function(FunctionIndex(7)))
            .expect("state");
        assert_eq!(host.f(1, "frame"), 3.0);
        assert!(matches!(host.val(1, "think"), Value::Function(i) if i == FunctionIndex(7)));
        assert!((host.f(1, "nextthink") - 10.1f32).abs() < 1e-6f32);
    }

    #[test]
    fn builtin_dispatch_math_and_strings() {
        let mut host = test_host();
        host.globals[4] = 2.5f32.to_bits(); // parm slot: first arg word
        assert_eq!(host.builtin(43, 1).unwrap(), Value::Float(2.5)); // fabs
        assert_eq!(host.builtin(37, 1).unwrap(), Value::Float(2.0)); // floor

        // ftos drops the trailing ".0".
        host.globals[4] = 8.0f32.to_bits();
        assert_eq!(
            host.builtin(26, 1).unwrap(),
            Value::String(QcString::new("8"))
        );

        // random lands in [0,1) and advances deterministically.
        let Value::Float(r) = host.builtin(7, 0).unwrap() else {
            panic!("random returns a float");
        };
        assert!((0.0..1.0).contains(&r));

        // break errors out.
        assert!(host.builtin(6, 0).is_err());

        // vectoyaw +90 for +y.
        host.globals[4] = 0.0f32.to_bits();
        host.globals[5] = 1.0f32.to_bits();
        host.globals[6] = 0.0f32.to_bits();
        assert_eq!(host.builtin(13, 1).unwrap(), Value::Float(90.0));
    }

    /// Opt-in: needs a real id1 directory (e.g. Quake 1.06) in `QUAKE_ID1`.
    /// Loads the original progs, registers every global, runs `SetNewParms`
    /// against host storage, and exercises the trace-vector API.
    #[test]
    fn real_progs_host_globals_and_trace() {
        let Ok(id1) = std::env::var("QUAKE_ID1") else {
            eprintln!("skipping: QUAKE_ID1 not set");
            return;
        };
        let vfs = quake_common::Vfs::open(std::path::Path::new(&id1)).expect("id1");
        let progs = vfs.read("progs.dat").expect("progs.dat in id1");
        let program = Program::parse(&progs).expect("parse real progs.dat");
        let mut host = Host::with_api(&program, None).expect("host");

        // Classic fields resolve by name.
        for name in [
            "health",
            "origin",
            "velocity",
            "modelindex",
            "weaponmodel",
            "ammo_shells",
        ] {
            assert!(host.fields.contains_key(name), "field `{name}`");
        }
        assert!(host.state_fields.is_some(), "OP_STATE fields declared");

        // Engine trace writes are what QC reads.
        host.put("trace_endpos", Value::Vector(Vec3::new(1.5, 2.5, 3.5)));
        host.put("trace_fraction", Value::Float(0.25));
        host.put("trace_ent", Value::Entity(NonZeroU64::new(1)));
        assert_eq!(
            host.global("trace_endpos"),
            Value::Vector(Vec3::new(1.5, 2.5, 3.5))
        );
        assert_eq!(host.global("trace_fraction"), Value::Float(0.25));

        // A real QC run writes parms through host storage.
        let index = program.index("SetNewParms").expect("SetNewParms");
        program.run(&mut host, index).expect("SetNewParms");
        assert_eq!(host.float_global("parm2").unwrap(), 100.0, "health");
        assert_eq!(host.float_global("parm4").unwrap(), 25.0, "shells");

        // Entity API works against the real progs field layout.
        let spawned = host.spawn().unwrap();
        assert!(spawned > 1);
        assert!(host.alive(spawned));
        host.set(spawned, "classname", Value::String(QcString::new("test")));
        assert_eq!(host.s(spawned, "classname"), "test");
        host.remove(spawned);
        assert!(!host.alive(spawned));
    }

    #[test]
    fn netquake_impact_follows_unrelated_messages() {
        let mut te = TeStream::default();
        te.byte(23);
        te.byte(5); // lightning is not a point burst
        assert!(te.coord(100.).is_none());
        for (tag, kind) in [(2, 4), (0, 3), (3, 0)] {
            te.byte(23);
            te.byte(tag);
            assert!(te.coord(10.).is_none());
            assert!(te.coord(-20.).is_none());
            let effect = te.coord(30.).unwrap();
            assert_eq!(effect.origin, [10., -20., 30.]);
            assert_eq!(effect.kind, kind);
            assert!(effect.count > 1);
        }
    }
}
