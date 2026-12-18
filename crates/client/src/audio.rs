//! Quake sound: original PAK WAVs (via the host VFS) played through the
//! engine's spatial-audio pipeline.
//!
//! [`Audio::update`] receives the server's per-tick [`PlayerState::sounds`] and
//! drives the SDK audio API:
//! - channels 0-4 (AUTO/WEAPON/VOICE/ITEM/BODY) are one-shot 3D events;
//! - channels 5-6 (AMBIENT/STATIC) are loops: started via `start_attached`,
//!   replaced when re-listed with a different sound, stopped when re-listed
//!   with `volume <= 0`, and stopped wholesale by [`Audio::clear`] on scene
//!   exit. Quake sends loop slots once and they run until the level ends, so
//!   absence from a frame carries no signal.
//!
//! The WAVs live in `sound/…` inside the PAK, which the default game-audio
//! backend cannot resolve, so the module registers a gamelib audio *provider*
//! (the engine's pluggable backend) on the first update. It decodes the
//! 8/16-bit PCM WAVs into its own mix bus and renders that bus into the
//! engine's SDL output on the audio thread: distance attenuation, equal-power
//! stereo panning from the engine's listener pose, Quake channel-slot
//! replacement for overlapping one-shots.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{Arc, LazyLock, Mutex};

use deerpunk_engine_sdk::ffi::audio_provider::{
    AudioProvider, AudioProviderAttached, AudioProviderInit, AudioProviderListener,
    AudioProviderParam,
};
use deerpunk_engine_sdk::EngineApi;
use quake_common::game::{PlayerState, Sound};
use quake_common::Vfs;

mod wav;

/// Quake channel numbers (channels.h); 5/6 are the looping slots.
const CHAN_AMBIENT: i32 = 5;
const CHAN_STATIC: i32 = 6;

/// Max simultaneous one-shots; beyond that the oldest is dropped (Quake's
/// mixer is just as finite).
const MAX_ONESHOTS: usize = 32;

fn is_loop(sound: &Sound) -> bool {
    sound.channel == CHAN_AMBIENT || sound.channel == CHAN_STATIC
}

/// Full PAK path for a QC sound string (`ambience/water1.wav` → `sound/…`).
fn pak_path(name: &str) -> String {
    let n = name.trim().trim_start_matches('/');
    if n.starts_with("sound/") {
        n.to_owned()
    } else {
        format!("sound/{n}")
    }
}

// ---------------------------------------------------------------------------
// Decoded audio + the mix bus (shared with the engine's audio thread).
// ---------------------------------------------------------------------------

/// Interleaved PCM, ready to mix: mono is 1 sample per frame, stereo 2.
#[derive(Clone)]
struct Sample {
    rate: u32,
    channels: usize,
    data: Vec<f32>,
}

impl Sample {
    fn frames(&self) -> usize {
        self.data.len() / self.channels
    }
}

/// One playing voice. `pos` is a fractional source-frame cursor (linear
/// resampling when the WAV rate differs from the output rate).
struct Active {
    sample: Arc<Sample>,
    pos: f64,
    volume: f32,
    /// 0 = no distance attenuation (Quake `ATTN_NONE`).
    attenuation: f32,
    origin: [f32; 3],
    looping: bool,
}

/// One-shot with its Quake channel slot; starting into a busy slot replaces it.
struct OneShot {
    active: Active,
    owner: (i64, i64), // (entity, channel); (-1, -1) = unowned (2D)
}

struct Shared {
    /// Output rate the mix bus is pulled at (from `AudioProviderInit`).
    sample_rate: u32,
    /// Decoded WAVs, keyed by full PAK path. Filled on the client tick thread
    /// from the caller's `Vfs` before any play call fires, so the audio-thread
    /// mix only ever touches cache hits.
    cache: HashMap<String, Arc<Sample>>,
    /// Paths that failed to load or decode: log once, don't retry-spin.
    warned: HashSet<String>,
    listener: AudioProviderListener,
    master: f32,
    /// Looping voices keyed by the engine's attached-sound key (sound_id).
    loops: HashMap<u64, Active>,
    one_shots: Vec<OneShot>,
}

impl Shared {
    fn new() -> Self {
        Self {
            sample_rate: 44100,
            cache: HashMap::new(),
            warned: HashSet::new(),
            listener: AudioProviderListener {
                position: [0.0; 3],
                forward: [0.0, 1.0, 0.0],
                up: [0.0, 0.0, 1.0],
            },
            master: 1.0,
            loops: HashMap::new(),
            one_shots: Vec::new(),
        }
    }

    fn note_missing(&mut self, name: &str) {
        if self.warned.insert(name.to_owned()) {
            log::debug!("[quake-cl] sound '{name}' not loaded");
        }
    }
}

/// Adds one voice's PCM into `out` (the engine zeroes the block and any other
/// backend renders before us, so we write additive). `listener`/`master`/
/// `sample_rate` are the per-tick mix state, passed in so the mix never
/// borrows the shared state twice. Returns `false` once a one-shot has
/// consumed the whole sample.
fn mix_one(
    a: &mut Active,
    sample: &Sample,
    listener: AudioProviderListener,
    master: f32,
    sample_rate: u32,
    out: &mut [[f32; 2]],
) -> bool {
    let dx = a.origin[0] - listener.position[0];
    let dy = a.origin[1] - listener.position[1];
    let dz = a.origin[2] - listener.position[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.001);

    // Inverse-distance falloff (same reference distance as the engine's
    // default backend); attacking sounds scale distance by attenuation.
    let attenu = if a.attenuation <= 0.0 {
        1.0
    } else {
        (6.0 / (6.0 + dist * a.attenuation)).clamp(0.05, 1.0)
    };
    let gain = (a.volume * master * attenu).min(1.0);
    if gain <= 0.0 {
        return true;
    }

    // Equal-power pan from the listener side component (right = fwd × up,
    // the same camera basis the engine's own backend pans with).
    let (fx, fy, fz) = norm3(listener.forward);
    let (ux, uy, uz) = norm3(listener.up);
    let (rx, ry, rz) = (fy * uz - fz * uy, fz * ux - fx * uz, fx * uy - fy * ux);
    let rl = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-4);
    let side = ((dx * rx + dy * ry + dz * rz) / (dist * rl)).clamp(-1.0, 1.0);
    let ang = (side + 1.0) * 0.5 * std::f32::consts::FRAC_PI_2;
    let (lg, rg) = (ang.cos(), ang.sin());

    let step = sample.rate as f64 / (sample_rate.max(1) as f64);
    let frames = sample.frames();
    let data = &sample.data;
    let ch = sample.channels;
    for f in out.iter_mut() {
        let i = a.pos.floor() as usize;
        if i >= frames {
            // Loop wrapped past the end between two blocks.
            if a.looping {
                a.pos %= frames as f64;
                continue;
            }
            return false;
        }
        let ni = if i + 1 >= frames { 0 } else { i + 1 };
        let frac = (a.pos - a.pos.floor()) as f32;
        if ch == 1 {
            let s = data[i] + (data[ni] - data[i]) * frac;
            f[0] += s * lg * gain;
            f[1] += s * rg * gain;
        } else {
            let s0l = data[i * 2];
            let s0r = data[i * 2 + 1];
            f[0] += (s0l + (data[ni * 2] - s0l) * frac) * lg * gain;
            f[1] += (s0r + (data[ni * 2 + 1] - s0r) * frac) * rg * gain;
        }
        a.pos += step;
        if a.pos >= frames as f64 {
            if a.looping {
                a.pos -= frames as f64;
            } else {
                return false;
            }
        }
    }
    true
}

fn norm3(v: [f32; 3]) -> (f32, f32, f32) {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    (v[0] / len, v[1] / len, v[2] / len)
}

/// The single provider state, pinned (static storage) so its address is
/// stable for the engine's vtable `ctx`.
static SHARED: LazyLock<Mutex<Shared>> = LazyLock::new(|| Mutex::new(Shared::new()));

fn shared_mutex() -> &'static Mutex<Shared> {
    &SHARED
}

fn state(ctx: *mut c_void) -> &'static Mutex<Shared> {
    // ctx is the pinned `shared_mutex()` address, set in `provider_vtable`.
    unsafe { &*(ctx as *const Mutex<Shared>) }
}

fn unlock<'a>(m: &'a Mutex<Shared>) -> std::sync::MutexGuard<'a, Shared> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

// ---------------------------------------------------------------------------
// Provider vtable: the engine hands every sound event and the mix duty here.
// ---------------------------------------------------------------------------

fn provider_vtable() -> AudioProvider {
    let ctx = shared_mutex() as *const Mutex<Shared> as *mut c_void;
    AudioProvider {
        ctx,
        init: provider_init,
        update: provider_update,
        play_2d: provider_play_2d,
        play_3d: provider_play_3d,
        start_attached: provider_start_attached,
        stop_attached: provider_stop_attached,
        stop_instance: provider_stop_instance,
        set_world_scene: None,
        mix: Some(provider_mix),
        list_events: None,
        shutdown: provider_shutdown,
    }
}

fn event_str(ptr: *const u8, len: usize) -> String {
    if ptr.is_null() || len == 0 {
        return String::new();
    }
    unsafe { String::from_utf8_lossy(std::slice::from_raw_parts(ptr, len)).into_owned() }
}

fn param_slice<'a>(ptr: *const AudioProviderParam, len: usize) -> &'a [AudioProviderParam] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

fn origin3(ptr: *const f32) -> [f32; 3] {
    if ptr.is_null() {
        [0.0; 3]
    } else {
        unsafe { [*ptr, *ptr.add(1), *ptr.add(2)] }
    }
}

extern "C" fn provider_init(_ctx: *mut c_void, init: *const AudioProviderInit) -> u8 {
    let Some(init) = (unsafe { init.as_ref() }) else {
        return 0;
    };
    unlock(state(_ctx)).sample_rate = init.sample_rate;
    1
}

extern "C" fn provider_update(
    ctx: *mut c_void,
    listener: *const AudioProviderListener,
    attached: *const AudioProviderAttached,
    attached_len: usize,
    volume: f32,
) {
    let mut s = unlock(state(ctx));
    if let Some(l) = unsafe { listener.as_ref() } {
        s.listener = *l;
    }
    s.master = volume;
    if !attached.is_null() && attached_len > 0 {
        for a in unsafe { std::slice::from_raw_parts(attached, attached_len) } {
            if let Some(voice) = s.loops.get_mut(&a.key) {
                voice.origin = a.origin;
            }
        }
    }
}

extern "C" fn provider_play_2d(
    ctx: *mut c_void,
    event: *const u8,
    event_len: usize,
    volume: f32,
    _params: *const AudioProviderParam,
    _params_len: usize,
    _instance_id: u32,
) {
    let mut s = unlock(state(ctx));
    let name = event_str(event, event_len);
    let Some(sample) = s.cache.get(&name).cloned() else {
        s.note_missing(&name);
        return;
    };
    if s.one_shots.len() >= MAX_ONESHOTS {
        s.one_shots.remove(0);
    }
    s.one_shots.push(OneShot {
        active: Active {
            sample,
            pos: 0.0,
            volume,
            attenuation: 0.0,
            origin: [0.0; 3],
            looping: false,
        },
        owner: (-1, -1),
    });
}

extern "C" fn provider_play_3d(
    ctx: *mut c_void,
    event: *const u8,
    event_len: usize,
    origin: *const f32,
    volume: f32,
    params: *const AudioProviderParam,
    params_len: usize,
) {
    let mut s = unlock(state(ctx));
    let name = event_str(event, event_len);
    let Some(sample) = s.cache.get(&name).cloned() else {
        s.note_missing(&name);
        return;
    };
    let (mut attenuation, mut entity, mut channel) = (0.0f32, -1i64, -1i64);
    for p in param_slice(params, params_len) {
        let pname = event_str(p.name, p.name_len);
        match pname.as_str() {
            "attenuation" => attenuation = p.value,
            "entity" => entity = p.value as i64,
            "channel" => channel = p.value as i64,
            _ => {}
        }
    }
    // Quake channel slots: a new sound on a busy (entity, channel) restarts it.
    let owner = (entity, channel);
    let restart = s
        .one_shots
        .iter()
        .position(|o| owner != (-1, -1) && o.owner == owner);
    let active = Active {
        sample,
        pos: 0.0,
        volume,
        attenuation,
        origin: origin3(origin),
        looping: false,
    };
    match restart {
        Some(i) => s.one_shots[i].active = active,
        None => {
            if s.one_shots.len() >= MAX_ONESHOTS {
                s.one_shots.remove(0);
            }
            s.one_shots.push(OneShot { active, owner });
        }
    }
}

extern "C" fn provider_start_attached(
    ctx: *mut c_void,
    key: u64,
    event: *const u8,
    event_len: usize,
    origin: *const f32,
    volume: f32,
) {
    let mut s = unlock(state(ctx));
    let name = event_str(event, event_len);
    let Some(sample) = s.cache.get(&name).cloned() else {
        s.note_missing(&name);
        return;
    };
    // `start_attached` carries no params, so loops ignore attenuation: that
    // matches Quake's world ambience (always ATTN_NONE).
    s.loops.insert(
        key,
        Active {
            sample,
            pos: 0.0,
            volume,
            attenuation: 0.0,
            origin: origin3(origin),
            looping: true,
        },
    );
}

extern "C" fn provider_stop_attached(ctx: *mut c_void, key: u64) {
    unlock(state(ctx)).loops.remove(&key);
}

extern "C" fn provider_stop_instance(_ctx: *mut c_void, _instance_id: u32) {
    // We never allocate engine instance ids for play_2d/play_3d one-shots;
    // loops are stopped through `stop_attached`.
}

extern "C" fn provider_mix(ctx: *mut c_void, out: *mut f32, frames: u32) {
    let mut s = unlock(state(ctx));
    if s.loops.is_empty() && s.one_shots.is_empty() {
        return;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out as *mut [f32; 2], frames as usize) };
    let listener = s.listener;
    let master = s.master;
    let rate = s.sample_rate;
    for a in s.loops.values_mut() {
        // Arc::clone is just a refcount bump; it keeps the two audio-thread
        // borrows (voice fields + sample data) disjoint from each other.
        let sample = Arc::clone(&a.sample);
        mix_one(a, &sample, listener, master, rate, out);
    }
    s.one_shots.retain_mut(|o| {
        let sample = Arc::clone(&o.active.sample);
        mix_one(&mut o.active, &sample, listener, master, rate, out)
    });
}

extern "C" fn provider_shutdown(ctx: *mut c_void) {
    let mut s = unlock(state(ctx));
    s.loops.clear();
    s.one_shots.clear();
    s.cache.clear();
}

/// Silence the mix bus immediately (map change / scene exit).
fn silence_provider() {
    let mut s = unlock(shared_mutex());
    s.loops.clear();
    s.one_shots.clear();
}

/// Decode one frame-referenced WAV into the shared cache (client tick
/// thread), so the provider callbacks and the mix never read the PAK.
fn preload_sample(vfs: &Vfs, path: &str) {
    {
        let s = unlock(shared_mutex());
        if s.cache.contains_key(path) || s.warned.contains(path) {
            return;
        }
    }
    let decoded = vfs.read(path).and_then(|bytes| wav::decode(&bytes));
    match decoded {
        Ok(w) => {
            let sample = Arc::new(Sample {
                rate: w.sample_rate,
                channels: w.channels,
                data: w.samples,
            });
            unlock(shared_mutex()).cache.insert(path.to_owned(), sample);
        }
        Err(e) => {
            log::debug!("[quake-cl] sound '{path}' unavailable: {e}");
            unlock(shared_mutex()).warned.insert(path.to_owned());
        }
    }
}

// ---------------------------------------------------------------------------
// Gamelib-side API: drive the engine audio calls from PlayerState.sounds.
// ---------------------------------------------------------------------------

/// A looping voice we started on a Quake loop slot.
struct LoopVoice {
    /// Engine sound_id (the attached-sound key for the provider).
    sid: u32,
    /// Pak path the slot is currently playing (re-listing another sound on
    /// the same slot replaces it, like Quake's finite static slots).
    name: String,
}

pub struct Audio {
    installed: bool,
    install_failed: bool,
    loops: HashMap<(usize, i32), LoopVoice>,
}

impl Audio {
    pub fn new() -> Self {
        Self {
            installed: false,
            install_failed: false,
            loops: HashMap::new(),
        }
    }

    pub fn update(
        &mut self,
        api: &EngineApi,
        state: &PlayerState,
        vfs: &Vfs,
    ) -> Result<(), String> {
        if !self.installed && !self.install_failed {
            let vtable = provider_vtable();
            // `set_provider` copies the vtable; the stack temporary is fine.
            self.installed = api.audio.set_provider(&vtable);
            self.install_failed = !self.installed;
            if self.install_failed {
                log::warn!("[quake-cl] audio provider unavailable; sounds disabled");
            }
        }
        if !self.installed {
            return Ok(());
        }

        // Warm the decode cache before the play calls below hit the provider.
        for s in &state.sounds {
            preload_sample(vfs, &pak_path(&s.name));
        }

        for s in &state.sounds {
            let name = pak_path(&s.name);
            let vol = s.volume.clamp(0.0, 1.0);
            if is_loop(s) {
                let key = (s.entity, s.channel);
                if let Some(voice) = self.loops.get_mut(&key) {
                    if vol <= 0.0 {
                        let sid = voice.sid;
                        drop(voice);
                        self.loops.remove(&key);
                        api.audio.stop_sound(sid);
                    } else if voice.name != name {
                        // A different sound claimed the slot: restart it.
                        let old = voice.sid;
                        let sid = api.audio.start_attached(0, &name, s.origin, vol);
                        drop(voice);
                        if sid != 0 {
                            api.audio.stop_sound(old);
                            self.loops.insert(key, LoopVoice { sid, name });
                        }
                    }
                    // Same sound, already looping: start-once semantics.
                } else if vol > 0.0 {
                    let sid = api.audio.start_attached(0, &name, s.origin, vol);
                    if sid != 0 {
                        self.loops.insert(key, LoopVoice { sid, name });
                    }
                }
            } else if vol > 0.0 {
                api.audio.play_3d(
                    &name,
                    s.origin,
                    vol,
                    &[
                        ("attenuation", s.attenuation),
                        ("entity", s.entity as f32),
                        ("channel", s.channel as f32),
                    ],
                );
            }
        }
        Ok(())
    }

    /// Scene exit: stop every loop slot through the engine and silence the
    /// mix bus.
    pub fn clear(&mut self, api: &EngineApi) {
        for (_, voice) in self.loops.drain() {
            api.audio.stop_sound(voice.sid);
        }
        silence_provider();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(rate: u32, data: Vec<f32>) -> Sample {
        Sample {
            rate,
            channels: 1,
            data,
        }
    }

    fn active(sample: Arc<Sample>, attenuation: f32, origin: [f32; 3]) -> Active {
        Active {
            sample,
            pos: 0.0,
            volume: 1.0,
            attenuation,
            origin,
            looping: false,
        }
    }

    const IDLE: AudioProviderListener = AudioProviderListener {
        position: [0.0; 3],
        forward: [0.0, 1.0, 0.0],
        up: [0.0, 0.0, 1.0],
    };

    /// One output frame of the voice at the rest listener, 1:1 sample rate.
    fn frame_of(a: &mut Active) -> [f32; 2] {
        let sample = Arc::clone(&a.sample);
        let mut out = [[0.0f32; 2]; 1];
        mix_one(a, &sample, IDLE, 1.0, 11025, &mut out);
        out[0]
    }

    #[test]
    fn pak_path_normalizes() {
        assert_eq!(pak_path("ambience/water1.wav"), "sound/ambience/water1.wav");
        assert_eq!(
            pak_path("sound/ambience/water1.wav"),
            "sound/ambience/water1.wav"
        );
        assert_eq!(
            pak_path("/sound/ambience/water1.wav"),
            "sound/ambience/water1.wav"
        );
        assert_eq!(pak_path(""), "sound/");
    }

    #[test]
    fn loop_channels() {
        let s = |c: i32| Sound {
            channel: c,
            ..Default::default()
        };
        assert!(!is_loop(&s(4)));
        assert!(is_loop(&s(5)));
        assert!(is_loop(&s(6)));
        assert!(!is_loop(&s(7)));
    }

    #[test]
    fn one_shot_plays_samples_then_finishes() {
        let mut act = active(
            Arc::new(sample(11025, vec![0.5, -0.5, 0.25])),
            0.0,
            [0.0; 3],
        );
        let s = Arc::clone(&act.sample);
        let mut out = [[0.0f32; 2]; 3];
        mix_one(&mut act, &s, IDLE, 1.0, 11025, &mut out);
        // Center pan: both channels get the same; samples stay in order.
        assert!(
            out[0][0] > 0.3 && out[0][1] > 0.3,
            "first sample centered: {:?}",
            out[0]
        );
        assert!(
            out[1][0] < -0.25,
            "out-of-phase second sample: {:?}",
            out[1]
        );
        assert!(
            out[2][0] > 0.1,
            "third (last) sample still plays: {:?}",
            out[2]
        );
        assert!(
            !mix_one(&mut act, &s, IDLE, 1.0, 11025, &mut [[0.0; 2]; 1]),
            "one-shot must finish once the sample is consumed"
        );
    }

    #[test]
    fn pan_follows_listener_right() {
        let mut act = active(Arc::new(sample(11025, vec![1.0])), 0.0, [100.0, 0.0, 0.0]);
        let out = frame_of(&mut act);
        assert!(
            out[1] > 0.3,
            "right-side source hits the right ear: {:?}",
            out
        );
        assert!(out[0] < 1e-4, "full-right pan silences the left: {:?}", out);
    }

    #[test]
    fn attenuation_falls_off_with_distance() {
        let left = |origin: [f32; 3], att: f32| {
            let mut act = active(Arc::new(sample(11025, vec![0.5])), att, origin);
            frame_of(&mut act)[0]
        };
        let near = left([0.0, 100.0, 0.0], 0.0);
        let far = left([0.0, 1000.0, 0.0], 0.0);
        let far_att = left([0.0, 1000.0, 0.0], 1.0);
        assert!(
            (near - far).abs() < 1e-6,
            "ATTN_NONE stays full volume at any distance ({near} vs {far})"
        );
        assert!(
            near > far_att,
            "attenuation quiets a far source ({near} vs {far_att})"
        );
        assert!(far_att > 0.0, "far attenuated source still faintly audible");
    }

    #[test]
    fn loop_wraps_and_never_finishes() {
        let mut act = Active {
            sample: Arc::new(sample(11025, vec![1.0, 0.0])),
            pos: 0.0,
            volume: 1.0,
            attenuation: 0.0,
            origin: [0.0; 3],
            looping: true,
        };
        let s = Arc::clone(&act.sample);
        let mut out = [[0.0f32; 2]; 5];
        assert!(
            mix_one(&mut act, &s, IDLE, 1.0, 11025, &mut out),
            "loops never finish"
        );
        let energy: f32 = out.iter().map(|f| f[0].abs()).sum();
        assert!(
            energy > 1.5,
            "2-frame sample over 5 frames must loop ({energy})"
        );
        assert!(
            mix_one(&mut act, &s, IDLE, 1.0, 11025, &mut [[0.0; 2]; 2]),
            "still looping"
        );
    }

    #[test]
    fn stereo_sample_mixes_both_sides() {
        let mut act = Active {
            sample: Arc::new(Sample {
                rate: 11025,
                channels: 2,
                data: vec![0.5, -0.5, 0.25, -0.25],
            }),
            pos: 0.0,
            volume: 1.0,
            attenuation: 0.0,
            origin: [0.0; 3],
            looping: false,
        };
        let s = Arc::clone(&act.sample);
        let mut out = [[0.0f32; 2]; 2];
        mix_one(&mut act, &s, IDLE, 1.0, 11025, &mut out);
        assert!(
            out[0][0] > 0.2 && out[0][1] < -0.2,
            "stereo keeps L/R sides: {:?}",
            out[0]
        );
        assert!(
            !mix_one(&mut act, &s, IDLE, 1.0, 11025, &mut [[0.0; 2]; 1]),
            "ends after both stereo frames"
        );
    }
}
