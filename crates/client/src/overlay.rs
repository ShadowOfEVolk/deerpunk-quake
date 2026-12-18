//! Quake HUD / pause menu / crosshair overlay.
//!
//! CPU-composites a 320x200 RGBA page ([`hud`]) from the gfx.wad atlas
//! ([`gfx`]) and shows it as a camera-following fullscreen quad ([`canvas`]).
//! Lifecycle is lazy: assets load on first [`Overlay::update`], the GPU
//! canvas spawns once, and [`Overlay::clear`] drops everything (idempotent).
//!
//! Pause ownership: [`Overlay::update`] only READS `cmd.paused` (ClientPlay
//! owns toggling it via Esc) and clears it when the user picks Resume / starts
//! a map.

mod canvas;
mod gfx;
mod hud;

use deerpunk_engine_api::input::{KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_UP};
use deerpunk_engine_sdk::EngineApi;
use quake_common::game::{Cmd, PlayerState};
use quake_common::Vfs;

use self::canvas::Canvas;
use self::gfx::GfxAssets;
use self::hud::{Action, Hud, PAGE_H, PAGE_W};

/// USB HID scancode for Enter; the SDK's `input` module lacks it.
const KEY_ENTER: u16 = 40;

/// Fixed menu target for the "Map" item (`shortcut`: no map list UI, the
/// starter level only — extend when a map picker is wanted).
const MENU_MAP: &str = "e1m1";

pub struct Overlay {
    /// Decoded gfx.wad atlas; `Err` cached so a bad pak fails once, quietly.
    assets: Option<Result<GfxAssets, String>>,
    hud: Hud,
    canvas: Option<Canvas>,
    /// Reused 320x200 RGBA composite page.
    page: Vec<u8>,
}

impl Default for Overlay {
    fn default() -> Self {
        Self::new()
    }
}

impl Overlay {
    pub fn new() -> Self {
        Self {
            assets: None,
            hud: Hud::default(),
            canvas: None,
            page: vec![0; PAGE_W * PAGE_H * 4],
        }
    }

    /// One frame: menu input, page composite, texture upload.
    /// Returns a map stem to start via `start_listen_map`, if the menu asked.
    pub fn update(
        &mut self,
        api: &EngineApi,
        state: &PlayerState,
        cmd: &mut Cmd,
        vfs: &Vfs,
        dt: f32,
    ) -> Option<String> {
        // Lazy load; a failure is logged here exactly once and cached as Err.
        let assets = match self
            .assets
            .get_or_insert_with(|| match GfxAssets::load(vfs) {
                Ok(a) => Ok(a),
                Err(e) => {
                    log::warn!("[quake-cl] hud assets failed to load: {e}");
                    Err(e)
                }
            }) {
            Ok(a) => a,
            Err(_) => return None,
        };

        // key order in Hud::input: up, down, left, right, enter
        let keys = [
            api.input.is_key_down(KEY_UP as u32),
            api.input.is_key_down(KEY_DOWN as u32),
            api.input.is_key_down(KEY_LEFT as u32),
            api.input.is_key_down(KEY_RIGHT as u32),
            api.input.is_key_down(KEY_ENTER as u32),
        ];

        let action = self.hud.input(cmd.paused, keys);
        self.hud.draw(state, cmd.paused, dt, assets, &mut self.page);

        match &mut self.canvas {
            Some(c) => {
                if let Err(e) = c.update(api, state.eye, &self.page) {
                    log::warn!("[quake-cl] hud canvas update: {e}");
                }
            }
            slot => match Canvas::new(api, &self.page) {
                Ok(mut c) => {
                    // Upload once more so the first presented frame is current.
                    if let Err(e) = c.update(api, state.eye, &self.page) {
                        log::warn!("[quake-cl] hud canvas update: {e}");
                    }
                    *slot = Some(c);
                }
                Err(e) => log::warn!("[quake-cl] hud canvas create: {e}"),
            },
        }

        match action {
            Action::None => None,
            Action::NewGame(skill) => {
                if !api.cvar.set("skill", &skill.to_string()) {
                    log::warn!("[quake-cl] overlay: cvar 'skill' set failed");
                }
                cmd.paused = false;
                Some("start".into())
            }
            Action::Skill(skill) => {
                if !api.cvar.set("skill", &skill.to_string()) {
                    log::warn!("[quake-cl] overlay: cvar 'skill' set failed");
                }
                None
            }
            Action::Map => {
                cmd.paused = false;
                Some(MENU_MAP.into())
            }
            Action::Resume => {
                cmd.paused = false;
                None
            }
            Action::Quit => {
                if let Err(e) = api.cmd.execute("quit") {
                    log::warn!("[quake-cl] overlay: quit failed: {e}");
                }
                None
            }
        }
    }

    /// Destroy the HUD entity + material and drop cached assets. Idempotent.
    pub fn clear(&mut self, api: &EngineApi) {
        if let Some(c) = self.canvas.take() {
            c.clear(api);
        }
        self.assets = None;
        self.hud = Hud::default();
    }
}
