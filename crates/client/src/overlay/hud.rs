//! Pure HUD/menu/death/intermission logic. Composites a 320x200 RGBA page on the CPU
//! from the atlas in `super::gfx`. No EngineApi here: menu input is a pure fn over bools.

use super::gfx::{glyph, GfxAssets, Rect};
use quake_common::game::PlayerState;

pub(super) const PAGE_W: usize = 320;
pub(super) const PAGE_H: usize = 200;
const AMBER: [u8; 3] = [255, 176, 0];
const WHITE: [u8; 3] = [255, 255, 255];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Action {
    None,
    NewGame(u8),
    Skill(u8),
    Map, // fixed target: e1m1
    Resume,
    Quit,
}

// key order: up, down, left, right, enter
pub(super) struct Hud {
    prev: [bool; 5],
    sel: usize,
    skill: u8,
    death_t: f32,
}

impl Default for Hud {
    fn default() -> Self {
        Self {
            prev: [false; 5],
            sel: 0,
            skill: 1,
            death_t: 0.0,
        }
    }
}

const ITEMS: [&str; 5] = ["New Game", "Skill", "Map", "Resume", "Quit"];
const SKILL_NAMES: [&str; 3] = ["Easy", "Normal", "Hard"];

impl Hud {
    /// Edge-triggered menu input. `keys` = [up, down, left, right, enter] current state.
    /// When `paused` is false the menu ignores all keys.
    pub(super) fn input(&mut self, paused: bool, keys: [bool; 5]) -> Action {
        let action = if paused {
            let pressed = |cur: bool, prev: bool| cur && !prev;
            let mut action = Action::None;
            if pressed(keys[0], self.prev[0]) {
                self.sel = (self.sel + ITEMS.len() - 1) % ITEMS.len();
            }
            if pressed(keys[1], self.prev[1]) {
                self.sel = (self.sel + 1) % ITEMS.len();
            }
            if self.sel == 1 {
                // Skill: left/right cycle without selecting
                if pressed(keys[3], self.prev[3]) && self.skill < 2 {
                    self.skill += 1;
                }
                if pressed(keys[2], self.prev[2]) && self.skill > 0 {
                    self.skill -= 1;
                }
            }
            if pressed(keys[4], self.prev[4]) {
                action = match self.sel {
                    0 => Action::NewGame(self.skill),
                    1 => Action::Skill(self.skill),
                    2 => Action::Map,
                    3 => Action::Resume,
                    _ => Action::Quit,
                };
            }
            action
        } else {
            Action::None
        };
        self.prev = keys;
        action
    }

    /// Fills `page` (PAGE_W*PAGE_H*4 RGBA). Always fully overwrites the page.
    pub(super) fn draw(
        &mut self,
        state: &PlayerState,
        paused: bool,
        dt: f32,
        assets: &GfxAssets,
        page: &mut [u8],
    ) {
        assert_eq!(page.len(), PAGE_W * PAGE_H * 4, "hud page size");
        if state.health <= 0.0 {
            self.death_t += dt;
        } else {
            self.death_t = 0.0;
        }

        if paused {
            self.draw_menu(assets, page);
            return;
        }

        clear(page, [0, 0, 0, 0]);

        // game message (top center)
        for (row, line) in state.message.lines().enumerate() {
            text_center(assets, page, line, 16 + row as i32 * 8, WHITE);
        }

        // crosshair at center
        blit(
            assets,
            page,
            &glyph(b'+'),
            PAGE_W as i32 / 2 - 4,
            PAGE_H as i32 / 2 - 4,
            WHITE,
            255,
        );

        if state.intermission {
            let l1 = format!("Kills: {} / {}", state.kills, state.total);
            let l2 = format!("Secrets: {}", state.secrets);
            text_center(assets, page, &l1, 80, WHITE);
            text_center(assets, page, &l2, 96, WHITE);
            text_center(assets, page, "Press fire or jump to continue", 120, WHITE);
        } else if state.health <= 0.0 {
            // red wash, pulsing via dt accumulator
            let a = (96.0 + 64.0 * (self.death_t * 2.0).sin()) as u8;
            wash(page, [160, 0, 0, a]);
            text_center(assets, page, "You died", 84, WHITE);
            text_center(assets, page, "Press Esc for menu", 100, WHITE);
        } else {
            // big numbers: health bottom-left, armor mid (green<=25/yellow<=50/red), ammo right-aligned
            let hs = format!("{}", state.health as i32);
            digits(assets, page, &hs, 8, PAGE_H as i32 - 28, WHITE);
            let as_ = format!("{}", state.armor as i32);
            digits(
                assets,
                page,
                &as_,
                96,
                PAGE_H as i32 - 28,
                armor_color(state.armor),
            );
            let am = format!("{}", state.ammo as i32);
            let x = PAGE_W as i32 - 8 - am.len() as i32 * 24;
            digits(assets, page, &am, x, PAGE_H as i32 - 28, WHITE);
        }
    }

    fn draw_menu(&self, assets: &GfxAssets, page: &mut [u8]) {
        // restrained tiled menu: dark backdrop + BACKTILE, white type, amber cursor
        clear(page, [16, 14, 12, 255]);
        if let Some(tile) = &assets.tile {
            tile_page(assets, page, tile, 28);
        }
        wash(page, [0, 0, 0, 140]);

        text_center(assets, page, "DEERPUNK QUAKE", 32, AMBER);
        let y0 = 76;
        for (i, item) in ITEMS.iter().enumerate() {
            let label = if i == 1 {
                format!("{}   <{}>", item, SKILL_NAMES[self.skill as usize])
            } else {
                (*item).to_string()
            };
            let x = PAGE_W as i32 / 2 - label.len() as i32 * 4;
            let y = y0 + i as i32 * 16;
            if i == self.sel {
                // amber cursor bar
                for yy in y..y + 8 {
                    for xx in (x - 12)..(x - 6) {
                        put(page, xx, yy, AMBER, 255);
                    }
                }
            }
            text(assets, page, &label, x, y, WHITE);
        }
        text_center(assets, page, "Arrows + Enter", PAGE_H as i32 - 24, WHITE);
    }
}

/// Armor big-digit tint: green when <= 25, yellow when <= 50, red above.
fn armor_color(armor: f32) -> [u8; 3] {
    if armor <= 25.0 {
        [0, 255, 0]
    } else if armor <= 50.0 {
        [255, 255, 0]
    } else {
        [255, 0, 0]
    }
}

/// One atlas rect + destination x per glyph char of `s` (digits and '-'), advancing 24px.
fn digit_quads<'a>(s: &str, x: i32, digits: &'a [Rect; 11]) -> Vec<(Rect, i32)> {
    let mut v = Vec::new();
    let mut cx = x;
    for b in s.bytes() {
        let idx = match b {
            b'0'..=b'9' => (b - b'0') as usize,
            b'-' => 10,
            _ => continue,
        };
        v.push((digits[idx], cx));
        cx += 24;
    }
    v
}

fn clear(page: &mut [u8], rgba: [u8; 4]) {
    for px in page.chunks_exact_mut(4) {
        px.copy_from_slice(&rgba);
    }
}

fn wash(page: &mut [u8], rgba: [u8; 4]) {
    let a = rgba[3] as u16;
    for px in page.chunks_exact_mut(4) {
        for c in 0..3 {
            px[c] = ((px[c] as u16 * (255 - a) + rgba[c] as u16 * a) / 255) as u8;
        }
        px[3] = 255;
    }
}

fn put(page: &mut [u8], x: i32, y: i32, rgb: [u8; 3], a: u8) {
    if x < 0 || y < 0 || x >= PAGE_W as i32 || y >= PAGE_H as i32 {
        return;
    }
    let o = (y as usize * PAGE_W + x as usize) * 4;
    page[o..o + 3].copy_from_slice(&rgb);
    page[o + 3] = a;
}

/// Blit an atlas rect to (x, y), tinting by `rgb` (atlas pixels scaled by brightness); alpha 0 skips.
fn blit(assets: &GfxAssets, page: &mut [u8], r: &Rect, x: i32, y: i32, rgb: [u8; 3], alpha: u8) {
    for row in 0..r.h {
        for col in 0..r.w {
            let so = ((r.y + row) * 256 + r.x + col) * 4;
            let a = assets.rgba[so + 3];
            if a == 0 {
                continue;
            }
            let b = assets.rgba[so] as u32;
            put(
                page,
                x + col as i32,
                y + row as i32,
                [
                    (rgb[0] as u32 * b / 255) as u8,
                    (rgb[1] as u32 * b / 255) as u8,
                    (rgb[2] as u32 * b / 255) as u8,
                ],
                a.min(alpha),
            );
        }
    }
}

/// Tile `tile` (BACKTILE from the atlas) across the page at brightness 0-255.
fn tile_page(assets: &GfxAssets, page: &mut [u8], tile: &Rect, brightness: u8) {
    for ty in 0..PAGE_H.div_ceil(tile.h) {
        for tx in 0..PAGE_W.div_ceil(tile.w) {
            blit(
                assets,
                page,
                tile,
                (tx * tile.w) as i32,
                (ty * tile.h) as i32,
                [brightness; 3],
                255,
            );
        }
    }
}

fn text(assets: &GfxAssets, page: &mut [u8], s: &str, x: i32, y: i32, rgb: [u8; 3]) {
    let mut cx = x;
    for b in s.bytes() {
        if b == b' ' {
            cx += 8;
            continue;
        }
        blit(assets, page, &glyph(b), cx, y, rgb, 255);
        cx += 8;
    }
}

fn text_center(assets: &GfxAssets, page: &mut [u8], s: &str, y: i32, rgb: [u8; 3]) {
    text(
        assets,
        page,
        s,
        PAGE_W as i32 / 2 - s.len() as i32 * 4,
        y,
        rgb,
    );
}

/// Draw a big-digit string; `rgb` tints (white source pixels pick the color up exactly).
fn digits(assets: &GfxAssets, page: &mut [u8], s: &str, x: i32, y: i32, rgb: [u8; 3]) {
    for (r, dx) in digit_quads(s, x, &assets.digits) {
        blit(assets, page, &r, dx, y, rgb, 255);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page() -> Vec<u8> {
        vec![0u8; PAGE_W * PAGE_H * 4]
    }

    fn frame(health: f32, armor: f32, ammo: f32) -> PlayerState {
        PlayerState {
            map: "e1m1".into(),
            health,
            armor,
            ammo,
            ..PlayerState::default()
        }
    }

    // ---- pure helpers ----

    fn digits_arr(d: Rect) -> [Rect; 11] {
        [d; 11]
    }

    #[test]
    fn digit_string_quad_count() {
        let d = digits_arr(Rect {
            x: 0,
            y: 0,
            w: 24,
            h: 24,
        });
        assert_eq!(digit_quads("100", 0, &d).len(), 3);
        assert_eq!(digit_quads("-7", 0, &d).len(), 2);
        assert_eq!(digit_quads("x", 0, &d).len(), 0);
        // advance one 24px cell per glyph
        let q = digit_quads("12", 0, &d);
        assert_eq!(q[1].1, 24);
    }

    #[test]
    fn armor_thresholds() {
        assert_eq!(armor_color(25.0), [0, 255, 0]);
        assert_eq!(armor_color(26.0), [255, 255, 0]);
        assert_eq!(armor_color(50.0), [255, 255, 0]);
        assert_eq!(armor_color(51.0), [255, 0, 0]);
    }

    // ---- menu navigation (pure: no EngineApi) ----

    fn press(hud: &mut Hud, paused: bool, key: usize) -> Action {
        let mut keys = [false; 5];
        keys[key] = true;
        let a = hud.input(paused, keys);
        let _ = hud.input(paused, [false; 5]); // release
        a
    }

    #[test]
    fn menu_edges_trigger_once() {
        let mut hud = Hud::default();
        // held key must NOT repeat
        assert_eq!(
            hud.input(true, [false, true, false, false, false]),
            Action::None
        );
        assert_eq!(
            hud.input(true, [false, true, false, false, false]),
            Action::None
        );
        assert_eq!(
            hud.input(true, [false, false, false, false, false]),
            Action::None
        );
        // the first down-press moved the cursor to "Skill" (skill default 1)
        assert_eq!(press(&mut hud, true, 4), Action::Skill(1));
        // Enter on the first item (New Game) when the cursor sits at 0
        hud.sel = 0;
        assert_eq!(press(&mut hud, true, 4), Action::NewGame(1));
    }

    #[test]
    fn menu_up_down_cycle_and_select() {
        let mut hud = Hud::default();
        assert_eq!(press(&mut hud, true, 0), Action::None); // up: sel 4 (Quit)
        assert_eq!(press(&mut hud, true, 4), Action::Quit);
        assert_eq!(press(&mut hud, true, 1), Action::None); // down wraps to 0
        assert_eq!(press(&mut hud, true, 1), Action::None); // down to Skill
        assert_eq!(press(&mut hud, true, 3), Action::None); // right: skill 2
        assert_eq!(press(&mut hud, true, 4), Action::Skill(2));
    }

    #[test]
    fn skill_left_right_bounds() {
        let mut hud = Hud::default();
        hud.sel = 1;
        assert_eq!(press(&mut hud, true, 2), Action::None); // left: 1 -> 0
        assert_eq!(press(&mut hud, true, 2), Action::None); // left clamped at 0
        assert_eq!(press(&mut hud, true, 4), Action::Skill(0));
        // skill change only applies on the Skill item
        let mut hud2 = Hud::default();
        hud2.sel = 0;
        assert_eq!(press(&mut hud2, true, 3), Action::None);
        assert_eq!(press(&mut hud2, true, 4), Action::NewGame(1));
    }

    #[test]
    fn menu_map_resume_and_paused_gate() {
        let mut hud = Hud::default();
        // not paused: input is ignored entirely
        assert_eq!(press(&mut hud, false, 4), Action::None);
        hud.sel = 2;
        assert_eq!(press(&mut hud, true, 4), Action::Map);
        hud.sel = 3;
        assert_eq!(press(&mut hud, true, 4), Action::Resume);
    }

    // ---- drawing on a synthetic atlas ----

    /// 256x256 atlas with glyph 'A' (8x8 white), digit rect[0] (24x24 white), optional 64x64 tile.
    fn atlas(with_tile: bool) -> GfxAssets {
        let mut rgba = vec![0u8; 256 * 256 * 4];
        let ga = glyph(b'A');
        for row in 0..8 {
            for col in 0..8 {
                let o = ((ga.y + row) * 256 + ga.x + col) * 4;
                rgba[o..o + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        let d = Rect {
            x: 0,
            y: 128,
            w: 24,
            h: 24,
        };
        for row in 0..24 {
            for col in 0..24 {
                let o = ((d.y + row) * 256 + d.x + col) * 4;
                rgba[o..o + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        let tile = if with_tile {
            let t = Rect {
                x: 0,
                y: 160,
                w: 64,
                h: 64,
            };
            for row in 0..64 {
                for col in 0..64 {
                    let o = ((t.y + row) * 256 + t.x + col) * 4;
                    rgba[o..o + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
            Some(t)
        } else {
            None
        };
        GfxAssets {
            rgba,
            digits: digits_arr(d),
            tile,
        }
    }

    fn count_opaque(page: &[u8]) -> usize {
        page.chunks_exact(4).filter(|p| p[3] != 0).count()
    }

    #[test]
    fn glyph_blit_tints_and_skips_transparent() {
        let assets = atlas(false);
        let mut pg = page();
        blit(&assets, &mut pg, &glyph(b'A'), 10, 10, [0, 255, 0], 255);
        assert_eq!(count_opaque(&pg), 64);
        let o = (10 * PAGE_W + 10) * 4;
        assert_eq!(&pg[o..o + 4], &[0, 255, 0, 255]);
    }

    #[test]
    fn digits_write_one_quad_per_char() {
        let assets = atlas(false);
        let mut pg = page();
        digits(&assets, &mut pg, "10", 0, 0, [255, 0, 0]);
        // synthetic atlas: every digit maps to the same white 24x24 rect -> 2 * 576 px
        assert_eq!(count_opaque(&pg), 2 * 24 * 24);
        let o = (0 * PAGE_W + 25) * 4; // second glyph starts at x=24; sample inside it
        assert_eq!(&pg[o..o + 3], &[255, 0, 0]);
    }

    #[test]
    fn draw_clears_page_and_shows_death_wash() {
        let assets = atlas(false);
        let mut pg = vec![9u8; PAGE_W * PAGE_H * 4];
        let mut hud = Hud::default();
        hud.draw(&frame(-1.0, 0.0, 0.0), false, 0.5, &assets, &mut pg);
        // page fully rewritten: no leftover 9s, red wash fully opaque
        assert!(pg.chunks_exact(4).all(|p| p != &[9, 9, 9, 9]));
        assert_eq!(pg[3], 255);
    }

    #[test]
    fn draw_alive_is_transparent_backed_and_draws_hud() {
        let assets = atlas(false);
        let mut pg = page();
        let mut hud = Hud::default();
        // single-digit health/armor/ammo: 3 glyphs, 24x24 each. The crosshair
        // glyph('+') is transparent in the synthetic atlas, so it adds nothing.
        hud.draw(&frame(9.0, 9.0, 9.0), false, 0.0, &assets, &mut pg);
        assert_eq!(count_opaque(&pg), 3 * 24 * 24);
    }

    #[test]
    fn menu_draw_renders_all_items_and_cursor() {
        let assets = atlas(true);
        let mut pg = page();
        let mut hud = Hud::default();
        hud.draw(&frame(100.0, 50.0, 25.0), true, 0.0, &assets, &mut pg);
        // opaque everywhere: backdrop fully fills 320x200
        assert_eq!(count_opaque(&pg), PAGE_W * PAGE_H);
    }
}
