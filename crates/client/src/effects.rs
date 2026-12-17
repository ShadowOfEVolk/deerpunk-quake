//! Classic Quake animated light styles and texture animation sequences.
//! Pure data helpers; render integration lives in `render.rs`.

use quake_common::bsp::Map;

/// Pre-defined Quake light style patterns (styles 0-11, from id's stock QC).
/// Characters 'a'..'z' map to brightness 0.0 .. 2.0 ('m' = normal 1.0).
const STYLE_PATTERNS: [&str; 12] = [
    "m",
    "mmnmmommommnonmmonqnmmo",
    "abcdefghijklmnopqrstuvwxyzyxwvutsrqponmlkjihgfedcba",
    "mmmmmaaaaammmmmaaaaaabcdefgabcdefg",
    "mamamamamama",
    "jklmnopqrstuvwxyzyxwvutsrqponmlkj",
    "nmonqnmomnmomomno",
    "mmmaaaabcdefgmmmmaaaammmaamm",
    "mmmaaammmaaammmabcdefaaaammmmabcdefmmmaaaa",
    "aaaaaaaazzzzzzzz",
    "mmamammmmammamamaaamammma",
    "abcdefghijklmnopqrrqponmlkjihgfedcba",
];

/// Brightness multiplier for light `style` at `seconds`. `override_pattern`
/// (a server-sent lightstyle string, same `'a'`..`'z'` char semantics as the
/// stock table) wins over the built-in patterns when given; style 63 is
/// always dark; unknown styles are normal (1.0). Quake steps patterns at
/// 10 Hz.
pub fn style_value_ovr(style: u8, seconds: f32, override_pattern: Option<&str>) -> f32 {
    if style == 63 {
        return 0.0;
    }
    let pattern = match override_pattern {
        Some(p) if !p.is_empty() => p,
        _ => match STYLE_PATTERNS.get(style as usize) {
            Some(p) => *p,
            None => return 1.0,
        },
    };
    let frame = (seconds.max(0.0) * 10.0) as usize % pattern.len();
    let c = pattern.as_bytes()[frame];
    (c - b'a') as f32 / 12.0
}

/// Texture indices of the animation group `texture` belongs to, including
/// itself. Group textures are named `+<frame><base>` where frame is `0`-`9`
/// (main sequence) or `A`-`J` (alternate sequence), case-insensitive.
/// With `alternate` the returned sequence toggles: main frames followed by
/// alternate frames. Textures outside a `+` group (or groups with no listed
/// frames) yield the singleton `[texture]`.
pub fn animation_frames(map: &Map, texture: usize, alternate: bool) -> Vec<usize> {
    // A valid `+` group name is `+<frame><base>`; the frame char must be
    // ASCII so byte-index 2 is always a char boundary (no slicing panics on
    // malformed multibyte names).
    let frame = match map.textures.get(texture) {
        Some(t) if t.name.len() >= 3 && t.name.as_bytes()[0] == b'+' => t.name.as_bytes()[1],
        _ => return vec![texture],
    };
    if !frame.is_ascii() {
        return vec![texture];
    }
    let base = map.textures[texture].name[2..].to_ascii_lowercase();
    let mut numeric = Vec::new();
    let mut alpha = Vec::new();
    for (i, t) in map.textures.iter().enumerate() {
        let n = t.name.as_bytes();
        if n.len() < 3 || n[0] != b'+' || !n[1].is_ascii() {
            continue;
        }
        if t.name[2..].to_ascii_lowercase() != base {
            continue;
        }
        let f = n[1].to_ascii_uppercase();
        if (b'0'..=b'9').contains(&f) {
            numeric.push((f - b'0', i));
        } else if (b'A'..=b'J').contains(&f) {
            alpha.push((f - b'A', i));
        }
    }
    numeric.sort_unstable_by_key(|e| e.0);
    alpha.sort_unstable_by_key(|e| e.0);
    let mut frames: Vec<usize> = numeric.into_iter().map(|e| e.1).collect();
    if alternate {
        frames.extend(alpha.into_iter().map(|e| e.1));
    }
    if frames.contains(&texture) {
        frames
    } else {
        vec![texture]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn style_zero_is_constant_normal() {
        for t in [0.0, 0.37, 5.0, 123.456] {
            assert_eq!(style_value_ovr(0, t, None), 1.0);
        }
    }

    #[test]
    fn style_sixty_three_is_dark() {
        assert_eq!(style_value_ovr(63, 0.0, None), 0.0);
        assert_eq!(style_value_ovr(63, 99.0, None), 0.0);
    }

    #[test]
    fn unknown_styles_are_normal() {
        for s in [12u8, 20, 62] {
            assert_eq!(style_value_ovr(s, 1.0, None), 1.0);
        }
    }

    #[test]
    fn server_override_replaces_pattern() {
        // Override steppes like the built-ins: "abab" at 10 Hz toggles 0 <-> 1/12.
        let s = |t: f32| style_value_ovr(7, t, Some("abab"));
        assert_eq!(s(0.0), 0.0);
        assert_eq!(s(0.1), 1.0 / 12.0);
        assert_eq!(s(0.2), 0.0);
        // Empty override falls back to the stock table; 63 stays dark.
        assert_eq!(style_value_ovr(0, 0.0, Some("")), 1.0);
        assert_eq!(style_value_ovr(63, 0.0, Some("abab")), 0.0);
    }

    #[test]
    fn patterns_step_at_ten_hertz_and_wrap() {
        // Style 4 "mamamamamama" (12 chars): first char m = 1.0, second a = 0.0.
        assert_eq!(style_value_ovr(4, 0.0, None), 1.0);
        assert_eq!(style_value_ovr(4, 0.09, None), 1.0);
        assert_eq!(style_value_ovr(4, 0.1, None), 0.0);
        // Wraps after the pattern length (1.2 s).
        assert_eq!(style_value_ovr(4, 1.2, None), 1.0);
        assert_eq!(style_value_ovr(4, 2.5, None), 0.0);
        // Style 9 "aaaaaaaazzzzzzzz": z = 25/12 above 0.8 s.
        assert_eq!(style_value_ovr(9, 0.7, None), 0.0);
        assert!((style_value_ovr(9, 0.8, None) - 25.0 / 12.0).abs() < 1e-6);
    }

    fn test_map(names: &[&str]) -> Map {
        Map {
            spawn: [0.0; 3],
            yaw: 0.0,
            surfaces: Vec::new(),
            textures: names
                .iter()
                .map(|n| quake_common::bsp::Texture {
                    name: (*n).to_string(),
                    width: 0,
                    height: 0,
                    rgba: Vec::new(),
                })
                .collect(),
            models: Vec::new(),
            nodes: Vec::new(),
            leafs: Vec::new(),
            planes: Vec::new(),
            clipnodes: Vec::new(),
            entities: Vec::new(),
        }
    }

    #[test]
    fn animation_orders_numeric_and_alternate() {
        let map = test_map(&["+2wall", "+0wall", "+Bwall", "other", "+1wall", "+Awall"]);
        // Main sequence only.
        assert_eq!(animation_frames(&map, 0, false), vec![1, 4, 0]);
        assert_eq!(animation_frames(&map, 1, false), vec![1, 4, 0]);
        // Toggle: numeric then alternate, both in order.
        assert_eq!(animation_frames(&map, 1, true), vec![1, 4, 0, 5, 2]);
        // Alternates lower-case match too.
        let map2 = test_map(&["+aoff", "+0off", "+boff", "+bon"]);
        assert_eq!(animation_frames(&map2, 0, true), vec![1, 0, 2]);
    }

    #[test]
    fn animation_falls_back_to_singleton() {
        let map = test_map(&["rock", "wall2x"]);
        assert_eq!(animation_frames(&map, 0, false), vec![0]);
        assert_eq!(animation_frames(&map, 0, true), vec![0]);
        // A + texture whose frames are all missing still yields itself.
        let map2 = test_map(&["+7lone"]);
        assert_eq!(animation_frames(&map2, 0, true), vec![0]);
    }
}
