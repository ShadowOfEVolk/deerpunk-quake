//! Test-only map + in-memory entity host for the motion physics tests.
//! The whole file is compiled only under `#[cfg(test)]`.

#![cfg(test)]

use glam::Vec3;
use quake_common::bsp::{
    ClipNode, Leaf, Map, Node, Plane, CONTENTS_EMPTY, CONTENTS_SOLID, CONTENTS_WATER,
};

use super::bsp::{TraceWorld, SOLID_TRIGGER};
use super::move_physics::Phys;

/// One 6-plane solid box expressed as a shared clipnode ladder.
/// `inside` is the contents returned for points in the box, `outside` for those
/// outside it. Returns the root clipnode index.
fn box6(
    planes: &mut Vec<Plane>,
    clipnodes: &mut Vec<ClipNode>,
    bmin: [f32; 3],
    bmax: [f32; 3],
    inside: i32,
    outside: i32,
) -> i32 {
    let base = clipnodes.len();
    for i in 0..6 {
        let axis = i >> 1;
        let mut normal = [0.0; 3];
        normal[axis] = 1.0;
        let dist = if i & 1 == 0 { bmax[axis] } else { bmin[axis] };
        planes.push(Plane { normal, dist });
        let side = i & 1;
        let mut ch = [0i32; 2];
        ch[side] = outside;
        ch[side ^ 1] = if i == 5 {
            inside
        } else {
            (base + i + 1) as i32
        };
        clipnodes.push(ClipNode {
            plane: planes.len() - 1,
            children: ch,
        });
    }
    base as i32
}

/// Builds the simple test room:
/// - world (model 0): a 512x512x256 room with a z<40 water pool, hull0 split
///   at z=40; hull1/hull2 origin-space clip boxes (walls inset by the hull
///   size, floor at z=24), like Quake's per-hull plane expansion.
/// - models[1]: a door brush (SOLID), models[2]: a trigger, models[3]: a
///   160x32x40 step brush for the walk step test.
pub(super) fn room_map() -> Map {
    let mut planes: Vec<Plane> = Vec::new();
    let mut clipnodes: Vec<ClipNode> = Vec::new();

    // Water box top is 40.5, just past the z=40 split: the DIST_EPSILON probe
    // at a water crossing then lands inside the pool (returning WATER) instead
    // of on its solid exterior, which would clip the fall at the surface.
    let room = box6(
        &mut planes,
        &mut clipnodes,
        [0.0, 0.0, 0.0],
        [512.0, 512.0, 256.0],
        CONTENTS_EMPTY,
        CONTENTS_SOLID,
    );
    let pool = box6(
        &mut planes,
        &mut clipnodes,
        [0.0, 0.0, 0.0],
        [512.0, 512.0, 40.5],
        CONTENTS_WATER,
        CONTENTS_SOLID,
    );
    planes.push(Plane {
        normal: [0.0, 0.0, 1.0],
        dist: 40.0,
    });
    let zsplit = clipnodes.len() as i32;
    clipnodes.push(ClipNode {
        plane: planes.len() - 1,
        children: [room, pool],
    });

    // Hull1/2 are origin-space: the room shrunk by the clip box (walls at
    // 16/496, floor at 24) so a hull-1 trace stops the ORIGIN at the walls
    // and floor; the ceiling sits above the step test's spawn at z=200.
    let h1 = box6(
        &mut planes,
        &mut clipnodes,
        [16.0, 16.0, 24.0],
        [496.0, 496.0, 224.0],
        CONTENTS_EMPTY,
        CONTENTS_SOLID,
    );
    let h2 = box6(
        &mut planes,
        &mut clipnodes,
        [32.0, 32.0, 24.0],
        [480.0, 480.0, 192.0],
        CONTENTS_EMPTY,
        CONTENTS_SOLID,
    );
    let heads = [zsplit, h1, h2, -1];

    // Door submodel: a solid slab. Clipnodes are authored centered on the
    // entity origin so the BSP offset math (clip_mins - mins + origin) lines
    // it up; absolute footprint is X[128,192] x Y[300,308] x Z[0,96].
    let door = box6(
        &mut planes,
        &mut clipnodes,
        [-32.0, -4.0, 0.0],
        [32.0, 4.0, 96.0],
        CONTENTS_SOLID,
        CONTENTS_EMPTY,
    );

    // Step submodel: a 160x32x40 slab; its top at z=40 is one STEPSIZE above
    // the hull1 floor, so the walk test can climb it and rest at z=40.
    let step = box6(
        &mut planes,
        &mut clipnodes,
        [0.0, 0.0, 0.0],
        [160.0, 32.0, 40.0],
        CONTENTS_SOLID,
        CONTENTS_EMPTY,
    );

    let room_model = {
        use quake_common::bsp::Model;
        Model {
            mins: [0.0, 0.0, 0.0],
            maxs: [512.0, 512.0, 128.0],
            origin: [0.0, 0.0, 0.0],
            headnodes: heads,
            first_face: 0,
            num_faces: 0,
            trigger: false,
        }
    };
    let door_model = {
        use quake_common::bsp::Model;
        Model {
            mins: [128.0, 300.0, 0.0],
            maxs: [192.0, 308.0, 96.0],
            origin: [128.0, 300.0, 0.0],
            headnodes: [door, door, door, -1],
            first_face: 0,
            num_faces: 0,
            trigger: false,
        }
    };
    let step_model = {
        use quake_common::bsp::Model;
        Model {
            mins: [0.0, 0.0, 0.0],
            maxs: [160.0, 32.0, 40.0],
            origin: [0.0, 0.0, 0.0],
            headnodes: [step, step, step, -1],
            first_face: 0,
            num_faces: 0,
            trigger: false,
        }
    };
    let trigger_model = {
        use quake_common::bsp::Model;
        Model {
            mins: [200.0, 0.0, 0.0],
            maxs: [300.0, 128.0, 128.0],
            origin: [200.0, 0.0, 0.0],
            headnodes: [-1, -1, -1, -1],
            first_face: 0,
            num_faces: 0,
            trigger: true,
        }
    };

    let nodes = vec![Node {
        plane: planes.len() - 1,
        children: [room, pool],
        first_face: 0,
        num_faces: 0,
    }];
    let leafs = vec![
        Leaf {
            contents: CONTENTS_EMPTY,
            mins: [0; 3],
            maxs: [0; 3],
            vis_row: None,
        },
        Leaf {
            contents: CONTENTS_SOLID,
            mins: [0; 3],
            maxs: [0; 3],
            vis_row: None,
        },
    ];

    Map {
        spawn: [64.0, 64.0, 128.0],
        yaw: 0.0,
        surfaces: Vec::new(),
        textures: Vec::new(),
        models: vec![room_model, door_model, trigger_model, step_model],
        nodes,
        leafs,
        planes,
        clipnodes,
        entities: Vec::new(),
    }
}

/// One movable / touchable thing in a test world.
pub(super) struct MiniEnt {
    pub origin: Vec3,
    pub velocity: Vec3,
    pub avelocity: Vec3,
    pub angles: Vec3,
    pub oldorigin: Vec3,
    pub mins: Vec3,
    pub maxs: Vec3,
    pub size: Vec3,
    pub absmin: Vec3,
    pub absmax: Vec3,
    pub movedir: Vec3,
    pub flags: i32,
    pub movetype: i32,
    pub solid: i32,
    pub waterlevel: f32,
    pub watertype: f32,
    pub groundentity: usize,
    pub enemy: usize,
    pub goalentity: usize,
    pub ltime: f32,
    pub gravity: f32,
    pub health: f32,
    pub owner: usize,
    pub model: String,
    pub touch: bool,
}

/// Event fired through the movement callback surface.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum MiniEv {
    Touch(usize, usize),
    Blocked(usize, usize),
}

/// In-memory entity host backed by a `Map`; slot 0 is the world (None).
pub(super) struct Mini {
    pub map: Map,
    pub ents: Vec<Option<MiniEnt>>,
    pub time: f32,
    pub events: Vec<MiniEv>,
    pub sounds: Vec<String>,
}

impl Mini {
    pub(super) fn new(map: Map) -> Self {
        Self {
            map,
            ents: vec![None],
            time: 0.0,
            events: Vec::new(),
            sounds: Vec::new(),
        }
    }

    /// Spawns an entity into a free slot (or a new one) and returns its id.
    pub(super) fn spawn(
        &mut self,
        origin: Vec3,
        mins: Vec3,
        maxs: Vec3,
        solid: i32,
        movetype: i32,
        flags: i32,
        model: &str,
    ) -> usize {
        // Slot 0 is the world; never hand it out.
        let id = self
            .ents
            .iter()
            .skip(1)
            .position(|e| e.is_none())
            .map(|i| i + 1)
            .unwrap_or(self.ents.len());
        let e = MiniEnt {
            origin,
            velocity: Vec3::ZERO,
            avelocity: Vec3::ZERO,
            angles: Vec3::ZERO,
            oldorigin: Vec3::ZERO,
            mins,
            maxs,
            size: maxs - mins,
            absmin: origin + mins,
            absmax: origin + maxs,
            movedir: Vec3::ZERO,
            flags,
            movetype,
            solid,
            waterlevel: 0.0,
            watertype: 0.0,
            groundentity: 0,
            enemy: 0,
            goalentity: 0,
            ltime: 0.0,
            gravity: 0.0,
            health: 100.0,
            owner: 0,
            model: model.to_string(),
            touch: false,
        };
        if id == self.ents.len() {
            self.ents.push(Some(e));
        } else {
            self.ents[id] = Some(e);
        }
        id
    }

    pub(super) fn set_origin(&mut self, id: usize, o: Vec3) {
        if let Some(Some(e)) = self.ents.get_mut(id) {
            e.origin = o;
        }
    }
}

impl TraceWorld for Mini {
    fn map(&self) -> &Map {
        &self.map
    }
    fn len(&self) -> usize {
        self.ents.len()
    }
    fn alive(&self, id: usize) -> bool {
        self.ents.get(id).is_some_and(|e| e.is_some())
    }
    fn origin(&self, id: usize) -> Vec3 {
        self.ents[id].as_ref().map_or(Vec3::ZERO, |e| e.origin)
    }
    fn mins(&self, id: usize) -> Vec3 {
        self.ents[id].as_ref().map_or(Vec3::ZERO, |e| e.mins)
    }
    fn maxs(&self, id: usize) -> Vec3 {
        self.ents[id].as_ref().map_or(Vec3::ZERO, |e| e.maxs)
    }
    fn solid(&self, id: usize) -> i32 {
        self.ents[id].as_ref().map_or(0, |e| e.solid)
    }
    fn owner(&self, id: usize) -> usize {
        self.ents[id].as_ref().map_or(0, |e| e.owner)
    }
    fn brush_model(&self, id: usize) -> Option<usize> {
        let model = &self.ents[id].as_ref()?.model;
        model
            .strip_prefix('*')
            .and_then(|n| n.parse().ok())
            .filter(|&i| i < self.map.models.len())
    }
}

impl Phys for Mini {
    fn num(&self, id: usize, key: &str) -> f32 {
        let Some(Some(e)) = self.ents.get(id) else {
            return 0.0;
        };
        match key {
            "movetype" => e.movetype as f32,
            "solid" => e.solid as f32,
            "flags" => e.flags as f32,
            "waterlevel" => e.waterlevel,
            "watertype" => e.watertype,
            "ltime" => e.ltime,
            "gravity" => e.gravity,
            "health" => e.health,
            "groundentity" => e.groundentity as f32,
            "owner" => e.owner as f32,
            _ => 0.0,
        }
    }
    fn vec(&self, id: usize, key: &str) -> Vec3 {
        let Some(Some(e)) = self.ents.get(id) else {
            return Vec3::ZERO;
        };
        match key {
            "origin" => e.origin,
            "velocity" => e.velocity,
            "avelocity" => e.avelocity,
            "angles" => e.angles,
            "oldorigin" => e.oldorigin,
            "mins" => e.mins,
            "maxs" => e.maxs,
            "size" => e.size,
            "absmin" => e.absmin,
            "absmax" => e.absmax,
            "movedir" => e.movedir,
            _ => Vec3::ZERO,
        }
    }
    fn set_num(&mut self, id: usize, key: &str, v: f32) {
        let Some(Some(e)) = self.ents.get_mut(id) else {
            return;
        };
        match key {
            "movetype" => e.movetype = v as i32,
            "solid" => e.solid = v as i32,
            "flags" => e.flags = v as i32,
            "waterlevel" => e.waterlevel = v,
            "watertype" => e.watertype = v,
            "ltime" => e.ltime = v,
            "gravity" => e.gravity = v,
            "health" => e.health = v,
            "groundentity" => e.groundentity = v as usize,
            "owner" => e.owner = v as usize,
            _ => {}
        }
    }
    fn set_vec(&mut self, id: usize, key: &str, v: Vec3) {
        let Some(Some(e)) = self.ents.get_mut(id) else {
            return;
        };
        match key {
            "origin" => e.origin = v,
            "velocity" => e.velocity = v,
            "avelocity" => e.avelocity = v,
            "angles" => e.angles = v,
            "oldorigin" => e.oldorigin = v,
            "mins" => e.mins = v,
            "maxs" => e.maxs = v,
            "size" => e.size = v,
            "absmin" => e.absmin = v,
            "absmax" => e.absmax = v,
            "movedir" => e.movedir = v,
            _ => {}
        }
    }
    fn set_ent(&mut self, id: usize, key: &str, v: usize) {
        let Some(Some(e)) = self.ents.get_mut(id) else {
            return;
        };
        match key {
            "groundentity" => e.groundentity = v,
            "enemy" => e.enemy = v,
            "goalentity" => e.goalentity = v,
            "owner" => e.owner = v,
            _ => {}
        }
    }
    fn ent_num(&self, id: usize, key: &str) -> usize {
        let Some(Some(e)) = self.ents.get(id) else {
            return 0;
        };
        match key {
            "groundentity" => e.groundentity,
            "owner" => e.owner,
            "enemy" => e.enemy,
            "goalentity" => e.goalentity,
            _ => 0,
        }
    }
    fn has_fn(&self, id: usize, key: &str) -> bool {
        self.ents
            .get(id)
            .and_then(|e| e.as_ref())
            .is_some_and(|e| key == "touch" && e.touch)
    }
    fn time(&self) -> f32 {
        self.time
    }
    fn random01(&mut self) -> f32 {
        // Cheap deterministic mix so the value varies per entity/time without
        // any global RNG.
        let h = (self.time.to_bits() as u64) ^ 0x2545F4914F6CDD1D;
        ((h.wrapping_mul(0x9E3779B97F4A7C15) >> 33) as f32) / (1u64 << 32) as f32
    }
    fn sound(&mut self, name: &str, _origin: Vec3, _volume: f32, _attenuation: f32) {
        self.sounds.push(name.to_string());
    }
    fn touch(&mut self, a: usize, b: usize) {
        self.events.push(MiniEv::Touch(a, b));
    }
    fn blocked(&mut self, pusher: usize, blocker: usize) {
        self.events.push(MiniEv::Blocked(pusher, blocker));
    }
}
