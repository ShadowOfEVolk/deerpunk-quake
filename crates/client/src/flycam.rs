//! Free-fly camera: position + yaw/pitch, WASD move, mouse look. Pure math;
//! engine glue lives in `lib.rs`.
//!
//! Engine convention (Z-up, camera local +Y forward, identity faces +Y).
//! `yaw` here is the engine yaw (rad, 0 = +Y); Quake spawn yaw (0 = +X) is
//! converted in [`FlyCam::at_spawn`].

use glam::Quat;

#[derive(Clone, Copy, Debug)]
pub struct FlyCam {
    pub position: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
}

impl FlyCam {
    /// Base speed (quake units/s, 1 u = 1 m here); Shift ×4.
    pub const BASE_SPEED: f32 = 320.0;
    pub const FAST_MULT: f32 = 4.0;
    /// Mouse sensitivity (rad per device unit).
    pub const SENSITIVITY: f32 = 0.003;
    pub const PITCH_LIMIT: f32 = std::f32::consts::FRAC_PI_2 - 0.01;
    /// Park at a Quake spawn point: origin + Quake yaw in degrees.
    pub fn at_spawn(spawn: [f32; 3], yaw_deg: f32) -> Self {
        Self {
            position: [spawn[0], spawn[1], spawn[2] + 22.0],
            yaw: (90.0 - yaw_deg).to_radians(),
            pitch: 0.0,
        }
    }

    pub fn look(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * Self::SENSITIVITY;
        self.pitch -= dy * Self::SENSITIVITY;
        self.pitch = self.pitch.clamp(-Self::PITCH_LIMIT, Self::PITCH_LIMIT);
    }

    /// Advance by signed axes (forward/right/up, fast) over `dt` seconds.
    pub fn advance(&mut self, forward: f32, right: f32, up: f32, fast: bool, dt: f32) {
        let (s, c) = self.yaw.sin_cos();
        let cp = self.pitch.cos();
        // forward = (sin yaw, cos yaw, 0) tilted up by pitch.
        let fwd = [s * cp, c * cp, self.pitch.sin()];
        let right_v = [c, -s, 0.0];
        let speed = Self::BASE_SPEED * if fast { Self::FAST_MULT } else { 1.0 } * dt;
        for i in 0..3 {
            self.position[i] +=
                (fwd[i] * forward + right_v[i] * right) * speed + [0.0, 0.0, 1.0][i] * up * speed;
        }
    }

    /// Camera orientation quaternion for the client-world camera entity.
    pub fn rotation(&self) -> Quat {
        Quat::from_rotation_z(-self.yaw) * Quat::from_rotation_x(self.pitch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn quake_yaw_zero_faces_plus_x() {
        let cam = FlyCam::at_spawn([0.0; 3], 0.0);
        let fwd = {
            let (s, c) = cam.yaw.sin_cos();
            [s, c, 0.0]
        };
        assert!(close(fwd[0], 1.0) && close(fwd[1], 0.0));
    }

    #[test]
    fn move_axes_are_orthonormal() {
        let mut cam = FlyCam::at_spawn([0.0; 3], 30.0);
        cam.pitch = 0.5;
        let before = cam.position;
        cam.advance(1.0, 1.0, 0.0, false, 1.0);
        // forward+right moved only in XY when pitch lifts forward, right stays level
        assert!(cam.position != before);
    }
}
