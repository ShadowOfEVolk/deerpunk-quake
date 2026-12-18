//! Real QuakeC lift, driven by the same timed commands as client prediction.
use super::{Map, Runtime, Value, PLAYER};
use deerpunk_engine_common::network::UserCmd;
use glam::Vec3;
use quake_common::{game::unpack_cmd, predict::Prediction, Vfs};

#[test]
#[ignore = "requires the original e1m1 and progs.dat in QUAKE_ID1"]
fn plat_ride_matches_prediction_with_delayed_ack() {
    let id1 = std::env::var("QUAKE_ID1").unwrap();
    let vfs = Vfs::open(std::path::Path::new(&id1)).unwrap();
    let mut rt = Runtime::load(&vfs.read("progs.dat").unwrap()).unwrap();
    let bsp = vfs.read("maps/e1m1.bsp").unwrap();
    let palette = vfs.read("gfx/palette.lmp").unwrap();
    let client_map = Map::parse(&bsp, &palette).unwrap();
    rt.start(Map::parse(&bsp, &palette).unwrap(), "e1m1", 0.0)
        .unwrap();
    let plat = (2..rt.host.len())
        .find(|&i| rt.host.string_field(i, "model") == "*22")
        .unwrap();
    rt.host.set(
        PLAYER,
        "origin",
        Value::Vector(Vec3::new(792., 512., -290.)),
    );
    rt.host.set(PLAYER, "velocity", Value::Vector(Vec3::ZERO));
    let mut cmd = UserCmd {
        duration_us: 16_667,
        ..Default::default()
    };
    let dt = cmd.duration_secs();
    let start = (0..30)
        .find_map(|_| {
            let frame = rt.tick(&unpack_cmd(&cmd), dt).unwrap();
            (frame.ground_model == 22 && rt.host.v(plat, "velocity").z > 0.).then_some(frame)
        })
        .expect("the real lift should start under the player");

    // Use the same solid submodel for horizontal travel and descent in the shaft.
    let mut baseline = start;
    for direction in [Vec3::Z, Vec3::X, -Vec3::X, -Vec3::Z] {
        if direction != Vec3::Z {
            rt.host
                .set(plat, "velocity", Value::Vector(direction * 60.));
            baseline = rt.tick(&unpack_cmd(&cmd), dt).unwrap();
        }
        baseline.ack = 0;
        let mut states = vec![baseline];
        let mut prediction = Prediction::default();
        for seq in 1..=12u32 {
            cmd.sequence = seq;
            let mut frame = rt.tick(&unpack_cmd(&cmd), dt).unwrap();
            frame.ack = seq;
            let ack = &states[seq.saturating_sub(3) as usize];
            let eye = prediction.update(&client_map, ack, seq + 1, |id| {
                Some(UserCmd {
                    sequence: id,
                    ..cmd
                })
            });
            assert_eq!(frame.ground_model, 22);
            let (model, floor) = prediction.ground_brush().unwrap();
            assert_eq!(model, 22);
            assert!(Vec3::from(floor).distance(rt.host.v(plat, "origin")) < 0.01);
            assert!(
                Vec3::from(eye).distance(frame.eye.into()) < 0.01,
                "{direction} tick {seq}: predicted {eye:?}, server {:?}",
                frame.eye
            );
            states.push(frame);
        }
        baseline = states.pop().unwrap();
        let travel = Vec3::from(baseline.eye) - Vec3::from(states[0].eye);
        assert!(travel.dot(direction) > 10., "{direction}: {travel}");
    }
}
