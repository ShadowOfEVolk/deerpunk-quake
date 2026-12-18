//! QC VM runtime: loads `progs.dat` against the Quake 1 (`progdefs.q1`) defs
//! and executes the engine callbacks the server needs.
//!
//! Execution limits are the qcvm interpreter's vanilla-compatible defaults
//! (`MAX_OPS_SINGLE_CALL` = 100k statements per call, `MAX_CALL_DEPTH` = 32),
//! which turn runaway loops into errors instead of hangs.

use std::io::Cursor;

use qcvm::{Backend, QcString, QcVm, VmOptions};
use qcvm_defs_quake1::Quake1;

mod builtins;
mod field_inspect;
mod fields;
mod host;
mod mirror;
mod motion;
mod schema;
mod simulation;
mod words;

use host::Host;

pub(crate) struct Runtime {
    vm: QcVm,
    api: Option<&'static deerpunk_engine_sdk::EngineApi>,
    host: Host,
    mirrors: Vec<Option<mirror::Mirror>>,
    /// Spawn parms (`parm1..parm16`) handed to the player on connect; written
    /// by `SetNewParms` on a fresh game and `SetChangeParms` on level change
    /// or death restart (vanilla `spawn_parms`).
    parms: [f32; 16],
    transition: String,
    /// Level data retained for the same-map respawn that follows a death
    /// (`restart`): non-world entity key/value blocks.
    map_name: String,
    map_entities: Vec<Vec<(String, String)>>,
    /// Engine `time` when the player's `deadflag` reached `DEAD_DEAD`;
    /// negative while alive. Drives the single-player respawn delay.
    dead_since: f32,
    /// Whether the local player has been spawned this level
    /// (`ClientConnect` + `PutClientInServer` have run).
    player_spawned: bool,
}

impl Runtime {
    /// Loads and CRC-checks `progs.dat` (rejects anything not compiled against
    /// `progdefs.q1`, i.e. corrupt or foreign data) and prepares the VM.
    #[cfg(test)]
    pub(crate) fn load(bytes: &[u8]) -> anyhow::Result<Self> {
        Self::with_api(bytes, None)
    }

    pub(crate) fn with_api(
        bytes: &[u8],
        api: Option<&'static deerpunk_engine_sdk::EngineApi>,
    ) -> anyhow::Result<Self> {
        let mut vm = QcVm::load_with_options(
            Cursor::new(bytes),
            &Quake1,
            VmOptions {
                backend: Backend::Interpreter,
                cache_builtins: true,
                ..VmOptions::default()
            },
        )?;
        let host = Host::with_api(&vm, api)?;
        vm.add_host_globals(host.host_global_offsets());
        vm.prepare()?;
        Ok(Self {
            vm,
            api,
            host,
            mirrors: Vec::new(),
            parms: [0.0; 16],
            transition: String::new(),
            map_name: String::new(),
            map_entities: Vec::new(),
            dead_since: -1.0,
            player_spawned: false,
        })
    }

    /// Runs the actual QuakeC `SetNewParms` and reads the resulting
    /// `parm1..parm16` spawn parms (`parms[1]` = health, `parms[3]` = shells).
    pub(crate) fn new_parms(&mut self) -> anyhow::Result<[f32; 16]> {
        self.vm
            .run(&mut self.host, QcString::new("SetNewParms"), ())?
            .get::<()>()?;
        let mut parms = [0.0; 16];
        for (i, parm) in parms.iter_mut().enumerate() {
            *parm = self.host.float_global(&format!("parm{}", i + 1))?;
        }
        Ok(parms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Opt-in: needs a real id1 directory (e.g. Quake 1.06) in `QUAKE_ID1`.
    /// Checks that the real `progs.dat` loads, runs the real `SetNewParms`,
    /// and produces healthy spawn parms.
    #[test]
    fn real_progs_new_parms() {
        let Ok(id1) = std::env::var("QUAKE_ID1") else {
            eprintln!("skipping: QUAKE_ID1 not set");
            return;
        };
        let vfs = match quake_common::Vfs::open(std::path::Path::new(&id1)) {
            Ok(v) => v,
            Err(e) => panic!("QUAKE_ID1 unusable: {e}"),
        };
        let progs = vfs.read("progs.dat").expect("progs.dat in id1");
        let mut rt = Runtime::load(&progs).expect("load real progs.dat");
        let parms = rt.new_parms().expect("SetNewParms");
        assert_eq!(parms[1], 100.0, "health: {}", parms[1]);
        assert_eq!(parms[3], 25.0, "shells: {}", parms[3]);
        for (i, parm) in parms.iter().enumerate() {
            assert!(parm.is_finite(), "parm{}: {parm}", i + 1);
        }
    }

    /// Corrupt or foreign data must fail to load, not run.
    #[test]
    fn invalid_progs_rejected() {
        assert!(Runtime::load(b"definitely not a progs.dat").is_err());

        let id1 = match std::env::var("QUAKE_ID1") {
            Ok(p) => p,
            Err(_) => {
                eprintln!("partial: QUAKE_ID1 not set, garbage-only case checked");
                return;
            }
        };
        let mut progs = quake_common::Vfs::open(std::path::Path::new(&id1))
            .expect("id1")
            .read("progs.dat")
            .expect("progs.dat");
        // Zero the progdefs CRC (header offset 4): valid progs.dat, wrong CRC.
        progs[4..8].fill(0);
        assert!(Runtime::load(&progs).is_err(), "CRC must be checked");
    }
}
