//! Server-only VM words. A Flecs table change can relocate every row, so
//! pointers are valid for one access only, never across another SDK call.
use super::words::Word;
use deerpunk_engine_sdk::EngineApi;
use std::mem::{align_of, size_of_val};

pub(super) struct Fields {
    api: Option<&'static EngineApi>,
    comp: u64,
    pub(super) layout: Option<deerpunk_engine_common::layout_meta::LayoutMeta>,
    slots: Vec<Option<u64>>,
    scratch: Box<[Word]>,
    // Standalone simulation tests have no engine world.
    local: Vec<Word>,
}

impl Fields {
    pub(super) fn new(
        api: Option<&'static EngineApi>,
        width: usize,
        defs: &[super::types::FieldDef],
    ) -> anyhow::Result<Self> {
        let scratch = vec![Word::default(); width].into_boxed_slice();
        let (comp, layout) = if let Some(api) = api {
            let layout = super::schema::layout(defs, width)?;
            anyhow::ensure!(
                layout.size as usize == size_of_val(&*scratch)
                    && layout.align as usize == align_of::<Word>(),
                "QuakeFields layout mismatch"
            );
            let comp = super::field_inspect::register(api, &layout, defs)?;
            (comp, Some(layout))
        } else {
            (0, None)
        };
        Ok(Self {
            api,
            comp,
            layout,
            slots: Vec::new(),
            scratch,
            local: Vec::new(),
        })
    }

    pub(super) fn allocate(&mut self, slot: usize) {
        if slot >= self.slots.len() {
            self.slots.resize(slot + 1, None);
        }
        let id = if let Some(api) = self.api {
            let id = api.world.spawn();
            api.world.set_raw(
                id,
                self.comp,
                self.scratch.as_ptr().cast(),
                size_of_val(&*self.scratch),
            );
            id
        } else {
            let width = self.scratch.len();
            self.local.resize(self.slots.len() * width, Word::default());
            self.local[slot * width..(slot + 1) * width].fill(Word::default());
            slot as u64
        };
        self.slots[slot] = Some(id);
    }

    pub(super) fn remove(&mut self, slot: usize) {
        if let Some(id) = self.slots[slot].take() {
            if let Some(api) = self.api {
                api.world.destroy(id);
            }
        }
    }

    pub(super) fn entity(&self, slot: usize) -> Option<u64> {
        self.slots.get(slot).copied().flatten()
    }

    pub(super) fn read(&self, slot: usize, index: usize) -> Word {
        let Some(id) = self.entity(slot) else {
            return Word::default();
        };
        if index >= self.scratch.len() {
            return Word::default();
        }
        let Some(api) = self.api else {
            return self.local[slot * self.scratch.len() + index];
        };
        let ptr = api
            .world
            .get_raw(id, self.comp)
            .expect("live edict missing QuakeFields");
        // SAFETY: the registered row contains exactly scratch.len() POD words.
        unsafe { ptr.cast::<Word>().add(index).read_unaligned() }
    }

    pub(super) fn write(&mut self, slot: usize, index: usize, word: Word) {
        let Some(id) = self.entity(slot) else { return };
        if index >= self.scratch.len() {
            return;
        }
        if let Some(api) = self.api {
            let ptr = api
                .world
                .get_raw(id, self.comp)
                .expect("live edict missing QuakeFields");
            // SAFETY: server thread exclusively owns this private component;
            // world_get returns Flecs storage. No structural operation intervenes.
            unsafe {
                ptr.cast_mut()
                    .cast::<Word>()
                    .add(index)
                    .write_unaligned(word)
            };
        } else {
            self.local[slot * self.scratch.len() + index] = word;
        }
    }

    pub(super) fn rebind(&mut self, slot: usize, new_id: u64) {
        let api = self.api.expect("prefab requires server world");
        let old = self.slots[slot].expect("live edict");
        let ptr = api
            .world
            .get_raw(old, self.comp)
            .expect("live edict missing QuakeFields");
        let size = size_of_val(&*self.scratch);
        // SAFETY: copy the entire row before set_raw can move the source table.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), self.scratch.as_mut_ptr().cast(), size)
        };
        api.world
            .set_raw(new_id, self.comp, self.scratch.as_ptr().cast(), size);
        self.scratch.fill(Word::default());
        self.slots[slot] = Some(new_id);
        api.world.destroy(old);
    }
}

impl Drop for Fields {
    fn drop(&mut self) {
        if let Some(api) = self.api {
            for &id in self.slots.iter().flatten() {
                if api.world.is_alive(id) {
                    api.world.destroy(id);
                }
            }
        }
    }
}
