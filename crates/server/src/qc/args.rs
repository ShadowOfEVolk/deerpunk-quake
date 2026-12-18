//! Each argument occupies three global words, even a scalar. Snapshot the
//! active slots before a builtin mutates engine globals.
use super::types::{EntityRef, FieldRef, QcString};
use super::words::Pool;
use anyhow::{ensure, Context, Result};

pub(super) struct BuiltinArgs {
    slots: [[u32; 3]; 8],
    argc: usize,
}

impl BuiltinArgs {
    pub(super) fn new(words: &[u32], argc: usize) -> Result<Self> {
        ensure!(
            argc <= 8 && words.len() >= argc * 3,
            "bad builtin argument count {argc}"
        );
        let mut slots = [[0; 3]; 8];
        for (slot, src) in slots.iter_mut().zip(words[..argc * 3].chunks_exact(3)) {
            slot.copy_from_slice(src);
        }
        Ok(Self { slots, argc })
    }
    fn slot(&self, i: usize) -> Result<[u32; 3]> {
        self.slots[..self.argc]
            .get(i)
            .copied()
            .with_context(|| format!("missing builtin argument {i}"))
    }
    pub fn float(&self, i: usize) -> Result<f32> {
        Ok(f32::from_bits(self.slot(i)?[0]))
    }
    pub fn vector(&self, i: usize) -> Result<glam::Vec3> {
        Ok(glam::Vec3::from_array(self.slot(i)?.map(f32::from_bits)))
    }
    pub fn entity(&self, i: usize) -> Result<EntityRef> {
        Ok(std::num::NonZeroU64::new(self.slot(i)?[0].into()))
    }
    pub fn field(&self, i: usize) -> Result<FieldRef> {
        Ok(FieldRef {
            offset: self.slot(i)?[0].try_into()?,
        })
    }
    pub fn string(&self, pool: &Pool, i: usize) -> Result<QcString> {
        Ok(pool.string_value(self.slot(i)?[0]))
    }
    pub fn string_bytes<'a>(&self, pool: &'a Pool, i: usize) -> Result<Option<&'a [u8]>> {
        Ok(pool.bytes(self.slot(i)?[0]))
    }
}

#[test]
fn vector_after_scalar_uses_the_next_parameter_slot() {
    let args = BuiltinArgs::new(
        &[7, 0, 0, 1f32.to_bits(), 2f32.to_bits(), 3f32.to_bits()],
        2,
    )
    .unwrap();
    assert_eq!(args.entity(0).unwrap().unwrap().get(), 7);
    assert_eq!(args.vector(1).unwrap(), glam::Vec3::new(1., 2., 3.));
    assert!(args.float(2).is_err());
    assert!(BuiltinArgs::new(&[0; 5], 2).is_err());
}
