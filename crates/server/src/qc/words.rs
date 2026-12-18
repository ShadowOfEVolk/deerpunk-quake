//! Untagged 32-bit scalar words for Flecs. The meaning of a word comes from
//! the schema built from the progs' field defs, not from a tag; vector fields
//! occupy three float words.
use qcvm::{FieldDef, FieldRef, Function, FunctionIndex, QcString, Value, VmScalarType, VmType};
use std::{collections::HashMap, num::NonZeroU64};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(super) struct Word(pub u32);

/// Words at or above this mark route through the pool (large entity handles,
/// host functions); raw QuakeC scalars never need it.
const POOL_BASE: u32 = 0x8000_0000;

#[derive(Default)]
pub(super) struct Pool {
    /// Scalar type per word index; slots past the defs decode as floats.
    schema: Vec<VmScalarType>,
    strings: Vec<QcString>,
    ids: HashMap<QcString, u32>,
    // Host callbacks and handles outside the raw scalar range.
    indirect: Vec<Value>,
}

impl Pool {
    pub fn new(defs: &[FieldDef], width: usize) -> Self {
        let mut schema = Vec::with_capacity(width);
        for def in defs {
            let span = if def.type_ == VmType::Vector { 3 } else { 1 };
            let end = def.offset as usize + span;
            if end > schema.len() {
                schema.resize(end, VmScalarType::Float);
            }
            match def.type_ {
                VmType::Vector => {
                    schema[def.offset as usize..end].fill(VmScalarType::Float);
                }
                VmType::Scalar(ty) => schema[def.offset as usize] = ty,
            }
        }
        schema.resize(width, VmScalarType::Float);
        let mut pool = Pool {
            schema,
            ..Default::default()
        };
        // String id 0 is the null string.
        pool.strings.push(QcString::NULL);
        pool
    }

    pub fn encode(&mut self, value: Value) -> Word {
        match value {
            Value::Void => Word(0),
            Value::Float(f) => Word(f.to_bits()),
            Value::Entity(e) => match e {
                None => Word(0),
                Some(n) if n.get() < POOL_BASE as u64 => Word(n.get() as u32),
                // Handles that cannot be told apart from a pooled word.
                Some(n) => Word(self.pool(Value::Entity(Some(n)))),
            },
            Value::Function(Function::Index(i)) => Word(i.0 as u32),
            Value::Function(Function::Host(f)) => {
                Word(self.pool(Value::Function(Function::Host(f))))
            }
            Value::Field(f) => Word(u32::from(f.offset)),
            Value::String(s) if s.as_bytes().is_none() => Word(0),
            Value::String(s) => Word(*self.ids.entry(s.clone()).or_insert_with(|| {
                let id = self.strings.len() as u32;
                self.strings.push(s);
                id
            })),
            Value::Vector(_) => unreachable!("vectors must be split into scalar words"),
        }
    }

    fn pool(&mut self, value: Value) -> u32 {
        POOL_BASE
            + self
                .indirect
                .iter()
                .position(|v| *v == value)
                .unwrap_or_else(|| {
                    self.indirect.push(value);
                    self.indirect.len() - 1
                }) as u32
    }

    pub fn decode(&self, index: usize, Word(raw): Word) -> Value {
        match self
            .schema
            .get(index)
            .copied()
            .unwrap_or(VmScalarType::Float)
        {
            VmScalarType::String => Value::String(
                self.strings
                    .get(raw as usize)
                    .cloned()
                    .unwrap_or(QcString::NULL),
            ),
            VmScalarType::Entity => match raw {
                0 => Value::Entity(None),
                r if r < POOL_BASE => Value::Entity(NonZeroU64::new(r as u64)),
                // shortcut: a raw handle in [POOL_BASE, u32::MAX] becomes pooled, but no real server reaches those edict ids
                r => self
                    .indirect
                    .get((r - POOL_BASE) as usize)
                    .cloned()
                    .unwrap_or(Value::Void),
            },
            VmScalarType::Function => {
                let pooled = raw >= POOL_BASE && ((raw - POOL_BASE) as usize) < self.indirect.len();
                if pooled {
                    self.indirect[(raw - POOL_BASE) as usize].clone()
                } else {
                    Value::Function(Function::Index(FunctionIndex(raw as i32)))
                }
            }
            VmScalarType::FieldRef => Value::Field(FieldRef { offset: raw as u16 }),
            // Float, Void and unknown scalar types behave as raw float words.
            _ => Value::Float(f32::from_bits(raw)),
        }
    }

    pub fn string(&self, Word(raw): Word) -> &str {
        self.strings
            .get(raw as usize)
            .and_then(|s| s.as_bytes())
            .and_then(|b| std::str::from_utf8(b).ok())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use std::sync::Arc;

    fn defs() -> Vec<FieldDef> {
        [
            ("float_one", VmType::Scalar(VmScalarType::Float), 0),
            ("entity_one", VmType::Scalar(VmScalarType::Entity), 1),
            ("origin", VmType::Vector, 2),
            ("s_string", VmType::Scalar(VmScalarType::String), 5),
            ("think", VmType::Scalar(VmScalarType::Function), 6),
            ("other_field", VmType::Scalar(VmScalarType::FieldRef), 7),
        ]
        .into_iter()
        .map(|(name, type_, offset)| FieldDef {
            type_,
            offset,
            name: QcString::new(name),
        })
        .collect()
    }

    #[test]
    fn scalar_roundtrip_preserves_quake_bytes_and_nulls() {
        let mut pool = Pool::new(&defs(), 9);
        let unset = pool.encode(Value::Void);
        assert_eq!(pool.decode(0, unset), Value::Float(0.0));
        let cases = [
            (0, Value::Float(-12.5)),
            (1, Value::Entity(None)),
            (1, Value::Entity(NonZeroU64::new(7))),
            (6, Value::Function(Function::Index(FunctionIndex(-7)))),
            (7, Value::Field(FieldRef { offset: 42 })),
            (5, Value::String(QcString::NULL)),
            (5, Value::String(QcString::new(""))),
            (
                5,
                Value::String(QcString::from_bytes_without_nul(b"\xffgold")),
            ),
        ];
        for (index, value) in cases {
            let word = pool.encode(value.clone());
            assert_eq!(pool.decode(index, word), value, "index {index}");
            assert_eq!(pool.encode(value), word, "encode is stable");
        }
    }

    #[test]
    fn vector_aliases_share_float_words() {
        let mut pool = Pool::new(&defs(), 9);
        let components = Vec3::new(1.0, -2.5, 3.0).to_array();
        let mut words = [Word::default(); 3];
        for (i, w) in words.iter_mut().enumerate() {
            *w = pool.encode(Value::Float(components[i]));
            assert_eq!(pool.decode(2 + i, *w), Value::Float(components[i]));
        }
    }

    #[test]
    fn zero_words_decode_as_typed_zeroes() {
        let pool = Pool::new(&defs(), 9);
        assert_eq!(pool.decode(0, Word(0)), Value::Float(0.0));
        assert_eq!(pool.decode(1, Word(0)), Value::Entity(None));
        assert_eq!(pool.decode(5, Word(0)), Value::String(QcString::NULL));
        assert_eq!(
            pool.decode(6, Word(0)),
            Value::Function(Function::Index(FunctionIndex::NULL))
        );
        assert_eq!(pool.string(Word(0)), "");
        // Slots past the defs act as floats.
        assert_eq!(pool.decode(8, Word(0)), Value::Float(0.0));
    }

    #[test]
    fn pooled_words_roundtrip() {
        let mut pool = Pool::new(&defs(), 9);
        let big = Value::Entity(NonZeroU64::new(u64::MAX));
        let big_word = pool.encode(big.clone());
        assert!(big_word.0 >= POOL_BASE);
        assert_eq!(pool.decode(1, big_word), big);
        assert_eq!(pool.encode(big), big_word, "pool is stable");

        let host = Value::Function(Function::Host(Arc::new(TestFn)));
        let word = pool.encode(host.clone());
        assert!(word.0 >= POOL_BASE);
        assert_eq!(pool.decode(6, word), host);
        assert_eq!(pool.encode(host), word, "pool is stable");
        // A raw negative index never collides with a live pool entry.
        let neg = pool.encode(Value::Function(Function::Index(FunctionIndex(-7))));
        assert_eq!(
            pool.decode(6, neg),
            Value::Function(Function::Index(FunctionIndex(-7)))
        );
    }

    #[derive(Debug, PartialEq)]
    struct TestFn;

    impl qcvm::userdata::QcType for TestFn {
        fn type_(&self) -> qcvm::Type {
            qcvm::Type::Function
        }
        fn is_null(&self) -> bool {
            false
        }
    }

    impl qcvm::userdata::ErasedFunction for TestFn {
        fn dyn_signature(&self) -> anyhow::Result<&qcvm::Signature> {
            anyhow::bail!("not callable")
        }
        fn dyn_call<'a, 'b>(
            &'a self,
            _context: qcvm::userdata::FnCall<'b>,
        ) -> anyhow::Result<Value> {
            Ok(Value::Void)
        }
    }

    #[test]
    fn strings_intern_with_distinct_null_and_empty() {
        let mut pool = Pool::new(&defs(), 9);
        let null = pool.encode(Value::String(QcString::NULL));
        let empty = pool.encode(Value::String(QcString::new("")));
        assert_eq!(null, Word(0));
        assert_ne!(empty, Word(0));
        assert_eq!(pool.encode(Value::String(QcString::new(""))), empty);
        assert_eq!(pool.string(empty), "");
        let gold = pool.encode(Value::String(QcString::new("gold")));
        assert_eq!(pool.string(gold), "gold");
    }
}
