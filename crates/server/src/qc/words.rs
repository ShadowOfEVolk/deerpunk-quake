//! Edict words share the exact representation used by global registers.
use super::types::{FieldDef, FieldRef, FunctionIndex, QcString, Value, VmScalarType, VmType};
use std::{collections::HashMap, num::NonZeroU64, sync::Arc};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(super) struct Word(pub u32);

const DYNAMIC: u32 = 1 << 31;

pub(super) struct Pool {
    schema: Vec<VmScalarType>,
    text: Arc<[u8]>,
    dynamic: Vec<QcString>,
    ids: HashMap<QcString, u32>,
}

impl Pool {
    pub fn new(defs: &[FieldDef], width: usize, text: Arc<[u8]>) -> Self {
        let mut schema = vec![VmScalarType::Float; width];
        for def in defs {
            if let VmType::Scalar(ty) = def.type_ {
                if ty != VmScalarType::Void {
                    schema[def.offset as usize] = ty;
                }
            }
        }
        Self {
            schema,
            text,
            dynamic: Vec::new(),
            ids: HashMap::new(),
        }
    }

    pub fn bytes(&self, raw: u32) -> Option<&[u8]> {
        if raw == 0 {
            return None;
        }
        if raw >= DYNAMIC {
            return self.dynamic.get((raw - DYNAMIC) as usize)?.as_bytes();
        }
        let tail = self.text.get(raw as usize..)?;
        Some(&tail[..tail.iter().position(|&b| b == 0)?])
    }

    pub fn string_value(&self, raw: u32) -> QcString {
        if raw >= DYNAMIC {
            return self
                .dynamic
                .get((raw - DYNAMIC) as usize)
                .cloned()
                .unwrap_or(QcString::NULL);
        }
        self.bytes(raw)
            .map_or(QcString::NULL, QcString::from_bytes_without_nul)
    }

    pub fn string(&self, Word(raw): Word) -> &str {
        self.bytes(raw)
            .and_then(|s| std::str::from_utf8(s).ok())
            .unwrap_or_default()
    }

    pub fn encode(&mut self, value: Value) -> Word {
        Word(match value {
            Value::Void => 0,
            Value::Float(f) => f.to_bits(),
            Value::Entity(e) => e.map_or(0, |n| n.get() as u32),
            Value::Function(i) => i.0 as u32,
            Value::Field(f) => f.offset.into(),
            Value::String(s) if s.as_bytes().is_none() => 0,
            Value::String(s) => *self.ids.entry(s.clone()).or_insert_with(|| {
                let id = DYNAMIC | self.dynamic.len() as u32;
                self.dynamic.push(s);
                id
            }),
            Value::Vector(_) => unreachable!("vector must be split into three words"),
        })
    }

    pub fn decode(&self, index: usize, Word(raw): Word) -> Value {
        match self
            .schema
            .get(index)
            .copied()
            .unwrap_or(VmScalarType::Float)
        {
            VmScalarType::Float | VmScalarType::Void => Value::Float(f32::from_bits(raw)),
            VmScalarType::String => Value::String(self.string_value(raw)),
            VmScalarType::Entity => Value::Entity(NonZeroU64::new(raw.into())),
            VmScalarType::Function => Value::Function(FunctionIndex(raw as i32)),
            VmScalarType::FieldRef => Value::Field(FieldRef { offset: raw as u16 }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strings_use_program_offsets_and_map_local_handles() {
        let mut a = Pool::new(&[], 0, Arc::from(&b"\0world\0"[..]));
        let b = Pool::new(&[], 0, Arc::from(&b"\0player\0"[..]));
        assert_eq!(a.string(Word(1)), "world");
        assert_eq!(b.string(Word(1)), "player");
        assert_eq!(a.string(Word(3)), "rld");
        let bytes = Value::String(QcString::from_bytes_without_nul(b"\xffgold"));
        let word = a.encode(bytes.clone());
        assert_eq!(a.encode(bytes), word);
        assert_eq!(a.bytes(word.0), Some(&b"\xffgold"[..]));
        assert!(b.bytes(word.0).is_none());
        assert_ne!(a.encode(Value::String(QcString::new(""))), Word(0));
    }
}
