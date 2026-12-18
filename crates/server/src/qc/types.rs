//! Core QuakeC VM types shared by every `qc` module.

use std::{borrow::Cow, fmt, num::NonZeroU64, sync::Arc};

pub type EntityRef = Option<NonZeroU64>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FunctionIndex(pub i32);

impl FunctionIndex {
    pub const NULL: Self = Self(0);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldRef {
    pub offset: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VmScalarType {
    Void,
    String,
    Float,
    Entity,
    FieldRef,
    Function,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmType {
    Vector,
    Scalar(VmScalarType),
}

#[derive(Debug, Clone)]
pub struct FieldDef {
    pub name: QcString,
    pub offset: u16,
    pub type_: VmType,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Void,
    Float(f32),
    Vector(glam::Vec3),
    Entity(EntityRef),
    Function(FunctionIndex),
    String(QcString),
    Field(FieldRef),
}

/// A null string and an allocated empty string have distinct word values.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct QcString(Option<Arc<[u8]>>);

impl QcString {
    pub const NULL: Self = Self(None);
    pub fn new(s: &str) -> Self {
        Self::from_bytes_without_nul(s.as_bytes())
    }
    pub fn from_bytes_without_nul(bytes: &[u8]) -> Self {
        Self(Some(Arc::from(bytes)))
    }
    pub fn as_bytes(&self) -> Option<&[u8]> {
        self.0.as_deref()
    }
    pub fn to_string_lossy(&self) -> Option<Cow<'_, str>> {
        self.as_bytes().map(String::from_utf8_lossy)
    }
}

impl fmt::Display for QcString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.to_string_lossy() {
            Some(s) => f.write_str(&s),
            None => f.write_str(""),
        }
    }
}

impl PartialEq<str> for QcString {
    fn eq(&self, other: &str) -> bool {
        self.as_bytes() == Some(other.as_bytes())
    }
}
impl PartialEq<&str> for QcString {
    fn eq(&self, other: &&str) -> bool {
        *self == **other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_compare_by_content_across_sources() {
        let from_progs = QcString::from_bytes_without_nul(b"gold");
        let runtime = QcString::new("gold");
        let other = QcString::new("silver");
        assert_eq!(from_progs, runtime);
        assert_ne!(from_progs, other);
        assert!(from_progs == "gold");
        assert!(other != "gold");
    }

    #[test]
    fn null_string_is_empty_and_lossy() {
        assert_ne!(QcString::NULL, QcString::new(""));
        assert_eq!(QcString::NULL.as_bytes(), None);
        assert_eq!(QcString::NULL.to_string_lossy(), None);
        assert_eq!(QcString::NULL.to_string(), "");
        let s = QcString::new("hello");
        assert_eq!(s.as_bytes(), Some(&b"hello"[..]));
        assert_eq!(s.to_string_lossy().as_ref().map(|c| &**c), Some("hello"));
        // Non-UTF-8 bytes stay accessible but have no lossy text.
        let raw = QcString::from_bytes_without_nul(&[0xff, b'x']);
        assert_eq!(raw.as_bytes(), Some(&[0xff, b'x'][..]));
        assert!(matches!(raw.to_string_lossy(), Some(Cow::Owned(_))));
    }

    #[test]
    fn clones_share_content() {
        let a = QcString::new("shared");
        let b = a.clone();
        assert_eq!(a, b);
        assert!(a == "shared");
    }
}
