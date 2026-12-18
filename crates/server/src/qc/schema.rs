//! DPK1 layout metadata for the server-only `QuakeFields` component, derived
//! from the progs' field defs. Inspector-only: no replication flags.
use super::types::{FieldDef, VmScalarType, VmType};
use deerpunk_engine_common::layout_meta::{
    ComponentRole, FieldFlags, FieldMeta, LayoutMeta, WireKind,
};

/// Word size of one VM scalar (native `f32`).
const WORD: u32 = size_of::<f32>() as u32;

pub(super) fn layout(defs: &[FieldDef], width: usize) -> anyhow::Result<LayoutMeta> {
    let size = (width * WORD as usize) as u32;
    // Vector defs first at each offset: qcc emits `foo_x/_y/_z` float aliases
    // for every vector `foo`, and the vector is the canonical definition.
    let mut sorted: Vec<_> = defs.iter().collect();
    sorted.sort_by_key(|def| (def.offset, def.type_ != VmType::Vector));

    let mut fields = Vec::new();
    let mut next_word = 0;
    for def in sorted {
        let (wire, span) = match def.type_ {
            // Dummy untyped words carry no inspectable value.
            VmType::Scalar(VmScalarType::Void) => continue,
            VmType::Vector => (WireKind::Vec3, 3usize),
            VmType::Scalar(VmScalarType::Float) => (WireKind::F32, 1),
            // Strings, entity refs, functions and other references are
            // 32-bit handles/indices into host tables.
            VmType::Scalar(_) => (WireKind::U32, 1),
        };
        let end = def.offset as usize + span;
        let name = def
            .name
            .to_string_lossy()
            .map(|c| c.into_owned())
            .unwrap_or_default();
        anyhow::ensure!(
            end * WORD as usize <= size as usize,
            "field `{}` [{}..{}) exceeds QuakeFields width {width}",
            name,
            def.offset,
            end
        );
        // Aliases and re-declarations collapse into the canonical def already
        // placed at this offset (vectors sort first).
        if name.is_empty() || usize::from(def.offset) < next_word {
            continue;
        }
        next_word = end;
        let id = fields.len() as u16;
        fields.push(FieldMeta {
            id,
            name,
            offset: def.offset as u32 * WORD,
            size: span as u32 * WORD,
            align: WORD,
            wire,
            flags: FieldFlags::empty(),
            doc: None,
        });
    }

    Ok(LayoutMeta {
        name: "QuakeFields".into(),
        size,
        align: WORD,
        role: ComponentRole::ServerOnly,
        fields,
    })
}

#[cfg(test)]
mod tests {
    use super::super::types::QcString;
    use super::*;

    fn f(name: &str, offset: u16, ty: VmType) -> FieldDef {
        FieldDef {
            type_: ty,
            offset,
            name: QcString::new(name),
        }
    }

    #[test]
    fn offsets_and_wire_kinds() {
        let defs = vec![
            f("health", 0, VmType::Scalar(VmScalarType::Float)),
            f("origin", 1, VmType::Vector),
            f("classname", 4, VmType::Scalar(VmScalarType::String)),
            f("groundentity", 5, VmType::Scalar(VmScalarType::Entity)),
            f("think", 6, VmType::Scalar(VmScalarType::Function)),
        ];
        let meta = layout(&defs, 8).expect("layout");
        assert_eq!(meta.name, "QuakeFields");
        assert_eq!(meta.role, ComponentRole::ServerOnly);
        assert_eq!(meta.size, 8 * 4);
        assert_eq!(meta.align, 4);

        let health = meta.field("health").unwrap();
        assert_eq!(health.offset, 0);
        assert_eq!(health.size, 4);
        assert_eq!(health.wire, WireKind::F32);

        let origin = meta.field("origin").unwrap();
        assert_eq!(origin.offset, 4);
        assert_eq!(origin.size, 12);
        assert_eq!(origin.wire, WireKind::Vec3);

        assert_eq!(meta.field("classname").unwrap().offset, 16);
        assert_eq!(meta.field("classname").unwrap().wire, WireKind::U32);
        assert_eq!(meta.field("groundentity").unwrap().offset, 20);
        assert_eq!(meta.field("think").unwrap().offset, 24);
        // Inspector-only: no replication flags anywhere.
        assert!(meta.fields.iter().all(|f| f.flags == FieldFlags::empty()));
    }

    #[test]
    fn vector_wins_over_component_aliases() {
        let defs = vec![
            f("origin_x", 1, VmType::Scalar(VmScalarType::Float)),
            f("origin_y", 2, VmType::Scalar(VmScalarType::Float)),
            f("origin_z", 3, VmType::Scalar(VmScalarType::Float)),
            f("origin", 1, VmType::Vector),
        ];
        let meta = layout(&defs, 4).expect("layout");
        assert_eq!(meta.fields.len(), 1);
        let origin = meta.field("origin").unwrap();
        assert_eq!(origin.offset, 4);
        assert_eq!(origin.wire, WireKind::Vec3);
    }

    #[test]
    fn duplicates_and_dummy_fields() {
        let defs = vec![
            f("health", 0, VmType::Scalar(VmScalarType::Float)),
            f("health", 0, VmType::Scalar(VmScalarType::Float)),
            f("padding", 2, VmType::Scalar(VmScalarType::Void)),
        ];
        let meta = layout(&defs, 4).expect("layout");
        assert_eq!(meta.fields.len(), 1);
        assert!(meta.field("padding").is_none());
    }

    #[test]
    fn out_of_range_offset_rejected() {
        let defs = vec![f("far", 4, VmType::Vector)];
        assert!(layout(&defs, 4).is_err());
    }
}
