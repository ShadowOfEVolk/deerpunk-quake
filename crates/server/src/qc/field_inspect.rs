//! The inspector reads live server fields, but string and function handles
//! need the current VM to turn them into human-readable values.
use deerpunk_engine_common::layout_meta::{encode, layout_to_json_schema, LayoutMeta, WireKind};
use deerpunk_engine_sdk::{ComponentRegisterDesc, EngineApi};
use qcvm::{Function, Value, VmScalarType, VmType};
use serde_json::{json, Value as Json};
use std::ffi::c_void;

pub(super) fn register(
    api: &EngineApi,
    layout: &LayoutMeta,
    defs: &[qcvm::FieldDef],
) -> anyhow::Result<u64> {
    let meta = encode(layout);
    let mut schema = layout_to_json_schema(layout);
    for def in defs {
        if !matches!(
            def.type_,
            VmType::Scalar(VmScalarType::String | VmScalarType::Function | VmScalarType::Entity)
        ) {
            continue;
        }
        let Some(name) = def.name.to_string_lossy() else {
            continue;
        };
        if let Some(prop) = schema["properties"].get_mut(name.as_ref()) {
            prop["type"] = json!("string");
        }
    }
    let mut cbor = Vec::new();
    ciborium::into_writer(&schema, &mut cbor)?;
    let mut desc = ComponentRegisterDesc::new(
        &layout.name,
        layout.size as usize,
        layout.align as usize,
        std::ptr::null_mut(),
        None,
    );
    desc.layout_meta_ptr = meta.as_ptr();
    desc.layout_meta_len = meta.len();
    desc.inspect_schema_ptr = cbor.as_ptr();
    desc.inspect_schema_len = cbor.len();
    desc.inspect_dump_fn = Some(dump);
    api.world
        .component_register(&desc)
        .map_err(anyhow::Error::msg)
}

fn snapshot(rt: &super::Runtime, entity: u64) -> Option<Json> {
    let host = &rt.host;
    let slot = (0..host.len()).find(|&s| host.edicts.entity(s) == Some(entity))?;
    let layout = host.edicts.layout.as_ref()?;
    let mut data = serde_json::Map::new();
    for field in &layout.fields {
        let key = &field.name;
        let value = if field.wire == WireKind::Vec3 {
            json!(host.v(slot, key).to_array())
        } else {
            match host.val(slot, key) {
                Value::Float(f) => json!(f),
                Value::String(s) => json!(s.to_string_lossy().unwrap_or_default()),
                Value::Entity(e) => json!(format!("Entity #{}", e.map_or(0, |e| e.get()))),
                Value::Function(Function::Index(i)) if i.0 == 0 => json!(""),
                Value::Function(Function::Index(i)) => rt
                    .vm
                    .functions()
                    .get_by_index(i.0)
                    .ok()
                    .and_then(|def| def.name.to_string_lossy())
                    .map_or_else(|| json!(format!("Function #{}", i.0)), |name| json!(name)),
                Value::Function(Function::Host(_)) => json!("<host>"),
                Value::Field(f) => json!(f.offset),
                _ => Json::Null,
            }
        };
        data.insert(key.clone(), value);
    }
    Some(Json::Object(data))
}

extern "C" fn dump(_: *mut c_void, entity: u64, _: u64, out: *mut u8, cap: usize) -> i32 {
    if out.is_null() {
        return -1;
    }
    std::panic::catch_unwind(|| {
        crate::RUNTIME.with(|cell| {
            let runtime = cell.try_borrow().ok()?;
            let data = snapshot(runtime.as_ref()?, entity)?;
            // SAFETY: the inspector supplies an exclusive buffer for this call only.
            let mut dst = unsafe { std::slice::from_raw_parts_mut(out, cap) };
            ciborium::into_writer(&data, &mut dst).ok()?;
            i32::try_from(cap - dst.len()).ok()
        })
    })
    .ok()
    .flatten()
    .unwrap_or(-1)
}
