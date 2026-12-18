//! Checked loader for QuakeC v6 `progs.dat` files.
//!
//! `Program::parse` validates every lump boundary, the progdefs CRC header
//! field, every statement operand (scalar and 3-word vector accesses), jump
//! targets and function local ranges against the file, so the interpreter can
//! index `globals`/`statements` unchecked.

use std::{collections::HashMap, ops::Range, sync::Arc};

use anyhow::{bail, ensure, Context, Result};

use super::types::{FieldDef, FunctionIndex, QcString, VmScalarType, VmType};

/// CRC value the vanilla `progdefs.q1` layout compiles to.
const PROGDEFS_CRC: i32 = 5927;

pub(crate) struct FunctionDef {
    pub(crate) name: QcString,
    /// First statement, negative for builtins.
    pub(crate) first: i32,
    /// Words this call frame occupies in the globals segment.
    pub(crate) locals: Range<usize>,
    /// Word width of each declared parameter.
    pub(crate) params: Vec<u8>,
}

pub(crate) struct Program {
    pub(crate) statements: Vec<[u16; 4]>,
    pub(crate) functions: Vec<FunctionDef>,
    pub(crate) strings: Arc<[u8]>,
    /// Globals-segment definitions (offsets are global word addresses).
    pub(crate) global_defs: Vec<FieldDef>,
    /// Entity field definitions (offsets are entity word addresses).
    pub(crate) field_defs: Vec<FieldDef>,
    /// Words per entity.
    pub(crate) width: usize,
    /// Initialized global segment exactly as stored in the file.
    pub(crate) globals: Vec<u32>,
    /// Function name -> index into `functions`.
    by_name: HashMap<Box<str>, usize>,
}

/// Per-opcode operand widths in words: `(a, b, c, jump_operand)`, where
/// `jump_operand` is 1 for `a` (GOTO) or 2 for `b` (IF/IFNOT), else 0.
/// Mirrors the match arms in `interpreter.rs`.
fn operands(op: u16) -> Option<(usize, usize, usize, u8)> {
    Some(match op {
        // DONE / RETURN always read a 3-word return value at `a`.
        0 | 43 => (3, 0, 0, 0),
        1 | 5 | 6 | 8 | 10 | 12..=15 | 17..=24 | 26..=30 => (1, 1, 1, 0),
        25 => (1, 1, 3, 0),
        2 => (3, 3, 1, 0),
        7 | 9 => (3, 3, 3, 0),
        3 => (1, 3, 3, 0),
        4 => (3, 1, 3, 0),
        11 | 16 => (3, 3, 1, 0),
        31 | 33 | 34 | 35 | 36 | 37 | 39 | 40 | 41 | 42 => (1, 1, 0, 0),
        32 => (3, 3, 0, 0),
        38 => (3, 1, 0, 0),
        44 | 46 | 47 | 48 => (1, 0, 1, 0),
        45 => (3, 0, 1, 0),
        49..=50 => (1, 0, 0, 2),
        51..=59 => (1, 0, 0, 0),
        60 => (1, 1, 0, 0),
        61 => (0, 0, 0, 1),
        62..=65 => (1, 1, 1, 0),
        _ => return None,
    })
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn i32(&self, off: usize) -> Result<i32> {
        let b = self
            .bytes
            .get(off..off + 4)
            .context("truncated progs.dat")?;
        Ok(i32::from_le_bytes(b.try_into().unwrap()))
    }

    fn lump(&self, index: usize, elem: usize) -> Result<Range<usize>> {
        let (ofs, count) = (self.i32(8 + 8 * index)?, self.i32(12 + 8 * index)?);
        ensure!(ofs >= 0 && count >= 0, "negative lump {index} extent");
        let end = (ofs as usize)
            .checked_add(
                (count as usize)
                    .checked_mul(elem)
                    .context("lump size overflow")?,
            )
            .context("lump extent overflow")?;
        ensure!(end <= self.bytes.len(), "lump {index} out of file bounds");
        Ok(ofs as usize..end)
    }

    /// NUL-terminated string at `off` of the strings blob.
    fn string(&self, off: i32) -> Result<&'a [u8]> {
        ensure!(off >= 0, "negative string offset");
        let rest = self
            .bytes
            .get(off as usize..)
            .context("string offset out of file bounds")?;
        let nul = rest
            .iter()
            .position(|&c| c == 0)
            .context("unterminated string reference")?;
        std::str::from_utf8(&rest[..nul])
            .map(str::as_bytes)
            .context("string is not UTF-8")
    }
}

impl Program {
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self> {
        let r = Reader { bytes };
        ensure!(bytes.len() >= 60, "progs.dat too short for v6 header");
        ensure!(r.i32(0)? == 6, "unsupported progs version (want 6)");
        ensure!(
            r.i32(4)? == PROGDEFS_CRC,
            "progs.dat was not compiled against progdefs.q1 (bad CRC)"
        );

        let statements = r.lump(0, 8)?;
        let defs = r.lump(1, 8)?;
        let field_defs = r.lump(2, 8)?;
        let functions = r.lump(3, 36)?;
        let strings = r.lump(4, 1)?;
        let globals = r.lump(5, 4)?;
        let width = r.i32(56)?;
        ensure!((1..=65536).contains(&width), "invalid entity field count");

        let strings: Arc<[u8]> = Arc::from(&bytes[strings]);
        let names = Reader { bytes: &strings };
        let globals: Vec<u32> = bytes[globals.clone()]
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        // CALL copies up to 8 parameters from OFS_PARM0 = 4, 3 words each.
        ensure!(
            globals.len() >= 28,
            "globals segment too small for call parameters"
        );

        let statements: Vec<[u16; 4]> = bytes[statements.clone()]
            .chunks_exact(8)
            .map(|s| {
                [
                    u16::from_le_bytes(s[0..2].try_into().unwrap()),
                    u16::from_le_bytes(s[2..4].try_into().unwrap()),
                    u16::from_le_bytes(s[4..6].try_into().unwrap()),
                    u16::from_le_bytes(s[6..8].try_into().unwrap()),
                ]
            })
            .collect();
        validate_statements(&statements, globals.len())?;

        let functions = parse_functions(&r, &names, functions, globals.len(), statements.len())?;
        let global_defs = parse_defs(&r, &names, defs, globals.len(), "global")?;
        let field_defs = parse_defs(&r, &names, field_defs, width as usize, "field")?;

        let mut by_name = HashMap::new();
        for (i, f) in functions.iter().enumerate() {
            if let Some(s) = f.name.to_string_lossy().as_deref() {
                if !s.is_empty() {
                    by_name.entry(s.into()).or_insert(i);
                }
            }
        }

        Ok(Self {
            statements,
            functions,
            strings,
            global_defs,
            field_defs,
            width: width as usize,
            globals,
            by_name,
        })
    }

    pub(crate) fn index(&self, name: &str) -> Option<FunctionIndex> {
        self.by_name.get(name).map(|&i| FunctionIndex(i as i32))
    }
}

/// Every operand of every statement must address the globals segment (vectors
/// spanning 3 words) and every jump must land on a statement.
fn validate_statements(statements: &[[u16; 4]], globals_len: usize) -> Result<()> {
    for (pc, &[op, a, b, c]) in statements.iter().enumerate() {
        let (wa, wb, wc, jump) =
            operands(op).with_context(|| format!("statement {pc}: unknown opcode {op} for v6"))?;
        for (name, w, at) in [("a", wa, a), ("b", wb, b), ("c", wc, c)] {
            if w > 0 {
                ensure!(
                    at as usize + w <= globals_len,
                    "statement {pc}: operand {name} {at}+{w} exceeds globals ({globals_len} words)"
                );
            }
        }
        if jump != 0 {
            let rel = [a, b][jump as usize - 1] as i16 as isize;
            let target = pc as isize + rel;
            ensure!(
                target >= 0 && (target as usize) < statements.len(),
                "statement {pc}: jump target {target} out of range"
            );
        }
    }
    Ok(())
}

fn parse_functions(
    r: &Reader,
    names: &Reader,
    range: Range<usize>,
    globals_len: usize,
    statement_count: usize,
) -> Result<Vec<FunctionDef>> {
    let mut out = Vec::new();
    for off in range.step_by(36) {
        let name = names.string(r.i32(off + 16)?).context("function name")?;
        let first = r.i32(off)?;
        let parm_start = r.i32(off + 4)?;
        let words = usize::try_from(r.i32(off + 8)?)?;
        let numparms = r.i32(off + 24)?;
        ensure!(
            (0..=8).contains(&numparms),
            "function with invalid parameter count {numparms}"
        );
        let params = r.bytes[off + 28..off + 28 + numparms as usize].to_vec();
        ensure!(
            params.iter().all(|w| matches!(w, 1 | 3)),
            "bad parameter width"
        );
        ensure!(
            parm_start >= 0 && parm_start as usize + words <= globals_len,
            "function locals range exceeds globals segment"
        );
        let used: usize = params.iter().map(|&w| w as usize).sum();
        ensure!(
            first < 0 || parm_start as usize + used <= globals_len,
            "function parameters exceed globals segment"
        );
        ensure!(
            first < 0 || (first as usize) < statement_count,
            "function body starts past end of statements"
        );
        out.push(FunctionDef {
            name: QcString::from_bytes_without_nul(name),
            first,
            // QCC can report zero locals even for functions with parameters.
            locals: parm_start as usize..parm_start as usize + words.max(used),
            params,
        });
    }
    Ok(out)
}

fn parse_defs(
    r: &Reader,
    names: &Reader,
    range: Range<usize>,
    limit_words: usize,
    kind: &str,
) -> Result<Vec<FieldDef>> {
    let mut out = Vec::new();
    for off in range.step_by(8) {
        let packed = r.i32(off)? as u32;
        let type_ = packed & 0x7fff; // high bit marks globals saved in savegames
        let ofs = (packed >> 16) as u16;
        let name = names.string(r.i32(off + 4)?).context("def name")?;
        let type_ = match type_ {
            0 => VmType::Scalar(VmScalarType::Void),
            1 => VmType::Scalar(VmScalarType::String),
            2 => VmType::Scalar(VmScalarType::Float),
            3 => VmType::Vector,
            4 => VmType::Scalar(VmScalarType::Entity),
            5 => VmType::Scalar(VmScalarType::FieldRef),
            6 => VmType::Scalar(VmScalarType::Function),
            t => bail!("{kind} def has unknown type {t}"),
        };
        let span = if type_ == VmType::Vector { 3 } else { 1 };
        ensure!(
            ofs as usize + span <= limit_words,
            "{kind} def at {ofs} exceeds its segment ({limit_words} words)"
        );
        out.push(FieldDef {
            name: QcString::from_bytes_without_nul(name),
            offset: ofs,
            type_,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Assemble a v6 program without any game data.
    fn build(
        statements: &[[u16; 4]],
        functions: &[u8],
        defs: &[u8],
        field_defs: &[u8],
        strings: &[u8],
        globals: &[u32],
        width: i32,
    ) -> Vec<u8> {
        let mut out = vec![0u8; 60];
        let mut blobs: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut stmts = Vec::with_capacity(statements.len() * 8);
        for s in statements {
            for w in s {
                stmts.extend_from_slice(&w.to_le_bytes());
            }
        }
        let mut gbytes = Vec::with_capacity(globals.len() * 4);
        for g in globals {
            gbytes.extend_from_slice(&g.to_le_bytes());
        }
        blobs.push((statements.len(), stmts));
        blobs.push((defs.len() / 8, defs.to_vec()));
        blobs.push((field_defs.len() / 8, field_defs.to_vec()));
        blobs.push((functions.len() / 36, functions.to_vec()));
        blobs.push((strings.len(), strings.to_vec()));
        blobs.push((globals.len(), gbytes));

        let mut off = 60usize;
        for (slot, (count, data)) in blobs.iter().enumerate() {
            out[8 + 8 * slot..12 + 8 * slot].copy_from_slice(&(off as i32).to_le_bytes());
            out[12 + 8 * slot..16 + 8 * slot].copy_from_slice(&(*count as i32).to_le_bytes());
            out.extend_from_slice(data);
            off = out.len();
        }
        out[0..4].copy_from_slice(&6i32.to_le_bytes());
        out[4..8].copy_from_slice(&PROGDEFS_CRC.to_le_bytes());
        out[56..60].copy_from_slice(&width.to_le_bytes());
        out
    }

    fn function_entry(name_off: i32, first: i32, parm_start: i32, words: i32) -> Vec<u8> {
        [first, parm_start, words, 0, name_off, 0, 0, 0, 0]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect()
    }

    fn def_entry(type_: i32, ofs: i32, name_off: i32) -> Vec<u8> {
        [type_ | (ofs << 16), name_off]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect()
    }

    /// Minimal valid program: one RETURN over a 32-word globals segment plus
    /// a `main` function (name at strings offset 1, no locals).
    fn minimal(statements: &[[u16; 4]]) -> Vec<u8> {
        build(
            statements,
            &function_entry(1, 0, 0, 0),
            &[],
            &[],
            b"\0main\0",
            &[0u32; 32],
            4,
        )
    }

    #[test]
    fn call_restores_locals_even_on_runaway() {
        let mut functions = function_entry(0, 0, 0, 0);
        functions.extend(function_entry(1, 0, 28, 1));
        for last in [[43, 28, 0, 0], [61, 0, 0, 0]] {
            let bytes = build(
                &[[31, 29, 28, 0], last],
                &functions,
                &[],
                &[],
                b"\0main\0",
                &[0; 48],
                10,
            );
            let p = Program::parse(&bytes).unwrap();
            let mut host = super::super::host::test_host();
            host.globals[28] = 17;
            host.globals[29] = 42;
            let result = p.run_named(&mut host, "main");
            assert_eq!(host.globals[28], 17);
            if last[0] == 43 {
                result.unwrap();
                assert_eq!(host.globals[1], 42);
            } else {
                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn valid_program_parses_and_indexes() {
        let p = Program::parse(&minimal(&[[43, 0, 0, 0]])).expect("valid progs");
        assert_eq!(p.index("main"), Some(FunctionIndex(0)));
        assert_eq!(p.index("missing"), None);
        assert_eq!(p.globals.len(), 32);
        assert_eq!(p.width, 4);
    }

    #[test]
    fn malformed_headers_rejected() {
        let mut blob = minimal(&[[43, 0, 0, 0]]);
        blob.truncate(50);
        assert!(Program::parse(&blob).is_err(), "short header");

        let mut blob = minimal(&[[43, 0, 0, 0]]);
        blob[0..4].copy_from_slice(&5i32.to_le_bytes());
        assert!(Program::parse(&blob).is_err(), "version");

        let mut blob = minimal(&[[43, 0, 0, 0]]);
        blob[4..8].copy_from_slice(&123i32.to_le_bytes());
        assert!(Program::parse(&blob).is_err(), "progdefs crc");

        // Lump pointing past the file.
        let mut blob = minimal(&[[43, 0, 0, 0]]);
        blob[8..12].copy_from_slice(&100000i32.to_le_bytes());
        assert!(Program::parse(&blob).is_err(), "defs lump bounds");
    }

    #[test]
    fn out_of_bounds_statements_rejected() {
        // MUL_F writing past the globals segment.
        assert!(Program::parse(&minimal(&[[1, 0, 0, 32]])).is_err());
        // ADD_V reading a vector straddling the segment end.
        assert!(Program::parse(&minimal(&[[7, 0, 30, 0]])).is_err());
        // STORE_V writing a vector that straddles the end.
        assert!(Program::parse(&minimal(&[[32, 0, 31, 0]])).is_err());
        // Unknown opcode.
        assert!(Program::parse(&minimal(&[[66, 0, 0, 0]])).is_err());
        // GOTO past the end.
        assert!(Program::parse(&minimal(&[[61, 1000, 0, 0]])).is_err());
        // IF with a negative target (before the first statement).
        assert!(Program::parse(&minimal(&[[49, 0, 0xFFFF, 0]])).is_err());
    }

    #[test]
    fn globals_too_small_for_call_params_rejected() {
        let blob = build(
            &[[43, 0, 0, 0]],
            &function_entry(1, 0, 0, 0),
            &[],
            &[],
            b"\0main\0",
            &[0u32; 27],
            4,
        );
        assert!(Program::parse(&blob).is_err());
    }

    #[test]
    fn valid_backward_jump_accepted() {
        let p = Program::parse(&minimal(&[[43, 0, 0, 0], [61, 0xFFFF, 0, 0]]))
            .expect("backward goto to statement 0");
        assert_eq!(p.statements.len(), 2);
    }

    #[test]
    fn out_of_bounds_defs_and_functions_rejected() {
        let blob = |defs: &[u8], field_defs: &[u8], functions: &[u8], strings: &[u8]| {
            build(
                &[[43, 0, 0, 0]],
                functions,
                defs,
                field_defs,
                strings,
                &[0u32; 32],
                4,
            )
        };
        // Float global def past the segment.
        assert!(Program::parse(&blob(
            &def_entry(2, 32, 1),
            &[],
            &function_entry(1, 0, 0, 0),
            b"\0nm\0"
        ))
        .is_err());
        // Vector field def straddling the entity width.
        assert!(Program::parse(&blob(
            &[],
            &def_entry(3, 3, 1),
            &function_entry(1, 0, 0, 0),
            b"\0nm\0"
        ))
        .is_err());
        // Function locals frame past the globals segment.
        assert!(Program::parse(&blob(&[], &[], &function_entry(1, 0, 16, 64), b"\0nm\0")).is_err());
        // Body starting past the last statement.
        assert!(Program::parse(&blob(&[], &[], &function_entry(1, 9, 0, 0), b"\0nm\0")).is_err());
        // Unterminated name string.
        assert!(Program::parse(&blob(&[], &[], &function_entry(1, 0, 0, 0), b"\0main")).is_err());
        // Unknown def type.
        assert!(Program::parse(&blob(
            &def_entry(9, 0, 1),
            &[],
            &function_entry(1, 0, 0, 0),
            b"\0nm\0"
        ))
        .is_err());
    }
}
