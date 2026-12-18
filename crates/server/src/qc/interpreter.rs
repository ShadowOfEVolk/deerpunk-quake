//! Interpreter for the 16-bit statement format of QuakeC v6.
use super::{
    host::Host,
    program::Program,
    types::{FunctionIndex, Value},
    words::Word,
};
use anyhow::{bail, ensure, Context, Result};
use glam::Vec3;

const MAX_DEPTH: usize = 32;
const MAX_LOCALS: usize = 2048;
const MAX_STEPS: usize = 100_000;

// The compiler assigns a range of globals to each function's parameters and
// locals. Saving that range on entry also handles recursion and overlapping ranges.
struct Execution<'a> {
    program: &'a Program,
    host: &'a mut Host,
    steps: usize,
    locals: [u32; MAX_LOCALS],
}

impl Program {
    pub(super) fn run_named(&self, host: &mut Host, name: &str) -> Result<()> {
        let index = self
            .index(name)
            .with_context(|| format!("missing QuakeC function {name}"))?;
        self.run(host, index)
    }

    pub(super) fn run(&self, host: &mut Host, index: FunctionIndex) -> Result<()> {
        Execution {
            program: self,
            host,
            steps: MAX_STEPS,
            locals: [0; MAX_LOCALS],
        }
        .call(index.0 as usize, 0, 0, 0)
    }
}

fn vector(words: &[u32], i: usize) -> Vec3 {
    Vec3::new(
        f32::from_bits(words[i]),
        f32::from_bits(words[i + 1]),
        f32::from_bits(words[i + 2]),
    )
}

fn put_vector(words: &mut [u32], i: usize, v: Vec3) {
    words[i..i + 3].copy_from_slice(&v.to_array().map(f32::to_bits));
}

impl Execution<'_> {
    fn call(&mut self, index: usize, argc: usize, depth: usize, base: usize) -> Result<()> {
        ensure!(index != 0, "null QuakeC call");
        ensure!(depth < MAX_DEPTH, "QuakeC call depth exceeded");
        let f = self
            .program
            .functions
            .get(index)
            .context("invalid function index")?;
        if f.first < 0 {
            let value = self.host.builtin(f.first.unsigned_abs(), argc)?;
            match value {
                Value::Void => (),
                Value::Vector(v) => put_vector(&mut self.host.globals, 1, v),
                scalar => self.host.globals[1] = self.host.words.encode(scalar).0,
            }
            return Ok(());
        }
        let top = base + f.locals.len();
        ensure!(top <= MAX_LOCALS, "QuakeC locals overflow");
        let g = &mut self.host.globals;
        self.locals[base..top].copy_from_slice(&g[f.locals.clone()]);
        let mut dst = f.locals.start;
        for (i, &width) in f.params.iter().enumerate() {
            let src = 4 + 3 * i;
            g.copy_within(src..src + width as usize, dst);
            dst += width as usize;
        }
        let result = self.execute(f.first as usize, depth, top);
        self.host.globals[f.locals.clone()].copy_from_slice(&self.locals[base..top]);
        result.with_context(|| format!("in {}", f.name.to_string_lossy().unwrap_or_default()))
    }

    fn execute(&mut self, mut pc: usize, depth: usize, top: usize) -> Result<()> {
        loop {
            ensure!(self.steps != 0, "QuakeC instruction budget exhausted");
            self.steps -= 1;
            // Global operand ranges are checked once by the program loader.
            let [op, x, y, z] = *self
                .program
                .statements
                .get(pc)
                .context("invalid program counter")?;
            let [a, b, c] = [x, y, z].map(usize::from);
            let g = &mut self.host.globals;
            let float = |i: usize| f32::from_bits(g[i]);
            let boolean = |v: bool| if v { 1.0f32.to_bits() } else { 0 };
            match op {
                0 | 43 => {
                    g.copy_within(a..a + 3, 1);
                    return Ok(());
                }
                1 => g[c] = (float(a) * float(b)).to_bits(),
                2 => g[c] = vector(g, a).dot(vector(g, b)).to_bits(),
                3 | 4 | 7 | 9 => {
                    let v = match op {
                        3 => float(a) * vector(g, b),
                        4 => vector(g, a) * float(b),
                        7 => vector(g, a) + vector(g, b),
                        _ => vector(g, a) - vector(g, b),
                    };
                    put_vector(g, c, v);
                }
                5 => g[c] = (float(a) / float(b)).to_bits(),
                6 => g[c] = (float(a) + float(b)).to_bits(),
                8 => g[c] = (float(a) - float(b)).to_bits(),
                10..=19 => {
                    let equal = match (op - 10) % 5 {
                        0 => float(a) == float(b),
                        1 => vector(g, a) == vector(g, b),
                        2 => {
                            self.host.words.bytes(g[a]).unwrap_or_default()
                                == self.host.words.bytes(g[b]).unwrap_or_default()
                        }
                        _ => g[a] == g[b],
                    };
                    g[c] = boolean(equal == (op < 15));
                }
                20 => g[c] = boolean(float(a) <= float(b)),
                21 => g[c] = boolean(float(a) >= float(b)),
                22 => g[c] = boolean(float(a) < float(b)),
                23 => g[c] = boolean(float(a) > float(b)),
                24..=30 => {
                    let slot = g[a] as usize;
                    let field = g[b] as usize;
                    let width = if op == 25 { 3 } else { 1 };
                    ensure!(
                        field + width <= self.program.width
                            && self.host.edicts.entity(slot).is_some(),
                        "invalid edict {slot} field {field}"
                    );
                    if op == 30 {
                        // A VM pointer is a slot/word pair, never a Flecs address.
                        ensure!(slot <= 65535 && field <= 65535, "edict address overflow");
                        g[c] = (g[a] << 16) | g[b];
                    } else {
                        for i in 0..width {
                            g[c + i] = self.host.edicts.read(slot, field + i).0;
                        }
                    }
                }
                31..=36 => g.copy_within(a..a + if op == 32 { 3 } else { 1 }, b),
                37..=42 => {
                    let slot = (g[b] >> 16) as usize;
                    let field = (g[b] & 65535) as usize;
                    let width = if op == 38 { 3 } else { 1 };
                    ensure!(
                        field + width <= self.program.width
                            && self.host.edicts.entity(slot).is_some(),
                        "invalid edict write {slot}:{field}"
                    );
                    for i in 0..width {
                        self.host.edicts.write(slot, field + i, Word(g[a + i]));
                    }
                }
                44 => g[c] = boolean(float(a) == 0.0),
                45 => g[c] = boolean(vector(g, a) == Vec3::ZERO),
                46 => g[c] = boolean(self.host.words.bytes(g[a]).unwrap_or_default().is_empty()),
                47 | 48 => g[c] = boolean(g[a] == 0),
                49 | 50 if (g[a] != 0) == (op == 49) => {
                    pc = pc.wrapping_add_signed(y as i16 as isize);
                    continue;
                }
                49 | 50 => (),
                51..=59 => {
                    let target = g[a] as usize;
                    self.call(target, (op - 51) as usize, depth + 1, top)
                        .with_context(|| format!("call at statement {pc}"))?;
                }
                60 => {
                    let frame = float(a);
                    let think = FunctionIndex(g[b] as i32);
                    self.host.state(frame, Value::Function(think))?;
                }
                61 => {
                    pc = pc.wrapping_add_signed(x as i16 as isize);
                    continue;
                }
                62 => g[c] = boolean(float(a) != 0.0 && float(b) != 0.0),
                63 => g[c] = boolean(float(a) != 0.0 || float(b) != 0.0),
                64 => g[c] = ((float(a) as i32 & float(b) as i32) as f32).to_bits(),
                65 => g[c] = ((float(a) as i32 | float(b) as i32) as f32).to_bits(),
                _ => bail!("unknown opcode {op} at {pc}"),
            }
            pc += 1;
        }
    }
}
