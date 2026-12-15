//! A small x86-64 encoder: the VEX-encoded AVX and FMA3 forms and the few
//! integer instructions that `kernel.rs` emits, nothing else.
//!
//! Every form here has golden bytes in `tests.rs`, taken from an assembler.
//! The encoder runs on any host; only executing its output needs x86-64.

/// A general-purpose register, numbered as in the ModRM and REX fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Gpr(pub u8);

pub const RAX: Gpr = Gpr(0);
pub const RCX: Gpr = Gpr(1);
pub const RDX: Gpr = Gpr(2);
pub const RBX: Gpr = Gpr(3);
pub const RSP: Gpr = Gpr(4);
pub const RBP: Gpr = Gpr(5);
pub const RSI: Gpr = Gpr(6);
pub const RDI: Gpr = Gpr(7);
pub const R8: Gpr = Gpr(8);
pub const R9: Gpr = Gpr(9);
pub const R10: Gpr = Gpr(10);
pub const R11: Gpr = Gpr(11);
pub const R12: Gpr = Gpr(12);
pub const R13: Gpr = Gpr(13);
pub const R14: Gpr = Gpr(14);
pub const R15: Gpr = Gpr(15);

/// A vector register `ymm0..ymm15` (or its low half, `xmm0..xmm15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Ymm(pub u8);

/// A memory operand: `[base + index + disp]`, or `[rip + disp]` when `base`
/// is `None` (then `index` must be `None`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mem {
    pub base: Option<Gpr>,
    pub index: Option<Gpr>,
    pub disp: i32,
}

impl Mem {
    pub fn base(base: Gpr, disp: i32) -> Mem {
        Mem {
            base: Some(base),
            index: None,
            disp,
        }
    }
    pub fn indexed(base: Gpr, index: Gpr, disp: i32) -> Mem {
        Mem {
            base: Some(base),
            index: Some(index),
            disp,
        }
    }
    pub fn rip(disp: i32) -> Mem {
        Mem {
            base: None,
            index: None,
            disp,
        }
    }
}

/// The r/m operand of an instruction.
#[derive(Clone, Copy, Debug)]
enum Rm {
    Reg(u8),
    Mem(Mem),
}

/// The `pp` field of a VEX prefix (the implied legacy prefix).
#[derive(Clone, Copy)]
enum Pp {
    P66 = 1,
}

/// The `mmmmm` field of a VEX prefix (the implied opcode map).
#[derive(Clone, Copy)]
enum Map {
    M0f = 1,
    M0f38 = 2,
    M0f3a = 3,
}

/// The predicate of `vcmppd`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpPred {
    /// Ordered equal, quiet (`FloatCC::Equal`).
    EqOq = 0x00,
    /// Ordered less than, signalling (`FloatCC::LessThan`).
    LtOs = 0x01,
    /// Ordered less or equal, signalling (`FloatCC::LessThanOrEqual`).
    LeOs = 0x02,
    /// Unordered, quiet (`FloatCC::Unordered`).
    UnordQ = 0x03,
    /// Unordered or not equal, quiet (`FloatCC::NotEqual`).
    NeqUq = 0x04,
    /// Ordered greater or equal, signalling (`FloatCC::GreaterThanOrEqual`).
    GeOs = 0x0D,
    /// Ordered greater than, signalling (`FloatCC::GreaterThan`).
    GtOs = 0x0E,
}

/// Packed-double ALU operations `dst = a op b` (VEX.66.0F, one opcode each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alu {
    Add = 0x58,
    Mul = 0x59,
    Sub = 0x5C,
    Div = 0x5E,
    And = 0x54,
    /// `dst = !a & b`.
    AndN = 0x55,
    Or = 0x56,
    Xor = 0x57,
}

/// Condition codes for `jcc`.
#[derive(Clone, Copy, Debug)]
pub enum Cond {
    /// Unsigned below (CF = 1).
    B = 0x2,
    /// Equal / zero.
    E = 0x4,
}

/// A forward or backward branch target in the code buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

/// The code buffer with its label fixups.
#[derive(Default)]
pub struct Asm {
    pub code: Vec<u8>,
    labels: Vec<Option<usize>>,
    /// `(position of a rel32, label)`; the rel32 is relative to the end of
    /// its 4 bytes (every branch here ends with its rel32).
    fixups: Vec<(usize, Label)>,
    /// `(position of a disp32, end of its instruction, byte offset into the
    /// constant pool)`, for RIP-relative loads.
    rip_fixups: Vec<(usize, usize, usize)>,
}

impl Asm {
    pub fn new() -> Asm {
        Asm::default()
    }

    fn byte(&mut self, b: u8) {
        self.code.push(b);
    }

    fn bytes(&mut self, bs: &[u8]) {
        self.code.extend_from_slice(bs);
    }

    fn u32(&mut self, x: u32) {
        self.code.extend_from_slice(&x.to_le_bytes());
    }

    // ---- labels ---------------------------------------------------------

    pub fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    pub fn bind(&mut self, l: Label) {
        debug_assert!(self.labels[l.0].is_none(), "label bound twice");
        self.labels[l.0] = Some(self.code.len());
    }

    /// Resolves the branches, then appends `pool` (aligned to 32 bytes) and
    /// resolves the RIP-relative loads into it. Returns the finished code.
    pub fn finish(mut self, pool: &[u8]) -> Vec<u8> {
        for &(at, l) in &self.fixups {
            let target = self.labels[l.0].expect("branch to an unbound label");
            let rel = target as i64 - (at as i64 + 4);
            self.code[at..at + 4].copy_from_slice(&(rel as i32).to_le_bytes());
        }
        if !pool.is_empty() {
            while !self.code.len().is_multiple_of(32) {
                self.code.push(0xCC);
            }
            let base = self.code.len();
            self.code.extend_from_slice(pool);
            for &(at, end, off) in &self.rip_fixups {
                let rel = (base + off) as i64 - end as i64;
                self.code[at..at + 4].copy_from_slice(&(rel as i32).to_le_bytes());
            }
        } else {
            assert!(self.rip_fixups.is_empty(), "RIP load with no pool");
        }
        self.code
    }

    // ---- operand encoding -----------------------------------------------

    /// Emits ModRM (and SIB and displacement) for `reg` (low 3 bits used)
    /// and `rm`. Returns the position of a RIP disp32, if any.
    fn modrm(&mut self, reg: u8, rm: Rm) -> Option<usize> {
        let reg = (reg & 7) << 3;
        match rm {
            Rm::Reg(r) => {
                self.byte(0xC0 | reg | (r & 7));
                None
            }
            Rm::Mem(Mem {
                base: None,
                index,
                disp,
            }) => {
                assert!(index.is_none(), "RIP-relative operand with an index");
                self.byte(reg | 0b101);
                let at = self.code.len();
                self.u32(disp as u32);
                Some(at)
            }
            Rm::Mem(Mem {
                base: Some(base),
                index,
                disp,
            }) => {
                let b3 = base.0 & 7;
                // rbp/r13 as base cannot use mod 00 (that means no base).
                let md = if disp == 0 && b3 != 0b101 {
                    0b00
                } else if i8::try_from(disp).is_ok() {
                    0b01
                } else {
                    0b10
                };
                match index {
                    Some(ix) => {
                        assert!(ix != RSP, "rsp cannot be an index");
                        self.byte((md << 6) | reg | 0b100);
                        self.byte(((ix.0 & 7) << 3) | b3);
                    }
                    None if b3 == 0b100 => {
                        // rsp/r12 as base need a SIB with no index.
                        self.byte((md << 6) | reg | 0b100);
                        self.byte(0b00_100_000 | b3);
                    }
                    None => self.byte((md << 6) | reg | b3),
                }
                match md {
                    0b01 => self.byte(disp as i8 as u8),
                    0b10 => self.u32(disp as u32),
                    _ => {}
                }
                None
            }
        }
    }

    /// The REX-style extension bits `(R, X, B)` of `reg` and `rm`.
    fn ext(reg: u8, rm: Rm) -> (bool, bool, bool) {
        let r = reg & 8 != 0;
        match rm {
            Rm::Reg(x) => (r, false, x & 8 != 0),
            Rm::Mem(m) => (
                r,
                m.index.is_some_and(|i| i.0 & 8 != 0),
                m.base.is_some_and(|b| b.0 & 8 != 0),
            ),
        }
    }

    /// One VEX instruction. `vvvv` is the extra source register (0 when the
    /// form has none; it is stored inverted). `l256` selects the 256-bit
    /// form. `imm` is appended after the operands.
    #[allow(clippy::too_many_arguments)]
    fn vex(
        &mut self,
        pp: Pp,
        map: Map,
        w: bool,
        l256: bool,
        op: u8,
        reg: u8,
        vvvv: u8,
        rm: Rm,
        imm: Option<u8>,
    ) -> Option<usize> {
        let (r, x, b) = Self::ext(reg, rm);
        let tail = ((!vvvv & 0xF) << 3) | (u8::from(l256) << 2) | pp as u8;
        if !x && !b && !w && matches!(map, Map::M0f) {
            self.byte(0xC5);
            self.byte((u8::from(!r) << 7) | tail);
        } else {
            self.byte(0xC4);
            self.byte((u8::from(!r) << 7) | (u8::from(!x) << 6) | (u8::from(!b) << 5) | map as u8);
            self.byte((u8::from(w) << 7) | tail);
        }
        self.byte(op);
        let rip = self.modrm(reg, rm);
        if let Some(i) = imm {
            self.byte(i);
        }
        rip
    }

    // ---- AVX / FMA3 -------------------------------------------------------

    /// `v{op}pd ymm dst, ymm a, ymm b`.
    pub fn alu(&mut self, op: Alu, dst: Ymm, a: Ymm, b: Ymm) {
        self.vex(
            Pp::P66,
            Map::M0f,
            false,
            true,
            op as u8,
            dst.0,
            a.0,
            Rm::Reg(b.0),
            None,
        );
    }

    /// `vsqrtpd ymm dst, ymm a`.
    pub fn sqrt(&mut self, dst: Ymm, a: Ymm) {
        self.vex(
            Pp::P66,
            Map::M0f,
            false,
            true,
            0x51,
            dst.0,
            0,
            Rm::Reg(a.0),
            None,
        );
    }

    /// `vroundpd ymm dst, ymm a, 0x0B` (toward zero, precision exception
    /// suppressed): Cranelift's `trunc`.
    pub fn trunc(&mut self, dst: Ymm, a: Ymm) {
        self.vex(
            Pp::P66,
            Map::M0f3a,
            false,
            true,
            0x09,
            dst.0,
            0,
            Rm::Reg(a.0),
            Some(0x0B),
        );
    }

    /// `vcmppd ymm dst, ymm a, ymm b, pred`.
    pub fn cmp(&mut self, pred: CmpPred, dst: Ymm, a: Ymm, b: Ymm) {
        self.vex(
            Pp::P66,
            Map::M0f,
            false,
            true,
            0xC2,
            dst.0,
            a.0,
            Rm::Reg(b.0),
            Some(pred as u8),
        );
    }

    /// `vblendvpd ymm dst, ymm f, ymm t, ymm mask`: each lane is `t` where
    /// the sign bit of `mask` is set, else `f`.
    pub fn blendv(&mut self, dst: Ymm, f: Ymm, t: Ymm, mask: Ymm) {
        self.vex(
            Pp::P66,
            Map::M0f3a,
            false,
            true,
            0x4B,
            dst.0,
            f.0,
            Rm::Reg(t.0),
            Some(mask.0 << 4),
        );
    }

    /// `vfmadd213pd ymm dst, ymm b, ymm c`: `dst = b * dst + c`, rounded once.
    pub fn fmadd213(&mut self, dst: Ymm, b: Ymm, c: Ymm) {
        self.vex(
            Pp::P66,
            Map::M0f38,
            true,
            true,
            0xA8,
            dst.0,
            b.0,
            Rm::Reg(c.0),
            None,
        );
    }

    /// `vmovapd ymm dst, ymm src`.
    pub fn mov(&mut self, dst: Ymm, src: Ymm) {
        self.vex(
            Pp::P66,
            Map::M0f,
            false,
            true,
            0x28,
            dst.0,
            0,
            Rm::Reg(src.0),
            None,
        );
    }

    /// `vmovupd ymm dst, [m]`.
    pub fn load(&mut self, dst: Ymm, m: Mem) {
        self.vex(
            Pp::P66,
            Map::M0f,
            false,
            true,
            0x10,
            dst.0,
            0,
            Rm::Mem(m),
            None,
        );
    }

    /// `vmovupd ymm dst, [rip + pool + off]`.
    pub fn load_pool(&mut self, dst: Ymm, off: usize) {
        let at = self
            .vex(
                Pp::P66,
                Map::M0f,
                false,
                true,
                0x10,
                dst.0,
                0,
                Rm::Mem(Mem::rip(0)),
                None,
            )
            .expect("RIP operand");
        let end = self.code.len();
        self.rip_fixups.push((at, end, off));
    }

    /// `vmovupd [m], ymm src`.
    pub fn store(&mut self, m: Mem, src: Ymm) {
        self.vex(
            Pp::P66,
            Map::M0f,
            false,
            true,
            0x11,
            src.0,
            0,
            Rm::Mem(m),
            None,
        );
    }

    /// `vmovupd xmm dst, [m]` (the 128-bit form; zeroes bits 128..255).
    pub fn load_x(&mut self, dst: Ymm, m: Mem) {
        self.vex(
            Pp::P66,
            Map::M0f,
            false,
            false,
            0x10,
            dst.0,
            0,
            Rm::Mem(m),
            None,
        );
    }

    /// `vmovupd [m], xmm src`.
    pub fn store_x(&mut self, m: Mem, src: Ymm) {
        self.vex(
            Pp::P66,
            Map::M0f,
            false,
            false,
            0x11,
            src.0,
            0,
            Rm::Mem(m),
            None,
        );
    }

    /// `vorpd xmm dst, xmm a, xmm b`.
    pub fn or_x(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.vex(
            Pp::P66,
            Map::M0f,
            false,
            false,
            Alu::Or as u8,
            dst.0,
            a.0,
            Rm::Reg(b.0),
            None,
        );
    }

    /// `vbroadcastsd ymm dst, qword [m]`.
    pub fn broadcast(&mut self, dst: Ymm, m: Mem) {
        self.vex(
            Pp::P66,
            Map::M0f38,
            false,
            true,
            0x19,
            dst.0,
            0,
            Rm::Mem(m),
            None,
        );
    }

    /// `vextractf128 xmm dst, ymm src, 1`.
    pub fn extract_hi(&mut self, dst: Ymm, src: Ymm) {
        // The ymm source is the ModRM reg field; the xmm destination is r/m.
        self.vex(
            Pp::P66,
            Map::M0f3a,
            false,
            true,
            0x19,
            src.0,
            0,
            Rm::Reg(dst.0),
            Some(1),
        );
    }

    /// `vzeroupper`.
    pub fn vzeroupper(&mut self) {
        self.bytes(&[0xC5, 0xF8, 0x77]);
    }

    // ---- integer ----------------------------------------------------------

    fn rex(&mut self, w: bool, reg: u8, rm: Rm) {
        let (r, x, b) = Self::ext(reg, rm);
        let rex = 0x40 | (u8::from(w) << 3) | (u8::from(r) << 2) | (u8::from(x) << 1) | u8::from(b);
        if rex != 0x40 {
            self.byte(rex);
        }
    }

    /// `mov r64 dst, [m]`.
    pub fn mov_load64(&mut self, dst: Gpr, m: Mem) {
        self.rex(true, dst.0, Rm::Mem(m));
        self.byte(0x8B);
        self.modrm(dst.0, Rm::Mem(m));
    }

    /// `mov r64 dst, r64 src`.
    pub fn mov64(&mut self, dst: Gpr, src: Gpr) {
        self.rex(true, src.0, Rm::Reg(dst.0));
        self.byte(0x89);
        self.modrm(src.0, Rm::Reg(dst.0));
    }

    /// `xor r32 r, r32 r` (zeroes the 64-bit register).
    pub fn zero32(&mut self, r: Gpr) {
        self.rex(false, r.0, Rm::Reg(r.0));
        self.byte(0x31);
        self.modrm(r.0, Rm::Reg(r.0));
    }

    /// `test r64 r, r64 r`.
    pub fn test64(&mut self, r: Gpr) {
        self.rex(true, r.0, Rm::Reg(r.0));
        self.byte(0x85);
        self.modrm(r.0, Rm::Reg(r.0));
    }

    /// `op r64, imm` with the group-1 extension `ext` (0 add, 5 sub, 7 cmp).
    fn group1(&mut self, ext: u8, r: Gpr, imm: i32) {
        self.rex(true, ext, Rm::Reg(r.0));
        if let Ok(i) = i8::try_from(imm) {
            self.byte(0x83);
            self.modrm(ext, Rm::Reg(r.0));
            self.byte(i as u8);
        } else {
            self.byte(0x81);
            self.modrm(ext, Rm::Reg(r.0));
            self.u32(imm as u32);
        }
    }

    pub fn add_imm(&mut self, r: Gpr, imm: i32) {
        self.group1(0, r, imm);
    }

    pub fn sub_imm(&mut self, r: Gpr, imm: i32) {
        self.group1(5, r, imm);
    }

    pub fn cmp_imm(&mut self, r: Gpr, imm: i32) {
        self.group1(7, r, imm);
    }

    pub fn push(&mut self, r: Gpr) {
        if r.0 & 8 != 0 {
            self.byte(0x41);
        }
        self.byte(0x50 | (r.0 & 7));
    }

    pub fn pop(&mut self, r: Gpr) {
        if r.0 & 8 != 0 {
            self.byte(0x41);
        }
        self.byte(0x58 | (r.0 & 7));
    }

    pub fn ret(&mut self) {
        self.byte(0xC3);
    }

    /// `jcc rel32` to `l`.
    pub fn jcc(&mut self, c: Cond, l: Label) {
        self.bytes(&[0x0F, 0x80 | c as u8]);
        let at = self.code.len();
        self.u32(0);
        self.fixups.push((at, l));
    }

    /// `jmp rel32` to `l`.
    pub fn jmp(&mut self, l: Label) {
        self.byte(0xE9);
        let at = self.code.len();
        self.u32(0);
        self.fixups.push((at, l));
    }
}
