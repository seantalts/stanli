//! Encoder golden bytes (from an assembler), register allocation checked by
//! running the allocated program on a small emulator against a direct
//! evaluation of the kernel, and (on x86-64 with AVX2 and FMA) the machine
//! code itself, in both ABIs.

use super::enc::*;
use super::kernel::*;

fn hex(b: &[u8]) -> String {
    b.iter()
        .map(|x| format!("{x:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn enc(f: impl FnOnce(&mut Asm)) -> String {
    let mut a = Asm::new();
    f(&mut a);
    hex(&a.finish(&[]))
}

/// Golden bytes from `clang -target x86_64 -c` and `objdump`.
#[test]
fn encodings_match_an_assembler() {
    let y = Ymm;
    let cases: Vec<(String, &str)> = vec![
        (enc(|a| a.alu(Alu::Add, y(0), y(1), y(2))), "c5 f5 58 c2"),
        (
            enc(|a| a.alu(Alu::Add, y(8), y(9), y(10))),
            "c4 41 35 58 c2",
        ),
        (enc(|a| a.alu(Alu::Add, y(3), y(12), y(5))), "c5 9d 58 dd"),
        (enc(|a| a.alu(Alu::AndN, y(15), y(0), y(1))), "c5 7d 55 f9"),
        (enc(|a| a.alu(Alu::Xor, y(4), y(4), y(4))), "c5 dd 57 e4"),
        (enc(|a| a.alu(Alu::Sub, y(1), y(2), y(3))), "c5 ed 5c cb"),
        (enc(|a| a.alu(Alu::Mul, y(1), y(2), y(3))), "c5 ed 59 cb"),
        (enc(|a| a.alu(Alu::Div, y(1), y(2), y(3))), "c5 ed 5e cb"),
        (enc(|a| a.alu(Alu::And, y(1), y(2), y(3))), "c5 ed 54 cb"),
        (enc(|a| a.alu(Alu::Or, y(1), y(2), y(3))), "c5 ed 56 cb"),
        (enc(|a| a.sqrt(y(7), y(14))), "c4 c1 7d 51 fe"),
        (enc(|a| a.trunc(y(2), y(11))), "c4 c3 7d 09 d3 0b"),
        (
            enc(|a| a.cmp(CmpPred::NeqUq, y(5), y(13), y(6))),
            "c5 95 c2 ee 04",
        ),
        (
            enc(|a| a.cmp(CmpPred::GtOs, y(5), y(6), y(13))),
            "c4 c1 4d c2 ed 0e",
        ),
        (
            enc(|a| a.blendv(y(1), y(2), y(3), y(12))),
            "c4 e3 6d 4b cb c0",
        ),
        (
            enc(|a| a.blendv(y(9), y(10), y(11), y(4))),
            "c4 43 2d 4b cb 40",
        ),
        (enc(|a| a.fmadd213(y(3), y(4), y(5))), "c4 e2 dd a8 dd"),
        (enc(|a| a.fmadd213(y(12), y(13), y(14))), "c4 42 95 a8 e6"),
        (enc(|a| a.mov(y(9), y(3))), "c5 7d 28 cb"),
        (
            enc(|a| a.load(y(3), Mem::indexed(RCX, RAX, 0))),
            "c5 fd 10 1c 01",
        ),
        (
            enc(|a| a.load(y(3), Mem::indexed(RCX, RAX, 32))),
            "c5 fd 10 5c 01 20",
        ),
        (
            enc(|a| a.load(y(10), Mem::indexed(R12, RAX, 32))),
            "c4 41 7d 10 54 04 20",
        ),
        (
            enc(|a| a.load(y(3), Mem::indexed(RBP, RAX, 0))),
            "c5 fd 10 5c 05 00",
        ),
        (
            enc(|a| a.load(y(3), Mem::indexed(R13, RAX, 0))),
            "c4 c1 7d 10 5c 05 00",
        ),
        (
            enc(|a| a.load(y(3), Mem::indexed(R8, RAX, 32))),
            "c4 c1 7d 10 5c 00 20",
        ),
        (
            enc(|a| a.load(y(3), Mem::indexed(RBX, RAX, 32))),
            "c5 fd 10 5c 03 20",
        ),
        (
            enc(|a| a.store(Mem::indexed(RDX, RAX, 32), y(11))),
            "c5 7d 11 5c 02 20",
        ),
        (
            enc(|a| a.store(Mem::indexed(R15, RAX, 0), y(1))),
            "c4 c1 7d 11 0c 07",
        ),
        (enc(|a| a.load(y(4), Mem::base(RSP, 0))), "c5 fd 10 24 24"),
        (
            enc(|a| a.load(y(4), Mem::base(RSP, 0x40))),
            "c5 fd 10 64 24 40",
        ),
        (
            enc(|a| a.load(y(4), Mem::base(RSP, 0x200))),
            "c5 fd 10 a4 24 00 02 00 00",
        ),
        (
            enc(|a| a.store(Mem::base(RSP, 0x1000), y(12))),
            "c5 7d 11 a4 24 00 10 00 00",
        ),
        (
            enc(|a| a.broadcast(y(5), Mem::base(R10, 0x10))),
            "c4 c2 7d 19 6a 10",
        ),
        (
            enc(|a| a.broadcast(y(13), Mem::base(R10, 0x400))),
            "c4 42 7d 19 aa 00 04 00 00",
        ),
        (enc(|a| a.extract_hi(y(1), y(9))), "c4 63 7d 19 c9 01"),
        (enc(|a| a.extract_hi(y(10), y(3))), "c4 c3 7d 19 da 01"),
        (enc(|a| a.or_x(y(1), y(9), y(1))), "c5 b1 56 c9"),
        (
            enc(|a| a.store_x(Mem::base(R10, 0x48), y(1))),
            "c4 c1 79 11 4a 48",
        ),
        (
            enc(|a| a.store_x(Mem::base(RSP, 0x30), y(6))),
            "c5 f9 11 74 24 30",
        ),
        (
            enc(|a| a.load_x(y(15), Mem::base(RSP, 0x40))),
            "c5 79 10 7c 24 40",
        ),
        (
            enc(|a| a.store(Mem::base(R10, 0x50), y(3))),
            "c4 c1 7d 11 5a 50",
        ),
        (enc(|a| a.vzeroupper()), "c5 f8 77"),
        (
            enc(|a| a.mov_load64(RCX, Mem::base(R10, 0x10))),
            "49 8b 4a 10",
        ),
        (
            enc(|a| a.mov_load64(R12, Mem::base(R10, 0x58))),
            "4d 8b 62 58",
        ),
        (
            enc(|a| a.mov_load64(RBP, Mem::base(R10, 0x18))),
            "49 8b 6a 18",
        ),
        (enc(|a| a.mov_load64(R11, Mem::base(R10, 0))), "4d 8b 1a"),
        (enc(|a| a.mov64(R10, RDI)), "49 89 fa"),
        (enc(|a| a.mov64(R10, RCX)), "49 89 ca"),
        (enc(|a| a.zero32(RAX)), "31 c0"),
        (enc(|a| a.test64(R11)), "4d 85 db"),
        (enc(|a| a.add_imm(RAX, 64)), "48 83 c0 40"),
        (enc(|a| a.sub_imm(R11, 64)), "49 83 eb 40"),
        (enc(|a| a.cmp_imm(R11, 64)), "49 83 fb 40"),
        (enc(|a| a.sub_imm(RSP, 0x100)), "48 81 ec 00 01 00 00"),
        (enc(|a| a.add_imm(RSP, 8)), "48 83 c4 08"),
        (enc(|a| a.push(RBX)), "53"),
        (enc(|a| a.push(R12)), "41 54"),
        (enc(|a| a.pop(R15)), "41 5f"),
        (enc(|a| a.pop(RBP)), "5d"),
        (enc(|a| a.ret()), "c3"),
    ];
    for (k, (got, want)) in cases.iter().enumerate() {
        assert_eq!(got, want, "case {k}");
    }
}

#[test]
fn branches_and_pool_loads_resolve() {
    let mut a = Asm::new();
    let top = a.label();
    let out = a.label();
    a.bind(top);
    a.jcc(Cond::B, out); // 6 bytes
    a.load_pool(Ymm(1), 32); // c5 fd 10 0d <disp32>: 8 bytes
    a.jmp(top); // 5 bytes
    a.bind(out);
    a.ret();
    let pool = [0u8; 64];
    let code = a.finish(&pool);
    // jb +13 (to the ret at 19, from the end of the jb at 6).
    assert_eq!(hex(&code[0..6]), "0f 82 0d 00 00 00");
    // The pool starts at 32; the load's entry is at 64, from its end at 14.
    assert_eq!(hex(&code[6..10]), "c5 fd 10 0d");
    assert_eq!(
        i32::from_le_bytes(code[10..14].try_into().unwrap()),
        64 - 14
    );
    // jmp -19 back to 0, from the end of the jmp at 19.
    assert_eq!(hex(&code[14..19]), "e9 ed ff ff ff");
    assert_eq!(code[19], 0xC3);
    assert_eq!(code.len(), 32 + 64);
}

// ---- reference semantics and the emulator ----------------------------------

type Lanes = [u64; 4];

fn f(x: u64) -> f64 {
    f64::from_bits(x)
}

fn mask(b: bool) -> u64 {
    if b {
        u64::MAX
    } else {
        0
    }
}

fn alu(op: Alu, a: Lanes, b: Lanes) -> Lanes {
    std::array::from_fn(|j| {
        let (x, y) = (a[j], b[j]);
        match op {
            Alu::Add => (f(x) + f(y)).to_bits(),
            Alu::Sub => (f(x) - f(y)).to_bits(),
            Alu::Mul => (f(x) * f(y)).to_bits(),
            Alu::Div => (f(x) / f(y)).to_bits(),
            Alu::And => x & y,
            Alu::AndN => !x & y,
            Alu::Or => x | y,
            Alu::Xor => x ^ y,
        }
    })
}

fn cmp(p: CmpPred, a: Lanes, b: Lanes) -> Lanes {
    std::array::from_fn(|j| {
        let (x, y) = (f(a[j]), f(b[j]));
        mask(match p {
            CmpPred::EqOq => x == y,
            CmpPred::LtOs => x < y,
            CmpPred::LeOs => x <= y,
            CmpPred::UnordQ => x.is_nan() || y.is_nan(),
            CmpPred::NeqUq => x != y,
            CmpPred::GeOs => x >= y,
            CmpPred::GtOs => x > y,
        })
    })
}

fn blend(m: Lanes, t: Lanes, fl: Lanes) -> Lanes {
    std::array::from_fn(|j| if m[j] >> 63 != 0 { t[j] } else { fl[j] })
}

fn splat(x: f64) -> Lanes {
    [x.to_bits(); 4]
}

fn kconst(c: KConst) -> Lanes {
    match c {
        KConst::Zero => splat(0.0),
        KConst::NegZero => splat(-0.0),
        KConst::One => splat(1.0),
        KConst::Two => splat(2.0),
        KConst::Inf => splat(f64::INFINITY),
        KConst::I32Min => splat(i32::MIN as f64),
        KConst::I32Max => splat(i32::MAX as f64),
        KConst::AllOnes => [u64::MAX; 4],
        KConst::Lanes => [0.0f64, 1.0, 2.0, 3.0].map(f64::to_bits),
        KConst::Four => splat(4.0),
        KConst::Eight => splat(8.0),
    }
}

unsafe fn rd(args: *const u8, off: i32) -> u64 {
    std::ptr::read_unaligned(args.add(off as usize) as *const u64)
}

unsafe fn wr(args: *mut u8, off: i32, x: u64) {
    std::ptr::write_unaligned(args.add(off as usize) as *mut u64, x)
}

unsafe fn ptr_arg(args: *const u8, l: &Layout, p: u16) -> *mut u64 {
    rd(args, l.ptr(p)) as usize as *mut u64
}

/// Runs `k` lane group by lane group, straight from its definition.
unsafe fn reference(k: &Kernel, args: *mut u8) {
    let l = k.layout();
    let nbytes = rd(args, Layout::NBYTES) as usize;
    let iv0 = f(rd(args, Layout::IV_BASE));
    let mut add = vec![[splat(-0.0), splat(-0.0)]; k.n_add as usize];
    let mut or = vec![[0u64; 4]; k.n_or as usize];
    for g in 0..nbytes / 32 {
        let mut v: Vec<Lanes> = vec![[0; 4]; k.n_vregs as usize];
        let src = |s: Src, v: &Vec<Lanes>| -> Lanes {
            match s {
                Src::V(r) => v[r as usize],
                Src::Scalar(i) => [rd(args, l.scalar(i)); 4],
                Src::Const(c) => kconst(c),
                Src::Iv => std::array::from_fn(|j| (iv0 + (4 * g + j) as f64).to_bits()),
            }
        };
        for inst in &k.insts {
            match *inst {
                Inst::Load { dst, ptr } => {
                    let p = ptr_arg(args, &l, ptr).add(4 * g);
                    v[dst as usize] = std::array::from_fn(|j| *p.add(j));
                }
                Inst::Store { ptr, src: s } => {
                    let p = ptr_arg(args, &l, ptr).add(4 * g);
                    let x = src(s, &v);
                    for (j, &xj) in x.iter().enumerate() {
                        *p.add(j) = xj;
                    }
                }
                Inst::Alu { op, dst, a, b } => v[dst as usize] = alu(op, src(a, &v), src(b, &v)),
                Inst::Sqrt { dst, a } => {
                    v[dst as usize] = src(a, &v).map(|x| f(x).sqrt().to_bits())
                }
                Inst::Trunc { dst, a } => {
                    v[dst as usize] = src(a, &v).map(|x| f(x).trunc().to_bits())
                }
                Inst::Fma { dst, a, b, c } => {
                    let (x, y, z) = (src(a, &v), src(b, &v), src(c, &v));
                    v[dst as usize] =
                        std::array::from_fn(|j| f(x[j]).mul_add(f(y[j]), f(z[j])).to_bits());
                }
                Inst::Cmp { pred, dst, a, b } => {
                    v[dst as usize] = cmp(pred, src(a, &v), src(b, &v))
                }
                Inst::Blend {
                    dst,
                    mask: m,
                    t,
                    f: fl,
                } => v[dst as usize] = blend(src(m, &v), src(t, &v), src(fl, &v)),
                Inst::AccAdd { acc, v: s } => {
                    let a = &mut add[acc as usize][g % 2];
                    *a = alu(Alu::Add, *a, src(s, &v));
                }
                Inst::AccOr { acc, v: s } => {
                    let a = &mut or[acc as usize];
                    *a = alu(Alu::Or, *a, src(s, &v));
                }
            }
        }
    }
    for (a, hs) in add.iter().enumerate() {
        for (h, lanes) in hs.iter().enumerate() {
            for (j, &x) in lanes.iter().enumerate() {
                wr(args, l.add_out(a as u16) + 32 * h as i32 + 8 * j as i32, x);
            }
        }
    }
    for (o, lanes) in or.iter().enumerate() {
        wr(args, l.or_out(o as u16), lanes[0] | lanes[2]);
        wr(args, l.or_out(o as u16) + 8, lanes[1] | lanes[3]);
    }
}

/// Runs an allocated program on 16 emulated ymm registers, following the
/// control flow that `Program::encode` emits.
unsafe fn emulate(p: &Program, args: *mut u8) {
    let l = p.layout;
    let mut y = [[0u64; 4]; 16];
    let mut slots: std::collections::HashMap<Slot, Lanes> = Default::default();
    let mut off = 0usize;
    let mut left = rd(args, Layout::NBYTES) as usize;
    let run = |ms: &[MInst],
               y: &mut [Lanes; 16],
               slots: &mut std::collections::HashMap<Slot, Lanes>,
               off: usize| {
        for m in ms {
            match *m {
                MInst::Alu { op, dst, a, b } => {
                    y[dst.0 as usize] = alu(op, y[a.0 as usize], y[b.0 as usize])
                }
                MInst::Sqrt { dst, a } => {
                    y[dst.0 as usize] = y[a.0 as usize].map(|x| f(x).sqrt().to_bits())
                }
                MInst::Trunc { dst, a } => {
                    y[dst.0 as usize] = y[a.0 as usize].map(|x| f(x).trunc().to_bits())
                }
                MInst::Cmp { pred, dst, a, b } => {
                    y[dst.0 as usize] = cmp(pred, y[a.0 as usize], y[b.0 as usize])
                }
                MInst::Blend {
                    dst,
                    f: fl,
                    t,
                    mask: m,
                } => y[dst.0 as usize] = blend(y[m.0 as usize], y[t.0 as usize], y[fl.0 as usize]),
                MInst::Fma213 { dst, b, c } => {
                    let (d, bb, cc) = (y[dst.0 as usize], y[b.0 as usize], y[c.0 as usize]);
                    y[dst.0 as usize] =
                        std::array::from_fn(|j| f(bb[j]).mul_add(f(d[j]), f(cc[j])).to_bits());
                }
                MInst::Mov { dst, src } => y[dst.0 as usize] = y[src.0 as usize],
                MInst::Load { dst, ptr, disp } => {
                    let q =
                        (ptr_arg(args, &l, ptr) as *mut u8).add(off + disp as usize) as *const u64;
                    y[dst.0 as usize] = std::array::from_fn(|j| std::ptr::read_unaligned(q.add(j)));
                }
                MInst::Store { ptr, disp, src } => {
                    let q =
                        (ptr_arg(args, &l, ptr) as *mut u8).add(off + disp as usize) as *mut u64;
                    for (j, &x) in y[src.0 as usize].iter().enumerate() {
                        std::ptr::write_unaligned(q.add(j), x);
                    }
                }
                MInst::Bcast { dst, off: o } => y[dst.0 as usize] = [rd(args, o); 4],
                MInst::Pool { dst, c } => y[dst.0 as usize] = kconst(c),
                MInst::StoreSlot { slot, src } => {
                    slots.insert(slot, y[src.0 as usize]);
                }
                MInst::LoadSlot { dst, slot } => y[dst.0 as usize] = slots[&slot],
                MInst::StoreArg { off: o, src } => {
                    for (j, &x) in y[src.0 as usize].iter().enumerate() {
                        wr(args, o + 8 * j as i32, x);
                    }
                }
                MInst::StoreOrArg { off: o, src, tmp } => {
                    let s = y[src.0 as usize];
                    y[tmp.0 as usize] = [s[0] | s[2], s[1] | s[3], 0, 0];
                    wr(args, o, s[0] | s[2]);
                    wr(args, o + 8, s[1] | s[3]);
                }
            }
        }
    };
    run(&p.init, &mut y, &mut slots, off);
    while left >= 64 {
        run(&p.body[0], &mut y, &mut slots, off);
        run(&p.body[1], &mut y, &mut slots, off);
        run(&p.step, &mut y, &mut slots, off);
        off += 64;
        left -= 64;
    }
    if let Some(t) = &p.tail {
        if left != 0 {
            run(t, &mut y, &mut slots, off);
        }
    }
    run(&p.fini, &mut y, &mut slots, off);
}

/// A deterministic generator (xorshift).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn f(&mut self) -> f64 {
        (self.next() % 2000) as f64 / 128.0 - 7.0
    }
}

/// A random kernel: loads, many live values, every instruction form, and
/// enough pressure to spill.
fn random_kernel(rng: &mut Rng, n_inst: usize, n_add: u16, n_or: u16, iv: bool) -> Kernel {
    let mut k = Kernel::default();
    let n_in = 1 + rng.below(4) as u16;
    let ins: Vec<u16> = (0..n_in).map(|_| k.ptr()).collect();
    let out = k.ptr();
    let scalars: Vec<u16> = (0..3).map(|_| k.scalar()).collect();
    for _ in 0..n_add {
        k.acc_add();
    }
    for _ in 0..n_or {
        k.acc_or();
    }
    let mut vals: Vec<VReg> = Vec::new();
    let mut masks: Vec<VReg> = Vec::new();
    for &p in &ins {
        let d = k.vreg();
        vals.push(k.push(Inst::Load { dst: d, ptr: p }));
    }
    let consts = [KConst::One, KConst::Two, KConst::NegZero, KConst::Zero];
    for _ in 0..n_inst {
        let pick = |rng: &mut Rng, vals: &Vec<VReg>| -> Src {
            match rng.below(10) {
                0 => Src::Scalar(scalars[rng.below(scalars.len())]),
                1 => Src::Const(consts[rng.below(consts.len())]),
                2 if iv => Src::Iv,
                // Old values keep many registers live.
                _ => Src::V(vals[rng.below(vals.len())]),
            }
        };
        let d = k.vreg();
        match rng.below(9) {
            0..=2 => {
                let ops = [Alu::Add, Alu::Sub, Alu::Mul, Alu::Div];
                let (a, b) = (pick(rng, &vals), pick(rng, &vals));
                vals.push(k.push(Inst::Alu {
                    op: ops[rng.below(4)],
                    dst: d,
                    a,
                    b,
                }));
            }
            3 => {
                let a = pick(rng, &vals);
                let m = k.vreg();
                k.push(Inst::Alu {
                    op: Alu::AndN,
                    dst: m,
                    a: Src::Const(KConst::NegZero),
                    b: a,
                });
                vals.push(k.push(Inst::Sqrt {
                    dst: d,
                    a: Src::V(m),
                }));
            }
            4 => {
                let (a, b, c) = (pick(rng, &vals), pick(rng, &vals), pick(rng, &vals));
                vals.push(k.push(Inst::Fma { dst: d, a, b, c }));
            }
            5 => {
                let preds = [
                    CmpPred::UnordQ,
                    CmpPred::EqOq,
                    CmpPred::LtOs,
                    CmpPred::LeOs,
                    CmpPred::NeqUq,
                    CmpPred::GeOs,
                    CmpPred::GtOs,
                ];
                let (a, b) = (pick(rng, &vals), pick(rng, &vals));
                masks.push(k.push(Inst::Cmp {
                    pred: preds[rng.below(7)],
                    dst: d,
                    a,
                    b,
                }));
            }
            6 if !masks.is_empty() => {
                let m = Src::V(masks[rng.below(masks.len())]);
                let (t, fl) = (pick(rng, &vals), pick(rng, &vals));
                vals.push(k.push(Inst::Blend {
                    dst: d,
                    mask: m,
                    t,
                    f: fl,
                }));
            }
            7 => {
                let a = pick(rng, &vals);
                vals.push(k.push(Inst::Trunc { dst: d, a }));
            }
            _ => {
                let a = pick(rng, &vals);
                vals.push(k.push(Inst::Alu {
                    op: Alu::Mul,
                    dst: d,
                    a,
                    b: a,
                }));
            }
        }
    }
    for a in 0..n_add {
        let v = Src::V(vals[rng.below(vals.len())]);
        k.push(Inst::AccAdd { acc: a, v });
    }
    for o in 0..n_or {
        let v = if masks.is_empty() {
            Src::V(vals[0])
        } else {
            Src::V(masks[rng.below(masks.len())])
        };
        k.push(Inst::AccOr { acc: o, v });
    }
    // Store a few values, including old ones.
    let last = *vals.last().unwrap();
    k.push(Inst::Store {
        ptr: out,
        src: Src::V(last),
    });
    k
}

/// Argument blocks and buffers for `k` over `n` lanes.
struct Bufs {
    args: Vec<u64>,
    data: Vec<Vec<f64>>,
}

impl Bufs {
    fn new(k: &Kernel, n: usize, rng: &mut Rng) -> Bufs {
        let l = k.layout();
        let mut data: Vec<Vec<f64>> = (0..k.n_ptrs)
            .map(|_| (0..n).map(|_| rng.f()).collect())
            .collect();
        let mut args = vec![0u64; (l.size() as usize).div_ceil(8)];
        args[0] = (8 * n) as u64;
        args[1] = 17.0f64.to_bits();
        for (p, d) in data.iter_mut().enumerate() {
            args[l.ptr(p as u16) as usize / 8] = d.as_mut_ptr() as u64;
        }
        for s in 0..k.n_scalars {
            args[l.scalar(s) as usize / 8] = rng.f().to_bits();
        }
        Bufs { args, data }
    }

    fn snapshot(&self) -> (Vec<u64>, Vec<Vec<u64>>) {
        let ptrs_free: Vec<u64> = self.args.clone();
        let data = self
            .data
            .iter()
            .map(|d| d.iter().map(|x| x.to_bits()).collect())
            .collect();
        (ptrs_free, data)
    }

    fn duplicate(&self, k: &Kernel) -> Bufs {
        let l = k.layout();
        let mut b = Bufs {
            args: self.args.clone(),
            data: self.data.clone(),
        };
        for (p, d) in b.data.iter_mut().enumerate() {
            b.args[l.ptr(p as u16) as usize / 8] = d.as_mut_ptr() as u64;
        }
        b
    }
}

/// Compares two runs, treating any two NaNs as equal. NaN payloads are not
/// part of the contract: when two NaNs with different payloads meet, x86
/// returns the first operand's, and operand order can differ between the
/// kernel, Cranelift's `F64X2` code and the Rust reference. Every other
/// value, `±0.0` and `±Inf` included, must match bit for bit.
fn same(k: &Kernel, a: &Bufs, b: &Bufs, what: &str) {
    let l = k.layout();
    let eq = |x: u64, y: u64| x == y || (f(x).is_nan() && f(y).is_nan());
    for (p, (da, db)) in a.data.iter().zip(&b.data).enumerate() {
        for (j, (&x, &y)) in da.iter().zip(db).enumerate() {
            assert!(
                eq(x.to_bits(), y.to_bits()),
                "{what}: ptr {p} lane {j}: {x} vs {y}"
            );
        }
    }
    let skip = l.ptr(0) as usize / 8..l.scalar(0) as usize / 8;
    for (w, (&x, &y)) in a.args.iter().zip(&b.args).enumerate() {
        if !skip.contains(&w) {
            assert!(eq(x, y), "{what}: arg word {w}: {} vs {}", f(x), f(y));
        }
    }
    let _ = a.snapshot();
}

#[test]
fn allocation_matches_the_reference_under_pressure() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut spilled = 0;
    let mut stacked = 0;
    for case in 0..300 {
        let n_inst = 1 + rng.below(60);
        let n_add = rng.below(if case % 5 == 0 { 7 } else { 3 }) as u16;
        let n_or = rng.below(3) as u16;
        let iv = rng.below(2) == 0;
        let k = random_kernel(&mut rng, n_inst, n_add, n_or, iv);
        let lanes = if n_add > 0 {
            64
        } else {
            4 * (1 + rng.below(20))
        };
        for abi in [Abi::SysV, Abi::Win64] {
            let p = allocate(&k, abi).expect("fits");
            spilled += usize::from(p.n_spill > 0);
            stacked += usize::from(p.init.iter().any(|m| matches!(m, MInst::StoreSlot { .. })));
            let want = Bufs::new(&k, lanes, &mut Rng(case as u64 + 1));
            let got = want.duplicate(&k);
            let mut want = want;
            let mut got = got;
            unsafe {
                reference(&k, want.args.as_mut_ptr() as *mut u8);
                emulate(&p, got.args.as_mut_ptr() as *mut u8);
            }
            same(&k, &want, &got, &format!("case {case} {abi:?}"));
            // Encoding never panics, and the code ends with vzeroupper; ret
            // before its constant pool.
            let code = p.encode().unwrap();
            assert!(code.windows(4).any(|w| w == [0xC5, 0xF8, 0x77, 0xC3]));
        }
    }
    // The cases exercise spills and stack accumulators.
    assert!(spilled > 20, "only {spilled} programs spilled");
    assert!(
        stacked > 5,
        "only {stacked} programs kept accumulators on the stack"
    );
}

#[test]
fn accumulator_lanes_follow_the_f64x2_order() {
    // Lane k of the run adds into accumulator lane k % 8.
    let mut k = Kernel::default();
    let p = k.ptr();
    let a = k.acc_add();
    let d = k.vreg();
    k.push(Inst::Load { dst: d, ptr: p });
    k.push(Inst::AccAdd {
        acc: a,
        v: Src::V(d),
    });
    let prog = allocate(&k, Abi::SysV).unwrap();
    let mut data: Vec<f64> = (0..64).map(|i| (1u64 << i) as f64).collect();
    let l = k.layout();
    let mut args = vec![0u64; l.size() as usize / 8];
    args[0] = 512;
    args[l.ptr(p) as usize / 8] = data.as_mut_ptr() as u64;
    unsafe { emulate(&prog, args.as_mut_ptr() as *mut u8) };
    for j in 0..8 {
        let want: f64 = (0..8)
            .map(|g| (1u64 << (8 * g + j)) as f64)
            .fold(-0.0, |s, x| s + x);
        assert_eq!(f(args[l.add_out(a) as usize / 8 + j]), want, "lane {j}");
    }
}

#[test]
fn win64_saves_only_the_vector_registers_it_uses() {
    let mut k = Kernel::default();
    let p = k.ptr();
    let d = k.vreg();
    k.push(Inst::Load { dst: d, ptr: p });
    let e = k.vreg();
    k.push(Inst::Alu {
        op: Alu::Add,
        dst: e,
        a: Src::V(d),
        b: Src::V(d),
    });
    k.push(Inst::Store {
        ptr: p,
        src: Src::V(e),
    });
    let sysv = allocate(&k, Abi::SysV).unwrap().encode().unwrap();
    let win = allocate(&k, Abi::Win64).unwrap().encode().unwrap();
    // Temporaries come from ymm3 up, so this kernel touches no ymm6..15 and
    // the two ABIs differ only in the argument register.
    assert_eq!(sysv.len(), win.len());
    let mut big = Kernel::default();
    let p = big.ptr();
    let mut prev = big.vreg();
    big.push(Inst::Load { dst: prev, ptr: p });
    let mut live = vec![prev];
    for _ in 0..12 {
        let d = big.vreg();
        big.push(Inst::Alu {
            op: Alu::Mul,
            dst: d,
            a: Src::V(prev),
            b: Src::Const(KConst::Two),
        });
        live.push(d);
        prev = d;
    }
    for &v in &live {
        big.push(Inst::Store {
            ptr: p,
            src: Src::V(v),
        });
    }
    let win = allocate(&big, Abi::Win64).unwrap().encode().unwrap();
    // `vmovupd [rsp+d], xmm6` (c5 f9 11 74 24 ..) saves xmm6.
    assert!(win.windows(4).any(|w| w == [0xC5, 0xF9, 0x11, 0x74]));
    let sysv = allocate(&big, Abi::SysV).unwrap().encode().unwrap();
    assert!(!sysv.windows(4).any(|w| w == [0xC5, 0xF9, 0x11, 0x74]));
}

/// A kernel with `n_add` reduction accumulators, each adding one loaded
/// value.
fn reductions(n_add: u16) -> Kernel {
    let mut k = Kernel::default();
    let p = k.ptr();
    let d = k.vreg();
    let v = k.push(Inst::Load { dst: d, ptr: p });
    for _ in 0..n_add {
        let acc = k.acc_add();
        k.push(Inst::AccAdd { acc, v: Src::V(v) });
    }
    k
}

/// The generated code has no stack probes, so a frame that would reach
/// past `MAX_FRAME` bytes below the caller's stack pointer (and so might
/// skip the Windows guard page) is refused. The caller then keeps the
/// `F64X2` loop.
#[test]
fn oversized_frames_are_refused() {
    for abi in [Abi::SysV, Abi::Win64] {
        // 13 accumulator halves fit in registers past the minimum of free
        // temporaries; the rest take 32 bytes each on the stack.
        assert!(crate::x86_simd::compile(&reductions(40), abi).is_ok());
        for n_add in [57, 64, 161, 200] {
            let err = crate::x86_simd::compile(&reductions(n_add), abi).unwrap_err();
            assert!(
                err.0.contains("MAX_FRAME"),
                "{abi:?} n_add={n_add}: {err:?}"
            );
        }
        // Every kernel that is accepted stays within the limit.
        let mut largest = 0;
        for n_add in 0..80u16 {
            if crate::x86_simd::compile(&reductions(n_add), abi).is_ok() {
                largest = n_add;
            }
        }
        assert!((40..57).contains(&largest), "{abi:?}: largest {largest}");
    }
}

/// Counts stop at their caps instead of wrapping or panicking, even after
/// more than `u16::MAX` requests, and a kernel that passed a cap is refused.
#[test]
fn counts_past_their_caps_are_refused() {
    type Take = fn(&mut Kernel) -> u16;
    type Count = fn(&Kernel) -> u16;
    let takes: [(&str, Take, Count); 4] = [
        ("ptr", Kernel::ptr, |k| k.n_ptrs),
        ("scalar", Kernel::scalar, |k| k.n_scalars),
        ("acc_add", Kernel::acc_add, |k| k.n_add),
        ("acc_or", Kernel::acc_or, |k| k.n_or),
    ];
    for (what, take, count) in takes {
        let mut k = Kernel::default();
        for i in 0..MAX_COUNT {
            assert_eq!(take(&mut k), i, "{what}");
        }
        assert!(!k.over_capacity, "{what}");
        for _ in 0..70_000u32 {
            take(&mut k);
        }
        assert!(k.over_capacity, "{what}");
        assert_eq!(count(&k), MAX_COUNT, "{what}");
        for abi in [Abi::SysV, Abi::Win64] {
            let err = allocate(&k, abi).unwrap_err();
            assert!(err.0.contains("too many"), "{what}: {err:?}");
            assert!(crate::x86_simd::compile(&k, abi).is_err(), "{what}");
        }
    }
    let mut k = Kernel {
        n_vregs: VReg::MAX - 1,
        ..Kernel::default()
    };
    k.vreg();
    assert!(k.over_capacity);
    assert!(allocate(&k, Abi::SysV).is_err());
    // A pointer count over MAX_PTRS but under the cap is refused too.
    let mut k = Kernel::default();
    for _ in 0..=MAX_PTRS {
        k.ptr();
    }
    assert!(!k.over_capacity);
    assert!(allocate(&k, Abi::SysV).is_err());
}

// ---- the machine code itself ------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod native {
    use super::*;

    unsafe fn run_native(code: &[u8], abi: Abi, args: *mut u8) {
        let mem = crate::memory::ExecMem::install(code).expect("exec memory");
        match abi {
            Abi::SysV => {
                let f: extern "sysv64" fn(*mut u8) = std::mem::transmute(mem.ptr());
                f(args)
            }
            Abi::Win64 => {
                let f: extern "win64" fn(*mut u8) = std::mem::transmute(mem.ptr());
                f(args)
            }
        }
    }

    #[test]
    fn machine_code_matches_the_reference() {
        if !crate::x86_simd::host_supports() {
            eprintln!("skipped: this CPU lacks AVX2 or FMA");
            return;
        }
        let mut rng = Rng(0x0123_4567_89AB_CDEF);
        for case in 0..300 {
            let n_inst = 1 + rng.below(60);
            let n_add = rng.below(if case % 5 == 0 { 7 } else { 3 }) as u16;
            let n_or = rng.below(3) as u16;
            let iv = rng.below(2) == 0;
            let k = random_kernel(&mut rng, n_inst, n_add, n_or, iv);
            let lanes = if n_add > 0 {
                64
            } else {
                4 * (1 + rng.below(20))
            };
            for abi in [Abi::SysV, Abi::Win64] {
                let code = crate::x86_simd::compile(&k, abi).unwrap();
                let mut want = Bufs::new(&k, lanes, &mut Rng(case as u64 + 1));
                let mut got = want.duplicate(&k);
                unsafe {
                    reference(&k, want.args.as_mut_ptr() as *mut u8);
                    run_native(&code, abi, got.args.as_mut_ptr() as *mut u8);
                }
                same(&k, &want, &got, &format!("native case {case} {abi:?}"));
            }
        }
    }

    /// A kernel that takes every pointer register and every vector register
    /// keeps the Win64 callee-saved state: xmm6..xmm15 (low 128 bits), rsi,
    /// rdi, rbx, rbp and r12..r15.
    #[test]
    fn win64_preserves_callee_saved_registers() {
        if !crate::x86_simd::host_supports() {
            eprintln!("skipped: this CPU lacks AVX2 or FMA");
            return;
        }
        let mut k = Kernel::default();
        let ptrs: Vec<u16> = (0..MAX_PTRS).map(|_| k.ptr()).collect();
        let mut live = Vec::new();
        for &p in &ptrs {
            let d = k.vreg();
            live.push(k.push(Inst::Load { dst: d, ptr: p }));
        }
        let mut acc = live[0];
        for &v in &live[1..] {
            let d = k.vreg();
            acc = k.push(Inst::Alu {
                op: Alu::Add,
                dst: d,
                a: Src::V(acc),
                b: Src::V(v),
            });
        }
        // Every load stays live to the end.
        for (&p, &v) in ptrs.iter().zip(&live) {
            let d = k.vreg();
            k.push(Inst::Alu {
                op: Alu::Sub,
                dst: d,
                a: Src::V(v),
                b: Src::V(acc),
            });
            k.push(Inst::Store {
                ptr: p,
                src: Src::V(d),
            });
        }
        let prog = allocate(&k, Abi::Win64).unwrap();
        assert!(prog
            .body
            .iter()
            .flatten()
            .any(|m| format!("{m:?}").contains("Ymm(15)")));
        let code = prog.encode().unwrap();
        let mem = crate::memory::ExecMem::install(&code).expect("exec memory");
        let mut rng = Rng(7);
        let mut bufs = Bufs::new(&k, 12, &mut rng);
        let mut want = bufs.duplicate(&k);
        unsafe { reference(&k, want.args.as_mut_ptr() as *mut u8) };
        let seed: [u64; 20] =
            std::array::from_fn(|i| 0x1111_1111_1111_1111u64.wrapping_mul(i as u64 + 3));
        let mut after = [0u64; 23];
        unsafe {
            std::arch::asm!(
                "movups xmm6, [r12]",
                "movups xmm7, [r12 + 16]",
                "movups xmm8, [r12 + 32]",
                "movups xmm9, [r12 + 48]",
                "movups xmm10, [r12 + 64]",
                "movups xmm11, [r12 + 80]",
                "movups xmm12, [r12 + 96]",
                "movups xmm13, [r12 + 112]",
                "movups xmm14, [r12 + 128]",
                "movups xmm15, [r12 + 144]",
                "mov rsi, 0x5151",
                "mov rdi, 0xD1D1",
                "mov r15, 0xF1F1",
                // Rust enters `asm!` with rsp 16-byte aligned, so 32 bytes
                // of Win64 shadow space keep it aligned at the call.
                "sub rsp, 32",
                "call r14",
                "add rsp, 32",
                "movups [r13], xmm6",
                "movups [r13 + 16], xmm7",
                "movups [r13 + 32], xmm8",
                "movups [r13 + 48], xmm9",
                "movups [r13 + 64], xmm10",
                "movups [r13 + 80], xmm11",
                "movups [r13 + 96], xmm12",
                "movups [r13 + 112], xmm13",
                "movups [r13 + 128], xmm14",
                "movups [r13 + 144], xmm15",
                "mov [r13 + 160], rsi",
                "mov [r13 + 168], rdi",
                "mov [r13 + 176], r15",
                in("r12") seed.as_ptr(),
                in("r13") after.as_mut_ptr(),
                in("r14") mem.ptr(),
                in("rcx") bufs.args.as_mut_ptr(),
                out("rsi") _,
                out("rdi") _,
                out("r15") _,
                // `clobber_abi("win64")` leaves out xmm6..xmm15, which this
                // block loads itself.
                out("xmm6") _,
                out("xmm7") _,
                out("xmm8") _,
                out("xmm9") _,
                out("xmm10") _,
                out("xmm11") _,
                out("xmm12") _,
                out("xmm13") _,
                out("xmm14") _,
                out("xmm15") _,
                clobber_abi("win64"),
            );
        }
        assert_eq!(&after[..20], &seed[..], "xmm6..xmm15");
        assert_eq!(&after[20..], &[0x5151, 0xD1D1, 0xF1F1], "rsi, rdi, r15");
        same(&k, &want, &bufs, "win64 kernel");
    }
}
