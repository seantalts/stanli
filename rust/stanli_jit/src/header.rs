//! The numbers that this crate shares with the runtime, read from the
//! runtime's runtime/include/stanli/stanli_jit.h when the crate is built, so
//! that the crate holds no copy of them. A name the header does not define,
//! or a value this reader does not understand, fails the build.

/// The C ABI header. The crate builds only inside the stanli tree
/// (`publish = false`), so it reads the runtime's file and keeps no copy.
pub(crate) const HEADER: &[u8] = include_bytes!("../../../runtime/include/stanli/stanli_jit.h");

/// The value of `#define NAME VALUE` in the header. VALUE is a number,
/// decimal or 0x hexadecimal with an optional `u`, or such numbers joined by
/// `<<` or `*` and evaluated left to right, in parentheses or not.
pub const fn define(name: &str) -> u64 {
    let n = name.as_bytes();
    let mut i = 0;
    while i + 9 + n.len() <= HEADER.len() {
        if (i == 0 || HEADER[i - 1] == b'\n')
            && starts(i, b"#define ")
            && starts(i + 8, n)
            && HEADER[i + 8 + n.len()] == b' '
        {
            return value(i + 9 + n.len());
        }
        i += 1;
    }
    panic!("stanli_jit.h does not define a name that the crate reads");
}

const fn starts(at: usize, p: &[u8]) -> bool {
    if at + p.len() > HEADER.len() {
        return false;
    }
    let mut k = 0;
    while k < p.len() {
        if HEADER[at + k] != p[k] {
            return false;
        }
        k += 1;
    }
    true
}

const fn spaces(mut i: usize) -> usize {
    while i < HEADER.len() && HEADER[i] == b' ' {
        i += 1;
    }
    i
}

const fn value(i: usize) -> u64 {
    let mut i = spaces(i);
    let paren = HEADER[i] == b'(';
    if paren {
        i += 1;
    }
    let (mut acc, next) = number(spaces(i));
    i = spaces(next);
    loop {
        if starts(i, b"<<") {
            let (v, next) = number(spaces(i + 2));
            acc <<= v;
            i = spaces(next);
        } else if HEADER[i] == b'*' {
            let (v, next) = number(spaces(i + 1));
            acc *= v;
            i = spaces(next);
        } else {
            break;
        }
    }
    if paren {
        assert!(HEADER[i] == b')', "unbalanced value in stanli_jit.h");
        i = spaces(i + 1);
    }
    // A checkout that converts line endings (core.autocrlf on Windows) ends
    // the line with "\r\n".
    if HEADER[i] == b'\r' {
        i += 1;
    }
    assert!(
        HEADER[i] == b'\n',
        "a value in stanli_jit.h that header.rs cannot read"
    );
    acc
}

const fn number(mut i: usize) -> (u64, usize) {
    let hex = starts(i, b"0x");
    if hex {
        i += 2;
    }
    let base = if hex { 16 } else { 10 };
    let mut v: u64 = 0;
    let mut digits = 0;
    while i < HEADER.len() {
        let c = HEADER[i];
        let d = match c {
            b'0'..=b'9' => (c - b'0') as u64,
            b'a'..=b'f' if hex => (c - b'a' + 10) as u64,
            b'A'..=b'F' if hex => (c - b'A' + 10) as u64,
            _ => break,
        };
        v = v * base + d;
        digits += 1;
        i += 1;
    }
    assert!(
        digits > 0,
        "a value in stanli_jit.h that header.rs cannot read"
    );
    if i < HEADER.len() && (HEADER[i] == b'u' || HEADER[i] == b'U') {
        i += 1;
    }
    (v, i)
}
