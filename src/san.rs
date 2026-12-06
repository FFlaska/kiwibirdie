//! Standard algebraic notation: formatting and (lenient) parsing.

use crate::board::*;

const LETTER: [char; 6] = ['P', 'N', 'B', 'R', 'Q', 'K'];

fn file_ch(sq: usize) -> char {
    (b'a' + (sq & 7) as u8) as char
}
fn rank_ch(sq: usize) -> char {
    (b'1' + (sq >> 3) as u8) as char
}

/// Body of the SAN string with a chosen disambiguation level (0 none, 1 file, 2 rank, 3 both).
fn body(pos: &Position, m: Move, disamb: u8, with_x: bool) -> String {
    if m.flag() == F_KCASTLE {
        return "O-O".into();
    }
    if m.flag() == F_QCASTLE {
        return "O-O-O".into();
    }
    let pt = (pos.board[m.from()] % 6) as usize;
    let mut s = String::new();
    if pt == PAWN {
        if m.is_capture() {
            s.push(file_ch(m.from()));
            if with_x {
                s.push('x');
            }
        }
    } else {
        s.push(LETTER[pt]);
        if disamb & 1 != 0 {
            s.push(file_ch(m.from()));
        }
        if disamb & 2 != 0 {
            s.push(rank_ch(m.from()));
        }
        if m.is_capture() && with_x {
            s.push('x');
        }
    }
    s.push(file_ch(m.to()));
    s.push(rank_ch(m.to()));
    if m.is_promo() {
        if with_x {
            s.push('=');
        }
        s.push(LETTER[m.promo_pt()]);
    }
    s
}

fn needed_disamb(pos: &Position, m: Move, legal: &[Move]) -> u8 {
    let pt = pos.board[m.from()] % 6;
    if pt as usize == PAWN || pt as usize == KING {
        return 0;
    }
    let (mut any, mut same_file, mut same_rank) = (false, false, false);
    for &o in legal {
        if o != m && o.to() == m.to() && o.from() != m.from() && pos.board[o.from()] % 6 == pt {
            any = true;
            same_file |= o.from() & 7 == m.from() & 7;
            same_rank |= o.from() >> 3 == m.from() >> 3;
        }
    }
    if !any {
        0
    } else if !same_file {
        1
    } else if !same_rank {
        2
    } else {
        3
    }
}

pub fn to_san(pos: &Position, m: Move) -> String {
    let legal = pos.legal_moves();
    let mut s = body(pos, m, needed_disamb(pos, m, &legal), true);
    let mut child = *pos;
    child.make(m);
    if child.in_check() {
        s.push(if child.legal_moves().is_empty() { '#' } else { '+' });
    }
    s
}

fn normalize(s: &str) -> String {
    s.replace("e.p.", "")
        .chars()
        .filter(|c| !matches!(c, 'x' | 'X' | ':' | '+' | '#' | '=' | '!' | '?' | '-' | ' ' | '(' | ')'))
        .map(|c| if c == '0' { 'O' } else { c })
        .collect()
}

/// Parses SAN ("Nf3", "exd5", "O-O", "e8=Q") or coordinate notation ("g1f3", "e7e8q").
pub fn parse_move(pos: &Position, input: &str) -> Result<Move, String> {
    let legal = pos.legal_moves();
    let raw = input.trim();
    if raw.is_empty() {
        return Err("empty move".into());
    }
    // Coordinate notation
    let low = raw.to_ascii_lowercase().replace(['-', 'x', '='], "");
    for &m in &legal {
        let u = m.to_uci();
        if u == low || (m.is_promo() && m.promo_pt() == QUEEN && u[..4] == low) {
            return Ok(m);
        }
    }
    let want = normalize(raw);
    let variants = |m: Move| -> Vec<String> {
        let mut v: Vec<String> = (0..4).map(|d| normalize(&body(pos, m, d, false))).collect();
        if m.is_promo() && m.promo_pt() == QUEEN {
            let b = normalize(&body(pos, m, 0, false));
            v.push(b[..b.len() - 1].to_string()); // "e8" means "e8=Q"
        }
        v
    };
    for case_sensitive in [true, false] {
        let eq = |a: &str, b: &str| if case_sensitive { a == b } else { a.eq_ignore_ascii_case(b) };
        let hits: Vec<Move> =
            legal.iter().copied().filter(|&m| variants(m).iter().any(|v| eq(v, &want))).collect();
        if hits.len() == 1 {
            return Ok(hits[0]);
        }
        if hits.len() > 1 {
            // Prefer the move whose canonical SAN is exactly what was typed.
            let exact: Vec<Move> = hits
                .iter()
                .copied()
                .filter(|&m| eq(&normalize(&body(pos, m, needed_disamb(pos, m, &legal), false)), &want))
                .collect();
            if exact.len() == 1 {
                return Ok(exact[0]);
            }
            let names: Vec<String> = hits.iter().map(|&m| to_san(pos, m)).collect();
            return Err(format!("ambiguous - did you mean one of: {}?", names.join(", ")));
        }
    }
    Err(format!("'{}' is not a legal move here", raw))
}
