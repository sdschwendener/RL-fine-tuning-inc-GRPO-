//! Comparing mathematical answers.
//!
//! A solution's final answer is the last `\boxed{}`, the text after `####` or
//! "answer is", or for prose the last number. It is reduced to a canonical
//! key: LaTeX spacing and wrappers are removed, and numbers become exact
//! fractions, so `0.5`, `1/2` and `$\dfrac{1}{2}$` all give `1/2`, and
//! `1,000.0` gives `1000`.

/// The canonical form of the final answer in `text`, or `None` if it has none.
pub fn key(text: &str) -> Option<String> {
    canonical(final_answer(text)?)
}

fn final_answer(text: &str) -> Option<&str> {
    if let Some(boxed) = last_command_argument(text, &["\\boxed", "\\fbox"]) {
        return Some(boxed);
    }
    // ASCII lowercasing keeps byte offsets, so positions map back to `text`.
    let lower = text.to_ascii_lowercase();
    for marker in ["####", "answer is", "answer:"] {
        if let Some(at) = lower.rfind(marker) {
            let rest = text[at + marker.len()..].trim_start_matches([' ', ':']);
            return rest.lines().next();
        }
    }
    if !is_prose(text) {
        return Some(text);
    }
    last_number(text).or(Some(text))
}

/// The braced argument of the last of `commands`, such as `\boxed{...}`.
fn last_command_argument<'a>(text: &'a str, commands: &[&str]) -> Option<&'a str> {
    let at = commands
        .iter()
        .filter_map(|c| text.rfind(c).map(|i| i + c.len()))
        .max()?;
    braced(text[at..].trim_start())
}

/// The contents of the brace group `text` starts with.
fn braced(text: &str) -> Option<&str> {
    let body = text.strip_prefix('{')?;
    let mut depth = 1;
    for (i, c) in body.char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&body[..i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Words of three or more letters that are not LaTeX commands mark prose.
fn is_prose(text: &str) -> bool {
    let mut run = 0;
    let mut command = false;
    for c in text.chars() {
        if c.is_ascii_alphabetic() {
            run += 1;
            if run >= 3 && !command {
                return true;
            }
        } else {
            run = 0;
            command = c == '\\';
        }
    }
    false
}

/// The last number written in `text`, with its sign, commas and decimals.
fn last_number(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let end = bytes.iter().rposition(u8::is_ascii_digit)? + 1;
    let mut start = end;
    while start > 0
        && (bytes[start - 1].is_ascii_digit() || matches!(bytes[start - 1], b'.' | b','))
    {
        start -= 1;
    }
    while start < end && !bytes[start].is_ascii_digit() {
        start += 1;
    }
    if start > 0 && bytes[start - 1] == b'-' {
        start -= 1;
    }
    Some(&text[start..end])
}

/// LaTeX that changes how an answer looks but not what it is.
const NOISE: [&str; 14] = [
    "\\left",
    "\\right",
    "\\displaystyle",
    "\\!",
    "\\,",
    "\\;",
    "\\:",
    "\\ ",
    "^\\circ",
    "^{\\circ}",
    "\\%",
    "%",
    "\\$",
    "$",
];

/// LaTeX wrappers around words: their contents count, unless they are units.
const WORDS: [&str; 4] = ["\\text", "\\textbf", "\\mathrm", "\\mbox"];

fn canonical(answer: &str) -> Option<String> {
    // A number followed by units, such as `18 \text{ dollars}`, is that number.
    let mut bare = answer.to_owned();
    for wrapper in WORDS {
        bare = remove(&bare, wrapper);
    }
    if let Some(number) = clean(&bare).filter(|s| rational(s).is_some()) {
        return Some(normal(&number));
    }
    let mut s = answer.to_owned();
    for wrapper in WORDS {
        s = unwrap(&s, wrapper);
    }
    clean(&s).map(|s| normal(&s))
}

/// The answer without spacing, decoration or a lone variable assignment.
fn clean(answer: &str) -> Option<String> {
    let mut s = answer.trim().trim_end_matches('.').to_owned();
    for noise in NOISE {
        s = s.replace(noise, "");
    }
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac");
    s.retain(|c| !c.is_whitespace());
    // A lone variable assignment such as `x=5` answers with its value.
    if let [name, b'=', _, ..] = s.as_bytes() {
        if name.is_ascii_alphabetic() {
            s.drain(..2);
        }
    }
    (!s.is_empty()).then_some(s)
}

/// Numbers as reduced fractions; anything else unchanged.
fn normal(s: &str) -> String {
    match rational(s) {
        Some((n, 1)) => n.to_string(),
        Some((n, d)) => format!("{n}/{d}"),
        None => s.to_owned(),
    }
}

/// Delete every `\command{x}` with its contents.
fn remove(text: &str, command: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find(command) {
        let after = &rest[at + command.len()..];
        match braced(after) {
            Some(inner) => {
                out.push_str(&rest[..at]);
                rest = &after[inner.len() + 2..];
            }
            None => {
                out.push_str(&rest[..at + command.len()]);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Replace every `\command{x}` with `x`.
fn unwrap(text: &str, command: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find(command) {
        let after = &rest[at + command.len()..];
        // `\text` must not match the start of `\textbf`.
        match braced(after) {
            Some(inner) => {
                out.push_str(&rest[..at]);
                out.push_str(inner);
                rest = &after[inner.len() + 2..];
            }
            None => {
                out.push_str(&rest[..at + command.len()]);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// An exact fraction in lowest terms, with a positive denominator.
fn rational(s: &str) -> Option<(i128, i128)> {
    let (negative, s) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    let (n, d) = if let Some(rest) = s.strip_prefix("\\frac") {
        let top = braced(rest)?;
        let bottom = braced(&rest[top.len() + 2..])?;
        if rest.len() != top.len() + bottom.len() + 4 {
            return None;
        }
        divide(decimal(top)?, decimal(bottom)?)?
    } else if let Some((top, bottom)) = s.split_once('/') {
        divide(decimal(top)?, decimal(bottom)?)?
    } else {
        decimal(s)?
    };
    let g = gcd(n, d);
    let (n, d) = (n / g, d / g);
    Some((if negative { -n } else { n }, d))
}

fn divide((a, b): (i128, i128), (c, d): (i128, i128)) -> Option<(i128, i128)> {
    if c == 0 {
        return None;
    }
    Some((a.checked_mul(d)?, b.checked_mul(c)?))
}

/// A non-negative decimal such as `1,250.50` as a fraction.
fn decimal(s: &str) -> Option<(i128, i128)> {
    let s = without_thousands_commas(s)?;
    let (whole, fraction) = s.split_once('.').unwrap_or((&s, ""));
    if whole.is_empty() && fraction.is_empty() {
        return None;
    }
    if !whole
        .bytes()
        .chain(fraction.bytes())
        .all(|b| b.is_ascii_digit())
        || whole.len() + fraction.len() > 30
    {
        return None;
    }
    let digits: i128 = format!("{whole}{fraction}").parse().ok()?;
    Some((digits, 10_i128.pow(fraction.len() as u32)))
}

/// `1,000` becomes `1000`; commas anywhere but between groups of three digits
/// mean something else, such as a list.
fn without_thousands_commas(s: &str) -> Option<String> {
    let whole = s.split('.').next().unwrap_or(s);
    if !whole.contains(',') {
        return Some(s.to_owned());
    }
    let groups: Vec<&str> = whole.split(',').collect();
    let valid = (1..=3).contains(&groups[0].len()) && groups[1..].iter().all(|g| g.len() == 3);
    valid.then(|| s.replace(',', ""))
}

fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

#[cfg(test)]
mod tests {
    use super::key;

    #[test]
    fn equal_answers_share_a_key() {
        for (a, b) in [
            ("0.5", "1/2"),
            ("\\frac{1}{2}", "$\\dfrac{1}{2}$"),
            ("1,000", "1000.0"),
            ("-3", "The total is -3 degrees."),
            (
                "18",
                "Janet sells 16 - 3 - 4 = 9 eggs, earning 9 * 2 = 18 dollars.\n#### 18",
            ),
            ("x^2+1", "So the answer is $x^2 + 1$."),
            ("\\frac{\\sqrt{3}}{2}", "\\boxed{\\frac{\\sqrt{3}}{2}}"),
            ("90", "\\boxed{90^\\circ}"),
            ("5", "x = 5"),
            ("\\text{Monday}", "The day is \\boxed{\\text{Monday}}."),
            ("12", "\\boxed{ 12 }"),
            ("18", "\\boxed{18 \\text{ dollars}}"),
            ("5", "\\boxed{5\\,\\mathrm{cm}}"),
        ] {
            assert_eq!(key(a), key(b), "{a:?} and {b:?}");
            assert!(key(a).is_some(), "{a:?}");
        }
    }

    #[test]
    fn different_answers_differ() {
        for (a, b) in [
            ("1/2", "1/3"),
            ("1,2", "12"),
            ("2", "\\boxed{3}"),
            ("x^2+1", "x^2-1"),
            ("10", "100"),
            ("2", "2x"),
        ] {
            assert_ne!(key(a), key(b), "{a:?} and {b:?}");
        }
        assert_eq!(key(""), None);
        assert_eq!(key("   "), None);
    }

    #[test]
    fn the_last_boxed_answer_wins() {
        assert_eq!(
            key("First \\boxed{2}, then corrected: \\boxed{4}"),
            key("4")
        );
        assert_eq!(key("\\boxed{\\frac{3}{6}}"), Some("1/2".into()));
    }
}
