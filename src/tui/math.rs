//! # LaTeX maths to Unicode text
//!
//! Models write formulas as LaTeX, inline in `$...$` and as `$$...$$` blocks. A
//! terminal has no typesetting engine, so [`render`] rewrites the constructs
//! that carry most of the meaning into Unicode: Greek letters, operators and
//! relations, accents, fractions, roots, and super- and subscripts.
//!
//! Anything it does not recognise keeps its text without the backslash, so a
//! formula never loses content just because it cannot be styled.
//!
//! ## References
//!
//! - LaTeX maths commands: <https://en.wikibooks.org/wiki/LaTeX/Mathematics>
//! - Unicode subscripts and superscripts:
//!   <https://en.wikipedia.org/wiki/Unicode_subscripts_and_superscripts>
//! - Combining diacritical marks: <https://en.wikipedia.org/wiki/Combining_Diacritical_Marks>

/// Rewrite the LaTeX `source` as Unicode text.
pub(super) fn render(source: &str) -> String {
    Renderer::new(source).run()
}

/// A cursor over the characters of one formula.
struct Renderer {
    /// The formula, as characters, so a grapheme can be consumed one at a time.
    chars: Vec<char>,
    /// Index of the next character to read.
    pos: usize,
}

impl Renderer {
    /// A renderer at the start of `source`.
    fn new(source: &str) -> Self {
        Self {
            chars: source.chars().collect(),
            pos: 0,
        }
    }

    /// Render the whole formula.
    fn run(mut self) -> String {
        self.render_until(None).trim().to_string()
    }

    /// Render until the end, or until `stop`, the `}` that closes a group.
    fn render_until(&mut self, stop: Option<char>) -> String {
        let mut out = String::new();

        while let Some(&ch) = self.chars.get(self.pos) {
            if Some(ch) == stop {
                break;
            }

            match ch {
                '\\' => self.command(&mut out),
                '^' => {
                    self.pos += 1;
                    let argument = self.argument();
                    out.push_str(&script(&argument, superscript, '^'));
                }
                '_' => {
                    self.pos += 1;
                    let argument = self.argument();
                    out.push_str(&script(&argument, subscript, '_'));
                }
                // Grouping braces carry no meaning once the layout is gone.
                '{' | '}' => self.pos += 1,
                _ => {
                    out.push(ch);
                    self.pos += 1;
                }
            }
        }

        out
    }

    /// The next argument: a `{group}`, a command, or a single character.
    fn argument(&mut self) -> String {
        while self.chars.get(self.pos) == Some(&' ') {
            self.pos += 1;
        }

        match self.chars.get(self.pos).copied() {
            Some('{') => {
                self.pos += 1;
                let inner = self.render_until(Some('}'));

                if self.chars.get(self.pos) == Some(&'}') {
                    self.pos += 1;
                }

                inner
            }
            Some('\\') => {
                let mut out = String::new();
                self.command(&mut out);
                out
            }
            Some(ch) => {
                self.pos += 1;
                ch.to_string()
            }
            None => String::new(),
        }
    }

    /// Handle a command; `self.pos` is on its backslash.
    fn command(&mut self, out: &mut String) {
        self.pos += 1;

        let Some(&ch) = self.chars.get(self.pos) else {
            out.push('\\');
            return;
        };

        if !ch.is_alphabetic() {
            self.pos += 1;
            symbol_char(ch, out);
            return;
        }

        let start = self.pos;
        while self
            .chars
            .get(self.pos)
            .is_some_and(|next| next.is_alphabetic())
        {
            self.pos += 1;
        }

        let name: String = self.chars[start..self.pos].iter().collect();
        self.named(&name, out);
    }

    /// Handle the command `name`.
    fn named(&mut self, name: &str, out: &mut String) {
        match name {
            "frac" | "dfrac" | "tfrac" | "cfrac" => {
                let numerator = self.argument();
                let denominator = self.argument();

                out.push_str(&fraction(&numerator, &denominator));
            }
            "sqrt" => {
                let radicand = self.argument();
                out.push_str(&root(&radicand));
            }
            "hat" | "widehat" => self.accent('\u{0302}', out),
            "bar" | "overline" => self.accent('\u{0304}', out),
            "tilde" | "widetilde" => self.accent('\u{0303}', out),
            "vec" => self.accent('\u{20d7}', out),
            "dot" => self.accent('\u{0307}', out),
            // `\left(` and `\right)` only ever chose a delimiter size.
            "left" | "right" => self.delimiter(out),
            // A command that only changed the typeface: keep its text.
            "text" | "textrm" | "textnormal" | "mbox" | "mathrm" | "mathit" | "mathbf"
            | "mathsf" | "mathtt" | "operatorname" => out.push_str(&self.argument()),
            "quad" => out.push_str("  "),
            "qquad" => out.push_str("    "),
            // Layout hints that change nothing once the formula is flat.
            "displaystyle" | "textstyle" | "scriptstyle" | "limits" | "nolimits" | "big"
            | "Big" | "bigg" | "Bigg" | "bigl" | "bigr" | "Bigl" | "Bigr" => {}
            _ => match symbol(name) {
                Some(text) => out.push_str(text),
                // Unknown: keep what it wraps, if it wraps anything.
                None => {
                    if self.chars.get(self.pos) == Some(&'{') {
                        out.push_str(&self.argument());
                    }
                }
            },
        }
    }

    /// Put the combining mark `mark` over the next argument.
    fn accent(&mut self, mark: char, out: &mut String) {
        let base = self.argument();

        if !base.is_empty() {
            out.push_str(&base);
            out.push(mark);
        }
    }

    /// Keep the delimiter of a `\left...\right...` pair, dropping a `\left.`.
    fn delimiter(&mut self, out: &mut String) {
        match self.chars.get(self.pos).copied() {
            Some('\\') => self.command(out),
            Some(ch) => {
                self.pos += 1;

                if ch != '.' {
                    out.push(ch);
                }
            }
            None => {}
        }
    }
}

/// A non-alphabetic command, such as `\,` or `\{`.
fn symbol_char(ch: char, out: &mut String) {
    match ch {
        // Spacing commands and `\\`, a row break, become plain spaces.
        ',' | ';' | ':' | ' ' | '\\' => out.push(' '),
        '!' => {}
        '|' => out.push('‖'),
        other => out.push(other),
    }
}

/// Super- or subscript the command's argument, keeping the marker when a
/// character has no Unicode form.
fn script(argument: &str, map: fn(char) -> Option<char>, marker: char) -> String {
    let mapped: Option<String> = argument.chars().map(map).collect();

    mapped.unwrap_or_else(|| format!("{marker}{argument}"))
}

/// `numerator/denominator`, parenthesised where the flat form would read
/// differently from the typeset one.
fn fraction(numerator: &str, denominator: &str) -> String {
    format!("{}/{}", operand(numerator), operand(denominator))
}

/// A square root over `radicand`.
fn root(radicand: &str) -> String {
    if is_atom(radicand) {
        format!("√{radicand}")
    } else {
        format!("√({radicand})")
    }
}

/// The operand, in parentheses when it is not already a single atom.
fn operand(text: &str) -> String {
    if is_atom(text) {
        text.to_string()
    } else {
        format!("({text})")
    }
}

/// Whether `text` reads unambiguously without extra parentheses.
fn is_atom(text: &str) -> bool {
    // An empty operand has nothing to bind, and one already in brackets
    // needs no second pair.
    if text.is_empty() || is_bracketed(text) {
        return true;
    }

    let mut chars = text.chars();

    match (chars.next(), chars.next()) {
        (Some(only), None) => !only.is_whitespace() && !is_operator(only),
        _ => false,
    }
}

/// Whether `text` is already wrapped in matching brackets.
fn is_bracketed(text: &str) -> bool {
    (text.starts_with('(') && text.ends_with(')')) || (text.starts_with('[') && text.ends_with(']'))
}

/// Whether `ch` joins operands, so a multi-character expression needs
/// parentheses to keep its meaning.
fn is_operator(ch: char) -> bool {
    matches!(
        ch,
        '+' | '-' | '−' | '=' | '<' | '>' | '/' | '*' | '×' | '÷' | '±' | '∓'
    )
}

/// The Unicode text of each LaTeX command, grouped by family.
const SYMBOLS: &[(&str, &str)] = &[
    // Greek, lower case.
    ("alpha", "α"),
    ("beta", "β"),
    ("gamma", "γ"),
    ("delta", "δ"),
    ("epsilon", "ε"),
    ("varepsilon", "ε"),
    ("zeta", "ζ"),
    ("eta", "η"),
    ("theta", "θ"),
    ("vartheta", "ϑ"),
    ("iota", "ι"),
    ("kappa", "κ"),
    ("lambda", "λ"),
    ("mu", "μ"),
    ("nu", "ν"),
    ("xi", "ξ"),
    ("omicron", "ο"),
    ("pi", "π"),
    ("varpi", "ϖ"),
    ("rho", "ρ"),
    ("varrho", "ϱ"),
    ("sigma", "σ"),
    ("varsigma", "ς"),
    ("tau", "τ"),
    ("upsilon", "υ"),
    ("phi", "φ"),
    ("varphi", "ϕ"),
    ("chi", "χ"),
    ("psi", "ψ"),
    ("omega", "ω"),
    // Greek, upper case.
    ("Gamma", "Γ"),
    ("Delta", "Δ"),
    ("Theta", "Θ"),
    ("Lambda", "Λ"),
    ("Xi", "Ξ"),
    ("Pi", "Π"),
    ("Sigma", "Σ"),
    ("Upsilon", "Υ"),
    ("Phi", "Φ"),
    ("Psi", "Ψ"),
    ("Omega", "Ω"),
    // Operators and relations.
    ("times", "×"),
    ("cdot", "·"),
    ("div", "÷"),
    ("pm", "±"),
    ("mp", "∓"),
    ("ast", "∗"),
    ("star", "⋆"),
    ("circ", "∘"),
    ("bullet", "•"),
    ("leq", "≤"),
    ("le", "≤"),
    ("geq", "≥"),
    ("ge", "≥"),
    ("neq", "≠"),
    ("ne", "≠"),
    ("equiv", "≡"),
    ("approx", "≈"),
    ("sim", "∼"),
    ("simeq", "≃"),
    ("cong", "≅"),
    ("propto", "∝"),
    ("ll", "≪"),
    ("gg", "≫"),
    ("lt", "<"),
    ("gt", ">"),
    ("infty", "∞"),
    ("partial", "∂"),
    ("nabla", "∇"),
    ("sum", "∑"),
    ("prod", "∏"),
    ("coprod", "∐"),
    ("int", "∫"),
    ("iint", "∬"),
    ("iiint", "∭"),
    ("oint", "∮"),
    ("in", "∈"),
    ("notin", "∉"),
    ("ni", "∋"),
    ("subset", "⊂"),
    ("subseteq", "⊆"),
    ("supset", "⊃"),
    ("supseteq", "⊇"),
    ("cup", "∪"),
    ("cap", "∩"),
    ("setminus", "∖"),
    ("emptyset", "∅"),
    ("varnothing", "∅"),
    ("forall", "∀"),
    ("exists", "∃"),
    ("nexists", "∄"),
    ("neg", "¬"),
    ("lnot", "¬"),
    ("land", "∧"),
    ("wedge", "∧"),
    ("lor", "∨"),
    ("vee", "∨"),
    ("oplus", "⊕"),
    ("otimes", "⊗"),
    ("perp", "⊥"),
    ("parallel", "∥"),
    ("angle", "∠"),
    // Arrows.
    ("to", "→"),
    ("rightarrow", "→"),
    ("leftarrow", "←"),
    ("gets", "←"),
    ("Rightarrow", "⇒"),
    ("implies", "⇒"),
    ("Leftarrow", "⇐"),
    ("leftrightarrow", "↔"),
    ("Leftrightarrow", "⇔"),
    ("iff", "⇔"),
    ("mapsto", "↦"),
    ("uparrow", "↑"),
    ("downarrow", "↓"),
    // Dots, marks and brackets.
    ("dots", "…"),
    ("ldots", "…"),
    ("textellipsis", "…"),
    ("cdots", "⋯"),
    ("vdots", "⋮"),
    ("ddots", "⋱"),
    ("therefore", "∴"),
    ("because", "∵"),
    ("degree", "°"),
    ("prime", "′"),
    ("lfloor", "⌊"),
    ("rfloor", "⌋"),
    ("lceil", "⌈"),
    ("rceil", "⌉"),
    ("langle", "⟨"),
    ("rangle", "⟩"),
    ("hbar", "ℏ"),
    ("ell", "ℓ"),
    ("aleph", "ℵ"),
    ("Re", "ℜ"),
    ("Im", "ℑ"),
    // Function names keep their spelling.
    ("sin", "sin"),
    ("cos", "cos"),
    ("tan", "tan"),
    ("cot", "cot"),
    ("sec", "sec"),
    ("csc", "csc"),
    ("arcsin", "arcsin"),
    ("arccos", "arccos"),
    ("arctan", "arctan"),
    ("sinh", "sinh"),
    ("cosh", "cosh"),
    ("tanh", "tanh"),
    ("log", "log"),
    ("ln", "ln"),
    ("lg", "lg"),
    ("exp", "exp"),
    ("lim", "lim"),
    ("max", "max"),
    ("min", "min"),
    ("sup", "sup"),
    ("inf", "inf"),
    ("arg", "arg"),
    ("det", "det"),
    ("gcd", "gcd"),
    ("mod", "mod"),
];

/// The Unicode form of each character in a superscript.
const SUPERSCRIPTS: &[(char, char)] = &[
    ('0', '⁰'),
    ('1', '¹'),
    ('2', '²'),
    ('3', '³'),
    ('4', '⁴'),
    ('5', '⁵'),
    ('6', '⁶'),
    ('7', '⁷'),
    ('8', '⁸'),
    ('9', '⁹'),
    ('+', '⁺'),
    ('-', '⁻'),
    ('−', '⁻'),
    ('=', '⁼'),
    ('(', '⁽'),
    (')', '⁾'),
    ('a', 'ᵃ'),
    ('b', 'ᵇ'),
    ('c', 'ᶜ'),
    ('d', 'ᵈ'),
    ('e', 'ᵉ'),
    ('k', 'ᵏ'),
    ('m', 'ᵐ'),
    ('n', 'ⁿ'),
    ('o', 'ᵒ'),
    ('p', 'ᵖ'),
    ('t', 'ᵗ'),
    ('x', 'ˣ'),
    ('y', 'ʸ'),
    ('T', 'ᵀ'),
];

/// The Unicode form of each character in a subscript.
const SUBSCRIPTS: &[(char, char)] = &[
    ('0', '₀'),
    ('1', '₁'),
    ('2', '₂'),
    ('3', '₃'),
    ('4', '₄'),
    ('5', '₅'),
    ('6', '₆'),
    ('7', '₇'),
    ('8', '₈'),
    ('9', '₉'),
    ('+', '₊'),
    ('-', '₋'),
    ('−', '₋'),
    ('=', '₌'),
    ('(', '₍'),
    (')', '₎'),
    ('a', 'ₐ'),
    ('e', 'ₑ'),
    ('h', 'ₕ'),
    ('i', 'ᵢ'),
    ('j', 'ⱼ'),
    ('k', 'ₖ'),
    ('l', 'ₗ'),
    ('m', 'ₘ'),
    ('n', 'ₙ'),
    ('o', 'ₒ'),
    ('p', 'ₚ'),
    ('r', 'ᵣ'),
    ('s', 'ₛ'),
    ('t', 'ₜ'),
    ('u', 'ᵤ'),
    ('v', 'ᵥ'),
    ('x', 'ₓ'),
];

/// The Unicode text for the LaTeX command `name`, if it has one.
fn symbol(name: &str) -> Option<&'static str> {
    SYMBOLS
        .iter()
        .find(|(command, _symbol)| *command == name)
        .map(|(_command, symbol)| *symbol)
}

/// The Unicode form of `ch` in a superscript, if it has one.
fn superscript(ch: char) -> Option<char> {
    mapped(SUPERSCRIPTS, ch)
}

/// The Unicode form of `ch` in a subscript, if it has one.
fn subscript(ch: char) -> Option<char> {
    mapped(SUBSCRIPTS, ch)
}

/// The replacement of `ch` in `table`.
fn mapped(table: &[(char, char)], ch: char) -> Option<char> {
    table
        .iter()
        .find(|(from, _to)| *from == ch)
        .map(|(_from, to)| *to)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greek_letters_and_operators_become_unicode() {
        assert_eq!(render("\\alpha + \\beta \\leq \\Omega"), "α + β ≤ Ω");
        assert_eq!(render("a \\times b \\cdot c \\neq d"), "a × b · c ≠ d");
        assert_eq!(render("\\sum_{i=1}^{n} x_i"), "∑ᵢ₌₁ⁿ xᵢ");
    }

    #[test]
    fn accents_attach_to_their_base_letter() {
        assert_eq!(render("\\hat{p}"), "p\u{0302}");
        assert_eq!(render("\\bar{x} + \\tilde{y}"), "x\u{0304} + y\u{0303}");
    }

    #[test]
    fn fractions_and_roots_gain_parentheses_only_when_needed() {
        assert_eq!(render("\\frac{a}{b}"), "a/b");
        assert_eq!(render("\\frac{a+b}{c}"), "(a+b)/c");
        assert_eq!(render("\\sqrt{n}"), "√n");
        assert_eq!(render("\\sqrt{p(1-p)/n}"), "√(p(1-p)/n)");
        assert_eq!(render("\\frac{1}{2}"), "1/2");
    }

    #[test]
    fn the_wilson_interval_renders_as_readable_text() {
        let formula = "\\frac{\\hat{p} + z^2/2n}{1 + z^2/n}";

        assert_eq!(render(formula), "(p\u{0302} + z²/2n)/(1 + z²/n)");
    }

    #[test]
    fn scripts_keep_their_marker_when_a_character_has_no_form() {
        assert_eq!(render("x^2"), "x²");
        assert_eq!(render("x^{-1}"), "x⁻¹");
        assert_eq!(
            render("x^{\\prime}"),
            "x^′",
            "unmapped scripts keep the caret"
        );
        assert_eq!(render("a_{ij}"), "aᵢⱼ");
    }

    #[test]
    fn sizing_commands_and_delimiters_disappear() {
        assert_eq!(render("\\left( \\frac{a}{b} \\right)"), "( a/b )");
        assert_eq!(render("\\left. x \\right|"), "x |");
        assert_eq!(render("\\displaystyle x"), "x");
    }

    #[test]
    fn text_commands_keep_their_content_and_unknown_commands_keep_their_group() {
        assert_eq!(render("\\text{if } x > 0"), "if  x > 0");
        assert_eq!(render("\\underbrace{x}"), "x");
        assert_eq!(render("a \\, b"), "a   b", "spacing commands become spaces");
    }

    #[test]
    fn plain_text_passes_through_untouched() {
        assert_eq!(render("plain 1.4% of 500"), "plain 1.4% of 500");
        assert_eq!(render("  padded  "), "padded");
        assert_eq!(render(""), "");
    }

    #[test]
    fn every_command_is_listed_once_and_renders_without_its_backslash() {
        let names: Vec<&str> = SYMBOLS.iter().map(|(name, _symbol)| *name).collect();
        let mut sorted = names.clone();

        sorted.sort_unstable();
        sorted.dedup();

        assert_eq!(sorted.len(), names.len(), "a command is listed twice");

        for (name, text) in SYMBOLS {
            assert!(!text.is_empty(), "\\{name} maps to nothing");
            assert_eq!(symbol(name), Some(*text), "\\{name} is not found");
            assert_eq!(
                render(&format!("\\{name}")),
                *text,
                "\\{name} does not render as its symbol"
            );
        }
    }

    #[test]
    fn every_script_character_is_listed_once() {
        for table in [SUPERSCRIPTS, SUBSCRIPTS] {
            let sources: Vec<char> = table.iter().map(|(from, _to)| *from).collect();
            let mut sorted = sources.clone();

            sorted.sort_unstable();
            sorted.dedup();

            assert_eq!(sorted.len(), sources.len(), "a character is listed twice");
            assert!(sources.iter().all(|from| mapped(table, *from).is_some()));
        }
    }

    #[test]
    fn scripts_map_both_spellings_of_a_minus_and_reject_the_unknown() {
        assert_eq!(superscript('-'), Some('⁻'));
        assert_eq!(superscript('−'), Some('⁻'));
        assert_eq!(subscript('-'), Some('₋'));
        assert_eq!(subscript('−'), Some('₋'));
        assert_eq!(superscript('z'), None);
        assert_eq!(subscript('z'), None);
    }

    #[test]
    fn the_scanner_survives_unbalanced_and_dangling_input() {
        assert_eq!(render("a{b}c"), "abc", "a bare brace groups nothing");
        assert_eq!(
            render("x^ 2"),
            "x²",
            "spaces before an argument are skipped"
        );
        assert_eq!(
            render("\\frac {a}{b}"),
            "a/b",
            "a space before a group is skipped"
        );
        assert_eq!(render("2^\\pi"), "2^π", "a command can be an argument");
        assert_eq!(render("x^"), "x", "a missing argument adds nothing");
        assert_eq!(render("\\frac{a"), "a/", "an unclosed group still renders");
        assert_eq!(
            render("\\foo"),
            "",
            "an unknown command with no group is dropped"
        );
        assert_eq!(render("\\hat"), "", "an accent with no base is dropped");
        assert_eq!(render("\\left"), "", "a lone \\left is dropped");
        assert_eq!(render("x\\"), "x\\", "a dangling backslash is kept");
    }

    #[test]
    fn accents_spacing_and_delimiters_render() {
        assert_eq!(render("\\vec{v}"), "v\u{20d7}");
        assert_eq!(render("\\dot{x}"), "x\u{0307}");
        assert_eq!(render("a\\quad b"), "a   b");
        assert_eq!(render("a\\qquad b"), "a     b");
        assert_eq!(render("a\\!b"), "ab", "\\! pulls its operands together");
        assert_eq!(render("\\|"), "‖");
        assert_eq!(render("\\{x\\}"), "{x}");
        assert_eq!(
            render("\\left\\{x\\right\\}"),
            "{x}",
            "a braced delimiter survives"
        );
        assert_eq!(
            render("\\frac{(a+b)}{c}"),
            "(a+b)/c",
            "an operand already in brackets keeps them"
        );
    }
}
