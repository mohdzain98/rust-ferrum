//! The `simple-v1` tokenizer.
//!
//! Rule (identical in `python/ferrum/tokenizer.py`, defined in `docs/formats.md`):
//! 1. lowercase the whole string;
//! 2. a token is a maximal run of alphanumeric characters;
//! 3. no stemming, no stopwords.
//!
//! Python equivalent:
//! ```python
//! def tokenize(text):
//!     out, cur = [], []
//!     for ch in text.lower():
//!         if ch.isalnum(): cur.append(ch)
//!         elif cur: out.append("".join(cur)); cur = []
//!     ...
//! ```

/// Name written into run metadata so results record which tokenizer made them.
pub const TOKENIZER_NAME: &str = "simple-v1";

/// Splits `text` into lowercase alphanumeric tokens.
///
/// `text: &str` is a *borrowed* string slice: the function reads the caller's
/// string without taking ownership or copying it. The result is a
/// `Vec<String>` of *owned* strings, because the lowercased text is a new
/// string that dies at the end of this function, so the tokens must own
/// their bytes.
///
/// ```
/// use ferrum_ir_common::tokenizer::tokenize;
/// assert_eq!(tokenize("BRCA1-mutations in 5′ UTR"), ["brca1", "mutations", "in", "5", "utr"]);
/// ```
pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        // `split` takes a closure (like a Python lambda) that marks separators.
        .split(|c: char| !c.is_alphanumeric())
        // Two separators in a row produce an empty piece; drop those.
        .filter(|piece| !piece.is_empty())
        // Each piece is a `&str` pointing into the lowercased string.
        // `to_owned` copies it into its own `String`.
        .map(str::to_owned)
        // Iterators are lazy (like Python generators); `collect` runs them
        // and builds the `Vec`.
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_from_formats_doc() {
        assert_eq!(
            tokenize("BRCA1-mutations in 5′ UTR (n=12)"),
            ["brca1", "mutations", "in", "5", "utr", "n", "12"]
        );
    }

    #[test]
    fn empty_and_separator_only_inputs() {
        assert!(tokenize("").is_empty());
        assert!(tokenize("  -- ,, () ").is_empty());
    }

    #[test]
    fn keeps_greek_letters_and_lowercases_them() {
        assert_eq!(tokenize("TNF-α and IL-1β"), ["tnf", "α", "and", "il", "1β"]);
        assert_eq!(tokenize("ΑΒΓ"), ["αβγ"]);
    }

    #[test]
    fn underscore_and_apostrophe_split_tokens() {
        assert_eq!(tokenize("snake_case don't"), ["snake", "case", "don", "t"]);
    }
}
