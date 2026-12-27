//! The books a search's small ranking bonuses go to, named by the host.

use std::collections::BTreeSet;

/// Added to a line of a primary source.
const PRIMARY_BONUS: f32 = 0.03;
/// Added to a line of a book of the era the search favours.
const ERA_BONUS: f32 = 0.02;
/// Added to a line of a book of the category the search favours.
const CATEGORY_BONUS: f32 = 0.02;

/// The books (by key, as in a candidate's `file_path`) whose lines a search favours, a set
/// per bonus; a book in several gets each. Which books they are only the host knows: nothing
/// is read from a book's key or its facets. Empty, the default, adds nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BonusBooks {
    /// The primary sources.
    pub primary: BTreeSet<String>,
    /// The books of the favoured era.
    pub era: BTreeSet<String>,
    /// The books of the favoured category.
    pub category: BTreeSet<String>,
}

impl BonusBooks {
    /// What a line of `book` is given.
    pub fn bonus(&self, book: &str) -> f32 {
        [
            (&self.primary, PRIMARY_BONUS),
            (&self.era, ERA_BONUS),
            (&self.category, CATEGORY_BONUS),
        ]
        .into_iter()
        .filter(|(books, _)| books.contains(book))
        .map(|(_, bonus)| bonus)
        .sum()
    }

    /// Whether no book is named.
    pub fn is_empty(&self) -> bool {
        self.primary.is_empty() && self.era.is_empty() && self.category.is_empty()
    }
}
