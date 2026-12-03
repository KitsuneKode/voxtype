//! Conservative post-hoc spelling correction for profile vocabulary.

use crate::config::VocabularyConfig;
use regex::Regex;
use rphonetic::{DoubleMetaphone, Encoder};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::sync::LazyLock;

/// Prepared profile vocabulary. Empty or invalid entries are ignored.
pub struct Vocabulary {
    terms: Vec<Term>,
    word_re: Regex,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "snake_case")]
pub enum TermTier {
    Screen,
    Project,
    Owner,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct VocabularyTerm {
    pub text: String,
    pub tier: TermTier,
}

impl From<String> for VocabularyTerm {
    fn from(text: String) -> Self {
        Self {
            text,
            tier: TermTier::Owner,
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum FileTerm {
    Legacy(String),
    Tiered(VocabularyTerm),
}

struct Term {
    entry: VocabularyTerm,
    letters: String,
    words: usize,
    primary: String,
    alternate: String,
}

impl Vocabulary {
    /// Load inline terms and an optional JSON terms file.
    pub fn load(config: &VocabularyConfig) -> Result<Self, VocabularyLoadError> {
        let mut terms: Vec<_> = config
            .terms
            .iter()
            .cloned()
            .map(VocabularyTerm::from)
            .collect();
        if let Some(path) = &config.terms_file {
            let contents =
                fs::read_to_string(path).map_err(|source| VocabularyLoadError::Read {
                    path: path.display().to_string(),
                    source,
                })?;
            let parsed: Vec<FileTerm> =
                serde_json::from_str(&contents).map_err(|source| VocabularyLoadError::Json {
                    path: path.display().to_string(),
                    source,
                })?;
            terms.extend(parsed.into_iter().map(|term| match term {
                FileTerm::Legacy(text) => text.into(),
                FileTerm::Tiered(entry) => entry,
            }));
        }
        Ok(Self::from_terms(terms))
    }

    fn from_terms(entries: Vec<VocabularyTerm>) -> Self {
        let encoder = DoubleMetaphone::default();
        let mut index: HashMap<String, usize> = HashMap::new();
        let mut terms: Vec<Term> = Vec::new();
        for mut entry in entries {
            entry.text = entry.text.trim().to_string();
            let letters = letters_only(&entry.text);
            if letters.is_empty() {
                continue;
            }
            let term = Term {
                primary: encoder.encode(&letters),
                alternate: encoder.encode_alternate(&letters),
                words: entry.text.split_whitespace().count(),
                entry,
                letters,
            };
            if let Some(&i) = index.get(&term.letters) {
                if term.entry.tier > terms[i].entry.tier {
                    terms[i] = term;
                }
            } else {
                index.insert(term.letters.clone(), terms.len());
                terms.push(term);
            }
        }
        Self {
            terms,
            word_re: Regex::new(r"[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)?")
                .expect("BUG: vocabulary token regex must compile"),
        }
    }

    /// Canonical terms, in configured order, for backend-native biasing.
    pub fn terms(&self) -> impl Iterator<Item = &str> {
        self.entries().map(|term| term.text.as_str())
    }

    pub fn entries(&self) -> impl Iterator<Item = &VocabularyTerm> {
        self.terms.iter().map(|term| &term.entry)
    }

    /// Correct unambiguous phonetic near-matches while preserving punctuation.
    pub fn correct(&self, text: &str) -> String {
        if self.terms.is_empty() {
            return text.to_string();
        }
        let tokens: Vec<_> = self.word_re.find_iter(text).collect();
        let common: Vec<bool> = tokens.iter().map(|t| common_word(t.as_str())).collect();
        let encoder = DoubleMetaphone::default();
        let mut edits = Vec::new();

        for start in 0..tokens.len() {
            let mut matches = Vec::new();
            for term in self
                .terms
                .iter()
                .filter(|t| t.entry.tier != TermTier::Screen)
            {
                let min_words = term.words.saturating_sub(1).max(1);
                let max_words = term.words + 1;
                for count in min_words..=max_words {
                    let Some(last) = tokens.get(start + count - 1) else {
                        continue;
                    };
                    let first = tokens[start];
                    let candidate = &text[first.start()..last.end()];
                    if common[start..start + count].iter().all(|&word| word)
                        || protected(text, first.start(), last.end())
                    {
                        continue;
                    }
                    if candidate
                        .chars()
                        .any(|character| character.is_alphabetic() && !character.is_ascii())
                    {
                        continue;
                    }
                    let letters = letters_only(candidate);
                    if letters.eq_ignore_ascii_case(&term.letters) {
                        matches.push((first.start(), last.end(), &term.entry.text));
                        continue;
                    }
                    if term.letters.len() <= 5 {
                        continue;
                    }
                    let distance = strsim::levenshtein(&letters, &term.letters);
                    let limit = if term.letters.len() == 6 {
                        1
                    } else {
                        (term.letters.len() / 4).max(1)
                    };
                    if distance > limit {
                        continue;
                    }
                    let primary = encoder.encode(&letters);
                    let alternate = encoder.encode_alternate(&letters);
                    if phonetic_match(&primary, &alternate, term) {
                        matches.push((first.start(), last.end(), &term.entry.text));
                    }
                }
            }
            matches.sort_unstable_by_key(|(from, to, _)| (*from, *to));
            matches.dedup_by_key(|(from, to, term)| (*from, *to, *term));
            if matches.len() == 1 {
                edits.push(matches[0]);
            }
        }

        edits.sort_unstable_by_key(|(from, to, _)| (*from, std::cmp::Reverse(*to)));
        let mut last_end = 0;
        edits.retain(|(from, to, _)| {
            if *from < last_end {
                false
            } else {
                last_end = *to;
                true
            }
        });
        let mut output = text.to_string();
        for (from, to, replacement) in edits.into_iter().rev() {
            output.replace_range(from..to, replacement);
        }
        output
    }
}

fn letters_only(value: &str) -> String {
    value
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .flat_map(char::to_lowercase)
        .collect()
}

fn protected(text: &str, from: usize, to: usize) -> bool {
    let start = text[..from]
        .rfind(char::is_whitespace)
        .map_or(0, |index| index + 1);
    let end = text[to..]
        .find(char::is_whitespace)
        .map_or(text.len(), |index| to + index);
    text[start..end].contains(['@', '/', '\\'])
}

fn phonetic_match(primary: &str, alternate: &str, term: &Term) -> bool {
    [primary, alternate]
        .iter()
        .filter(|key| !key.is_empty())
        .any(|key| key == &term.primary || key == &term.alternate)
}

pub(crate) fn common_word(word: &str) -> bool {
    static COMMON: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
        include_str!("common_english.txt")
            .split_whitespace()
            .collect()
    });
    // Normalize contractions for the tokenizer and the post-decode word regex.
    let key = letters_only(word);
    !key.is_empty() && COMMON.contains(key.as_str())
}

#[derive(Debug, thiserror::Error)]
pub enum VocabularyLoadError {
    #[error("cannot read vocabulary file '{path}': {source}")]
    Read { path: String, source: io::Error },
    #[error("cannot parse vocabulary file '{path}' as JSON: {source}")]
    Json {
        path: String,
        source: serde_json::Error,
    },
}

#[cfg(test)]
mod tests {
    use super::{TermTier, Vocabulary, VocabularyTerm};
    use crate::config::{TextConfig, VocabularyConfig};
    use crate::text::TextProcessor;
    use std::collections::HashMap;

    fn vocabulary(terms: &[&str]) -> Vocabulary {
        Vocabulary::from_terms(
            terms
                .iter()
                .map(|term| VocabularyTerm::from((*term).to_string()))
                .collect(),
        )
    }

    #[test]
    fn corrects_split_merged_and_misspelled_terms() {
        let vocabulary = vocabulary(&["Hyprland", "PipeWire", "Voxtype", "Shae Wilde"]);
        assert_eq!(
            vocabulary.correct("Hyper land uses pipe wire and VoxType by Shay Wilde."),
            "Hyprland uses pipe wire and Voxtype by Shae Wilde."
        );
    }

    #[test]
    fn trap_sentence_is_unchanged() {
        let vocabulary = vocabulary(&["Hyprland", "Omarchy", "PipeWire", "Tailscale"]);
        let trap = "The wild monarchy hyperlink led to a pipe by the tail near the way bar.";
        assert_eq!(vocabulary.correct(trap), trap);
    }

    #[test]
    fn leaves_urls_emails_paths_and_short_terms_alone() {
        let vocabulary = vocabulary(&["GitHub", "Voxtype"]);
        let text = "gitlab@example.com /opt/voxtipe https://voxtipe.dev gitlab";
        assert_eq!(vocabulary.correct(text), text);
        assert_eq!(
            vocabulary.correct("Use Vox tipe 👍, not βeta."),
            "Use Voxtype 👍, not βeta."
        );
    }

    #[test]
    fn ties_are_unchanged_and_processing_is_idempotent() {
        let vocabulary = vocabulary(&["Hyprland", "Hyperland"]);
        let once = vocabulary.correct("Hiper land");
        assert_eq!(once, "Hiper land");
        assert_eq!(vocabulary.correct(&once), once);
    }

    #[test]
    fn user_replacements_run_after_vocabulary() {
        let vocabulary = vocabulary(&["Voxtype"]);
        let processor = TextProcessor::new(&TextConfig {
            replacements: HashMap::from([("Voxtype".to_string(), "VOXTYPE".to_string())]),
            ..TextConfig::default()
        });

        assert_eq!(
            processor.process_with_vocabulary("Vox tipe", Some(&vocabulary)),
            "VOXTYPE"
        );
    }

    #[test]
    fn ordinary_phrases_and_screen_only_names_have_no_text_fallback() {
        let profile = Vocabulary::from_terms(vec![
            "HiveMind".to_string().into(),
            "RedHat".to_string().into(),
            "TypeScript".to_string().into(),
            VocabularyTerm {
                text: "Hyprland".into(),
                tier: TermTier::Screen,
            },
        ]);
        let text = "The bees have a hive mind. Put on a red hat, then type script on hyper land.";
        assert_eq!(profile.correct(text), text);
    }

    #[test]
    fn mixed_files_default_legacy_strings_to_owner_and_keep_the_strongest_duplicate() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("terms.json");
        std::fs::write(
            &path,
            r#"["Voxtype", {"text":"hivemind","tier":"screen"},
            {"text":"HiveMind","tier":"project"}, {"text":"Kitsune","tier":"screen"}]"#,
        )
        .unwrap();
        let vocabulary = Vocabulary::load(&VocabularyConfig {
            terms: vec![],
            terms_file: Some(path),
        })
        .unwrap();
        assert_eq!(
            vocabulary
                .entries()
                .map(|term| (term.text.as_str(), term.tier))
                .collect::<Vec<_>>(),
            [
                ("Voxtype", TermTier::Owner),
                ("HiveMind", TermTier::Project),
                ("Kitsune", TermTier::Screen)
            ]
        );
    }

    #[test]
    fn loads_and_merges_a_json_terms_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("terms.json");
        std::fs::write(&path, r#"["PipeWire", "Tailscale"]"#).unwrap();
        let vocabulary = Vocabulary::load(&VocabularyConfig {
            terms: vec!["Voxtype".to_string()],
            terms_file: Some(path),
        })
        .unwrap();

        assert_eq!(
            vocabulary.correct("Vox tipe uses pipe wire and tail scale"),
            "Voxtype uses pipe wire and tail scale"
        );
    }
}
