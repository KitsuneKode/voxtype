# Per-take profile vocabulary

Shuush can supply terms through the file configured at
`[profiles.<name>.vocabulary].terms_file`. Write a JSON array of terms with
the desired spelling and source as shown below.

```json
[
  {"text": "Hyprland", "tier": "owner"},
  {"text": "Quickshell", "tier": "project"},
  {"text": "HiveMind", "tier": "screen"}
]
```

- `owner` is for approved vocabulary and learned corrections.
- `project` is for active project, shell, and terminal names.
- `screen` is for names observed on-screen or in other transient context.
  These are used only for Parakeet Unified acoustic rescoring.

Existing arrays of strings and inline TOML terms still load with full weight.
Strings and objects can be mixed during migration. A duplicate spelling keeps
the highest tier. The Parakeet profile budget is 64 entries, strongest tiers
first, with array order used within each tier. Global Parakeet vocabulary and
correction files keep their separate budget.

Write one array for each take, including `[]` when it has no hints. Use an atomic
rename over the configured file and publish before stop. Voxtype rereads the
selected profile's file when the final-pass decode is about to start. When
hints change, Voxtype discards any speculative pieces decoded with older
hints and decodes the whole recording with the updated list.

By default a candidate receives at most 2.5, 1.5, or 0.875 nats of bias for
`owner`, `project`, or `screen`, regardless of token count. If every word in
the heard span is in the embedded common-English list, the candidate gets
no bonus and needs a raw score advantage of at least 1.5 nats over the same
encoder frames. That corresponds to roughly 4.5:1 odds under the model and
requires more than a small preference between spellings. The list is a small
curated set of everyday words and known collisions. It covers common English
forms and does not attempt to cover every possible homophone.

Unified Parakeet delivery uses the recognizer's spelling decision; the
profile's text-only correction stage is bypassed. Other backends still support
profile text correction with the common-word guard and without screen terms.
Explicit text replacements and the configured post-processing command retain
their usual behavior.
