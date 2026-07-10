# Dev-to-Main Integration Record

## Worktrees

- Main/runtime repository: `/root/autodl-tmp/seg-rag`
- Isolated development repository: `/root/autodl-tmp/seg-rag-dev`

The two repositories were created from different Git histories. A literal
Git merge of the dev branch would have produced an unrelated-history merge
and risked overwriting current master changes. The semantic retrieval
implementation was therefore ported into an integration branch based on
the current runtime `master`, verified, and fast-forwarded into master.

## Main History

```text
394f141  current origin/master baseline
  |
f07c1d2  feat: add semantic retrieval v1
  |
d293017  fix: auto select preview ports
  |
028c63b  feat: add semantic asset backfill
  |
95d0a3c  docs: record full historical reindex
```

`f07c1d2` contains the functional port of the dev semantic-retrieval work.
`028c63b` adds the existing-asset backfill tool. `95d0a3c` records the
full server inventory and reindex result in the changelog.

## Ported Areas

- Qwen structured JSON harness with retry and fallback.
- Image and region semantic document builders.
- BGE-M3 text indexing plus SQLite FTS5 lexical indexing.
- RRF hybrid retriever with metadata boost and image diversity.
- Safe SQLite semantic field migration.
- Search and global QA API wiring.
- FTS cleanup on image deletion.
- QA regression script and isolated preview scripts.
- Full historical semantic backfill script.

## Operating Rule

Use `/root/autodl-tmp/seg-rag` `master` as the runtime source. Keep
`/root/autodl-tmp/seg-rag-dev` as a reference/feature worktree; do not run
two competing copies against the same `data/` directory. Do not stage
model weights, runtime data, preview data or the pre-existing untracked
helper scripts.
