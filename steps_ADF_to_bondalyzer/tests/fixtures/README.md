# BoxViewer / BoxMaker test fixtures

Reserved inputs for the `steps_ADF_to_bondalyzer` tests, following the repository
rule: a test depends on files reserved here, never on the ephemeral research data
in `../Data`.

Most tests need no files at all — `tests/conftest.py` writes a synthetic four-atom
AMS deck to `tmp_path`. This directory is for the real decks that a synthetic deck
cannot stand in for.

| File | Status | Used by |
|---|---|---|
| `Arwen_TS.run` | **not in the repository** | the 5 `arwen_deck` integration tests |

## Reserving `Arwen_TS.run`

The 33-atom transition-state deck is not tracked (`*.run` is git-ignored) and is
not in `../Data/run-files` either, so those tests skip on a fresh clone. To run
them, either drop the deck in this directory:

```bash
cp /path/to/Arwen_TS.run tests/fixtures/Arwen_TS.run
uv run pytest -q -k "arwen or real_deck"
```

or point the override at it wherever it lives:

```bash
BOXMAKER_ARWEN_RUN=/path/to/Arwen_TS.run uv run pytest -q
```

`tests/conftest.py:find_arwen_deck()` checks the override first, then this
directory, then the historical `steps_ADF_to_bondalyzer/Arwen/` location.

A deck placed here is tracked by git (`.gitignore` un-ignores this directory), so
keep it to files small enough to belong in the repository.
