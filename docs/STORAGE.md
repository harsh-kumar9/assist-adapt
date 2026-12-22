# Storage note, 2026-12-22

Disk audit of this project's run outputs on the lab server. **Nothing has been deleted.** This lists what could go,
what it would cost, and what has to stay. Sizes are disk use on the audit date. Paths are relative to the project folder.

## Can go

| What | Size | Cost |
|---|---|---|
| Exact copies: `adapter/` against the last `adapter_e*` or `adapter_p*`, and some repeated between runs | 54 GB | none if hard-linked |

Compared by SHA-256 over the whole file. Replace the spare copy with a hard link, so both paths keep working.
After that, never edit either file in place.

## Decide first

- The other per-epoch and per-problem adapters (`adapter_e*`, `adapter_p*`) are most of the rest. They were saved on
  purpose for the per-problem readouts, so they stay unless that analysis is closed.

## Before deleting

- Recheck that no running or queued job reads the paths.
- Work from a file list and look at it first. Do not delete by wildcard.
