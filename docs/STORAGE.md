# Storage note, 2026-12-22

Disk audit of this project's run outputs on the lab server. This lists what could go,
what it would cost, and what has to stay. Sizes are disk use on the audit date. Paths are relative to the project folder.

## Hard-linked on 2026-12-22

Exact copies of weight files, 54 GB, now share one file on disk. Every path still works. **Do not overwrite these files
in place:** a rerun that saves into the same folder would change the other path too. Write to a new folder, or delete
the old file first.

## Decide first

- The other per-epoch and per-problem adapters (`adapter_e*`, `adapter_p*`) are most of the rest. They were saved on
  purpose for the per-problem readouts, so they stay unless that analysis is closed.

## Before deleting

- Recheck that no running or queued job reads the paths.
- Work from a file list and look at it first. Do not delete by wildcard.
