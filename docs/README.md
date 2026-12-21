# llama-cpp-node-api documentation

There is one guide per API version. The newest one describes the current release.

| Version | llama.cpp | Guide | Status |
|---------|-----------|-------|--------|
| **0.17.x** | b13559 (`6a72ead`) | [v0.17/guide.md](v0.17/guide.md) | current |
| 0.16.x | b11541 (`f2918ca`) | [v0.16/guide.md](v0.16/guide.md) | frozen |

What changed between versions: [CHANGELOG.md](../CHANGELOG.md). Code
changes needed to upgrade, with search patterns: [UPGRADING.md](../UPGRADING.md).
For a quick overview, see the [project README](../README.md). It is not
versioned and always reflects the latest release.

## Versioning policy

- **A release that changes the public API gets a new guide.** That covers
  new or removed functions, options, return fields or error contracts, and
  behaviour changes a caller can observe. The new guide goes in
  `docs/vX.Y/guide.md`, keyed by minor version (pre-1.0) or major version
  (post-1.0). Start it by copying the previous guide, then update it.
- **A release without API changes (patch releases, internal or upstream-only
  bumps) updates the current guide in place.** No new directory is needed.
- **Older guides are frozen.** Don't edit them, except to fix broken links.
  They describe the API as it shipped, so users pinned to an old version can
  still read accurate docs.
- When a new guide is added, update the table above and the link in the
  project README.
