# Contributing to `sinter`

Thank you for contributing to `sinter`. This repository provides pure-NumPy
Sinter trellis quantization (`bvt_v4_n32k64` and `bvt_pair_e4m3_v1`),
Apple Silicon ↔ Blackwell checkpoint interchange, and fail-closed verification.

## Workflow

- **Trunk-based PRs to `main`:** Do not commit directly to `main`. Create a
  branch off `origin/main` (for example: `feat/<scope>-<slug>`,
  `fix/<scope>-<slug>`, or `perf/<scope>-<slug>`).
- **Squash-merge & Conventional Commits:** All PRs target `main`, squash-merge
  linearly, and auto-delete their head branch. Use Conventional Commit titles
  such as `feat(codec): ...`, `fix(verify): ...`, or `docs(readme): ...`.
- **Prohibited AI Models:** Contributions authored, generated, or assisted by
  **Anthropic / Claude models or tools** (including Claude Code, Claude API,
  Claude.ai, or any Claude model) are **prohibited** across all JMNI Labs
  repositories. PRs or commits using Claude models or carrying Claude/Anthropic
  attribution (such as `Co-Authored-By: Claude` or `Generated with Claude Code`)
  are automatically rejected.
- **License, CLA Sign-off & AI Disclosure:** This repository is licensed under
  `Apache-2.0` (see [LICENSE](LICENSE), [NOTICE](NOTICE), and [CLA.md](CLA.md)).
  External contributors must include the following in their PR description (or
  first PR comment) before merge. `Signed-off-by:` must be a **human** name and
  email (a model cannot legally sign `CLA.md`); disclose any permitted AI
  assistance on `AI-assisted-by:`:

  ```text
  Signed-off-by: Your Name <you@example.com> (agreeing to CLA.md)
  Discord: your_discord_handle
  AI-assisted-by: none (or model name — Anthropic/Claude models are prohibited)
  ```

  Maintainers commit as `Nero <7368070+nero-@users.noreply.github.com>`.

## Pull Request Description

Every PR must stand on its own and answer four questions in order (see
[.github/pull_request_template.md](.github/pull_request_template.md)):

1. **Why is this change proposed?**
2. **What exactly changed?**
3. **What benefit or result is claimed?**
4. **What evidence supports those claims?**

## Verification

```sh
pytest -W error
```
