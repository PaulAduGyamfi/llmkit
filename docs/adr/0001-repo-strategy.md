# 1. Repository Strategy: One Repo per Project + Shared `llmkit` vs. Monorepo

Date: 2026-12-03

## Status

Accepted. Adapted from fde-template; the shared library was originally `fde-kit`, which `llmkit` replaces.

## Context

When building a portfolio of standalone projects—spanning backend APIs, agentic AI workflows, data/evaluation pipelines, and full-stack apps—repositories can be organized either as a **monorepo** (one repository containing multiple project folders) or as **one repository per project** paired with a shared utility library.

Monorepos shine when a single engineering team ships interdependent services in atomic commits with unified tooling and shared CI/CD. For a portfolio intended for hiring managers, technical interviewers, and collaborators reviewing work asynchronously, the primary access pattern is different: readers typically open a direct link to a single project, skim its overview and architecture, check build status, and inspect a live deployment.

## Decision

We will organize projects as **one repository per project** and extract reusable cross-project code into a separate versioned library named `llmkit`, consumed via pinned Git tags rather than a monorepo.

## Consequences

### Positive

* **Focused skimming and direct linking:** Reviewers can jump straight to a single project without navigating unrelated directories or noisy commit histories.
* **Self-contained project identity:** Each repository has its own dedicated `README.md`, CI status badge, issue/PR context, and live deployment URL.
* **Profile curation:** GitHub's six-repository profile pin slots map cleanly to six distinct flagship projects.
* **Realistic dependency boundaries:** Publishing and installing `llmkit` from a Git tag enforces explicit API boundaries and intentional upgrades instead of accidental cross-project coupling.

### Negative / Trade-offs

* **Cross-cutting changes require version bumps:** Updating shared helpers in `llmkit` requires tagging a release and updating project dependencies rather than editing everything in a single commit.
* **Higher per-repo baseline maintenance:** Standardizing linters, type checks, test runners, and CI workflows across multiple repositories takes more initial setup than configuring a single root workspace.

## Workflow for `llmkit`

1. Keep `llmkit` focused on genuinely shared, stable primitives (e.g., logging, config/validation helpers, HTTP/client utilities, or evaluation harnesses) rather than project-specific business logic.
2. Cut semantic version tags (e.g., `v0.1.0`, `v0.2.0`) when introducing backward-compatible features or fixes.
3. Pin `llmkit` by Git tag in each project's dependency manifest (such as `pyproject.toml` with [uv](https://docs.astral.sh/uv/)) and upgrade deliberately when a project needs new functionality.