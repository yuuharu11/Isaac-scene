# AGENTS.md

This file provides guidance to AI coding agents (Claude Code, OpenAI Codex, etc.) when working with code in this repository.

## Project

Isaac-scene: Galbot S1 library manipulation demos and VLA / pi05 experiments, built on Isaac Sim 6.0 and Isaac Lab 3.0 Beta. The repository started from Isaac Lab-Arena `release/0.3.0`; the unused Arena packages were removed, and the demos depend on Isaac Lab directly. The development container is still built from `docker/`.

## Skill library

Recurring multi-step workflows are captured as Agent Skills under `skills/`, grouped by audience. When a task matches a skill, prefer invoking it over re-deriving the procedure from this file.

The canonical skill sources live under `skills/developer/` and `skills/user/`. These folders describe the primary audience and validation owner; they do not restrict which workflows may reuse a skill. Codex discovers the skills through flat symlinks in `.agents/skills/`; Claude Code reads the same aliases through the committed `.claude/skills` symlink. Keep the canonical sources and flat discovery aliases synchronized when adding, removing, or renaming a skill.

Fresh-clone setup (run once):

```bash
pre-commit install    # on the host — registers git pre-commit hooks
```

## Docker environment

Commands that touch Isaac Sim or Arena's package code (tests, training, evaluation, runtime scripts) run inside the local repo clone's Docker container. The repo root is mounted at `/workspaces/isaaclab_arena`. Inside the container, `python` is aliased to `/isaac-sim/python.sh` — prefer the explicit path in `docker exec` invocations from outside the container, where the alias is not active.

Each clone gets its own container (shared image, per-clone name), so clones run in parallel. **Don't hardcode the container name** — use the `dev-container` skill to build, start, attach to, discover, or exec into the local clone's container.

Run as the host user, not root.

```bash
docker exec "$ARENA_CONTAINER" su $(id -un) -c \
  "cd /workspaces/isaaclab_arena && <command>"
```

Lint and format tooling (`pre-commit` and the hooks it runs — black, flake8, isort, pyupgrade, codespell) runs **on the host**.

## Repository layout

- `isaaclab_arena_examples/library/` — library demos: `s1/` (active), `vla/` (VLA recording and pi05), `common/`, `robots/`, `probes/`, `reference/`, `nhc12/`
- `isaaclab_arena_examples/legacy/` — retired demos (bento)
- `demos/` — demo catalog and the generator of `outputs/README.md`
- `docs/library/` — VLA and pi05 specifications (Japanese)
- `docker/` — container build and run scripts
- `submodules/` — vendored dependencies (IsaacLab, Isaac-GR00T)
- `outputs/` (git-ignored) — videos, measured runs and checkpoints; `data/` is shared with other users and read-only

## Coding style

- Prefer `assert condition, "message"` over `if not condition: raise ValueError("message")` for internal invariant checks. (Formatting, imports, and typing are enforced by `pre-commit` — see `.pre-commit-config.yaml`.)
- PR bodies follow `.github/pull_request_template.md` — a one-line Summary plus 2–5 detail bullets. Resist the agent default of long, multi-section descriptions.
- Attribute docstrings should be included below the attribute, rather than in the class-level docstring.
- Copyright headers: a newly created file uses the current year alone (e.g. `2026`); a file created earlier and edited this year uses a range (e.g. `2025-2026`). Don't copy a neighbouring file's year — the pre-commit hooks (`insert-license`, `fix-new-file-copyright-year`) set and enforce this, so you generally don't hand-edit it.

## Docstrings style

- Prefer one line; a 2–3 line paragraph may follow if needed.
- The docstring should describe the function’s calling syntax and its semantics, but generally not its
    implementation details, unless those details are relevant to how the function is to be used.
- Document `Args` and `Returns`, but **not** `Raises`. Omit `Returns` when it only returns None
    or the summary already covers it.
- Don't use Sphinx-style cross-references.

## Conventions

### Writing Tests

- Keep tests next to the code they check (`<package>/tests/`), and prefer tests that run without Isaac Sim.
- Simulation entry points open Isaac Sim with `isaaclab_arena_examples.library.common.simulation_app.SimulationAppContext`.
- **Don't** call CLI paths that may invoke `sys.exit` directly inside pytest after Isaac Sim starts; run them with `subprocess.run` and assert the child result.

## Boundaries

- **Never** force-push to `main` or `release/*`. **Instead**, push to a `<username>/<type>/<short-description>` branch (`<type>` ∈ `feature`, `fix`, `docs`, `refactor`, `chore`, `ci`) and open a PR against `main`.
- **Never** add AI-attribution lines to commits (no `Co-Authored-By: Claude…`, no `Generated with…`). **Instead**, sign off with `git commit -s` — DCO is the only required trailer.
- **Never** commit models, datasets, or secrets. **Instead**, keep them on the host and mount them via `./docker/run_docker.sh -d <datasets> -m <models> -e <eval>`.
- **Ask first** before changing `docker/`, `.github/workflows/`, `.pre-commit-config.yaml`, or `submodules/` — these affect every contributor. **Instead** of pushing directly, open a draft PR or raise it in the relevant channel before merging.
