# MPE2 contributor agent instructions

## Repository structure in `mpe2/`

- `docs/` contains documentation source and scripts for generating environment docs.
- `mpe2/_mpe_utils/` contains shared simulation primitives and environment base helpers.
- `mpe2/<env_name>/<env_name>.py` contains the actual implementation for an environment family.
- `mpe2/__init__.py` registers both PettingZoo APIs with private string entry points.
- `test/` contains tests code.

## How to add a new environment

- Use a base environment directory name without version suffix (for example `simple_example`) and a versioned registry ID (for example `mpe/simple_example-v1`).
- Put implementation logic in `mpe2/simple_example/simple_example.py`.
- Keep the top of this file as a markdown-style module docstring: this is the source of environment docs.
- Keep the raw class private and expose only `_make_aec` and `_make_parallel` to the registry.
- Add the name and version to `mpe2/__init__.py`. Use `pettingzoo.make("aec", "mpe/simple_example-v1")` or the corresponding `"parallel"` call in examples and tests.

## How to update docs when adding or updating envs

- Add an icon in `docs/_static/icons/` named exactly `<env_name>.png`.
- Add a preview gif in `docs/_static/videos/` named `mpe2_<env_name>.gif`.
- Add the environment to `all_envs["mpe2"]` in `docs/_scripts/gen_envs_display.py`. Both scripts below use this list.
- Regenerate the API/doc page from docstrings:

```bash
python docs/_scripts/gen_envs_mds.py
```

- Regenerate the environment grid/list page:

```bash
python docs/_scripts/gen_envs_display.py
```

- Edit `docs/index.md` to include the new env in navigation (`toctree`), and `docs/mpe2.md` and `docs/_extra/llms.txt` to describe it.
- Commit the generated pages `docs/environments/<env_name>.md` and `docs/environments/list.html`.

## Naming and path rules to avoid mismatches

- Use a hyphenated version in the registry ID (for example `mpe/simple_example-v1`).
- The generated docs source file should be under `docs/environments/` and use the base name (for example `docs/environments/simple_example.md`).
- The gif used in docs pages follows `_static/videos/mpe2_<base_name>.gif` in generated links.

## GitHub Actions

- Use version tags for external actions in `uses:`. Prefer floating tags such as `actions/checkout@v7` or `pypa/cibuildwheel@v4.3`. Use a full release tag when no floating tag is available. Avoid commit SHAs and branches.

## Running tests
Run tests after every change to ensure nothing is broken:
```sh
pytest -s test
```

## Running pre-commit hooks
Pre-commit hooks are used to enforce code formatting and linting for Python code (Black, isort, flake8, pyright, codespell).

To install pre-commit hooks, run:
```sh
pre-commit install
```

To run pre-commit hooks manually, use:
```sh
pre-commit run --all-files
```
