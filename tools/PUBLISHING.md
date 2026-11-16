# Publishing openvisioncapsule-tools

The package has **two version lines** under one PyPI name. The variant is chosen by copying a file over
`pyproject.toml`; pip picks the right line from `Requires-Python`.

| Line | File | Python | Versions |
|---|---|---|---|
| Python 3.9 and newer | `pyproject.toml.py310.py312` | `>=3.9` | 0.6.x |
| Python 3.8 | `pyproject.toml.py38` | `>=3.8` | 0.5.x |

The package pins old libraries (`numpy<1.20`, `torch==1.9.0`, TensorFlow through vcap). In practice only **Python 3.9** is
verified for the 0.6.x line; newer Python versions cannot install `numpy<1.20`.

## Before publishing

1. Bump `version` in the pyproject variant you are publishing (and keep the two lines distinct: 0.5.x / 0.6.x).
2. Build and test in Docker, from the repository root (see `tools/README.md`). It builds the wheel and sdist, installs the wheel
   into a clean Python 3.9 image, runs `tools/tests` against it, and exports `tools/dist/` only if every test passes:

   ```shell
   docker build --file tools/Dockerfile.build --output type=local,dest=tools/dist .
   pip install twine && twine check tools/dist/*
   ```

## Publish

1. **TestPyPI first.** `twine upload --repository testpypi tools/dist/*` (token in `~/.pypirc`).
2. Install from TestPyPI into a clean Python 3.9 environment and rerun the tests there:
   `pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple openvisioncapsule-tools==<version>`
3. Publish to PyPI: `twine upload tools/dist/*` (token in `~/.pypirc`).
4. Tag the release: `git tag tools-v<version> && git push origin tools-v<version>`.
5. Check: `pip install openvisioncapsule-tools==<version>` in a clean Python 3.9 environment resolves `openvino` 2024.x and
   `openvisioncapsule-tools capsule_packaging --help` works.

A published version cannot be replaced or reused on PyPI, so always go through TestPyPI first.
