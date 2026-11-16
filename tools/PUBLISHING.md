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
2. Run the tests against the **built wheel**, in a clean environment (CI does this in `.github/workflows/tools.yml`):

   ```shell
   cd tools
   cp pyproject.toml.py310.py312 pyproject.toml     # restore with git checkout afterwards if it is tracked
   poetry build
   python3.9 -m venv /tmp/tools-venv
   /tmp/tools-venv/bin/pip install dist/*.whl pytest
   /tmp/tools-venv/bin/python -m pytest tests -v
   ```

## Publish

1. **TestPyPI first.** `poetry config repositories.testpypi https://test.pypi.org/legacy/`, then
   `poetry publish -r testpypi` (token in `~/.pypirc` or `POETRY_PYPI_TOKEN_TESTPYPI`).
2. Install from TestPyPI into a clean Python 3.9 environment and rerun the tests there:
   `pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple openvisioncapsule-tools==<version>`
3. Publish to PyPI: `poetry publish` (token in `~/.pypirc` or `POETRY_PYPI_TOKEN_PYPI`).
4. Tag the release: `git tag tools-v<version> && git push origin tools-v<version>`.
5. Check: `pip install openvisioncapsule-tools==<version>` in a clean Python 3.9 environment resolves `openvino` 2024.x and
   `openvisioncapsule-tools capsule_packaging --help` works.

A published version cannot be replaced or reused on PyPI, so always go through TestPyPI first.
