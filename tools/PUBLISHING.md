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
2. Build and test in Docker with `ide_cli`, from the repository root. It builds the wheel and sdist, installs the wheel into a clean
   Python 3.9 image, runs `tools/tests` against it, and exports `dist/tools/` only if every test passes (`PY=3.8` for the 0.5.x line):

   ```shell
   bash ide_cli build tools
   bash ide_cli check tools        # twine check
   bash ide_cli versions           # local version of vcap, vcap_utils and tools next to what PyPI has
   ```

## Publish

1. **TestPyPI first.** `bash ide_cli publish-test tools` (token in `~/.pypirc`; it lists the files and asks you to type the target name).
2. Install from TestPyPI into a clean Python 3.9 environment and rerun the tests there:
   `pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple openvisioncapsule-tools==<version>`
3. Publish to PyPI: `bash ide_cli publish tools`.
4. Tag the release the way the earlier ones are named: `git tag capsule_tool_v<version> && git push origin capsule_tool_v<version>`
   (`vcap` and `vcap_utils` releases are tagged `v<version>`; `.github/workflows/pre_release_suffix.py` reads those).
5. Check: `pip install openvisioncapsule-tools==<version>` in a clean Python 3.9 environment resolves `openvino` 2024.x and
   `openvisioncapsule-tools capsule_packaging --help` works.

A published version cannot be replaced or reused on PyPI, so always go through TestPyPI first.

`vcap` and `vcap_utils` use the same commands (`bash ide_cli build vcap`, `publish vcap`, ...). Publish `vcap` first, then `vcap_utils`, then `tools`,
since each depends on the one before it. Note that `.github/workflows/deploy.yml` also publishes `vcap` and `vcap_utils` from `master` with a `.devN` suffix.
