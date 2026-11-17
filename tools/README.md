# Capsule Inference

This tool is used during development to quickly and easily run inference 
with a capsule. 

## Usage
Make sure you are running in an environment with `vcap` and `vcap-utils` 
installed.

Running is simple. Point the script to the capsule of choice, and list one 
or more images to run inference on. For example:

```shell
python3 capsule_infer.py --capsule my-detector-capsule/ --images img.png 
img2.png 
```

You can also point `--images` to a path that contains images.

Or download capsule-zoo to run capsule inference test on person, vehicle, bike,

```
python3 capsule_infer.py --capsule {capsule-zoo directory}/capsules/detector_person_vehicle_bike_openvino  --images {capsule-zoo directory}/tests/test_resources/two_people.jpg
```

# Capsule Classifier accuracy

This tool is used during development to quickly and easily run accuracy benchmark 
with a capsule. The output is a set of benchmark reports.

## Usage
Make sure you are running in an environment with `vcap` and `vcap-utils` 
installed.

Running is simple. Point the script to the capsule of choice, and list one 
or more images to run inference on. For example:
```shell
python3 capsule_classifier_accuracy.py --capsule <capsule directory or .cap> --images-true <true image directory> --images-false <false image directory> --data attribute=<name> true_threshold=0.0 false_threshold=0.0 detection=<class name>
```

Optional image categories are as follows,

 `--images`, `--images-true`, `--images-false`

# How to build openvisioncapsule-tools

Build in Docker, so the result does not depend on what is installed on your machine. Run this from the
repository root. It builds the wheel and sdist with Poetry, installs the wheel into a clean environment,
runs `tools/tests` against it, and only then exports the files to `dist/tools/`:

```shell
bash ide_cli build tools            # 0.6.x line (Python 3.9, what the BrainFrame core runs)
PY=3.8 bash ide_cli build tools     # 0.5.x line (Python 3.8)
bash ide_cli shell tools            # a shell in the clean environment, with the wheel installed
```

If a test fails, the build fails and nothing is exported. `bash ide_cli` without arguments lists every command; the same commands work for
`vcap` and `vcap_utils`. Publishing is described in `PUBLISHING.md`.

# Test openvisioncapsule-tools module installation

Build an Ubuntu image for testing the module installation with the following command, replace 20.04 with 22.04 or 24.04 as needed,

```shell
DOCKER_BUILDKIT=1 docker build --file tools/Dockerfile.ubuntu --build-arg UBUNTU_VERSION=20.04 --tag ubuntu-2004 --no-cache .
```
Run the Ubuntu image to test the module installation
```shell
docker run -it --rm -v ./tools:/open_vision_capsules/tools -w /open_vision_capsules/ ubuntu-2004 bash
```
Test the module installation in the docker container,
```shell
pip install dist/tools/openvisioncapsule_tools-0.5-py3-none-any.whl
```

Run the module

```shell
openvisioncapsule-tools
```

# Running the tests

The tests drive the installed `openvisioncapsule-tools` command, so install the built package first
(Python 3.9; see `PUBLISHING.md` for the build steps), then run

```shell
cd tools
python -m pytest tests -v
```
