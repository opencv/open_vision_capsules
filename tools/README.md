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

Copy the pyproject.toml for python version and use a matching UBUNTU_VERSION, for 20.04

```shell
cp tools/pyproject.toml.py38 tools/pyproject.toml
```

 for 22.04 and newer,

```shell
cp tools/pyproject.toml.py310.py312 tools/pyproject.toml
```

Build the environment with the following command, replace 20.04 with 22.04 or 24.04 as needed,

```shell
DOCKER_BUILDKIT=1 docker build --file tools/Dockerfile.build-env --build-arg UBUNTU_VERSION=20.04 --tag open_vision_capsule_env --no-cache .
```
Then build the openvisioncapsule-tools module
```shell
docker run -it --rm -v ./tools:/open_vision_capsules/tools -w /open_vision_capsules/tools open_vision_capsule_env:latest bash -c "poetry build"
```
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
pip install tools/dist/openvisioncapsule_tools-0.5-py3-none-any.whl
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
