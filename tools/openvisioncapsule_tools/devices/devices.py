#
# Copyright (c) 2024 AOTU, Inc.  All rights reserved. Contains Proprietary Information. RESTRICTED COMPUTER SOFTWARE.  LIMITED RIGHTS DATA.
#
from openvisioncapsule_tools.command_utils import command
import logging
import sys
logging.basicConfig(format='[ %(levelname)s ] %(message)s', level=logging.INFO, stream=sys.stdout)

logging.info(f"import vcap ... ...")
from vcap import __version__ as vcap_version
from vcap.device_mapping import DeviceMapper, get_all_devices
logging.info(f"call vcap get_all_devices ... ...")
all_devices = get_all_devices()

logging.info(f"import openvino ... ...")
import openvino as ov

logging.info(f"import torch ... ...")
import torch

logging.info(f"import tensorflow ... ...")
import tensorflow as tf
logging.info(f"import tensorflow device_lib ... ...")
from tensorflow.python.client import device_lib
logging.info(f"call tensorflow list_local_devices ... ...")
local_device_protos = device_lib.list_local_devices()
logging.info(f"call tensorflow list_logical_devices ... ...")
logical_devices = tf.config.list_logical_devices()

logging.info(f"import pynvml ... ...")
from pynvml import __version__ as nvml_version
from pynvml import nvmlInit, nvmlDeviceGetCount, nvmlDeviceGetHandleByIndex, nvmlShutdown, nvmlDeviceGetName

logging.info(f"import end.")

def tf_physical_device_details(devices):
    for device in devices:
        try:
            device_details = tf.config.experimental.get_device_details(device)
            logging.info(f'    {device.name}     : {device_details}')
        except Exception as e:
            logging.info(f'    {device.name}     : {e}')


def tf_devices():

    local_devices = [x.name for x in local_device_protos]
    logging.info(f'tensorflow {tf.__version__}')
    logging.info(f'   local devices            : {local_devices}')
    for device in local_device_protos:
        logging.info(f"    {device.name}           : {device.device_type}, {device.physical_device_desc}")

    physical_devices = tf.config.list_physical_devices()
    logging.info(f'    phsical devices         : {physical_devices}')
    # tf_physical_device_details(physical_devices)

    logging.info(f'    logical devices         : {logical_devices}')


def torch_devices():
    logging.info(f"torch {torch.__version__}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            logging.info(f"    GPU {i}                   : {torch.cuda.get_device_name(i)}")
        logging.info(f"    Current device          : {torch.cuda.current_device()}")
    

def nvml_devices():
    nvmlInit()
    deviceCount = nvmlDeviceGetCount()
    logging.info(f"pynvml : {nvml_version}")
    for i in range(deviceCount):
        handle = nvmlDeviceGetHandleByIndex(i)
        logging.info(f"    GPU {i}                   : {nvmlDeviceGetName(handle)}")
    nvmlShutdown()


def openvino_device_name(device):
    core = ov.Core()
    property_key = 'FULL_DEVICE_NAME'
    try:
        property_val = core.get_property(device, property_key)
        logging.info(f'    {device:5}                   : {property_val}')
    except Exception as e:
        logging.info(e)


def ov_devices():
    available_devices = ov.runtime.Core().available_devices
    logging.info(f'Openvino {ov.__version__}')
    logging.info(f'Available devices {available_devices}')
    for device in available_devices: # openvino_devices:
        openvino_device_name(device)


def vcap_devices():
    all_gpus = DeviceMapper.map_to_all_gpus().filter_func(all_devices)
    single_gpu = DeviceMapper.map_to_single_cpu().filter_func(all_devices)
    openvino_devices = DeviceMapper.map_to_openvino_devices().filter_func(all_devices)

    logging.info(f'VisionCapsule {vcap_version}')
    logging.info(f'All devices {all_devices}')
    logging.info(f'    map_to_all_gpus         : {all_gpus}')
    logging.info(f'    map_to_single_cpu       : {single_gpu}')
    logging.info(f'    map_to_openvino_devices : {openvino_devices}')

    for device in openvino_devices:
        openvino_device_name(device)


@command("devices")
def devices_main():
    logging.info(f"\n")
    vcap_devices()
    logging.info(f"\n")
    ov_devices()
    logging.info(f"\n")
    nvml_devices()
    logging.info(f"\n")
    torch_devices()
    logging.info(f"\n")
    tf_devices()


if __name__ == "__main__":
    # devices_main()
    by_name["devices"]()

