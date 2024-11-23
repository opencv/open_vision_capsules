#
# Copyright (c) 2024 AOTU, Inc.  All rights reserved. Contains Proprietary Information. RESTRICTED COMPUTER SOFTWARE.  LIMITED RIGHTS DATA.
#
from openvisioncapsule_tools.command_utils import command
from vcap.device_mapping import DeviceMapper, get_all_devices
import openvino as ov
import logging
import sys


def openvino_device_name(device):
    core = ov.Core()
    property_key = 'FULL_DEVICE_NAME'
    try:
        property_val = core.get_property(device, property_key)
        logging.info(f'    {device:5}             : {property_val}')
    except Exception as e:
        logging.info(e)


def tf_devices():
    import tensorflow as tf
    from tensorflow.python.client import device_lib

    def get_available_devices():
        local_device_protos = device_lib.list_local_devices()
        return [x.name for x in local_device_protos]

    def print_device_details():
        local_device_protos = device_lib.list_local_devices()
        for device in local_device_protos:
            logging.info(f"list_local_devices: Name: {device.name}")
            logging.info(f"list_local_devices: Device Type: {device.device_type}")
            logging.info(f"list_local_devices: Memory: {device.memory_limit / (1024 * 1024)} MB")
            logging.info(f"list_local_devices: Physical Device Desc: {device.physical_device_desc}")

    for device in tf.config.list_physical_devices():
        logging.info(f'list_physical_devices: {device.name}')
        logging.info(f'list_physical_devices: {tf.config.experimental.get_device_details(device)}')

    logging.info(f'list_local_devices: {get_available_devices()}')

    print_device_details()


def torch_devices():
    import torch
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            logging.info(f"Torch device          : GPU {i}: {torch.cuda.get_device_name(i)}")
        logging.info(f"    Current device    : {torch.cuda.current_device()}")
    

def nvml_devices():
    from pynvml import nvmlInit, nvmlDeviceGetCount, nvmlDeviceGetHandleByIndex, nvmlShutdown, nvmlDeviceGetName
    nvmlInit()
    deviceCount = nvmlDeviceGetCount()
    for i in range(deviceCount):
        handle = nvmlDeviceGetHandleByIndex(i)
        logging.info(f"nvml device           : GPU {i}: {nvmlDeviceGetName(handle)}")
    nvmlShutdown()


def ov_devices():
    available_devices = ov.runtime.Core().available_devices
    logging.info(f'Openvino devices      : {available_devices}')
    for device in available_devices: # openvino_devices:
        openvino_device_name(device)


def vcap_devices():
    logging.basicConfig(format='[ %(levelname)s ] %(message)s', level=logging.INFO, stream=sys.stdout)

    all_devices = get_all_devices()

    all_gpus = DeviceMapper.map_to_all_gpus().filter_func(all_devices)
    single_gpu = DeviceMapper.map_to_single_cpu().filter_func(all_devices)
    openvino_devices = DeviceMapper.map_to_openvino_devices().filter_func(all_devices)

    logging.info(f'VisionCapsule devices : {all_devices}')
    logging.info(f'    GPUs devices      : {all_gpus}')
    logging.info(f'    Single GPU device : {single_gpu}')
    logging.info(f'    Openvino devices  : {openvino_devices}')

    for device in openvino_devices:
        openvino_device_name(device)


@command("devices")
def devices_main():
    vcap_devices()
    logging.info(f"\n")
    ov_devices()
    logging.info(f"\n")
    nvml_devices()
    logging.info(f"\n")
    torch_devices()
    # tf_devices()


if __name__ == "__main__":
    # devices_main()
    by_name["devices"]()

