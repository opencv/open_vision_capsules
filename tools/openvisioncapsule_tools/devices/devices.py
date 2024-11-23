#
# Copyright (c) 2024 AOTU, Inc.  All rights reserved. Contains Proprietary Information. RESTRICTED COMPUTER SOFTWARE.  LIMITED RIGHTS DATA.
#
from openvisioncapsule_tools.command_utils import command
from vcap.device_mapping import DeviceMapper, get_all_devices
import openvino as ov
import logging
import sys

def device_name(device):
    core = ov.Core()
    property_key = 'FULL_DEVICE_NAME'
    try:
        property_val = core.get_property(device, property_key)
        logging.info(f'                    {device}: {property_key}: {property_val}')
    except Exception as e:
        logging.info(e)

@command("devices")
def devices_main():
    logging.basicConfig(format='[ %(levelname)s ] %(message)s', level=logging.INFO, stream=sys.stdout)

    all_devices = get_all_devices()

    all_gpus = DeviceMapper.map_to_all_gpus().filter_func(all_devices)
    single_gpu = DeviceMapper.map_to_single_cpu().filter_func(all_devices)
    openvino_devices = DeviceMapper.map_to_openvino_devices().filter_func(all_devices)

    logging.info(f'All devices     : {all_devices}')
    for device in all_devices: # openvino_devices:
        device_name(device)

    logging.info(f'All GPUs        : {all_gpus}')
    logging.info(f'Single GPU      : {single_gpu}')
    logging.info(f'Openvino devices: {openvino_devices}')


if __name__ == "__main__":
    # devices_main()
    by_name["devices"]()

