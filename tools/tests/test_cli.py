"""The command line entry point."""
from .conftest import tools_command

COMMANDS = ["capsule_packaging", "capsule_inference", "devices"]


def test_no_arguments_prints_help_and_succeeds():
    result = tools_command()
    assert result.returncode == 0
    output = result.stdout + result.stderr
    for command in COMMANDS:
        assert command in output


def test_unknown_command_is_reported():
    result = tools_command("not_a_command")
    output = result.stdout + result.stderr
    assert "Unknown command: not_a_command" in output
    assert result.returncode != 0


def test_commands_with_arguments_have_help():
    for command in ["capsule_packaging", "capsule_inference"]:
        result = tools_command(command, "--help")
        assert result.returncode == 0, f"{command}: {result.stderr[-500:]}"
        assert "usage" in (result.stdout + result.stderr).lower()


def test_devices_lists_the_devices():
    # "devices" takes no arguments; it prints the devices vcap can use
    result = tools_command("devices")
    assert result.returncode == 0, result.stderr[-500:]
    assert "CPU" in result.stdout + result.stderr
