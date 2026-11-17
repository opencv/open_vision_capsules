"""Import every submodule of an installed package, so a broken wheel (missing file, bad import) fails the build.

Usage: python smoke_import.py <package>

An import that fails only because an optional third-party library is not installed (openvino, tensorflow backends, ...)
is reported as skipped. A failure inside the package itself, or for a missing vcap/vcap_utils module, fails the run.
"""
import importlib
import pkgutil
import sys

package_name = sys.argv[1]
package = importlib.import_module(package_name)
failed, skipped, ok = [], [], 0
for info in pkgutil.walk_packages(package.__path__, package_name + "."):
    try:
        importlib.import_module(info.name)
        ok += 1
    except ImportError as e:
        missing = getattr(e, "name", None) or ""
        if missing.split(".")[0] in ("vcap", "vcap_utils") or not isinstance(e, ModuleNotFoundError):
            failed.append((info.name, repr(e)))
        else:
            skipped.append((info.name, missing))
    except Exception as e:  # noqa: BLE001 - report everything
        failed.append((info.name, repr(e)))

print("%s: %d modules imported, %d skipped (optional library missing), %d failed" % (package_name, ok, len(skipped), len(failed)))
for name, missing in skipped:
    print("  skipped %s (needs %s)" % (name, missing))
for name, err in failed:
    print("  FAILED  %s: %s" % (name, err))
sys.exit(1 if failed else 0)
