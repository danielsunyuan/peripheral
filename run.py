"""Use only existing packages. Run with python -I -B -S run.py [test]."""
import sys
import os
from pathlib import Path

root = Path(__file__).resolve().parent
os.chdir(root)
if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
    raise SystemExit("Run with -IBS")
os.environ.clear()
os.environ.update(PATH="/usr/bin:/bin", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                  OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", TZ="UTC")

def guard(event, args):
    if event.startswith(("socket.connect", "socket.bind", "socket.getaddrinfo",
                         "socket.sendto", "subprocess.", "os.system")):
        raise RuntimeError("External I/O disabled")

sys.addaudithook(guard)
sys.path[:0] = [str(root), str(root / "source")]
packages = Path(sys.executable).parent.parent / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
sys.path.extend(str(Path(p).resolve()) for p in (sys.argv[2:] or [packages]))
import offline
if sys.argv[1:2] == ["test"]:
    import pytest
    import random
    import numpy
    numpy.random.seed(37)
    random.seed(37)
    raise SystemExit(pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider",
                                 "--confcutdir=.", "source/tests", "test_replay.py"]))
else:
    from replay import replay
    import json
    print(json.dumps(replay(), indent=2))
