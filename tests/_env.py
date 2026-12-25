"""Import first in every test module: keeps tests off the live store and off the network."""

import atexit
import os
import shutil
import tempfile

_live = os.path.expanduser("~/.local/share/memoria")
if not os.environ.get("MEMORIA_DATA_DIR") or os.path.realpath(os.environ["MEMORIA_DATA_DIR"]) == os.path.realpath(_live):
    _tmp = tempfile.mkdtemp(prefix="memoria-test-")
    atexit.register(shutil.rmtree, _tmp, True)
    os.environ["MEMORIA_DATA_DIR"] = _tmp
os.environ["MEMORIA_SECRETS_FILE"] = os.devnull
os.environ["MEMORIA_PEOPLE"] = "alex,robin"  # invented; test_people.py covers the default and other sets
os.environ.pop("MEMORIA_USER", None)
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the model must come from the local cache
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
