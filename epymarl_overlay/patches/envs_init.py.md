# Patch: `epymarl/src/envs/__init__.py` (SMAClite optional)

Stock EPyMARL imports the SMAClite wrapper unconditionally at the top of
`envs/__init__.py`:

```python
from .smaclite_wrapper import SMACliteWrapper
```

`smaclite_wrapper.py` in turn does `import smaclite`. Because this runs at
import time, loading the `envs` package — and therefore **any** environment,
including `edge_network` — fails with:

```
ModuleNotFoundError: No module named 'smaclite'
```

unless the optional SMAC stack is installed. The `edge_network` environment
never uses SMAClite, so the overlay wraps the import so a missing `smaclite`
degrades gracefully.

**Anchor:** the exact line `from .smaclite_wrapper import SMACliteWrapper`.

**Replacement:**

```python
try:
    from .smaclite_wrapper import SMACliteWrapper
except ImportError:
    # SMAClite is optional and not needed for the edge_network env.
    SMACliteWrapper = None
```

The block is wrapped in `# >>> marl-edge overlay >>> smaclite_optional`
sentinels, so re-running the installer is a no-op.

**Tolerant:** if the anchor line is absent (e.g. a customised EPyMARL clone
that already lazily registers SMAClite), the installer prints a note and skips
this patch instead of failing.

If you *do* want to run SMAClite environments, install it with:

```bash
pip install git+https://github.com/uoe-agents/smaclite.git
```
