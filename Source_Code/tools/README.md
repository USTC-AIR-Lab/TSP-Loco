# Source checks

Run from the repository root with Python 3.8:

```bash
python3 tools/verify_release.py
python3 tools/check_fsm.py --report /tmp/r2-fsm-check.json
```

`verify_release.py` checks source files, resources, and ROS launch references. `check_fsm.py` requires NumPy, pandas, SciPy, and a C++14 compiler.
