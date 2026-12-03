# RSN Final Project

## Tests

From the repo root, with the project venv active:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
```

(`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is only needed if ROS is sourced, since its pytest plugins need extra packages.)
The integration test is skipped automatically if the recorded `.mcap` bags aren't present.
