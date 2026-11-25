# Family descriptions

These JSON files select navigation axes for `python -m trudi.registry describe
--config PATH`. They do not replace training YAML or persisted checkpoint keys.
The returned `launch_config` points to an existing training overlay when an exact
one is available. A null value requires an explicit caller config.

For the API, compatibility limits and source owners, see
[the registry reference](../../docs/reference/policy-family-registry.md).
