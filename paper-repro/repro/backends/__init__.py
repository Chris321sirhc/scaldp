"""Env backends.

`mjx` reuses upstream's own MuJoCo Playground wrapper. `mjlab` is written in P6 and
has to exist on both sides: as a case in upstream's make_envs (shipped as a patch)
and as an adapter our arm consumes. Neither exists yet.
"""
