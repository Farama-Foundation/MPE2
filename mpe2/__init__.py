from pettingzoo import register as _register

__version__ = "1.2.0"


# PettingZoo loads the simulation code only when the environment is created.
for _name, _version in (
    ("collect_treasure", 1),
    ("simple", 3),
    ("simple_adversary", 3),
    ("simple_crypto", 3),
    ("simple_formation", 2),
    ("simple_line", 2),
    ("simple_push", 3),
    ("simple_reference", 3),
    ("simple_speaker_listener", 4),
    ("simple_spread", 4),
    ("simple_tag", 4),
    ("simple_world_comm", 3),
):
    _env_id = f"mpe/{_name}-v{_version}"
    _module = f"mpe2.{_name}.{_name}"
    _register("aec", _env_id, entry_point=f"{_module}:_make_aec")
    _register("parallel", _env_id, entry_point=f"{_module}:_make_parallel")


try:
    import sys

    from farama_notifications import notifications

    if "mpe2" in notifications and __version__ in notifications["mpe2"]:
        print(notifications["mpe2"][__version__], file=sys.stderr)
except Exception:  # nosec
    pass
