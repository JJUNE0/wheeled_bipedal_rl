"""Command-line settings: the --<prefix><name> flags of a settings dataclass are split off argv before FastTD3's own
parser (tyro) reads the rest. Used for --sacppmh_* (algorithms.sacpp.SACPPConfig) and --td3r_*
(networks.representation.RepresentationConfig)."""
from __future__ import annotations

import dataclasses
import re

__all__ = ["parse_dims", "split_prefixed_argv"]


def split_prefixed_argv(argv, prefix: str, cls):
    """(cls built from the `<prefix><name> VALUE` / `<prefix><name>=VALUE` tokens of argv, argv without them).

    '-' and '_' are alike in the names (as tyro treats them); every other token is kept, in order. A value is converted
    with the type of the field's default, so a switch must be an int 0/1 field (a bool field would read "0" as True).
    cls must have validate()."""
    defaults = cls()
    names = {f.name for f in dataclasses.fields(cls)}
    vals, rest, i = {}, [], 0
    dash = prefix.replace("_", "-")
    while i < len(argv):
        tok = argv[i]
        if tok.startswith((prefix, dash)):
            flag, has_value, value = tok.partition("=")
            name = flag[len(prefix):].replace("-", "_")
            if name not in names:
                raise ValueError(f"unknown flag {flag!r}; known: {sorted(names)}")
            if not has_value:
                if i + 1 >= len(argv):
                    raise ValueError(f"{flag} needs a value")
                i += 1
                value = argv[i]
            vals[name] = type(getattr(defaults, name))(value)
        else:
            rest.append(tok)
        i += 1
    return cls(**vals).validate(), rest


def parse_dims(text: str):
    """"256,256" -> (256, 256); "" -> () (= the FastTD3-width default). 'x' also separates ("1024x512x256"), for job
    lines: sbatch --export splits on commas, so a job line must not contain one."""
    dims = tuple(int(t) for t in re.split(r"[,x]", text.replace(" ", "")) if t)
    if any(d < 1 for d in dims):
        raise ValueError(f"widths must be positive integers, got {text!r}")
    return dims
