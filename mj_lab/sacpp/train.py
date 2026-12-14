"""Train SAC++ or TD3++ — the entry point (co_gym's launch.py counterpart).

    python train.py --algo sacpp --env_name Isaac-Velocity-Flat-G1-v0 [flags ...]          # the current SAC++
    python train.py --algo sacpp --sacppmh_preset report --env_name ... [flags ...]         # the technical report
    python train.py --algo td3pp --env_name Isaac-Velocity-Flat-G1-v0 [flags ...]

--algo picks the algorithm class (sacpp/algorithms/__init__.py); every other flag is FastTD3's own
(sacpp/config/hyperparams.py), --sacppmh_* (sacpp/algorithms/sacpp.py SACPPConfig) or --td3r_*
(sacpp/networks/representation.py RepresentationConfig). Flags given on the command line override the preset.
"""
import sys


def pop_algo(argv):
    """(algorithm name, argv without --algo NAME / --algo=NAME)."""
    rest, name, i = [], None, 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--algo":
            if i + 1 >= len(argv):
                raise SystemExit("--algo needs a value: sacpp or td3pp")
            name, i = argv[i + 1], i + 2
            continue
        if tok.startswith("--algo="):
            name = tok.partition("=")[2]
        else:
            rest.append(tok)
        i += 1
    if name is None:
        raise SystemExit("--algo is required: sacpp or td3pp")
    return name, rest


def main():
    name, sys.argv = pop_algo(sys.argv)
    from sacpp.core.trainer import train   # first: it sets the threading / backend environment before torch loads
    from sacpp.algorithms import ALGORITHMS
    from sacpp.envs.extra_tasks import register

    register()   # tasks outside isaaclab_tasks (sacpp/envs/extra_tasks.py), before the app starts
    if name not in ALGORITHMS:
        raise SystemExit(f"unknown --algo {name!r}; known: {sorted(ALGORITHMS)}")
    train(ALGORITHMS[name])


if __name__ == "__main__":
    main()
