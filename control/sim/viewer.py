"""Start the interactive model-target viewer: python -m control.sim.viewer."""
import sys

from .predict_scene import main


if __name__ == '__main__':
    args = sys.argv[1:]
    if '--headless' in args:
        args.remove('--headless')
    else:
        args = ['--live', *args]
    raise SystemExit(main(args))
