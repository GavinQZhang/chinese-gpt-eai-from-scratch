"""Repository entry point for single, batch, and interactive inference."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "experiments/general_to_embodied"
sys.path[:0] = [str(ROOT), str(MAIN)]
import importlib.util
_spec = importlib.util.spec_from_file_location('report_ask', MAIN / 'ask.py')
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
main = _module.main
if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--tokenizer" not in argv:
        argv += ["--tokenizer", str(MAIN / "data/tokenizer.json")]
    main(argv)
