"""Run only the report's cumulative language-model extension and matched DAPT."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/general_to_embodied")]
import numpy as np
import torch
from common import DATA, DOMAINS, RESULTS, RUNS, TOKENIZER, CTX, load, dump, hash_file
from lm_eval import spans, suite
from train_chain import DAPT_TARGETS, OLD_T, tokenizer, lm_run, model

def main():
    torch.use_deterministic_algorithms(True)
    t, legacy = tokenizer(), tokenizer(OLD_T)
    ex = DATA / "recovery_extension"
    manifest = load(ex / "manifest.json")
    target = ex / "train.u16"
    assert manifest["train_sha256"] == hash_file(target)
    assert manifest["tokenizer_sha256"] == hash_file(TOKENIZER)
    assert manifest["wikipedia_fraction_prediction_positions"] <= .65
    assert manifest["original_general_manifest_sha256"] == hash_file(DATA / "general/manifest.json")
    val = spans(("general",), "dev", t, legacy)
    b = load(RUNS / "base_selection.json")
    lp = len(np.memmap(target, dtype="<u2", mode="r"))
    extension = lm_run("recovery_base_extension", {"extension": (lp-1)//CTX}, .00016, 20261205,
        val, Path(b["path"]), milestones={"30m": 30_000_000, "60m": 60_000_000},
        streams_override={"extension": target}, extra_config=dict(
            manifest=hash_file(ex/"manifest.json"), data=manifest["train_sha256"],
            unique_positions_in_full_stream=manifest["additional_unique_prediction_positions"],
            replay_positions_in_full_stream=manifest["replay_prediction_positions"],
            excluded_complete_block_tail=(lp-1)%CTX))
    b2 = min(extension["checkpoints"], key=lambda x: x["dev"]["summary"]["general"]["bpb"])
    allval = spans(("general", *DOMAINS), "dev", t, legacy)
    base2 = suite(model(b2["path"]), t, allval)
    n = DAPT_TARGETS//CTX
    d = 2*n//5
    after = lm_run("recovery_ext_dapt", {"ai":d,"embodied":d,"general":n-2*d},
        .0001, 20261202, allval, Path(b2["path"]))
    dump(RESULTS/"recovery/extension_lm.json", dict(B_original=b, B_extended=b2, extended_dev=base2,
        DAPT_extended=after["checkpoints"][-1], general_exposure_extension=extension["prediction_targets"],
        min_novel_positions_in_extension=manifest["additional_unique_prediction_positions"]-(lp-1)%CTX,
        max_novel_positions_in_extension=manifest["additional_unique_prediction_positions"]))

if __name__ == "__main__":
    main()
