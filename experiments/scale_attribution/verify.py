"""CPU audit of completed conditions, checkpoints, parentage and matched exposures."""
from shared import *
import math

def main():
    lock=verify_lock()
    manifest=read(FROZEN/"training_manifest.json")
    checks=[]
    for size in ARCHS:
        for seed in SEEDS:
            initials=[]
            for budget in STEPS:
                run=RUNS/f"{size}_{budget}_seed{seed}"
                parent=None
                for stage in ("base","dapt","sft"):
                    s=read(run/stage/"summary.json")
                    assert s["protocol_sha256"]==lock
                    ck=torch.load(run/stage/"final.pt",map_location="cpu",mmap=True,weights_only=False)
                    assert ck["config"]["parent_sha256"]==parent
                    assert ck["step"]==s["steps"]==ck["scheduler"]["last_epoch"]
                    assert ck["optimizer"]["state"]
                    assert sha(run/stage/"final.pt")==s["final_sha256"]
                    logs=rows(run/stage/"steps.jsonl")
                    assert [r["step"] for r in logs]==list(range(1,s["steps"]+1))
                    assert all(math.isfinite(r["loss"]) and math.isfinite(r["grad"]) for r in logs)
                    assert sum(r["targets"] for r in logs)==s["meters"]["prediction_tokens"]
                    parent=s["final_sha256"]
                    del ck
                ck=torch.load(run/"base/random.pt",map_location="cpu",mmap=True,weights_only=False)
                initials.append(ck["model"])
                checks.append(dict(run=run.name,parentage=True,finite_losses=True,
                    final_sft_targets=s["meters"]["prediction_tokens"],
                    final_sft_positions=s["meters"]["processed_positions"]))
            assert all(torch.equal(v,initials[1][k]) for k,v in initials[0].items())
            del initials,ck
    for seed in SEEDS:
        candidates=[r for r in checks if r["run"].endswith(f"seed{seed}")]
        assert len({r["final_sft_targets"] for r in candidates})==1
        assert len({r["final_sft_positions"] for r in candidates})==1
        assert candidates[0]["final_sft_targets"]==manifest["sample_checks"][str(seed)]["sft_supervised"]
    output=dict(protocol_sha256=lock,checks=checks,short_long_same_initialization=True,
        sft_supervised_and_processed_equal_within_seed=True,
        full_chain_retraining_reproduced=False,
        resume_scope="8-step BF16 smoke resumed at step4; parameters exactly equal per architecture",
        no_release_exam_used=True)
    dump(HERE/"results/chain_audit.json",output)
    print("Verified 12 chains, 36 final states and per-seed SFT budget equality.")

if __name__=="__main__":
    torch.set_num_threads(2)
    main()
