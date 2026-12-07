#!/usr/bin/env python3
"""Run tiny Torch ablation tests without model downloads or railway data."""
import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    import numpy as np
    import torch
    path=Path(__file__).resolve().parent/"ablation_model.py"
    spec=importlib.util.spec_from_file_location("_ablation_model_test",path)
    model=importlib.util.module_from_spec(spec);spec.loader.exec_module(model)
    def atomic_json(path,value):
        Path(path).write_text(json.dumps(value,indent=2)+"\n")
    profiler=SimpleNamespace(NUM=["A","B","C","D"],CAT=["C1"],
                            initial_state_sha256=lambda obj,torch:model.state_sha256(obj,torch))
    with tempfile.TemporaryDirectory() as temporary:
        ctx=SimpleNamespace(torch=torch,np=np,device=torch.device(args.device),original=Path(temporary),
            plm=Path(temporary),m=SimpleNamespace(profiler=profiler,support=SimpleNamespace(atomic_json=atomic_json)))
        result=model.runtime_self_test(ctx,Path(temporary))
        print(json.dumps(result,indent=2))
        if not result["passed"]:
            raise RuntimeError("Ablation model tests failed")


if __name__=="__main__":
    main()
