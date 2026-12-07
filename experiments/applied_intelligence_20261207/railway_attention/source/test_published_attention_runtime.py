#!/usr/bin/env python3
"""Run the tiny comparator Torch tests; no model downloads or dataset inputs."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    import numpy as np
    import torch
    root=Path(__file__).resolve().parent
    def load(name,path):
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
    comparator=load("_comparator_runtime_test",root/"published_attention.py")
    base=load("_comparator_fingerprint_helper",root/"ablation_model.py")
    def atomic_json(path,value):Path(path).write_text(json.dumps(value,indent=2)+"\n")
    profiler=SimpleNamespace(NUM=["A","B","C","D"],CAT=["C1"],initial_state_sha256=lambda m,t:base.state_sha256(m,t))
    with tempfile.TemporaryDirectory() as temporary:
        ctx=SimpleNamespace(torch=torch,np=np,device=torch.device(args.device),original=Path(temporary),plm=Path(temporary),
            m=SimpleNamespace(profiler=profiler,support=SimpleNamespace(atomic_json=atomic_json)))
        result=comparator.runtime_self_test(ctx,Path(temporary))
        print(json.dumps(result,indent=2))


if __name__=="__main__":main()
