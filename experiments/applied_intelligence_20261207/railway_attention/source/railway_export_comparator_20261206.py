#!/usr/bin/env python3
"""Verify/export five completed cap-20 published attention fits; no tensor loading or inference."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import uuid
import zipfile

HERE = Path(__file__).resolve().parent
SUPPORT_SHA = "6fb83cbf7dcbbbf0e296a10e0f312f9b0b3d3eb9b1b82cf1ecb180dd479129d3"
PILOT_SHA = "86bb2c72a6b7b1079a07bb31fc8bd21134ddb66e31d4b3f447b7d2df503be853"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(path, expected):
    need(path.is_file() and sha(path) == expected, "Code hash mismatch: "+str(path))
    spec = importlib.util.spec_from_file_location("_comparator_export_"+path.stem,path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def verify_completed_study(folder, package_root=HERE, check_checkpoints=True):
    core = load(package_root/"comparator_support.py", SUPPORT_SHA)
    support = load(package_root/"dependencies/pilot_support.py", PILOT_SHA)
    protocol = read(folder/"run_protocol.json")
    protocol_sha = sha(folder/"run_protocol.json")
    done = read(folder/"completion.json")
    need(done["status"] == "PUBLISHED_COMPARATOR_COMPLETE" and done["fits_completed"] == 5
         and done["test_evaluated"] is False and done["run_protocol_sha256"] == protocol_sha,
         "Published comparator study is not complete")
    need(protocol["seeds"] == list(core.SEEDS) and protocol["modes"] == list(core.MODES)
         and protocol["test_read_by_this_run"] is False, "Comparator design/exposure differs")
    need(protocol["code_sha256"]["comparator_support.py"] == SUPPORT_SHA
         and protocol["code_sha256"]["dependencies/pilot_support.py"] == PILOT_SHA,
         "Recorded helper hashes differ")
    for name, expected in protocol["code_sha256"].items():
        need(sha(core.safe_file(package_root,name)) == expected, "Recorded source differs: "+name)
    summary = read(core.checked_ref(folder,done["validation_summary"]))
    first = summary["results"]["65"]["published_attention"]
    expected = core.saved_predictions(core.checked_ref(folder,first["best_validation_predictions"]))
    expected_ids, expected_truth = expected["identities"], expected["truth"]
    orders, results, checkpoints, epochs, initializations = {}, {}, {}, 0, {}
    for seed in core.SEEDS:
        results[str(seed)] = {}
        for mode in core.MODES:
            fit_folder = folder/("seed_"+str(seed))/mode
            state = read(fit_folder/"state.json")
            result = core.verify_fit_records(folder,fit_folder,state,mode,seed,protocol_sha,
                support.advance_selection,expected_ids,expected_truth,orders,check_checkpoints)
            reference = done["fit_receipts"][str(seed)][mode]
            need(reference["path"] == (fit_folder/"completion.json").relative_to(folder).as_posix()
                 and read(core.checked_ref(folder,reference)) == result
                 and result == summary["results"][str(seed)][mode], "Fit receipt/summary mismatch")
            init = read(core.checked_ref(folder,result["initialization"]))
            shared = {key:init[key] for key in
                ("full_fresh_legacy_model_state_sha256","shared_parameters_sha256")}
            need(shared["full_fresh_legacy_model_state_sha256"]
                    == protocol["parent_initialization"][str(seed)]["full_fresh_model_state_sha256"],
                 "Fresh initialization differs from the accepted parent fingerprint")
            need(initializations.setdefault(seed,shared) == shared, "Common initialization differs within seed")
            checkpoints.update(core.verify_checkpoint_inventory(folder,fit_folder,state,protocol_sha,check_checkpoints))
            results[str(seed)][mode] = result
            epochs += result["last_epoch"]
            print("PASS seed={} {}: {} epochs".format(seed,mode,result["last_epoch"]),flush=True)
    aggregate = core.aggregate(results)
    for key,value in aggregate.items():
        need(summary[key] == value,"Recomputed summary differs: "+key)
    files = {}
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix in (".json",".csv"):
            relative = path.relative_to(folder).as_posix()
            core.safe_file(folder,relative)
            need(path.stat().st_size <= 16*1024**2,"Unexpectedly large review artifact")
            files[relative] = {"sha256":sha(path),"size_bytes":path.stat().st_size}
    for required in ("run_protocol.json","environment.json","completion.json","validation_summary.json"):
        need(required in files,"Missing study metadata: "+required)
    return {"protocol":protocol,"protocol_sha":protocol_sha,"files":files,
        "checkpoints":checkpoints,"epochs":epochs,"core":core,"conditions":aggregate["conditions"]}


def export(folder, output, package_root=HERE):
    checked = verify_completed_study(folder,package_root)
    core, files, protocol = checked["core"], checked["files"], checked["protocol"]
    need(output.suffix == ".zip" and output.parent.is_dir() and folder not in output.parents
         and not output.exists() and not output.is_symlink(), "Use a new ZIP outside the study folder")
    report = {"status":"COMPARATOR_REVIEW_EXPORT_COMPLETE","fits":5,
        "epochs_metrics_recomputed":checked["epochs"],"checkpoint_bytes_verified":checked["checkpoints"],
        "run_protocol_sha256":checked["protocol_sha"],"source_files":files,
        "source_code_sha256":protocol["code_sha256"],"test_data_read":False,"new_training":False,
        "checkpoint_deserialization":False,"checkpoint_bytes_included":False,
        "exporter_sha256":sha(Path(__file__).resolve()),
        "created_at_utc":datetime.now(timezone.utc).isoformat()}
    temporary = output.parent/("."+output.name+"."+uuid.uuid4().hex+".tmp")
    try:
        with temporary.open("xb") as stream:
            with zipfile.ZipFile(stream,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
                for relative,item in sorted(files.items()):
                    data = core.safe_file(folder,relative).read_bytes()
                    need(hashlib.sha256(data).hexdigest() == item["sha256"],"Artifact changed during export")
                    archive.writestr("study/"+relative,data)
                for name,expected in sorted(protocol["code_sha256"].items()):
                    data = core.safe_file(package_root,name).read_bytes()
                    need(hashlib.sha256(data).hexdigest() == expected,"Source changed during export")
                    archive.writestr("source/"+name,data)
                archive.writestr("EXPORT_REPORT.json",json.dumps(report,indent=2,allow_nan=False)+"\n")
                archive.writestr(Path(__file__).name,Path(__file__).read_bytes())
            stream.flush();os.fsync(stream.fileno())
        with zipfile.ZipFile(temporary) as archive:
            need(archive.testzip() is None,"ZIP CRC check failed")
        os.link(str(temporary),str(output))
    finally:
        if temporary.exists():
            temporary.unlink()
    print("COMPARATOR_REVIEW_EXPORT_COMPLETE",flush=True)
    print("EXPORT_ZIP="+str(output),flush=True)
    print("ZIP_SIZE_MIB={:.2f}".format(output.stat().st_size/1024**2),flush=True)
    print("ZIP_SHA256="+sha(output),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    folder=args.study.resolve()
    output=args.out.parent.resolve()/args.out.name if args.out else folder.parent/(
        folder.name+"_review_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]+".zip")
    try:
        with (folder/"comparator.lock").open("rb") as lock:
            try:
                fcntl.flock(lock.fileno(),fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("The comparator driver is still active")
            export(folder,output)
        return 0
    except Exception as exc:
        print("STOP: {}: {}".format(type(exc).__name__,exc),file=sys.stderr)
        print("Experiment files were not changed. Preserve them and send this error.",file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
