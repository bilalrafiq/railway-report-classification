"""Synthetic policy, integrity and export checks. No trained results or tensors."""
from contextlib import redirect_stdout
import copy
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

HERE = Path(__file__).resolve().parent


def load(name, relative):
    spec=importlib.util.spec_from_file_location(name,HERE/relative)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


core=load("_test_comparator_support","comparator_support.py")
pilot=load("_test_comparator_pilot","dependencies/pilot_support.py")
exporter=load("_test_comparator_export","railway_export_comparator_20261206.py")


class PolicyTests(unittest.TestCase):
    def history(self,scores):
        history=[];control=core.initial_control()
        for epoch,score in enumerate(scores,1):
            control=pilot.advance_selection(control,epoch,score,20,min_epochs=5,patience=3)
            history.append({"epoch":epoch,"training_records":99784,"training_minibatches":12473,
                            "macro_f1":score,"control":control})
        core.validate_history(history,control,pilot.advance_selection)
        return history,control

    def test_fixed_twenty_cap_has_no_extension(self):
        history,state=self.history([.7+i/1000 for i in range(20)])
        self.assertIsNone(history[14]["control"]["stop_reason"])
        self.assertEqual(state["stop_reason"],"CAP_REACHED")
        with self.assertRaises(RuntimeError):
            pilot.advance_selection(state,21,.9,20)

    def test_minimum_five_ties_and_preserved_earliest_best(self):
        history,state=self.history([.8,.8,.8,.8,.8])
        self.assertIsNone(history[3]["control"]["stop_reason"])
        self.assertEqual((state["best_epoch"],state["stale"],state["stop_reason"]),(1,4,"EARLY_STOPPED"))
        with self.assertRaises(RuntimeError):
            pilot.advance_selection(state,6,.9,20)

    def test_snapshot_cannot_change_seed_cap_or_control(self):
        history,state=self.history([.8,.81,.82,.81,.81,.81])
        snapshot={"format_version":2,"mode":"published_attention","seed":65,"run_protocol_sha256":"x",
                  "cap_when_saved":20,"history":history,"control":state}
        core.validate_snapshot(snapshot,{"control":state},"published_attention",65,"x",pilot.advance_selection)
        wrong=copy.deepcopy(snapshot);wrong["cap_when_saved"]=15
        with self.assertRaises(ValueError):
            core.validate_snapshot(wrong,{"control":state},"published_attention",65,"x",pilot.advance_selection)

    def test_aggregate_keeps_five_designated_seeds(self):
        data={str(s):{m:{"best_validation_macro_f1":.8+i*.001+j*.002}
                     for j,m in enumerate(core.MODES)} for i,s in enumerate(core.SEEDS)}
        result=core.aggregate(data)
        self.assertEqual(result["paired_seed_contrasts"],{})
        self.assertEqual(result["conditions"]["published_attention"]["seed_order"],list(core.SEEDS))
        del data["69"]
        with self.assertRaises(ValueError):
            core.aggregate(data)


class Fixture:
    def __init__(self,folder):
        self.folder=folder;folder.mkdir()
        (folder/"comparator.lock").touch()
        code=["comparator_support.py","dependencies/pilot_support.py","railway_export_comparator_20261206.py"]
        self.write("run_protocol.json",{"code_sha256":{n:core.sha(HERE/n) for n in code},
            "seeds":list(core.SEEDS),"modes":list(core.MODES),"test_read_by_this_run":False,
            "parent_initialization":{str(seed):{"full_fresh_model_state_sha256":"a"*64} for seed in core.SEEDS}})
        self.protocol_sha=core.sha(folder/"run_protocol.json")
        self.write("environment.json",{"synthetic_fixture":True})
        stream=io.StringIO(newline="");writer=csv.writer(stream)
        writer.writerow(["incident_id","date","true","predicted","p0","p1","p2"])
        index=0
        for label,count in enumerate([2556,2511,1121]):
            for unused in range(count):
                writer.writerow(["synthetic_"+str(index),"2019-01-01",label,label]+[int(k==label) for k in range(3)])
                index+=1
        self.csv=stream.getvalue().encode()

    def write(self,name,value):
        p=self.folder/name;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(value,indent=2)+"\n")

    def ref(self,name):
        return core.ref(self.folder,self.folder/name)

    def fit(self,seed=65,mode="published_attention"):
        prefix="seed_{}/{}".format(seed,mode);at=self.folder/prefix
        history=[];control=core.initial_control();previous=None
        for epoch in range(1,6):
            name=prefix+"/epochs/epoch_{:03d}_fixture_predictions.csv".format(epoch)
            p=self.folder/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(self.csv)
            saved=core.saved_predictions(p)
            previous=control
            control=pilot.advance_selection(control,epoch,1.,20,min_epochs=5,patience=3)
            entry={"epoch":epoch,"training_records":99784,"training_minibatches":12473,
                "macro_f1":1.,"accuracy":1.,"confusion_matrix":saved["confusion_matrix"],"control":control,
                "train_seconds":2.,"validation_seconds":1.,
                "training_order_sha256":hashlib.sha256((str(seed)+str(epoch)).encode()).hexdigest(),
                "validation_predictions":self.ref(name)}
            history.append(entry)
            self.write(name.replace("_predictions.csv","_metrics.json"),entry)
        self.write(prefix+"/owner.json",{"run_protocol_sha256":self.protocol_sha,"relative_folder":prefix})
        cps={}
        for epoch in range(6):
            p=at/"checkpoints"/("epoch_{:03d}_fixture.pt".format(epoch))
            p.parent.mkdir(exist_ok=True);p.write_bytes(("Synthetic bytes, not a tensor: "+str(epoch)).encode())
            cps[epoch]=core.ref(self.folder,p)
            core.register_checkpoint(self.folder,at,cps[epoch],pilot.atomic_json)
        state={"mode":mode,"seed":seed,"run_protocol_sha256":self.protocol_sha,"control":control,
            "cap_when_saved":20,"checkpoint":cps[5],"best_checkpoint":cps[1]}
        self.write(prefix+"/state.json",state)
        previous_state=dict(state,control=previous,checkpoint=cps[4])
        self.write(prefix+"/previous_state.json",previous_state)
        self.write(prefix+"/history.json",{"source_checkpoint_sha256":cps[5]["sha256"],"epochs":history})
        self.write(prefix+"/initialization.json",{"seed":seed,"mode":mode,"run_protocol_sha256":self.protocol_sha,
            "full_fresh_legacy_model_state_sha256":"a"*64,"shared_parameters_sha256":"b"*64,
            "gate_customization_preserves_all_global_rngs":True,
            "rng_before_gate_customization_sha256":"c"*64,"rng_after_gate_customization_sha256":"c"*64})
        self.write(prefix+"/parameter_audit.json",{"mode":mode,"optimizer_parameters":100,
            "parameters_with_gradient":100,"optimizer_names_without_gradient":[]})
        self.write(prefix+"/verification/replay.json",{"status":"BEST_CHECKPOINT_VALIDATION_REPLAY_PASSED",
            "checkpoint":cps[1],"saved_selected_predictions":history[0]["validation_predictions"],
            "replayed_predictions":history[0]["validation_predictions"],"changed_classes":0,
            "maximum_probability_absolute_error":0.,"atol":1e-6,"rtol":1e-5,"test_evaluated":False})
        done={"status":"CORE_FIT_COMPLETE","mode":mode,"seed":seed,"run_protocol_sha256":self.protocol_sha,
            "last_checkpoint":cps[5],"best_checkpoint":cps[1],"best_epoch":1,"last_epoch":5,
            "stop_reason":"EARLY_STOPPED","test_evaluated":False,"best_validation_macro_f1":1.,
            "best_validation_accuracy":1.,"confusion_matrix":saved["confusion_matrix"],"classwise":saved["classwise"],
            "best_validation_predictions":history[0]["validation_predictions"],"training_seconds":10.,"validation_seconds":5.,
            "history":self.ref(prefix+"/history.json"),"parameter_audit":self.ref(prefix+"/parameter_audit.json"),
            "initialization":self.ref(prefix+"/initialization.json"),
            "best_checkpoint_replay":self.ref(prefix+"/verification/replay.json")}
        self.write(prefix+"/completion.json",done)
        core.prune_after_fit(self.folder,at,state,self.protocol_sha,pilot.atomic_json)
        return at,state,done

    def complete(self):
        results={};refs={}
        for seed in core.SEEDS:
            results[str(seed)]={};refs[str(seed)]={}
            for mode in core.MODES:
                at,state,done=self.fit(seed,mode)
                results[str(seed)][mode]=done;refs[str(seed)][mode]=core.ref(self.folder,at/"completion.json")
        self.write("validation_summary.json",{"run_protocol_sha256":self.protocol_sha,**core.aggregate(results),"results":results})
        self.write("completion.json",{"status":"PUBLISHED_COMPARATOR_COMPLETE","fits_completed":5,"test_evaluated":False,
            "run_protocol_sha256":self.protocol_sha,"validation_summary":self.ref("validation_summary.json"),"fit_receipts":refs})


class RecordAndExportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name).resolve()/"study"
        self.fixture=Fixture(self.folder)

    def tearDown(self):
        self.temp.cleanup()

    def verify_fit(self,at,state):
        pred=core.saved_predictions(self.folder/self.fixture.ref(str((at/"epochs/epoch_001_fixture_predictions.csv").relative_to(self.folder)))["path"])
        return core.verify_fit_records(self.folder,at,state,state["mode"],state["seed"],self.fixture.protocol_sha,
            pilot.advance_selection,pred["identities"],pred["truth"],{})

    def test_complete_record_recomputes_metrics_and_protected_checkpoints(self):
        at,state,done=self.fixture.fit()
        self.assertEqual(self.verify_fit(at,state),done)
        inventory=core.verify_checkpoint_inventory(self.folder,at,state,self.fixture.protocol_sha)
        self.assertEqual(len(inventory),3)
        self.assertTrue(all(item["registered"] for item in inventory.values()))

    def test_unexplained_missing_checkpoint_is_rejected(self):
        at,state,done=self.fixture.fit()
        for path in (at/"pruning").glob("*.json"):
            path.unlink()
        with self.assertRaisesRegex(ValueError,"missing without a pruning receipt"):
            core.verify_checkpoint_inventory(self.folder,at,state,self.fixture.protocol_sha)

    def test_rehashed_false_replay_error_is_rejected(self):
        at,state,done=self.fixture.fit()
        p=at/"verification/replay.json";record=core.read(p);record["maximum_probability_absolute_error"]=.01
        p.write_text(json.dumps(record));done["best_checkpoint_replay"]=core.ref(self.folder,p)
        (at/"completion.json").write_text(json.dumps(done))
        with self.assertRaisesRegex(ValueError,"replay error"):
            self.verify_fit(at,state)

    def test_rehashed_false_epoch_metrics_are_rejected(self):
        at,state,done=self.fixture.fit()
        p=at/"epochs/epoch_002_fixture_metrics.json";record=core.read(p);record["macro_f1"]=.2
        p.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError,"metric record differs"):
            self.verify_fit(at,state)

    def test_sample_orders_must_match_recorded_reference(self):
        at,state,done=self.fixture.fit()
        expected=core.saved_predictions(core.checked_ref(self.folder,done["best_validation_predictions"]))
        with self.assertRaisesRegex(ValueError,"sample orders differ"):
            core.verify_fit_records(self.folder,at,state,"published_attention",65,self.fixture.protocol_sha,
                pilot.advance_selection,expected["identities"],expected["truth"],{(65,1):"different"})

    def test_five_fit_export_checks_twenty_five_epochs_and_excludes_tensors(self):
        self.fixture.complete()
        output=self.folder.parent/"review.zip"
        before={str(p.relative_to(self.folder)):core.sha(p) for p in self.folder.rglob("*") if p.is_file()}
        with patch.object(exporter,"SUPPORT_SHA",core.sha(HERE/"comparator_support.py")),redirect_stdout(io.StringIO()):
            exporter.export(self.folder,output)
        after={str(p.relative_to(self.folder)):core.sha(p) for p in self.folder.rglob("*") if p.is_file()}
        self.assertEqual(before,after)
        with zipfile.ZipFile(output) as archive:
            self.assertIsNone(archive.testzip())
            report=json.loads(archive.read("EXPORT_REPORT.json"))
            self.assertEqual((report["fits"],report["epochs_metrics_recomputed"]),(5,25))
            self.assertEqual(len(report["checkpoint_bytes_verified"]),15)
            self.assertFalse(any(name.endswith(".pt") for name in archive.namelist()))
            self.assertFalse(report["checkpoint_deserialization"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
