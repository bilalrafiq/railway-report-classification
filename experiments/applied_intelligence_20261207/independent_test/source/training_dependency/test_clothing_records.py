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


core=load("_test_clothing_support","clothing_records.py")
pilot=load("_test_clothing_pilot","dependencies/pilot_support.py")
exporter=load("_test_clothing_export","railway_export_independent_20261207.py")


class PolicyTests(unittest.TestCase):
    def history(self,scores):
        history=[];control=core.initial_control()
        for epoch,score in enumerate(scores,1):
            control=pilot.advance_selection(control,epoch,score,20,min_epochs=5,patience=3)
            history.append({"epoch":epoch,"training_records":15850,"training_minibatches":1982,
                            "macro_f1":score,"control":control,"training_order_sha256":"0"*64,
                            "train_seconds":1.,"validation_seconds":1.})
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
                  "cap_when_saved":20,"history":history,"control":state,"validation_generator_state":[0]}
        core.validate_snapshot(snapshot,{"control":state},"published_attention",65,"x",pilot.advance_selection)
        wrong=copy.deepcopy(snapshot);wrong["cap_when_saved"]=15
        with self.assertRaises(ValueError):
            core.validate_snapshot(wrong,{"control":state},"published_attention",65,"x",pilot.advance_selection)

    def test_aggregate_keeps_five_designated_seeds(self):
        data={str(s):{m:{"best_validation_macro_f1":.8+i*.001+j*.002}
                     for j,m in enumerate(core.MODES)} for i,s in enumerate(core.SEEDS)}
        result=core.aggregate(data)
        self.assertEqual(set(result["paired_seed_contrasts"]),{"gated_minus_"+m for m in core.MODES if m!="gated"})
        self.assertEqual(result["conditions"]["published_attention"]["seed_order"],list(core.SEEDS))
        del data["69"]
        with self.assertRaises(ValueError):
            core.aggregate(data)

    def test_binary_metrics_handle_no_predicted_minority_and_exact_ties(self):
        result=core.metrics([0,0,1,1],[[0.,1.]]*4)
        self.assertEqual(result["confusion_matrix"],[[0,2],[0,2]])
        self.assertEqual(result["classwise"][0]["precision"],0.)
        self.assertEqual(result["classwise"][0]["f1"],0.)
        self.assertAlmostEqual(result["macro_f1"],1/3)
        tied=core.metrics([0,1],[[.5,.5],[.5,.5]])
        self.assertEqual(tied["confusion_matrix"],[[1,0],[1,0]])
        self.assertEqual(core.metrics([1],[[0.,1.]])["classwise"][0]["recall"],0.)

    def test_invalid_binary_probabilities_and_labels_are_rejected(self):
        for labels,values in [([2],[[.1,.9]]),([0],[[float("nan"),1.]]),
                              ([0],[[-.1,1.1]]),([0],[[.2,.2]]),([0],[[.2,.3,.5]]),([],[])]:
            with self.assertRaises(ValueError):
                core.metrics(labels,values)

    def test_review_allowlist_excludes_private_data_and_unknown_methods(self):
        for name in ["private_data/test.jsonl","test_predictions.csv","seed_65/test/epochs/epoch_001_predictions.csv",
                     "classical_baselines/generation_000000000000/raw_rows.csv","train.json"]:
            self.assertFalse(exporter._review_artifact_allowed(name))
        self.assertTrue(exporter._review_artifact_allowed("seed_65/gated/epochs/epoch_001_fixture_predictions.csv"))


class Fixture:
    def __init__(self,folder):
        self.folder=folder;folder.mkdir()
        (folder/"clothing.lock").touch()
        self.package=folder.parent/"package";self.package.mkdir()
        code=["clothing_records.py","dependencies/pilot_support.py","railway_export_independent_20261207.py"]
        for name in code:
            target=self.package/name;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((HERE/name).read_bytes())
        manifest={"files":{name:{"sha256":core.sha(self.package/name),"size_bytes":(self.package/name).stat().st_size} for name in code}}
        (self.package/"SOURCE_MANIFEST.json").write_text(json.dumps(manifest))
        self.write("run_protocol.json",{"code_sha256":{n:core.sha(self.package/n) for n in code},
            "source_manifest_sha256":core.sha(self.package/"SOURCE_MANIFEST.json"),
            "seeds":list(core.SEEDS),"modes":list(core.MODES),"test_read_by_model_loader":False})
        self.protocol_sha=core.sha(folder/"run_protocol.json")
        self.write("environment.json",{"synthetic_fixture":True})
        stream=io.StringIO(newline="");writer=csv.writer(stream)
        writer.writerow(["example_id","group_id","true","predicted","p0","p1"])
        index=0
        for label,count in enumerate([615,2781]):
            for unused in range(count):
                writer.writerow([str(index),hashlib.sha256(str(index%175).encode()).hexdigest(),label,label]+[int(k==label) for k in (0,1)])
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
            entry={"epoch":epoch,"training_records":15850,"training_minibatches":1982,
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
            "full_fresh_legacy_model_state_sha256":"a"*64,"full_fresh_binary_base_state_sha256":"d"*64,"shared_parameters_sha256":"b"*64,
            "gate_customization_preserves_all_global_rngs":True,
            "rng_before_gate_customization_sha256":"c"*64,"rng_after_gate_customization_sha256":"c"*64})
        self.write("seed_"+str(seed)+"/shared_initialization.json",{"seed":seed,"legacy_sha256":"a"*64,
            "binary_base_sha256":"d"*64,"shared_parameters_sha256":"b"*64,
            "rng_after_gate_customization_sha256":"c"*64,"run_protocol_sha256":self.protocol_sha})
        replay_csv=at/"verification/best_replay_fixture_predictions.csv";replay_csv.parent.mkdir(exist_ok=True);replay_csv.write_bytes(self.csv)
        self.write(prefix+"/parameter_audit.json",{"mode":mode,"optimizer_parameters":100,
            "parameters_with_gradient":100,"optimizer_names_without_gradient":[]})
        self.write(prefix+"/verification/best_replay_fixture.json",{"status":"BEST_CHECKPOINT_VALIDATION_REPLAY_PASSED",
            "checkpoint":cps[1],"saved_selected_predictions":history[0]["validation_predictions"],
            "replayed_predictions":core.ref(self.folder,replay_csv),"changed_classes":0,
            "maximum_probability_absolute_error":0.,"atol":1e-6,"rtol":1e-5,"test_evaluated":False})
        done={"status":"CLOTHING_FIT_COMPLETE","mode":mode,"seed":seed,"run_protocol_sha256":self.protocol_sha,
            "last_checkpoint":cps[5],"best_checkpoint":cps[1],"best_epoch":1,"last_epoch":5,
            "stop_reason":"EARLY_STOPPED","test_evaluated":False,"best_validation_macro_f1":1.,
            "best_validation_accuracy":1.,"confusion_matrix":saved["confusion_matrix"],"classwise":saved["classwise"],
            "best_validation_predictions":history[0]["validation_predictions"],"training_seconds":10.,"validation_seconds":5.,
            "history":self.ref(prefix+"/history.json"),"parameter_audit":self.ref(prefix+"/parameter_audit.json"),
            "initialization":self.ref(prefix+"/initialization.json"),
            "best_checkpoint_replay":self.ref(prefix+"/verification/best_replay_fixture.json")}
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
        for name in ("model_runtime_self_test.json","resume_self_test/result.json","resource_check.json"):
            self.write(name,{"passed":True,"run_protocol_sha256":self.protocol_sha,"checks":{"synthetic_check_only":True},"synthetic_fixture":True})
        generation="generation_"+"0"*12;prefix="classical_baselines/"+generation
        ids=core.saved_predictions(self.folder/"seed_65/text/epochs/epoch_001_fixture_predictions.csv")["identities"]
        truth=[0]*615+[1]*2781;baseline_results={}
        for name,probs in [("majority",[[0.,1.]]*3396),("structured_logistic",[[float(k==y) for k in (0,1)] for y in truth])]:
            target=self.folder/(prefix+"/"+name+"_predictions.csv");target.parent.mkdir(parents=True,exist_ok=True)
            core.write_predictions(target,ids,truth,probs)
            baseline_results[name]={"predictions":core.ref(self.folder,target),"metrics":core.metrics(truth,probs)}
        bundle=self.folder/(prefix+"/structured_logistic_bundle.joblib");bundle.write_bytes(b"Synthetic placeholder, no estimator")
        self.write("classical_baselines/completion.json",{"status":"CLASSICAL_BASELINES_COMPLETE",
            "run_protocol_sha256":self.protocol_sha,"test_evaluated":False,"train_records":15850,"validation_records":3396,
            "selected_generation":generation,"results":baseline_results,"model_bundle":core.ref(self.folder,bundle),
            "logistic_settings":{"C":1.,"penalty":"l2","class_weight":None,"solver":"lbfgs","max_iter":2000,
                "random_state":173,"fit_intercept":True,"tol":1e-4,"n_jobs":1},
            "logistic_converged":True,"logistic_iterations":5,"hyperparameter_search_or_retry":False,"majority_class_from_training":1})
        self.write("validation_summary.json",{"run_protocol_sha256":self.protocol_sha,**core.aggregate(results),"results":results})
        self.write("completion.json",{"status":"INDEPENDENT_TASK_TRAINING_COMPLETE","fits_completed":30,"test_evaluated":False,
            "seeds":list(core.SEEDS),"modes":list(core.MODES),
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

    def test_source_tampering_and_path_escape_are_rejected(self):
        protocol=core.read(self.folder/"run_protocol.json")
        exporter.verify_package(protocol,self.fixture.package)
        (self.fixture.package/"clothing_records.py").write_text("# changed source")
        with self.assertRaisesRegex(ValueError,"Recorded source differs"):
            exporter.verify_package(protocol,self.fixture.package)
        with self.assertRaises(ValueError):
            core.safe_file(self.folder,"../outside")
        target=self.folder/"linked.json";target.symlink_to(self.folder/"run_protocol.json")
        with self.assertRaisesRegex(ValueError,"symlink"):
            core.safe_file(self.folder,"linked.json")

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
        p=at/"verification/best_replay_fixture.json";record=core.read(p);record["maximum_probability_absolute_error"]=.01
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

    def test_thirty_fit_export_checks_150_epochs_and_excludes_models_and_orphans(self):
        self.fixture.complete()
        output=self.folder.parent/"review.zip"
        # An interrupted uncommitted prediction file must remain on the server
        # and be reported, without becoming a committed exported experiment.
        orphan=self.folder/"seed_65/text/epochs/epoch_006_interrupted_predictions.csv"
        orphan.write_text("incomplete,uncommitted\n")
        before={str(p.relative_to(self.folder)):core.sha(p) for p in self.folder.rglob("*") if p.is_file()}
        with redirect_stdout(io.StringIO()):
            exporter.export(self.folder,output,self.fixture.package)
        after={str(p.relative_to(self.folder)):core.sha(p) for p in self.folder.rglob("*") if p.is_file()}
        self.assertEqual(before,after)
        with zipfile.ZipFile(output) as archive:
            self.assertIsNone(archive.testzip())
            report=json.loads(archive.read("EXPORT_REPORT.json"))
            self.assertEqual((report["fits"],report["epochs_metrics_recomputed"]),(30,150))
            self.assertEqual(len(report["checkpoint_bytes_verified"]),90)
            self.assertFalse(any(name.endswith(".pt") for name in archive.namelist()))
            self.assertFalse(report["checkpoint_deserialization"])
            self.assertIn(orphan.relative_to(self.folder).as_posix(),report["uncommitted_records_excluded"])
            self.assertNotIn("study/"+orphan.relative_to(self.folder).as_posix(),archive.namelist())
            self.assertFalse(any(name.endswith((".joblib",".jsonl")) for name in archive.namelist()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
