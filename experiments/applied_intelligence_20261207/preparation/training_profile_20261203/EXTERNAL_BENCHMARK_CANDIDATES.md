# Independent text + tabular benchmark candidates

Checked 3 December 2026. Planning only: no datasets downloaded, models trained or manuscript claims changed.

**Recommendation:** predeclare Kickstarter as the principal external task and Fake Job Postings as a smaller second task, subject to the access, terms and leakage checks below. These are independent domains and targets, unlike another extraction of the railway incidents. Their suitability does not establish a VCF advantage. Commit the selection before running VCF and retain null or adverse results.

## 1. Kickstarter funding outcome

The [official MulTaBench card](https://huggingface.co/datasets/multabench/core-text-cls-kickstarter-funding) documents **86,502 rows**, a binary `Funding Status` target, and a **14.5 MB** table. Inputs are:

- Text: `name`, `desc`, `keywords`.
- Structured: numeric `goal`; categorical `country`, `currency`; Boolean `disable_communication`; dates `deadline`, `created_at`.

This is a suitable test of combining campaign language with funding requirements and context. That statement is a task hypothesis. The [MulTaBench v4 paper](https://arxiv.org/html/2605.10616v4), §§3 and C, supplies independent supporting evidence: its joint-signal/task-awareness screening accepts Kickstarter under all five curation learners. This supports testing complementary information, not predicting that VCF will beat concatenation or an established fusion baseline.

**Critical input-timing issue:** the official preview includes a project title ending in “(Canceled)”. This is direct evidence that some text may contain post-launch information; it does not establish its prevalence. The snapshot time and edit history are unverified. Audit status words, `disable_communication`, repeated campaign names/slugs and any post-outcome edits. Do not call this launch-time prediction without confirming feature availability. A documented retrospective benchmark remains possible. If fields are removed, predeclare the rule and label the resulting task as an adaptation rather than claiming exact published-benchmark reproduction.

## 2. Fake Job Postings

The [official card](https://huggingface.co/datasets/multabench/core-text-cls-fake-job-posting) documents **12,725 rows**, a binary `fraudulent` target, and a **9.57 MB** table. Its actual schema has **two categorical inputs** (`required_experience`, `required_education`) and **three string inputs** (`title`, `salary_range`, `description`). `salary_range` is text in this release, not a validated numeric salary field. This provides a compact test with a substantially different structured schema from railway data.

The [original EMSCAD paper](https://www.mdpi.com/1999-5903/9/1/6), §5, describes 17,880 source advertisements with 866 fraud labels assigned through Workable’s quality-assurance process. It explicitly reports duplicates, blank fields and possible annotation errors. Those original counts are **not** verified class counts for the smaller MulTaBench version.

Audit exact/near-duplicate advertisements, copied employer templates and hidden identifiers before interpreting IID performance as new-employer generalization. The released columns lack explicit employer/group IDs and posting dates, so a rigorous employer-held-out or chronological split is not currently established. The target must never enter concatenated text or fitted preprocessing.

This candidate has weaker published evidence of useful modality interaction: MulTaBench reports acceptance by three of five curation learners and lists Fake Job among exceptions whose later target-aware representation gain was not clearly separated from noise. Keep that limitation visible. Its role is a compact robustness test, not an easy opportunity to demonstrate improvement.

## Splits, versions and access

Both cards are publicly viewable, show a single stored `train` table and provide `multabench.load_split(...)` task identifiers. That table name is not evidence of a separate official holdout. The [current official protocol](https://github.com/alanarazi7/MulTaBench/blob/master/docs/protocol.md) defines **three outer folds repeated twice**, with default caps of **10,000 training and 5,000 test rows**. Models needing validation hold out 10% of training, at most 1,000 rows. It explicitly says group/time structure is **not audited** and all splits are IID. These are distinct from the paper’s five-seed curation protocol. Pin one protocol and repository/data revisions before execution.

The [dataset documentation](https://github.com/alanarazi7/MulTaBench/blob/master/docs/datasets.md) warns that typed Hugging Face tables differ from the paper’s Kaggle CSV versions and their scores are not directly comparable. The older [Shi benchmark repository](https://github.com/sxjscience/automl_multimodal_benchmark) also displays 86,052 Kickstarter training rows, conflicting with the current card’s 86,502. Use the selected release’s actual manifest, not a merged count or assumed equivalence.

**Terms remain pending.** The inspected Hugging Face cards display no dataset license. Shi’s repository declares CC BY-NC-SA 4.0 for its modified benchmark while preserving original-source terms. MulTaBench’s MIT repository license does not establish rights to third-party campaign or advertisement text. [OpenML’s Fake Job metadata](https://www.openml.org/api/v1/json/data/46655) merely says `licence: Kaggle`. Capture the chosen dataset’s source terms and permitted research use before acquisition; do not redistribute text under the railway project’s MIT license.

## Bounded execution proposal

Use the same frozen comparison policy across these tasks: text-only, structured-only, concatenation, VCF and the planned component/prior-fusion controls. Select settings on training/validation data, preserve test isolation and report the full matrix. Retain binary ROC-AUC for benchmark compatibility; add predeclared macro-F1 and minority-class precision/recall, with thresholds chosen without test labels.

The published row caps bound workload but do not predict GPU memory or time. At batch eight, 10,000 rows imply at most 1,250 optimizer batches per epoch before inner-validation removal. Profile actual token lengths and the multiple-field serialization; fix truncation/order equally across models. Existing railway throughput does not establish external-task throughput. Report any grouped or temporal sensitivity separately, with versioned manifests and revised counts. An external dataset cannot replace the missing railway mechanism controls.
