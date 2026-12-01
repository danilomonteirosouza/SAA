from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import ast
import inspect
import math
import yaml
import numpy as np
import pandas as pd

from .baselines import default_baseline_scorers
from .domains import primary_inference_domains, primary_domain_protocol
from .metrics import selective_metrics
from .statistics import minimum_attainable_one_sided_p
from .config import load_config
from .publication import source_publication_preflight
from .protocol import validate_protocol_budget


@dataclass(frozen=True)
class AuditItem:
    requirement_id: str
    description: str
    passed: bool
    evidence: str


def _source_contains(root: Path, rel: str, text: str) -> bool:
    p=root/rel
    return p.exists() and text in p.read_text(encoding="utf-8")


def _no_previous_science_imports(root: Path) -> tuple[bool,list[str]]:
    found=[]
    for source in (root/"src").rglob("*.py") if (root/"src").exists() else []:
        tree=ast.parse(source.read_text(encoding="utf-8"),filename=str(source))
        for node in ast.walk(tree):
            names=[]
            if isinstance(node,ast.ImportFrom): names=[node.module or ""]
            elif isinstance(node,ast.Import): names=[a.name for a in node.names]
            if any(n.startswith("dependable_xai") for n in names):
                found.append(str(source.relative_to(root))); break
    return not found,found


def _smoke_checks(output_root: Path) -> list[AuditItem]:
    csv=output_root/"csv"; items=[]
    required={"baseline_results.csv","certification_results.csv","shift_results.csv","subgroup_results.csv","ablation_results.csv","protocol_power.csv","published_baseline_status.csv","actionability_labels.csv"}
    missing=sorted(name for name in required if not (csv/name).exists())
    items.append(AuditItem("D001","Protocol smoke emits all scientific audit artifacts",not missing,f"missing={missing}"))
    if missing: return items
    labels=pd.read_csv(csv/"actionability_labels.csv"); cert=pd.read_csv(csv/"certification_results.csv"); abl=pd.read_csv(csv/"ablation_results.csv"); shift=pd.read_csv(csv/"shift_results.csv"); power=pd.read_csv(csv/"protocol_power.csv")
    saa=cert[cert.method=="SAA"]
    ok=True; mismatches=[]
    for key,g in saa.groupby(["dataset","model","seed","alpha","generator"]):
        lab=labels[(labels.dataset==key[0])&(labels.model==key[1])&(labels.seed==key[2])&(labels.split=="gate_cal")&(labels.generator==key[4])]
        expected=lab.instance_id.nunique(); totals=set(g.total.astype(int).tolist())
        if totals!={expected}: ok=False; mismatches.append((key,expected,sorted(totals)))
    items.append(AuditItem("D002","Every SAA certificate uses only original instances from the same generator gate-cal",ok,f"mismatches={mismatches[:3]}"))
    items.append(AuditItem("D003","Ablation table contains the SAA_full reference",bool((abl.ablation=="SAA_full").any()),"SAA_full present"))
    items.append(AuditItem("D004","Shift results refuse to transfer the ID finite-sample guarantee",set(shift.certificate_transfer.dropna())=={"not_guaranteed_under_shift"},str(set(shift.certificate_transfer.dropna()))))
    p=power.iloc[0]
    items.append(AuditItem("D005","Primary protocol has inferential resolution below 0.05",bool(p.adequate_for_0_05) and int(p.primary_blocks)>=6,f"n={p.primary_blocks}, p_min={p.minimum_attainable_one_sided_p}"))
    parse_errors=[]
    for path in sorted(csv.glob("*.csv")):
        try:
            pd.read_csv(path)
        except Exception as error:
            parse_errors.append(f"{path.name}:{type(error).__name__}")
    items.append(AuditItem("D006","All emitted CSV artifacts are parseable, including zero-row tables",not parse_errors,f"errors={parse_errors}"))
    saa_scope=saa[["confidence_scope","threshold_source"]].drop_duplicates() if not saa.empty and {"confidence_scope","threshold_source"}.issubset(saa.columns) else pd.DataFrame()
    scope_ok=(not saa_scope.empty and set(saa_scope.confidence_scope)=={"within_generator_alpha_threshold_family"} and set(saa_scope.threshold_source)=={"generator_specific_risk_cal"})
    items.append(AuditItem("D007","SAA certificates declare generator-specific risk-cal threshold source and confidence scope",scope_ok,saa_scope.to_dict("records")[:3]))
    stat_path=csv/"statistical_tests.csv"
    stat=pd.read_csv(stat_path) if stat_path.exists() and stat_path.stat().st_size else pd.DataFrame()
    confirmatory=stat[stat.analysis_role=="confirmatory"] if not stat.empty and "analysis_role" in stat else pd.DataFrame()
    items.append(AuditItem("D008","Exactly one confirmatory contrast is pre-specified in primary inference",len(confirmatory)==1,f"confirmatory_rows={len(confirmatory)}"))
    base=pd.read_csv(csv/"baseline_results.csv")
    stress=base[base.analysis_scope=="real_distribution_stress"] if "analysis_scope" in base else pd.DataFrame()
    stress_ok=stress.empty or not stress.dataset.isin(primary_inference_domains()).any()
    items.append(AuditItem("D009","Real-distribution stress rows are excluded from primary SCM inference",stress_ok,f"stress_rows={len(stress)}"))
    return items


def _positive_release_checks(output_root: Path) -> list[AuditItem]:
    csv=Path(output_root)/"csv"; items=[]
    path=csv/"baseline_results.csv"
    if not path.is_file():
        return [AuditItem("D010","Positive-release E2E emits baseline results",False,f"missing={path}")]
    frame=pd.read_csv(path)
    saa=frame[frame.method=="SAA"] if "method" in frame else pd.DataFrame()
    positive=not saa.empty and bool((saa.coverage.astype(float)>0).any()) and bool(saa.has_release_region.astype(bool).any())
    items.append(AuditItem("D010","Positive-release E2E exercises a certified SAA release region",positive,f"rows={len(saa)}, max_coverage={float(saa.coverage.max()) if not saa.empty else float('nan')}"))
    finite_cert=not saa.empty and bool(np.isfinite(saa.certified_upper_bound.astype(float)).any())
    items.append(AuditItem("D011","Positive-release E2E carries a finite certified upper risk bound",finite_cert,"finite certificate present" if finite_cert else "no finite certificate"))
    decisions=csv/"gate_decisions.csv"
    released=False
    if decisions.is_file():
        gd=pd.read_csv(decisions); rel=gd[(gd.method=="SAA") & (gd.release.astype(str).str.lower().isin(["true","1"]))] if not gd.empty else pd.DataFrame()
        released=not rel.empty
    items.append(AuditItem("D012","Positive-release E2E persists at least one released SAA decision",released,f"released={released}"))
    return items


def audit_project(root: Path, smoke_output: Path | None = None, positive_output: Path | None = None) -> dict:
    root=Path(root); items=[]
    def add(r,d,p,e): items.append(AuditItem(r,d,bool(p),str(e)))
    required_paths=[
        "src/saa_xai/oracle.py","src/saa_xai/evidence.py","src/saa_xai/risk.py","src/saa_xai/calibration.py","src/saa_xai/risk_control.py","src/saa_xai/pipeline.py","src/saa_xai/cross_generator.py","src/saa_xai/recourse/official_adapters.py","tests/test_oracle_math.py","tests/test_risk_control_math.py"
    ]
    missing=[x for x in required_paths if not (root/x).exists()]; add("R001","Core scientific modules and mathematical tests exist",not missing,f"missing={missing}")
    clean,forbidden=_no_previous_science_imports(root); add("R002","No scientific import from Dependable XAI v0.4.7",clean,forbidden)
    m=selective_metrics(np.zeros(3,bool),np.zeros(3,bool)); add("R003","Zero-release conditional NARR is undefined, not zero",math.isnan(m.non_actionable_recommendation_rate),m.non_actionable_recommendation_rate)
    names={s.name for s in default_baseline_scorers({"verification_max_states":20,"verification_points_per_feature":3,"frs_samples":3})}
    add("R004","Transparent internal adaptations of published gate concepts are implemented",{"reachable_set_verification_adapted_iclr2024","feature_responsiveness_adapted_iclr2025"}.issubset(names),sorted(names))
    add("R005","Gate certification is generator-specific",_source_contains(root,"src/saa_xai/pipeline.py","original_instance_within_generator"),"pipeline certification_unit")
    add("R006","Pooled gate-cal certificate path was removed",not _source_contains(root,"src/saa_xai/pipeline.py","X_gc = _pool"),"no pooled X_gc")
    add("R007","Ablation includes full SAA reference",_source_contains(root,"src/saa_xai/pipeline.py","SAA_full"),"SAA_full")
    add("R008","OOD/shift is integrated into the execution pipeline",_source_contains(root,"src/saa_xai/pipeline.py","shift_results.csv") and _source_contains(root,"src/saa_xai/pipeline.py","not_guaranteed_under_shift"),"shift output + guarantee disclaimer")
    add("R009","Subgroup heterogeneity is integrated into pipeline",_source_contains(root,"src/saa_xai/pipeline.py","subgroup_results.csv"),"subgroup output")
    add("R010","Cross-generator test fits risk model without held-out generator, builds the m<=6 threshold family from the held-out generator's own risk-cal scores and target-calibrates its gate",_source_contains(root,"src/saa_xai/cross_generator.py","risk_model_unseen_generator_own_riskcal_thresholds") and _source_contains(root,"src/saa_xai/cross_generator.py","threshold_points"),"explicit transfer mode (v0.4.0)")
    full=yaml.safe_load((root/"configs/full.yaml").read_text(encoding="utf-8")); exp=full["experiment"]
    primary=list(exp.get("primary_inference_domains",[])); domains=list(exp.get("domains",[]))
    add("R011","FULL has at least six distinct pre-specified primary synthetic-SCM benchmark blocks",len(primary)>=6 and len(set(primary))==len(primary) and set(primary).issubset(set(primary_inference_domains())),primary)
    add("R012","FULL contains an empirical real-distribution stress arm",any(name.endswith("_real") for name in domains),domains)
    add("R013","FULL pre-specifies distribution-shift stress levels",len(exp.get("shift_magnitudes",[]))>=1,exp.get("shift_magnitudes"))
    add("R014","Primary inferential resolution can reach p<0.05",minimum_attainable_one_sided_p(len(primary))<0.05,minimum_attainable_one_sided_p(len(primary)))
    add("R015","Primary alpha is pre-specified and belongs to risk budgets",float(exp.get("primary_alpha")) in [float(x) for x in exp.get("risk_budgets",[])],exp.get("primary_alpha"))
    add("R016","Threshold candidates are fixed from generator-specific risk-cal before gate-cal",_source_contains(root,"src/saa_xai/pipeline.py",'risk_content = split_bundles["risk_cal"][generator_name]') and _source_contains(root,"src/saa_xai/pipeline.py","fixed_threshold_grid(risk_scores"),"generator-specific risk-cal threshold grid")
    add("R017","Risk model/calibrator and gate certificate use distinct splits",_source_contains(root,"src/saa_xai/pipeline.py","assurance_train") and _source_contains(root,"src/saa_xai/pipeline.py","risk_cal") and _source_contains(root,"src/saa_xai/pipeline.py","gate_cal"),"five-way flow")
    add("R018","Finite-sample controller documents iid assumption",_source_contains(root,"src/saa_xai/risk_control.py","usual iid assumption"),"risk-control docstring")
    add("R019","Official paper adapter requires immutable provenance",_source_contains(root,"src/saa_xai/recourse/official_adapters.py","revision"),"paper/repository/revision")
    add("R020","Reference generators are not mislabeled as exact paper implementations",_source_contains(root,"src/saa_xai/recourse/published_reference.py","not") and _source_contains(root,"src/saa_xai/recourse/published_reference.py","iCARMA"),"transparent labeling")
    add("R021","Holm multiplicity correction is implemented for confirmatory comparisons",_source_contains(root,"src/saa_xai/statistics.py","holm_adjust") and _source_contains(root,"src/saa_xai/pipeline.py","p_value_holm"),"Holm")
    add("R022","Dataset/domain remains the inferential block",_source_contains(root,"src/saa_xai/statistics.py","dataset_col") and (_source_contains(root,"src/saa_xai/pipeline.py","primary_synthetic_scm") or _source_contains(root,"src/saa_xai/inference.py","primary_synthetic_scm")),"dataset block")
    add("R023","CPU/CUDA execution is described as GPU-first hybrid, not GPU-only",_source_contains(root,"src/saa_xai/pipeline.py","GPU-first hybrid"),"runtime scope")
    add("R024","Crash-safe persistence occurs before checkpoint completion",(
        _source_contains(root,"src/saa_xai/pipeline.py","flush()\n                    checkpoint_store.mark_complete")
        or (
            _source_contains(root,"src/saa_xai/pipeline.py","resume_append_transaction.json")
            and _source_contains(root,"src/saa_xai/pipeline.py","_recover_resume_append_transaction")
            and _source_contains(root,"src/saa_xai/pipeline.py","checkpoint_store.mark_complete(key")
        )
    ),"persist then checkpoint / journaled resume append")
    add("R025","Published baseline status is emitted",_source_contains(root,"src/saa_xai/pipeline.py","published_baseline_status.csv"),"baseline provenance table")
    add("R026","Candidate representation separates direct interventions from downstream state changes",_source_contains(root,"src/saa_xai/types.py","def action_delta") and _source_contains(root,"src/saa_xai/types.py","def intervention_dict"),"CandidateRecourse action/state separation")
    add("R027","Oracle labels are not constructed by importing the evidence module",not _source_contains(root,"src/saa_xai/oracle.py","from .evidence") and not _source_contains(root,"src/saa_xai/oracle.py","import evidence"),"oracle/evidence module separation")
    add("R028","Plausibility geometry is feature-scale normalized using reference-train statistics",_source_contains(root,"src/saa_xai/evidence.py","_feature_scale") and _source_contains(root,"src/saa_xai/evidence.py","(X - self._center) / self._feature_scale"),"scale-normalized neighborhood geometry")
    add("R029","Resume is bound to a scientific configuration fingerprint",_source_contains(root,"src/saa_xai/config.py","scientific_fingerprint") and _source_contains(root,"src/saa_xai/pipeline.py","configuration fingerprint differs"),"fingerprint-guarded resume")
    add("R030","Resume repairs incomplete alpha artifacts instead of trusting checkpoint presence alone",_source_contains(root,"src/saa_xai/pipeline.py","_resume_alpha_artifacts_complete") and _source_contains(root,"src/saa_xai/pipeline.py","RESUME_REPAIR"),"checkpoint/artifact consistency")
    add("R031","Causal reference generators price the explicit intervention rather than descendant state changes",_source_contains(root,"src/saa_xai/recourse/published_reference.py","intervention=intervention") and _source_contains(root,"src/saa_xai/recourse/published_reference.py","intervention=a"),"explicit causal action in search objective")
    add("R032","Subgroup output is labelled as a diagnostic stratum rather than a protected-group fairness claim",_source_contains(root,"src/saa_xai/pipeline.py","first_feature_median_diagnostic"),"diagnostic stratum label")
    add("R033","Certificate output declares confidence and threshold-selection scope",_source_contains(root,"src/saa_xai/pipeline.py","within_generator_alpha_threshold_family") and _source_contains(root,"src/saa_xai/pipeline.py","generator_specific_risk_cal"),"explicit certificate scope")
    add("R034","Fresh execution deletes only a sentinel-owned output root",_source_contains(root,"src/saa_xai/pipeline.py","prepare_fresh_output_root") and _source_contains(root,"src/saa_xai/safety.py","OUTPUT_SENTINEL"),"sentinel-owned fresh-run isolation")
    add("R035","Real-distribution structural proxy is refit from predictor-train after splitting",_source_contains(root,"src/saa_xai/pipeline.py","domain.for_reference_data(X[split.predictor_train])"),"predictor-train-only proxy fit")
    add("R036","Runtime provider can distinguish CUDA success from CPU prediction fallback",_source_contains(root,"src/saa_xai/models.py","cpu_sklearn_fallback"),"provider-level fallback provenance")
    add("R037","Exact external gate methods have a strict pinned-provenance adapter",_source_contains(root,"src/saa_xai/baselines.py","OfficialPaperGateScorerAdapter") and _source_contains(root,"src/saa_xai/config.py","official_gate_plugins"),"official gate plugin contract")
    add("R038","Release-all threshold is finite and score-range agnostic",_source_contains(root,"src/saa_xai/risk_control.py","np.finfo(float).max"),"max finite boundary")
    add("R039","Risk controller rejects non-finite scores and thresholds",_source_contains(root,"src/saa_xai/risk_control.py","scores and thresholds must be finite"),"finite input contract")
    add("R040","Explicit CPU backend does not require Torch initialization",_source_contains(root,"src/saa_xai/runtime.py","CPU_EXPLICIT_NO_TORCH") or _source_contains(root,"src/saa_xai/runtime.py","requested == \"cpu\""),"CPU fast path")
    add("R041","Heavy end-to-end tests are marked for isolated execution",_source_contains(root,"pyproject.toml","not integration") and _source_contains(root,"tests/test_pipeline_demo.py","pytest.mark.integration") and _source_contains(root,"tests/test_full_smoke_contract.py","pytest.mark.integration"),"isolated integration tests")
    add("R042","Published-method integration is locked by explicit publication requirements and immutable dependency metadata",(root/"docs/OFFICIAL_BASELINE_INTEGRATION.md").exists() and (root/"configs/publication_requirements.yaml").exists() and (root/"configs/publication_dependency_lock.yaml").exists(),"strict publication integration requirements/lock")
    add("R043","Real-distribution arm is explicitly stress-only",_source_contains(root,"src/saa_xai/domains.py","real_distribution_stress") and _source_contains(root,"docs/MATHEMATICAL_SPECIFICATION.md","stress"),"stress-only semantics")
    # Definitive publication-readiness blockers.  These checks validate meaning,
    # not just file presence, and deliberately do not require the external
    # ReachML wheel to be installed during source-archive construction.
    try:
        full_cfg=load_config(root/"configs/full.yaml")
        pub=source_publication_preflight(full_cfg)
        pub_ok=pub.get("status")=="SOURCE_PUBLICATION_READY"
        pub_evidence=pub
    except Exception as error:
        pub_ok=False; pub_evidence=f"{type(error).__name__}: {error}"
    add("R044","FULL passes the source publication contract preflight",pub_ok,pub_evidence)
    gate_methods=set(map(str,exp.get("baseline_methods",[])))
    add("R045","FULL requires the authors' pinned ReachML responsiveness baseline",str(exp.get("primary_comparator"))=="reachml_responsiveness_official" and "reachml_responsiveness_official" in gate_methods,"primary comparator + configured official package")
    gens=set(map(str,exp.get("generators",[])))
    icarma_source=(root/"src/saa_xai/recourse/published_reference.py").read_text(encoding="utf-8")
    icarma_ok="icarma_objective_reproduction_2026" in gens and "paper_objective_reproduction_not_official_code" in icarma_source and "official iCARMA" not in str(exp.get("official_generator_plugins",[]))
    add("R046","iCARMA-2026 is represented only as an explicitly labelled paper-objective reproduction when no official code is available",icarma_ok,"no false official-iCARMA claim")
    try:
        cost=validate_protocol_budget(exp); budget_ok=True; budget_evidence=cost.as_dict()
    except Exception as error:
        budget_ok=False; budget_evidence=f"{type(error).__name__}: {error}"
    add("R047","FULL has a bounded pre-run compute budget and remains within it",budget_ok,budget_evidence)
    protocols=primary_domain_protocol(); kinds={v["target_kind"] for v in protocols.values()}
    add("R048","Primary SCM suite contains pre-locked nonlinear target diversity",len(protocols)>=6 and len(kinds)>=5 and kinds!={"linear"},sorted(kinds))
    add("R049","Oracle and robustness evaluation expose vectorized SCM batch paths",_source_contains(root,"src/saa_xai/scm.py","counterfactual_batch") and _source_contains(root,"src/saa_xai/oracle.py","counterfactual_batch") and _source_contains(root,"src/saa_xai/evidence.py","counterfactual_batch"),"batch SCM execution")
    add("R050","Output deletion is guarded by an ownership sentinel and protected-path checks",_source_contains(root,"src/saa_xai/safety.py","Refusing to delete existing directory") and _source_contains(root,"src/saa_xai/safety.py","ancestor of protected path"),"safe output deletion")
    build_text=(root/"scripts/build_release.py").read_text(encoding="utf-8") if (root/"scripts/build_release.py").exists() else ""
    cleanable_line = next((line for line in build_text.splitlines() if line.startswith("CLEANABLE_DIRS=")), "")
    archive_exclude_line = next((line for line in build_text.splitlines() if line.startswith("ARCHIVE_EXCLUDE_DIRS=")), "")
    git_cleanup_safe = "'.git'" in archive_exclude_line and "'.git'" not in cleanable_line
    add("R051","Release cleanup excludes .git from the archive without deleting repository metadata",git_cleanup_safe,{"archive_exclude":archive_exclude_line,"cleanable":cleanable_line})
    pipeline_text=(root/"src/saa_xai/pipeline.py").read_text(encoding="utf-8")
    pos_pre=pipeline_text.find("assert_publication_runtime_ready(config)"); pos_output=pipeline_text.find("output_root = prepare_fresh_output_root")
    add("R052","Publication runtime/dependency and budget preflight occurs before output deletion",pos_pre>=0 and pos_output>=0 and pos_pre<pos_output,"runtime preflight precedes output preparation")
    pos_shift=pipeline_text.find("shifted_bundles: dict"); pos_alpha=pipeline_text.find("for alpha in alphas:")
    add("R053","Alpha-independent shift candidates, baseline scores, and ablation models are cached before the alpha loop",pos_shift>=0 and pos_alpha>=0 and pos_shift<pos_alpha and "baseline_score_cache" in pipeline_text and "ablation_models" in pipeline_text,"no candidate/rescore/refit multiplication by alpha")
    validate_text=(root/"scripts/validate_release.py").read_text(encoding="utf-8") if (root/"scripts/validate_release.py").exists() else ""
    postzip_same_validator=("post_extraction_definitive_validator" in build_text and "scripts/validate_release.py" in build_text and "dynamic_semantic_audit" in validate_text and "positive_release_hard_blocker" in validate_text)
    add("R054","Post-extraction release validation reruns the same definitive validator including dynamic smoke and positive-release audit",postzip_same_validator,"same definitive validator after extraction")
    add("R055","A dedicated positive-release smoke configuration is part of the release contract",(root/"configs/positive_release_smoke.yaml").is_file(),"configs/positive_release_smoke.yaml")
    version_ok='version = "0.4.0"' in (root/"pyproject.toml").read_text(encoding="utf-8") and '__version__ = "0.4.0"' in (root/"src/saa_xai/__init__.py").read_text(encoding="utf-8")
    add("R056","Package metadata uses one release version",version_ok,"v0.4.0")

    add("R057","Publication FULL uses exactly 30 unique seeds",list(exp.get("seeds",[]))==list(range(1,31)),exp.get("seeds"))
    validate_text=(root/"scripts/validate_release.py").read_text(encoding="utf-8") if (root/"scripts/validate_release.py").exists() else ""
    validate_cleanup_line = next((line for line in validate_text.splitlines() if "for name in [" in line and "release-check-logs" in line), "")
    results_cleanup_safe = "'results'" not in validate_cleanup_line and "'results'" not in cleanable_line
    add("R058","Release validators never delete scientific results directories",results_cleanup_safe,{"validator_cleanup":validate_cleanup_line,"builder_cleanable":cleanable_line})
    reachml_text=(root/"src/saa_xai/baselines.py").read_text(encoding="utf-8")
    reachml_bounds_ok=("constraint.lower - np.max(X[:, j])" in reachml_text and "constraint.upper - np.min(X[:, j])" in reachml_text)
    add("R059","ReachML signed step bounds cover the configured absolute action interval from every fitted factual value",reachml_bounds_ok,"lower-max / upper-min worst-case displacement")
    try:
        code_ocean_cfg=load_config(root/"configs/code_ocean.yaml")
        co_ok=(code_ocean_cfg.output_root.as_posix()=="/results/saa_full" and code_ocean_cfg.scientific_fingerprint==full_cfg.scientific_fingerprint and (root/"code_ocean/run.sh").is_file())
        co_evidence={"output_root":code_ocean_cfg.output_root.as_posix(),"scientific_fingerprint_equal":code_ocean_cfg.scientific_fingerprint==full_cfg.scientific_fingerprint}
    except Exception as error:
        co_ok=False; co_evidence=f"{type(error).__name__}: {error}"
    add("R060","Code Ocean profile preserves the locked science and writes generated artifacts under /results",co_ok,co_evidence)
    add("R061","FULL run generates figures and tables automatically from quantitative CSVs",_source_contains(root,"src/saa_xai/pipeline.py","generated_reports = generate_reports(output_root)"),"automatic report generation at run completion")
    add("R062","CLI supports output-root override without changing the scientific configuration",_source_contains(root,"src/saa_xai/cli.py","--output-root") and _source_contains(root,"src/saa_xai/cli.py","raw.setdefault(\"output\", {})[\"root\"]"),"run --output-root")
    try:
        demo_cfg=load_config(root/"configs/demo.yaml")
        de=demo_cfg.experiment
        demo_min=(demo_cfg.profile=="demo" and str(demo_cfg.compute.get("backend"))=="cpu" and len(de.get("domains",[]))==1 and len(de.get("models",[]))==1 and len(de.get("seeds",[]))==1 and len(de.get("generators",[]))==1 and len(de.get("baseline_methods",[]))==1 and not bool(de.get("cross_generator",True)) and list(de.get("shift_magnitudes",[]))==[] and int(de.get("max_recourse_instances_per_split",999))<=5 and int(de.get("oracle_samples",999))<=12 and int(de.get("robustness_samples",999))<=4)
        demo_evidence={"domains":de.get("domains"),"models":de.get("models"),"seeds":de.get("seeds"),"generators":de.get("generators"),"baselines":de.get("baseline_methods"),"max_instances":de.get("max_recourse_instances_per_split"),"oracle_samples":de.get("oracle_samples"),"robustness_samples":de.get("robustness_samples")}
    except Exception as error:
        demo_min=False; demo_evidence=f"{type(error).__name__}: {error}"
    add("R063","DEMO is the minimum end-to-end hardware profile and disables optional expensive analyses",demo_min,demo_evidence)
    try:
        co_demo=load_config(root/"configs/code_ocean_demo.yaml")
        co_demo_ok=(co_demo.output_root.as_posix()=="/results/saa_demo" and co_demo.scientific_fingerprint==demo_cfg.scientific_fingerprint and (root/"code_ocean/run_demo.sh").is_file() and (root/"code_ocean/run_full.sh").is_file())
        co_demo_evidence={"output_root":co_demo.output_root.as_posix(),"scientific_fingerprint_equal":co_demo.scientific_fingerprint==demo_cfg.scientific_fingerprint}
    except Exception as error:
        co_demo_ok=False; co_demo_evidence=f"{type(error).__name__}: {error}"
    add("R064","Code Ocean has a safe minimal DEMO default and a separate explicit 30-seed FULL runner",co_demo_ok,co_demo_evidence)
    requirements_files=sorted(p.name for p in root.glob("requirements*.txt"))
    req_text=(root/"requirements.txt").read_text(encoding="utf-8") if (root/"requirements.txt").is_file() else ""
    required_req_tokens=["numpy>=1.26","pandas>=2.0","scikit-learn>=1.4","scipy>=1.11","matplotlib>=3.8","PyYAML>=6.0","joblib>=1.3","pytest>=8.0","pytest-cov>=5.0","torch>=2.2","reachml==0.2.0a1","setuptools>=68.0","wheel>=0.43","build>=1.2"]
    readme_text=(root/"README.md").read_text(encoding="utf-8") if (root/"README.md").is_file() else ""
    single_req_ok=(requirements_files==["requirements.txt"] and all(token in req_text for token in required_req_tokens) and "requirements-publication.txt" not in readme_text)
    add("R065","One root requirements.txt is the single dependency source for DEMO, FULL, tests, build, and Code Ocean",single_req_ok,{"requirements_files":requirements_files,"required_tokens_present":all(token in req_text for token in required_req_tokens),"legacy_reference_absent":"requirements-publication.txt" not in readme_text})
    cli_text=(root/"src/saa_xai/cli.py").read_text(encoding="utf-8")
    cuda_cli_ok=("--backend" in cli_text and "choices=(\"auto\", \"cpu\", \"cuda\")" in cli_text and "args.backend == \"cuda\" and args.allow_cpu_fallback is None" in cli_text and 'raw.setdefault("compute", {})["allow_cpu_fallback"] = False' in cli_text)
    add("R066","CLI run exposes an explicit CUDA/CPU backend override and forced CUDA disables silent CPU fallback by default",cuda_cli_ok,"run --backend cuda => allow_cpu_fallback=False unless explicitly re-enabled")
    logging_text=(root/"src/saa_xai/logging_utils.py").read_text(encoding="utf-8")
    stage_tokens=["PREFLIGHT","BLOCK_START","DATA","SPLIT","MODEL_FIT","GENERATORS_FIT","BASELINES_FIT","CANDIDATES","ASSURANCE_FIT","ALPHA_START","ALPHA_DONE","FALLBACK","BLOCK_DONE","STATISTICS","REPORT_DONE","DONE","ERROR"]
    pipeline_stages=[token for token in stage_tokens if token != "ERROR"]
    logging_ok=("execution.log" in logging_text and "events.jsonl" in logging_text and all(token in pipeline_text for token in pipeline_stages) and 'extra={"stage": "ERROR"}' in cli_text)
    add("R067","Execution persists human-readable and structured stage audit logs across the full experiment lifecycle",logging_ok,{"log_files":["execution.log","events.jsonl"],"stages":stage_tokens})
    publication_text=(root/"src/saa_xai/publication.py").read_text(encoding="utf-8")
    runtime_text=(root/"src/saa_xai/runtime.py").read_text(encoding="utf-8")
    resolver_text=runtime_text[runtime_text.find("def resolve_compute_runtime"): ]
    cuda_sharing_ok=(
        'for key in ("backend", "allow_cpu_fallback")' in publication_text
        and 'compute.backend and compute.allow_cpu_fallback may differ' in publication_text
        and 'torch.cuda.is_available()' in resolver_text
        and 'mem_get_info' not in resolver_text
        and 'nvidia-smi' not in resolver_text
        and 'utilization' not in resolver_text.lower()
    )
    add("R068","Forced CUDA is an operational publication override and does not require exclusive GPU ownership, idle utilization, or a free-VRAM threshold",cuda_sharing_ok,"CUDA selection checks device capability only; shared-GPU occupancy is not a pre-run blocker")
    if smoke_output is not None: items.extend(_smoke_checks(Path(smoke_output)))
    if positive_output is not None: items.extend(_positive_release_checks(Path(positive_output)))
    passed=sum(i.passed for i in items); total=len(items); status="PASS" if passed==total else "FAIL"
    return {"status":status,"passed":passed,"total":total,"completion_percent":100.0*passed/total,"requirements":[asdict(i) for i in items],"scientific_provenance_clean":clean,"forbidden_previous_project_imports":forbidden}
