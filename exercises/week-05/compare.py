"""Week 5's training protocol: twelve arms, one optimizer-step measurement, one record, three plots.

Every arm is the base config (`configs/week-05.yaml`) with a few fields changed, or the hot
config (`configs/week-05-hot.yaml`) with one. You train four short arms:

- `decay-60`: a decay leg resumed from the staff baseline's checkpoint at 60%.
- `precision-probe`: fp32 throughput for 100 steps.
- `hot-noqk`, `hot-qk`: a hot learning rate, without and with qk-norm.

Staff trained the long arms and provide them as data in `assets/week-05/staff-runs/`:

- `baseline`: a stable WSD run at the Chinchilla budget, checkpointed at 60%.
- `decay-100`: a decay leg branched off its final checkpoint.
- `muon`: the baseline with Muon.
- `cosine`: the one cosine run whose budget matches decay-60's lineage.
- `baseline-seed-43`, `baseline-seed-44`, `muon-seed-43`, `muon-seed-44`: the same two runs
  from two more seeds, for the run-to-run spread.

Before training, the job also times one AdamW step, one Muon step and Newton–Schulz alone on
the model's real gradients. On the cluster it is one GPU job. It writes the record once your
thresholds and conclusions are filled in, and `--collect` rebuilds the record from the trained
arms without training:

    python exercises/week-05/compare.py --config configs/week-05.yaml
    python exercises/week-05/compare.py --config configs/week-05.yaml --collect

The GPU job checks every staff arm's config fingerprint and the checkpoint's digest first, so a
mismatch fails in seconds. `--all-arms` trains every arm, the staff ones too, into `--runs-dir`:
that is the CPU debug protocol, with `configs/week-05-debug.yaml` and
`configs/week-05-hot-debug.yaml`. `--collect` trains nothing and needs no GPU.

`harness.py` trains each arm and writes the record, and the arm table, the record assembly,
the plots and the command line below are course code. Yours are `analytic_optimizer_state_bytes`,
`newton_schulz_flops`, `optimizer_step_profile`, `first_crossing`, the two thresholds and the
four written conclusions.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")  # write PNGs on a headless compute node
import torch
import torch.nn.functional as F

# Run as a script, this directory is on sys.path. Loaded by path from a test, it is not.
sys.path.append(str(Path(__file__).resolve().parent))
import harness  # noqa: E402
from llm_engineering.data.dataset import shift_window
from llm_engineering.model.transformer import Transformer
from llm_engineering.training.optimizers import build_optimizer, newton_schulz
from llm_engineering.utils.config import ExperimentConfig, config_fingerprint, load_config, save_config
from llm_engineering.utils.plotting import plot_arm_comparison, plot_run_dashboard, plot_stability

RECORD_NAME = "experiment.json"
PLOT_NAMES = {"dashboard": "dashboard.png", "comparison": "comparison.png", "stability": "stability.png"}
SCHEMA_PATH = Path(__file__).with_name("experiment-record.schema.json")
OPTIMIZER_STEP = "optimizer-step.json"
# The staff arms' summaries ship with the starter. The baseline checkpoint decay-60 resumes
# from is too large for the repository, so it lives on UC3's course workspace.
STAFF_RUNS = Path("assets/week-05/staff-runs")
STAFF_CHECKPOINT = Path("/pfs/work9/workspace/scratch/tu_iiojo01-lme-course/week-05/baseline/checkpoint-step-9240.pt")
SEEDS = (43, 44)    # the seeds staff added to the base config's 42
ARM_NAMES = ("baseline", "decay-60", "decay-100", "precision-probe", "muon", "cosine",
             "hot-noqk", "hot-qk",
             *(f"{family}-seed-{seed}" for family in ("baseline", "muon") for seed in SEEDS))
PAIR_ARMS = ("decay-60", "precision-probe", "hot-noqk", "hot-qk")
HOT_ARMS = ("hot-noqk", "hot-qk")
COMPARED_ARMS = ("baseline", "decay-60", "decay-100", "muon", "cosine")
CURVE_KEYS = ("step", "tokens", "elapsed_s", "loss", "lr", "grad_norm", "spike_score", "max_attn_logit")
# Every decay leg is this fraction of the stable prefix it resumes from.
DECAY_FRACTION = 0.1
PRECISION_PROBE_STEPS = 100
# Muon's own three: Jordan (2024) for the momentum and the step count, Liu et al. (2025) for the scale.
MUON_MOMENTUM = 0.95
MUON_NS_STEPS = 5
MUON_UPDATE_RMS_SCALE = 0.2
# The optimizer-step measurement: untimed calls first, then the median of the timed ones.
TIMING_WARMUP = 3
TIMING_REPEATS = 10

# The record is written only once these six are filled in.
PLACEHOLDERS = ("GRAD_NORM_THRESHOLD", "MAX_ATTN_LOGIT_THRESHOLD", "OPTIMIZER_COMPARISON",
                "SCHEDULE_COMPARISON", "PRECISION_COMPARISON", "STABILITY_DIAGNOSIS")

# Where this pair reads a lead signal as having crossed: a diagnosis, not a gate.
# Calibrated on the hot runs: with qk-norm, the grad norm peaks near 1.1 (in warmup) and the
# max attention logit near 17. Without it, the logit crosses 50 about a hundred steps before the
# loss stalls, while the grad norm crosses 2 only after the stall.
GRAD_NORM_THRESHOLD = 2.0
MAX_ATTN_LOGIT_THRESHOLD = 50.0
OPTIMIZER_COMPARISON = (
    "Over three seeds at the same stable-phase schedule and budget, Muon ended at a mean final "
    "loss of 2.356 (sample standard deviation 0.087) against AdamW's 2.433 (0.081), 0.077 lower. "
    "Unpaired, that gap is about one standard deviation of either rule, so three seeds alone "
    "would not separate it from noise; but the spread is shared, because at each seed Muon is "
    "lower by 0.070 to 0.081, so the seed moves both rules together and every seed puts Muon "
    "ahead. "
    "Muon keeps 117.5 MB of optimizer state against 201.4 MB (42% less) and trains 16% slower "
    "(306k against 363k tokens/s, seed means). "
    "That slowdown is Newton-Schulz: the throughputs put the per-step gap at 17.0 ms, Muon's "
    "optimizer step takes 19.6 ms against AdamW's 2.9 ms, and Newton-Schulz alone takes 17.3 ms "
    "of it, at 16.1 TFLOP/s in fp32, so it accounts for the whole gap. "
    "Three seeds at one scale with untuned settings show Muon ahead here, not by how much at "
    "larger scale, where careful tuning tends to shrink such gains."
)
SCHEDULE_COMPARISON = (
    "At the same 10,164 steps and the same data, WSD's decay-60 leg, resumed from the stable "
    "baseline at step 9,240, reached 2.405 against cosine's 2.490, and the 1,540-step decay-100 "
    "leg took the stable baseline from 2.526 to 2.280. "
    "WSD bought both horizons, 10,164 and 16,940 steps, with one stable run and two short legs, "
    "1.16 times the 15,400-step stable run; cosine decays over its whole length, so the same two "
    "horizons cost two full runs, 1.76 times."
)
PRECISION_COMPARISON = (
    "fp32 trained at 145.0k tokens/s; bf16 trained the same baseline config at 363.6k, 2.51 "
    "times as fast, and this pair's own bf16 hot-qk run at 372.4k. "
    "The optimizer step does not explain the gap: AdamW's step takes 2.9 ms of a 90 ms bf16 "
    "training step, so nearly all of the difference is in the forward and backward passes. "
    "qk-norm's unfused per-head norms cost throughput of their own in eager mode: hot-qk ran at "
    "372.4k against hot-noqk's 507.9k tokens/s. "
    "At fp32 the 15,400-step baseline would take about 58 minutes instead of 23."
)
STABILITY_DIAGNOSIS = (
    "Without qk-norm the hot run failed to train rather than diverged: its loss stopped falling "
    "near 5.9 from about step 150, drifted up, and ended at 6.05 against 3.09 with qk-norm, and "
    "no logged loss was non-finite. "
    "Of the three signals, the largest attention logit crossed 50 first, at step 30, about 120 "
    "steps before the stall, and peaked near 10,400 against 17.0 with qk-norm; the gradient norm "
    "crossed 2.0 second, at step 270, after the stall; the spike score never reached 6 sigma "
    "(peak 3.0), because a stall is not a spike. "
    "With qk-norm the logit stayed bounded and the loss kept falling at the same learning rate, "
    "with no signal crossing. "
    "The thresholds separate the two runs with room on both sides: with qk-norm the gradient "
    "norm peaked at 1.08 and the logit at 17.0, against 65.8 and 10,443 without."
)


def _arm(source: ExperimentConfig, name: str, **sections) -> ExperimentConfig:
    """`source` renamed `name`, with the given fields changed, writing no mid-run checkpoint."""
    config = deepcopy(source)
    config.run_name = name
    config.training.checkpoint_interval = None
    for section, changes in sections.items():
        for field_name, value in changes.items():
            setattr(getattr(config, section), field_name, value)
    return config


def _decay_leg(base: ExperimentConfig, name: str, start: int) -> ExperimentConfig:
    """A decay branch off step `start`: a tenth of the prefix, decaying from `start` to the floor."""
    end = start + round(DECAY_FRACTION * start)
    return _arm(base, name, training={"max_steps": end}, schedule={"decay_start_frac": start / end})


def arm_table(base: ExperimentConfig, hot: ExperimentConfig) -> list[dict]:
    """Every arm in running order, as `{"name", "config", "resume", "trained_by"}`.

    `resume` is `(arm, step)` for a decay leg, the checkpoint it branches from, and None otherwise.
    `trained_by` is "pair" for the four arms you train and "staff" for the ones provided as data.
    """
    branch, horizon = base.training.checkpoint_interval, base.training.max_steps
    baseline = deepcopy(base)
    baseline.run_name = "baseline"
    decay_60 = _decay_leg(base, "decay-60", branch)
    muon = _arm(base, "muon", optimizer={"name": "muon", "momentum": MUON_MOMENTUM,
                                         "ns_steps": MUON_NS_STEPS,
                                         "update_rms_scale": MUON_UPDATE_RMS_SCALE})
    arms = [
        ("baseline", baseline, None),
        ("decay-60", decay_60, ("baseline", branch)),
        ("decay-100", _decay_leg(base, "decay-100", horizon), ("baseline", horizon)),
        ("precision-probe", _arm(base, "precision-probe",
                                 training={"precision": "fp32", "max_steps": PRECISION_PROBE_STEPS,
                                           "log_interval": PRECISION_PROBE_STEPS // 10},
                                 schedule={"warmup_steps": 0}), None),
        ("muon", muon, None),
        ("cosine", _arm(base, "cosine", training={"max_steps": decay_60.training.max_steps},
                        schedule={"schedule": "cosine", "decay_start_frac": None,
                                  "min_lr_frac": None}), None),
        ("hot-noqk", _arm(hot, "hot-noqk", model={"qk_norm": False}), None),
        ("hot-qk", _arm(hot, "hot-qk", model={"qk_norm": True}), None),
        *((f"baseline-seed-{seed}", _arm(base, f"baseline-seed-{seed}", rng={"seed": seed}), None)
          for seed in SEEDS),
        *((f"muon-seed-{seed}", _arm(muon, f"muon-seed-{seed}", rng={"seed": seed}), None)
          for seed in SEEDS),
    ]
    return [{"name": name, "config": config, "resume": resume,
             "trained_by": "pair" if name in PAIR_ARMS else "staff"}
            for name, config, resume in arms]


def _meta_model(config: ExperimentConfig) -> Transformer:
    with torch.device("meta"):   # shapes only, no memory is allocated
        return Transformer(config.model)


def parameter_bytes(config: ExperimentConfig) -> int:
    """fp32 bytes of the model's parameters: the first row of the Week 2 memory table."""
    return 4 * sum(parameter.numel() for parameter in _meta_model(config).parameters())


def analytic_optimizer_state_bytes(config: ExperimentConfig) -> int:
    """fp32 optimizer state this arm's rule keeps.

    AdamW keeps two moments per parameter. Muon keeps one momentum buffer per hidden-matrix
    parameter, and AdamW's two for the rest.
    """
    optimizer = build_optimizer(_meta_model(config), config.optimizer)
    return sum(
        (1 if group.get("use_muon") else 2) * 4 * sum(p.numel() for p in group["params"])
        for group in optimizer.param_groups
    )


def newton_schulz_flops(shape, steps: int) -> int:
    """Matmul FLOPs of `steps` Newton–Schulz iterations on one matrix of `shape`.

    The count is that of the course's `newton_schulz`, which works on the wide orientation
    (`m <= n`). The elementwise work is not counted.
    """
    m, n = sorted(shape)
    return steps * (4 * m * m * n + 2 * m ** 3)


def optimizer_step_profile(adamw: ExperimentConfig, muon: ExperimentConfig, device) -> dict:
    """Seconds of one AdamW step and one Muon step on the model's real gradients, and of
    Newton–Schulz alone over Muon's hidden matrices, with the FLOPs that Newton–Schulz does."""
    device = torch.device(device)
    torch.manual_seed(adamw.rng.seed)
    model = Transformer(adamw.model).to(device)
    raw = torch.randint(adamw.model.vocab_size,
                        (adamw.training.microbatch_size_per_rank, adamw.data.sequence_length + 1),
                        device=device)
    inputs, labels = shift_window(raw)
    F.cross_entropy(model(inputs).flatten(0, 1), labels.flatten()).backward()
    adamw_optimizer = build_optimizer(model, adamw.optimizer)
    muon_optimizer = build_optimizer(model, muon.optimizer)
    profile = {
        "adamw_step_s": harness.time_call(adamw_optimizer.step, TIMING_WARMUP, TIMING_REPEATS, device),
        "muon_step_s": harness.time_call(muon_optimizer.step, TIMING_WARMUP, TIMING_REPEATS, device),
    }
    steps = muon.optimizer.ns_steps
    hidden = [p.grad for group in muon_optimizer.param_groups if group.get("use_muon") for p in group["params"]]
    profile["newton_schulz_s"] = harness.time_call(
        lambda: [newton_schulz(grad, steps) for grad in hidden], TIMING_WARMUP, TIMING_REPEATS, device)
    profile["newton_schulz_flops"] = sum(newton_schulz_flops(grad.shape, steps) for grad in hidden)
    return profile


def first_crossing(records: list[dict], spike_sigma: float) -> dict:
    """The first logged step at which each lead signal crossed its threshold, or None."""
    def first(key: str, threshold: float):
        for record in records:
            value = record[key]
            if value is not None and not value < threshold:   # a non-finite value has crossed
                return record["step"]
        return None

    return {
        "grad_norm": first("grad_norm", GRAD_NORM_THRESHOLD),
        "max_attn_logit": first("max_attn_logit", MAX_ATTN_LOGIT_THRESHOLD),
        "spike_score": first("spike_score", spike_sigma),
    }


def diagnostics(records: list[dict]) -> dict:
    """Each lead signal's finite peak, and how many steps were skipped or had a non-finite loss."""
    def peak(key: str):
        values = [r[key] for r in records if r[key] is not None and math.isfinite(r[key])]
        return max(values) if values else None

    return {
        "max_grad_norm": peak("grad_norm"),
        "max_attn_logit": peak("max_attn_logit"),
        "max_spike_score": peak("spike_score"),
        "skipped_steps": sum(record["skipped"] for record in records),
        "non_finite_loss_steps": sum(not math.isfinite(record["loss"]) for record in records),
    }


def _check_fingerprint(arm: dict, summary: dict) -> None:
    expected = config_fingerprint(arm["config"])
    if summary["config_fingerprint"] != expected:
        raise ValueError(
            f"arm {arm['name']!r} was trained from a different config "
            f"({summary['config_fingerprint'][:12]}, expected {expected[:12]}): the arm table "
            f"and the run data disagree. The staff runs need configs/week-05.yaml and "
            f"configs/week-05-hot.yaml unchanged. With other configs, such as the debug ones, "
            f"add --all-arms to train every arm yourself."
        )


def arm_result(arm: dict, summary: dict) -> dict:
    """One arm's entry in the record, from the summary the harness wrote when it trained."""
    _check_fingerprint(arm, summary)
    config = arm["config"]
    completed = [record for record in summary["records"] if not record["skipped"]]
    wall_clock_s, tokens_per_s = harness.throughput(completed)
    curves = {key: [record[key] for record in completed] for key in CURVE_KEYS}
    curves["tokens"] = [tokens + summary["token_offset"] for tokens in curves["tokens"]]
    parent = arm["resume"]
    return {
        "name": arm["name"],
        "trained_by": arm["trained_by"],
        "config_fingerprint": summary["config_fingerprint"],
        "environment": summary["environment"],
        "resume": None if parent is None else {"arm": parent[0], "step": parent[1]},
        "final_loss": completed[-1]["loss"],
        "wall_clock_s": wall_clock_s,
        "tokens_per_s": tokens_per_s,
        "steps": completed[-1]["step"],
        "tokens": curves["tokens"][-1],
        "optimizer_state_bytes": {
            "analytic": analytic_optimizer_state_bytes(config),
            "measured": summary["optimizer_state_bytes"],
        },
        "diagnostics": diagnostics(summary["records"]),
        "first_crossing": (
            first_crossing(completed, config.training.spike_sigma) if arm["name"] in HOT_ARMS else None
        ),
        "curves": curves,
    }


def write_up() -> dict:
    """The four written conclusions, each drawn from this pair's own numbers."""
    return {
        "optimizer_comparison": OPTIMIZER_COMPARISON,
        "schedule_comparison": SCHEDULE_COMPARISON,
        "precision_comparison": PRECISION_COMPARISON,
        "stability_diagnosis": STABILITY_DIAGNOSIS,
    }


def _unfilled() -> list[str]:
    return [name for name in PLACEHOLDERS if globals()[name] is None]


def _resume(arm, base, runs_dir, staff_dir, checkpoint, all_arms):
    """The checkpoint a decay leg resumes from, and the digest its parent's summary recorded."""
    parent, step = arm["resume"]
    if all_arms:
        name = "checkpoint.pt" if step == base.training.max_steps else f"checkpoint-step-{step}.pt"
        path = Path(runs_dir) / parent / name
    else:
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} does not exist: {arm['name']} resumes from the staff baseline's step-{step} "
                f"checkpoint, which lives on UC3 at {STAFF_CHECKPOINT}. Off UC3, run the debug configs "
                f"(configs/week-05-debug.yaml, configs/week-05-hot-debug.yaml) with --all-arms."
            )
    return path, harness.load_arm(staff_dir, parent)["checkpoints"][str(step)]


def run_protocol(base, hot, device, runs_dir, provided_dir, checkpoint, all_arms=False,
                 collect=False) -> dict | None:
    """Run one mode and return the record, or None while a conclusion is unfilled.

    The default mode is the GPU job: it trains the pair's arms and reads the staff ones from
    `provided_dir`. `all_arms` trains every arm into `runs_dir`, the staff ones too. `collect`
    trains nothing and assembles the record from what one of the other two left in `runs_dir`:
    it reads the staff arms from `provided_dir` in the default mode, and from `runs_dir` with
    `all_arms`.
    """
    runs_dir = Path(runs_dir)
    table = arm_table(base, hot)
    staff_dir = runs_dir if all_arms else Path(provided_dir)
    trained = {arm["name"] for arm in table} if all_arms else set(PAIR_ARMS)
    by_name = {arm["name"]: arm for arm in table}
    if collect:
        if not (runs_dir / OPTIMIZER_STEP).is_file():
            raise FileNotFoundError(
                f"{runs_dir / OPTIMIZER_STEP} does not exist: run the same command without --collect "
                f"first. It measures the optimizer step and writes that file into --runs-dir."
            )
        if _unfilled():
            raise ValueError(f"fill in {', '.join(_unfilled())} in compare.py before collecting the record")
    else:
        if not all_arms:
            for arm in table:                 # fail in seconds, not after the hot arms
                if arm["name"] not in trained:
                    summary = staff_dir / arm["name"] / harness.ARM_SUMMARY
                    if not summary.is_file():
                        raise FileNotFoundError(
                            f"{summary} does not exist: the staff run data for arm {arm['name']!r} "
                            f"is missing from --provided-dir ({staff_dir}). The starter ships it in "
                            f"{STAFF_RUNS}: run from the repository root, or point --provided-dir "
                            f"at it. With other configs, such as the debug ones, add --all-arms."
                        )
                    _check_fingerprint(arm, harness.load_arm(staff_dir, arm["name"]))
            # A missing or wrong checkpoint fails here, before the measurement and any training.
            harness.check_checkpoint(*_resume(by_name["decay-60"], base, runs_dir, staff_dir,
                                              checkpoint, all_arms), "decay-60")
        profile = optimizer_step_profile(by_name["baseline"]["config"], by_name["muon"]["config"], device)
        profile["environment"] = harness.environment(device)
        runs_dir.mkdir(parents=True, exist_ok=True)
        (runs_dir / OPTIMIZER_STEP).write_text(json.dumps(profile, sort_keys=True) + "\n", encoding="utf-8")
        order = table if all_arms else sorted(table, key=lambda arm: arm["name"] != "decay-60")
        for arm in order:
            if arm["name"] not in trained:
                continue
            resume = sha = None
            if arm["resume"] is not None:
                resume, sha = _resume(arm, base, runs_dir, staff_dir, checkpoint, all_arms)
            harness.train_arm(arm["name"], arm["config"], runs_dir, device, resume, sha)
        if _unfilled():
            return None
    profile = json.loads((runs_dir / OPTIMIZER_STEP).read_text(encoding="utf-8"))
    environment = profile.pop("environment")
    results = [arm_result(arm, harness.load_arm(runs_dir if arm["name"] in trained else staff_dir, arm["name"]))
               for arm in table]
    return {
        "schema_version": 2,
        "protocol": {
            "id": "w05-train",
            "version": 2,
            "tokens_per_step": base.training.microbatch_size_per_rank * base.data.sequence_length,
            "arms": list(ARM_NAMES),
        },
        "environment": environment,
        "config_fingerprint": config_fingerprint(base),
        "hot_config_fingerprint": config_fingerprint(hot),
        "thresholds": {
            "grad_norm": GRAD_NORM_THRESHOLD,
            "max_attn_logit": MAX_ATTN_LOGIT_THRESHOLD,
            "spike_sigma": hot.training.spike_sigma,
        },
        "parameter_bytes": parameter_bytes(base),
        "optimizer_step": profile,
        "arms": results,
        "write_up": write_up(),
    }


def _print_summary(record: dict) -> None:
    """Your numbers at a glance. The record holds the rest."""
    print(f"{'arm':18} {'by':6} {'final loss':>10} {'tokens/s':>10} {'optimizer MB':>12}")
    for arm in record["arms"]:
        print(f"{arm['name']:18} {arm['trained_by']:6} {arm['final_loss']:10.3f} "
              f"{arm['tokens_per_s']:10.0f} {arm['optimizer_state_bytes']['measured'] / 1e6:12.1f}")
    step = record["optimizer_step"]
    print(f"optimizer step: AdamW {step['adamw_step_s'] * 1e3:.2f} ms, Muon {step['muon_step_s'] * 1e3:.2f} ms, "
          f"Newton-Schulz {step['newton_schulz_s'] * 1e3:.2f} ms "
          f"({step['newton_schulz_flops'] / step['newton_schulz_s'] / 1e12:.2f} TFLOP/s)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the Week 5 training protocol")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--hot-config", type=Path, default=Path("configs/week-05-hot.yaml"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("evidence/week-05"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/week-05"))
    parser.add_argument("--provided-dir", type=Path, default=STAFF_RUNS,
                        help="the staff arms' summaries")
    parser.add_argument("--checkpoint", type=Path, default=STAFF_CHECKPOINT,
                        help="the staff baseline checkpoint decay-60 resumes from")
    parser.add_argument("--all-arms", action="store_true",
                        help="train every arm, the staff ones too: the CPU debug protocol")
    parser.add_argument("--collect", action="store_true",
                        help="train nothing, only assemble the record. After an --all-arms run, "
                             "pass --all-arms with it too")
    args = parser.parse_args(argv)

    base, hot = load_config(args.config), load_config(args.hot_config)
    record = run_protocol(base, hot, torch.device(args.device), args.runs_dir, args.provided_dir,
                          args.checkpoint, args.all_arms, args.collect)
    if record is None:
        trained = "the arms" if args.all_arms else "the pair's arms"
        print(f"trained {trained} into {args.runs_dir}. Fill in {', '.join(_unfilled())} in "
              f"compare.py, then rerun this command with --collect.")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    arms = {arm["name"]: arm for arm in record["arms"]}
    figures = {
        "dashboard": plot_run_dashboard(arms["baseline"]),
        "comparison": plot_arm_comparison([arms[name] for name in COMPARED_ARMS]),
        "stability": plot_stability([arms[name] for name in HOT_ARMS]),
    }
    record["plots"] = {}
    for key, figure in figures.items():
        path = args.out / PLOT_NAMES[key]
        figure.savefig(path)
        record["plots"][key] = {"path": PLOT_NAMES[key], "sha256": harness.digest(path)}
    save_config(base, args.out / "config.yaml")
    harness.write_record(record, args.out / RECORD_NAME, SCHEMA_PATH)
    print(f"wrote {args.out / RECORD_NAME}")
    _print_summary(record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
