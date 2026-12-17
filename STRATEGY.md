# Strategy Atlas

Strategy Atlas connects game outcomes to recorded decisions. Each campaign
records the model, search budget, seed, seat, player count and any forced
opening moves. Start with the [small example](README.md#strategy-atlas) or
preview a preset with `python -m cli.analyze_strategy plan --game kingdomino`.

## Evidence flow

```text
StrategyExperimentSpec
  -> homogeneous self-play + seat-balanced mixed-model lineups
  -> paired spatial, opening-family, and formation interventions
  -> read-only DecisionObserver
  -> immutable schema-v6 SQLite + hashes for DB/manifest/aggregates/summary
  -> observed / standardized / causal / difference maps
  -> model/budget bias audit + gated claims
  -> /analysis dashboard
```

Observed maps describe visited decisions and remain correlational.
Standardized maps give equal weight to model/profile instruments and independent
seed blocks. Seat/phase selection defines the observed scope; it does not
remove all confounding or make observational associations causal. Causal
maps force a canonical opening arm and reuse the deal, chance seed, lineup,
and continuation policy for every arm in the block. Numeric feature
associations (crowns, domain growth, cards shed, promotion distance, and so
on) remain explicitly observational.

The [evidence policy](strategy/provenance.py) records effective deadlines,
iteration limits, adaptive check schedules and sampling counts. Atlas uses
the campaign's `determinization_worlds` for all profiles. Timed MCTS uses
the nominal iteration count to schedule confidence checks. IS-PUCT also
enforces an iteration cap.

Profiles with equivalent settings across the entire lineup share a single
weight in pooled analysis. The first requested name represents the group.
The original schedule, match count and individual profile filters remain
available. When aliases exist, `summary.effective_profiles` lists the profiles
used for pooled results and `summary.excluded_alias_matches` counts the
duplicates. Match details apply the same rule to pooled continuation visits
and regret. An action seen only under an alias can have positive
`model_visits` and zero pooled `visits`. Its pooled average is then unknown.

The observer records the pre- and post-action feature snapshots, every legal
alternative, root action scores/visits when a search model exposes them,
estimated regret, principal variation, elapsed time, and terminal outcome.
Hidden-information adapters expose public state plus the acting player's own
hand only.

The primary terminal outcome is **win share**: `1` for a unique win, `0.5`
for an unresolved rules tie, and `0` for a loss. Game scores are never used as
surrogate wins. Kingdomino records final rules score, score margin, largest
territory, and crown count as secondary diagnostics. Odin records penalty
score and penalty advantage separately. Every new artifact includes
`summary.md`, which defines the units, reports absolute treatment and control
outcomes, and translates internal treatment names into game language.

A robust claim requires a finalized campaign, independent confirmation in
the same direction, at least two non-random model families and two budget
profiles. Tests also check seat and deal balance, practical effect size,
uncertainty and agreement between observed and forced openings. Discovery
controls the false discovery rate. Confirmation uses a Bonferroni correction
across the planned family, including unavailable tests.

Interpret a robust result within the tested models and continuation policies.
A filtered view can suggest a new hypothesis but cannot confirm it.

## Commands

```bash
python -m cli.analyze_strategy run --game four_in_a_row --games 100
python -m cli.analyze_strategy run --game four_in_a_row --atlas-budget
python -m cli.analyze_strategy run-parallel --game kingdomino --models heuristic --total-games 1000 --workers 8 --run-id kingdomino-heuristic-1000
python -m cli.analyze_strategy run --resume-run <run-id>
python -m cli.analyze_strategy list
python -m cli.analyze_strategy inspect <run-id>
python -m cli.analyze_strategy verify <run-id>
python -m cli.analyze_strategy confirm <run-id>
python -m cli.analyze_strategy migrate artifacts/strategy/<run-id>/run.sqlite
python -m cli.serve_ui
```

Open `http://127.0.0.1:8000/analysis`. The dashboard compares any number of
immutable runs of the same game and shows initiative dimensions, observed and
causal maps, difference maps, strategy families, model visitation, action
agreement, heterogeneity, claims, and representative decision replays.

The dashboard accepts run, comparison, filter and match responses only for the
selection that requested them. Changing runs or filters invalidates pending
details. JSON/CSV export is available only for the accepted run and filter
scope; pending or failed selections cannot export old results under new labels.

The practical pilot budgets are selected with `--atlas-budget`. Kingdomino,
Schotten Totten, Odin, and Checkers currently use heuristic play; 4IR uses
MCTS-Trunc-8 because deterministic heuristic self-play would repeat the same
trajectory. Interrupted runs can be
resumed because logical match IDs are deterministic; completed runs cannot be
mutated. Optional precision stopping is configured with `--target-ci` and
`--min-games`. Smoke-only overrides such as `--models`, `--player-counts`,
`--determinization-worlds`, and `--max-intervention-arms` are persisted in the
manifest and must not be confused with confirmatory evidence.

Schema v6 persists terminal state metrics, the versioned aggregate sections,
the outcome dictionary, an executive summary, and the feature inventory
inside SQLite in addition to the human-readable JSON export. `run-parallel`
writes one SQLite database per worker shard, then merges the immutable events
and analyzes the combined run once. This avoids concurrent writes to one
database. The current analyzer still performs a full in-memory event scan, so
larger campaigns must continue to be preflighted and bounded.

Uncertainty for repeated decision features is clustered by match/seed. A
single-model run can therefore have a real interval, but its model-bias score
is reported as unavailable rather than zero. Seat effects are labelled paired
observational evidence; only forced-opening contrasts are labelled causal and
model-relative. Arm limits are applied within comparison groups so no match is
spent on an unpaired singleton treatment.

The 4IR preset explicitly forbids standard MCTS and uses
`mcts_trunc_8_fast`. Schotten Totten and Odin features are restricted to
public information plus the acting player's own hand.


## Campaign compatibility and confirmation

SQLite schema **6** stores the events. Separate provenance fields identify
analysis version **5**, seed partition **3**, map coordinates **3** and the
game's rules, observation and action codec versions. Resume and merge also
check source, resolved weights, Python and budgets. Historical JSON and
events remain readable. Reanalysis, comparison and replay require compatible
versions.

### Planning and finalization

The parent campaign freezes seeds, holdout membership and opening arms.
Workers divide that schedule into shards. Changing the worker count must
preserve the assignments. Parallel runs require an exact feasible match
budget and reject `--target-ci`. Serial precision stopping applies to
exploratory discovery and retains a fixed holdout.

Finalization checks the planned outcomes, then evaluates discovery-defined
claims on the holdout. Only the merged parent can qualify a parallel result.
Full-campaign reads reuse stored claims. Model, profile, phase and player-count
filters produce exploratory estimates.

### Reading uncertainty

Initiative and causal sample sizes count distinct seeds. Numeric associations
report `decision_count` and `independent_blocks` separately. The legacy
`independent_matches` field also counts seed blocks. The summary records
unclean matches and incomplete intervention pairs excluded from inference.

The default confidence level is 95%. Pooled maps use 500 bootstrap draws,
initiative intervals use 1,000. Sign flips are exact for up to 14 nonzero
blocks and unanimous signs. Other tests use 32,767 random sign vectors
with a plus-one correction. Resampling
uses seed 42, with player count added for numeric correlations. Shared
seeds stay paired across models and profiles. Sign-flip tests assume
symmetric, independent block contrasts. Empty or degenerate evidence cannot
pass precision or significance checks.

### Confirmation protocol

Run `confirm` only from a verified source with a promising causal opening.
Freeze the exact alternatives played in each player-count and opening
group, including the source arm cap. Varying source alternatives cannot
define one fixed contrast. A new block missing a required arm cannot
contribute that comparison.
It reserves new seeds and freezes the treatment, player count, direction,
win-share unit and source identity. The default budget is fixed. Adding
`--target-ci` makes the result exploratory. Preflight rejects insufficient
blocks, unreachable cutoffs and profiles that resolve to equal search budgets.
For instance, two IS-PUCT profiles may both hit the same iteration cap.

The `tournament` and `interactive` names now select the same [playing
profile](ARCHITECTURE.md#playing-profiles). Use `legacy_batch` in
`StrategyExperimentSpec.comparison_profiles` for the older MCTS budget
of 300 iterations when studying a budget change. The campaign controls
outer determinization separately with `--determinization-worlds`. Record
that value alongside each profile. Changes to source fingerprints require
a fresh campaign. Resume existing campaigns on their original revision.

Random controls stay descriptive. Each required instrument must agree in
discovery and confirmation. The held-out contrast must reach the practical
threshold with a directional interval excluding zero. Divide 0.05 by the
number of required instruments and the planned player-count/treatment family
size for openings. For initiative use the number of player counts instead
of the treatment family size. See the manifest's `evidence_policy` and each
claim's `frozen_claim` for the tested thresholds.

Observed opening comparisons require variation within the same seat,
lineup and opening role. A reply is conditional on its opener. The two
columns reflect together, giving 25 classes for the 49 Four-in-a-Row
prefixes. Standardization weights instruments equally, averaging supported
cells within each. Selected block counts and baseline support are separate.
Replay distinguishes bounded scores, same-budget alternatives with support
and pooled estimates. The CSV carries the accepted run and filter identity.

### Publication and recovery

A completed run needs matching hashes for `run.sqlite`, `manifest.json`,
`analysis.json` and `summary.md`. Verification includes committed SQLite
pages in the write-ahead log and replays the matches. Managed merges
require the planned parent, shard identities, counts and verified contents.
Ad hoc merges provide descriptive evidence only.

Finalization stores aggregates and a checksum of the event and analysis
rows in the same transaction with status `publishing`. Recovery checks
this checksum under a write lock before sealing the database. If interrupted
before or after the publication marker, use `run --resume-run <run-id>`
to verify the stored run and recover its exports. Integrity is published
last. A published run is immutable. A mismatched or missing seal requires
investigation. Migration is limited to unfinished runs. Start a fresh
campaign after an unclean cutoff. Historical labels cannot qualify under
analysis version 5.
