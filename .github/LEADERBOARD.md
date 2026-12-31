# Updating UniKT's leaderboard

Only `docs/source/_static/arena/leaderboard-live.json` accepts new results. The
paper snapshot (`leaderboard.json`) is frozen. A routine score PR adds rows to
Latest and changes **no other file**. Use a separate reviewed PR to register
a new model or change presentation. Retractions or corrections need an explicit
policy review with the original evidence preserved. Deleting an old row and
re-adding its score under an alias is not a correction procedure.

## Before proposing a score

1. Use the canonical dataset setting, notes and model spelling already listed
   in the site registry. The regular path is for the unified protocol. Keep
   model-specific protocols, input variants and unpublished models separate.
2. Archive the original folds and verify the independently reloaded test results.
   In UniKT's public DagsHub MLflow project, use one active
   `<dataset>/<model>` experiment. The source revision must identify exactly
   five active, finished runs (folds 0–4). Repeated folds require investigation.
   Do not relabel or delete runs to make the check pass.
3. Keep seed 42, a fixed 20% test set and identical parameters apart from
   `data.fold`. Record the model, dataset and fold in both tags and parameters.
   Each run needs the full `mlflow.source.git.commit`, `unikt.code_hash`,
   `unikt.split`, `unikt.window_sha256` and `unikt.checkpoint_sha256`.
   The current training logger does not supply the last three tags automatically.
   Verify them independently against the original artifacts before submission.
   Never invent missing fields. Set `unikt.split` to `N students, fixed split`
   with the retained student count from the registry. Use the prefix `legacy `
   only for the documented historical EdNet-KT1 split.
4. Follow the existing `reproduction` row format (seven lowercase commit
   characters, integer seed, Boolean `legacy_split`). Report test AUC and ACC
   means to five decimals and sample standard deviations to six. KC models use
   `test/mean_auc` and `test/mean_acc`. Question-level models use `test/auc`
   and `test/acc`. Include the public run references in the PR description.

## Review and enforcement

With a full checkout, run `python3 -I scripts/check_leaderboard.py "$(git rev-parse origin/main)"`
on the proposed commit and `python -m pytest tests/unit/test_leaderboard.py`.
CI reads the verifier from the target commit and compares Git blobs. No
network is needed for an unchanged board. For additions the verifier queries
the fixed public tracker without credentials. Missing or ambiguous evidence
and service outages block publication. Retry the same check after an outage.
The verifier checks consistency of published evidence, not causal correctness
or checkpoint contents. Reviewers must still examine split and leakage audits.
BDGKT and ClusterKT must be retrained on a revision containing the fix from
#130. The guard does not retroactively certify the existing rows.

The required `test` job depends on `leaderboard-integrity` and fails if its
prerequisite fails or is skipped. In the main ruleset, keep `test` required,
require code owner review, dismiss stale approvals after new commits, and
require the branch to be current. Once the check is available, also require
`leaderboard-integrity` from GitHub Actions. These last settings require a
repository administrator. Protect the workflow and CODEOWNERS themselves.
After deployment confirm that the default view is Latest and compare both
published JSON files with the merged revision. The filtered CSV rounds
values for display and cannot replace the source data.
