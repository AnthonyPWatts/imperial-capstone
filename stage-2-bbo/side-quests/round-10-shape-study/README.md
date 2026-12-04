# Round 10 shape study

[Open the executed notebook](round_10_shape_study.ipynb) · [Validation protocol](protocol.md) · [Aggregate results](results.json) · [Earlier peak-confidence notebook](../../notebooks/round_10_global_peak_confidence.ipynb)

The notebook compares proposed shapes for all eight functions. It tests source mixtures for F1 and F7, score variability for F2 and F3, concavity for F4, coordinate symmetry for F5 and unequal slopes for F6. F8 provides a quadratic control. The saved results include held-out errors, peak bounds, archive transfer and neural forecasts through 2,097,152 epochs.

## Principal findings

- **F1** has a fitted two-source maximum at `(0.628540, 0.628540)`. The measured incumbent gives up 0.00000317 on that surface.
- **F5** reduces to four squared power-sum terms. A model identified from 90 distinct archived inputs predicts all 30 official scores within 4.2 × 10⁻¹¹. Each term reaches its maximum at the submitted upper corner.
- **F7** matches sign-reversed Hartmann-6 on all 30 starters and ten weekly returns, with a maximum absolute difference of 8.88 × 10⁻¹⁶. The revised Week 11 input scores 3.322368011 on the formula. The notebook also retains the earlier fitted source mixtures for comparison.
- The [course clue and fixed benchmark checks](protocol.md#course-clue-and-fixed-benchmark-checks) explain how F7 was missed in the original study and report the Hartmann-3 and Hartmann-4 comparisons for F3, F4 and F5.
- The [broader benchmark screen](protocol.md#benchmark-identity-screen-for-f2-f3-f4-and-f6) found no exact identity for F2, F3, F4 or F6. It includes both signs, published coordinate ranges, shifted F4 peaks and a check on historical repeat scores.
- **Long training** improved four primary neural comparisons on the four later official returns, with three repeating on fresh seeds. On an F5 slice a million-epoch network chose a point about 3,010 below the corner under the recovered equation. After a second million epochs its choice still gave up about 2,167 points.

## Read or rerun the notebook

Select the **Imperial Capstone** kernel and run the notebook from its directory. It reads `results.json` and redraws its tables and figures. The saved outputs can also be read directly. The raw measurements, model weights and observation-level forecasts remain in ignored local directories.

## Refitting the experiments

Run these PowerShell commands from the Capstone repository root. Restore the [official starter arrays](../../data/README.md#source-data-and-recovery), the [25 November peer snapshot](../../data/README.md#full-cohort-refresh-on-25-november-2026) and the [pinned 2024 archive snapshot](../historical-cohort-2024/README.md). The loaders check the source file hashes and reconstruct exactly ten official rounds. Public archive checks group inputs at six-decimal precision and exclude official coordinates.

~~~powershell
$study = 'stage-2-bbo/side-quests/round-10-shape-study'
$capstonePython = '.\.venv\Scripts\python.exe'
$neuralPython = '.\.runtime\tabpfn-surrogate\venv\Scripts\python.exe'
~~~

### Surface fits, validation and peak bounds

The F7 resampling command defaults to 256 draws per archive and loss. An interrupted bootstrap can continue with `--resume-bootstrap` after the initial sensitivity screen has been written.

The official replay, spatial holdouts and full fitted surfaces use the Capstone environment. The structured studies examine particular source, symmetry or radial hypotheses.

~~~powershell
foreach ($script in @(
    'compare_surfaces.py', 'regional_shapes.py', 'f1_sources.py', 'f5_structure.py',
    'folded_axis.py', 'f4_radial.py', 'f4_composite.py', 'f5_power_sums.py',
    'transfer_check.py', 'archived_training.py', 'f7_sensitivity.py',
    'f7_multistart.py', 'peak_uncertainty.py', 'return_noise.py', 'probe_scores.py',
    'recovery_stability.py', 'f6_slopes.py', 'concavity.py'
)) {
    & $capstonePython "$study/$script"
    if ($LASTEXITCODE -ne 0) { throw "Failed study script $script" }
}
~~~

### Neural fits and controls

Use the existing [CPU PyTorch and TabPFN environment](../tabpfn-surrogate/README.md). The four primary networks train on eleven chronological cutoffs with three seeds. Other panels freeze the fit after round 6, and most also retain an all-data surface. The archive audit evaluates completed checkpoints without optimising on the archived targets.

~~~powershell
$trainer = "$study/train_networks.py"
& $neuralPython stage-2-bbo/side-quests/tabpfn-surrogate/run_benchmark.py --threads 1 --out-dir .runtime/round-10-shape-study/tabpfn
& $neuralPython $trainer --functions 8 --epochs 65536 --workers 3
& $neuralPython $trainer --functions 5 7 4 3 2 6 1 --epochs 262144 --workers 2
& $neuralPython $trainer --functions 5 1 7 4 --kinds fourier_residual gated_experts --cutoffs 6 10 --epochs 262144 --width 32 --weight-decay 0.1 --workers 2 --label deep
& $neuralPython $trainer --cutoffs 6 10 --shuffle-targets --epochs 65536 --workers 1 --label shuffled
foreach ($shuffleIndex in 1..4) {
    $shuffleLabel = "permutation-$shuffleIndex"
    & $neuralPython $trainer --functions 4 --kinds radial product --cutoffs 6 --epochs 65536 --shuffle-targets --permutation $shuffleIndex --label $shuffleLabel --workers 1
    & $neuralPython $trainer --functions 5 --kinds residual product --cutoffs 6 --epochs 65536 --shuffle-targets --permutation $shuffleIndex --label $shuffleLabel --workers 1
}
& $neuralPython $trainer --functions 4 5 --cutoffs 6 10 --seeds 101 137 193 --epochs 262144 --workers 1 --label replicate
& $neuralPython $trainer --functions 4 5 --kinds radial product residual --cutoffs 6 --seeds 11 42 73 101 137 193 --audit-archive --epochs 262144 --workers 1 --label archive-neural
& $neuralPython $trainer --functions 5 7 3 8 --kinds deepset_free deepset_square --cutoffs 6 10 --epochs 262144 --audit-archive --workers 1 --label symmetry
& $neuralPython $trainer --functions 7 --kinds positive_raw --cutoffs 6 10 --epochs 1048576 --audit-archive --workers 1 --label source-net
& $neuralPython $trainer --functions 7 --kinds positive_log --cutoffs 6 10 --epochs 2097152 --audit-archive --workers 1 --label source-net
& $neuralPython $trainer --functions 2 3 --kinds single_index --cutoffs 6 10 --epochs 1048576 --audit-archive --workers 1 --label index
& $neuralPython $trainer --functions 2 --kinds x1_only --cutoffs 6 10 --epochs 1048576 --audit-archive --workers 1 --label index
& $neuralPython $trainer --functions 4 --kinds radial product --cutoffs 6 10 --epochs 1048576 --audit-archive --record-slices --workers 1 --label long-f4
& $neuralPython $trainer --functions 7 3 6 --kinds residual product --cutoffs 6 10 --epochs 1048576 --record-slices --workers 2 --label million
& $neuralPython $trainer --functions 5 --kinds product --cutoffs 6 10 --epochs 1048576 --record-slices --workers 1 --label million
& $neuralPython $trainer --functions 5 --kinds residual --cutoffs 6 10 --epochs 2097152 --record-slices --workers 1 --label million
~~~

Training writes resumable optimiser checkpoints, traces and optional field slices under `.runtime/round-10-shape-study/<label>/`. Resume an interrupted experiment using its original arguments.

### Assemble and check the report

~~~powershell
& $capstonePython "$study/summarise.py"
& $neuralPython -m unittest discover -s $study -p test_shape_study.py -v
~~~

The summariser checks the expected terminal epoch of every job, aligns replay targets with the official records and checks the number of held-out predictions at each cutoff. Run the notebook again after updating the aggregate results. The numerical tests cover source derivatives, grid certificates, the signed polynomial fit and isolation between neural training cutoffs.

