# Breaking the mirror symmetry of a vibrating beam

Can a known point mass distinguish two locations that sound identical in a vibration test? This synthetic study compares a neural classifier, multinomial logistic regression and a finite element template library. No external dataset or GPU is required.

## Interactive solid experiment

Open demo.html in a modern browser. It includes three ensembles, all 20 SOLID186 test cases and six normalized bending shapes per case. No installation or server is needed. Start with the 2 mm cut at 470 mm. Choose Mirror location to see a misclassification at 530 mm. Compare networks using the same noise, then sample another draw. The initial perturbation is fixed for repeatability. Buttons show perturbed frequencies, while the animated shape uses noiseless ANSYS displacement samples, normalized and slowed. Only the six frequency shifts enter classification.

The original beam test and the 3D recess test are separate tasks. The latter removes material. At 500 ppm, 3D accuracy was 82.19% for stiffness alone, 88.98% with mass removal and 90.86% with an additional physics penalty. The last gain has a position bootstrap interval spanning zero.

## Comparing eight methods on the same solid cases

| Method | Clean | 500 ppm | 2,000 ppm |
| --- | ---: | ---: | ---: |
| RBF SVM | 100% | 95.04% | 79.45% |
| Random forest | 90% | 94.80% | 85.08% |
| Physics-informed network | 95% | 90.86% | 77.85% |
| Geometry network | 95% | 88.98% | 76.29% |
| Bayesian grid | 90% | 85.31% | 81.68% |
| Nearest template | 90% | 85.20% | 81.68% |
| Stiffness network | 85% | 82.19% | 72.07% |
| Grey wolf search | 85% | 77.19% | 75.70% |

Run python compare.py after physics.py. Each method sees the same 20 ANSYS recesses and 128 identical noise draws per case per nonzero level. The 500 ppm SVM lead over the physics network was 4.18 points. The paired 95% bootstrap interval was -1.48 to 13.24 points across ten positions. The rankings are exploratory. The 2,560 observations are repeated measurements of 20 simulated cases.

The SVM and forest vote across the same three sets of 4,608 noisy training rows used for the geometry network. They predict zones directly. The networks predict joint states, then aggregate by zone. The discrete Bayesian method uses a uniform state prior and fixed 500 ppm likelihood. The template and grey wolf methods minimize the same squared residual across six shifts. The stochastic search uses three votes from 24 agents and 30 steps with a best-three archive. Losses are precomputed for the grid, so this compares search quality without claiming solver cost savings.

[Gillich et al.](https://doi.org/10.3390/s22031118) studied forest and neural methods for cantilevers. [Salama et al.](https://doi.org/10.3390/buildings15020279) used additional masses and grey wolf optimization. Our implementations adapt these ideas to a fixed probe and ten zones. Their published metrics cannot be directly compared with this task.

See results/comparison.csv for per-case accuracy fractions, results/comparison_ci.csv for physics minus comparator in percentage points, and results/comparison.txt for the original run.

## Beam transfer result

On 108 held-out ANSYS damage cases, spreading the same 5,760 training rows across 72 positions raised neural ensemble accuracy from 61.75% to 98.35%. The tests share idealized geometry and damage assumptions. This is a simulation benchmark.

## Run

Use a fresh Python environment. Run from this directory in order.

    python -m pip install -r requirements.txt
    python beam.py
    python study.py
    python spatial.py
    python figures.py
    python verify.py
    python transfer.py
    python check_transfer.py
    python physics.py
    python check_solid.py
    python compare.py

The scripts overwrite generated CSV files and figures. The verification script checks the baseline run with pinned versions. Numerical libraries can change fitted scores slightly across platforms. If the manuscript is included, run pdflatex report.tex twice. Its tables and prose describe the original run and are maintained manually.

## Outputs

- results/sweep.csv gives the 30 validation settings. Ties use the first maximum.
- results/scores.csv has one record per setup, classifier, seed and condition. Numeric conditions are noise standard deviations in ppm. Fine doubles mesh density, mild reduces severity, and shift moves the interval by 25 mm. Double means bare twice, both means bare plus probe. Fit times are repeated across conditions.
- results/predictions.csv contains nominal MLP seed 0 records. Zone is one-based. Truth and prediction are zero-based. The five named matrices give counts by true row and predicted column. Loss files are training histories.
- results/modes.csv gives the prefix experiment. results/spatial.csv compares fixed and varied positions at equal training sample counts. Accuracy, folded accuracy and wrong_high use percentages. Confidence is a fraction. Error measures distance between zone centers.
- figures contains the vector plots, including the additional noise sensitivity plot.

The primary test withholds loss levels, while the spatial experiment also tests unseen locations. Repeated noise samples share physical cases. No result establishes performance on real structures. OpenAI Codex assisted with the study, implementation and writing.

## Cross-solver benchmark

The Python run uses archived results/mapdl.csv and results/refined.csv. Each first data row is the intact reference. Remaining columns after position (mm) and fractional loss are six ordered frequencies in Hz. To regenerate those two files, run python ansys_test.py before transfer.py on Windows with ANSYS Student 2026 R1 and AWP_ROOT261 set by the installer. The script writes batch input and output in tmp/mapdl and tmp/refined. The supplied decks in ansys_inputs are copies of the actual inputs. Each batch should run in a separate fresh directory because MAPDL appends frequency rows.

- transfer.py trains on Python spectra, generates results/transfer.csv and results/shift_difference_ppm.csv, and prints scores. results/transfer.txt records the original run. The signed differences are ANSYS minus Python in mapdl.csv order excluding the reference.
- transfer.csv has probability columns p1 through p10 and one row per solver, method, location, loss and noise draw. Within each group of 32 rows the draw order matches across models and solvers. Each neural prediction averages five fits. The Bayesian method integrates a uniform position and severity prior with known 500 ppm Gaussian noise.
- check_transfer.py verifies saved probabilities and classifications, computes paired intervals, and renders the transfer figure. For a fast audit without fitting, run python verify.py and python check_transfer.py on the included files.
- The reference run used 200 ANSYS elements, then 400 for every tenth damage case starting at the first. Both batches completed with zero warnings and zero errors. The reference is recomputed for each solver and mesh.

## Solid benchmark and replay

- Optional regeneration on Windows with MAPDL 2026 R1 uses python solid.py. It writes two decks in tmp/solid_line and tmp/solid_fine_line. Each solver job must finish before the next one starts. The included ansys_inputs/solid.inp and solid_fine.inp match the runs. They append data files, so use separate empty directories for manual runs.
- results/solid.csv and solid_fine.csv contain position, depth and modes 1 to 6 in Hz (a through f). The first row is intact. The matching shapes arrays store case by mode by 51 bottom centerline samples at 20 mm spacing. Shapes have unit peak displacement and arbitrary sign.
- physics.py uses the shipped solid outputs for evaluation only. Training uses separate 160-element beam templates. A check against a 100-element beam uses the exact solid positions. Seeds 0 to 2 control paired training noise and initialization. Test noise uses 991. Position resampling uses 42. The penalty is the expected squared modal discrepancy over a finite forward library. This is a physics-informed classifier, distinct from a continuous differential equation solver.
- To skip training, python physics.py --replay restores the three ensembles from demo.html, recomputes scores and rebuilds the demo from demo_template.html. python check_solid.py checks the mode shapes, bootstrap and paper figure. results/solid_scores.csv gives fractional accuracy and Brier score for each case. results/physics.txt is the reference run. The browser also compares all 60 clean predictions against PyTorch.
- Reference training used the CPU build of PyTorch 2.12.0. No GPU is required. The archived ANSYS outputs let all Python tests run without a solver license. The 3D results are numerical tests with idealized supports, not physical measurements.
