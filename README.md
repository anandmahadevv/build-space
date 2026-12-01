# Landing-control reproducibility

This repository contains the simulator, frozen controllers, synthetic trial data, and figure scripts for *Fuel-Penalized Landing Control Under Lateral Disturbance: Paired Stress Tests and Controller-Block Interventions*.

## Regenerate the journal figures

Use Node.js 24 and Python 3.12 in a virtual environment. From the repository root, run:

~~~sh
python -m pip install -r journal-paper/environment-lock.txt
node journal-paper/rebuild-figures.cjs
~~~

The command reevaluates the frozen custom-simulator policies and writes the three vector PDF figures to [journal-paper](journal-paper). It also regenerates the raw mechanism and telemetry data. To specify a different Python interpreter, pass its executable path as the last argument.

## Rerun training and evaluation

~~~sh
node run-study.cjs
node confirm-primary.cjs
python run-gym-study.py
python confirm-gym.py
python analyze-confirmation.py
~~~

These commands run the primary exploratory sweep, the fresh-bank confirmation, and the two Gymnasium experiments. The confirmation analysis writes its summary to [conference-evidence](conference-evidence). The Gymnasium sweep applies a fixed selection rule and reports when no fuel-saving arm qualifies.

## Data and protocol

- [Follow-up protocol](CONFIRMATION.md)
- [Mechanism analysis notes](MECHANISM-NOTES.txt)
- [Primary exploratory trial CSV](dist/trials.csv)
- [Confirmation results and frozen parameters](conference-evidence)
- [Mechanism and telemetry results](mechanism-evidence)
- [Checksums for the deposited files](SHA256SUMS.txt)

All trial records come from simulation. The mechanism interventions reuse the custom-simulator test bank and are exploratory.
