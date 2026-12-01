# UniQTrack

Native tracker source, portable inference/timing entry points, and official TrackEval evaluation entry points for **UniQTrack: Adaptive Query Scheduling and Quality-Aware State Updates for Online Multi-Object Tracking**.

## Release scope

`source/uniqtrack/` and `source/vendor/` are preserved real source files from the supplementary diagnostic implementation. `SOURCE_SHA256.json` records their digests. This implementation was used for a separate COCO-only diagnostic training lineage with 20 source and 20 joint epochs. Its results and timing must be distinguished from the original official-test model. No SIM results, manuscript simulation packages, dataset images, ground truth, credentials or trained weights are bundled.

The release adds portable command-line wrappers. It does not claim reproduction of the original official benchmark scores. Training-related modules are supplied for inspection; the command-line release covers inference, timing and evaluation.

## Install

Use Python 3.12. Create an isolated environment, install the CUDA-specific PyTorch 2.4 / torchvision 0.19 wheels appropriate for your machine, then:

```bash
python -m pip install -r requirements.txt
git clone https://github.com/JonathonLuiten/TrackEval.git external/TrackEval
```

Retain the TrackEval commit in experiment records. The wrappers do not download model weights automatically. The supplied checkpoint metadata identifies a supplementary diagnostic checkpoint; it is not the original official-test checkpoint.

## Track a sequence

Provide a trusted native `SequenceTracker` checkpoint containing a `model` state dictionary. The sequence directory must contain `seqinfo.ini` and its numbered image directory; inference does not read ground truth.

```bash
python tools/track.py \
  --checkpoint checkpoints/JOINT_FINAL.pt \
  --sequence /path/to/MOT17/train/MOT17-04-FRCNN \
  --output outputs/adaptive/MOT17-04-FRCNN \
  --policy adaptive --rejection on --device cuda:0
```

Predictions are MOT-format text files. Use separate empty output directories for different policies. Options include `--policy fixed350`, `--policy fixed500` and `--rejection off`. Every run resets state independently. `--limit` is for smoke tests and is recorded as an incomplete-sequence run.

## Measure runtime

```bash
python tools/benchmark.py \
  --checkpoint checkpoints/JOINT_FINAL.pt \
  --sequence /path/to/MOT17/train/MOT17-04-FRCNN \
  --output outputs/timing/adaptive/MOT17-04-FRCNN \
  --policy adaptive --rejection on \
  --warmup 50 --repeats 5 --scope online --device cuda:0
```

The online scope includes native inference, lifecycle management and suppression, after image preparation and device transfer. `--scope full-pipeline` includes reading, resizing, transfer, prediction serialization and synchronous stream flushing. It does not claim `fsync` durability or TensorRT performance. `timing.json` contains frame latencies, measured throughput, P95, run-mean SD, query workloads, checkpoint SHA-256 and software versions. Repeat means are measurement replicates, not training seeds. For a dataset, weight sequence timings by frame count; do not average FPS.

## Evaluate HOTA, DetA, AssA, MOTA and IDF1

Prepare each tracker as `TRACKERS_FOLDER/TRACKER_NAME/data/SEQUENCE.txt`. Copy or rename the chosen inference run to `SEQUENCE.txt`. Use a sequence map containing `name` on the first line and one sequence name per following line. Ground-truth and prediction files must use the official dataset conventions.

```bash
python tools/evaluate.py \
  --trackeval-root external/TrackEval \
  --gt-folder /path/to/MOT17/train \
  --trackers-folder outputs/trackeval_input \
  --tracker adaptive --seqmap-file configs/mot17_val_seqmap.txt \
  --benchmark MOT17 --split train --skip-split-folder \
  --output-folder outputs/metrics/adaptive
```

All three official metric families are requested: `HOTA CLEAR Identity`. The evaluator writes combined and per-sequence outputs. Read its combined summary with:

```bash
python tools/summarize_metrics.py outputs/metrics/adaptive/adaptive/pedestrian_summary.txt
```

The final location follows the TrackEval version's output layout. Pass the actual generated `pedestrian_summary.txt` path. Metrics are read from evaluator output; they are never reconstructed from HOTA or averaged from sequence scores. MOT20 and DanceTrack use their own manifests and split conventions.

## Official submissions

The author-confirmed Codabench submission identifiers are MOT17 **849883** and MOT20 **865627** (MOT20 competition **10050**). Detailed-result access is currently restricted by the competition phase, according to the author-provided platform message. Making a submission public does not establish access to hidden scoring outputs.

## Code provenance and third-party notices

The detector compatibility implementation preserves the upstream RT-DETR license under `source/vendor/rtdetr_v1_compat/LICENSE`. Consult `RELEASE_PROVENANCE.json` and `SOURCE_SHA256.json` for the snapshot scope. Third-party code retains its existing license. No new blanket license is assigned to author-owned files by this packaging step.
