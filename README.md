# MobiCollab: Collaborative On-Device Transfer Learning for Android

MobiCollab is an Android prototype for nearby devices to adapt an image classifier locally and exchange model checkpoints over Google Nearby Connections. Each device performs sample-weighted model aggregation; the current image-training flow does not send captured images.

> **Research status:** This repository contains a prototype and a reproducible evaluation workflow, not a completed empirical study. No verified physical two-phone accuracy, latency, communication, energy, or scale results are checked in. Do not treat implementation details as evidence of research novelty or performance.

## Overview

Nearby Android devices capture labeled examples, compute bottleneck features, and train a local classifier with TensorFlow Lite. When a user initiates synchronization, devices exchange model checkpoints and local sample counts through Nearby Connections. Each participating device computes a sample-count-weighted average of the received model weights and injects the result into its local model.

![Connection Screen](imgs/connection.png)

### Research snapshot

- **Problem setting:** Adapt an image classifier using examples collected on nearby Android devices without sending those captured images to a central training service.
- **Implemented approach:** On-device transfer learning with a TensorFlow Lite personalization model, peer-to-peer checkpoint exchange, and sample-count-weighted FedAvg.
- **Current task:** The camera UI exposes four labels (`1`–`4`); this is not a binary-classification-only implementation.
- **Candidate research question:** What are the accuracy, synchronization-time, communication, and device-resource trade-offs of collaborative on-device adaptation on commodity Android devices, compared with clearly specified baselines?
- **Contribution status:** A working systems prototype is a candidate contribution. Novelty, effectiveness, privacy guarantees, and scalability have not been established by the evidence in this repository.

## System Architecture

The workflow below shows the implemented training and synchronization path. Nearby Connections uses the `P2P_STAR` strategy for transport; model aggregation runs on the participating devices, with no separate central training server.

```mermaid
flowchart LR
	subgraph ANDROID[Android layer]
		A[Device A]
		B[Device B]
		C[Device C]
		CAP[CameraX + Jetpack Compose<br/>capture labeled samples]
		A --> CAP
		B --> CAP
		C --> CAP
	end

	subgraph ML[ML layer]
		DATA[Local dataset<br/>stored on each device]
		TRAIN[TensorFlow Lite<br/>local transfer learning]
		SAVE[Trainable checkpoint<br/>+ local sample count]
		AVG[Weighted FedAvg<br/>runs on every device]
		MODEL[Updated local model]
		DATA --> TRAIN --> SAVE
		AVG --> MODEL
	end

	subgraph DIST[Distributed layer]
		P2P[Google Nearby Connections<br/>P2P_STAR discovery]
		EXCHANGE[Exchange model checkpoints<br/>and sample counts]
		P2P --> EXCHANGE
	end

	CAP --> DATA
	SAVE <--> P2P
	EXCHANGE --> AVG
	MODEL --> RESULT[Android inference<br/>classification result]
	MODEL -. next round .-> TRAIN

	style ANDROID fill:#F1FAFC,stroke:#2F7E8A,stroke-width:2px,color:#173B4D
	style ML fill:#FCF7E8,stroke:#C9963E,stroke-width:2px,color:#493A1F
	style DIST fill:#FFF1EA,stroke:#C56A45,stroke-width:2px,color:#4A2A22
	classDef device fill:#DDF3F0,stroke:#2F7E8A,stroke-width:1.5px,color:#173B4D
	classDef model fill:#F5E9C8,stroke:#C9963E,stroke-width:1.5px,color:#493A1F
	classDef network fill:#F8DCCE,stroke:#C56A45,stroke-width:1.5px,color:#4A2A22
	classDef result fill:#E5F1D6,stroke:#708C4A,stroke-width:1.5px,color:#2F4520
	class A,B,C,CAP device
	class DATA,TRAIN,SAVE,AVG,MODEL model
	class P2P,EXCHANGE network
	class RESULT result
	linkStyle default stroke:#334155,stroke-width:1.8px
```

**How to read it:** Images are used locally to create training examples and
bottleneck features. On synchronization, devices send checkpoints and sample
counts, not captured images. Each participating device applies weighted FedAvg
to the local and received weights.

## Features

- Nearby-device discovery and peer connections using Google Nearby Connections
- CameraX capture of examples for four classifier labels
- Local bottleneck extraction and TensorFlow Lite classifier training
- Manual checkpoint synchronization and sample-count-weighted FedAvg
- On-device classification after training
- Opt-in research runs that persist local samples, use seeded train/validation/test splits, and record run-tagged metrics

![Training Interface](imgs/training.png)

## Technical Stack

- **Language**: Kotlin
- **UI Framework**: Jetpack Compose with Material 3
- **ML Framework**: TensorFlow Lite 2.9.0
- **P2P Communication**: Google Nearby Connections API
- **Camera**: CameraX
- **Build System**: Gradle with Kotlin DSL

The app's Android configuration is **min SDK 29**, **target SDK 34**, and
**compile SDK 34**. Although the TensorFlow Lite GPU artifact is included as a
dependency, the current interpreter setup does not attach a GPU delegate; do not
describe the reported implementation as GPU-accelerated.

## Implementation Details

### Peer discovery and synchronization

1. Devices advertise and discover peers using the Nearby Connections `P2P_STAR` strategy and the app service ID.
2. In the regular app flow, captured bottleneck samples remain in memory. In the opt-in research flow, each phone also saves the captured JPEG, extracted feature vector, label, split, rotation, timestamp, and content hashes in app-specific storage.
3. The user starts local training and later taps **Sync**. The app pauses active training, saves the model checkpoint, and sends it with the local sample count to connected peers.
4. A device waits for connected peers to reply (up to 60 seconds); a timeout aborts synchronization rather than aggregating a partial set.
5. Each device that receives the expected peer checkpoints computes a sample-count-weighted average locally and injects the result into its model.

The training payload path exchanges model checkpoints and sample counts, not
captured images or raw training samples. Research payloads also tag the run,
client, split seed, round budget, and model-asset hash so mismatched runs are
rejected. This is data locality, not a formal privacy guarantee: model updates
leave each device, and the repository does not implement differential privacy
or secure aggregation.

![Image Capture Categories](imgs/capt_img_catg_1.png)
![Image Capture Categories](imgs/capt_img_catg_2.png)

### On-device learning

The app loads the TensorFlow Lite Model Personalization model from
`app/src/main/assets/model.tflite`. For each captured image it applies rotation,
square crop/pad, resize to the model input dimensions, and normalization. The
model's bottleneck output is represented in the implementation as
`1 × 7 × 7 × 1280` features. The trainable model has four class outputs.

**Training behavior:**

- In the regular app flow, Train requires at least 20 locally collected samples.
- Samples are shuffled and processed in batches of up to 20.
- Training continues until paused (Sync pauses it); the UI reports average batch loss.
- The research flow instead runs exactly one local epoch for each Train press and
  requires the configured round budget to complete before final evaluation/export.
- Research captures are stratified per class with a seeded 70/15/15
  train/validation/test split. Each phone needs every class in all three splits
  and at least 20 training samples; collecting 20 images per class per phone is
  a safer starting point than the minimum.
- The research flow evaluates validation examples after successful syncs and
  evaluates the local held-out test split at the end. The merged evaluator later
  scores the actual two-phone checkpoint on the combined held-out test set.

**Inference:** A camera frame is preprocessed by the same helper and passed to
the model; the UI displays the highest-scoring class label.

## Project Structure

```
app/src/main/java/com/fyp/collaborite/
├── ConnectionActivity.kt          # Training and peer UI
├── ColCameraView.kt               # Camera capture and class labels
├── distributed/wifi/WifiKtsManager.kt # Nearby transport and FedAvg orchestration
├── ml_model/ImageTrainer.kt       # TFLite training, inference, and weight operations
└── inference/                     # Dataset manifest reader, metrics, and evaluator
```

For the complete source layout and exact dependency versions, see the
[app source tree](app/src/main/java/com/fyp/collaborite/) and
[app/build.gradle.kts](app/build.gradle.kts).

## Reproducible local evaluation

The `inference/` tools run the bundled TFLite model against labeled images on
an Android emulator or a connected Android phone. Kotlin performs preprocessing,
training, inference, and metric calculation; Python prepares datasets and plots
the CSV results. Raw datasets and generated results are ignored by Git.

### Datasets

- **CIFAR-10 smoke subset:** airplane, automobile, bird, and cat; 40 training,
  10 validation, and 10 test images per class. The validation images come from
  the CIFAR-10 training split; test images come from its separate test split.
  These are the first four CIFAR-10 label IDs and the images are only 32×32.
  Use this dataset to validate the pipeline, not as the
  primary evidence for a paper. Cite Krizhevsky, *Learning Multiple Layers of
  Features from Tiny Images* (2009), as requested on the official
  [CIFAR-10 page](https://www.cs.toronto.edu/~kriz/cifar.html).
- **TensorFlow Flowers subset:** daisy, dandelion, roses, and sunflowers; 80
  training, 20 validation, and 50 test images per class. `tulips` is excluded
  because the app's classifier has four outputs. The fixed class mapping and
  split seed are recorded in `metadata.json`; the original archive's
  `LICENSE.txt` is preserved beside the prepared dataset. The images are
  identified there as CC BY 2.0; retain the photographer attribution when
  redistributing or publishing images. See the TensorFlow
  [dataset description](https://www.tensorflow.org/datasets/catalog/tf_flowers).
  This is a deliberately bounded subset: the model retains a 62,720-float
  bottleneck vector for each training image, so larger cohorts can exceed the
  app process's memory limit.

Both datasets are downloaded and prepared locally; they are not checked into
the repository. The manifest has a fixed label index, split, client, partition,
and relative image path for each sample. `SplitSeed` fixes the train/validation/
test assignment; `Seeds` varies the deterministic training order while keeping
that split fixed.

### Compared conditions and meaning of each metric

For each fixed split, the instrumentation experiment runs the same test examples
through these conditions:

1. **Untrained:** the model's initial state.
2. **Local-only:** two independently trained clients, each evaluated on the
   shared test set. The CSV has one row per client.
3. **FedAvg simulation:** those clients train locally for each round, then the
   test harness averages their trainable weights by sample count and applies the
   result to both. This is an offline algorithm simulation, not a networked
   round.
4. **Pooled-data reference:** one model trains on the union of both clients'
   training data. It is a centralized reference, not a deployed system.
5. **Two-phone FedAvg:** for a captured research run, the final checkpoint
   produced by the real two-phone app is loaded and evaluated on the same
   combined held-out test set used by the pooled-data reference.

All conditions use the same bundled model and number of training rounds.
`iid` assigns half of every class to each client. `label_skew` assigns 90% of
classes 0–1 to client 0 and 90% of classes 2–3 to client 1. After each round,
the runner checks the separate validation images; it uses the test images only
for the final score.

`metrics.csv` reports:

- **Accuracy:** fraction of test predictions whose top-scoring class matches
  the label.
- **Mean cross-entropy:** average `-ln(p_true)` on the test examples; lower is
  better. A score of zero is clipped to `1e-7` so the result remains finite.
- **Macro precision, recall, and F1:** class-wise scores averaged equally across
  the four classes, so frequent/easy classes do not dominate.
- **Inference p50/p95:** median and 95th-percentile latency after one warm-up
  call, measured around the Android helper's preprocessing and TFLite
  classification call. It excludes image-file decoding, model loading,
  training, and network transfer.

The run also writes raw predictions, confusion matrices, training loss, and
`round_metrics.csv`. That round-by-round file contains the validation score and
elapsed training/update time after each round. Add `-TargetAccuracy 0.6` to
write the first round that reaches 60% validation accuracy. This measures the
single evaluator device running the comparison; FedAvg clients run one after
the other in this test, so this is **not** a multi-phone speed result.

The app's research mode records capture/preprocessing duration, local-training
time, synchronization time, app-payload bytes sent/received, per-phone
validation/final-test metrics, and the final model checkpoint. Live logs are
named `live_metrics-<run-id>-client-<id>.csv` in app-specific storage. Byte
counts are application payload sizes, not radio-level network overhead. Each
phone's active time is separate from the coordinator's manually started/stopped
shared wall-clock time; the latter includes operator delay and is not enforced
by a peer-completion barrier.

`plot_results.py` exports PNG/PDF graphs. Multiple complete physical runs can
be summarized across distinct seeds, but a single run is only a pilot and
cannot support a statistical generalization. Each run's metadata records the
device/build, model-asset hash, split seed, and training configuration.

### Run on Windows

From the repository root:

```powershell
cd .\Collaborite
py -m venv .\inference\.venv
.\inference\.venv\Scripts\python.exe -m pip install -r .\inference\requirements.txt
adb devices -l
.\inference\run_experiment.ps1 -Dataset cifar10-smoke -Partition iid -Seeds 42 -SplitSeed 42 -Rounds 1
```

To check a 60% validation-accuracy target in the comparison:

```powershell
.\inference\run_experiment.ps1 -Dataset cifar10-smoke -Partition iid -Seeds 42,43,44,45 -SplitSeed 42 -Rounds 3 -TargetAccuracy 0.6
```

The script requires exactly one connected device unless `-DeviceSerial` is
provided. To run on a teammate's phone, enable USB debugging, connect it, and
pass the serial shown by `adb devices -l`. Results and figures are placed under
`inference\results\`. Repeat with `-Partition label_skew` to evaluate the
uneven-data partition.

### Measuring an actual phone-to-phone sync

The local algorithm comparison above simulates clients on one Android process.
The following protocol captures real phone training, then compares the actual
two-phone model with a one-device model trained on the union of the same training
examples. Copying the dataset after the phone run is a separate research step;
the photos remain on their phones during federated training.

1. Connect the two phones, open the app on both, and configure the **same**
   run ID, split seed, and round budget. Set phone IDs to `0` (coordinator) and
   `1` (peer). Both phones must use the same bundled-model hash.
2. Capture labeled examples on each phone. Keep class meanings consistent and
   collect a balanced number per class on both phones. The seeded split is
   assigned locally; every class must appear in train, validation, and test.
3. On phone 0, start the shared clock immediately before round 1. On both phones,
   press **Train** once (one local epoch), then **Sync**. After both phones show a
   successful completed round, phone 0 records the shared-round marker. Repeat
   for every configured round; after the last round, stop the shared clock.
   The marker is manual: confirm both phones completed the same round first.
4. On both phones, press **Evaluate held-out test and export**. This requires the
   full round budget and saves local metrics, the final checkpoint, photos,
   features, split manifest, hashes, and run metadata under:

   `Android/data/com.fyp.collaborite/files/research_runs/<run-id>/client-<id>/baseline_export`

5. Pull the two exports to the computer and merge them. Use a distinct run ID
   and split seed for each independent physical run:

   ```powershell
   $runId = "phone-run-42"
   New-Item -ItemType Directory -Force ".\inference\phone_exports\$runId" | Out-Null
   adb -s <SERIAL_0> pull "/sdcard/Android/data/com.fyp.collaborite/files/research_runs/$runId/client-0/baseline_export" ".\inference\phone_exports\$runId\client-0"
   adb -s <SERIAL_1> pull "/sdcard/Android/data/com.fyp.collaborite/files/research_runs/$runId/client-1/baseline_export" ".\inference\phone_exports\$runId\client-1"
   .\inference\.venv\Scripts\python.exe .\inference\merge_phone_runs.py --client-0 ".\inference\phone_exports\$runId\client-0" --client-1 ".\inference\phone_exports\$runId\client-1" --output ".\inference\phone_exports\$runId\merged"
   ```

   The merge rejects mismatched run IDs, split seeds, model hashes, round
   budgets, incomplete classes/splits, corrupt or missing files, duplicate
   image content, or different final phone checkpoints.
6. Run the matched one-device evaluator on a connected Android phone. Use a
   seed equal to this run's split seed; repeat the entire capture/merge/evaluation
   workflow with a new run ID and seed for each independent run:

   ```powershell
   .\inference\run_experiment.ps1 -Dataset captured -CapturedDatasetRoot ".\inference\phone_exports\$runId\merged" -Partition iid -Seeds 42 -DeviceSerial <EVALUATOR_SERIAL>
   ```

   The script takes the split seed and round budget from the merged dataset. Its
   output `metrics.csv` contains the real `phone_fedavg` checkpoint and the
   `pooled` one-device reference, both scored on the exact same combined
   held-out test examples. It also retains local-only and simulated FedAvg
   controls. Use the actual phone app's shared-clock row for two-phone elapsed
   time and the pooled evaluator's round metrics for the one-device baseline;
   they are distinct timing records, not a perfectly synchronized benchmark.

   Pull the app logs as well. Phone 0's file contains the shared wall-clock
   markers; both files contain device-specific timing and results:

   ```powershell
   adb -s <SERIAL_0> pull "/sdcard/Android/data/com.fyp.collaborite/files/inference/results/live_metrics-$runId-client-0.csv" ".\inference\results\live-$runId-client-0.csv"
   adb -s <SERIAL_1> pull "/sdcard/Android/data/com.fyp.collaborite/files/inference/results/live_metrics-$runId-client-1.csv" ".\inference\results\live-$runId-client-1.csv"
   .\inference\.venv\Scripts\python.exe .\inference\plot_results.py .\inference\results --dataset captured --partition iid --seeds 42 --target-accuracy 0.6 --live-metrics ".\inference\results\live-$runId-client-0.csv" ".\inference\results\live-$runId-client-1.csv"
   ```

This final command combines the two disjoint per-phone validation scores by
sample count and pairs them with phone 0's shared-round timestamps. It creates
`paired_time_to_accuracy.png`, `paired_validation_metrics.csv`, and
`paired_time_to_target.csv`, including the pooled one-device curve when its
matching evaluator results are present. This is a validation-based
time-to-target analysis; final accuracy and loss must still come from the
untouched combined test set.

After repeating the complete protocol with distinct run IDs/seeds, summarize
the final held-out metrics across runs with `--seeds 42 43 44`. Supply both
phone log files for each run to the same `--live-metrics` command to plot each
paired validation curve; never reuse one physical run's phone logs as multiple
independent seeds.

The shared clock is manual and has no network barrier: human delay between
buttons can affect its elapsed value. Report it as coordinator-recorded
end-to-end time, retain both raw CSVs, and do not claim a precise automated
pair-wide timing measurement. The test set is not used for training or
round-by-round validation. The post-run centralized baseline requires copying
the captured examples to one evaluator device; document this separately from
the federated run's data-locality property.

### Evidence boundaries

The app now has a workflow to capture and compare a real two-phone checkpoint
against the pooled one-device baseline on the same held-out test set, but no
physical-phone results are included yet. The local FedAvg simulation is still
not real multi-phone timing. The coordinator's wall clock is manual, the one-
device baseline is measured on its evaluator device, and neither workflow
measures battery use or radio-level network overhead. For a paper, repeat the
full phone experiment across independent runs, record device/OS/build and
network conditions, preserve raw exports and CSVs, and analyze uncertainty.

## Build and Run

### Prerequisites

- Android Studio with Android SDK 34 and a JDK supported by the project Gradle/Android Gradle Plugin versions
- At least two physical Android devices (API 29+) to exercise nearby peer communication; an emulator alone cannot validate this workflow

### Setup

1. Clone the repository:
```bash
git clone https://github.com/SARANG1018/MobiCollab-A-Decentralized-Framework-for-Collaborative-Transfer-Learning-on-Android-Devices.git
cd MobiCollab-A-Decentralized-Framework-for-Collaborative-Transfer-Learning-on-Android-Devices
```

2. Open project in Android Studio

3. If `app/src/main/assets/model.tflite` is absent, the Gradle build downloads the TensorFlow Lite Model Personalization model.

4. Build the project:
```bash
./gradlew build
```

On Windows, use `.\gradlew.bat build`. Install the app on multiple physical
devices for peer-to-peer testing.

### Required Permissions

- Camera
- Bluetooth scan, advertise, and connect
- Nearby Wi-Fi devices and Wi-Fi state/change access
- Fine/coarse location permissions declared by the app

## Usage

1. Launch the app on each device and grant the requested permissions.
2. Enter the same numeric room code on the devices and submit to start advertising/discovery.
3. Connect the devices from the peer list.
4. Open the camera and capture labeled examples. The UI provides four capture labels (icons); verify their meanings for your experiment and record them explicitly.
5. Capture at least 20 examples per device before tapping **Train**.
6. Tap **Sync** on all devices participating in the round. Allow up to 60 seconds for connected peers to respond.
7. Test the updated model with new images. For research evaluation, keep test examples separate from all training examples and report the split and protocol.

![Model Inference 1](imgs/test1.png)
![Model Inference 2](imgs/test2.png)

## Research readiness and evidence gaps

The following details are **not established by the repository**. Fill them from
your experiment records before using this README as a paper-submission profile:

| Evidence needed | Current status |
|---|---|
| Dataset/source, licensing, collection procedure, class definitions | CIFAR-10 smoke subset and a four-class CC BY 2.0 Flowers subset are scripted; CIFAR-10 reuse terms and a domain-specific dataset study remain unresolved |
| Number/model of physical devices, OS versions, and hardware variation | Not reported |
| Per-device sample counts and IID/non-IID partition protocol | Per-phone research manifests record samples, labels, splits, and IDs; physical collection and balance still need to be documented |
| Train/validation/test split, leakage controls, and random seeds | Seeded per-class local splits are recorded; the post-run evaluator reuses the same merged examples and leaves the test split out of training/validation |
| Accuracy, precision/recall/F1, per-class results, and uncertainty across runs | The harness writes these scores and confusion matrices for the real phone checkpoint and pooled baseline; physical runs, repetitions, and statistical analysis are still needed |
| Local-only and other appropriate baseline results | Untrained, local-only, simulated FedAvg, real two-phone FedAvg, and pooled-data conditions are implemented; no physical results are checked in |
| Synchronization duration, payload bytes, and failed rounds | Per-phone telemetry and coordinator wall-clock markers are implemented; collect and inspect real-phone CSVs |
| CPU/memory, battery/energy, thermal behavior, and physical-phone inference latency | Not measured by this workflow; add separate instrumentation if these are research claims |
| Reproducible experiment scripts, raw result tables, and statistical analysis | Capture/merge/evaluation scripts and plots are implemented; retain raw phone exports and repeat complete independent runs |

The evaluation harness includes both a local algorithmic simulation and a
workflow for evaluating the actual final phone checkpoint. In particular,
`Phase3FederatedAveragingTest` explicitly remains a TODO stub;
`Phase2WeightTransmissionTest` simulates transfer by copying a file rather than
exercising the network. The research comparison uses the app's separate live
two-phone path; a paper must report independent physical runs rather than infer
successful network evaluation from those placeholder tests.

Avoid claiming that this implementation is more accurate, faster, more scalable,
or formally privacy-preserving than alternatives unless controlled experimental
evidence supports the claim.

## Prompt for an LLM to assess publication venues

When asking an LLM to recommend a conference, workshop, or journal, provide this
README plus the completed experiment details and ask it to:

- First assess the work's actual contribution and evidence; do not assume novelty or infer missing results.
- Search for recent related work and the **current official** aims/scope, call for papers, submission format, and deadlines for candidate venues. Cite direct sources and state the date checked.
- Rank a short list by fit, clearly separating full conferences, workshops, and journals; explain what makes each suitable and what evidence or scope is missing.
- Identify additional experiments or framing changes needed for a credible submission.
- Ask for author constraints (field, region, timeline, publication type, fees/open access) if they would change the recommendation.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
