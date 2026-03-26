# Edge Computing Project Workflow
## Professional Template with Vehicle Detection Example

**Document Purpose:** Standard workflow for edge AI/ML projects with comprehensive examples

**Target Audience:** Project managers, ML engineers, embedded systems developers, technical leads

**Example Domain:** Edge-based vehicle detection on roadside CCTV cameras (Jetson Nano/ARM target)

---

## 1. Problem Statement Analysis

### 1.1 Business Context

Problem statement analysis establishes the foundation for the entire project. It clarifies why the project exists, who benefits, and how success will be measured.

**Key Activities:**
- Identify business need and strategic alignment
- Define stakeholders and their requirements
- Understand deployment environment and constraints
- Establish measurable success criteria

**Example: Smart City Traffic Management**

\begin{itemize}
\item \textbf{Business need:} Reduce traffic congestion and improve incident response time in a smart city environment
\item \textbf{Stakeholders:} City traffic department, operations team, analytics team, hardware/OEM vendors, software development team
\item \textbf{Environment:} Existing roadside CCTV camera infrastructure, constrained network bandwidth, limited cloud connectivity at some junctions
\end{itemize}

### 1.2 Problem Statement

A clear, specific problem statement guides all subsequent technical decisions.

**Example Problem Statement:**

> Detect and count vehicles (car, bus, truck, two-wheeler) from existing CCTV streams directly on an edge device at each junction, and send only aggregated traffic statistics and event alerts (e.g., congestion, stopped vehicle) to the central server in near real-time with latency less than 2 seconds.

### 1.3 Project Objectives

\begin{enumerate}
\item Perform on-device inference on edge hardware with limited GPU/CPU resources
\item Achieve at least 90\% mAP for vehicle detection in daytime conditions
\item Achieve at least 80\% mAP for vehicle detection in nighttime conditions
\item Maintain end-to-end latency less than 500 ms per frame at 15 FPS
\item Minimize bandwidth usage by sending only metadata, not raw video streams
\end{enumerate}

### 1.4 Constraints and Assumptions

**Constraints:**

\begin{itemize}
\item Edge device: NVIDIA Jetson Nano 4 GB, ARM Cortex-A57, 128-core Maxwell GPU
\item Maximum power budget: 10 W
\item Maximum model size on device: 150 MB
\item Network: 4G/LTE connectivity with occasional outages
\item Ambient temperature: -10°C to 50°C (outdoor deployment)
\end{itemize}

**Assumptions:**

\begin{itemize}
\item All CCTV feeds are 1080p resolution, H.264 encoded, RTSP access available
\item Cameras are fixed-position, mounted at height 6-10 meters
\item Camera maintenance and cleaning performed quarterly
\item Continuous power supply with UPS backup available
\end{itemize}

### 1.5 Success Criteria (KPIs)

**Technical KPIs:**

\begin{table}
\begin{tabular}{|l|l|}
\hline
\textbf{Metric} & \textbf{Target} \\
\hline
Detection mAP@0.5 IoU (day) & $\geq$ 90\% \\
Detection mAP@0.5 IoU (night) & $\geq$ 80\% \\
End-to-end latency & $\leq$ 500 ms \\
Processing throughput & $\geq$ 15 FPS \\
CPU usage (average) & $\leq$ 70\% \\
GPU usage (average) & $\leq$ 85\% \\
System uptime & $\geq$ 99\% \\
\hline
\end{tabular}
\caption{Technical performance targets}
\end{table}

**Business KPIs:**

\begin{itemize}
\item At least 30\% reduction in manual traffic counting efforts
\item Incident detection time reduced from 10 minutes to less than 3 minutes
\item 95\% accuracy in congestion level classification
\item Deployment completed across 50 junctions within 6 months
\end{itemize}

---

## 2. Software and System Requirements

### 2.1 Functional Requirements

Functional requirements define what the system must do from a user and business perspective.

**Core Functional Requirements:**

\begin{enumerate}
\item \textbf{Video Ingestion:} The system shall ingest RTSP video streams from up to 4 cameras per junction simultaneously
\item \textbf{Object Detection:} The system shall perform real-time object detection for vehicles in each frame
\item \textbf{Classification:} The system shall classify detected objects into: car, bus, truck, two-wheeler, others
\item \textbf{Counting and Analytics:} The system shall maintain per-lane vehicle count and congestion score every 30 seconds
\item \textbf{Alert Generation:} The system shall raise an alert if a vehicle is stopped for more than 3 minutes in a lane
\item \textbf{Offline Capability:} The system shall cache results locally during network outage and sync when connectivity is restored
\item \textbf{API Interface:} The system shall provide a local REST API for health checks and basic statistics
\item \textbf{Configuration:} The system shall support runtime configuration changes without restart
\end{enumerate}

### 2.2 Non-Functional Requirements

Non-functional requirements define quality attributes and constraints on the system's operation.

**Performance Requirements:**

\begin{itemize}
\item Minimum 15 FPS processing for 720p input per camera
\item End-to-end pipeline latency less than 500 ms from frame capture to result
\item System shall handle concurrent processing of 4 camera streams
\item Memory footprint shall not exceed 3 GB RAM
\end{itemize}

**Reliability Requirements:**

\begin{itemize}
\item System uptime greater than 99\% over a month with auto-restart on failures
\item Graceful degradation when one camera feed fails
\item Automatic recovery from transient network failures
\item Watchdog mechanism to detect and restart frozen processes
\end{itemize}

**Scalability Requirements:**

\begin{itemize}
\item Design to support up to 8 cameras per junction by adding more edge nodes
\item Horizontal scaling through load balancing across multiple edge devices
\item Modular architecture to support adding new vehicle classes
\end{itemize}

**Security Requirements:**

\begin{itemize}
\item All outbound data encrypted using TLS 1.3
\item OTA updates signed and verified using public key cryptography
\item Local API secured with token-based authentication
\item Secure boot and encrypted storage for sensitive configuration
\item Regular security patches and vulnerability scanning
\end{itemize}

**Maintainability Requirements:**

\begin{itemize}
\item Configurable camera endpoints and thresholds via JSON/YAML files
\item Structured logging with rotation and remote collection support
\item Comprehensive error messages and diagnostic information
\item Version-controlled configuration and deployment scripts
\end{itemize}

**Portability Requirements:**

\begin{itemize}
\item Edge software must run on ARM64 Linux (Jetson, Raspberry Pi 5 class) with Docker
\item Support for multiple inference backends (TensorRT, ONNX Runtime)
\item Abstracted hardware interfaces to support different edge platforms
\end{itemize}

### 2.3 System Requirements

**Hardware Requirements:**

\begin{table}
\begin{tabular}{|l|l|}
\hline
\textbf{Component} & \textbf{Specification} \\
\hline
Edge Device & NVIDIA Jetson Nano 4 GB \\
Processor & ARM Cortex-A57 quad-core \\
GPU & 128-core Maxwell \\
Storage & 64 GB microSD/eMMC \\
Network & Gigabit Ethernet or 4G LTE \\
Power & 10W with 5V/4A supply \\
Enclosure & IP65 rated, outdoor \\
Operating Temp & -10°C to 50°C \\
\hline
\end{tabular}
\caption{Hardware specifications}
\end{table}

**Software Stack:**

\begin{itemize}
\item \textbf{Operating System:} Ubuntu 20.04 LTS (JetPack 4.6.1)
\item \textbf{Container Runtime:} Docker 20.10+ or Podman
\item \textbf{ML Framework:} PyTorch 1.12+ for training, TensorRT 8.4+ for deployment
\item \textbf{Programming Languages:} Python 3.10 (pipeline), C++ for performance-critical modules
\item \textbf{Video Processing:} GStreamer 1.16+ or FFmpeg 4.4+
\item \textbf{Monitoring:} Prometheus exporter, Grafana dashboards on central server
\item \textbf{Message Queue:} MQTT (Eclipse Mosquitto) for edge-to-cloud communication
\item \textbf{Configuration Management:} Ansible for provisioning
\end{itemize}

**Development and Testing Tools:**

\begin{itemize}
\item Version Control: Git with GitLab/GitHub
\item CI/CD: Jenkins or GitLab CI for automated builds
\item Testing: pytest for unit tests, locust for load testing
\item Profiling: NVIDIA Nsight Systems, PyTorch Profiler
\item Model Tracking: MLflow or Weights \& Biases
\end{itemize}

---

## 3. Data Collection

### 3.1 Data Requirements

Comprehensive data collection is critical for training robust edge AI models.

**Input Data Specifications:**

\begin{itemize}
\item \textbf{Video Format:} 1080p or 720p CCTV footage, 15-30 FPS, H.264/H.265 codec
\item \textbf{Temporal Coverage:} Different times of day (morning rush, noon, evening rush, night, late night)
\item \textbf{Weather Conditions:} Sunny, cloudy, rain, fog, strong sunlight/glare
\item \textbf{Traffic Density:} Free flow, moderate congestion, heavy congestion, complete stop
\item \textbf{Seasonal Variation:} Summer, monsoon, winter lighting conditions
\end{itemize}

**Quantity Requirements:**

\begin{table}
\begin{tabular}{|l|r|}
\hline
\textbf{Data Type} & \textbf{Quantity} \\
\hline
Video hours (total) & 100-150 hours \\
Unique junctions & 10-15 locations \\
Cameras per junction & 2-4 cameras \\
Annotated images & 50,000-100,000 \\
Validation set & 7,500-15,000 images \\
Test set & 7,500-15,000 images \\
\hline
\end{tabular}
\caption{Data collection targets}
\end{table}

### 3.2 Data Sources

**Primary Sources:**

\begin{enumerate}
\item \textbf{Existing CCTV Network:} Roadside cameras from city traffic management system (primary source)
\item \textbf{Synthetic Data:} Traffic simulation tools for rare scenarios (accidents, lane closures, emergency vehicles)
\item \textbf{Public Datasets:} UA-DETRAC, BDD100K, COCO vehicles subset for augmentation and transfer learning
\item \textbf{Pilot Deployments:} Initial edge devices capturing production data with feedback loops
\end{enumerate}

### 3.3 Data Acquisition Process

**Capture Methodology:**

\begin{enumerate}
\item \textbf{RTSP Stream Recording:}
   \begin{itemize}
   \item Use FFmpeg or GStreamer to record streams to MP4 files
   \item Organize by junction, camera ID, date, and time
   \item Sample 1 frame every 10 frames for annotation to balance redundancy
   \end{itemize}

\item \textbf{Metadata Capture:}
   \begin{itemize}
   \item Record camera location (GPS coordinates)
   \item Timestamp with timezone
   \item Weather conditions (manual or API-based)
   \item Traffic level assessment (manual or sensor-based)
   \end{itemize}

\item \textbf{Quality Control:}
   \begin{itemize}
   \item Automated checks for video corruption
   \item Verification of RTSP connectivity
   \item Duplicate frame detection and removal
   \end{itemize}
\end{enumerate}

**Example FFmpeg Command:**

ffmpeg -rtsp_transport tcp -i rtsp://cam01.junction15/stream \
  -c:v copy -f segment -segment_time 300 \
  -strftime 1 "junction15_cam01_%Y%m%d_%H%M%S.mp4"

**Storage Strategy:**

\begin{itemize}
\item \textbf{Raw Video:} On-premises NAS or cloud storage (AWS S3, Azure Blob)
\item \textbf{Extracted Frames:} JPEG/PNG with consistent naming convention
\item \textbf{Naming Convention:} \texttt{city\_junctionID\_camID\_YYYYMMDD\_HHMMSS\_frameXXXX.jpg}
\item \textbf{Backup:} Redundant storage with 3-2-1 backup strategy
\end{itemize}

**Data Manifest:**

Maintain a `data_manifest.csv` with comprehensive metadata:

\begin{table}
\begin{tabular}{|l|l|}
\hline
\textbf{Column} & \textbf{Description} \\
\hline
file\_path & Relative path to image file \\
city & City name \\
junction\_id & Unique junction identifier \\
cam\_id & Camera identifier \\
timestamp & ISO 8601 timestamp \\
lighting & day/night/dusk/dawn \\
weather & sunny/cloudy/rain/fog \\
traffic\_level & low/medium/high \\
used\_for & train/val/test \\
annotation\_status & pending/completed/verified \\
\hline
\end{tabular}
\caption{Data manifest structure}
\end{table}

### 3.4 Data Privacy and Compliance

\begin{itemize}
\item Ensure compliance with local data protection regulations
\item Anonymize or blur license plates and faces if required
\item Obtain necessary permissions for data collection and storage
\item Implement data retention policies (delete raw video after model training)
\item Secure data transfer with encryption
\end{itemize}

---

## 4. Data Preprocessing

### 4.1 Preprocessing Pipeline

Data preprocessing standardizes, cleans, and transforms raw data into model-ready format.

**Key Preprocessing Steps:**

\begin{enumerate}
\item \textbf{Frame Extraction:}
   \begin{itemize}
   \item Extract frames at 5-10 FPS from recorded video for training dataset
   \item Use consistent extraction rate to avoid temporal bias
   \item Skip redundant frames in static traffic scenarios
   \end{itemize}

\item \textbf{Resolution Normalization:}
   \begin{itemize}
   \item Resize to $640 \times 384$ pixels for YOLO-based models
   \item Maintain aspect ratio with letterbox padding (add gray bars)
   \item Use bicubic interpolation for downsampling
   \end{itemize}

\item \textbf{Quality Filtering:}
   \begin{itemize}
   \item Remove completely dark frames (mean pixel value $<$ 10)
   \item Remove overexposed frames (mean pixel value $>$ 245)
   \item Filter blurry frames using Laplacian variance threshold
   \item Detect and remove frames with camera obstruction (raindrops, dust, lens cover)
   \end{itemize}

\item \textbf{Normalization:}
   \begin{itemize}
   \item Convert color space to RGB if needed
   \item Normalize pixel values to $[0, 1]$ range or ImageNet mean/std
   \item Apply gamma correction for exposure variations
   \end{itemize}

\item \textbf{Data Augmentation:}
   \begin{itemize}
   \item Random horizontal flip (50\% probability)
   \item Random brightness adjustment ($\pm 20\%$)
   \item Random contrast adjustment ($\pm 20\%$)
   \item Random saturation adjustment ($\pm 15\%$)
   \item Mosaic augmentation (combine 4 images)
   \item Weather augmentation (rain/fog overlays for robustness)
   \end{itemize}
\end{enumerate}

### 4.2 Implementation

**Preprocessing Pipeline Script:**

python preprocess_data.py \
  --input raw_frames/ \
  --output processed_frames/ \
  --config config/preprocess.yml \
  --workers 8 \
  --log preprocess.log

**Configuration Example (preprocess.yml):**

resize:
  target_size: [640, 384]
  keep_aspect_ratio: true
  interpolation: bicubic

quality_filters:
  min_brightness: 10
  max_brightness: 245
  blur_threshold: 100
  
normalization:
  method: imagenet  # or [0,1]
  
augmentation:
  horizontal_flip: 0.5
  brightness_range: [-0.2, 0.2]
  contrast_range: [-0.2, 0.2]

### 4.3 Preprocessing Validation

**Quality Metrics to Track:**

\begin{itemize}
\item Number of frames processed successfully
\item Number of frames rejected (by reason: dark, overexposed, blurry, obstructed)
\item Per-class distribution after preprocessing
\item Per-condition distribution (day/night, weather, traffic density)
\item Disk space utilization
\end{itemize}

**Output Statistics Report:**

\begin{table}
\begin{tabular}{|l|r|}
\hline
\textbf{Metric} & \textbf{Value} \\
\hline
Total input frames & 250,000 \\
Frames processed & 235,000 \\
Frames rejected (dark) & 8,500 \\
Frames rejected (blur) & 4,200 \\
Frames rejected (obstruction) & 2,300 \\
Day frames & 165,000 (70\%) \\
Night frames & 70,000 (30\%) \\
\hline
\end{tabular}
\caption{Example preprocessing statistics}
\end{table}

---

## 5. Data Annotation

### 5.1 Annotation Strategy

High-quality annotations are crucial for model performance. Poor annotations directly lead to poor model predictions.

**Annotation Task Definition:**

\begin{itemize}
\item \textbf{Task Type:} Bounding box object detection
\item \textbf{Classes:} car, bus, truck, two\_wheeler, others
\item \textbf{Annotation Tool:} CVAT, Label Studio, or LabelImg
\item \textbf{Output Format:} YOLO format or COCO JSON
\end{itemize}

**Annotation Guidelines:**

\begin{enumerate}
\item \textbf{Bounding Box Placement:}
   \begin{itemize}
   \item Draw tight bounding boxes around the visible part of the vehicle
   \item Include mirrors and visible parts, exclude shadows
   \item Box should be rectangular and axis-aligned
   \end{itemize}

\item \textbf{Occlusion Handling:}
   \begin{itemize}
   \item Annotate vehicles with $>$ 30\% visibility
   \item Ignore heavily occluded vehicles ($<$ 30\% visible)
   \item Mark partially visible vehicles at frame edges as "truncated" if tool supports
   \end{itemize}

\item \textbf{Small Objects:}
   \begin{itemize}
   \item Ignore vehicles smaller than 20 pixels in width
   \item Focus annotation effort on foreground and mid-ground vehicles
   \end{itemize}

\item \textbf{Class Assignment:}
   \begin{itemize}
   \item \texttt{car}: sedans, hatchbacks, SUVs, vans
   \item \texttt{bus}: city buses, coaches, minibuses
   \item \texttt{truck}: delivery trucks, lorries, trailers
   \item \texttt{two\_wheeler}: motorcycles, scooters, bicycles
   \item \texttt{others}: tractors, auto-rickshaws, specialty vehicles
   \end{itemize}

\item \textbf{Ambiguous Cases:}
   \begin{itemize}
   \item When unsure, consult lead annotator and update guidelines
   \item Maintain a visual reference sheet with examples
   \end{itemize}
\end{enumerate}

### 5.2 Annotation Workflow

**Team Structure:**

\begin{itemize}
\item Annotators: 5-8 team members
\item Reviewers: 2 senior annotators
\item Project Lead: 1 person for guidelines and conflict resolution
\end{itemize}

**Process:**

\begin{enumerate}
\item \textbf{Training Phase:}
   \begin{itemize}
   \item Train annotators on guidelines with 500 sample images
   \item Measure inter-annotator agreement (target: $>$ 95\% IoU overlap)
   \item Calibrate understanding through group review sessions
   \end{itemize}

\item \textbf{Production Annotation:}
   \begin{itemize}
   \item Distribute batches of 1000-2000 images per annotator
   \item Track progress daily via annotation tool dashboard
   \item Estimated throughput: 100-150 images per annotator per day
   \end{itemize}

\item \textbf{Quality Control:}
   \begin{itemize}
   \item Have 10\% of images labeled independently by two annotators
   \item Measure inter-annotator agreement using IoU metrics
   \item Reviewer spot-checks 5\% of all annotations weekly
   \item Flag and rework batches with $>$ 5\% error rate
   \end{itemize}

\item \textbf{Conflict Resolution:}
   \begin{itemize}
   \item Weekly meetings to discuss ambiguous cases
   \item Update guidelines document with clarifications
   \item Maintain changelog of guideline updates
   \end{itemize}
\end{enumerate}

### 5.3 Annotation Quality Metrics

\begin{table}
\begin{tabular}{|l|l|l|}
\hline
\textbf{Metric} & \textbf{Target} & \textbf{Action if Below} \\
\hline
Inter-annotator IoU & $>$ 95\% & Re-training \\
Annotation completeness & $>$ 98\% & Review batch \\
Class consistency & $>$ 97\% & Clarify guidelines \\
Reviewer approval rate & $>$ 95\% & Annotator feedback \\
\hline
\end{tabular}
\caption{Annotation quality targets}
\end{table}

### 5.4 Annotation Format

**YOLO Format Example:**

Each image has a corresponding `.txt` file:

0 0.516 0.342 0.125 0.087
1 0.723 0.451 0.231 0.156
0 0.234 0.567 0.098 0.076

Format: `class_id x_center_norm y_center_norm width_norm height_norm`

**COCO JSON Format Example:**

{
  "images": [...],
  "annotations": [
    {
      "id": 1,
      "image_id": 1001,
      "category_id": 1,
      "bbox": [120, 95, 340, 280],
      "area": 95200,
      "iscrowd": 0
    }
  ],
  "categories": [...]
}

### 5.5 Annotation Versioning

\begin{itemize}
\item Store annotations in version control (Git or DVC)
\item Tag versions: \texttt{annotations\_v1.0}, \texttt{annotations\_v1.1}, etc.
\item Track changes: guideline updates, class additions, re-annotations
\item Maintain traceability between annotation version and model version
\end{itemize}

---

## 6. Model Selection

### 6.1 Candidate Models

Model selection balances accuracy, latency, model size, and hardware constraints.

**Candidate Architecture Evaluation:**

\begin{table}
\begin{tabular}{|l|l|l|l|}
\hline
\textbf{Model} & \textbf{Pros} & \textbf{Cons} & \textbf{Suitability} \\
\hline
YOLOv5s & Fast, mature & Moderate size & High \\
YOLOv8n & Very fast, small & Lower accuracy & High \\
YOLOv8s & Balanced & Medium size & High \\
SSD-MobileNetV2 & CPU efficient & Lower accuracy & Medium \\
EfficientDet-D0 & Scalable & Complex export & Medium \\
Faster R-CNN & High accuracy & Too slow & Low \\
\hline
\end{tabular}
\caption{Model architecture comparison}
\end{table}

### 6.2 Selection Criteria

**Primary Criteria (Must Meet):**

\begin{enumerate}
\item \textbf{Latency:} Must achieve $\geq$ 15 FPS on Jetson Nano at $640 \times 384$ resolution
\item \textbf{Model Size:} Post-quantization size $\leq$ 80 MB for storage constraints
\item \textbf{Accuracy:} mAP@0.5 $\geq$ 85\% on validation set as baseline
\item \textbf{Memory:} GPU memory usage $\leq$ 2 GB, RAM $\leq$ 1 GB
\end{enumerate}

**Secondary Criteria (Nice to Have):**

\begin{itemize}
\item Mature training ecosystem and community support
\item Easy export to ONNX and TensorRT formats
\item Pre-trained weights available on COCO or similar datasets
\item Active development and bug fixes
\item Good documentation and examples
\end{itemize}

### 6.3 Benchmarking Methodology

**Baseline Benchmarking:**

\begin{enumerate}
\item Download pre-trained weights for each candidate model
\item Convert to ONNX format
\item Optimize with TensorRT (FP16 precision)
\item Measure inference time on Jetson Nano with sample images
\item Evaluate on a 1000-image validation subset
\item Compare accuracy vs latency tradeoffs
\end{enumerate}

**Benchmark Results Example:**

\begin{table}
\begin{tabular}{|l|r|r|r|r|}
\hline
\textbf{Model} & \textbf{mAP@0.5} & \textbf{Latency (ms)} & \textbf{FPS} & \textbf{Size (MB)} \\
\hline
YOLOv5s & 89.2\% & 48 & 20.8 & 28 \\
YOLOv8n & 86.5\% & 38 & 26.3 & 12 \\
YOLOv8s & 91.1\% & 52 & 19.2 & 44 \\
SSD-MobileNetV2 & 82.3\% & 65 & 15.4 & 24 \\
\hline
\end{tabular}
\caption{Benchmark results on Jetson Nano (TensorRT FP16)}
\end{table}

### 6.4 Final Selection Decision

**Selected Model: YOLOv8n (nano variant)**

**Justification:**

\begin{itemize}
\item \textbf{Performance:} Achieves 26.3 FPS on target hardware, exceeding 15 FPS requirement
\item \textbf{Accuracy:} 86.5\% mAP@0.5 on validation set meets baseline; expected to improve with fine-tuning
\item \textbf{Size:} 12 MB model size well within 80 MB constraint, leaving room for future enhancements
\item \textbf{Memory:} GPU memory usage 1.2 GB, RAM 650 MB - comfortable margins
\item \textbf{Ecosystem:} Excellent Ultralytics framework support, easy training pipeline
\item \textbf{Export:} Straightforward ONNX and TensorRT conversion
\item \textbf{Architecture:} One-stage detector simplifies deployment and reduces complexity
\end{itemize}

**Alternative Consideration:**

YOLOv8s provides 4.6% higher accuracy but at 1.36× latency. Selected YOLOv8n for better latency headroom, with plan to revisit if accuracy proves insufficient after fine-tuning.

---

## 7. Dataset Segregation

### 7.1 Splitting Strategy

Proper dataset splitting prevents data leakage and ensures unbiased model evaluation.

**Split Ratios:**

\begin{itemize}
\item \textbf{Training Set:} 70\% of annotated data
\item \textbf{Validation Set:} 15\% of annotated data
\item \textbf{Test Set:} 15\% of annotated data
\end{itemize}

**Stratification Principles:**

\begin{enumerate}
\item \textbf{Spatial Stratification:}
   \begin{itemize}
   \item Some junctions exclusively in training, some in validation, some in test
   \item Prevents the model from memorizing location-specific features
   \item Ensures generalization to new junctions
   \end{itemize}

\item \textbf{Temporal Stratification:}
   \begin{itemize}
   \item Each split contains similar distribution of time-of-day samples
   \item Balance morning, noon, evening, night across splits
   \end{itemize}

\item \textbf{Condition Stratification:}
   \begin{itemize}
   \item Balance weather conditions: sunny, cloudy, rain, fog
   \item Balance traffic density: low, medium, high
   \end{itemize}

\item \textbf{Class Balance:}
   \begin{itemize}
   \item Ensure each split has representative samples of all vehicle classes
   \item Address class imbalance through stratified sampling or oversampling
   \end{itemize}
\end{enumerate}

### 7.2 Implementation

**Split Script:**

python split_dataset.py \
  --manifest data_manifest.csv \
  --train_ratio 0.7 \
  --val_ratio 0.15 \
  --test_ratio 0.15 \
  --group_by junction_id \
  --stratify lighting,weather,traffic_level \
  --output_dir splits/ \
  --seed 42

**Output Files:**

\begin{itemize}
\item \texttt{train.txt}: List of training image paths
\item \texttt{val.txt}: List of validation image paths
\item \texttt{test.txt}: List of test image paths
\item \texttt{split\_statistics.json}: Detailed distribution statistics
\end{itemize}

### 7.3 Split Validation

**Distribution Analysis:**

\begin{table}
\begin{tabular}{|l|r|r|r|}
\hline
\textbf{Attribute} & \textbf{Train} & \textbf{Val} & \textbf{Test} \\
\hline
Total images & 59,500 & 12,750 & 12,750 \\
Day images & 41,650 (70\%) & 8,925 (70\%) & 8,925 (70\%) \\
Night images & 17,850 (30\%) & 3,825 (30\%) & 3,825 (30\%) \\
Sunny & 35,700 (60\%) & 7,650 (60\%) & 7,650 (60\%) \\
Rain & 11,900 (20\%) & 2,550 (20\%) & 2,550 (20\%) \\
\hline
\end{tabular}
\caption{Dataset split distribution example}
\end{table}

**Class Distribution per Split:**

\begin{table}
\begin{tabular}{|l|r|r|r|}
\hline
\textbf{Class} & \textbf{Train} & \textbf{Val} & \textbf{Test} \\
\hline
Car & 142,800 & 30,600 & 30,600 \\
Bus & 23,800 & 5,100 & 5,100 \\
Truck & 29,750 & 6,375 & 6,375 \\
Two-wheeler & 95,200 & 20,400 & 20,400 \\
Others & 11,900 & 2,550 & 2,550 \\
\hline
\end{tabular}
\caption{Object instance distribution across splits}
\end{table}

### 7.4 Data Leakage Prevention

**Checklist:**

\begin{itemize}
\item[$\square$] No overlap in junction IDs between train/val/test
\item[$\square$] No temporal leakage (consecutive frames in different splits)
\item[$\square$] Verified camera IDs are split-exclusive
\item[$\square$] Augmentation applied only during training, not on val/test
\item[$\square$] Preprocessing parameters derived only from training set
\end{itemize}

---

## 8. Model Training

### 8.1 Training Configuration

**Hyperparameters:**

\begin{table}
\begin{tabular}{|l|l|}
\hline
\textbf{Parameter} & \textbf{Value} \\
\hline
Epochs & 100 \\
Batch size & 32 \\
Input size & $640 \times 384$ \\
Initial learning rate & $1 \times 10^{-3}$ \\
Learning rate schedule & Cosine annealing \\
Optimizer & AdamW \\
Weight decay & $5 \times 10^{-4}$ \\
Warmup epochs & 3 \\
Early stopping patience & 15 epochs \\
Gradient clipping & 10.0 \\
\hline
\end{tabular}
\caption{Training hyperparameters}
\end{table}

**Augmentation During Training:**

\begin{itemize}
\item Mosaic augmentation (probability 1.0 for first 80\% of epochs)
\item Random horizontal flip (0.5)
\item HSV color jittering (hue 0.015, saturation 0.7, value 0.4)
\item Random translation ($\pm 10\%$)
\item Random scaling (0.5× to 1.5×)
\item Mixup augmentation (probability 0.1)
\end{itemize}

### 8.2 Training Procedure

**Step-by-Step Process:**

\begin{enumerate}
\item \textbf{Environment Setup:}
   \begin{itemize}
   \item Training hardware: NVIDIA A100 40GB or RTX 4090
   \item Docker container: \texttt{ultralytics/ultralytics:latest}
   \item Mount dataset directory and output directory
   \end{itemize}

\item \textbf{Initialize Model:}
   \begin{itemize}
   \item Load COCO-pretrained YOLOv8n weights
   \item Modify head to match 5 custom classes
   \item Freeze backbone for first 10 epochs (transfer learning)
   \end{itemize}

\item \textbf{Training Execution:}
   \begin{itemize}
   \item Monitor training on TensorBoard or Weights \& Biases
   \item Track metrics: training loss, validation mAP, precision, recall
   \item Save checkpoints every 10 epochs
   \item Early stopping based on validation mAP (patience 15 epochs)
   \end{itemize}

\item \textbf{Checkpointing:}
   \begin{itemize}
   \item Save best model (highest validation mAP)
   \item Save last checkpoint for resuming training
   \item Store hyperparameters and training configuration
   \end{itemize}
\end{enumerate}

**Training Command:**

yolo detect train \
  data=config/traffic_data.yaml \
  model=yolov8n.pt \
  imgsz=640 \
  epochs=100 \
  batch=32 \
  lr0=0.001 \
  optimizer=AdamW \
  weight_decay=0.0005 \
  project=runs/traffic_edge \
  name=yolov8n_junction_v1 \
  patience=15 \
  device=0 \
  workers=8

**Dataset Configuration (traffic_data.yaml):**

path: /data/traffic_dataset
train: train.txt
val: val.txt
test: test.txt

names:
  0: car
  1: bus
  2: truck
  3: two_wheeler
  4: others

### 8.3 Training Monitoring

**Key Metrics to Track:**

\begin{itemize}
\item Training loss (box, cls, dfl)
\item Validation mAP@0.5
\item Validation mAP@0.5:0.95
\item Per-class precision and recall
\item Learning rate schedule
\item GPU utilization and memory usage
\item Training throughput (images/sec)
\end{itemize}

**Example Training Logs:**

\begin{table}
\begin{tabular}{|r|r|r|r|r|}
\hline
\textbf{Epoch} & \textbf{Train Loss} & \textbf{Val mAP@0.5} & \textbf{Val mAP@0.5:0.95} & \textbf{Time (min)} \\
\hline
10 & 1.234 & 0.812 & 0.543 & 18 \\
30 & 0.876 & 0.887 & 0.621 & 18 \\
50 & 0.654 & 0.915 & 0.673 & 18 \\
70 & 0.523 & 0.924 & 0.689 & 18 \\
85 & 0.487 & 0.928 & 0.698 & 18 \\
\hline
\end{tabular}
\caption{Training progress snapshot}
\end{table}

### 8.4 Experiment Tracking

**Versioning and Reproducibility:**

\begin{itemize}
\item Log all hyperparameters to MLflow or W\&B
\item Track random seeds for reproducibility
\item Version control training scripts with Git
\item Tag trained models with commit hash and timestamp
\item Store training artifacts: logs, configs, tensorboard events
\end{itemize}

**Model Card Template:**

\begin{itemize}
\item Model name: yolov8n\_junction\_v1
\item Training date: 2026-03-15
\item Dataset version: annotations\_v1.2
\item Best validation mAP@0.5: 92.8\%
\item Training duration: 28 hours
\item Hardware: NVIDIA A100 40GB
\item Final checkpoint: \texttt{best.pt} (12.4 MB)
\end{itemize}

---

## 9. Model Evaluation

### 9.1 Quantitative Metrics

**Primary Detection Metrics:**

\begin{table}
\begin{tabular}{|l|r|}
\hline
\textbf{Metric} & \textbf{Value} \\
\hline
mAP@0.5 IoU & 92.3\% \\
mAP@0.5:0.95 IoU & 69.8\% \\
Precision & 91.5\% \\
Recall & 89.7\% \\
F1-Score & 90.6\% \\
\hline
\end{tabular}
\caption{Overall evaluation metrics on test set}
\end{table}

**Per-Class Performance:**

\begin{table}
\begin{tabular}{|l|r|r|r|r|}
\hline
\textbf{Class} & \textbf{mAP@0.5} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} \\
\hline
Car & 94.5\% & 93.2\% & 92.1\% & 92.6\% \\
Bus & 90.1\% & 91.5\% & 88.3\% & 89.9\% \\
Truck & 89.7\% & 88.9\% & 87.5\% & 88.2\% \\
Two-wheeler & 91.0\% & 90.3\% & 89.8\% & 90.0\% \\
Others & 82.4\% & 80.7\% & 78.9\% & 79.8\% \\
\hline
\end{tabular}
\caption{Per-class evaluation results}
\end{table}

### 9.2 Scenario-Based Evaluation

**Performance by Time of Day:**

\begin{table}
\begin{tabular}{|l|r|r|r|}
\hline
\textbf{Condition} & \textbf{mAP@0.5} & \textbf{Samples} & \textbf{Status} \\
\hline
Daytime & 93.8\% & 8,925 & ✓ Pass (target 90\%) \\
Dawn/Dusk & 89.2\% & 1,275 & ✓ Pass \\
Nighttime & 87.5\% & 3,825 & ✓ Pass (target 80\%) \\
\hline
\end{tabular}
\caption{Performance by lighting condition}
\end{table}

**Performance by Weather:**

\begin{table}
\begin{tabular}{|l|r|r|}
\hline
\textbf{Weather} & \textbf{mAP@0.5} & \textbf{Samples} \\
\hline
Sunny & 94.1\% & 7,650 \\
Cloudy & 92.5\% & 2,550 \\
Rain & 88.3\% & 2,040 \\
Fog & 83.7\% & 510 \\
\hline
\end{tabular}
\caption{Performance by weather condition}
\end{table}

**Performance by Traffic Density:**

\begin{table}
\begin{tabular}{|l|r|r|}
\hline
\textbf{Traffic Level} & \textbf{mAP@0.5} & \textbf{Notes} \\
\hline
Low & 94.8\% & Clear visibility, fewer occlusions \\
Medium & 92.1\% & Balanced scenario \\
High & 88.6\% & More occlusions, overlapping vehicles \\
\hline
\end{tabular}
\caption{Performance by traffic density}
\end{table}

### 9.3 Inference Performance on Target Hardware

**Latency Measurement on Jetson Nano:**

\begin{table}
\begin{tabular}{|l|r|}
\hline
\textbf{Metric} & \textbf{Value} \\
\hline
Average inference time & 38 ms/frame \\
Throughput & 26.3 FPS \\
P50 latency & 36 ms \\
P95 latency & 45 ms \\
P99 latency & 52 ms \\
\hline
\end{tabular}
\caption{Latency on Jetson Nano with TensorRT FP16}
\end{table}

**Resource Utilization:**

\begin{table}
\begin{tabular}{|l|r|r|}
\hline
\textbf{Resource} & \textbf{Usage} & \textbf{Target} \\
\hline
GPU utilization & 82\% & $\leq$ 85\% \\
CPU utilization & 45\% & $\leq$ 70\% \\
GPU memory & 1.2 GB & $\leq$ 2 GB \\
System RAM & 650 MB & $\leq$ 1 GB \\
Power consumption & 8.2 W & $\leq$ 10 W \\
\hline
\end{tabular}
\caption{Resource utilization on Jetson Nano}
\end{table}

### 9.4 Qualitative Evaluation

**Visual Inspection:**

\begin{itemize}
\item Overlay bounding boxes and class labels on test videos
\item Review challenging scenarios: night, rain, occlusions, small objects
\item Identify systematic errors: confusion between car and truck, missed small two-wheelers
\item Analyze false positives: shadows misclassified, reflections, distant objects
\item Analyze false negatives: highly occluded vehicles, edge-of-frame vehicles
\end{itemize}

**Edge Cases and Failure Modes:**

\begin{enumerate}
\item \textbf{Heavy rain with camera water droplets:} Detection accuracy drops to 79\%
\item \textbf{Strong glare/sunlight:} Overexposed regions cause missed detections
\item \textbf{Camera shake/vibration:} Motion blur reduces detection confidence
\item \textbf{Partial occlusions:} Vehicles behind trees or poles sometimes missed
\item \textbf{Night with vehicle headlights:} Glare from headlights causes false positives
\end{enumerate}

### 9.5 Confusion Matrix Analysis

**Confusion Matrix (Simplified):**

\begin{table}
\begin{tabular}{|l|r|r|r|r|r|}
\hline
\textbf{True / Pred} & \textbf{Car} & \textbf{Bus} & \textbf{Truck} & \textbf{Two-w} & \textbf{Others} \\
\hline
Car & 28,950 & 120 & 340 & 95 & 95 \\
Bus & 85 & 4,590 & 320 & 10 & 95 \\
Truck & 280 & 190 & 5,580 & 15 & 110 \\
Two-wheeler & 150 & 5 & 20 & 18,310 & 115 \\
Others & 180 & 45 & 85 & 120 & 2,120 \\
\hline
\end{tabular}
\caption{Confusion matrix on test set}
\end{table}

**Key Insights:**

\begin{itemize}
\item Most confusion between car and truck (similar shape at distance)
\item Bus occasionally confused with truck (similar size)
\item Two-wheeler class has good separation
\item "Others" class has lower precision due to diverse sub-types
\end{itemize}

### 9.6 Acceptance Decision

**Acceptance Criteria Review:**

\begin{itemize}
\item[$\checkmark$] mAP@0.5 $\geq$ 90\% (day): Achieved 93.8\%
\item[$\checkmark$] mAP@0.5 $\geq$ 80\% (night): Achieved 87.5\%
\item[$\checkmark$] Latency $\leq$ 500 ms: Achieved 38 ms average
\item[$\checkmark$] Throughput $\geq$ 15 FPS: Achieved 26.3 FPS
\item[$\checkmark$] GPU usage $\leq$ 85\%: Achieved 82\%
\item[$\checkmark$] CPU usage $\leq$ 70\%: Achieved 45\%
\end{itemize}

**Decision: Model ACCEPTED for deployment to staging environment.**

---

## 10. Model Compilation and Quantization for Target

### 10.1 Export to ONNX

ONNX serves as an intermediate format for cross-platform deployment.

**Export Command:**

yolo export \
  model=best.pt \
  format=onnx \
  imgsz=640,384 \
  simplify=True \
  opset=12 \
  dynamic=False

**ONNX Validation:**

\begin{itemize}
\item Verify ONNX model structure using Netron visualization
\item Run inference with ONNX Runtime on validation subset
\item Compare outputs with PyTorch model (numerical accuracy within $10^{-5}$)
\item Measure ONNX Runtime performance baseline
\end{itemize}

### 10.2 TensorRT Conversion and Optimization

TensorRT provides optimized inference for NVIDIA GPUs on Jetson platforms.

**FP16 Conversion:**

/usr/src/tensorrt/bin/trtexec \
  --onnx=best.onnx \
  --saveEngine=best_fp16.engine \
  --fp16 \
  --workspace=2048 \
  --shapes=input:1x3x640x384 \
  --verbose

**FP16 Benefits:**

\begin{itemize}
\item 2× faster inference compared to FP32
\item 50\% reduced memory footprint
\item Minimal accuracy loss ($<$ 0.5\% mAP drop)
\item Native support on Jetson Nano Maxwell GPU
\end{itemize}

### 10.3 INT8 Quantization (Optional)

INT8 quantization further reduces model size and increases speed at the cost of some accuracy.

**Calibration Dataset:**

\begin{itemize}
\item Select 500-1000 representative images from training set
\item Ensure diversity: day/night, weather, traffic density
\item Save as calibration batch for TensorRT
\end{itemize}

**INT8 Conversion:**

/usr/src/tensorrt/bin/trtexec \
  --onnx=best.onnx \
  --saveEngine=best_int8.engine \
  --int8 \
  --calib=calibration.cache \
  --workspace=2048 \
  --shapes=input:1x3x640x384

**INT8 Evaluation:**

\begin{table}
\begin{tabular}{|l|r|r|r|}
\hline
\textbf{Precision} & \textbf{mAP@0.5} & \textbf{FPS} & \textbf{Size (MB)} \\
\hline
FP32 (baseline) & 92.3\% & 13.2 & 24.8 \\
FP16 & 91.9\% & 26.3 & 12.4 \\
INT8 & 90.1\% & 34.5 & 6.2 \\
\hline
\end{tabular}
\caption{Precision comparison}
\end{table}

**Decision:**

INT8 provides 31\% speed improvement but 2.2\% accuracy loss. Since FP16 already meets performance targets with minimal accuracy loss, **selected FP16 for deployment**.

### 10.4 Benchmarking on Target Hardware

**Benchmark Script:**

python benchmark.py \
  --engine best_fp16.engine \
  --input test_images/ \
  --iterations 1000 \
  --warmup 50 \
  --output benchmark_report.json

**Benchmark Results:**

\begin{table}
\begin{tabular}{|l|r|}
\hline
\textbf{Metric} & \textbf{Value} \\
\hline
Mean latency & 38.2 ms \\
Std deviation & 3.1 ms \\
P50 latency & 36.8 ms \\
P95 latency & 44.7 ms \\
P99 latency & 51.3 ms \\
Throughput & 26.3 FPS \\
GPU memory & 1,180 MB \\
CPU memory & 645 MB \\
GPU utilization & 82\% \\
CPU utilization & 45\% \\
Power draw & 8.2 W \\
\hline
\end{tabular}
\caption{TensorRT FP16 benchmark on Jetson Nano}
\end{table}

### 10.5 Model Packaging

**Deployment Package Contents:**

\begin{itemize}
\item \texttt{best\_fp16.engine}: TensorRT engine file
\item \texttt{config.yaml}: Model configuration (input size, classes, thresholds)
\item \texttt{labels.txt}: Class names mapping
\item \texttt{preprocessing.py}: Input preprocessing code
\item \texttt{postprocessing.py}: NMS and output parsing code
\item \texttt{README.md}: Model card and usage instructions
\end{itemize}

**Model Version Tag:** `traffic-vehicle-detection-yolov8n-v1.0-fp16-jetson`

---

## 11. Deployment and Support Mechanism

### 11.1 Deployment Architecture

**Edge Device Components:**

\begin{enumerate}
\item \textbf{Video Capture Module:}
   \begin{itemize}
   \item GStreamer pipeline for RTSP stream ingestion
   \item Frame buffering and preprocessing
   \item Multi-camera support (up to 4 concurrent streams)
   \end{itemize}

\item \textbf{Inference Engine:}
   \begin{itemize}
   \item TensorRT runtime for model execution
   \item Batch processing for efficiency
   \item Asynchronous inference pipeline
   \end{itemize}

\item \textbf{Postprocessing Module:}
   \begin{itemize}
   \item Non-Maximum Suppression (NMS)
   \item Vehicle counting logic per lane
   \item Congestion score calculation
   \item Stopped vehicle detection
   \end{itemize}

\item \textbf{API Server:}
   \begin{itemize}
   \item REST API for health checks and statistics
   \item Endpoints: \texttt{/health}, \texttt{/stats}, \texttt{/config}
   \item Authentication with API tokens
   \end{itemize}

\item \textbf{Data Sync Agent:}
   \begin{itemize}
   \item MQTT client for cloud communication
   \item Local cache during network outages
   \item Automatic retry and sync mechanisms
   \end{itemize}

\item \textbf{OTA Update Client:}
   \begin{itemize}
   \item Secure update mechanism (signed packages)
   \item Rollback capability on failure
   \item Update scheduling during low-traffic periods
   \end{itemize}
\end{enumerate}

**Central System Components:**

\begin{itemize}
\item \textbf{Message Broker:} MQTT broker (Eclipse Mosquitto) or Kafka for edge-to-cloud messaging
\item \textbf{Database:} TimescaleDB for time-series traffic data
\item \textbf{Monitoring:} Prometheus for metrics collection, Grafana for dashboards
\item \textbf{Analytics Platform:} Apache Spark for historical data analysis
\item \textbf{Configuration Server:} Centralized config management and distribution
\item \textbf{OTA Server:} Container registry and update orchestration
\end{itemize}

### 11.2 Containerization and Packaging

**Docker Image Structure:**

FROM nvcr.io/nvidia/l4t-ml:r32.7.1-py3

# Install dependencies
RUN apt-get update && apt-get install -y \
    libgstreamer1.0-0 \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    python3-pip

# Copy application code
COPY app/ /app/
COPY models/ /models/
COPY config/ /config/

# Install Python dependencies
RUN pip3 install -r /app/requirements.txt

# Set entrypoint
WORKDIR /app
ENTRYPOINT ["python3", "main.py"]

**Image Versioning:**

\begin{itemize}
\item Semantic versioning: \texttt{traffic-edge-vision:1.0.0}
\item Tags: \texttt{latest}, \texttt{stable}, \texttt{1.0.0}, \texttt{1.0.0-jetson-nano}
\item Image size: 2.8 GB (includes base OS, CUDA, TensorRT, application)
\end{itemize}

### 11.3 Deployment Procedure

**Staging Environment:**

\begin{enumerate}
\item Deploy to lab Jetson Nano with simulated RTSP streams
\item Run automated integration tests
\item Perform 72-hour soak test monitoring:
   \begin{itemize}
   \item Memory leaks (RSS, GPU memory over time)
   \item CPU/GPU utilization trends
   \item Frame drop rate
   \item Detection accuracy spot checks
   \end{itemize}
\item Validate OTA update and rollback mechanisms
\end{enumerate}

**Pilot Deployment:**

\begin{enumerate}
\item Select 2-3 representative junctions for pilot
\item Deploy containers to edge devices
\item Configure camera RTSP URLs and lane definitions
\item Run in parallel with existing system for validation
\item Compare automated counts with manual counts daily
\item Monitor alert accuracy and false positive rate
\item Duration: 2 weeks
\end{enumerate}

**Production Rollout:**

\begin{enumerate}
\item \textbf{Canary Deployment:}
   \begin{itemize}
   \item Week 1: 10\% of junctions (5 locations)
   \item Week 2: 30\% of junctions (15 locations)
   \item Week 3-4: 60\% of junctions (30 locations)
   \item Week 5-6: 100\% rollout (50 locations)
   \end{itemize}

\item \textbf{Rollout Criteria (Go/No-Go):**
   \begin{itemize}
   \item Zero critical bugs in current batch
   \item System uptime $\geq$ 99\% in previous batch
   \item No more than 2 support tickets per junction per week
   \item Stakeholder approval from traffic operations team
   \end{itemize}

\item \textbf{Rollback Plan:}
   \begin{itemize}
   \item Maintain previous stable version on all devices
   \item Automated health checks every 5 minutes
   \item Automatic rollback if health check fails 3 consecutive times
   \item Manual rollback via central command
   \end{itemize}
\end{enumerate}

### 11.4 Monitoring and Observability

**System Health Metrics:**

\begin{itemize}
\item \textbf{Availability:} Device uptime, application uptime
\item \textbf{Performance:} FPS per camera, latency per frame, queue backlog
\item \textbf{Resources:} CPU \%, GPU \%, RAM usage, disk usage
\item \textbf{Network:} MQTT connection status, packet loss, bandwidth usage
\item \textbf{Errors:} Camera connection failures, inference errors, crash count
\end{itemize}

**AI Model Metrics:**

\begin{itemize}
\item Detection count per camera per hour
\item Average confidence scores
\item Distribution of detected classes
\item Alert frequency (congestion, stopped vehicles)
\item Concept drift indicators (distribution changes)
\end{itemize}

**Alerting Rules:**

\begin{table}
\begin{tabular}{|l|l|l|}
\hline
\textbf{Alert} & \textbf{Condition} & \textbf{Severity} \\
\hline
Device offline & No heartbeat for 5 min & Critical \\
High latency & Avg latency $>$ 800 ms & Warning \\
Low FPS & FPS $<$ 10 for 10 min & Warning \\
Camera failure & RTSP error for 3 min & High \\
GPU overheating & GPU temp $>$ 80°C & High \\
Disk full & Disk usage $>$ 90\% & Warning \\
Model crash & App restart $>$ 3 times/hour & Critical \\
\hline
\end{tabular}
\caption{Alerting thresholds}
\end{table}

**Grafana Dashboard:**

\begin{itemize}
\item System overview: map with junction status (green/yellow/red)
\item Per-junction detailed view: FPS, latency, detection counts
\item Historical trends: traffic patterns, alert frequency
\item Fleet-wide aggregation: total uptime, average performance
\end{itemize}

### 11.5 Support Mechanism and Materials

**Operator Manual:**

\begin{enumerate}
\item \textbf{System Overview}
   \begin{itemize}
   \item Architecture diagram with component descriptions
   \item Network topology and connectivity requirements
   \item Hardware specifications and deployment locations
   \end{itemize}

\item \textbf{Standard Operating Procedures}
   \begin{itemize}
   \item How to check system status via CLI and Web UI
   \item How to start/stop/restart services
   \item How to verify camera connectivity (RTSP test)
   \item How to view live detections and logs
   \item How to update configuration files
   \end{itemize}

\item \textbf{Configuration Management}
   \begin{itemize}
   \item Editing \texttt{config.yaml} for camera URLs, detection thresholds
   \item Lane definition and region-of-interest configuration
   \item Adjusting alert parameters (congestion threshold, stopped vehicle timeout)
   \end{itemize}
\end{enumerate}

**Troubleshooting Guide:**

\begin{table}
\begin{tabular}{|p{3cm}|p{4cm}|p{5cm}|}
\hline
\textbf{Issue} & \textbf{Possible Cause} & \textbf{Resolution} \\
\hline
No detections visible & Camera offline, wrong RTSP URL & Check RTSP with VLC, verify URL in config \\
High CPU usage & Too many concurrent streams & Reduce camera count or upgrade hardware \\
Low FPS & Model not using GPU & Check TensorRT engine, verify CUDA availability \\
MQTT disconnected & Network issue, broker down & Check network, restart MQTT service \\
Container won't start & Config error, missing model & Check logs: \texttt{docker logs container\_id} \\
\hline
\end{tabular}
\caption{Common troubleshooting scenarios}
\end{table}

**Detailed Troubleshooting Steps:**

\begin{enumerate}
\item \textbf{RTSP Connection Failures:}
   \begin{itemize}
   \item Verify camera is powered and accessible on network
   \item Test RTSP stream: \texttt{ffplay rtsp://camera\_url}
   \item Check firewall rules and network policies
   \item Verify credentials if RTSP requires authentication
   \end{itemize}

\item \textbf{High Latency/Low FPS:}
   \begin{itemize}
   \item Check GPU utilization: \texttt{tegrastats} on Jetson
   \item Review TensorRT engine precision (FP32/FP16)
   \item Reduce camera resolution if needed
   \item Check for thermal throttling
   \end{itemize}

\item \textbf{No Detections Output:}
   \begin{itemize}
   \item Verify model file exists at expected path
   \item Check confidence threshold settings (may be too high)
   \item Review preprocessing (incorrect normalization)
   \item Inspect input frames for corruption
   \end{itemize}
\end{enumerate}

**Update and Rollback Guide:**

\begin{enumerate}
\item \textbf{OTA Update Process:}
   \begin{itemize}
   \item Updates triggered from central server
   \item Device downloads new container image
   \item Health check performed before switching
   \item Automatic rollback if health check fails
   \end{itemize}

\item \textbf{Manual Update Steps:}
   # Pull new image
   docker pull registry.company.com/traffic-edge-vision:1.1.0
   
   # Stop current container
   docker stop traffic-app
   
   # Start new version
   docker run -d --name traffic-app-new \
     --runtime nvidia --network host \
     -v /data:/data \
     registry.company.com/traffic-edge-vision:1.1.0
   
   # Verify health
   curl http://localhost:8080/health

\item \textbf{Rollback Procedure:}
   # Stop current version
   docker stop traffic-app-new
   
   # Start previous stable version
   docker start traffic-app
   
   # Verify rollback success
   curl http://localhost:8080/health
\end{enumerate}

**Training Materials:**

\begin{enumerate}
\item \textbf{Slide Deck:} "Edge Vehicle Detection System - Operations Guide"
   \begin{itemize}
   \item System overview and benefits (5 slides)
   \item Architecture and components (8 slides)
   \item Daily operations and monitoring (10 slides)
   \item Troubleshooting common issues (7 slides)
   \item Q\&A and contact information (3 slides)
   \end{itemize}

\item \textbf{Video Tutorials:} (5-10 minute videos)
   \begin{itemize}
   \item Video 1: Installing and configuring edge device
   \item Video 2: Viewing live detections via Web UI
   \item Video 3: Reading Grafana dashboards and metrics
   \item Video 4: Troubleshooting camera connectivity issues
   \item Video 5: Performing OTA updates
   \end{itemize}

\item \textbf{FAQ Document:}
   \begin{itemize}
   \item Q: What happens during network outage? A: Data cached locally, synced when online
   \item Q: How accurate is the system? A: 92\% mAP overall, validated against manual counts
   \item Q: Can we add more cameras? A: Yes, up to 4 per junction with current hardware
   \item Q: How often are models updated? A: Quarterly, with 2-week pilot before rollout
   \end{itemize}
\end{enumerate}

**Handover Artifacts:**

\begin{enumerate}
\item \textbf{Source Code Repository:}
   \begin{itemize}
   \item GitLab repository with full source code
   \item Branching model: \texttt{main}, \texttt{develop}, feature branches
   \item CI/CD pipelines for automated testing and deployment
   \item README with setup and contribution guidelines
   \end{itemize}

\item \textbf{Model Cards:}
   \begin{itemize}
   \item Model name and version
   \item Training data characteristics and biases
   \item Performance metrics and limitations
   \item Intended use and out-of-scope applications
   \item Ethical considerations and fairness analysis
   \end{itemize}

\item \textbf{Compliance Documentation:}
   \begin{itemize}
   \item Security audit report and penetration test results
   \item Data privacy impact assessment
   \item ISO 27001 compliance checklist
   \item Incident response plan
   \end{itemize}

\item \textbf{Maintenance Plan:}
   \begin{itemize}
   \item Monthly: Review alert logs, check for anomalies
   \item Quarterly: Model retraining with new data
   \item Semi-annually: Hardware health check and cleaning
   \item Annually: Full system audit and capacity planning
   \end{itemize}
\end{enumerate}

### 11.6 Incident Management

**Incident Response Workflow:**

\begin{enumerate}
\item \textbf{Detection:} Alert triggered via monitoring system or user report
\item \textbf{Triage:} On-call engineer assesses severity (P0/P1/P2/P3)
\item \textbf{Investigation:} Review logs, metrics, reproduce issue
\item \textbf{Mitigation:} Apply temporary fix or rollback
\item \textbf{Resolution:} Implement permanent fix, deploy update
\item \textbf{Post-Mortem:} Document root cause, prevention measures, lessons learned
\end{enumerate}

**Severity Levels:**

\begin{table}
\begin{tabular}{|l|l|l|}
\hline
\textbf{Severity} & \textbf{Description} & \textbf{Response Time} \\
\hline
P0 - Critical & System-wide outage & 15 minutes \\
P1 - High & Major functionality broken & 1 hour \\
P2 - Medium & Degraded performance & 4 hours \\
P3 - Low & Minor issue, workaround exists & 24 hours \\
\hline
\end{tabular}
\caption{Incident severity levels}
\end{table}

**On-Call Rotation:**

\begin{itemize}
\item 24/7 on-call coverage with primary and secondary engineers
\item Weekly rotation schedule
\item Escalation path: On-call → Team Lead → Engineering Manager
\item Post-incident review within 48 hours of resolution
\end{itemize}

---

## 12. Template Checklist for New Edge Projects

Use this checklist to ensure all critical steps are completed for any edge computing project.

### Phase 1: Problem Definition and Planning

\begin{itemize}
\item[$\square$] Business objective and value proposition clearly defined
\item[$\square$] Stakeholders identified and requirements gathered
\item[$\square$] Success criteria (KPIs) established and agreed upon
\item[$\square$] Hardware constraints documented (compute, memory, power, cost)
\item[$\square$] Network and connectivity constraints understood
\item[$\square$] Timeline and milestones defined
\item[$\square$] Budget allocated for hardware, cloud, personnel
\end{itemize}

### Phase 2: Requirements and Architecture

\begin{itemize}
\item[$\square$] Functional requirements documented and approved
\item[$\square$] Non-functional requirements (performance, security, reliability) defined
\item[$\square$] System architecture designed and reviewed
\item[$\square$] Technology stack selected (frameworks, languages, tools)
\item[$\square$] Data flow and pipeline architecture documented
\item[$\square$] Security and privacy requirements addressed
\end{itemize}

### Phase 3: Data Management

\begin{itemize}
\item[$\square$] Data sources identified and access permissions obtained
\item[$\square$] Data collection strategy defined (quantity, diversity, storage)
\item[$\square$] Data storage and retention policies established
\item[$\square$] Data preprocessing pipeline implemented and tested
\item[$\square$] Data quality validation procedures in place
\end{itemize}

### Phase 4: Annotation and Labeling

\begin{itemize}
\item[$\square$] Annotation guidelines written and reviewed
\item[$\square$] Annotation tools selected and configured
\item[$\square$] Annotator team trained and calibrated
\item[$\square$] Quality control process established (inter-annotator agreement)
\item[$\square$] Annotation versioning and tracking implemented
\end{itemize}

### Phase 5: Model Development

\begin{itemize}
\item[$\square$] Candidate models evaluated against constraints
\item[$\square$] Baseline benchmarks performed on target hardware
\item[$\square$] Best model architecture selected with justification
\item[$\square$] Train/validation/test splits properly defined and implemented
\item[$\square$] No data leakage between splits verified
\end{itemize}

### Phase 6: Training and Evaluation

\begin{itemize}
\item[$\square$] Training experiments tracked with configs, hyperparameters, metrics
\item[$\square$] Best model selected based on validation performance
\item[$\square$] Model evaluated on test set with comprehensive metrics
\item[$\square$] Scenario-based evaluation performed (day/night, weather, etc.)
\item[$\square$] Qualitative analysis (visual inspection, edge cases) completed
\item[$\square$] Model meets all acceptance criteria
\end{itemize}

### Phase 7: Optimization and Compilation

\begin{itemize}
\item[$\square$] Model exported to intermediate format (ONNX)
\item[$\square$] Model optimized for target hardware (TensorRT, NNAPI, OpenVINO)
\item[$\square$] Quantization evaluated (FP16, INT8) with accuracy-speed tradeoff
\item[$\square$] Final model configuration selected
\item[$\square$] Latency and resource usage measured on actual target hardware
\item[$\square$] Model packaging and versioning completed
\end{itemize}

### Phase 8: Deployment and Integration

\begin{itemize}
\item[$\square$] Application containerized (Docker) with all dependencies
\item[$\square$] Configuration management implemented (YAML/JSON)
\item[$\square$] Staging environment testing completed successfully
\item[$\square$] Pilot deployment (2-3 locations) executed
\item[$\square$] Pilot results validated against ground truth
\item[$\square$] Production rollout plan defined (canary deployment)
\item[$\square$] Rollback mechanism tested and ready
\end{itemize}

### Phase 9: Monitoring and Support

\begin{itemize}
\item[$\square$] Monitoring and alerting configured (Prometheus, Grafana)
\item[$\square$] Health check endpoints implemented
\item[$\square$] Logging and log aggregation set up
\item[$\square$] Dashboards created for operators and stakeholders
\item[$\square$] Runbooks and troubleshooting guides written
\item[$\square$] Operator training conducted
\item[$\square$] Incident management process defined
\item[$\square$] On-call rotation and escalation path established
\end{itemize}

### Phase 10: Documentation and Handover

\begin{itemize}
\item[$\square$] System architecture documentation completed
\item[$\square$] Operator manual written and reviewed
\item[$\square$] Developer documentation (code, APIs) completed
\item[$\square$] Training materials prepared (slides, videos, FAQs)
\item[$\square$] Model cards documenting training data, performance, limitations
\item[$\square$] Security and compliance documentation finalized
\item[$\square$] Maintenance plan and schedule defined
\item[$\square$] Formal handover to operations team completed
\end{itemize}

---

## Conclusion

This document provides a comprehensive, professional template for edge computing AI/ML projects. By following these structured steps—from problem statement analysis through deployment and support—teams can systematically build robust, production-ready edge AI solutions.

**Key Success Factors:**

\begin{itemize}
\item \textbf{Clear problem definition:} Well-defined objectives and success criteria guide all technical decisions
\item \textbf{High-quality data:} Comprehensive data collection and rigorous annotation are foundational
