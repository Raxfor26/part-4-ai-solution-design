# AI Solution Design Report
## Part 4 — Business Problem Solving with AI

**Domain:** Healthcare | **AI Task:** Image Classification + Anomaly Detection  
**Model:** EfficientNet-B4 (Transfer Learning) | **Marks:** 25

---

## Task 1: Business Domain — Healthcare

**Selected Domain:** Healthcare — Ophthalmology (Retinal Disease Screening)

Healthcare is one of the most transformative domains for AI adoption. It generates vast volumes of clinical imaging and patient data that are difficult to analyse at scale by human specialists alone.

This solution focuses on **Diabetic Retinopathy (DR)** — a diabetes complication that damages retinal blood vessels and is the **leading cause of preventable blindness** among working-age adults globally.

### Why Healthcare?
- Over **530 million people** worldwide live with diabetes; all are at risk of DR
- DR is **fully treatable** when detected early, yet over **50% of cases go undetected**
- A global **shortage of ophthalmologists** (especially in rural/developing regions) makes manual screening impossible at the required scale
- Retinal fundus photography provides a structured, standardised image input — ideal for deep learning classification

---

## Task 2: Business Problem Definition

### What Problem is Being Solved?

Diabetic Retinopathy (DR) progresses silently through five severity stages:

| Grade | Stage | Description |
|---|---|---|
| 0 | No DR | No visible abnormalities |
| 1 | Mild | Micro-aneurysms only |
| 2 | Moderate | More than mild; less than severe abnormalities |
| 3 | Severe | 20+ haemorrhages, venous beading, or IRMA in any quadrant |
| 4 | Proliferative DR | Neovascularisation or vitreous/pre-retinal haemorrhage |

Without regular screening, patients reach Grade 3 or 4 before diagnosis — at which point treatment is far more complex and vision loss may already be permanent.

### Who Are the Stakeholders?

| Stakeholder | Role | Pain Point |
|---|---|---|
| Diabetic Patients | Primary beneficiary | No access to regular eye screening; late-stage detection |
| Ophthalmologists | Medical reviewers | Overwhelmed caseloads; repetitive screening tasks |
| Primary Care Physicians | Referral agents | Lack tools to identify at-risk patients early |
| Hospitals / Clinics | System operators | High cost of specialist consultations; long waiting lists |
| Health Insurers | Payers | High treatment costs due to late-stage disease coverage |
| Government Health Depts. | Policy & funding | Need scalable, low-cost public health screening programs |

### Current Manual Process

1. Diabetic patient visits a clinic for routine check-up
2. Physician refers patient to an ophthalmologist for retinal examination
3. A fundus camera captures retinal photographs of both eyes
4. Ophthalmologist manually inspects images for DR signs (micro-aneurysms, haemorrhages, exudates, neovascularisation)
5. A severity grade is manually assigned
6. Treatment plan and follow-up scheduled — patient waits days to weeks for results

### Limitations of the Current Process

| Limitation | Detail |
|---|---|
| **Specialist Shortage** | Global shortage of ophthalmologists; impossible to screen all 530M diabetics |
| **Slow Turnaround** | 2–4 week wait time in public hospitals in developing countries |
| **Inconsistency** | Inter-grader variability up to 30% for borderline cases (Mild vs Moderate) |
| **High Cost** | $200–$400 per patient; prohibitive for large population screening |
| **Poor Accessibility** | Rural patients travel 100+ km for a single specialist consultation |
| **Manual Scale Limit** | One ophthalmologist can grade ~40–60 images per day; insufficient for population-level need |

---

## Task 3: AI Task Type

### Primary Task: Multi-class Image Classification

The core AI problem is classifying retinal fundus photographs into one of **5 DR severity grades** (Classes 0 through 4).

- **Input:** High-resolution retinal fundus image (RGB, resized to 380×380 px)
- **Output:** Predicted severity grade [0, 1, 2, 3, 4]

### Secondary Task: Anomaly Detection

An Autoencoder-based anomaly detection module flags:
- Images outside the training distribution (rare co-morbidities such as glaucoma or macular degeneration)
- Poor-quality photographs (blurry, under-exposed, incorrectly focused)

These are routed to a mandatory human ophthalmologist review queue rather than generating an automated grade.

### Why These Task Types Are Suitable

- Retinal fundus photography produces consistent, structured image formats — ideal for CNN-based classification
- The five severity classes are **clinically established and well-labelled** in large public benchmark datasets
- CNN image classifiers have already demonstrated **ophthalmologist-level accuracy** (AUC > 0.97) in published clinical studies (Gulshan et al., Google 2016; Ting et al., 2017)
- Anomaly detection provides a critical **patient safety net** for cases outside the model's training scope
- The ordinal nature of DR grades (0 < 1 < 2 < 3 < 4) means severity ordering can be exploited using ordinal loss functions for improved accuracy

---

## Task 4: Data Requirement Plan

### Type of Data Required

| Data Type | Format | Structured / Unstructured | Description |
|---|---|---|---|
| Retinal Fundus Images | JPEG / PNG | Unstructured | High-resolution photographs of the retina (2000×2000+ px) |
| DR Severity Labels | Integer (0–4) | Structured | Ground-truth grades assigned by certified ophthalmologists |
| Patient Demographics | CSV / EHR | Structured | Age, diabetes duration, HbA1c levels, blood pressure |
| Image Quality Scores | Float (0–1) | Structured | Gradability score — whether image is clinically usable |
| Laterality | Binary (L/R) | Structured | Which eye (Left or Right) the image belongs to |

### Input Features and Target Variable

- **Input Features:** Raw retinal fundus image (RGB, 3 channels) resized to 380×380 px + optional metadata (patient age, HbA1c, diabetes duration)
- **Target Variable:** DR Severity Grade — integer class label [0, 1, 2, 3, 4]

### Benchmark Datasets Available

| Dataset | Images | Source | Notes |
|---|---|---|---|
| EyePACS | 88,702 | Kaggle DR Competition | Large-scale; US clinical images |
| APTOS 2019 | 3,662 | Kaggle Competition | Indian clinical setting |
| Messidor-2 | 1,748 | ADCIS / French hospitals | High-quality; expert-graded |

### Data Collection Method

- Partner with diabetic clinics and government hospitals to collect de-identified retinal images under ethics board (IRB) approval
- Use standardised fundus camera protocols (Canon CR-2, Zeiss Visucam) to ensure image consistency
- Each image graded by a minimum of **two certified ophthalmologists**; disagreements resolved by a third senior grader
- Supplement with public benchmark datasets for initial model training

### Data Quality Risks

| Risk | Description | Mitigation |
|---|---|---|
| Class Imbalance | ~80% of images are Grade 0 (No DR); severe grades underrepresented | SMOTE oversampling + class-weighted cross-entropy loss |
| Image Quality Variation | Blurry, poorly-lit, or incorrectly focused images | Automated quality gating layer before model inference |
| Label Noise | Inter-grader disagreements for Mild vs Moderate DR | Multi-grader consensus; label smoothing (ε = 0.1) |
| Dataset Shift | Model trained on Western populations may underperform on South Asian / African patients | Collect local patient data; domain adaptation fine-tuning |
| Privacy Violations | Retinal images are biometric identifiers | Full de-identification + HIPAA/GDPR-compliant encrypted storage |

---

## Task 5: Model Recommendation

### Recommended Architecture: EfficientNet-B4 with Transfer Learning

**EfficientNet-B4**, pre-trained on ImageNet (1.2M images, 1000 classes), is fine-tuned on retinal fundus images for DR severity classification.

#### Why EfficientNet-B4?

- **Compound scaling** (simultaneously scales depth, width, and resolution) achieves state-of-the-art accuracy with fewer parameters than ResNet-50 or VGG-19
- **Transfer learning** from ImageNet accelerates convergence and improves performance on limited medical imaging datasets
- Achieves **>90% accuracy** and **>0.97 AUC** on the APTOS 2019 benchmark — matching certified ophthalmologist performance
- Computationally efficient — deployable on clinic-grade GPU servers or cloud inference APIs
- Compatible with **Grad-CAM** (Gradient-weighted Class Activation Mapping) for visual explainability heatmaps

#### Full Model Pipeline

| Stage | Component | Purpose |
|---|---|---|
| Pre-processing | Ben Graham pre-processing (subtract local mean, Gaussian blur) | Enhance retinal blood vessel visibility |
| Pre-processing | Resize to 380×380, CLAHE normalisation, augmentation (flip, rotate, colour jitter) | Standardise inputs; reduce overfitting |
| Feature Extraction | EfficientNet-B4 backbone (pre-trained on ImageNet, top layers unfrozen) | Extract deep visual features from retinal microstructures |
| Classification Head | Global Average Pooling → Dropout(0.4) → Dense(256, ReLU) → Dense(5, Softmax) | Map features to 5 DR severity classes |
| Anomaly Detection | Separate Autoencoder branch; high reconstruction error = anomaly flag | Route out-of-distribution images to human review |
| Explainability | Grad-CAM heatmap overlay on input image | Highlight retinal regions driving prediction for clinician review |
| Output | Predicted grade + confidence score + uncertainty estimate (MC Dropout) | Trustworthy, explainable clinical screening output |

#### Training Configuration

| Parameter | Value |
|---|---|
| Loss Function | Weighted Cross-Entropy + Optional Ordinal Loss |
| Optimiser | AdamW, lr = 1e-4, weight decay = 1e-5 |
| Scheduler | ReduceLROnPlateau (patience = 3) |
| Regularisation | Dropout (0.4), MixUp augmentation, Label Smoothing (ε = 0.1) |
| Batch Size | 32 |
| Epochs | 30–50 (with early stopping) |
| Hardware | NVIDIA A100 GPU (~6–8 hours for full fine-tuning on EyePACS) |

---

## Task 6: Evaluation Plan

### Technical Metrics

| Metric | Target | Rationale |
|---|---|---|
| Quadratic Weighted Kappa (QWK) | > 0.85 | Official EyePACS competition metric; penalises distant misclassifications more heavily |
| AUC-ROC (binary: any DR vs No DR) | > 0.97 | Standard clinical screening threshold from published DR AI studies |
| Sensitivity for Grade 3 & 4 | > 95% | Missing severe DR is clinically unacceptable — prioritise recall |
| Specificity for Grade 0 | > 90% | Minimise unnecessary specialist referrals |
| Per-class F1 Score | > 0.80 all classes | Ensure balanced performance across all severity levels |
| Anomaly Detection AUROC | > 0.92 | Reliability of out-of-distribution detection |

### Business Metrics

- **Screening throughput:** 500+ patients/day per deployment node (vs. 40–60 manually)
- **Referral accuracy:** >95% of Grade 3 & 4 patients correctly flagged for urgent review
- **Cost per screening:** Reduce from $200–$400 to < $20 per patient
- **Time to diagnosis:** Reduce from 2–4 weeks to < 24 hours
- **Ophthalmologist workload reduction:** >70% reduction in routine screening burden

### Possible Failure Cases

| Failure Case | Description | Mitigation |
|---|---|---|
| Grade boundary confusion | Model may confuse Mild (Grade 1) vs Moderate (Grade 2) due to subtle visual differences | Ordinal loss; uncertainty flagging for borderline cases |
| Poor image quality | Blurry or under-exposed images may yield false negatives | Quality gating layer rejects low-gradability images before inference |
| Unseen pathology | Images with glaucoma or macular degeneration may confuse the DR classifier | Anomaly detection module routes these to specialist review |
| Distribution shift | Model trained on research images may underperform on low-quality clinic cameras | Continuous retraining with incoming clinic data |

### Human Review and Validation Process

- All **Grade 3 and Grade 4** predictions are mandatorily reviewed by a licensed ophthalmologist before any clinical action
- All **anomaly-flagged** images are routed to a specialist queue with the Grad-CAM heatmap and confidence score attached
- **Monthly audit:** 200 random predictions re-graded by experts; statistically significant performance drift triggers retraining
- **Quarterly external validation:** Held-out hospital dataset not seen during training used for independent evaluation

---

## Task 7: Responsible AI Considerations

| Risk Category | Specific Risk | Mitigation Strategy |
|---|---|---|
| **Bias in Data** | Training data may over-represent light-skinned Western patients, reducing accuracy for South Asian, African, or East Asian patients | Collect geographically diverse datasets; monitor per-demographic performance; conduct bias audits before deployment |
| **Incorrect Predictions** | A false negative (missing Grade 3/4 DR) could lead to untreated progression and permanent blindness | High-sensitivity thresholds for severe grades; mandatory ophthalmologist confirmation for all positive cases |
| **Privacy Concerns** | Retinal images are unique biometric identifiers — a data breach could expose patient identity | Full image de-identification; AES-256 encryption at rest and in transit; HIPAA/GDPR compliance |
| **Over-reliance on AI** | Clinicians may accept AI output without critical review, especially in resource-limited settings | System explicitly labels output as "AI-assisted screening — not a clinical diagnosis"; mandatory review workflow enforced |
| **Impact on Patients** | Patients may misunderstand AI output as a definitive medical diagnosis | Patient-facing output only reads: "Screening complete — your results will be reviewed by a doctor" |
| **Workforce Impact** | AI may displace ophthalmology technicians performing manual grading | Position AI as expanding screening capacity to underserved populations — creating net new healthcare access, not eliminating jobs |
| **Human Oversight** | In autonomous deployment, borderline cases may proceed without review | Confidence score < 0.85 triggers automatic escalation; all non-Grade-0 predictions require human sign-off |

> **Ethical Deployment Principle:** This AI system is designed to *augment, not replace* clinical expertise. Its primary goal is to extend the reach of quality eye care to populations who currently have no access to specialist screening.

---

## Task 8: Final Solution Summary

> One-page summary of the complete AI solution design

| Section | Details |
|---|---|
| **Business Problem** | Over 530 million diabetics globally are at risk of Diabetic Retinopathy (DR), the leading cause of preventable blindness. Current manual screening by ophthalmologists is slow (2–4 week wait), expensive ($200–$400/patient), inconsistent (30% inter-grader variability), and inaccessible to rural populations. Over 50% of DR cases go undetected until vision-threatening stages. |
| **Proposed AI Solution** | An AI-powered retinal screening system using deep learning (EfficientNet-B4 CNN with Transfer Learning) that classifies fundus photographs into 5 DR severity grades within seconds. An integrated anomaly detection module flags unusual or poor-quality images for mandatory human review. Grad-CAM heatmaps provide visual explainability to support clinician trust. |
| **Required Data** | Retinal fundus images (JPEG/PNG) with expert DR labels (Grade 0–4). Training data: EyePACS (88,702 images) + APTOS 2019 (3,662 images) + Messidor-2 (1,748 images). Additional structured data: patient age, HbA1c levels, image quality scores. All data must be de-identified and stored under HIPAA/GDPR compliance. |
| **Model Recommendation** | EfficientNet-B4 pre-trained on ImageNet, fine-tuned for DR grading. Weighted Cross-Entropy Loss + MixUp augmentation + MC Dropout uncertainty estimation. Autoencoder for anomaly detection. Target: QWK > 0.85, AUC > 0.97, Sensitivity > 95% for Grade 3 & 4. |
| **Expected Business Impact** | Screen 500+ patients/day vs 40–60 manually · Reduce cost per screening from $400 to < $20 · Reduce diagnosis time from 2–4 weeks to < 24 hours · Cut ophthalmologist screening workload by >70% · Extend specialist-quality screening to rural clinics · Prevent an estimated 1,000+ cases of avoidable blindness per 100,000 diabetic patients annually |
| **Risks & Mitigation** | 1. Demographic bias → Diverse training data + bias auditing · 2. False negatives → High-sensitivity thresholds + mandatory expert review · 3. Privacy → De-identification + AES-256 encryption · 4. Over-reliance → Human-in-the-loop workflow enforced by design · 5. Distribution shift → Continuous retraining with local clinic data |

---