# Part 4 — AI Solution Design for a Business Problem

> **Assignment:** AI Business Analyst Project — Part 4 of 4  
> **Domain:** Healthcare  
> **Problem:** Early Detection of Diabetic Retinopathy using Deep Learning  
> **Total Marks:** 25

---

## 📁 Repository Structure

```
part-4-ai-solution-design/
│
├── README.md                        ← You are here
├── solution_report.md               ← Full detailed report (Tasks 1–8)
└── diagrams/
    └── solution_architecture.png    ← End-to-end AI system architecture diagram
```

---

## 🧠 Problem at a Glance

| Field | Details |
|---|---|
| **Domain** | Healthcare — Ophthalmology |
| **Problem** | Diabetic Retinopathy (DR) affects 530M+ diabetics globally. Manual screening is slow, expensive, and inaccessible. |
| **AI Task** | Multi-class Image Classification + Anomaly Detection |
| **Model** | EfficientNet-B4 with Transfer Learning (CNN) |
| **Dataset** | EyePACS (88,702 images), APTOS 2019, Messidor-2 |
| **Target Metric** | Quadratic Weighted Kappa > 0.85, AUC-ROC > 0.97 |

---

## 🗂️ What's in This Repo

### `solution_report.md`
A complete written report covering all 8 required tasks:
- **Task 1** — Business Domain Selection & Justification
- **Task 2** — Business Problem Definition (stakeholders, current process, limitations)
- **Task 3** — AI Task Type Identification & Reasoning
- **Task 4** — Data Requirement Plan (features, labels, collection, quality risks)
- **Task 5** — Model Recommendation (EfficientNet-B4, full pipeline)
- **Task 6** — Evaluation Plan (technical & business metrics, failure cases)
- **Task 7** — Responsible AI Considerations (bias, privacy, oversight)
- **Task 8** — Final One-Page Solution Summary

### `diagrams/solution_architecture.png`
An end-to-end architecture diagram showing the flow from:
> Raw Fundus Image → Pre-processing → Feature Extraction → Classification → Anomaly Detection → Clinical Output

---

## 🚀 Proposed Solution Overview

The proposed system is an **AI-assisted diabetic retinopathy screening platform** that:

1. Accepts retinal fundus photographs as input
2. Applies Ben Graham pre-processing + CLAHE normalisation
3. Runs inference through a fine-tuned **EfficientNet-B4** CNN
4. Classifies the image into one of 5 DR severity grades (0 = No DR → 4 = Proliferative DR)
5. Generates a **Grad-CAM heatmap** for ophthalmologist explainability
6. Routes uncertain/severe cases to a **mandatory human review queue**

### Expected Business Impact
- 🕐 Reduce diagnosis time from **2–4 weeks → < 24 hours**
- 💰 Reduce cost per screening from **$400 → < $20**
- 📈 Screen **500+ patients/day** vs 40–60 manually
- 🌍 Extend specialist-quality screening to **rural and underserved clinics**

---

## ⚖️ Responsible AI Commitment

This solution is designed with a **human-in-the-loop** mandate:
- All Grade 3 & 4 predictions require ophthalmologist sign-off before clinical action
- Anomaly-flagged images are never acted upon without specialist review
- Patient-facing output never shows raw AI grades — only "results pending doctor review"

---