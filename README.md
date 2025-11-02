# Billet Stamp OCR – Exploration Project (Internship Brief)

## Context & Motivation

At the reheating furnace in a steel mill, square billets carry a **hard-stamped alphanumeric charge ID** on the front face. As billets enter the line, a flash-illuminated camera captures an image and an OCR step assigns the billet to its **charge**. Recent misreads trigger manual 4-eyes checks, causing line congestion.
Your task is to **explore** practical open-source approaches to make the OCR step more robust under:

* **Lighting/contrast variation** (embossed digits with specular highlights and shadows),
* **Rotation** (digits typically rotated ~30–60°),
* **Surface texture & noise** (grinding lines, dirt, chalk, QR sticker intrusions),
* **Partial occlusions**.

> This is an **exploration** project. We don't expect a finished app, me we want to see your assumptions, baselines, experiments, prompts (if you use GenAI), code, and how you justify trade-offs — not whether you build a production system.

---

## Data

A small set (N=243) of grayscale billet-face images (see `*.png`). Each image typically shows:

* One billet end face,
* A diagonal **stamped 6-digit charge** (e.g., `489780`) plus a 3–4 digit secondary line (e.g., `1021`),
* A **QR label** (ignore it for OCR of the stamp; you may use it as a geometric anchor if useful).

**No ground-truth CSV** is provided: part of the task is to propose/implement a light labeling strategy for a subset to evaluate your ideas.

---

## What to Deliver

Please keep it light. Your submission should include:

1. **Short report (max 1/2 - 1 page or a Markdown report.md):**

   * **Problem statement & assumptions.** What must be true for your approach to work? Where could it fail?
   * **Exploratory data analysis (EDA).** Rotations, contrast, typical ROI location, failure modes.
   * **Baselines** and **improvements** you tried, with reasoning for each.
   * **Evaluation plan** and results (see “Metrics & Labeling” below).
   * **What didn’t work** and why (show your dead ends).
   * **Next steps** you would take with more time or more data.

2. **Code (open-source stack only):**

   * A **reproducible notebook** (`.ipynb`) or a simple script demonstrating your pipeline end-to-end on the sample images.
   * Clear **setup instructions** (conda/pip requirements).
   * Small, readable functions — prefer clarity over cleverness.

3. **Transparency of GenAI use (if any):**

   * If you used ChatGPT/Gemini/Copilot: include **prompts**, **generated snippets**, and your **critique/edits**. Show that you can drive tools, not copy them.

4. **max. 5 slides** that tell the story: problem → idea → experiments → evidence → recommendation.

---

## Scope & Timebox

Target **max 6 hours** total. Don’t over-engineer. We want to see prioritization and judgment. Thats not a exam, we want to talk to you about it and we know your background is not in steel production. We don't ask you questions we already know the answer.

## Modelling & Metrics & Labeling

* You can use every model or method you thinks its best for you. Either you already have experience with it, or its com computer vision, OCR, reinforcement learning, special Deep Learning approach.

* **Light labeling plan (your proposal):**

  * you can manually annotate **30–50 images** with the stamped charge.
  * you can train-test split. 
  * you can crop the numbers for training

## Engineering Constraints & Rules

* **Open-source only** (Python recommended): `opencv-python`, `pytesseract`, `scikit-image`, `numpy`, `pandas`, `torch` (if you train), `mmocr`/`ultralytics` (optional).
* don't use paid AI tools for **ideation**.
* Keep it **deterministic** where possible (set seeds).
* Favor **simple, fast preprocessing** that could plausibly run near real-time.
* We are not expecting a full developed Docker deployable app. Just explore and think about and teach us. (expect that we have no clue)

---

## Deliverable Checklist

* [ ] README.md with: setup, how to run, assumptions, and limits
* [ ] `exploration.ipynb` (or `main.py`) with EDA → baseline → (optional) learned model
* [ ] `requirements.txt` or `environment.yml`
* [ ] Annotated prompts & reflections (if you used GenAI)
* [ ] 5–10 slides (PDF) with results and recommendations

## What We’re *Not* Asking For

* No production Docker, PLC integration, or line I/O.
* No proprietary SDKs.
* No exhaustive hyperparameter sweeps.

### Commit Suggestions

Zip your repo (or provide a private Git link) with the structure:

```
/billet_stamp/
  README.md
  src/            # code and exploration here
  images/ 
  slides.pdf
  prompts/        # (if used)
```

---

## Assumptions We Expect You To Challenge

* That the stamp is always present and fully visible.
* That the dominant billet groove angle reliably estimates rotation.
* That digit font/size is constant across all charges and customers.
* That a single global thresholding strategy suffices across lighting extremes.
* When you present, don't expect that we understand the technical part or that we already have a solution you test against. Feel free.