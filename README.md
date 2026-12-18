# Predicting Hotel Booking Cancellations: Classical vs. AI-Assisted Preprocessing

Comparative machine learning study evaluating **classical preprocessing** against **AI-assisted preprocessing** on the Hotel Booking Demand dataset, with an emphasis on data-leakage prevention, class imbalance handling, and methodological honesty.

## Key Findings

* **Leakage & Data Hygiene**: Explicit exclusion of post-outcome variables (`reservation_status`, `reservation_status_date`), careful handling of missing values (`agent`, `company`, `country`), and deduplication/sanity filtering prior to stratified splitting (**17,446** held-out test records).
* **v1 vs. v2 Nuance**: Apparent gains in **v2** are strongly confounded with adding "grey-zone" features (such as `total_of_special_requests`, `required_car_parking_spaces`, and `booking_changes`) and operating-point shifts induced by resampling (e.g., SMOTE-NC moving the prior closer to ~50%).
* **AI Preprocessing Trade-offs**: Autoencoders were neutral, and CTGAN showed weak validity on a smoke test (58.6% compliant records, skewed median `adr`), making **Isolation Forest + SMOTE-NC** the most pragmatic AI-assisted combination tested—while flagging `country` as a potential sensitive proxy and recommending business-cost threshold calibration.

## Repository Structure

```text
├── data/
│   ├── raw/                  # Local hotel_bookings.csv (ignored by Git)
│   └── processed/            # Local intermediate outputs (ignored by Git)
├── notebooks/
│   └── pipeline_stages_1_to_6.ipynb
├── figures/                  # Exported plots (ROC/PR, confusion matrices, v1/v2)
├── results/                  # Saved metric tables and experiment logs
└── reports/                  # LaTeX source files and compiled PDF
```

## Setup & Reproduction

1. Clone the repository and create a virtual environment:
   ```bash
   git clone <YOUR_REPO_URL>
   cd hotel-booking-cancellations-classical-vs-ai-preprocessing
   python -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Place the dataset at `data/raw/hotel_bookings.csv` (ensure consistent naming across Stages 1–6).
3. Run `notebooks/pipeline_stages_1_to_6.ipynb` end-to-end.

## Limitations & Next Steps

* **Strict Controlled Ablation**: Run a unified v2 comparison (identical features, seeds, fixed threshold + PR/ROC curves) isolating grey-zone features, SMOTE-NC, and `class_weight` controls.
* **Temporal Validation**: Add a time-based split sensitivity check (e.g., train on 2015–2016, test on 2017) to quantify optimism from stratified random splitting.

## Authors

* Bassem Bensid
* Soulef Hadil Bendjamaa
* Fatima Zahra Kellou
* Ahmed Bey Messaoud Boureghda
