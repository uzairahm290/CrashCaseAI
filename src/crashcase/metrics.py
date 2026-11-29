from prometheus_client import Counter, Gauge, Histogram

CLAIMS_PROCESSED = Counter("crashcase_claims_processed_total", "Claims processed", ["status"])
PIPELINE_SECONDS = Histogram(
    "crashcase_pipeline_seconds",
    "End-to-end claim pipeline time",
    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
)
STAGE_SECONDS = Histogram("crashcase_stage_seconds", "Time per pipeline stage", ["stage"])
DETECTIONS = Counter("crashcase_detections_total", "Damage detections", ["damage_type"])
FRAUD_FLAGS = Counter("crashcase_fraud_flags_total", "Claims flagged for possible fraud")
RETRIEVAL_HITS = Histogram(
    "crashcase_retrieval_similarity",
    "Top-1 similarity of retrieved past claims",
    buckets=(0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0),
)
REPORTS = Counter("crashcase_reports_total", "Reports generated", ["generator"])
CONFIDENCE = Histogram(
    "crashcase_detection_confidence",
    "Model confidence of each damage detection (falls when inputs drift away from training data)",
    buckets=(0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0),
)
MODEL_VERSION = Gauge("crashcase_model_version", "Registry version of the damage model being served")
MODEL_RELOADS = Counter("crashcase_model_reloads_total", "Times the worker switched to a new champion")
# Drift metrics come from the latest stored report: crashcase.monitoring.alerts.DriftCollector
