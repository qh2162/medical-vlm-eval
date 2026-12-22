"""Medical VLM evaluation harness.

Scores a vision-language model's structured answers on NSCLC CT slices
against measured ground truth (segmented volume/diameter, Cox risk
percentile, survival). See the repository README for methods and results.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
