from tools.clustering import run_clustering
from tools.similarity import run_similarity
from tools.variance import run_variance
from tools.outlier import run_outlier_detection
from tools.distribution import run_distribution_analysis
from tools.probe import run_probe

TOOL_REGISTRY = {
    "clustering": run_clustering,
    "similarity": run_similarity,
    "variance": run_variance,
    "outlier": run_outlier_detection,
    "distribution": run_distribution_analysis,
    "probe": run_probe,
}

__all__ = [
    "TOOL_REGISTRY",
    "run_clustering",
    "run_similarity",
    "run_variance",
    "run_outlier_detection",
    "run_distribution_analysis",
    "run_probe",
]
