# Analysis of the CNN experiment (run_cnn.py): the same selection, table and figures as analyse_mnist.py, over the
# CNN grid (parameterized, regularized, vanilla), selecting on the continuous validation accuracy only.
#   python analyse_cnn.py --name mnist --epochs 20 --results results_cnn_gpu_mnist_123/raw --out results_cnn_gpu_mnist_123/summary
import analyse_mnist
from cnn_config import CNN_RESULTS_DIR
from cnn_config import cnn_runs
from cnn_config import MODELS

if __name__ == "__main__":
    # Hyperparameters are selected on the continuous network's validation accuracy only (no selection at +-1);
    # the +-1 accuracies stay in the table as a measurement.
    analyse_mnist.main(models=MODELS, runs_fn=cnn_runs, default_results=CNN_RESULTS_DIR, network="CNN", rules=("val_acc",))
