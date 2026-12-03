"""QOPF conquest with ideal-oracle Grover simulation and classical prediction."""
from .grover import GroverEnumerator,SearchConfig,StatevectorOracle
from .model import IncompleteConquestError,QOPFClassifier
from .sparse_qram import SparseQRAMQOPF
from .classification import OPFClassifier, classification_metrics, stratified_holdout
from .prototypes import select_mst_prototypes

__all__=["QOPFClassifier","SparseQRAMQOPF","OPFClassifier","classification_metrics","stratified_holdout","select_mst_prototypes","SearchConfig","GroverEnumerator","StatevectorOracle","IncompleteConquestError"]
__version__="0.1.0"
