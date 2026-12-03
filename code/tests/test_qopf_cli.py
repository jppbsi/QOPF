"""End-to-end use of the Python entry point with external data and saved models."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from qopf import QOPFClassifier


class CLITests(unittest.TestCase):
    def test_fit_predict_csv_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            training=root/"training.csv"
            queries=root/"queries.csv"
            output=root/"model"
            predictions=root/"predictions.csv"
            np.savetxt(training,[[0,0,0],[1,0,0],[9,0,1],[10,0,1]],delimiter=",")
            np.savetxt(queries,[[.2,0],[9.8,0]],delimiter=",")
            command=[sys.executable,"-m","qopf","fit","--csv",str(training),
                     "--prototypes","0","3","--failure-probability","1e-8","--output",str(output)]
            fitted=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(fitted.returncode,0,fitted.stderr)
            self.assertTrue((output/"statistics.json").exists())
            self.assertTrue((output/"trace.json").exists())
            self.assertTrue((output/"training.csv").exists())
            model=QOPFClassifier.load(output/"model.npz")
            self.assertEqual(model.statistics_["n"],4)
            predicted=subprocess.run([sys.executable,"-m","qopf","predict","--model",str(output/"model.npz"),
                                      "--csv",str(queries),"--output",str(predictions)],capture_output=True,text=True)
            self.assertEqual(predicted.returncode,0,predicted.stderr)
            np.testing.assert_array_equal(np.loadtxt(predictions),[0,1])
            repeated=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(repeated.returncode,0)


if __name__=="__main__": unittest.main()
