"""Uji aman urutan runner dan pencegahan penimpaan tanpa menjalankan data asli."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys
import types


MODULE_PATH = Path(__file__).resolve().parents[1] / "src/orchestration/run_pipeline_step.py"
spec = importlib.util.spec_from_file_location("runner", MODULE_PATH)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.project = Path(self.temp.name)
        raw = self.project / "data/raw" / runner.RAW_NAME
        raw.parent.mkdir(parents=True)
        raw.write_text("contoh", encoding="utf-8")
        for directory in ("src/ingestion", "src/batch", "src/ml"):
            (self.project / directory).mkdir(parents=True)

    def tearDown(self):
        self.temp.cleanup()

    def test_success_and_no_overwrite(self):
        ingest = self.project / "src/ingestion/ingest_paysim.py"
        ingest.write_text(
            "from pathlib import Path\n"
            "p=Path('data/processed/paysim/part-00000.parquet')\n"
            "p.parent.mkdir(parents=True)\n"
            "p.write_bytes(b'data-uji')\n"
            "print('SUCCESS: Parquet verification passed.')\n", encoding="utf-8")
        (self.project / "src/batch/batch_analytics.py").write_text(
            "from pathlib import Path\nassert Path('data/processed/paysim/part-00000.parquet').is_file()\n", encoding="utf-8")
        (self.project / "src/ml/fraud_classification.py").write_text(
            "from pathlib import Path\np=Path('report/ml_classification_report.txt')\n"
            "p.parent.mkdir()\np.write_text('hasil-uji')\n", encoding="utf-8")
        run_id = "manual__uji"
        runner.execute("setup", self.project, run_id)
        for stage in ("ingest", "validate", "batch", "train"):
            runner.execute(stage, self.project, run_id)
        output = runner.run_directory(self.project, run_id) / "report/ml_classification_report.txt"
        self.assertEqual(output.read_text(), "hasil-uji")
        with self.assertRaises(FileExistsError):
            runner.execute("train", self.project, run_id)
        self.assertEqual(output.read_text(), "hasil-uji")
        with self.assertRaises(FileExistsError):
            runner.execute("ingest", self.project, run_id)

    def test_ingest_warning_stops_pipeline(self):
        (self.project / "src/ingestion/ingest_paysim.py").write_text(
            "print('WARNING: Row count mismatch!')\n", encoding="utf-8")
        runner.execute("setup", self.project, "bad")
        with self.assertRaises(RuntimeError):
            runner.execute("ingest", self.project, "bad")
        with self.assertRaises(RuntimeError):
            runner.execute("batch", self.project, "bad")


class DagStructureTest(unittest.TestCase):
    def test_urutan_task_dag(self):
        """Periksa urutan deklarasi dengan stub, tanpa mengaku menguji Airflow."""
        tasks = []
        edges = []
        class FakeDag:
            def __init__(self, **kwargs):
                self.settings = kwargs
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
        class FakeTask:
            def __init__(self, task_id, **kwargs):
                self.task_id = task_id
                tasks.append(task_id)
            def __rshift__(self, other):
                edges.append((self.task_id, other.task_id))
                return other
        modules = {name: types.ModuleType(name) for name in
                   ("airflow", "airflow.operators", "airflow.operators.bash")}
        modules["airflow"].DAG = FakeDag
        modules["airflow.operators.bash"].BashOperator = FakeTask
        path = Path(__file__).resolve().parents[1] / "dags/paysim_pipeline_dag.py"
        dag_spec = importlib.util.spec_from_file_location("dag_test_stub", path)
        module = importlib.util.module_from_spec(dag_spec)
        with patch.dict(sys.modules, modules):
            dag_spec.loader.exec_module(module)
        expected = ["siapkan_input", "ingest_dan_cleaning", "validasi_parquet", "analisis_batch", "training_model"]
        self.assertEqual(tasks, expected)
        self.assertEqual(edges, list(zip(expected, expected[1:])))
        self.assertIsNone(module.dag.settings["schedule"])


if __name__ == "__main__":
    unittest.main()
