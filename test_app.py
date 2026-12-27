"""Smoke test of the dashboard against the committed result files."""
import unittest
from pathlib import Path

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # the standard-library demo can run without Streamlit
    AppTest = None

APP = str(Path(__file__).resolve().parent / "app.py")


@unittest.skipIf(AppTest is None, "streamlit is not installed")
class DashboardTests(unittest.TestCase):
    def test_renders_and_reacts(self):
        app = AppTest.from_file(APP, default_timeout=120).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertIn("NOT earthquake prediction", app.warning[0].value)
        self.assertEqual(len(app.metric), 3)
        app.selectbox[1].select("persistence_last_month")
        app.slider[0].set_value(10)
        app.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(len(app.dataframe[0].value), 10)


if __name__ == "__main__":
    unittest.main()
