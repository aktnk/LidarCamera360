import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from raven_app.process_runner import ProcessRunner
from raven_app.views import unified_workflow_view
from raven_app.views.unified_workflow_view import UnifiedWorkflowView


APP = QApplication.instance() or QApplication([])


def test_video_picker_lists_osmo_360_osv_files(tmp_path, monkeypatch):
    picked = tmp_path / "CAM_20261211140133_0019_D.OSV"
    seen = {}

    def get_open_file_name(_parent, caption, _directory, filters):
        seen.update(caption=caption, filters=filters)
        return str(picked), filters

    monkeypatch.setattr(unified_workflow_view.QFileDialog, "getOpenFileName", get_open_file_name)
    view = UnifiedWorkflowView(ProcessRunner())
    try:
        view._browse_insv()
        first_filter = seen["filters"].split(";;")[0]
        assert "*.osv" in first_filter and "*.insv" in first_filter and "*.mp4" in first_filter
        assert view.insv_input.text() == str(picked)
    finally:
        view.close()
