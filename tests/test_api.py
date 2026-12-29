import io
import os
import types
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

import app as backend_app


def _jpeg_bytes() -> bytes:
    img = Image.new("RGB", (64, 64), color=(30, 140, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _install_mock_model(boxes_spec):
    boxes = [
        types.SimpleNamespace(conf=[conf], cls=[cls_id], xyxy=[bbox])
        for conf, cls_id, bbox in boxes_spec
    ]
    model = MagicMock(return_value=[types.SimpleNamespace(boxes=boxes)])
    model.names = {0: "cobra", 1: "viper"}
    backend_app.app.state.model = model
    return model


def test_root_health_and_model_info():
    _install_mock_model([])
    client = TestClient(backend_app.app)

    root = client.get("/")
    assert root.status_code == 200
    assert "Snake Detection" in root.json()["message"]

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "ready": True, "classes": ["cobra", "viper"]}

    with patch.object(backend_app, "_gpu_available", return_value=False):
        info = client.get("/model/info")
    assert info.status_code == 200
    assert info.json()["classes"] == ["cobra", "viper"]
    assert info.json()["gpu"] is False


def test_detect_image_returns_best_detection():
    _install_mock_model([(0.65, 1, [2.0, 4.0, 22.0, 34.0]), (0.91, 0, [5.0, 6.0, 45.0, 56.0])])
    client = TestClient(backend_app.app)

    resp = client.post("/detect/image", files={"file": ("snake.jpg", _jpeg_bytes(), "image/jpeg")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["detected"] is True
    assert data["label"] == "cobra"
    assert data["confidence"] == 0.91
    assert len(data["boxes"]) == 2
    assert data["boxes"][0]["width"] == 20


def test_detect_image_rejects_invalid_and_empty_uploads():
    _install_mock_model([])
    client = TestClient(backend_app.app)

    bad_type = client.post("/detect/image", files={"file": ("note.txt", b"hello", "text/plain")})
    assert bad_type.status_code == 400

    empty = client.post("/detect/image", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert empty.status_code == 400

    corrupt = client.post("/detect/image", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
    assert corrupt.status_code == 400


def test_detect_video_cleans_up_temp_file_on_error_and_success():
    _install_mock_model([(0.88, 0, [1.0, 2.0, 11.0, 22.0])])
    client = TestClient(backend_app.app)

    created_paths = []
    real_unlink = os.unlink

    def _track_unlink(path):
        created_paths.append(path)
        return real_unlink(path)

    class _FakeCap:
        CAP_PROP_FRAME_COUNT = 7
        CAP_PROP_FPS = 5
        CAP_PROP_POS_FRAMES = 1
        COLOR_BGR2RGB = 4

        def __init__(self, is_open=True):
            self._open = is_open
            self.released = False

        def isOpened(self):
            return self._open

        def get(self, prop):
            return 2 if prop == self.CAP_PROP_FRAME_COUNT else 20.0

        def set(self, prop, idx):
            return True

        def read(self):
            return True, object()

        def release(self):
            self.released = True

        @staticmethod
        def cvtColor(frame, code):
            return frame

    fake_cap = _FakeCap(is_open=True)
    fake_cv2 = types.SimpleNamespace(
        CAP_PROP_FRAME_COUNT=7,
        CAP_PROP_FPS=5,
        CAP_PROP_POS_FRAMES=1,
        COLOR_BGR2RGB=4,
        VideoCapture=lambda _path: fake_cap,
        cvtColor=lambda frame, _code: frame,
    )

    with patch.object(backend_app.importlib, "import_module", return_value=fake_cv2), patch.object(
        backend_app.Image, "fromarray", return_value=Image.new("RGB", (16, 16))
    ), patch.object(os, "unlink", side_effect=_track_unlink):
        resp = client.post("/detect/video", files={"file": ("clip.mp4", b"fake-mp4", "video/mp4")})
    assert resp.status_code == 200
    assert resp.json()["detected"] is True
    assert fake_cap.released is True
    assert len(created_paths) == 1
    assert not os.path.exists(created_paths[0])

    # Unreadable video returns 400 and still releases/deletes temp file
    created_paths.clear()
    bad_cap = _FakeCap(is_open=False)
    fake_cv2_bad = types.SimpleNamespace(
        CAP_PROP_FRAME_COUNT=7,
        CAP_PROP_FPS=5,
        CAP_PROP_POS_FRAMES=1,
        COLOR_BGR2RGB=4,
        VideoCapture=lambda _path: bad_cap,
    )
    with patch.object(backend_app.importlib, "import_module", return_value=fake_cv2_bad), patch.object(
        os, "unlink", side_effect=_track_unlink
    ):
        bad_resp = client.post("/detect/video", files={"file": ("bad.mp4", b"corrupt", "video/mp4")})
    assert bad_resp.status_code == 400
    assert bad_cap.released is True
    assert len(created_paths) == 1
    assert not os.path.exists(created_paths[0])


def test_health_returns_503_when_model_missing(monkeypatch):
    backend_app.app.state.model = None
    monkeypatch.setenv("SNAKE_MODEL_PATH", "does-not-exist.pt")
    client = TestClient(backend_app.app)

    resp = client.get("/health")
    assert resp.status_code == 503
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["ready"] is False


def test_detect_image_forwards_and_validates_conf_param():
    model = _install_mock_model([])
    client = TestClient(backend_app.app)

    ok = client.post("/detect/image?conf=0.75", files={"file": ("snake.jpg", _jpeg_bytes(), "image/jpeg")})
    assert ok.status_code == 200
    assert model.call_args.kwargs["conf"] == 0.75

    bad = client.post("/detect/image?conf=1.5", files={"file": ("snake.jpg", _jpeg_bytes(), "image/jpeg")})
    assert bad.status_code == 422


def test_env_parsers_and_extension_validation():
    assert backend_app._parse_confidence_threshold("invalid") == 0.40
    assert backend_app._parse_confidence_threshold("nan") == 0.40
    assert backend_app._parse_confidence_threshold("0.75") == 0.75
    assert backend_app._parse_max_upload_mb("-3") == 1
    assert backend_app._parse_max_upload_mb("invalid") == 25

    _install_mock_model([(0.0, 0, [1.0, 2.0, 10.0, 12.0])])
    client = TestClient(backend_app.app)
    zero_conf = client.post("/detect/image?conf=0.0", files={"file": ("snake.jpg", _jpeg_bytes(), "image/jpeg")})
    assert zero_conf.status_code == 200
    assert zero_conf.json()["detected"] is True
    assert zero_conf.json()["label"] == "cobra"

    bad_img_ext = client.post("/detect/image", files={"file": ("payload.exe", _jpeg_bytes(), "image/jpeg")})
    assert bad_img_ext.status_code == 400

    bad_vid_ext = client.post("/detect/video", files={"file": ("payload.exe", b"data", "video/mp4")})
    assert bad_vid_ext.status_code == 400

    # Content-type parameters (e.g. charset) are accepted, missing model returns 503 on /model/info
    param_ok = client.post(
        "/detect/image",
        files={"file": ("snake.jpg", _jpeg_bytes(), "image/jpeg; charset=utf-8")},
    )
    assert param_ok.status_code == 200

    backend_app.app.state.model = None
    with patch.dict(backend_app.os.environ, {"SNAKE_MODEL_PATH": "missing-model.pt"}):
        info_missing = client.get("/model/info")
    assert info_missing.status_code == 503


def test_run_detection_skips_non_finite_and_normalizes_inverted_boxes():
    import pytest

    bad_conf = types.SimpleNamespace(conf=[float("nan")], cls=[0], xyxy=[[1.0, 2.0, 10.0, 12.0]])
    bad_box = types.SimpleNamespace(conf=[0.9], cls=[0], xyxy=[[1.0, float("inf"), 10.0, 12.0]])
    inv_box = types.SimpleNamespace(conf=[0.91], cls=[], xyxy=[[40.0, 50.0, 10.0, 20.0]])
    model = MagicMock(return_value=[types.SimpleNamespace(boxes=[bad_conf, bad_box, inv_box])])
    model.names = {0: "cobra"}

    res = backend_app.run_detection(Image.new("RGB", (64, 64)), active_model=model, conf_threshold=0.5)
    assert res["detected"] is True
    assert len(res["boxes"]) == 1
    assert res["boxes"][0]["x"] == 10
    assert res["boxes"][0]["y"] == 20
    assert res["boxes"][0]["width"] == 30
    assert res["boxes"][0]["height"] == 30

    with pytest.raises(ValueError, match="conf_threshold"):
        backend_app.run_detection(Image.new("RGB", (32, 32)), active_model=model, conf_threshold=True)
    with pytest.raises(ValueError, match="conf_threshold"):
        backend_app.run_detection(Image.new("RGB", (32, 32)), active_model=model, conf_threshold=float("nan"))


def test_health_and_video_handle_none_names_and_non_finite_fps():
    model = MagicMock(return_value=[])
    model.names = None
    backend_app.app.state.model = model
    client = TestClient(backend_app.app)

    assert client.get("/health").json()["classes"] == []
    with patch.object(backend_app, "_gpu_available", return_value=False):
        assert client.get("/model/info").json()["classes"] == []

    fake_cap = types.SimpleNamespace(
        isOpened=lambda: True,
        get=lambda prop: float("nan") if prop in (5, 7) else 0,
        set=lambda _prop, _idx: True,
        read=lambda: (False, None),
        release=lambda: None,
    )
    fake_cv2 = types.SimpleNamespace(
        CAP_PROP_FRAME_COUNT=7,
        CAP_PROP_FPS=5,
        CAP_PROP_POS_FRAMES=1,
        COLOR_BGR2RGB=4,
        VideoCapture=lambda _path: fake_cap,
    )
    with patch.object(backend_app.importlib, "import_module", return_value=fake_cv2):
        res = backend_app._process_video_file("dummy.mp4", model)
    assert res["framesAnalyzed"] == 0
    assert res["detected"] is False


def test_detect_uploads_enforce_bounded_max_bytes():
    _install_mock_model([])
    client = TestClient(backend_app.app)

    with patch.object(backend_app, "_max_upload_bytes", return_value=4):
        too_big_img = client.post(
            "/detect/image",
            files={"file": ("big.jpg", b"0123456789", "image/jpeg")},
        )
        assert too_big_img.status_code == 413

        too_big_vid = client.post(
            "/detect/video",
            files={"file": ("big.mp4", b"0123456789", "video/mp4")},
        )
        assert too_big_vid.status_code == 413


def test_run_detection_resolves_sequence_model_names():
    boxes = [types.SimpleNamespace(conf=[0.91], cls=[1], xyxy=[[5.0, 6.0, 45.0, 56.0]])]
    model = MagicMock(return_value=[types.SimpleNamespace(boxes=boxes)])
    model.names = ["cobra", "viper"]

    res = backend_app.run_detection(Image.new("RGB", (64, 64)), active_model=model, conf_threshold=0.5)
    assert res["detected"] is True
    assert res["label"] == "viper"
    assert res["boxes"][0]["label"] == "viper"

    out_of_range = [types.SimpleNamespace(conf=[0.8], cls=[9], xyxy=[[1.0, 2.0, 10.0, 12.0]])]
    model_oob = MagicMock(return_value=[types.SimpleNamespace(boxes=out_of_range)])
    model_oob.names = ("cobra",)
    res_oob = backend_app.run_detection(Image.new("RGB", (64, 64)), active_model=model_oob, conf_threshold=0.5)
    assert res_oob["label"] == "snake"


def test_process_video_skips_none_frames_and_rejects_nan_conf():
    model = _install_mock_model([])
    fake_cap = types.SimpleNamespace(
        isOpened=lambda: True,
        get=lambda prop: 2 if prop == 7 else 24.0,
        set=lambda _prop, _idx: True,
        read=lambda: (True, None),
        release=lambda: None,
    )
    fake_cv2 = types.SimpleNamespace(
        CAP_PROP_FRAME_COUNT=7,
        CAP_PROP_FPS=5,
        CAP_PROP_POS_FRAMES=1,
        COLOR_BGR2RGB=4,
        VideoCapture=lambda _path: fake_cap,
    )
    with patch.object(backend_app.importlib, "import_module", return_value=fake_cv2):
        res = backend_app._process_video_file("dummy.mp4", model)
    assert res["framesAnalyzed"] == 0
    assert res["detected"] is False

    client = TestClient(backend_app.app)
    with patch.object(backend_app.importlib, "import_module", return_value=fake_cv2):
        nan_resp = client.post("/detect/video?conf=nan", files={"file": ("clip.mp4", b"data", "video/mp4")})
    assert nan_resp.status_code == 422

    # Direct ValueError from run_detection inside detect_video translates to HTTP 400
    with patch.object(backend_app, "_process_video_file", side_effect=ValueError("invalid conf")), patch.object(
        os, "unlink"
    ):
        err_resp = client.post("/detect/video", files={"file": ("clip.mp4", b"data", "video/mp4")})
    assert err_resp.status_code == 400


def test_run_detection_and_upload_guard_nonfinite_cls_and_empty_subtype():
    boxes = [types.SimpleNamespace(conf=[0.85], cls=[float("nan")], xyxy=[[1.0, 2.0, 20.0, 25.0]])]
    model = MagicMock(return_value=[types.SimpleNamespace(boxes=boxes)])
    model.names = {0: "cobra"}

    res = backend_app.run_detection(Image.new("RGB", (64, 64)), active_model=model, conf_threshold=0.5)
    assert res["detected"] is True
    assert res["label"] == "cobra"

    backend_app.app.state.model = model
    client = TestClient(backend_app.app)

    empty_subtype = client.post("/detect/image", files={"file": ("snake.jpg", _jpeg_bytes(), "image/")})
    assert empty_subtype.status_code == 400

    padded_name = client.post("/detect/image", files={"file": ("  snake.JPG  ", _jpeg_bytes(), "image/jpeg")})
    assert padded_name.status_code == 200

    with patch.object(backend_app.Image, "open", side_effect=Image.DecompressionBombError("too many pixels")):
        bomb = client.post("/detect/image", files={"file": ("bomb.jpg", _jpeg_bytes(), "image/jpeg")})
    assert bomb.status_code == 400


def test_resolve_string_class_keys_and_skip_empty_video_ndarray():
    boxes = [types.SimpleNamespace(conf=[0.82], cls=[1], xyxy=[[1.0, 2.0, 20.0, 25.0]])]
    model = MagicMock(return_value=[types.SimpleNamespace(boxes=boxes)])
    model.names = {"0": "cobra", "1": "krait"}

    res = backend_app.run_detection(Image.new("RGB", (64, 64)), active_model=model, conf_threshold=0.5)
    assert res["detected"] is True
    assert res["label"] == "krait"

    empty_frame = types.SimpleNamespace(size=0)
    fake_cap = types.SimpleNamespace(
        isOpened=lambda: True,
        get=lambda prop: 2 if prop == 7 else 24.0,
        set=lambda _prop, _idx: True,
        read=lambda: (True, empty_frame),
        release=lambda: None,
    )
    fake_cv2 = types.SimpleNamespace(
        CAP_PROP_FRAME_COUNT=7,
        CAP_PROP_FPS=5,
        CAP_PROP_POS_FRAMES=1,
        COLOR_BGR2RGB=4,
        VideoCapture=lambda _path: fake_cap,
    )
    with patch.object(backend_app.importlib, "import_module", return_value=fake_cv2):
        vid_res = backend_app._process_video_file("empty_frames.mp4", model)
    assert vid_res["framesAnalyzed"] == 0
    assert vid_res["detected"] is False


def test_get_model_rejects_directory_and_run_detection_guards_bad_types(tmp_path):
    import pytest

    backend_app.app.state.model = None
    with (
        patch.dict(backend_app.os.environ, {"SNAKE_MODEL_PATH": str(tmp_path)}),
        pytest.raises(RuntimeError, match="Model file not found"),
    ):
        backend_app.get_model()

    bad_xyxy = types.SimpleNamespace(conf=[0.9], cls=[0], xyxy=[None])
    model = MagicMock(return_value=[types.SimpleNamespace(boxes=[bad_xyxy])])
    model.names = {0: "cobra"}

    res = backend_app.run_detection(Image.new("RGB", (32, 32)), active_model=model, conf_threshold=0.5)
    assert res["detected"] is False
    assert res["boxes"] == []

    with pytest.raises(ValueError, match="conf_threshold"):
        backend_app.run_detection(Image.new("RGB", (32, 32)), active_model=model, conf_threshold="0.5")  # type: ignore[arg-type]


def test_detect_endpoints_return_503_when_model_missing_and_origins_fallback(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", " , , ")
    assert backend_app._allowed_origins() == ["*"]

    backend_app.app.state.model = None
    monkeypatch.setenv("SNAKE_MODEL_PATH", "does-not-exist.pt")
    client = TestClient(backend_app.app)

    img_resp = client.post("/detect/image", files={"file": ("snake.jpg", _jpeg_bytes(), "image/jpeg")})
    assert img_resp.status_code == 503

    vid_resp = client.post("/detect/video", files={"file": ("clip.mp4", b"fake-mp4", "video/mp4")})
    assert vid_resp.status_code == 503

    nan_img = client.post("/detect/image?conf=nan", files={"file": ("snake.jpg", _jpeg_bytes(), "image/jpeg")})
    assert nan_img.status_code in (400, 422)

    nan_vid = client.post("/detect/video?conf=nan", files={"file": ("clip.mp4", b"fake-mp4", "video/mp4")})
    assert nan_vid.status_code in (400, 422)


def test_env_config_parsers_clamp_and_fallback():
    assert backend_app._parse_confidence_threshold(None) == 0.40
    assert backend_app._parse_confidence_threshold("nan") == 0.40
    assert backend_app._parse_confidence_threshold("1.5") == 0.40
    assert backend_app._parse_confidence_threshold("0.75") == 0.75

    assert backend_app._parse_max_upload_mb(None) == 25
    assert backend_app._parse_max_upload_mb("abc") == 25
    assert backend_app._parse_max_upload_mb("0") == 1
    assert backend_app._parse_max_upload_mb("40") == 40





