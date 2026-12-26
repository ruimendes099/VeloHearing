import shutil
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from velohearing.config import Config
from velohearing.webapp import create_app

AUTH = ("x", "test-password-123")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_upload_report_delete(tmp_path):
    cfg = Config(tmp_path / "data", tmp_path / "outputs", 16000, 1)

    def fake_analyze(case_id, cfg, review):
        out = cfg.outputs_dir / case_id
        out.mkdir(parents=True)
        (out / "r.relatorio.md").write_text("relatório")
        (out / "r.analysis.json").write_text('{"transcript": ["[00:00:00.000] olá"]}')
        return [out / "r.relatorio.md"]

    wav = tmp_path / "teste.wav"
    sf.write(wav, np.zeros(16000), 16000)
    with TestClient(create_app(cfg, AUTH[1], analyze=fake_analyze)) as c:
        assert c.get("/").status_code == 401
        with open(wav, "rb") as f:
            c.post("/upload", auth=AUTH, files={"audio": ("teste.wav", f)})
        for _ in range(100):
            page = c.get("/", auth=AUTH).text
            if "concluído" in page:
                break
            time.sleep(0.1)
        case = next(cfg.data_dir.iterdir()).name
        assert c.get(f"/report/{case}", auth=AUTH).text == "relatório"
        assert c.get(f"/transcript/{case}", auth=AUTH).text == "[00:00:00.000] olá\n"
        c.post(f"/delete/{case}", auth=AUTH)
        assert not list(cfg.data_dir.iterdir())
