import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import yaml

from scripts.check_claims import check


class Sources(unittest.TestCase):
    def test_bad_sources_are_rejected(self):
        record = dict(id="case", engine="engine", task="task", hardware="cpu",
                      claim="1 s", label="MEASURED", artifact="run.csv")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "claims.yaml"
            for source in [{}, {"title":"No URL"}, {"url":"httpExample"},
                           {"url":"https://"}, {"url":"https://["}, {"url":123}, "text"]:
                record["source"] = source
                path.write_text(yaml.safe_dump({"claims":[record]}), encoding="utf-8")
                with self.subTest(source=source), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(check(path), 1)
