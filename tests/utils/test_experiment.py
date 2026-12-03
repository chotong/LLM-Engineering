import hashlib
import json
import math

import jsonschema
import pytest

from llm_engineering.utils.experiment import digest, write_record

SCHEMA = {"type": "object", "required": ["loss"], "properties": {"loss": {"type": ["number", "null"]}}}


@pytest.fixture
def schema_path(tmp_path):
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(SCHEMA), encoding="utf-8")
    return path


def test_write_record_writes_a_non_finite_float_as_null(tmp_path, schema_path):
    write_record({"loss": math.nan}, tmp_path / "record.json", schema_path)
    assert json.loads((tmp_path / "record.json").read_text(encoding="utf-8")) == {"loss": None}


def test_write_record_refuses_a_record_its_schema_rejects_and_writes_no_file(tmp_path, schema_path):
    with pytest.raises(jsonschema.ValidationError):
        write_record({}, tmp_path / "record.json", schema_path)
    assert not (tmp_path / "record.json").exists()


def test_digest_is_the_sha256_of_the_bytes(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"abc")
    assert digest(path) == hashlib.sha256(b"abc").hexdigest()
