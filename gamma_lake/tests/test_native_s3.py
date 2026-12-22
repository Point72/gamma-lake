"""The native engine against S3, served by a local moto server."""

import json
import os

import polars as pl
import pyarrow as pa
import pytest
from deltalake import DeltaTable, write_deltalake
from polars.testing import assert_frame_equal

from gamma_lake import DeltaOptions, GammaFeatureLake, gamma_lake as native
from gamma_lake.native import NativeLake
from gamma_lake.tests._model import KEYS, frame, keys

moto_server = pytest.importorskip("moto.server")
moto_auth = pytest.importorskip("moto.core.authorization")
boto3 = pytest.importorskip("boto3")

BUCKET = "lake-bucket"
POLICY = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "s3:*", "Resource": "*"}]}
ROWS = frame(keys(range(1, 4), "a"), f=1)
SCHEMA = pa.schema([("timestamp", pa.timestamp("us", "UTC")), ("symbol", pa.string())])


@pytest.fixture(scope="module")
def server():
    """An endpoint with a bucket, and the key of an IAM user allowed to use it."""
    server = moto_server.ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    try:
        host, port = server.get_host_and_port()
        endpoint = f"http://{host}:{port}"
        setup = {"endpoint_url": endpoint, "region_name": "us-east-1", "aws_access_key_id": "setup", "aws_secret_access_key": "setup"}
        iam = boto3.client("iam", **setup)
        iam.create_user(UserName="lake")
        iam.put_user_policy(UserName="lake", PolicyName="s3", PolicyDocument=json.dumps(POLICY))
        key = iam.create_access_key(UserName="lake")["AccessKey"]
        boto3.client("s3", **setup).create_bucket(Bucket=BUCKET)
        yield endpoint, key["AccessKeyId"], key["SecretAccessKey"]
    finally:
        server.stop()


@pytest.fixture
def s3(server, tmp_path, monkeypatch):
    """The server, with no AWS settings in the environment."""
    for name in list(os.environ):
        if name.startswith("AWS_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    return server


def options(endpoint, key_id=None, secret=None, **extra) -> DeltaOptions:
    credentials = {} if key_id is None else {"AWS_ACCESS_KEY_ID": key_id, "AWS_SECRET_ACCESS_KEY": secret}
    return DeltaOptions(storage_options={"AWS_ENDPOINT_URL": endpoint, "AWS_ALLOW_HTTP": "true", "AWS_REGION": "us-east-1", **credentials, **extra})


def test_a_lake_on_s3_is_created_written_and_reopened(s3):
    _, _, secret = s3
    base_path, delta_options = f"s3://{BUCKET}/lakes/one", options(*s3)
    uninitialized = GammaFeatureLake(base_path=base_path, delta_options=delta_options)
    assert uninitialized._native is None

    lake = uninitialized.initialize()
    lake.add_features(ROWS, owner="me")
    expected = lake.read(["f"])

    reopened = GammaFeatureLake(base_path=base_path, delta_options=delta_options)
    assert reopened._native is not None
    assert_frame_equal(reopened.read(["f"]), expected)
    assert expected["f"].to_list() == [1.0, 2.0, 3.0]
    assert secret not in repr(reopened)


def test_credentials_come_from_the_environment_when_options_omit_them(s3, tmp_path, monkeypatch):
    endpoint, key_id, secret = s3
    # With a custom endpoint, the AWS credential chain runs only when forced.
    delta_options = options(endpoint, AWS_FORCE_CREDENTIAL_LOAD="true")
    with pytest.raises(RuntimeError, match="credential"):
        NativeLake.create(f"s3://{BUCKET}/lakes/profile", SCHEMA, delta_options=delta_options)
    (tmp_path / "credentials").write_text(f"[lake]\naws_access_key_id = {key_id}\naws_secret_access_key = {secret}\n")
    monkeypatch.setenv("AWS_PROFILE", "lake")
    lake = NativeLake.create(f"s3://{BUCKET}/lakes/profile", SCHEMA, delta_options=delta_options)
    lake.add_features(ROWS)
    assert lake.read(["f"])["f"].to_list() == [1.0, 2.0, 3.0]


def test_a_wrong_key_is_refused_without_revealing_it(s3):
    endpoint, key_id, _ = s3
    bogus = "not-the-secret-0123456789"
    # moto checks signatures of only some requests correctly, so authentication is on just where a request must fail.
    with moto_auth.enable_iam_authentication(), pytest.raises(RuntimeError) as error:
        NativeLake.create(
            f"s3://{BUCKET}/lakes/bogus",
            SCHEMA,
            delta_options=options(endpoint, key_id, bogus),
        )
    assert bogus not in str(error.value)


def test_tables_on_s3_are_scanned_in_the_order_of_their_files_statistics(s3):
    """Sorted files committed in reverse read without a sort, so the scanned files' S3 paths match their ranks."""
    base_path, delta_options = f"s3://{BUCKET}/lakes/ordered", options(*s3)
    lake = GammaFeatureLake(base_path=base_path, delta_options=delta_options).initialize()
    rows = frame(keys(range(1, 21), "abc"), f=1)
    lake.add_features(rows, owner="me")
    storage = {**delta_options.storage_options, "AWS_S3_ALLOW_UNSAFE_RENAME": "true"}
    addr = lake.feature_metadata_frame().collect()["table_addr"].item()
    for path in (lake.index, lake.get_path(addr)):
        stored = pl.from_arrow(DeltaTable(path, storage_options=storage).to_pyarrow_table()).sort(KEYS)
        pieces = [stored.slice(i, 15) for i in range(0, stored.height, 15)][::-1]
        for i, piece in enumerate(pieces):
            write_deltalake(path, piece.rechunk().to_arrow(), mode="append" if i else "overwrite", storage_options=storage)
    before = native._ordered_scan_fallbacks(), native._sorted_scans()
    assert_frame_equal(lake.read(["f"]).select(rows.columns), rows)
    assert (native._ordered_scan_fallbacks(), native._sorted_scans()) == before


def test_writers_holding_stale_handles_keep_each_others_commits(s3):
    base_path, delta_options = f"s3://{BUCKET}/lakes/shared", options(*s3)
    first = NativeLake.create(base_path, SCHEMA, delta_options=delta_options)
    second = NativeLake(base_path, delta_options=delta_options)
    first.add_features(ROWS)
    second.add_features(ROWS.rename({"f": "g"}))
    result = NativeLake(base_path, delta_options=delta_options).read(["f", "g"])
    assert result["f"].to_list() == result["g"].to_list() == [1.0, 2.0, 3.0]
