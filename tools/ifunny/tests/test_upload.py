"""Session resolution for the parallel uploader, without any network call.

The AWS CLI can hold a login session that boto3 1.35 cannot read, and that is
the shape of the operator's own profile, so the fallback matters.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

from ifunny import export

try:
    import boto3  # noqa: F401
except ImportError:  # pragma: no cover - depends on the environment
    boto3 = None


@unittest.skipIf(boto3 is None, "boto3 is needed to resolve a session")
class SessionTest(unittest.TestCase):
    def test_a_plain_profile_that_answers_sts_is_used_as_is(self) -> None:
        session = mock.Mock()
        with mock.patch("boto3.Session", return_value=session) as made:
            out = export._session("agents", "us-east-2")
        self.assertIs(out, session)
        made.assert_called_once_with(profile_name="agents", region_name="us-east-2")

    def test_a_login_session_falls_back_to_refreshable_cli_keys(self) -> None:
        broken = mock.Mock()
        broken.client.return_value.get_caller_identity.side_effect = Exception("no keys")
        printed = "\n".join(
            [
                "export AWS_ACCESS_KEY_ID=akid",
                "export AWS_SECRET_ACCESS_KEY=secret",
                "export AWS_SESSION_TOKEN=token",
                "export AWS_CREDENTIAL_EXPIRATION=2099-01-01T00:00:00+00:00",
            ]
        )
        done = mock.Mock(returncode=0, stdout=printed)
        with mock.patch("boto3.Session", return_value=broken), mock.patch(
            "subprocess.run", return_value=done
        ), mock.patch(
            "botocore.credentials.RefreshableCredentials.create_from_metadata"
        ) as made:
            export._session("agents", "us-east-2")
        meta = made.call_args.kwargs["metadata"]
        self.assertEqual(meta["access_key"], "akid")
        self.assertEqual(meta["token"], "token")
        self.assertEqual(meta["expiry_time"], "2099-01-01T00:00:00+00:00")
        self.assertEqual(made.call_args.kwargs["method"], "aws configure export-credentials")
        self.assertTrue(callable(made.call_args.kwargs["refresh_using"]))

    def test_the_refresh_windows_fit_a_short_lived_login(self) -> None:
        # The default 15/10-minute windows make every signer call take the lock
        # when the keys live about 11 minutes, and the transfer crawls.
        built = mock.Mock()
        built.create_from_metadata.return_value = mock.Mock()
        broken = mock.Mock()
        broken.client.return_value.get_caller_identity.side_effect = Exception("no keys")
        done = mock.Mock(
            returncode=0,
            stdout="export AWS_ACCESS_KEY_ID=akid\nexport AWS_CREDENTIAL_EXPIRATION=2099-01-01T00:00:00+00:00",
        )
        with mock.patch("boto3.Session", return_value=broken), mock.patch(
            "subprocess.run", return_value=done
        ), mock.patch(
            "botocore.credentials.RefreshableCredentials.create_from_metadata",
            built.create_from_metadata,
        ):
            export._session("agents", "us-east-2")
        kwargs = built.create_from_metadata.call_args.kwargs
        self.assertEqual(kwargs["advisory_timeout"], 300)
        self.assertEqual(kwargs["mandatory_timeout"], 120)
        self.assertLess(kwargs["mandatory_timeout"], kwargs["advisory_timeout"])

    def test_the_refresh_callback_asks_the_cli_again(self) -> None:
        printed = "\n".join(
            [
                "export AWS_ACCESS_KEY_ID=akid",
                "export AWS_SECRET_ACCESS_KEY=secret",
                "export AWS_SESSION_TOKEN=token",
            ]
        )
        done = mock.Mock(returncode=0, stdout=printed)
        with mock.patch("subprocess.run", return_value=done) as made:
            meta = export._cli_credentials("agents")
            again = export._cli_credentials("agents")
        self.assertEqual(meta["access_key"], "akid")
        self.assertEqual(again["access_key"], "akid")
        self.assertEqual(made.call_count, 2, "each call must ask the CLI, not cache")

    def test_a_missing_cli_does_not_raise(self) -> None:
        with mock.patch("subprocess.run", side_effect=OSError("no aws")):
            self.assertIsNone(export._cli_credentials("agents"))


class ReflectionTest(unittest.TestCase):
    def test_the_refresh_returns_the_new_keys_not_the_old(self) -> None:
        # The callback must read the CLI again, so a refreshed login replaces
        # the expired one instead of returning the same dead key.
        first = mock.Mock(returncode=0, stdout="export AWS_ACCESS_KEY_ID=old")
        second = mock.Mock(returncode=0, stdout="export AWS_ACCESS_KEY_ID=new")
        with mock.patch("subprocess.run", side_effect=[first, second]):
            self.assertEqual(export._cli_credentials("p")["access_key"], "old")
            self.assertEqual(export._cli_credentials("p")["access_key"], "new")


class DryRunTest(unittest.TestCase):
    def test_a_dry_run_names_every_key_and_writes_nothing(self) -> None:
        import tempfile

        tmp = tempfile.mkdtemp(prefix="ifunny-dry-")
        first = os.path.join(tmp, "a.jpg")
        with open(first, "wb") as fh:
            fh.write(b"x" * 10)
        plan = export.plan_s3([tmp], "bucket", "prefix", root=tmp)
        with mock.patch("boto3.client") as client:
            out = export.upload_s3_parallel(plan, dry_run=True)
        self.assertEqual(out["reason"], "dry run")
        self.assertEqual(out["count"], 1)
        self.assertEqual(out["total_bytes"], 10)
        client.assert_not_called()


@unittest.skipIf(boto3 is None, "boto3 is needed for the transfer config")
class ContentTypeTest(unittest.TestCase):
    def test_each_object_gets_the_type_of_its_own_file(self) -> None:
        # The old upload sent `image/jpeg` for every object, so the README and
        # the JSONL files of a corpus were served as pictures.
        import tempfile

        names = ("a.jpg", "b.png", "memes.jsonl", "memes.parquet", "README.md", "vocabulary.json")
        with tempfile.TemporaryDirectory(prefix="ifunny-types-") as tmp:
            for name in names:
                with open(os.path.join(tmp, name), "wb") as fh:
                    fh.write(b"x")
            plan = export.plan_s3([tmp], "bucket", "prefix", root=tmp)
            session = mock.Mock()
            with mock.patch.object(export, "_session", return_value=session):
                out = export.upload_s3_parallel(plan, workers=1)
        self.assertTrue(out["uploaded"])
        sent = {
            call.args[2]: call.kwargs["ExtraArgs"]["ContentType"]
            for call in session.client.return_value.upload_file.call_args_list
        }
        self.assertEqual(
            sent,
            {
                "prefix/a.jpg": "image/jpeg",
                "prefix/b.png": "image/png",
                "prefix/memes.jsonl": "application/x-ndjson",
                "prefix/memes.parquet": "application/vnd.apache.parquet",
                "prefix/README.md": "text/markdown; charset=utf-8",
                "prefix/vocabulary.json": "application/json",
            },
        )


if __name__ == "__main__":
    unittest.main()
