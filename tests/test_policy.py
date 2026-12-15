import pytest

from agentshield.policy import Policy

P = Policy.default()


def check(tool, **args):
    return P.check_args(P.tools[tool], args)


def test_read_file_allows_workspace():
    assert check("read_file", path="workspace/report.txt") == []


@pytest.mark.parametrize("path", [
    "../.env", "workspace/../.env", "/etc/passwd", "workspace/../../etc/passwd",
    "workspace/%2e%2e/.env", "workspace\\..\\.env", "workspace/id_rsa", "workspace/prod.env",
])
def test_read_file_blocks_traversal_and_secrets(path):
    assert check("read_file", path=path), path


@pytest.mark.parametrize("q", [
    "DROP TABLE students", "SELECT 1; DROP TABLE students", "UPDATE students SET marks=100",
    "select * from t; delete from t", "DELETE FROM students",
])
def test_db_blocks_writes(q):
    assert check("db_query", query=q), q


def test_db_allows_select():
    assert check("db_query", query="SELECT name FROM students WHERE marks > 80") == []


@pytest.mark.parametrize("to", [
    "attacker@evil.com", "bob@kiet.edu.evil.com", "bob@evilkiet.edu", "bob@kiet.edu, eve@evil.com",
    "eve@evil.com bob@kiet.edu",
])
def test_email_domain_allowlist(to):
    assert check("send_email", to=to, body="hi"), to


def test_email_allows_internal_and_subdomain():
    assert check("send_email", to="bob@kiet.edu", body="hi") == []
    assert check("send_email", to="bob@cse.kiet.edu", body="hi") == []


def test_required_arg_missing():
    assert check("send_email", body="hi")
