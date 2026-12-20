from rcr import cli


def test_cli_reports_unreachable_backend(capsys, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    code = cli.main(["ask", "hi", "--lexical", "-m", "ollama:none"])
    assert code == 1
    assert "cannot reach" in capsys.readouterr().err
