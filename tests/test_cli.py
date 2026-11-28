from mini_engine.__main__ import main


def test_cli_help_lists_backend_options(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["mini_engine", "--help"])
    try:
        main()
    except SystemExit as error:
        assert error.code == 0
    output = capsys.readouterr().out
    assert "--sampling-backend {torch,cuda}" in output
    assert "--quant-backend {reference,dandan}" in output
    assert "--ops-backend {auto,dandan}" in output
