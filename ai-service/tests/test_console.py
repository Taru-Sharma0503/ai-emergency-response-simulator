import pytest

from app.simulation.console import main


def test_console_prints_labelled_summary(capsys):
    assert main(["--seed", "1", "--ticks", "30"]) == 0
    out = capsys.readouterr().out
    assert "synthetic data" in out
    assert "policy=baseline seed=1 ticks=30" in out
    assert "incidents created:" in out
    assert "hospital beds used:" in out


def test_console_events_flag_prints_log(capsys):
    assert main(["--seed", "1", "--ticks", "30", "--events"]) == 0
    out = capsys.readouterr().out
    assert "incident_created" in out
    assert "ambulance_dispatched" in out


def test_console_is_reproducible(capsys):
    main(["--seed", "5", "--ticks", "60"])
    first = capsys.readouterr().out
    main(["--seed", "5", "--ticks", "60"])
    assert capsys.readouterr().out == first


def test_console_rejects_unknown_policy():
    with pytest.raises(SystemExit):
        main(["--policy", "teleport"])