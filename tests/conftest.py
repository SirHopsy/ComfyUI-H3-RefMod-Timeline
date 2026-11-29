# The two test scripts run top to bottom as plain scripts (see the README). Under pytest, test_scripts.py runs them in
# a subprocess instead, so pytest does not import them as modules.
collect_ignore = ["test_logic.py", "test_run_mock.py"]
