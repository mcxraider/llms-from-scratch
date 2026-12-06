import harness


def pytest_addoption(parser):
    parser.addoption(
        "--solution",
        action="store_true",
        help="Run tests against the reference solutions in solutions/ instead of your code.",
    )


def pytest_configure(config):
    if config.getoption("--solution"):
        harness.use_solutions()
