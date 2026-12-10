import pondrs


def test_version_is_exported() -> None:
    assert isinstance(pondrs.__version__, str)
    assert pondrs.__version__.count(".") == 2
