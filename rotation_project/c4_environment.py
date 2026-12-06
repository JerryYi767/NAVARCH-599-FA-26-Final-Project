"""Version checks specific to C; A/B can run without escnn installed."""

from importlib.metadata import PackageNotFoundError, version


def dependency_versions():
    packages = ("escnn", "lie-learn", "scipy", "joblib", "pymanopt", "autograd",
                "requests", "certifi", "charset-normalizer", "idna", "urllib3")
    versions = {name: version(name) for name in packages}
    # escnn can fall back to numerical SO(3) coefficients without this extension.
    try:
        versions["py3nj"] = version("py3nj")
    except PackageNotFoundError:
        versions["py3nj"] = None
    return versions


def verify_dependencies(identity):
    if identity.get("c4_dependencies") != dependency_versions():
        raise ValueError("C4 dependency versions differ from this environment")
