from setuptools import setup


setup(
    name="peerliv-shared",
    version="0.1.0",
    packages=["shared", "shared.cost", "shared.internal_api", "shared.schemas"],
    package_dir={"shared": "."},
    install_requires=[
        "fastmcp>=0.1.0",
        "httpx>=0.27.0",
        "pydantic>=2.7.0",
        "pydantic-settings>=2.2.1",
        "PyYAML>=6.0.0",
        "microsoft-opentelemetry==1.3.7",
    ],
)
