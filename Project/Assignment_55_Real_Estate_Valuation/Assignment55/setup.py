from setuptools import setup, find_packages

setup(
    name="proptech_audit",
    version="0.1.0",
    description="Helper library for Assignment 55: Multi-Modal Real Estate Valuation",
    packages=find_packages(include=["proptech_audit", "proptech_audit.*"]),
    python_requires=">=3.9",
    install_requires=["numpy", "pandas", "numba", "scipy"],
    extras_require={"spark": ["pyspark"], "dl": ["torch"]},
)
