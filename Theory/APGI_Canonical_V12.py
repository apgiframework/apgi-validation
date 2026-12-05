"""SSOT v1.2 minimal core — the canonical model-prediction runner.

Other Theory scripts are named experimental variants; their outputs must not
be presented as predictions of this minimal core.
"""

from apgi_core.v12 import run_demo


def run_analysis():
    model = run_demo()
    report = model.report()
    print(report)
    return report


if __name__ == "__main__":
    run_analysis()
