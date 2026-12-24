"""Headless execution of the Streamlit app via streamlit.testing.v1.AppTest.

Fails loudly if the app raises, and exercises each of the four modules.
"""
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest

APP = ROOT / "app" / "app.py"

def report(errors, header: str) -> None:
    print(header)
    for e in errors:
        print("  -", e.value)
        tb = getattr(e.value, "__traceback__", None)
        if tb is not None:
            traceback.print_exception(type(e.value), e.value, tb)
    sys.exit(1)


def main() -> None:
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()

    if at.exception:
        report(at.exception, "EXCEPTION on initial run:")

    print(f"initial run OK | titles: {[t.value for t in at.title][:3]}")
    print(f"  metrics rendered: {len(at.metric)}")
    print(f"  tabs: {[t.label for t in at.tabs]}")
    print(f"  plotly charts: {len(at.get('plotly_chart'))}")
    print(f"  dataframes: {len(at.dataframe)}")
    print(f"  warnings: {[w.value for w in at.warning]}")
    print(f"  errors:   {[e.value for e in at.error]}")

    # All four tabs execute during every run (Streamlit tabs are not lazy),
    # so the initial run above already covered modules ①-④. Verify coverage.
    if len(at.tabs) != 4:
        print("FAIL: expected 4 tabs, found %d" % len(at.tabs))
        sys.exit(1)
    print("all 4 modules executed | errors:", [e.value for e in at.error])

    # exercise sidebar filters: pick machines + modes
    multiselects = at.sidebar.multiselect
    if len(multiselects) > 1:
        multiselects[1].set_value([5])
    at.run()
    if at.exception:
        report(at.exception, "EXCEPTION after filter change:")
    print("filter change OK | metrics:", len(at.metric))

    # press the "Classify now" button (module 1 real-time prediction)
    buttons = [b for b in at.button if "Classify" in b.label]
    if buttons:
        buttons[0].click()
        at.run()
        if at.exception:
            report(at.exception, "EXCEPTION after Classify click:")
        print("Classify-now OK")
    else:
        print("note: Classify button not found (labels:",
              [b.label for b in at.button], ")")

    print("\nAPPTEST PASSED")


if __name__ == "__main__":
    main()
