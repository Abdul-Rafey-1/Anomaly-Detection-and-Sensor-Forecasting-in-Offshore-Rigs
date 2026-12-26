"""Smoke-check the dashboard without opening the raw dataset."""
from pathlib import Path

from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

APP = Path(__file__).with_name("app.py")


def check(app, *, image=False):
    assert not app.exception, [element.message for element in app.exception]
    assert not app.warning, [element.value for element in app.warning]
    if image:
        assert app.get("image"), app.title[0].value


def page(route):
    app = AppTest.from_file(APP, default_timeout=30).run()
    if route:
        # AppTest's public switch_page accepts only file-based pages.
        app._page_hash = calc_hash(route)
        app.run()
    assert len(app.title) == 1
    return app


def exercise_views(route, stage_widget):
    app = page(route)
    stages = list(app.selectbox[stage_widget].options)
    for stage in stages:
        app.selectbox[stage_widget].select(stage).run()
        check(app, image=True)
        controls = app.radio if route == "c-results" else app.selectbox
        view_index = 0 if route == "c-results" else 1
        for view in list(controls[view_index].options):
            controls = app.radio if route == "c-results" else app.selectbox
            controls[view_index].set_value(view).run()
            check(app, image=True)
            assert app.dataframe or app.markdown


if __name__ == "__main__":
    for route in ("", "a-methods", "b-methods", "c-methods"):
        check(page(route), image=route != "c-methods")
    app = page("a-results")
    for sensor, expected, value in [("P-TPT", "ARIMA(1,1,0)", "3.562"),
                                    ("T-TPT", "Naive persistence", "1.331")]:
        app.segmented_control[0].set_value(sensor).run()
        app.radio[0].set_value(5).run()
        check(app, image=True)
        assert expected in app.success[0].value
        assert any(value in item.value for item in app.markdown)
        for horizon in (5, 30):
            app.radio[0].set_value(horizon).run()
            for regime in app.selectbox[0].options:
                app.selectbox[0].select(regime).run()
                check(app, image=True)
                assert any("vega" in node.type for node in app), (sensor, horizon, regime)
    exercise_views("b-results", 0)
    exercise_views("c-results", 0)
    app = page("b-results")
    app.selectbox[0].select("8B · Frozen supplementary test").run()
    app.selectbox[2].set_value(60).run()
    scores = app.dataframe[0].value
    rf = scores[scores.model.eq("RF")].iloc[0]
    assert rf.detected_events == 3 and rf.eligible_events == 11
    app = page("c-results")
    assert any("89/95" in item.value and "171.5" in item.value for item in app.markdown)
    app.selectbox[0].select("9C · Statistical detectors").run()
    app.selectbox[1].set_value("validation").run()
    scores = app.dataframe[0].value
    sd = scores[scores.method.eq("rolling_sd")].iloc[0]
    assert sd.detected_events == 89 and sd.monitored_events == 95
    assert round(sd.false_per_hour, 5) == 0.07988
    print("Seven pages, all result views, 12 forecast paths and saved headline metrics passed.")
