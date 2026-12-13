import os
import sys
import types
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


class _DummyCtx:
    def __enter__(self): return self
    def __exit__(self, *args): return False


class _DummyCol(_DummyCtx):
    def button(self, *a, **kw): return False
    def selectbox(self, *a, **kw): return kw.get("options", ["auto"])[kw.get("index", 0)]
    def text_input(self, *a, **kw): return kw.get("value", "")
    def checkbox(self, *a, **kw): return kw.get("value", False)
    def metric(self, *a, **kw): pass
    def markdown(self, *a, **kw): pass
    def caption(self, *a, **kw): pass
    def progress(self, *a, **kw): pass


class _SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)
    def __setattr__(self, name, value):
        self[name] = value


def _build_st_stub():
    st = types.ModuleType("streamlit")
    st.session_state = _SessionState()
    st.secrets = {}
    st.set_page_config = lambda **kw: None
    st.markdown = lambda *a, **kw: None
    st.caption = lambda *a, **kw: None
    st.divider = lambda *a, **kw: None
    st.write = lambda *a, **kw: None
    st.info = lambda *a, **kw: None
    st.success = lambda *a, **kw: None
    st.warning = lambda *a, **kw: None
    st.error = lambda *a, **kw: None
    st.video = lambda *a, **kw: None
    st.image = lambda *a, **kw: None
    st.code = lambda *a, **kw: None
    st.download_button = lambda *a, **kw: False
    st.button = lambda *a, **kw: False
    st.radio = lambda *a, **kw: kw.get("options", ["💬 AI Chat"])[0]
    st.selectbox = lambda *a, **kw: kw.get("options", ["auto"])[kw.get("index", 0)]
    st.text_input = lambda *a, **kw: kw.get("value", "")
    st.text_area = lambda *a, **kw: kw.get("value", "")
    st.checkbox = lambda *a, **kw: kw.get("value", False)
    st.slider = lambda *a, **kw: kw.get("value", 90)
    st.chat_input = lambda *a, **kw: None
    st.file_uploader = lambda *a, **kw: None
    st.progress = lambda *a, **kw: types.SimpleNamespace(progress=lambda v: None)
    st.empty = lambda: types.SimpleNamespace(markdown=lambda *a, **kw: None)
    st.rerun = lambda: None
    st.stop = lambda: None
    st.sidebar = _DummyCtx()
    st.columns = lambda spec: [_DummyCol() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.tabs = lambda names: [_DummyCtx() for _ in names]
    st.expander = lambda *a, **kw: _DummyCtx()
    st.container = lambda *a, **kw: _DummyCtx()
    st.chat_message = lambda *a, **kw: _DummyCtx()
    st.spinner = lambda *a, **kw: _DummyCtx()
    st.status = lambda *a, **kw: _DummyCtx()

    def _cache_dec(*dargs, **dkwargs):
        if dargs and callable(dargs[0]) and not dkwargs:
            fn = dargs[0]
            fn.clear = lambda: None
            return fn
        def _wrap(fn):
            fn.clear = lambda: None
            return fn
        return _wrap

    st.cache_resource = _cache_dec
    st.cache_data = _cache_dec
    return st


class TestAppStartup(unittest.TestCase):
    def test_app_executes_and_deduplicates_reruns(self):
        sys.modules["streamlit"] = _build_st_stub()
        import app as aria_app

        self.assertIn("session_id", aria_app.st.session_state)
        self.assertIn("chat_history", aria_app.st.session_state)
        self.assertFalse(aria_app._is_duplicate_prompt("Hello ARIA 7.0"))
        self.assertTrue(aria_app._is_duplicate_prompt("Hello ARIA 7.0"))
        self.assertFalse(aria_app._is_duplicate_prompt("Different prompt"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
