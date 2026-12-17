"""Step C: フォーム類似度解析・時系列比較。

主な入口:
    from form_analysis import FormAnalyzer
    analyzer = FormAnalyzer.from_dir("form_analysis/templates")
    result = analyzer.analyze(json_dict, motion="forehand")
"""

__all__ = ["FormAnalyzer"]


def __getattr__(name):  # torch 等の重い依存を必要になるまで読み込まない
    if name == "FormAnalyzer":
        from .analyzer import FormAnalyzer
        return FormAnalyzer
    raise AttributeError(name)
