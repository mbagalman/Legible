"""Plain-text, HTML, and Excel renderers for :class:`proctab.Table`.

Excel output requires the optional ``proctab[excel]`` extra. The renderer is
importable without openpyxl; calling it without the extra raises an actionable
``ImportError``.
"""

from proctab.render.excel import render_excel
from proctab.render.html import render_html
from proctab.render.text import render_text

__all__ = ["render_excel", "render_html", "render_text"]
