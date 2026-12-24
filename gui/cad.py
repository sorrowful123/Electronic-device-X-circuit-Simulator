"""Reuse the offline editor, serving its static assets under the same strict CSP."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def editor_assets():
    here = Path(__file__).parent
    source = (here.parent / 'prototypes' / 'Device-Lab-regions.html').read_text(encoding='utf-8')
    panel = (here / 'static' / 'plane.html').read_text(encoding='utf-8')
    head, tail = source.split('<style>')
    css, body = tail.split('</style>')
    body, tail = body.split('<script>')
    js, end = tail.split('</script>')
    body = body.replace(' style="position:absolute"', '').replace('<main>', panel+'<main>')
    body = body.replace('離線模式', '<a href="/">回到一維</a>')
    body = body.replace('幾何、源項與邊界條件預覽，尚未執行求解。重新整理會重設。',
                        '請用「儲存模型」保留幾何與設定。重新整理會重設。')
    html = (head + '<link rel="stylesheet" href="/cad.css"><link rel="stylesheet" href="/plane.css">'
            + body + '<script src="/cad.js"></script><script src="/plane-model.js"></script>'
            + '<script src="/plane.js"></script>' + end)
    return {'/plane': (html.encode(), 'text/html'), '/cad.js': (js.encode(), 'text/javascript'),
            '/cad.css': (css.encode(), 'text/css')}
