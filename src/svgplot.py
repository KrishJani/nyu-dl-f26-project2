"""Tiny dependency-free SVG line plots (matplotlib is not in the pinned env, and the
shared overlay can't be rebuilt while jobs have it mounted)."""
from html import escape

COLORS = ['#2a6fdb', '#e07b39', '#3a9e5c', '#c0392b', '#8e44ad', '#7f8c8d', '#16a085', '#d35400']


def panel(series, x0, y0, w, h, title, ylim=None):
    """series: list of (label, xs, ys). Returns SVG fragment."""
    pts = [(x, y) for _, xs, ys in series for x, y in zip(xs, ys) if y is not None]
    out = [f'<text x="{x0 + w / 2}" y="{y0 - 8}" text-anchor="middle" font-size="13" font-weight="bold">{escape(title)}</text>',
           f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#999"/>']
    if not pts:
        return '\n'.join(out + [f'<text x="{x0 + w / 2}" y="{y0 + h / 2}" text-anchor="middle" font-size="12">no data</text>'])
    xmin, xmax = min(p[0] for p in pts), max(p[0] for p in pts)
    ymin, ymax = ylim if ylim else (min(p[1] for p in pts), max(p[1] for p in pts))
    xmax = xmax if xmax > xmin else xmin + 1
    ymax = ymax if ymax > ymin else ymin + 1
    sx = lambda x: x0 + (x - xmin) / (xmax - xmin) * w
    sy = lambda y: y0 + h - (y - ymin) / (ymax - ymin) * h
    for i in range(5):  # y grid + labels
        v = ymin + (ymax - ymin) * i / 4
        out.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="#eee"/>')
        out.append(f'<text x="{x0 - 5}" y="{sy(v) + 4:.1f}" text-anchor="end" font-size="10">{v:.2f}</text>')
    for v in (xmin, (xmin + xmax) / 2, xmax):
        out.append(f'<text x="{sx(v):.1f}" y="{y0 + h + 14}" text-anchor="middle" font-size="10">{v:.0f}</text>')
    for k, (label, xs, ys) in enumerate(series):
        c = COLORS[k % len(COLORS)]
        p = ' '.join(f'{sx(x):.1f},{sy(y):.1f}' for x, y in zip(xs, ys) if y is not None)
        if p:
            out.append(f'<polyline fill="none" stroke="{c}" stroke-width="1.5" points="{p}"/>')
            if len(xs) <= 40:
                out += [f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.5" fill="{c}"/>' for x, y in zip(xs, ys) if y is not None]
        out.append(f'<text x="{x0 + w + 8}" y="{y0 + 14 + 15 * k}" font-size="11" fill="{c}">{escape(label)}</text>')
    return '\n'.join(out)


def write_svg(path, panels, width=820, panel_h=220):
    """panels: list of dicts(title, series, ylim=None)."""
    body, y = [], 30
    for p in panels:
        body.append(panel(p['series'], 60, y, width - 220, panel_h, p['title'], p.get('ylim')))
        y += panel_h + 60
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{y}" font-family="sans-serif">'
           f'<rect width="100%" height="100%" fill="white"/>\n' + '\n'.join(body) + '\n</svg>\n')
    with open(path, 'w') as f:
        f.write(svg)


def moving_average(ys, k=10):
    out, acc = [], []
    for y in ys:
        acc.append(y)
        acc = acc[-k:]
        out.append(sum(acc) / len(acc))
    return out
