"""Portable SVG preview of the atlas scene. Native VSDX export uses Draw-RadarVisio.ps1."""
from html import escape
from pathlib import Path


def write_preview(scene, out: Path):
    width, height = scene['width'], scene['height']
    page_links = []
    for number, page in enumerate(scene['pages'], 1):
        shapes = page['shapes']
        title = escape(page['name'])
        colors = sorted({s['edge'] for s in shapes if s.get('arrow')})
        marker = {c:f'arrow{i}' for i,c in enumerate(colors)}
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" style="background:white">',
               f'<title>{title}</title>', '<defs>']
        for c, key in marker.items():
            svg.append(f'<marker id="{key}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L8 4 L0 8 Z" fill="{c}"/></marker>')
        svg.append('</defs>')
        for s in shapes:
            kind, x, y = s['kind'], s['x'], s['y']
            edge = s.get('edge') or 'none'
            attrs = f'fill="{s.get("fill") or "none"}" stroke="{edge}" stroke-width="{s.get("weight",1)}"'
            if s.get('dash'):attrs += ' stroke-dasharray="6 4"'
            if kind == 'line':
                if s.get('arrow'):attrs += f' marker-end="url(#{marker[edge]})"'
                svg.append(f'<line x1="{x}" y1="{y}" x2="{s["x2"]}" y2="{s["y2"]}" {attrs}/>')
                continue
            w,h = s['w'],s['h']
            if kind == 'rect':svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" {attrs}/>')
            elif kind == 'ellipse':svg.append(f'<ellipse cx="{x+w/2}" cy="{y+h/2}" rx="{w/2}" ry="{h/2}" {attrs}/>')
            else:raise ValueError('Unknown atlas shape: '+kind)
            if not s.get('text'):continue
            size,align = s['size'],s.get('align','center')
            anchor,px = {'left':('start',x),'center':('middle',x+w/2),'right':('end',x+w)}[align]
            lines = s['text'].splitlines()
            font = escape(s.get('font') or 'Microsoft YaHei',quote=True)
            style = f'font-family="{font}, Noto Sans CJK SC, sans-serif" font-weight="{700 if s.get("bold") else 400}"'
            if s.get('italic'):style += ' font-style="italic"'
            svg.append(f'<text text-anchor="{anchor}" fill="{s["fg"]}" font-size="{size}" {style}>')
            for i,line in enumerate(lines):
                baseline = y+h*.5+size*.34+(i-(len(lines)-1)*.5)*size*1.15
                svg.append(f'<tspan x="{px}" y="{baseline}">{escape(line)}</tspan>')
            svg.append('</text>')
        svg.append('</svg>')
        filename=f'page-{number:02}.svg'
        (out/filename).write_text(''.join(svg),encoding='utf8')
        page_links.append((title,filename))
    links=' · '.join(f'<a href="#p{i}">{title}</a>' for i,(title,_) in enumerate(page_links,1))
    pages=''.join(f'<figure id="p{i}"><a href="{f}"><img src="{f}" alt="{title}"/></a></figure>'
                  for i,(title,f) in enumerate(page_links,1))
    (out/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>K3 硬件架构图册</title>'
        '<style>body{font:16px/1.7 sans-serif;max-width:1200px;margin:2em auto;padding:0 12px}a{color:#245788}'
        'figure{margin:2em 0}img{width:100%;height:auto}</style><h1>K3 硬件架构与数据通路</h1>'
        f'<nav>{links}</nav>{pages}</html>', encoding='utf8')
