"""Render analytic uniform curves and finite fit means directly from the CSV."""
from pathlib import Path
import math,csv,statistics
root=Path(__file__).resolve().parent
groups={}
with (root/'results/gaussian.csv').open() as f:
    for r in csv.DictReader(f):
        if r['target']=='flat':
            v,k,d=[int(r[t]) for t in ('V','k','d')]
            L=math.log(v/k)
            groups.setdefault((v,k,d),[]).append([float(r[h])/L for h in ('joint','wide')])
def xy(c,y):
    return (48+c*286,174-150*y)
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="710" height="210" viewBox="0 0 710 210">']
def label(x,y,t,col='#1c394a'):
    svg.append(f'<text x="{x}" y="{y}" font-family="Libertinus Serif" font-size="15" fill="{col}">{t}</text>')
def path(points,color,w):
    data=' '.join('%.3f,%.3f'%p for p in points)
    svg.append(f'<polyline fill="none" points="{data}" stroke="{color}" stroke-width="{w}"/>')
for y in [0,.25,.5,.75,1]:
    path([xy(0,y),xy(1.5,y)],'#b8cbd4',.85)
    label(10,xy(0,y)[1]+5,str(y))
for c in [0,.25,.5,.75,1,1.25,1.5]:
    label(xy(c,0)[0]-7,195,str(c))
label(48,15,'Uniform target     KL / L')
label(504,192,'c = d / (k L)')
for i,(color,cap,legend) in enumerate([('#15615c',math.sqrt(.5),'Shared, total budget'),('#b35426',1,'Wide, same budget')]):
    def curve(c):
        x=math.sqrt(2*c)
        b=min(x,cap)
        return max(0,1-x*b+b*b/2)
    path([xy(j/200,curve(j/200)) for j in range(301)],color,2.5)
    path([(500,53+30*i),(520,53+30*i)],color,2.5)
    label(529,58+i*30,legend,color)
    for (V,k,d),vals in groups.items():
        x,y=xy(d/(k*math.log(V/k)),statistics.mean(v[i] for v in vals))
        svg.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3.3" fill="{color}" stroke="white" stroke-width=".5"/>')
label(501,118,'Dots are finite fit means')
label(501,139,'at the observed ratios.')
svg.append('</svg>')
print('\n'.join(svg))
