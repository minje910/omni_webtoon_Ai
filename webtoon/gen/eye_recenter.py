"""눈동자 이동(가로 워프): 눈 상자 안에서 눈꼬리는 고정, 눈동자 중심 c 를 d 만큼 옮기도록 가로로 늘이고 줄인다.

사시(두 눈동자가 코 쪽/바깥쪽으로 갈림) 수정용. 픽셀 단위로 눈동자만 오려 옮기면 줄무늬·흰 상자가 생겨서 워프를 쓴다.
좌표는 눈금 확대본에서 손으로 잰다(흰자 자동 검출은 속눈썹·하이라이트 때문에 불안정).
    py -3.12 webtoon/gen/eye_recenter.py src.png dst.png "[((x0,y0,x1,y1), 눈동자중심x, 이동px), ...]"
예(2026-10-29 차지원 2컷): "[((358,543,414,568),392,-6),((434,543,492,568),453,9)]"
"""
import numpy as np, sys
from PIL import Image
def warp(a, box, c, d):
    x0,y0,x1,y1=box
    xs=np.arange(x0,x1+1,dtype=float)
    u=np.interp(xs,[x0,c,x1],[0,d,0]); fx=xs+u          # 원본 x → 결과 x
    src=np.interp(xs,fx,xs)                               # 결과 x 가 가져올 원본 x
    reg=a[y0:y1,x0:x1+1].astype(float); out=np.empty_like(reg)
    i0=np.floor(src).astype(int)-x0; t=(src-np.floor(src))[None,:,None]
    i1=np.clip(i0+1,0,reg.shape[1]-1)
    out=reg[:,i0]*(1-t)+reg[:,i1]*t
    # 위아래 2줄은 원본과 섞어 이음매 방지
    for k,w in ((0,.33),(1,.66)):
        out[k]=reg[k]*(1-w)+out[k]*w; out[-1-k]=reg[-1-k]*(1-w)+out[-1-k]*w
    a[y0:y1,x0:x1+1]=np.clip(out,0,255).astype(np.uint8)
src,dst=sys.argv[1],sys.argv[2]; specs=eval(sys.argv[3])
a=np.asarray(Image.open(src).convert("RGB")).copy()
for box,c,d in specs: warp(a,box,c,d)
Image.fromarray(a).save(dst)
