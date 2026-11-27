# Sagrada ticket: process notes (v3, current)

Nick asked for a 3D ticket made of stained glass, ticket-shaped, no text, and then for the design to be taken from a real Sagrada Familia window section. This version is built from a real photo, with no AI image generation.

## Source photo
"Sagrada Familia Stained Glass 10" by Ank Kumar, CC BY-SA 4.0, Wikimedia Commons: https://commons.wikimedia.org/wiki/File:Sagrada_Familia_Stained_Glass_10.jpg
Original 6000 x 4000. The section used is three lancet windows (lower right of the photo): red/orange on the left, red turning to blue in the middle, blue/teal on the right.

## Steps
1. Crop the three lancets from the full-resolution photo and rotate 8 degrees plus a small horizontal shear so the window verticals stand upright (the photo is shot from below at an angle).
2. Crop a 1230 x 615 section where all three windows have glass (photos/sagrada-window-source.jpg).
3. Find the stone mullions (light, low-chroma pixels) and shrink the two wide bands so the section reads as a ticket. The left band becomes the stub divider with a perforation of holes; the other band stays a dark divider.
4. Trace the panes: SLIC superpixels (about 2600) on the smoothed photo, merged by color distance (RAG threshold 7). Each traced facet is filled with the median color of that pane in the photo, with a modest saturation boost. Pale, low-saturation facets (the lead came catching light) become dark lead. Pane edges are drawn as lead lines.
5. Ticket silhouette: rounded rectangle, semicircle notches at the stub divider, perforation holes, thin graphite frame.
6. 3D render: backlit glow, a soft sheen, a perspective tilt, a thick glass edge, and the colored light of the panes projected onto the surface below. Pure numpy/OpenCV, no text anywhere.

## Result
photos/sagrada-ticket-glass.jpg (1000 px wide). Side by side with photos/sagrada-window-source.jpg on the page.

## Earlier versions (replaced)
AI-generated cartoon ticket and AI-generated glass ticket: see notes/sagrada-ticket-prompt.md for those exact prompts.

## Code
### seg.py
```python
import numpy as np, cv2
from skimage import segmentation, color, graph, morphology
im=cv2.imread('rot2.png')[:,:,::-1]
im=cv2.warpAffine(np.ascontiguousarray(im),np.float32([[1,-0.062,0.062*957],[0,1,0]]),(im.shape[1],im.shape[0]),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
x0,y0,x1,y1=270,650,1500,1265
c=im[y0:y1,x0:x1].copy()
cv2.imwrite('ticket_src.png',c[:,:,::-1])
sm=cv2.bilateralFilter(c,9,40,9)
lab=color.rgb2lab(sm)
# stone mask: light, low chroma
L,a,b=lab[...,0],lab[...,1],lab[...,2]
chroma=np.hypot(a,b)
stone=((L>42)&(chroma<22)&(np.abs(a)<9))
stone=morphology.remove_small_objects(stone,3000)
stone=morphology.binary_closing(stone,morphology.disk(5))
stone=morphology.remove_small_holes(stone,2500)
cv2.imwrite('stone.png',(stone*255).astype(np.uint8))
seg=segmentation.slic(sm,n_segments=1400,compactness=9,sigma=1.2,start_label=1,enforce_connectivity=True)
g=graph.rag_mean_color(color.rgb2lab(sm),seg)
seg2=graph.cut_threshold(seg,g,9)
print(seg.max(),len(np.unique(seg2)))
np.save('seg2.npy',seg2); np.save('stone.npy',stone)
out=np.zeros_like(c)
for r in np.unique(seg2):
    m=seg2==r; out[m]=np.median(c[m],axis=0)
b=segmentation.find_boundaries(seg2,mode='inner')
vis=out.copy(); vis[b]=(30,30,30)
cv2.imwrite('seg_vis.png',vis[:,:,::-1])
```

### build.py
```python
import numpy as np, cv2
from skimage import segmentation, color, graph, morphology
from scipy import ndimage as ndi
rng=np.random.default_rng(7)
c=cv2.imread('ticket_src.png')[:,:,::-1]
stone=np.load('stone.npy')
H0,W0=c.shape[:2]
# 1. shrink stone bands
frac=stone[60:560].mean(0)
isb=frac>0.7
bands=[];s=None
for x in range(W0):
    if isb[x] and s is None: s=x
    if (not isb[x]) and s is not None:
        if x-s>40: bands.append((s,x))
        s=None
print('bands',bands)
KEEP=30
cols=[];x=0
for (a,b) in bands:
    cols+=list(range(x,a+KEEP//2)); cols+=list(range(b-KEEP//2,b)); x=b  # keep slivers each side
cols+=list(range(x,W0))
# simpler: remove middle part of each band
keep=np.ones(W0,bool)
for (a,b) in bands:
    m=(a+b)//2; keep[m-(b-a-KEEP)//2:m+(b-a-KEEP)//2]=False
c2=c[:,keep][:,:-70]; st2=stone[:,keep][:,:-70]
c2=c2[40:600]; st2=st2[40:600]
newbands=[]
# recompute band centers
idx=np.cumsum(keep)-1
for (a,b) in bands:
    m=(a+b)//2; newbands.append(int(idx[min(W0-1,m+(b-a-KEEP)//2+1)]))
print('shape',c2.shape,newbands)
H,W=c2.shape[:2]
np.save('newbands.npy',np.array(newbands))
sm=cv2.bilateralFilter(c2,9,35,9)
lab=color.rgb2lab(sm)
seg=segmentation.slic(sm,n_segments=2600,compactness=8,sigma=1.0,start_label=1,enforce_connectivity=True)
g=graph.rag_mean_color(lab,seg)
seg=graph.cut_threshold(seg,g,7)
# face colours
F=np.zeros((H,W,3),np.float32)
lum=cv2.GaussianBlur(cv2.cvtColor(c2,cv2.COLOR_RGB2GRAY).astype(np.float32),(0,0),12)
for r in np.unique(seg):
    m=seg==r
    F[m]=np.median(c2[m],axis=0)
# jewel boost
hsv=cv2.cvtColor(F.astype(np.uint8),cv2.COLOR_RGB2HSV).astype(np.float32)
islead=(hsv[...,1]<70)&(hsv[...,2]>80)
hsv[...,2]*=(0.68+0.32*np.minimum(1,hsv[...,1]/90))
hsv[...,1]=np.clip(hsv[...,1]*1.55+14,0,255)
v=hsv[...,2]/255
hsv[...,2]=np.clip((v**1.0)*255*1.08+4,0,255)
F=cv2.cvtColor(hsv.astype(np.uint8),cv2.COLOR_HSV2RGB).astype(np.float32)
# internal glass variation: luminance streaks from the photo + noise
photo_l=cv2.cvtColor(c2,cv2.COLOR_RGB2GRAY).astype(np.float32)
detail=cv2.GaussianBlur(photo_l,(0,0),3)-cv2.GaussianBlur(photo_l,(0,0),18)
noise=cv2.GaussianBlur(rng.standard_normal((H,W)).astype(np.float32),(0,0),7)*10
F[islead]=np.array([38,35,38],np.float32)
F=F*(1+ (detail*0.012)[...,None]+ (noise*0.012)[...,None])
# stone -> graphite came
came=np.array([34,31,30],np.float32)
stm=cv2.GaussianBlur(morphology.binary_dilation(st2,morphology.disk(13)).astype(np.float32),(0,0),1.5)[...,None]
F=F*(1-stm)+came*stm
# lead lines
bd=segmentation.find_boundaries(seg,mode='thick')
bd=morphology.binary_dilation(bd,morphology.disk(1))
lead=cv2.GaussianBlur(bd.astype(np.float32),(0,0),0.9)[...,None]
leadc=np.array([26,24,28],np.float32)
F=F*(1-0.92*lead)+leadc*0.92*lead
# lead highlight (thin specular on lead)
F=np.clip(F,0,255)
cv2.imwrite('face_flat.png',F[:,:,::-1].astype(np.uint8))
np.save('face.npy',F.astype(np.uint8))
```

### render.py
```python
import numpy as np, cv2
F=np.load('face.npy').astype(np.float32)
nb=np.load('newbands.npy'); H,W=F.shape[:2]
S=2  # supersample the face
F=cv2.resize(F,(W*S,H*S),interpolation=cv2.INTER_CUBIC)
H,W=F.shape[:2]
P=14*S
fh,fw=H+2*P,W+2*P
face=np.zeros((fh,fw,3),np.float32); face[:]=np.array([34,31,30])
face[P:P+H,P:P+W]=F
# silhouette
m=np.zeros((fh,fw),np.uint8)
r=34*S
cv2.rectangle(m,(r,r),(fw-r,fh-r),255,-1)
cv2.rectangle(m,(0+r,0),(fw-r,fh),255,-1)
cv2.rectangle(m,(0,r),(fw,fh-r),255,-1)
for cx,cy in [(r,r),(fw-r,r),(r,fh-r),(fw-r,fh-r)]: cv2.circle(m,(cx,cy),r,255,-1)
nx=P+int(nb[0])*S
cv2.circle(m,(nx,0),34*S,0,-1); cv2.circle(m,(nx,fh-1),34*S,0,-1)
for i in range(11):
    y=int(P*1.2+ (fh-2.4*P)*(i+0.5)/11)
    cv2.circle(m,(nx,y),7*S,0,-1)
mk=cv2.GaussianBlur(m,(0,0),1.2*S/2)/255.
# inner frame bevel: distance to edge
dist=cv2.distanceTransform((m>127).astype(np.uint8),cv2.DIST_L2,5)
frame=np.clip(1-dist/(9*S),0,1)[...,None]
came=np.array([30,28,30],np.float32)
face=face*(1-0.9*frame)+came*0.9*frame
# bevel highlights on frame edge
edge_hi=np.exp(-((dist-3*S)/(2.0*S))**2)[...,None]
face=face+edge_hi*np.array([120,115,105])*0.55
# backlit glow & sheen
Fg=cv2.GaussianBlur(face,(0,0),14*S)
face=face*1.3+Fg*0.5
yy,xx=np.mgrid[0:fh,0:fw].astype(np.float32)
sheen=np.clip(1-np.abs((xx/fw*1.0+yy/fh*0.55)-0.55)/0.22,0,1)**2
face=face+ (sheen*55)[...,None]
# glass edge colour thickness: sample average colour
avg=cv2.GaussianBlur(face,(0,0),30*S)
face=np.clip(face,0,255)
# ---- compose on canvas
CW,CH=2400,1600
bg=np.zeros((CH,CW,3),np.float32)
yy2,xx2=np.mgrid[0:CH,0:CW].astype(np.float32)
base=np.array([246,242,235],np.float32)
vig=1-0.16*(((xx2-CW*0.45)/CW)**2+((yy2-CH*0.4)/CH)**2)*3
bg[:]=base*vig[...,None]
src=np.float32([[0,0],[fw,0],[fw,fh],[0,fh]])
quad=np.float32([[300,330],[2060,250],[2120,1000],[360,1090]])
Mt=cv2.getPerspectiveTransform(src,quad)
def warp(img,M,interp=cv2.INTER_AREA if False else cv2.INTER_LINEAR):
    return cv2.warpPerspective(img,M,(CW,CH),flags=interp)
fw_img=warp(face,Mt); fw_m=warp(mk.astype(np.float32),Mt)
# caustic / projected light onto surface: warp to lower quad
quad2=np.float32([[420,1130],[2230,1020],[2420,1500],[470,1640]])
M2=cv2.getPerspectiveTransform(src,quad2)
cl=warp(face,M2); cm=warp(mk.astype(np.float32),M2)
hh=cv2.cvtColor(np.clip(cl,0,255).astype(np.uint8),cv2.COLOR_RGB2HSV).astype(np.float32); hh[...,1]=np.clip(hh[...,1]*1.7,0,255); hh[...,2]=np.clip(hh[...,2]*1.6+25,0,255); cl=cv2.cvtColor(hh.astype(np.uint8),cv2.COLOR_HSV2RGB).astype(np.float32)
cl=cv2.GaussianBlur(cl,(0,0),22); cm=cv2.GaussianBlur(cm,(0,0),24)
# light pool: colour of glass spread, brighter than shadow
sat=cl/255.
pool=np.clip(sat*1.25,0,1)
out=bg.copy()
# shadow darkening beneath the ticket (softer near)
sh=warp(mk.astype(np.float32),cv2.getPerspectiveTransform(src,np.float32([[330,400],[2090,330],[2160,1090],[400,1180]])))
sh=cv2.GaussianBlur(sh,(0,0),38)
out=out*(1-0.22*sh[...,None])
# coloured light: multiply tint toward glass colour
tint=(1-cm[...,None]*0.9)+cm[...,None]*0.9*(0.55+pool*0.9)
out=out*(1-0.5*cm[...,None])+cl*0.62*cm[...,None]
# thickness: extrude ticket mask down-right with glass-edge colour
edge_col=np.array([30,70,62],np.float32)
th=26
for s in range(th,0,-1):
    off=np.float32([[1,0,s*0.55],[0,1,s*0.95]])
    mm=cv2.warpAffine(fw_m,off,(CW,CH))
    t=s/th
    col=edge_col*(0.55+0.7*(1-t))+np.array([40,50,45])*(1-t)
    out=out*(1-mm[...,None]*0.98)+col*mm[...,None]*0.98
out=out*(1-fw_m[...,None])+fw_img*fw_m[...,None]
# edge glint along top edge
out=np.clip(out,0,255).astype(np.uint8)
cv2.imwrite('ticket3d.png',out[:,:,::-1])
cv2.imwrite('ticket3d_s.jpg',cv2.resize(out,(1200,800),interpolation=cv2.INTER_AREA)[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,88])
```
