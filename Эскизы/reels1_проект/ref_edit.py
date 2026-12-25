import sys,json,subprocess,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont,ImageFilter
R=sys.argv[1] # папка рабочих файлов
E=json.load(open(R+"/edit_ref.json"));W,H=1920,1080;PINK=(247,108,200)
def ease(x): x=min(1,max(0,x)); return x*x*(3-2*x)
def fnt(k,size):
    if k=="script": return ImageFont.truetype(R+"/fonts/gv.ttf",size)
    f=ImageFont.truetype(R+"/fonts/inter.ttf",size);f.set_variation_by_axes([32,800]);return f
def text(t,k,size,col):
    """строка с плотным трекингом и мягкой тенью → RGBA"""
    while True:
        f=fnt(k,size);tr=0 if k=="script" else -size*0.055
        w=f.getlength(t) if k=="script" else sum(f.getlength(c)+tr for c in t)
        if w<=1100 or size<40: break
        size-=2
    P=40;im=Image.new("L",(int(w)+2*P,int(size*1.7)+2*P),0);d=ImageDraw.Draw(im)
    if k=="script": d.text((P,P),t,font=f,fill=255,stroke_width=3,stroke_fill=255)
    else:
        x=P
        for c in t: d.text((x,P),c,font=f,fill=255);x+=f.getlength(c)+tr
    sh=im.filter(ImageFilter.GaussianBlur(9)).point(lambda v:int(v*.6))
    o=Image.new("RGBA",im.size,(0,0,0,0));o.putalpha(sh)
    o.alpha_composite(Image.merge("RGBA",[Image.new("L",im.size,c) for c in col]+[im]))
    return o,size
CACHE={}
def layer(i):
    if i not in CACHE:
        l=E["lines"][i];a=text(l["w"],"b",74,(255,255,255)) if l.get("w") else None
        k="script" if l.get("script") else "b"
        b=text(l["p"],k,230 if k=="script" else 112,(255,255,255) if l.get("white") else PINK) if l.get("p") else None
        CACHE[i]=(a,b)
    return CACHE[i]
def put(im,o,cy,alpha,blur):
    if blur>.5:o=o.filter(ImageFilter.GaussianBlur(blur))
    if alpha<1:o=o.copy();o.putalpha(o.getchannel("A").point(lambda v:int(v*alpha)))
    im.alpha_composite(o,((W-o.width)//2,int(cy-o.height/2)))
def crop(f,cx,y0,h,w,ow,oh):
    x0=min(max(cx-w/2,0),1920-w);y0=min(max(y0,0),1080-h)
    M=np.float32([[ow/w,0,-x0*ow/w],[0,oh/h,-y0*oh/h]])
    return cv2.warpAffine(f,M,(ow,oh),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
PIC={}
def cam(m): # план: зум и точка, к которой наезжаем
    return dict(LR=(1.0,960,540),L=(1.08,655,400),R=(1.08,1215,400))[m]
def frame(f,t):
    """горизонтальный кадр: обе героини видны, мягкий наезд к говорящей"""
    pic=next((p for p in E["pics"] if p["s"]<=t<p["e"]),None);suby=E.get("suby",770)
    n=[i for i,s in enumerate(E["shots"]) if s[0]<=t][-1]
    B=cam(E["shots"][n][1]);A=cam(E["shots"][n-1][1]) if n else B
    q=ease((t-E["shots"][n][0])/.9);z,cx,cy=[u+(v-u)*q for u,v in zip(A,B)]
    if pic:
        if pic["f"] not in PIC:
            g=cv2.imread(R+"/"+pic["f"]);h,w=g.shape[:2];k=W/w;bh=int(H/k);y=(h-bh)//2
            bg=cv2.GaussianBlur(cv2.resize(g[y:y+bh],(W,H)),(0,0),40);PIC[pic["f"]]=(g,(bg*.75).astype(np.uint8))
        g,bg=PIC[pic["f"]];h,w=g.shape[:2];k=H/h*(1+.06*(t-pic["s"])/(pic["e"]-pic["s"]))
        M=np.float32([[k,0,W/2-w/2*k],[0,k,H/2-h/2*k]])
        o=cv2.warpAffine(g,M,(W,H),dst=bg.copy(),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_TRANSPARENT)
    else:
        M=np.float32([[z,0,cx-cx*z],[0,z,cy-cy*z]]);o=cv2.warpAffine(f,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    im=Image.fromarray(cv2.cvtColor(o,cv2.COLOR_BGR2RGB)).convert("RGBA")
    for i,l in enumerate(E["lines"]):
        if l["s"]<=t<l["e"]:
            a,b=layer(i);out=1-ease((t-l["e"]+.1)/.1)
            if a:
                q=ease((t-l["s"])/.15);put(im,a[0],suby+(1-q)*14,q*out,0)
            if b:
                q=ease((t-l.get("ps",l["s"]))/.3)
                if q>0:put(im,b[0],suby+((118 if l.get("script") else 84) if a else 0),q*out,(1-q)*16)
    return im.convert("RGB")
def grab(t):
    r=subprocess.run(["ffmpeg","-v","error","-ss",str(t),"-i",E["src"],"-frames:v","1","-f","rawvideo","-pix_fmt","bgr24","-"],stdout=subprocess.PIPE).stdout
    return np.frombuffer(r,np.uint8).reshape(1080,1920,3)
if sys.argv[2]=="sketch":
    ts=[float(x) for x in sys.argv[4:]];C=2;w,h=960,540
    sh=Image.new("RGB",(C*(w+8),-(-len(ts)//C)*(h+8)),"white")
    for i,t in enumerate(ts): sh.paste(frame(grab(t),t).resize((w,h),Image.LANCZOS),(i%C*(w+8)+4,i//C*(h+8)+4))
    sh.save(sys.argv[3],quality=92)
