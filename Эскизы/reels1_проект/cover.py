# обложка: крупно лица, маленький заголовок на одежде снизу
import cv2,numpy as np,mediapipe as mp
from mediapipe.tasks.python import vision,BaseOptions
from PIL import Image,ImageDraw,ImageFont,ImageFilter
B="/home/user/claude-montazh-phone/";R=B+".montazh/reels1/";W,H=1080,1920;PINK=(247,108,200);WH=(255,255,255)
def crop(x,y,w,h,ow,oh):
    g=cv2.resize(f[y:y+h,x:x+w],(ow,oh),interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    return np.clip(g*1.35-cv2.GaussianBlur(g,(0,0),1.3)*.35,0,255)
def t(im,s,cx,cy,size,col,script=False,maxw=915,shadow=.7):
    while True:
        if script:F=ImageFont.truetype(R+"fonts/gv.ttf",size);tr=0;w=F.getlength(s)
        else:
            F=ImageFont.truetype(R+"fonts/inter.ttf",size);F.set_variation_by_axes([32,850]);tr=-size*.04;w=sum(F.getlength(q)+tr for q in s)
        if w<=maxw:break
        size-=2
    m=Image.new("L",(W,H),0);D=ImageDraw.Draw(m)
    if script:
        q=D.textbbox((0,0),s,font=F,stroke_width=5);D.text((cx-(q[0]+q[2])/2,cy-(q[1]+q[3])/2),s,font=F,fill=255,stroke_width=5,stroke_fill=255)
    else:
        x=cx-w/2
        for q in s:D.text((x,cy),q,font=F,fill=255,anchor="lm");x+=F.getlength(q)+tr
    if shadow:
        z=Image.new("RGBA",(W,H),(0,0,0,0));z.putalpha(m.filter(ImageFilter.GaussianBlur(16)).point(lambda v:int(v*shadow)));im.alpha_composite(z)
    z=Image.new("RGBA",(W,H),col+(0,));z.putalpha(m);im.alpha_composite(z)
img=lambda o:Image.fromarray(np.clip(o,0,255).astype(np.uint8)).convert("RGBA")
yy=np.arange(H)[:,None,None]
ss=lambda a:np.clip(a,0,1)**2*(3-2*np.clip(a,0,1))

c=cv2.VideoCapture(B+"Исходники/reels1.mov");n=0;F={}
want={62:(472,925)}
while len(F)<1 and c.grab():
    if n in want:F[n]=cv2.cvtColor(c.retrieve()[1],cv2.COLOR_BGR2RGB)
    n+=1
Q=[]
for i,(k,(x,cw)) in enumerate(want.items()):
    f=F[k];fh=round(1080*W/cw);Y=210
    g=crop(x,0,cw,1080,W,fh);o=np.zeros((H,W,3),np.float32);o[Y:Y+fh]=g;o[:Y]=g[:30].mean(0);o[Y+fh:]=g[-30:].mean(0)
    p=cv2.copyMakeBorder(o,700,700,700,700,cv2.BORDER_REPLICATE);bl=cv2.GaussianBlur(p,(0,0),230)[700:-700,700:-700]
    # верх без размытия: настоящий фон над головами плавно растянут до края кадра
    J=Y+int(112*W/cw);v=np.arange(J)/J;src=(112*(.35*v+.65*v**1.7)).astype(np.float32)
    mx,my=np.meshgrid((x+np.arange(W)*cw/W).astype(np.float32),src);o[:J]=cv2.remap(f,mx,my,cv2.INTER_CUBIC)
    m=(yy>=0)*(1-ss((yy-(Y+fh-170))/165.));o=bl*(1-m)+o*m
    o*=(1-.82*ss((yy-1060)/470.))
    im=img(o);t(im,"Блогтың арқасында нені",540,1300,66,WH);t(im,"тегін",540,1400,215,PINK,True);t(im,"алдық?",540,1497,66,WH)
    im.convert("RGB").save(B+"Готовые/reels1_обложка_v5.png");Q.append(np.array(im.convert("RGB").resize((600,1067),Image.LANCZOS)))
Image.fromarray(np.hstack(Q)).save(R+"cov.jpg",quality=93)
