# вертикальная обложка 1080x1920: cover.py кадр out.png
import cv2,sys,numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
R="/home/user/claude-montazh-phone/.montazh/reels1";n=int(sys.argv[1]);W,H=1080,1920;PINK=(247,108,200)
c=cv2.VideoCapture("/home/user/claude-montazh-phone/Исходники/reels1.mov")
for _ in range(n):c.grab()
f=cv2.cvtColor(c.read()[1],cv2.COLOR_BGR2RGB)
X0,CW=int(sys.argv[3]) if len(sys.argv)>3 else 460,980;k=W/CW;fh=int(1080*k);Y=H-fh
g=cv2.resize(f[:,X0:X0+CW],(W,fh),interpolation=cv2.INTER_LANCZOS4)
b=cv2.GaussianBlur(g,(0,0),.0+1.2);g=np.clip(g.astype(np.float32)*1.35-b.astype(np.float32)*.35,0,255) # лёгкая резкость после увеличения
# фон вверх: продолжаем верхний край кадра и размываем
o=np.zeros((H,W,3),np.float32);o[Y:]=g;o[:Y]=g[:60].mean(0)[None]
pad=cv2.copyMakeBorder(o,400,400,400,400,cv2.BORDER_REPLICATE);bl=cv2.GaussianBlur(pad,(0,0),130)[400:-400,400:-400]
y=np.arange(H)[:,None,None];a=np.clip((y-Y)/110.,0,1);a=a*a*(3-2*a);o=bl*(1-a)+o*a
d=.52+.48*np.clip((y-Y+60)/230.,0,1);o=o*d
im=Image.fromarray(np.clip(o,0,255).astype(np.uint8)).convert("RGBA")
def t(s,cx,cy,size,col,script=False,maxw=921):
    while True:
        if script: F=ImageFont.truetype(R+"/fonts/gv.ttf",size);tr=0;w=F.getlength(s)
        else:
            F=ImageFont.truetype(R+"/fonts/inter.ttf",size);F.set_variation_by_axes([32,850]);tr=-size*.04;w=sum(F.getlength(q)+tr for q in s)
        if w<=maxw:break
        size-=2
    m=Image.new("L",(W,H),0);D=ImageDraw.Draw(m)
    if script:
        q=D.textbbox((0,0),s,font=F,stroke_width=5);D.text((cx-(q[0]+q[2])/2,cy-(q[1]+q[3])/2),s,font=F,fill=255,stroke_width=5,stroke_fill=255)
    else:
        x=cx-w/2
        for q in s:D.text((x,cy),q,font=F,fill=255,anchor="lm");x+=F.getlength(q)+tr
    sh=m.filter(ImageFilter.GaussianBlur(16)).point(lambda v:int(v*.7));z=Image.new("RGBA",(W,H),(0,0,0,0));z.putalpha(sh);im.alpha_composite(z)
    z=Image.new("RGBA",(W,H),col+(0,));z.putalpha(m);im.alpha_composite(z)
w=(255,255,255)
t("Блогтың арқасында",540,300,130,w);t("нені",540,410,112,w)
t("алдық?",540,745,130,w);t("тегін",540,565,440,PINK,True)
im.convert("RGB").save(sys.argv[2])
