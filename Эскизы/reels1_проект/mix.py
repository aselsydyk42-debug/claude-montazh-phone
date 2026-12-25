# музыка из референса: зацикливание по самому похожему месту + тихо под голос (голос не меняется)
import sys,numpy as np,soundfile as sf
R=sys.argv[1];m,sr=sf.read(R+"/music.wav",dtype="float64");v,_=sf.read(R+"/voice.wav",dtype="float64",always_2d=True)
if v.shape[1]==1:v=np.repeat(v,2,1)
hop=441;F=lambda x:np.log1p(np.abs(np.array([np.fft.rfft(x[i:i+2048]*np.hanning(2048))[:200] for i in range(0,len(x)-2048,hop)]))*5)
f=F(m.mean(1));f=(f-f.mean(0));best=(-9,)
L=200
for e in range(int(40*100),min(len(f)-L,int(43.5*100)),5):
    A=f[e:e+L].ravel();A=A/np.linalg.norm(A)
    for s in range(0,1500,2):
        B=f[s:s+L].ravel();c=A@B/np.linalg.norm(B)
        if c>best[0]:best=(c,e*hop,s*hop)
c,e,s=best;print("склейка: сходство %.2f, %.2f→%.2f с"%(c,e/sr,s/sr))
x=int(.4*sr);o=m[:e+x].copy()
while len(o)<len(v)+x:
    q=np.linspace(0,1,x)[:,None];n=m[s:e+x].copy();o[-x:]=o[-x:]*np.cos(q*np.pi/2)+n[:x]*np.sin(q*np.pi/2);o=np.vstack([o,n[x:]])
o=o[:len(v)]
db=lambda a:20*np.log10(np.sqrt((a**2).mean())+1e-9)
k=np.abs(v).max(1);fr=np.sqrt((v[:len(v)//4410*4410]**2).mean(1).reshape(-1,4410).mean(1));sp=20*np.log10(np.sqrt((fr[fr>np.percentile(fr,50)]**2).mean()))
g=10**((sp-17-db(o))/20);o*=g;t=int(1.5*sr);o[-t:]*=np.linspace(1,0,t)[:,None]
y=v+o;print("голос %.1f дБ (речь %.1f), музыка %.1f дБ, пик голоса %.2f, пик микса %.2f"%(db(v),sp,db(o),k.max(),np.abs(y).max()))
sf.write(R+"/mix.wav",np.clip(y,-1,1),sr,subtype="PCM_24")
