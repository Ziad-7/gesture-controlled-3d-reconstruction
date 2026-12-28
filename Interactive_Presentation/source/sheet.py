import sys,glob
from PIL import Image
t,c,w=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); o="start overview matches ransac cameras surface objects accuracy hands classifier viewer end".split()
f=[x for x in (f"shots/{t}-{i}.jpg" for i in (sys.argv[4].split(',') if len(sys.argv)>4 else o)) if glob.glob(x)]; im=[Image.open(x) for x in f]; h=round(w*im[0].height/im[0].width); r=-(-len(im)//c); s=Image.new("RGB",(c*(w+8),r*(h+8)),"#888")
for i,x in enumerate(im): s.paste(x.resize((w,h),Image.LANCZOS),(i%c*(w+8),i//c*(h+8)))
s.save(f"shots/sheet-{t}.jpg",quality=88)
