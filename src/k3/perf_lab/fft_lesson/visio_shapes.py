"""Shape vocabulary shared by the Visio drawings; requires only Python's standard library."""

INK, SUB, LINE = '#17222A', '#46535B', '#AFB9BE'


class Plate:
    def __init__(self):self.items=[]
    def add(self,kind,name,**kw):self.items.append(dict(kind=kind,name=name,**kw))
    def rect(self,key,x,y,w,h,*,fill=None,edge=None,lw=1,text='',size=18,fg=INK,align='center',bold=False,font=None,italic=False):
        self.add('rect',key,x=x,y=y,w=w,h=h,text=text,size=size,fg=fg,fill=fill,
                 edge=edge,weight=lw,align=align,bold=bold,font=font,italic=italic)
    def text(self,key,x,y,w,h,s,size=18,fg=INK,*,bold=False,align='left',font=None,italic=False):
        self.rect(key,x,y,w,h,text=s,size=size,fg=fg,bold=bold,align=align,font=font,italic=italic)
    def ln(self,key,x,y,x2,y2,fg=LINE,lw=1,arrow=False,dash=False):
        self.add('line',key,x=x,y=y,x2=x2,y2=y2,edge=fg,weight=lw,arrow=arrow,dash=dash)
    def poly(self,key,points,fg,lw=1.6,dash=False):
        self.add('poly',key,xy=[[round(float(x),4),round(float(y),4)] for x,y in points],edge=fg,weight=lw,dash=dash)
    def letter(self,key,x,y,s):self.text(key,x,y,34,36,s,26,bold=True,font='Times New Roman')
    def head(self,k,x,y,s):
        self.letter(k+'-letter',x,y,'('+k+')');self.text(k+'-head',x+39,y+1,278,34,s,23,bold=True)
    def op(self,key,x,y,w,top,bottom):
        self.text(key+'-fn',x-1,y-37,w+2,30,top,19,INK,align='center',bold=True)
        self.ln(key+'-arrow',x+5,y,x+w-5,y,INK,2.2,True)
        self.text(key+'-size',x-6,y+8,w+12,28,bottom,17,SUB,align='center')
