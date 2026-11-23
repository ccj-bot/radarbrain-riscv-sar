"""Generate native-Visio hardware architecture plates from verified receipts.

Input files are local. The scene contains only labels, shape geometry and selected
numeric examples. No weights, binaries, or raw capture are needed by Visio.
"""
import argparse
import json
import math
from pathlib import Path
from visio_shapes import Plate

W,H=1360,732
K='#192C37'; G='#4B626D'; GRID='#B4C2C6'; P='#FFFFFF'; F='#E9F0F1'
TE='#006E60'; TL='#DDF1E9'; BL='#245788'; BG='#E4ECF6'; OR='#9A4D1E'; OL='#FBEEE2'
GRAY='#F3F5F4'; BLACK='#20262A'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

class Sheet(Plate):
    def __init__(self,idx,name,title,subtitle):
        super().__init__();self.name=name;self.idx=idx
        self.label(23,11,1265,37,title,30,b=True)
        self.label(25,51,1306,27,subtitle,17,c=G)
        self.line((24,88),(1335,88),K,1.3)
        self.label(1277,14,52,29,f'{idx} / 8',17,c=G,align='right')
    def key(self,k):return 'f'+str(self.idx)+'-'+k+str(len(self.items))
    def label(self,x,y,w,h,t,s=17,c=K,b=False,align='left',font=None):
        self.text(self.key('label'),x,y,w,h,t,s,c,bold=b,align=align,font=font)
    def box(self,x,y,w,h,*,edge=K,fill=P,lw=1.4,dash=False):
        self.rect(self.key('block'),x,y,w,h,edge=edge,fill=fill,lw=lw)
        if dash:self.items[-1]['dash']=True
    def line(self,a,b,c=K,w=1.4,arrow=False,dash=False):
        self.ln(self.key('wire'),*a,*b,c,w,arrow,dash)
    def wire(self,pts,c=K,w=1.65,dash=False,arr=True):
        for j,(a,b) in enumerate(zip(pts,pts[1:])):self.line(a,b,c,w,arr and j==len(pts)-2,dash)
    def dot(self,x,y,rad=2.7,c=K):
        self.add('ellipse',self.key('junction'),x=x-rad,y=y-rad,w=2*rad,h=2*rad,text='',size=10,fg=c,fill=c,edge=c,weight=.5,bold=False,align='center')
    def op(self,x,y,w,h,t,sub='',*,tone=K,fill=P,ts=19,ss=15,edge=None):
        self.box(x,y,w,h,edge=edge or tone,fill=fill)
        if sub:
            self.label(x+3,y+3,w-6,h*.52,t,ts,tone,True,'center')
            self.label(x+3,y+h*.52,w-6,h*.42,sub,ss,G,False,'center')
        else:self.label(x+3,y+1,w-6,h-2,t,ts,tone,True,'center')
    def bank(self,x,y,w,h,t,sub='',*,color=K,fill=GRAY,ts=19,ss=15):
        self.op(x,y,w,h,t,sub,tone=color,fill=fill,ts=ts,ss=ss)
        self.line((x+5,y+2),(x+5,y+h-2),color,.8)
        self.line((x+w-5,y+2),(x+w-5,y+h-2),color,.8)
    def frame(self,x,y,w,h,t,*,col=G,dash=False,tint=None,cap=19):
        self.box(x,y,w,h,edge=col,fill=tint,lw=1.25,dash=dash)
        self.label(x+11,y+4,w-22,30,t,cap,col,True)
    def tag(self,x,y,w,t):self.label(x,y,w,25,t,17,TE,True)
    def disk(self,x,y,r,s,*,col=K,fill=P):
        self.add('ellipse',self.key('op'),x=x-r,y=y-r,w=2*r,h=2*r,text=s,size=r*1.18,fg=col,fill=fill,edge=col,weight=1.55,bold=True,align='center')
    def formula(self,x,y,w,t,sz=17):self.label(x,y,w,25,t,sz,K,False,'left','Cambria')
    def foot(self,a,b):
        self.line((24,662),(1335,662),GRID,1)
        self.label(26,671,1307,23,a,16,K)
        self.label(26,697,1307,23,b,15,G)
    def as_view(self):return {'name':self.name,'shapes':self.items}

def system(foot,hour):
    s=Sheet(1,'01 K3 总体结构','K3 雷达成像与检测：计算单元、工作缓冲与执行边界',
        '沿实线读一帧；成对竖线表示程序可见的存储。上方是数据，下方是资源；虚线传递计划或描述符。')
    s.frame(25,103,1308,107,'应用可见内存  /  逻辑缓冲对象',col=G)
    for x,w,t,sub in [(44,181,'ADC 原始字','W · int16 · 2 MiB'),(267,222,'距离谱 R / 二维谱 S','各 128 × 1024 · c128'),(532,224,'帧槽：功率与系数','P32、分组系数、上下界'),(805,213,'帧槽：检测张量 T','FP32 · 1 × 3 × 640 × 384'),(1068,237,'网络输出 Y','FP32 · 1 × 13 × 5040')]:
        s.bank(x,145,w,48,t,sub,ts=18,ss=15)
    s.box(25,269,921,187,edge=TE,fill=None)
    s.box(969,269,364,187,edge=BL,fill=None)
    s.label(53,420,255,28,'X100 通用核组',19,TE,True)
    s.label(1001,420,295,28,'A100 AI 核组 · 进迭后端',19,BL,True)
    s.op(53,308,176,67,'解包 + 行 / 列 FFT','FFTW · 4 工作线程',tone=TE,fill=TL,ts=18)
    s.op(328,308,205,67,'复数自然样条','按单元求系数，RVV 求值',tone=TE,fill=TL,ts=18)
    s.op(622,308,249,67,'强度映射 + 张量构造','有效邻点 → 色表 → 混色',tone=TE,fill=TL,ts=18)
    s.op(1000,308,305,67,'YOLO11 · INT8 量化网络','ORT 首选 SpaceMITExecutionProvider',tone=BL,fill=BG,ts=19)
    s.wire([(134,193),(134,308)])
    s.wire([(229,337),(280,337),(280,193)])
    s.wire([(449,193),(449,308)])
    s.wire([(533,337),(557,337),(557,193)])
    s.wire([(704,193),(704,308)])
    s.wire([(871,337),(891,337),(891,193)])
    s.wire([(987,193),(987,229),(1047,229),(1047,308)],BL,1.8)
    s.wire([(1260,308),(1260,193)],BL,1.8)
    s.label(52,379,239,34,'距离谱 / 最终谱各有缓冲。',15,G)
    s.label(330,379,245,34,'按单元分组，每帧重算系数。',15,G)
    s.label(620,379,291,34,'有效区定标；按需生成邻点灰度。',15,G)
    s.label(999,379,300,34,'FP32 接口；内部算子分配未测。',15,G)
    s.box(25,486,908,141,edge=G,fill=None,lw=1.2,dash=True)
    s.label(44,597,857,27,'可跨帧保留的计划：几何、速度和模型布局须保持相容。',18,G,True)
    for x,w,t,ss in [(45,209,'FFTW plan','尺寸、步长、工作区'),(330,221,'空间映射 plan','cell / offset / tx / ty'),(629,253,'检测采样 plan','源邻点 ID、权重、色表')]:
        s.bank(x,519,w,55,t,ss,ts=18,ss=15)
    for x,gx,end in [(151,38,53),(434,306,328),(776,599,622)]:
        s.wire([(x,519),(x,495),(gx,495),(gx,360),(end,360)],G,1.15,True)
    s.op(1000,510,279,72,'X100 后处理','分数筛选 → 分类 NMS → 原图坐标',tone=TE,fill=TL,ts=18)
    s.wire([(1292,193),(1318,193),(1318,546),(1279,546)])
    s.wire([(1140,582),(1140,613)],K,1.6)
    s.label(1000,617,282,28,'输出：类别、置信度、原图框',17,K,True,'center')
    s.foot('图 1   数据边界取自 NxPipeline 与检测器接口。R / S 按顺序复用；帧槽有独立功率、系数及模型张量。实线标数据依赖，不等同于 DRAM 总线事务。',
           '依据：nx_pipeline.py、nx_front.cpp、nx_remap.cpp、live_detector.py。X100 与 A100 均在 K3 板内；未把 FFT 或重映射归给 GPU。')
    return s

def platforms(bench):
    s=Sheet(2,'02 三平台对照','同一计算在 CPU、独立 GPU 和 K3 上怎样落到硬件',
        '比较合同：主存已有的 2 MiB ADC → 主存可读的 2 MiB complex128 频谱，单帧在途。阴影区标执行位置，虚线框为未做端到端对测的部署路径。')
    for ix,(x,cap,col,fill) in enumerate([(23,'(a)  通用 CPU',K,F),(470,'(b)  独立 GPU',OR,OL),(917,'(c)  K3 异构 SoC',TE,TL)]):
        s.frame(x,111,420,431,cap,col=col)
        s.bank(x+31,161,354,57,'主存：ADC W  /  频谱 S','输入和输出均为 2 MiB',color=col,ts=18)
        if ix==0:
            s.box(x+33,262,352,142,edge=col,fill=None)
            s.label(x+43,375,332,25,'i7-13650HX  /  WSL2',16,col,True,'center')
            s.op(x+48,313,135,56,'Range FFT','每个 chirp 一行',tone=col,fill=fill,ts=16)
            s.op(x+222,313,146,56,'慢时间 FFT','16 列一组',tone=col,fill=fill,ts=16)
            s.wire([(x+100,218),(x+100,313)])
            s.wire([(x+183,340),(x+222,340)],col)
            s.wire([(x+304,313),(x+304,218)])
            s.label(x+34,415,353,22,'4 个工作线程 · FFTW · 主存工作缓冲',15,G,False,'center')
            s.frame(x+32,447,355,74,'参考下游  /  同一 CPU',col=G,dash=True,cap=15)
            s.label(x+45,480,330,25,'复数插值 → 整幅 RGB → CPU 推理 / NMS',15,G,False,'center')
        elif ix==1:
            s.box(x+33,273,352,133,edge=col,fill=None)
            s.label(x+42,378,331,24,'RTX 5070 Laptop  /  设备域',16,col,True,'center')
            s.bank(x+52,320,126,55,'设备显存','W / R / S',color=col,fill=fill,ts=16)
            s.op(x+220,320,146,55,'cuFFT / CUDA','两轴 FFT 与重排',tone=col,fill=fill,ts=16)
            s.wire([(x+78,218),(x+78,320)],col)
            s.wire([(x+149,320),(x+149,248),(x+291,248),(x+291,218)],col)
            s.label(x+162,223,119,23,'D2H · 2 MiB',15,col,False,'center');s.label(x+3,231,75,23,'H2D',15,col,False,'center')
            s.wire([(x+178,337),(x+220,337)],col)
            s.wire([(x+220,360),(x+178,360)],col)
            s.label(x+36,415,348,22,'只比较设备内算时可省两次主机传输。',15,G,False,'center')
            s.frame(x+32,447,355,74,'参考下游  /  可保持显存驻留',col=G,dash=True,cap=15)
            s.label(x+38,480,344,25,'GPU 插值 / 输入 → TensorRT → NMS → 回框',15,G,False,'center')
        else:
            s.box(x+32,262,355,153,edge=col,fill=None)
            s.op(x+48,310,140,64,'X100 通用核','FFTW + RVV',tone=col,fill=fill,ts=17)
            s.op(x+219,310,149,64,'A100 AI 核','INT8 网络',tone=BL,fill=BG,ts=17)
            s.wire([(x+91,218),(x+91,310)],col)
            s.wire([(x+160,310),(x+160,242),(x+289,242),(x+289,218)],col)
            s.wire([(x+188,346),(x+219,346)],BL)
            s.label(x+95,380,229,25,'经模型输入张量交给后端',15,G,False,'center')
            s.frame(x+32,447,355,74,'已验证下游  /  板内回放',col=TE,cap=15)
            s.label(x+37,480,345,25,'X100 复数插值 / 邻点着色 → A100 → X100 解框',14,G,False,'center')
        b=bench[('i7','rtx','k3')[ix]]['host_to_host']
        s.label(x+3,563,410,33,f'前端 p50  {b["p50_ms"]:.3f} ms     p95  {b["p95_ms"]:.3f} ms',19,col,True,'center')
    s.label(31,612,1297,32,f'另计：RTX 在显存内从原始字到频谱的 p50 为 {bench["rtx"]["device_resident"]["p50_ms"]:.3f} ms；跨平台图不比较后续插值、推理、功耗或整链速度。',18,K,False,'center')
    s.foot('图 2   同一实录、预热 40 次、每组计时 240 次；i7 与 X100 对照使用同一份 FFTW 前端源码、4 线程和 16 列慢轴分块。',
           'GPU 走 PyTorch CUDA/cuFFT 并在计时结束前同步；不能将主存往返当作所有 GPU 部署必需。借鉴 Govindaraju 等 Fig. 1 的资源域画法，未引用其旧 GPU 参数。')
    return s

def fft():
    s=Sheet(3,'03 FFT 与存储重排','二维 FFT 数据通路：连续行、跨行取带与批量列变换',
        '实录格式 128 chirp × 1024 采样。箭头上的大小描述数组元素或程序请求的片段，不是测得的总线带宽或 FFTW 内部蝶形拓扑。')
    s.tag(25,104,370,'(a)  输入端口与距离 FFT')
    for j,t in enumerate(('I0','I1','I2','I3','Q0','Q1','Q2','Q3')):
        s.op(29+39*j,152,37,39,t,tone=TE if j in (0,4) else G,fill=TL if j in (0,4) else P,ts=17)
    s.label(29,127,324,23,'同一采样 16 B；按小端 int16 读字',15,G)
    s.wire([(47,191),(47,209),(107,209),(107,228)],TE)
    s.wire([(203,191),(203,209),(214,209),(214,228)],TE)
    s.op(55,228,231,50,'x = I0 + jQ0','人工示例：12 − 34j',tone=TE,fill=TL,ts=17)
    s.wire([(286,254),(336,254),(336,200),(374,200)])
    s.op(374,165,184,70,'n < 100 置零','每个 chirp 独立',ts=19)
    s.wire([(558,200),(609,200)])
    s.op(609,165,203,70,'FFTW_FORWARD','1024 点 · complex128',tone=TE,fill=TL,ts=19)
    s.wire([(812,200),(857,200)])
    s.op(857,165,195,70,'按 k 掩膜 / 变号','两端各 20 列清零',ts=18)
    s.wire([(1052,200),(1093,200)])
    s.bank(1093,165,227,70,'R[m,k] · 行主序','1024 个复数 / 行',ts=20)
    s.formula(378,253,926,'base = 16 (1024m + n) B  ;   Q0 = LE16(buf[base+8 : base+10])  ;   R[m,k] = (−1)ᵏ FFTₙ(X)[m,k]  (20 ≤ k ≤ 1003)',17)
    s.line((25,303),(1334,303),GRID,1)
    s.tag(26,318,470,'(b)  从行主序 R 组织慢时间输入')
    s.tag(732,318,550,'(c)  固定列算 128 点 FFT，沿 q 写回')
    mx,my,cw,rh=72,390,29,24
    s.label(61,352,241,27,'R 的局部示意 · 不按比例',16,G)
    for i in range(6):
        for j in range(8):
            s.box(mx+j*cw,my+i*rh,cw,rh,edge=GRID,fill=BG if j in (3,4) else P,lw=.74)
    for i,lab in [(0,'0'),(1,'1'),(5,'127')]:s.label(25,my+i*rh,40,rh,lab,15,G,False,'right')
    s.label(114,537,167,27,'距离频点 k →',16,G,False,'center')
    s.wire([(mx+3*cw+1,my+35),(mx+5*cw-2,my+35)],BL,2)
    s.wire([(mx+5*cw,my+62),(329,my+62),(329,452),(365,452)],BL,1.7)
    s.label(308,390,75,40,'逐行\n拷贝',15,G,False,'center')
    s.bank(365,384,298,126,'工作线程私有 A[128,16]','每行连续取 16 个复数 = 256 B',color=BL,fill=BG,ts=20,ss=16)
    s.label(370,518,292,49,'相邻行在 R 中相距 16 KiB；\n此带 A 中相距 16 个复数。',16,G,False,'center')
    s.wire([(663,443),(733,443)],BL,2.1)
    s.op(733,391,223,109,'FFTW plan_many','16 组 × 128 点\nistride = 16，idist = 1',tone=TE,fill=TL,ts=19,ss=16)
    s.wire([(956,443),(995,443)],BL,2)
    s.op(995,399,137,90,'按 p 变号','q=(p+64)\nmod 128',ts=17)
    s.wire([(1132,443),(1168,443)],BL,2)
    s.bank(1168,399,151,90,'S[q,k]','全帧 2 MiB',color=BL,fill=BG,ts=19)
    s.frame(33,581,1287,61,'尾块：有效 k = 20…1003 共 984 列 = 61 × 16 + 8；最后 8 条填零补齐批大小，只回写 8 个有效列。',col=G,cap=17)
    s.label(45,612,1257,22,'每个线程有输入 / 输出两块复数暂存区，每块 128 × 16 × 16 B = 32 KiB。数学上没有把 128 次扫频缩为 16 次。',15,G)
    s.foot('图 3   每一行先做距离 FFT；同一距离频点的 128 个复数再做慢时间 FFT。奇数距离频点和奇数慢时间原始频点分别乘 −1。',
           '依据：nx_front.cpp 的 nx_range、nx_front_strip_plan 和 nx_azimuth_strip。图中工作区是软件分配的内存，未把它标为硬件 SRAM。')
    return s

def vector():
    s=Sheet(4,'04 RVV 样条数据通路','同一单元的多个像素，怎样共用系数并进入 RVV 运算',
        '上半图展示每帧的系数生成；下半图展开输出像素组。图中的乘加节点代表指令级数学依赖，不指定芯片上 FMA 单元数量或每时钟吞吐。')
    s.tag(25,103,765,'(a)  每帧、每个被占用的插值单元 c')
    s.bank(32,162,168,72,'本帧频谱 S','128 × 1024 · c128',ts=17)
    s.wire([(200,197),(244,197)])
    s.op(244,158,211,80,'自然样条导数','两个方向与混合导数',tone=TE,fill=TL)
    s.wire([(455,197),(506,197)])
    s.op(506,158,216,80,'取四角值和导数','4 × 4 Hermite 数据',ts=18)
    s.wire([(722,197),(767,197)])
    s.op(767,158,173,80,'基底变换','按行、按列求系数',ts=18)
    s.wire([(940,197),(987,197)])
    s.bank(987,150,326,94,'系数寄存于帧槽内存','Cᵣ[4,4] 与 Cᵢ[4,4] · FP64',color=BL,fill=BG,ts=19,ss=17)
    s.wire([(109,162),(109,142),(588,142),(588,158)],G,1.1)
    s.label(277,116,220,22,'四角原始复数值',14,G,False,'center')
    s.line((25,278),(1331,278),GRID,1)
    s.tag(25,290,840,'(b)  每个像素组：向量通道计算不同像素，共用同一份单元系数')
    s.bank(35,344,218,58,'固定几何表','offsets[c]、tₓ[j]、tᵧ[j]',ts=18)
    s.op(35,432,218,48,'vle64 读取两条坐标向量',tone=TE,fill=TL,ts=16)
    s.op(35,519,218,55,'vsetvl · e64,m2','按剩余像素决定 vl',tone=TE,fill=TL,ts=17)
    s.wire([(143,402),(143,432)],G,1.4)
    s.wire([(143,519),(143,480)],G,1.2,True)
    s.wire([(253,443),(280,443),(280,505),(350,505)])
    s.wire([(253,468),(302,468),(302,553),(687,553)])
    s.frame(324,344,637,243,'一个复数分量的求值器（实部与虚部使用同一公式）',col=TE,cap=17)
    s.label(344,380,587,24,'对 i = 0, 1, 2, 3 分别求一行多项式：',16,G)
    for j,x in enumerate((390,526,662)):
        s.op(x,417,87,52,'FMA',['+ C[i,2]','+ C[i,1]','+ C[i,0]'][j],tone=TE,fill=TL,ts=17,ss=14)
        if j<2:s.wire([(x+87,445),(x+136,445)],TE)
    s.label(333,407,55,28,'Cᵢ₃',16,BL,True,'center')
    s.wire([(350,445),(390,445)],BL,1.1)
    s.wire([(748,445),(815,445)],TE)
    s.bank(815,418,110,54,'Hᵢ(y)','i = 0…3',color=TE,fill=TL,ts=16,ss=13)
    s.wire([(350,505),(773,505)],G,1.2,False,False)
    for x in (433,569,705):
        s.dot(x,505,2,G);s.wire([(x,505),(x,469)],G,1.15)
    s.label(368,512,317,21,'y = tᵧ[j : j+vl]  ·  所有 FMA 共用',14,G)
    s.op(687,532,235,39,'沿 x 再串联 3 次 FMA',tone=TE,fill=TL,ts=16)
    s.wire([(870,472),(870,532)],TE)
    s.label(402,558,227,24,'x = tₓ[j : j+vl]',15,G)
    s.wire([(1116,244),(1116,319),(788,319),(788,344)],BL,1.6)
    s.label(877,289,170,26,'同单元系数复用',15,BL,False,'center')
    s.wire([(922,544),(970,544),(970,409),(1012,409)],TE,1.6)
    s.wire([(922,562),(990,562),(990,445),(1012,445)],BL,1.4)
    s.label(974,379,33,24,'a',15,TE,True)
    s.label(988,447,23,23,'b',15,BL,True)
    s.op(1012,388,133,78,'a² + b²','FP64 运算',tone=TE,fill=TL,ts=19)
    s.wire([(1145,427),(1182,427)])
    s.bank(1182,388,136,78,'P32[j]','功率缓冲',color=BL,fill=BG,ts=17)
    s.wire([(1080,466),(1080,507)])
    s.op(1012,507,306,57,'本帧峰值 / 各组功率上下界','量化边界可由原复数系数复核',ts=16,ss=14)
    s.formula(39,610,1282,'Hᵢ(y) = ((Cᵢ₃ y + Cᵢ₂)y + Cᵢ₁)y + Cᵢ₀    ;    z(x,y) = ((H₃ x + H₂)x + H₁)x + H₀    ;    P = Re(z)² + Im(z)²',21)
    s.foot('图 4   同一组 C 在一个单元内供多个像素使用；同一组坐标用于实部和虚部。改变回波后必须重新计算系数；改变几何参数后必须更新计划。',
           '依据：nx_remap.cpp 的 coefficients、vrow、surface、nx_energy_run。Ara Fig. 3 提供层级展开范例；Eyeriss Fig. 6 提供区分被复用操作数的画法。')
    return s

def detector(foot):
    s=Sheet(5,'05 图像到模型接口','从有效区功率到检测：统计通路、四邻采样与模型接口',
        '只输出框的 3 cm 配置。实线是本帧数据；虚线携带强度映射参数或固定索引。四邻颜色先查表，再做与原预处理相同的整数插值。')
    s.tag(24,104,580,'(a)  本帧统计与抽取：两种不同的覆盖范围')
    s.bank(34,180,191,78,'有效区功率 P32',f'{foot["active_pixels"]:,} 个像素',color=BL,fill=BG,ts=18)
    s.wire([(225,220),(267,220),(267,169),(308,169)],BL)
    s.wire([(267,220),(267,303),(308,303)],BL)
    s.dot(267,220,3,BL)
    s.op(308,137,255,64,'全局峰值与强度规则','直方图 / 计数界验证本帧档位',ts=18)
    s.op(308,274,255,62,'按检测邻点 ID 取功率',f'{foot["detector_input_active_neighbors"]:,} 个不同的有效邻点',tone=TE,fill=TL,ts=17)
    s.bank(33,282,191,58,'几何 / 邻点表','固定配置可复用',ts=16,ss=14)
    s.wire([(224,320),(245,320),(245,354),(427,354),(427,336)],G,1.1,True)
    s.wire([(563,169),(602,169),(602,258),(634,258)],G,1.2,True)
    s.label(590,180,113,26,'映射参数',15,G,False,'center')
    s.wire([(563,304),(602,304),(602,280),(634,280)],TE)
    s.op(634,233,175,72,'灰度量化','阈值处精确复核',tone=TE,fill=TL,ts=18)
    s.wire([(809,268),(844,268)])
    s.bank(844,233,198,72,'Gray8 邻点池','无需整幅 RGB 图像',color=BL,fill=BG,ts=18)
    s.bank(1086,153,229,69,'四邻 ID / 插值权重','旋转、缩放、填充的采样计划',ts=17,ss=14)
    s.bank(1086,262,229,62,'256 项调色表','Gray8 → 原色 RGB',ts=17)
    s.wire([(943,305),(943,337)],BL,1.15)
    s.label(835,338,209,25,'A · 邻点灰度值',15,BL,True,'center')
    s.wire([(1300,222),(1330,222),(1330,332),(1280,332)],G,1.05,True)
    s.label(1177,333,145,29,'C · ID / 权重',15,G,True,'center')
    s.wire([(1129,324),(1129,338)],G,1.05,True)
    s.label(1057,339,134,25,'B · 调色表',15,G,True,'center')
    s.line((25,378),(1335,378),GRID,1)
    s.tag(24,390,770,'(b)  单个模型像素的四输入通路与板端推理')
    s.label(33,433,135,24,'A · 灰度',16,BL,True)
    s.label(169,433,139,24,'B · 调色表',16,G,True,'center')
    s.label(378,431,170,24,'C · 固定权重',15,G,True,'center')
    s.wire([(454,451),(454,461)],G,.9,True)
    for i in range(4):
        y=468+i*35
        s.bank(36,y,98,26,'g'+str(i),'',color=BL,fill=BG,ts=15)
        s.wire([(134,y+13),(172,y+13)],BL,1.2)
        s.op(172,y,132,26,'LUT[g'+str(i)+']','',tone=TE,fill=TL,ts=15)
        s.wire([(304,y+13),(324+i*8,y+13),(324+i*8,482+i*25),(377,482+i*25)],TE,1.15)
    s.op(377,461,167,117,'整数双线性混色','先横向、再纵向\n逐通道舍入',tone=TE,fill=TL,ts=18,ss=16)
    s.wire([(544,518),(590,518)])
    s.bank(590,470,216,97,'模型输入 FP32','1 × 3 × 640 × 384\nRGB / 255',color=BL,fill=BG,ts=17,ss=16)
    s.wire([(806,518),(843,518)],BL)
    s.op(843,470,186,97,'A100 · YOLO11','内部 INT8\nORT 厂商后端',tone=TE,fill=TL,ts=18,ss=16)
    s.wire([(1029,518),(1070,518)])
    s.op(1070,464,246,108,'X100 · 解框','1 × 13 × 5040 → 按类 NMS\n→ 源图像素坐标',ts=18,ss=15)
    s.label(36,613,1281,31,'全幅原始输出网格 2668 × 1334；检测省掉的是无须送模型的整图灰度 / 着色写出，本帧有效功率及其全局统计仍有作用。',17,K)
    s.foot('图 5   图 (b) 展开 (a) 的一次查表与混色，g0…g3 为四个来源索引的灰度值。显示原图是额外分支；图中采用仅检测的运行配置。',
           '依据：nx_energy.py、intensity_gray.cpp、palette_input.cpp、live_detector.py；填充区不代表雷达回波。A100 后端内部数据搬运未逐项测量。')
    return s

def timing(trace,hour):
    s=Sheet(6,'06 帧级时序与资源所有权','三槽帧流水：以板端单调时钟重建执行重叠',
        '横轴为主机时间，纵轴为实际软件工作线程。颜色及帧号标识同一帧；线程内区间不是芯片时钟周期，也不是 AI 核硬件占用率。')
    take=trace['display_frames'];origin=take[0]['due_ms']
    if [r['i'] for r in take]!=[20,21,22,23]:raise ValueError('expected recorded F20 through F23')
    x0=188;ww=1120;unit=25;duration=math.ceil((take[-1]['detect_end']-origin)/unit)*unit
    pos=lambda t:x0+(t-origin)*ww/duration
    colors=[('#D9EEE7','#1B6654'),('#DDE9F5','#285A8B'),('#F8E8D8','#8A481E'),('#E9E5F1','#655579')]
    stages=[('成像任务','读入 + FFT + 重映射','read_start','remap_end'),
            ('张量任务','Gray8 邻点与混色','gray_start','tensor_ready'),
            ('检测调用','ORT + 解码 / NMS','detect_start','detect_end')]
    for j in range(int(duration/unit)+1):
        x=x0+j*unit*ww/duration
        s.line((x,141),(x,376),GRID,.7)
        s.label(x-24,111,48,23,str(j*unit),16,G,False,'center')
    s.label(26,109,142,26,'相对时间 / ms',17,G,True)
    for ix,(head,sub,start,end) in enumerate(stages):
        y=143+ix*78
        s.label(26,y+2,153,25,head,20,K,True);s.label(26,y+32,151,23,sub,14,G)
        s.line((x0,y+57),(x0+ww,y+57),GRID,.8)
        for j,row in enumerate(take):
            a,b=pos(row[start]),pos(row[end]);fill,col=colors[j]
            s.box(a,y+9,b-a,34,edge=col,fill=fill,lw=1)
            if b-a>32:s.label(a,y+9,b-a,33,'F'+str(row['i']),15,col,True,'center')
            if ix==0:
                for v in ('read_end','fft_end'):s.line((pos(row[v]),y+10),(pos(row[v]),y+42),col,1,False,True)
    s.label(26,383,1304,27,'成像条内两条短虚线依次是读取完成、FFT 完成；剩余部分是复数重映射。空白表示该线程未在执行图中这四帧。',16,G)
    s.line((24,421),(1335,421),GRID,1)
    s.tag(24,432,610,'(a)  同一帧的资源所有权')
    s.tag(729,432,593,'(b)  同时执行的两个区间')
    for idx in range(3):
        owns=[i for i,r in enumerate(take) if r['slot']==idx];x=30+idx*210
        s.bank(x,482,183,52,'槽 '+str(idx),' → '.join('F'+str(take[i]['i']) for i in owns),
               color=G,fill=F,ts=17,ss=16)
    s.label(31,550,638,67,'同一帧复用同一槽；回调结束后归还。此处显示实际取得的槽号；\n不是每个线程永久占用一个槽，也不是逐帧复制整个频谱。',16,G)
    a,b=take[:2]
    ov=max(0,min(a['detect_end'],b['remap_end'])-max(a['detect_start'],b['read_start']))
    s.label(734,480,576,56,f'F{a["i"]} 的检测调用与 F{b["i"]} 的成像任务\n在这个窗口实际重叠 {ov:.2f} ms。',21,TE,True)
    s.label(734,548,588,69,f'独立的一小时档案：{hour["count"]["completed"]:,} / {hour["scheduled_frames"]:,} 帧，输入 30 Hz；\n从计划到达到框 p50 {hour["latency_ms"]["arrival_to_boxes_ms"]["p50"]:.2f} ms，p95 {hour["latency_ms"]["arrival_to_boxes_ms"]["p95"]:.2f} ms。',17,G)
    s.foot(f'图 6   该图从另一次 {trace["frame_count"]} 帧短回放中固定选择 F20…F23；8 帧预热未计入。两份历史 ADC 交替投递，3 cm 网格，energy32、16 列批处理、3 槽、无预览。',
           '时轴来自每个工作线程的单调时钟边界，不是把分段中位数相加得到。F20 投递为 0 ms；一小时收据是独立实验，不能将其分位数当成这四帧的时长。')
    return s

def butterfly():
    s=Sheet(7,'A 蝶形信号流','附图 A　八点正向 FFT 的蝶形图怎样读',
        '这里用 radix-2、时间抽取（DIT）解释 FFT 的数值依赖。输入以位反转序进入，输出是自然频点序；它不是本板 FFTW 执行计划或硅上布线图。')
    s.tag(24,102,735,'(a)  信号流：每列推进一级，黑点是该级产生的数据')
    cols=[109,310,513,716];ys=[200+47*j for j in range(8)]
    for j,(x,n) in enumerate(zip(cols,['输入','级 1  /  2 点','级 2  /  4 点','级 3  /  8 点'])):
        s.label(x-67,149,134,28,n,18,K,True,'center')
    for layer in range(3):
        span=2**layer;x,x1=cols[layer:layer+2]
        for j in range(8):s.line((x,ys[j]),(x1,ys[j]),G,.93)
        for base in range(0,8,2*span):
            for jj in range(span):
                u=base+jj;v=u+span
                s.line((x,ys[u]),(x1,ys[v]),TE,1.25)
                s.line((x,ys[v]),(x1,ys[u]),TE,1.25)
    for j,ix in enumerate([0,4,2,6,1,5,3,7]):
        s.label(28,ys[j]-14,65,28,f'x[{ix}]',17,G,False,'right','Cambria')
        for x in cols:s.dot(x,ys[j],3.5,K)
        s.label(725,ys[j]-14,74,28,f'X[{j}]',17,BL,True,'left','Cambria')
    s.label(39,550,741,37,'交叉线只在黑点处汇合；旋转因子与加减号由右侧蝶形规则确定。',17,G)
    s.line((811,110),(811,625),GRID,1)
    s.tag(828,102,491,'(b)  展开同一级中的一个蝶形')
    s.label(842,165,80,26,'输入 a',17,K,True)
    s.label(842,337,80,26,'输入 b',17,K,True)
    s.wire([(857,201),(972,201),(972,218),(1118,218)],K,1.6)
    s.dot(943,201,3,K);s.wire([(943,201),(943,156),(1078,156),(1078,295),(1118,295)],K,1.2)
    s.disk(981,371,22,'×',col=TE,fill=TL)
    s.wire([(857,371),(959,371)],TE,1.6)
    s.wire([(981,430),(981,393)],BL,1.3)
    s.label(871,435,230,30,'W(L,j) = exp(−2πij/L)',17,BL,False,'center','Cambria')
    s.wire([(1003,371),(1040,371),(1040,240),(1118,240)],TE,1.6)
    s.dot(1040,320,3,TE);s.wire([(1040,320),(1118,320)],TE,1.4)
    # Two-input arrow ports terminate at the left boundary of each arithmetic block.
    s.op(1118,202,75,55,'a + t',tone=TE,fill=TL,ts=18)
    s.op(1118,281,75,55,'a − t',tone=TE,fill=TL,ts=18)
    s.wire([(1193,229),(1283,229)],TE);s.wire([(1193,305),(1283,305)],TE)
    s.label(1195,192,124,26,'上支输出',16,TE,False,'center')
    s.label(1195,318,124,26,'下支输出',16,TE,False,'center')
    s.label(837,485,476,55,'第 s 级组长 L = 2ˢ，每组上、下两半配对；\n取 t = W(L,j) · b，j 是组内上半支的偏移。',17,G)
    s.label(840,557,477,52,'本例共有 3 级 × 每级 4 个蝶形。\n同一复数相加、相减前都要满足前级的数据依赖。',17,K,True)
    s.foot('附图 A   普通、未归一化的正向 DFT。主项目对快时间做 1024 点、对慢时间做 128 点；板端掩膜、奇偶变号和移位在图 3 单独标出。',
           '阅读对照：Garrido，A Survey on Pipelined FFT Hardware Architectures，Fig. 1–2（流图）、Fig. 7–9（SDF 结构及时间行为）。本图为自行绘制的 8 点教学例。')
    return s

def audited_graph_counts(graph):
    from collections import Counter
    ns={n.get('name'):n for n in graph['nodes'] if n.get('name')}
    assert graph['inputs'][0]['shape']==[1,3,640,384] and graph['outputs'][0]['shape']==[1,13,5040]
    assert graph['counts']==dict(Counter(n['op'] for n in graph['nodes']))
    assert all('/model/model.23/'+name in ns for name in ('Concat','Concat_1','Concat_3','dfl/Softmax','Sigmoid'))
    assert ns['/model/model.23/Concat_3']['outputs']==['predictions']
    # Trace structural edges across exported quantize/dequantize wrappers.
    import re
    prod={o:n for n in graph['nodes'] for o in n['outputs']}
    def upstream(v,seen):
        if v not in prod or v in seen:return set()
        seen.add(v);n=prod[v];m=re.search(r'/model/model\.(\d+)',n.get('name',''))
        return {int(m[1])} if m else set().union(*(upstream(a,seen) for a in n['inputs']))
    for j,layer in enumerate((16,19,22)):
        for branch in ('cv2','cv3'):
            assert any(n.get('name','').startswith(f'/model/model.23/{branch}.{j}/') and
                       any(layer in upstream(i,set()) for i in n['inputs']) for n in graph['nodes'])
    return graph['counts']

def network(counts):
    s=Sheet(8,'B YOLO 模型计算图','附图 B　YOLO11 检测头：特征从哪里来，两条分支怎样合并',
        '按板端矩形 ONNX 的图结构审计绘制。层号沿用导出模型；图表示张量依赖和可见接口，不表示每个 ONNX 节点在 A100 上都有一个独立硬件单元。')
    s.tag(24,105,1303,'(a)  上采样与下采样的多尺度融合  /  箭头标出真实模块之间的依赖')
    for x,y,w,t,u in [(32,169,140,'层 10','深层特征'),(282,169,168,'层 13','与层 6 融合'),(572,169,169,'层 16 · P3','与层 4 融合'),
                       (857,169,168,'层 19 · P4','与层 13 融合'),(1151,169,169,'层 22 · P5','与层 10 融合')]:
        s.op(x,y,w,68,t,u,tone=TE,fill=TL,ts=18)
    for x0,x1,lab in [(172,282,'↑ 11 / 12'),(450,572,'↑ 14 / 15'),(741,857,'↓ 17 / 18'),(1025,1151,'↓ 20 / 21')]:
        s.wire([(x0,204),(x1,204)],TE);s.label(x0,171,x1-x0,25,lab,16,G,False,'center')
    s.wire([(102,237),(102,297),(1233,297),(1233,237)],G,1.2)
    s.wire([(369,237),(369,266),(938,266),(938,237)],G,1.2)
    s.label(475,269,385,24,'跳接：13 → 18；10 → 21',15,G,False,'center')
    s.line((24,320),(1335,320),GRID,1)
    s.tag(24,328,1160,'(b)  层 23：三个输入尺度，各自分为框回归和类别两支，再按候选位置拼接')
    for i,(r,c,layer) in enumerate([(80,48,16),(40,24,19),(20,12,22)]):
        y=389+i*70
        s.bank(34,y,188,49,f'层 {layer}  /  {r} × {c}',f'{r*c:,} 个位置',color=G,ts=17,ss=13)
        s.wire([(222,y+24),(257,y+24),(257,y+8),(289,y+8)],TE,1.1)
        s.wire([(257,y+24),(257,y+41),(289,y+41)],BL,1.1)
        s.dot(257,y+24,2.2,G)
        s.op(289,y-2,139,23,'cv2.'+str(i)+'  回归',tone=TE,fill=TL,ts=14)
        s.op(289,y+29,139,23,'cv3.'+str(i)+'  分类',tone=BL,fill=BG,ts=14)
        # Independent fan-in wires terminate on the corresponding input ports.
        xj=461+i*16;yj=403+i*10
        s.wire([(428,y+9),(xj,y+9),(xj,yj),(542,yj)],TE,1.15)
        xj=510+i*9;yj=529+i*11
        s.wire([(428,y+40),(xj,y+40),(xj,yj),(542,yj)],BL,1.05,True)
    s.op(542,385,223,74,'Concat · 回归支路','变形 / DFL Softmax',tone=TE,fill=TL,ts=17)
    s.op(542,508,223,70,'Concat · 分类支路','逐类别 Sigmoid',tone=BL,fill=BG,ts=17)
    s.wire([(765,421),(823,421),(823,458),(868,458)],TE)
    s.wire([(765,545),(823,545),(823,492),(868,492)],BL,1.5,True)
    s.op(868,431,155,85,'Concat_3','位置对齐后拼接',ts=17)
    s.wire([(1023,474),(1064,474)])
    s.bank(1064,426,246,96,'predictions','FP32 [1,13,5040]\n4 个框分量 + 9 类分数',color=BL,fill=BG,ts=18,ss=15)
    s.label(34,600,1275,40,f'导出图 {sum(counts.values()):,} 个节点，其中 Conv {counts["Conv"]}、QuantizeLinear {counts["QuantizeLinear"]}、DequantizeLinear {counts["DequantizeLinear"]}；这是模型图计数，不能用作硬件指令数。',17,K)
    s.foot('附图 B   80×48 + 40×24 + 20×12 = 5,040 个候选位置。虚线蓝色为分类、实线绿色为框回归（此页局部图例）。后续阈值、NMS 和坐标还原见图 5。',
           '结构来自板上同一模型 SHA-256 50190503…c458f；只读取节点类型、激活连接和输入输出形状，未导出任何权重。芯片内部融合、缓存容量和周期时序未观测。')
    return s

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bench','hour','footprint','trace','graph'):p.add_argument('--'+k,type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    inputs=(a.bench,a.hour,a.footprint,a.trace,a.graph)
    if any(inputs):
        if not all(inputs):p.error('use all five receipt arguments together, or none for the published snapshot')
        b={k:read(a.bench/(k+'.json')) for k in ('i7','rtx','k3')};h=read(a.hour);f=read(a.footprint);raw=read(a.trace)
        assert raw['model_sha256']==h['model_sha256'] and raw['source_sha256']==h['source_sha256']
        assert all(q['frame_sha256']==h['source_sha256'][0] for q in b.values())
        graph=read(a.graph);assert graph['sha256']==h['model_sha256']
        counts=audited_graph_counts(graph);t={'frame_count':len(raw['frames']),'display_frames':raw['frames'][20:24]}
    else:
        snapshot=read(Path(__file__).with_name('hardware_atlas.inputs.json'))
        b,h,f,t,counts=(snapshot[k] for k in ('bench','hour','footprint','trace','graph_counts'))
    ps=[system(f,h),platforms(b),fft(),vector(),detector(f),timing(t,h),butterfly(),network(counts)]
    a.out.mkdir(parents=True,exist_ok=False)
    obj={'width':W,'height':H,'pxPerIn':W*25.4/180,'documentName':'K3_Hardware_Dataflow.vsdx','pages':[s.as_view() for s in ps]}
    (a.out/'scene.json').write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    from atlas_preview import write_preview
    write_preview(obj,a.out)
    print([len(s.items) for s in ps])
if __name__=='__main__':main()
