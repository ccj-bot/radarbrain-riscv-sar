"""Read complete frames from a local archival video using the board's installed FFmpeg."""
import json,os,subprocess,tempfile
from fractions import Fraction
from pathlib import Path
import numpy as np

def probe_video(path):
    path=Path(path).resolve(strict=True)
    if not path.is_file():raise ValueError('expected a local video file')
    cmd=['ffprobe','-v','error','-protocol_whitelist','file,pipe','-select_streams','v:0','-show_entries',
         'stream=codec_name,width,height,avg_frame_rate,nb_frames,pix_fmt,color_range,color_space,chroma_location,sample_aspect_ratio:stream_side_data=rotation','-of','json',str(path)]
    streams=json.loads(subprocess.check_output(cmd,timeout=30))['streams']
    if len(streams)!=1:raise ValueError('no unique primary video stream')
    meta=streams[0];w=int(meta['width']);h=int(meta['height'])
    if min(h,w)<1 or w*h>4096*4096 or meta.get('sample_aspect_ratio','1:1') not in ('1:1','N/A') or any(int(sd.get('rotation',0))%360 for sd in meta.get('side_data_list',[])):raise ValueError('unsupported sample aspect, rotation metadata or frame size')
    rate=meta.get('avg_frame_rate','0/1');meta['nominal_video_fps']=float(Fraction(rate)) if rate!='0/0' else None
    return meta

class VideoFrames:
    """Caller supplies a writable RGB8 frame. No preprocessing, frame skipping or shell commands."""
    def __init__(self,path,meta,decoder='software',threads=2,pixel_format='rgb24'):
        if decoder not in ('software','stcodec') or threads<1:raise ValueError('invalid decoder')
        if pixel_format not in ('rgb24','bgr24','yuv420p','nv12'):raise ValueError('unsupported decoder transport')
        self.path=Path(path).resolve(strict=True);h,w=int(meta['height']),int(meta['width']);self.encoder=meta['codec_name'];self.frames=0;self.done=False
        if pixel_format in ('yuv420p','nv12') and (h%2 or w%2):raise ValueError('planar 4:2:0 transport requires even dimensions here')
        self.shape=(h,w,3) if pixel_format in ('rgb24','bgr24') else (h*3//2,w)
        if self.encoder!='h264':raise ValueError('this replay has been qualified only for H.264')
        # Some vendor decoder libraries print diagnostics to stdout regardless of
        # FFmpeg's loglevel. Allocate a separate descriptor for the raw bytes;
        # never discard a guessed number of bytes or try to identify log text inside pixels.
        read_fd,write_fd=os.pipe();self.payload=os.fdopen(read_fd,'rb',buffering=0)
        self.log=tempfile.TemporaryFile();self.cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-protocol_whitelist','file,pipe','-noautorotate',
            '-threads',str(threads),'-c:v','h264_stcodec' if decoder=='stcodec' else 'h264','-i',str(self.path),'-map','0:v:0','-an','-sn','-dn',
            '-threads:v','1','-fps_mode','passthrough','-pix_fmt',pixel_format,'-c:v','rawvideo','-f','rawvideo','pipe:'+str(write_fd)]
        try:self.proc=subprocess.Popen(self.cmd,stdin=subprocess.DEVNULL,stdout=self.log,stderr=self.log,pass_fds=(write_fd,),bufsize=0)
        except BaseException:self.payload.close();self.log.close();raise
        finally:os.close(write_fd)
    def _message(self):
        self.log.seek(0);return self.log.read()[-2400:].decode(errors='replace')
    def read(self,out):
        if out.shape!=self.shape or out.dtype!=np.uint8 or not out.flags.c_contiguous or not out.flags.writeable:raise ValueError('expected a writable RGB frame of the stream dimensions')
        if self.done:return False
        view=memoryview(out).cast('B');off=0
        while off<len(view):
            n=self.payload.readinto(view[off:])
            if not n:
                self.done=True;rc=self.proc.wait(timeout=20)
                if rc or off:raise RuntimeError(f'FFmpeg decoder failed (status {rc}, trailing {off} bytes): '+self._message())
                return False
            off+=n
        self.frames+=1;return True
    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        finally:self.payload.close();self.log.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
