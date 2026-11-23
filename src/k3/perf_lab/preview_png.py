"""Write the exact source appearance as an indexed PNG when overlays don't need RGB."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

def reference_model_pixels(plan,original_gray):
    """Independent preview oracle: full raster -> OpenCV eager color resize -> unpad and inverse-rotate in NumPy."""
    x=plan.prepare(original_gray,eager=True);ratio,left,top=plan.geometry
    rh,rw=(plan.w,plan.h) if plan.rotation in (90,270) else (plan.h,plan.w)
    h,w=round(rh*ratio),round(rw*ratio)
    rgb=np.rint(x[0,:,top:top+h,left:left+w].transpose(1,2,0)*255).astype('u1')
    return np.ascontiguousarray(np.rot90(rgb,plan.rotation//90))

def write_preview(path,source,boxes,*,display=None,form='rgb',level=6,encoder=None):
    """'indexed' retains the original annotated appearance; 'indexed-raw'/'gray' save pixels and leave boxes in the frame record."""
    if form not in ('rgb','indexed','indexed-raw','gray') or not 0<=level<=9:raise ValueError('invalid preview format or PNG compression level')
    a=np.asarray(source);plane=a.ndim==2
    if a.dtype!=np.uint8 or not (plane or (a.ndim==3 and a.shape[2]==3)):raise ValueError('expected source Gray8 or RGB8')
    if form in ('indexed-raw','gray') and not plane:raise ValueError('a genuine Gray8 source is required; RGB luminance is not inferred')
    if plane and display is None and form!='gray':raise ValueError('a source palette is required')
    if encoder is not None:
        if encoder.level!=level:raise ValueError('requested level differs from reusable encoder')
        mode='L' if form=='gray' else 'P' if plane and (form=='indexed-raw' or (form=='indexed' and not boxes)) else 'RGB'
        src=display.rgb(a) if mode=='RGB' and plane else a
        if boxes and mode=='RGB':
            im=Image.fromarray(src);draw=ImageDraw.Draw(im)
            for box in boxes:
                q=box['xyxy'];draw.rectangle(q,outline='yellow',width=2);draw.text((q[0],q[1]),box['class'],fill='yellow')
            src=np.asarray(im)
        encoder.save(path,mode,np.ascontiguousarray(src),display.table if mode=='P' else None)
        return {'png_mode':mode,'overlays_drawn':bool(boxes) and mode=='RGB','png_bytes':Path(path).stat().st_size}
    if form=='gray':
        im=Image.fromarray(a);mode='L'
    elif plane and (form=='indexed-raw' or (form=='indexed' and not boxes)):
        # putpalette changes an L image into P without quantizing it. Conversion
        # to RGB by an ordinary viewer uses the original 256 entries, including index zero.
        im=Image.fromarray(a);im.putpalette(display.table.tobytes(),rawmode='RGB');mode='P'
    else:
        im=Image.fromarray(display.rgb(a) if plane else a);mode='RGB'
        if boxes:
            draw=ImageDraw.Draw(im)
            for box in boxes:
                q=box['xyxy'];draw.rectangle(q,outline='yellow',width=2);draw.text((q[0],q[1]),box['class'],fill='yellow')
    im.save(Path(path),format='PNG',compress_level=level)
    return {'png_mode':mode,'overlays_drawn':bool(boxes) and mode=='RGB','png_bytes':Path(path).stat().st_size}
