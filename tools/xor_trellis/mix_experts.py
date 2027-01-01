"""Collects the experts of a mix (choose_bits.py) from the packed files of its formats, for ink-tool pack --experts.

  mix_experts.py MIX.json OUT.inkm     reads eval_runs/xor_trellis/experts_FORMAT+c.inkq, written by quality.py score FORMAT+c --pack

An expert becomes 4, 5, 6 or 8 pieces of 270,336 bytes (1, 1.25, 1.5 or 2 bits), so that the engine's cache can hold different sizes without
gaps. A piece holds as many units of gate/up as of down. The first also has the column scales of gate/up, the second those of down.
OUT is a 64-byte header, the number of pieces of every expert (0 if removed), and from byte 4096 the pieces.
"""
import sys,json,struct,pathlib,numpy as np
PIECE=270336; WORDS=dict(q10=4,q125=5,x15p3=6,x20=8); CODE=dict(q10=100,q125=125,x15p3=150,x20=200); UNITS={4:144,5:116,6:96,8:72}
def pieces(gate,down,w):   # the bytes of one expert as quality.py packs them -> its pieces
    g,d=80+288*w,48+144*w; n=UNITS[w]; assert len(gate)==576*g+2304 and len(down)==576*d+1152; out=np.zeros((w,PIECE),np.uint8)
    for k in range(w):
        a,b=gate[k*n*g:min(576,(k+1)*n)*g],down[k*n*d:min(576,(k+1)*n)*d]; out[k,:len(a)]=a; out[k,n*g:n*g+len(b)]=b
    for k,cols in((0,gate[576*g:]),(1,down[576*d:])): out[k,n*(g+d):n*(g+d)+len(cols)]=cols
    return out
if __name__=='__main__':
    mix=json.loads(pathlib.Path(sys.argv[1]).read_text()); F=mix['formats']; pick=np.array(mix['pick']); assert pick.shape==(24,128); src={}
    for f in F:
        if f=='0' or not (pick==F.index(f)).any(): continue
        p=pathlib.Path(f'eval_runs/xor_trellis/experts_{f}+c.inkq'); m=np.memmap(p,np.uint8,'r'); assert bytes(m[:8])==b'INKXOR01'; h=struct.unpack('<6I',m[8:32]); assert h[:2]==(CODE[f],)*2 and h[4:]==(24,128) and len(m)==64+3072*(h[2]+h[3]),(p,h); src[f]=(m,h[2],h[3])
    words=np.array([[0 if F[i]=='0' else WORDS[F[i]] for i in r] for r in pick],np.uint8)
    with open(sys.argv[2],'wb') as out:
        out.write((b'INKXOR02'+struct.pack('<6I',0,0,PIECE,0,24,128)).ljust(64,b'\0')+words.tobytes()); out.write(b'\0'*(4096-out.tell()))
        for l in range(24):
            for e in range(128):
                f=F[pick[l,e]]
                if f=='0': continue
                m,g,d=src[f]; o=64+(l*128+e)*(g+d); out.write(pieces(m[o:o+g],m[o+g:o+g+d],int(words[l,e])).tobytes())
        print(f'{sys.argv[2]}: {out.tell()/1e9:.2f} GB, {int(words.sum())} pieces, {int((words==0).sum())} experts removed')
