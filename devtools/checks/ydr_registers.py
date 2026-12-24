import struct,zlib,sys
def params(data):
    raw=zlib.decompress(data[16:],-15)
    ptr=lambda at: struct.unpack_from("<Q",raw,at)[0]&0x0FFFFFFF
    g=ptr(0x10); out=[]
    for i in range(struct.unpack_from("<H",raw,g+0x18)[0]):
        s=ptr(ptr(g+0x10)+8*i); p=ptr(s); n=raw[s+0x10]
        head=(struct.unpack_from("<I",raw,s+8)[0], raw[s+0x10:s+0x30].hex())
        size=sum(16*max(1,raw[p+16*k]) if raw[p+16*k] else 0 for k in range(n))
        hs=struct.unpack_from("<%dI"%n,raw,p+16*n+size)
        out.append((head,[(hex(hs[k]),raw[p+16*k],raw[p+16*k+1]) for k in range(n)]))
    return out
if __name__=="__main__":
    seen={}
    for f in sys.argv[1:]:
        for h,ps in params(open(f,'rb').read()): seen.setdefault(h[0],(h,ps))
    for h,ps in seen.values(): print(h,ps)
