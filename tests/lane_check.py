"""Prove by enumeration that both aligned and split tiles restore the stock reduction order."""
def validate(blocks,rows):
    # For each lane the tuple lists are precisely the ordered pairs of 32-wide groups
    # in the source vector, the half inside them and the global 16-byte weight fragment.
    for row in rows:
        base=row*blocks
        shift=base%4
        for lane in range(32):
            warp_src=((((lane//8)+shift)%4)*8)+(lane%4)*2+((lane//4)&1)
            new=[];orig=[]
            for start in range(-shift,blocks,4):
                sb=start+warp_src//8
                if 0<=sb<blocks:
                    tile=(base+start)//4
                    g=(warp_src//2)&3;half=warp_src&1
                    new.append((sb*8+2*g,sb*8+2*g+1,half,tile*32+warp_src))
            for sb in range(lane//8,blocks,4):
                g=lane%4;half=(lane//4)&1
                orig.append((sb*8+2*g,sb*8+2*g+1,half,(base+sb)*8+2*g+half))
            assert new==orig,(blocks,row,lane)
def main():
    for k in range(1,79):
        validate(k,[0,1,2,3,6652,6653,6654,6655,19964,19965,19966,19967])
    print('PASS. Reduction sequences agree for all 32 lanes and every row offset modulo 4.')
if __name__=='__main__':main()
