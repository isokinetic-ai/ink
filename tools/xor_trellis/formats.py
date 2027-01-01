"""Formats by name: each returns (code for gate and up, code for down)."""
from codec import *
T15=lambda q=0:table('tools/luts/tq15_L9.npz',q); T125=lambda q=0:table('tools/luts/tq125_L10.npz',q); two=lambda c:(c,c)
X15p2=lambda:xor(3,2,2,(2,2,2),(398,74,253,106),qs=16); X15p3=lambda:xor(3,2,3,(3,3,2),(1062,1674,520,287,1730,536),qs=16); X15s=lambda:xor(3,2,3,(3,3,2),(1,1126,2000,2,1430,912),qs=16)
X10=lambda:xor(1,1,3,(8,),(481,134,42),qs=16); X125=lambda:xor(5,4,3,(2,2,1,1,1),(3441,648,3292,1308,1557,568,3457,3789,4073,2395,3636,2273),qs=16); X20=lambda:xor(2,1,3,(4,4),(607,738,348),qs=16)
Q125=lambda:xor(5,4,2,(1, 1, 1, 1, 1),(58, 936, 516, 710, 778, 958, 493, 664),qs=16); Q10=lambda:xor(1,1,2,(9,),(807, 530),qs=16)   # two planes, the fast ones on the Neo
FORMATS=dict(tq15=lambda:two(T15()),tq125=lambda:two(T125()),x15p2=lambda:two(X15p2()),x15p3=lambda:two(X15p3()),x15s=lambda:two(X15s()),x10=lambda:two(X10()),x125=lambda:two(X125()),x20=lambda:two(X20()),q10=lambda:two(Q10()),q125=lambda:two(Q125()),g10d125=lambda:(Q10(),Q125()),g125d10=lambda:(Q125(),Q10()),q15=lambda:two(X15p2()),g10d15=lambda:(Q10(),X15p2()))
