from joint_report import np,out
a=np.loadtxt(out/'admission.txt').reshape(24,3,3,2)
f=np.loadtxt(out/'formats.txt').reshape(24,3,6)
assert np.array_equal(f[:,:,2],a[:,:,0,0])
sizes=np.array([17,22,26,27,33,34])
rng=np.random.default_rng(1803)
draw=np.column_stack((rng.integers(0,12,(5000,12)),rng.integers(12,24,(5000,12))))
for i,cap in enumerate([534,867,1199]):
    print(cap,'slots',cap*26//sizes)
    traffic=f[:,i].sum(0)*sizes*62208/(24*768*1e6)
    print('MB/token',traffic.round(3),'savings',(100*(1-traffic/traffic[2])).round(2))
    b=a[draw,i,:,0].sum(1)
    print('admission change %',np.percentile(100*(b[:,1:]/b[:,:1]-1),[2.5,50,97.5],axis=0).round(2))
    print('upper bound bpw for universal base',round(cap*1.625/3072,3))
