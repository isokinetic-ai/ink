from joint_report import out,np,delta
z=np.load(out/'sweep.npz')
a=z['data']
assert a.shape==(24,3,4,9) and np.isfinite(a).all()
assert np.array_equal(z['scale'],[0,4,8,16])
assert np.array_equal(a[:,:,0],np.load(out/'test.npz')['data'][:,:,0])
rng=np.random.default_rng(1237)
idx=np.column_stack((rng.integers(0,12,(5000,12)),rng.integers(12,24,(5000,12))))
for c,cap in enumerate([534,867,1199]):
    x=a[:,c]
    t=x.sum(0)
    b=x[idx].sum(1)
    print(cap,'MB/token KL agreement %. Changes are saving %, KL change %, agreement pp')
    for i,name in enumerate(z['scale']):
        print(name,round(1.617408*t[i,3]/(24*768),3),round(t[i,0]/t[i,2],6),round(100*t[i,1]/t[i,2],4),delta(t)[i].round(4))
        if i:
            print('95% bounds',np.percentile(delta(b)[:,i],[2.5,97.5],axis=0).round(4))
            print('coding / chat',delta(x[:12].sum(0))[i].round(3),delta(x[12:].sum(0))[i].round(3))
            print('incl warmup savings',round(100*(1-t[i,6]/t[0,6]),3),'wins',int((x[:,i,0]<x[:,0,0]).sum()))
