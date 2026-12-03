"""Classical supervised OPF prototypes: endpoints of cross-label MST edges."""
import time
import numpy as np


def select_mst_prototypes(points, labels):
    """Select training prototypes using a complete-graph minimum spanning tree.

    Parameters
    ----------
    points : array-like, shape (n, d)
        Finite training coordinates. Edge weights are squared Euclidean.
    labels : array-like, shape (n,)
        Training labels. Test labels must never enter this function.
    Returns
    -------
    prototypes : ndarray of int
        Sorted endpoints of every MST edge joining different labels. A
        single-class dataset uses row zero as its sole prototype.
    statistics : dict
        Tree edges, boundary edges, work counters, duration and tie policy.

    Notes
    -----
    Prim's algorithm chooses the lowest vertex index on ties and the lowest
    parent on equal candidate weights. It evaluates n*(n-1)/2 distance pairs: O(n**2) for fixed dimension, even
    without a stored matrix. This step has not been quantized.
    """
    y=np.asarray(labels)
    if y.ndim!=1 or not len(y) or y.dtype.kind not in 'biufUS':raise ValueError('Invalid training labels')
    if y.dtype.kind=='f' and not np.isfinite(y).all():raise ValueError('Invalid training labels')
    n=len(y)
    x=np.asarray(points,dtype=float)
    if x.ndim!=2 or x.shape[0]!=n or not x.shape[1] or not np.isfinite(x).all():raise ValueError('Invalid training features')
    started=time.perf_counter()
    done=np.zeros(n,dtype=bool);best=np.full(n,np.inf);parent=np.full(n,-1,dtype=int)
    best[0]=0.;edges=[];pairs=0
    for _ in range(n):
        source=int(np.argmin(np.where(done,np.inf,best)))
        done[source]=True
        if parent[source]>=0:edges.append((int(parent[source]),source,float(best[source])))
        remaining=np.flatnonzero(~done)
        if not len(remaining):continue
        delta=x[remaining]-x[source]
        distance=np.einsum('ij,ij->i',delta,delta)
        pairs+=len(remaining)
        improve=(distance<best[remaining]) | ((distance==best[remaining]) & (source<parent[remaining]))
        target=remaining[improve]
        best[target]=distance[improve];parent[target]=source
    boundary=[(s,t,d) for s,t,d in edges if y[s]!=y[t]]
    prototypes=sorted({v for s,t,_ in boundary for v in (s,t)})
    single_class=len(np.unique(y))==1
    if single_class:prototypes=[0]
    if not prototypes or set(y[prototypes])!=set(np.unique(y)):raise RuntimeError('MST did not cover every training class')
    return np.array(prototypes,dtype=int),{
        'method':'mst_boundary','prototype_count':len(prototypes),'prototypes':prototypes,
        'mst_edges':[list(e) for e in edges],'boundary_edges':[list(e) for e in boundary],
        'mst_total_weight':float(sum(e[2] for e in edges)),
        'distance_evaluations':pairs,
        'weight_reads':0,
        'seconds':time.perf_counter()-started,'single_class_fallback':single_class,
        'ties':'lowest vertex, then lowest parent; zero-weight edges preserved',
    }
