"""Finite-controller expected calls; diagnostic only, no quantum circuits."""
import math
import numpy as np

def windows(n, growth, policy):
    space=1<<max(1,(n-1).bit_length())
    cap=math.sqrt(space) if policy=='real' else math.ceil(math.sqrt(space))
    m=1.0 if policy=='real' else 1
    result=[]
    while m<cap:
        result.append(math.ceil(m))
        m=min(cap,growth*m) if policy=='real' else min(cap,max(m+1,math.ceil(growth*m)))
    return result,math.ceil(cap)


def success_probabilities(space, width):
    r=np.arange(space+1,dtype=float)
    theta=np.arcsin(np.sqrt(r/space))
    result=np.zeros(space+1)
    if space>1:
        result[1:-1]=.5-np.sin(4*width*theta[1:-1])/(4*width*np.sin(2*theta[1:-1]))
    result[-1]=1.
    return np.clip(result,0.,1.)


def expectation(n,growth,policy,delta=1e-3):
    space=1<<max(1,(n-1).bit_length())
    reps=math.ceil((math.log(n*(n+1))-math.log(delta))/math.log(4/3))
    ws,cap=windows(n,growth,policy)
    reach=np.ones(space+1);calls=np.zeros(space+1);attempts=np.zeros(space+1)
    for w in ws:
        calls+=reach*(w-1)/2
        attempts+=reach
        reach*=1-success_probabilities(space,w)
    p=success_probabilities(space,cap)
    with np.errstate(divide='ignore',invalid='ignore'):
        cap_fail=np.exp(reps*np.log1p(-p))
        cap_trials=-np.expm1(reps*np.log1p(-p))/p
    cap_trials[0]=reps
    calls+=reach*cap_trials*(cap-1)/2
    attempts+=reach*cap_trials
    premature=reach*cap_fail;premature[0]=0. # empty termination is correct
    # Enumeration cost F(k)=search(k)+(1-fail(k))*F(k-1).
    total=np.zeros(n+1);total_attempts=np.zeros(n+1);empty=np.zeros(n+1);failure=np.zeros(n+1)
    total[0]=calls[0];total_attempts[0]=attempts[0];empty[0]=calls[0]
    for k in range(1,n+1):
        survive=1-premature[k]
        total[k]=calls[k]+survive*total[k-1]
        total_attempts[k]=attempts[k]+survive*total_attempts[k-1]
        empty[k]=survive*empty[k-1]
        failure[k]=premature[k]+survive*failure[k-1]
    return dict(calls=total,attempts=total_attempts,empty=empty,failure=failure,
                search_calls=calls,search_attempts=attempts,search_failure=premature,
                repetitions=reps,cap=cap,precap_widths=ws)

