"""Complete OPF classification: training-only MST, conquest and prediction."""
from dataclasses import asdict
import heapq
import json
from pathlib import Path
import time

import numpy as np

from .grover import SearchConfig
from .prototypes import select_mst_prototypes
from .sparse_qram import SparseQRAMQOPF, SparseLayout


class ClassicalOPF:
    """Independent classical conquest reference, using the same MST policy."""
    def fit(self,x,y):
        self.classes_,codes=np.unique(y,return_inverse=True)
        n=len(x)
        roots,selection=select_mst_prototypes(x,y)
        costs=np.full(n,np.inf);pred=np.full(n,-1,dtype=int);assigned=np.full(n,-1,dtype=int)
        updates=np.zeros(n,dtype=int);done=set();queue=[];ticket=0;trace=[];evaluations=0
        for s in roots:
            s=int(s);costs[s]=0;assigned[s]=codes[s];heapq.heappush(queue,(0.,ticket,s));ticket+=1
        start=time.perf_counter()
        while queue:
            cs,_,s=heapq.heappop(queue)
            if s in done or cs!=costs[s]:continue
            done.add(s)
            candidates=np.flatnonzero(costs>cs)
            distance=np.sum((x[candidates]-x[s])**2,axis=1)
            evaluations+=len(candidates)
            value=np.maximum(cs,distance)
            improved=value<costs[candidates]
            targets=candidates[improved];new=value[improved]
            for t,c in zip(targets,new):
                t=int(t);costs[t]=c;pred[t]=s;assigned[t]=assigned[s];updates[t]+=1
                heapq.heappush(queue,(float(c),ticket,t));ticket+=1
            trace.append({'source':s,'updated':targets.tolist()})
        self.X_=x.copy();self.costs_=costs;self.predecessors_=pred
        self.labels_=self.classes_[assigned];self.prototypes_=roots;self.update_counts_=updates
        self.prototype_selection_=selection
        self.processing_order_=np.array([r['source'] for r in trace]);self.trace_=trace
        self.statistics_={'backend':'classical_opf','n':n,'prototype_selection':selection,
                          'weight_precompute_seconds':0.,'training_seconds':time.perf_counter()-start,
                          'positions_examined':n*n,'distance_evaluations':evaluations,
                          'total_improvements':int(updates.sum())}
        return self



class OPFClassifier:
    """Complete supervised OPF with interchangeable conquest engines.

    Parameters
    ----------
    conquest : {"sparse_qram", "classical"}, default "sparse_qram"
        Use the specialized ideal-QRAM simulator or the independent classical
        reference. Prototype selection and prediction are classical in both.
    decimals : int, default 1
        Fixed decimal resolution (0 through 6). Coordinates are rounded with
        numpy.rint, multiplied by 10**decimals and translated to nonnegative
        integers using training-only offsets. This can change an arbitrary
        dataset; the published one-decimal Iris coordinates are exact.
    search : SearchConfig or None
        Random seed, global failure budget and index simulation limit.

    Notes
    -----
    fit selects prototypes as the endpoints of differently labelled MST
    edges. Strict improvements, FIFO queue ties and ascending target order
    define reproducibility. Quantum enumeration is probabilistic; exact
    equivalence is conditional on finding every improvement. The evaluation
    runner checks the complete training trajectory against ClassicalOPF.

    Fitted attributes include model_ (the conquest engine), prototypes_
    (training-row indices), classes_, prototype_selection_ and statistics_.
    Distances are always computed by reversible gates in quantum conquest
    and ordinary on-demand arithmetic in the classical reference.
    This class simulates ideal memory; it does not submit jobs to a QPU.
    """
    def __init__(self,*,conquest='sparse_qram',decimals=1,search=None):
        if conquest not in ('sparse_qram','classical'):raise ValueError('Invalid conquest')
        if isinstance(decimals,bool) or not isinstance(decimals,int) or not 0<=decimals<=6:raise ValueError('decimals must be 0..6')
        self.conquest=conquest;self.decimals=decimals
        self.search=search or SearchConfig();self._fitted=False

    def _round(self,X):
        x=np.asarray(X,dtype=float)
        if x.ndim!=2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():raise ValueError('Provide a finite numeric feature matrix')
        values=np.rint(x*(10**self.decimals))
        if np.max(np.abs(values))>=(1 << 50):raise ValueError('Features too large for integer encoding')
        return x,values.astype(np.int64)

    def fit(self,X,y):
        """Fit from finite numeric X of shape (n_samples, n_features).

        y is a one-dimensional numeric or string label array. Only these
        training rows determine the encoding offsets, MST and prototypes.
        Returns self; an invalid input or unsupported precision raises
        ValueError. The previous fitted state is invalidated before work.
        """
        self._fitted=False;started=time.perf_counter()
        raw,rounded=self._round(X)
        truth=np.asarray(y)
        if truth.shape!=(len(raw),) or truth.dtype.kind not in 'biufUS':raise ValueError('Invalid labels')
        if truth.dtype.kind=='f' and not np.isfinite(truth).all():raise ValueError('Invalid labels')
        # Translation is learned exclusively on the training data. No clipping
        # is applied at prediction if test points lie outside training ranges.
        self.offset_=np.maximum(0,-rounded.min(axis=0))
        encoded=rounded+self.offset_
        if encoded.max()>=(1 << 30):raise ValueError('Encoded features exceed supported range')
        bound=sum((int(b)-int(a))**2 for a,b in zip(encoded.min(0),encoded.max(0)))
        if bound>=(1 << 30)-1:raise ValueError('Encoded distances exceed 30 bits; reduce decimals or rescale features')
        if self.conquest=='sparse_qram':
            model=SparseQRAMQOPF(search=self.search).fit(encoded,truth)
        else:model=ClassicalOPF().fit(encoded,truth)
        self.model_=model;self.X_encoded_=encoded;self.classes_=model.classes_
        self.prototypes_=model.prototypes_;self.prototype_selection_=model.statistics_['prototype_selection']
        self.statistics_={'conquest':self.conquest,'decimals':self.decimals,
                          'encoding_offset':self.offset_.tolist(),'max_training_rounding_error':float(np.max(np.abs(raw-rounded/(10**self.decimals)))),
                          'fit_total_seconds':time.perf_counter()-started,'engine':model.statistics_}
        self._fitted=True
        return self

    def predict(self,X):
        """Return labels using classical minimax attachment to the forest.

        Test coordinates use the fitted decimal encoding and translation,
        with no clipping to training ranges. Equal attachment costs choose
        the first training node in the fitted processing order. Prediction
        costs O(n_test * n_train * dimension) arithmetic in this version.
        """
        if not self._fitted:raise RuntimeError('Fit first')
        _,rounded=self._round(X)
        if rounded.shape[1]!=self.X_encoded_.shape[1]:raise ValueError('Feature dimension mismatch')
        encoded=rounded+self.offset_
        # Prediction is classical; signed out-of-range query coordinates are
        # legitimate. Float64 differences avoid integer-square overflow.
        training=self.X_encoded_.astype(float)
        order=self.model_.processing_order_
        labels=[]
        for point in encoded:
            distance=np.sum((training-point.astype(float))**2,axis=1)
            best=order[np.argmin(np.maximum(distance[order],self.model_.costs_[order]))]
            labels.append(self.model_.labels_[best])
        return np.asarray(labels,dtype=self.model_.labels_.dtype)

    def score(self,X,y):
        """Return ordinary classification accuracy, between zero and one."""
        prediction=self.predict(X);truth=np.asarray(y)
        if truth.shape!=prediction.shape:raise ValueError('Label shape mismatch')
        return float(np.mean(prediction==truth))

    def save(self,path,*,overwrite=False):
        """Save a prediction-ready .npz model without Python pickle.

        Includes encoding, forest, training features, audit
        statistics. Existing files require overwrite=True. Returns Path.
        """
        if not self._fitted:raise RuntimeError('Fit first')
        path=Path(path)
        if path.suffix!='.npz':raise ValueError('Use .npz')
        if path.exists() and not overwrite:raise FileExistsError(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        m=self.model_
        meta={'pipeline_format_version':1,'conquest':self.conquest,
              'decimals':self.decimals,'search':asdict(self.search),'statistics':self.statistics_,
              'trace':m.trace_,'layout':asdict(m.layout_) if self.conquest=='sparse_qram' else None}
        arrays={key:getattr(m,key+'_') for key in ['classes','labels','costs','predecessors','prototypes','update_counts','processing_order']}
        np.savez_compressed(path,metadata=np.array(json.dumps(meta)),X=self.X_encoded_,offset=self.offset_,**arrays)
        return path

    @classmethod
    def load(cls,path):
        """Restore a model saved by this wrapper; does not resume a search."""
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata']))
            if meta['pipeline_format_version']!=1:raise ValueError('Unsupported pipeline format')
            if meta['conquest']=='sparse_qram' and not meta['layout']['feature_offsets']:
                raise ValueError('Saved model must contain coordinate registers')
            obj=cls(conquest=meta['conquest'],decimals=meta['decimals'],search=SearchConfig(**meta['search']))
            m=SparseQRAMQOPF(search=obj.search) if obj.conquest=='sparse_qram' else ClassicalOPF()
            for key in ['classes','labels','costs','predecessors','prototypes','update_counts','processing_order']:
                setattr(m,key+'_',data[key].copy())
            m.X_=data['X'].copy()
            m.statistics_=meta['statistics']['engine'];m.trace_=meta['trace'];m._fitted=True
            m.prototype_selection_=m.statistics_['prototype_selection']
            if meta['layout']:
                m.layout_=SparseLayout(**{**meta['layout'],'feature_offsets':tuple(meta['layout']['feature_offsets'])})
                m.value_bits_=m.layout_.value_bits
            obj.model_=m;obj.X_encoded_=m.X_;obj.offset_=data['offset'].copy();obj.classes_=m.classes_
            obj.prototypes_=m.prototypes_;obj.statistics_=meta['statistics']
            obj.prototype_selection_=m.statistics_['prototype_selection'];obj._fitted=True
        return obj


def stratified_holdout(y,*,test_size=.3,seed=0):
    """Return disjoint shuffled (train_indices, test_indices).

    Round each class test count to the nearest integer, keeping at least one
    row of each class in each partition. Classes with fewer than two rows
    are rejected. The seed controls only this split, not quantum search.
    """
    labels=np.asarray(y)
    if labels.ndim!=1 or not len(labels) or not 0<test_size<1:raise ValueError('Invalid split inputs')
    rng=np.random.default_rng(seed);train=[];test=[]
    for label in np.unique(labels):
        ids=rng.permutation(np.flatnonzero(labels==label))
        if len(ids)<2:raise ValueError('Each class needs at least two examples for holdout')
        count=min(len(ids)-1,max(1,int(np.floor(len(ids)*test_size+.5))))
        test.extend(ids[:count]);train.extend(ids[count:])
    return rng.permutation(np.array(train,dtype=int)),rng.permutation(np.array(test,dtype=int))


def classification_metrics(y_true,y_pred,*,labels=None):
    """Compute JSON-compatible classification metrics and confusion counts.

    Rows of the confusion matrix are truth; columns are predictions, in
    the returned labels order. Undefined precision/recall/F1 terms are zero.
    Balanced accuracy averages recall over represented truth classes.
    opf_accuracy implements the original paper's 1-mean(FPR+FNR)/2; it is
    different from ordinary accuracy and conventional balanced accuracy.
    Cohen kappa is None when its denominator vanishes. No external metrics
    package is needed. Supply labels to fix the confusion matrix ordering.
    """
    truth=np.asarray(y_true);prediction=np.asarray(y_pred)
    if truth.ndim!=1 or not len(truth) or truth.shape!=prediction.shape:raise ValueError('Invalid prediction shapes')
    labels=np.unique(np.concatenate([truth,prediction])) if labels is None else np.asarray(labels)
    if labels.ndim!=1 or not len(labels) or len(np.unique(labels))!=len(labels):raise ValueError('Invalid metric labels')
    lookup={v:i for i,v in enumerate(labels.tolist())}
    matrix=np.zeros((len(labels),len(labels)),dtype=int)
    for a,b in zip(truth.tolist(),prediction.tolist()):
        if a not in lookup or b not in lookup:raise ValueError('Unknown metric label')
        matrix[lookup[a],lookup[b]]+=1
    support=matrix.sum(axis=1);predicted=matrix.sum(axis=0);tp=np.diag(matrix)
    precision=np.divide(tp,predicted,out=np.zeros(len(labels),dtype=float),where=predicted!=0)
    recall=np.divide(tp,support,out=np.zeros(len(labels),dtype=float),where=support!=0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(len(labels),dtype=float),where=precision+recall!=0)
    n=len(truth);fp=predicted-tp;fn=support-tp
    fpr=np.divide(fp,n-support,out=np.zeros(len(labels),dtype=float),where=n-support!=0)
    fnr=np.divide(fn,support,out=np.zeros(len(labels),dtype=float),where=support!=0)
    accuracy=float(tp.sum()/n)
    expected=float(np.dot(support.astype(float),predicted)/n**2)
    return {'labels':labels.tolist(),'n':n,'accuracy':accuracy,'balanced_accuracy':float(recall[support>0].mean()),
            'precision_macro':float(precision.mean()),'recall_macro':float(recall.mean()),'f1_macro':float(f1.mean()),
            'f1_weighted':float(np.dot(f1,support)/n),'opf_accuracy':float(1-(fpr+fnr).mean()/2),
            'cohen_kappa':float((accuracy-expected)/(1-expected)) if expected<1 else None,
            'confusion_matrix':matrix.tolist(),
            'per_class':[{'label':label,'support':int(support[i]),'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i])} for i,label in enumerate(labels.tolist())]}
