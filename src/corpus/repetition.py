"""Past-only repeated-n-gram unlikelihood, disabled unless explicitly weighted.

At logit position t, x[t] is already visible and y[t] is the next token.
For ngram N, match the current last N-1 input tokens to a previously completed
N-gram prefix; its historical last token is a negative unless it is the gold.
All special IDs0..3 reset the candidate history; ignored targets add no loss.
Return SUM of per-position mean negative losses, matching summed CE and the
runner's effective-token gradient normalization across accumulated batches.
This is a local teacher-forced candidate heuristic, not a semantic judge or
an implementation of sequence-level sampled unlikelihood from the paper.
"""
from __future__ import annotations
import math
import torch
DEFAULT_REPETITION_WEIGHT=0.0
DEFAULT_REPETITION_NGRAM=4
DEFAULT_REPETITION_WINDOW=64
EOS_TOKEN=3
IGNORE_INDEX=-100
SPECIAL_TOKENS=(0,1,2,3)

def repetition_defaults():
    return dict(repetition_weight=0.0,repetition_ngram=4,repetition_window=64)

def validate_repetition_config(weight,ngram,window):
    if isinstance(weight,bool):raise ValueError('repetition_weight must be finite non-negative')
    weight=float(weight)
    if not math.isfinite(weight):raise ValueError('repetition_weight must be finite')
    if weight<0:raise ValueError('repetition_weight must be non-negative')
    if type(ngram) is not int or ngram<1:raise ValueError('repetition_ngram must be a positive integer')
    if type(window) is not int or window<1:raise ValueError('repetition_window must be a positive integer')
    return weight,ngram,window

def repetition_candidates(input_ids,target_ids,*,ngram,window):
    """Return (batch,position,unique negative,position candidate count) tuples.

    Window counts historical tail positions: t-window < j <= t. The history
    never includes a token after t; gold exclusion uses only the current label.
    No full-vocabulary mask is constructed. CUDA inputs incur one host copy;
    this optional implementation has no claimed GPU speed improvement.
    """
    validate_repetition_config(0,ngram,window)
    if input_ids.ndim!=2 or target_ids.shape!=input_ids.shape:raise ValueError('matching B,T token arrays required')
    xs=input_ids.detach().cpu().tolist();ys=target_ids.detach().cpu().tolist();pairs=[]
    for b,(seq,targets) in enumerate(zip(xs,ys)):
        history={};start=0
        for t,token in enumerate(seq):
            if token<=3:
                history.clear();start=t+1;continue
            if t-start+1>=ngram:
                prefix=tuple(seq[t-ngram+1:t]) if ngram>1 else ()
                history.setdefault(prefix,{})[token]=t
            if targets[t]<=3 or t-start+1<ngram-1:continue
            prefix=tuple(seq[t-ngram+2:t+1]) if ngram>1 else ()
            negatives=sorted(c for c,last in history.get(prefix,{}).items() if t-window<last<=t and c!=targets[t] and c>3)
            pairs.extend((b,t,c,len(negatives)) for c in negatives)
    return pairs

def repetition_loss(logits,input_ids,target_ids,*,ngram,window):
    if logits.ndim!=3 or logits.shape[:2]!=input_ids.shape:raise ValueError('logits B,T,V must match inputs')
    pairs=repetition_candidates(input_ids,target_ids,ngram=ngram,window=window)
    if not pairs:return logits.reshape(-1)[0].float()*0
    indices=torch.tensor(pairs,device=logits.device,dtype=torch.long)
    b,t,c,counts=indices.unbind(1)
    if bool((c>=logits.shape[-1]).any()):raise ValueError('candidate outside vocabulary')
    # Normalize only rows with actual candidates. Multiple possible tails
    # at a position share one denominator and one gathered vocabulary row.
    positions, inverse = torch.unique(b * logits.size(1) + t, return_inverse=True)
    selected = logits.flatten(0, 1).index_select(0, positions).float()
    logp = selected[inverse, c] - torch.logsumexp(selected, dim=-1)[inverse]
    terms=-torch.log1p(-logp.exp().clamp(max=1.0-1e-7))
    return (terms/counts).sum()
