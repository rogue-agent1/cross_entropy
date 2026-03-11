#!/usr/bin/env python3
"""Cross-entropy loss and softmax — zero dependencies."""
import math

def softmax(logits):
    mx = max(logits)
    exps = [math.exp(x-mx) for x in logits]
    s = sum(exps)
    return [e/s for e in exps]

def cross_entropy(probs, target):
    return -math.log(max(probs[target], 1e-15))

def binary_cross_entropy(y_true, y_pred):
    return -sum(y*math.log(max(p,1e-15))+(1-y)*math.log(max(1-p,1e-15)) for y,p in zip(y_true,y_pred))/len(y_true)

def test():
    p = softmax([2.0, 1.0, 0.1])
    assert abs(sum(p)-1) < 1e-6
    assert p[0] > p[1] > p[2]
    loss = cross_entropy(p, 0)
    assert loss < 0.5  # correct class has high prob
    loss_wrong = cross_entropy(p, 2)
    assert loss_wrong > loss
    bce = binary_cross_entropy([1,0,1], [0.9, 0.1, 0.8])
    assert bce < 0.3
    print(f"Softmax: {[f'{x:.3f}' for x in p]}")
    print(f"CE loss (correct): {loss:.4f}, (wrong): {loss_wrong:.4f}")
    print(f"BCE: {bce:.4f}")
    print("All tests passed!")

if __name__ == "__main__": test()
