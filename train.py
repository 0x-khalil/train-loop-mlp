def train_step(model, optimizer, x_batch, y_batch):
    #  forward pass
    probs = model.forward(x_batch)

    #compute Loss Gradient (Cross-Entropy + Softmax derivative)
    batch_size = x_batch.shape[0]
    dz = (probs - y_batch) / batch_size

    # backward pass
    layer_grads = model.backward(dz)

    flat_grads = []
    for dw, db in layer_grads:
        flat_grads.extend([dw, db])

    optimizer.step(flat_grads)

    # calculate scalar loss for logging
    loss = -np.mean(np.sum(y_batch * np.log(probs + 1e-8), axis=1))
    return loss
