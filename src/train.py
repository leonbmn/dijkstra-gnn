import torch

from src.losses import hinge, mae


def train(
    model,
    data,
    epochs,
    lr,
    lr_final,
    margin,
    lam1,
    lam2,
    eta,
    log_every=0,
    ckpt_every=0,
    ckpt_dir=None,
):
    named = list(model.named_parameters())
    selector_params = [p for n, p in named if n.startswith("selector.")]
    other_params = [p for n, p in named if not n.startswith("selector.")]

    opt = torch.optim.Adam(
        [{"params": selector_params}, {"params": other_params}], lr=lr
    )
    gamma = (lr_final / lr) ** (1 / epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, [lambda e: gamma**e, lambda e: gamma**e]
    )

    # each optimizer step uses one graph with all its states; for a training
    # set of graphs, the steps cycle through the graphs
    batches = data if isinstance(data, list) else [data]

    history = []
    for epoch in range(1, epochs + 1):
        batch = batches[(epoch - 1) % len(batches)]
        out = model(batch, u=batch.u)
        losses = model.reg()
        if "scores" in out:
            losses["hinge"] = hinge(out["scores"], batch, margin)
        if "pred" in out:
            losses["mae"] = mae(out["pred"], batch.y)

        loss = (
            losses.get("hinge", 0.0)
            + lam1 * losses.get("r1", 0.0)
            + lam2 * losses.get("r2", 0.0)
            + losses.get("mae", 0.0)
            + eta * losses.get("l1", 0.0)
        )

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if log_every and epoch % log_every == 0:
            history.append({"epoch": epoch, **{k: v.item() for k, v in losses.items()}})
        if ckpt_every and epoch % ckpt_every == 0:
            torch.save(model.state_dict(), ckpt_dir / f"ckpt_{epoch}.pt")
    return history
