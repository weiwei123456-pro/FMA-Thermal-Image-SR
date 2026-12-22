import torch
# ===============================================================
# ?? Quick probe: check output diversity to detect early collapse
# ===============================================================
@torch.no_grad()
def quick_output_diversity(model, val_loader, device, current_stage="unknown", epoch=0, log_dir=None, max_batches=5):
    """
    Quick diversity probe after validation.
    Computes batch-wise std to detect early mode collapse.
    Writes result to CSV if log_dir is provided.
    """
    model.eval()
    outs = []
    for i, (rgb, lr_ir, hr_ir) in enumerate(val_loader):
        if i >= max_batches:
            break
        rgb = rgb.to(device)
        lr_ir = lr_ir.to(device)
        pred = model(rgb, lr_ir)
        outs.append(pred.detach().float().cpu())

    outs = torch.cat(outs, dim=0)
    std = outs.std().item()

    status = "OK" if std >= 0.005 else "COLLAPSED"
    print(f"[{current_stage}_probe][epoch={epoch}] std={std:.6f} {status}")

    # === Optional CSV logging ===
    if log_dir is not None:
        import csv, os
        csv_path = os.path.join(log_dir, "diversity_probe_log.csv")
        file_exists = os.path.isfile(csv_path)
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["epoch", "stage", "std", "status"])
            writer.writerow([epoch, current_stage, round(std, 6), status])

    return std